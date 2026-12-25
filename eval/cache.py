import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from google.genai import errors

from crag.llm import Call, T

WAITS = [15, 30, 60]


class CachedLLM:
    """Saves every model reply, so a stopped run resumes and a repeat run costs nothing."""

    def __init__(self, llm, path: Path):
        self.failure: Exception | None = None
        self.usage: list[Call] = []
        self._llm = llm
        self._path = path
        self._entries = {}
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            self._entries[entry["key"]] = entry

    def generate(self, prompt: str, schema: type[T]) -> T:
        identity = json.dumps([self._llm.model, schema.model_json_schema(), prompt])
        key = hashlib.sha256(identity.encode()).hexdigest()
        if key not in self._entries:
            try:
                response = self._call(prompt, schema)
            except ValueError:
                raise
            except Exception as error:
                self.failure = error
                raise
            entry = {
                "key": key,
                "response": response.model_dump(),
                "call": asdict(self._llm.usage[-1]),
            }
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                file.write("\n" + json.dumps(entry))
            self._entries[key] = entry
        entry = self._entries[key]
        self.usage.append(Call(**entry["call"]))
        return schema(**entry["response"])

    def _call(self, prompt: str, schema: type[T]) -> T:
        for wait in WAITS:
            try:
                return self._llm.generate(prompt, schema)
            except errors.APIError as error:
                if error.code not in {429, 500, 503}:
                    raise
                time.sleep(wait)
        return self._llm.generate(prompt, schema)
