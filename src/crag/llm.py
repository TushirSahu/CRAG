import time
from dataclasses import dataclass
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Call:
    seconds: float
    tokens_in: int
    tokens_out: int


class Gemini:
    def __init__(self, model: str, attempts: int = 3):
        self.model = model
        self.usage: list[Call] = []
        self._client = genai.Client(
            http_options=types.HttpOptions(
                timeout=60_000, retry_options=types.HttpRetryOptions(attempts=attempts)
            )
        )

    def generate(self, prompt: str, schema: type[T]) -> T:
        start = time.perf_counter()
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0, response_mime_type="application/json", response_schema=schema
            ),
        )
        usage = response.usage_metadata
        self.usage.append(
            Call(
                seconds=time.perf_counter() - start,
                tokens_in=usage.prompt_token_count or 0,
                tokens_out=(usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
            )
        )
        if not isinstance(response.parsed, schema):
            raise ValueError(f"Model returned no valid {schema.__name__}")
        return response.parsed
