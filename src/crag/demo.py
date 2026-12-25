import json
import re
import sys
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv

from crag.agent import Answer, Deps, stream
from crag.config import Settings
from crag.ingest import ingest
from crag.llm import Gemini
from crag.store import Embedder, Store
from crag.web import tavily_search

DATA = Path(__file__).resolve().parents[2] / "data"
SAMPLE = DATA / "sample"
RECORDED = DATA / "recorded"
SETTINGS = replace(Settings(), db_path=".data/demo")

EXAMPLES = {
    "documents": ("Answered from the papers", "How does Self-RAG decide when to retrieve?"),
    "multi_source": (
        "Combines two papers",
        "How do RAPTOR and GraphRAG each use summaries?",
    ),
    "web": (
        "Rescued by web search",
        "In the paper Corrective Retrieval Augmented Generation by Yan et al., which model is "
        "used as the retrieval evaluator?",
    ),
    "abstain": (
        "Admits it doesn't know",
        "How much did the Self-RAG authors pay for electricity to train their model?",
    ),
}


class DailyLimit:
    def __init__(self, limit: int):
        self._limit = limit
        self._day: date | None = None
        self._used = 0
        self._lock = Lock()

    def take(self, today: date) -> bool:
        with self._lock:
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self._limit:
                return False
            self._used += 1
            return True


def describe(name: str, update: dict) -> str:
    if name == "retrieve":
        return f"Searched the papers: {len(update['docs'])} passages found"
    if name == "grade":
        return f"Checked relevance: {len(update['docs']) or 'none'} useful"
    if name == "rewrite":
        return f"Rewrote the search: {update['query']}"
    if name == "fallback":
        return "Searched the web for more evidence"
    if name == "generate":
        found = update["generation"].answerable
        return "Wrote an answer" if found else "The answer is not in the evidence"
    if update["confidence"] is None:
        return "The claim check could not run"
    return f"Checked every claim: {update['confidence']:.0%} supported"


def plain(text: str) -> str:
    """Escape Markdown so text from models and web pages cannot add links, images, or HTML."""
    return re.sub(r"([\\`*_{}\[\]()#+\-!|$<>~:])", r"\\\1", text)


def save_run(
    path: Path, question: str, steps: list[str], answer: Answer, recorded_at: date
) -> None:
    run = {
        "question": question,
        "recorded_at": recorded_at.isoformat(),
        "steps": steps,
        "answer": asdict(answer),
    }
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_run(path: Path) -> dict:
    run = json.loads(path.read_text(encoding="utf-8"))
    return {**run, "answer": Answer(**run["answer"])}


def build_deps() -> Deps:
    load_dotenv()
    llm = Gemini(SETTINGS.llm_model)
    store = Store(SETTINGS.db_path, Embedder(SETTINGS.embed_model))
    if store.count() == 0:
        ingest(sorted(SAMPLE.glob("*.pdf")), store, SETTINGS)
    return Deps(llm, store, tavily_search)


def record() -> None:
    deps = build_deps()
    RECORDED.mkdir(exist_ok=True)
    for name, (_, question) in EXAMPLES.items():
        *steps, (_, last) = stream(question, deps, SETTINGS)
        answer = last["answer"]
        if answer.status == "error":
            raise SystemExit(f"{name}: {answer.text}")
        lines = [describe(*step) for step in steps]
        save_run(RECORDED / f"{name}.json", question, lines, answer, date.today())
        print(f"{name}: {answer.status}")


if __name__ == "__main__":
    if sys.argv[1:] != ["record"]:
        raise SystemExit("Usage: python -m crag.demo record")
    record()
