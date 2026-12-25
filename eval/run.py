import argparse
import json
import math
import statistics
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from crag.agent import ABSTAIN, Answer, Deps, ask
from crag.config import Settings
from crag.llm import Gemini
from crag.prompts import Generation, generate_prompt
from crag.store import Embedder, Store
from eval.cache import CachedLLM
from eval.data import REVISION, load_corpus, load_questions
from eval.score import outcome, wilson

RESULTS = Path(__file__).parent / "results"
SETTINGS = replace(Settings(), db_path=".data/eval", fallback="corpus")
SYSTEMS = ["plain", "crag", "crag_trust"]


class TimedStore:
    def __init__(self, store):
        self._store = store
        self.seconds = 0.0
        self.failure: Exception | None = None

    def search(self, query, k):
        start = time.perf_counter()
        try:
            return self._store.search(query, k)
        except Exception as error:
            self.failure = error
            raise
        finally:
            self.seconds += time.perf_counter() - start


def plain_rag(question: str, llm, store, k: int) -> Answer:
    docs = store.search(question, k)
    result = llm.generate(generate_prompt(question, docs), Generation)
    if not result.answerable:
        return Answer("abstained", ABSTAIN, docs=docs)
    return Answer("answered", result.answer, result.short_answer, docs)


def run_system(name: str, question: str, llm: CachedLLM, store) -> Answer:
    if name == "plain":
        try:
            return plain_rag(question, llm, store, SETTINGS.k)
        except Exception as error:
            return Answer("error", str(error))
    settings = replace(SETTINGS, trust_gate=name == "crag_trust")
    return ask(question, Deps(llm, store, web_search=None), settings)


def evaluate(questions: list[dict], llm: CachedLLM, store) -> list[dict]:
    records = []
    for number, question in enumerate(questions, start=1):
        systems = {}
        for name in SYSTEMS:
            timed = TimedStore(store)
            llm.usage.clear()
            answer = run_system(name, question["question"], llm, timed)
            if failure := llm.failure or timed.failure:
                raise SystemExit(f"Stopped at question {number}: {failure}\nRerun to resume.")
            systems[name] = {
                "outcome": outcome(question, answer),
                "status": answer.status,
                "short_answer": answer.short_answer,
                "text": answer.text,
                "confidence": answer.confidence,
                "seconds": timed.seconds + sum(call.seconds for call in llm.usage),
                "calls": len(llm.usage),
                "tokens": sum(call.tokens_in + call.tokens_out for call in llm.usage),
            }
        records.append({**question, "systems": systems})
        print(f"{number}/{len(questions)}", *(systems[name]["outcome"] for name in SYSTEMS))
    return records


def summarise(records: list[dict]) -> dict:
    summary = {}
    for name in records[0]["systems"]:
        runs = [(record["type"] == "null_query", record["systems"][name]) for record in records]
        groups = {}
        for group, is_null in (("answerable", False), ("unanswerable", True)):
            counts = Counter(run["outcome"] for null, run in runs if null == is_null)
            n = counts.total()
            wanted = "abstained" if is_null else "correct"
            groups[group] = {
                "n": n,
                **{key: counts[key] for key in ("correct", "abstained", "wrong", "error")},
                "success_ci95": wilson(counts[wanted], n) if n else None,
                "wrong_ci95": wilson(counts["wrong"], n) if n else None,
            }
        seconds = sorted(run["seconds"] for _, run in runs)
        summary[name] = {
            **groups,
            "unverified": sum(run["status"] == "unverified" for _, run in runs),
            "latency_median": statistics.median(seconds),
            "latency_p95": seconds[math.ceil(0.95 * len(seconds)) - 1],
            "calls_per_question": statistics.mean(run["calls"] for _, run in runs),
            "tokens_per_question": statistics.mean(run["tokens"] for _, run in runs),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split

    load_dotenv()
    llm = CachedLLM(Gemini(SETTINGS.llm_model, attempts=1), Path(".data/eval_cache.jsonl"))
    store = Store(SETTINGS.db_path, Embedder(SETTINGS.embed_model))
    if store.count() == 0:
        print("Indexing the corpus. This takes a few minutes the first time.")
        store.add_many(load_corpus(SETTINGS))

    records = evaluate(load_questions(split), llm, store)
    report = {
        "split": split,
        "date": date.today().isoformat(),
        "dataset_revision": REVISION,
        "settings": asdict(SETTINGS),
        "summary": summarise(records),
        "questions": records,
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{split}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    if split == "test":
        from eval.chart import draw

        draw(report["summary"], RESULTS / "chart.png")


if __name__ == "__main__":
    main()
