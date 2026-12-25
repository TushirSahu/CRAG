import json

import pytest
from google.genai import errors

from crag.agent import Answer
from crag.llm import Call
from crag.prompts import Generation, Grades, Rewrite, Verification
from eval import cache
from eval.cache import CachedLLM
from eval.data import sample
from eval.run import evaluate, plain_rag, summarise
from eval.score import is_correct, outcome, wilson
from tests.fakes import FakeLLM, FakeStore

TYPES = ["inference_query", "comparison_query", "temporal_query", "null_query"]
DOC = {"content": "c", "source": "s", "page": 1}
QUESTION = {"id": 1, "question": "why?", "answer": "Yes", "type": "inference_query"}


class CountingLLM:
    model = "m"

    def __init__(self, *results):
        self.results, self.calls, self.usage = results, 0, []

    def generate(self, prompt, schema):
        self.calls += 1
        result = next(r for r in self.results if isinstance(r, (schema, Exception)))
        if isinstance(result, Exception):
            raise result
        self.usage.append(Call(1.5, 10, 2))
        return result


def rows():
    return [
        {"query": f"{kind} {i}", "answer": "Yes", "question_type": kind}
        for kind in TYPES
        for i in range(60)
    ]


def test_sample_sizes_and_no_overlap():
    questions = sample(rows())
    test = [q for q in questions if q["split"] == "test"]
    dev = [q for q in questions if q["split"] == "dev"]
    assert [sum(q["type"] == t for q in test) for t in TYPES] == [20, 20, 20, 40]
    assert [sum(q["type"] == t for q in dev) for t in TYPES] == [4, 4, 4, 8]
    assert len({q["question"] for q in questions}) == 120


def test_sample_is_repeatable():
    assert sample(rows()) == sample(rows())


@pytest.mark.parametrize(
    ("answer", "gold", "expected"),
    [
        ("Yes.", "yes", True),
        ("The Google", "Google", True),
        ("Sam Bankman-Fried", "Sam Bankman-Fried", True),
        ("Yes, it did", "Yes", True),
        ("No", "Yes", False),
        ("", "Yes", False),
        ("not Google-related", "Apple", False),
        ("There is no yes", "Yes", False),
        ("Pineapple", "Apple", False),
    ],
)
def test_is_correct(answer, gold, expected):
    assert is_correct(answer, gold) is expected


def test_wilson():
    assert wilson(50, 100) == pytest.approx((0.404, 0.596), abs=0.001)
    assert wilson(0, 10)[0] == pytest.approx(0)


@pytest.mark.parametrize(
    ("kind", "answer", "expected"),
    [
        ("null_query", Answer("answered", "x", "Yes"), "wrong"),
        ("null_query", Answer("abstained", "x"), "abstained"),
        ("inference_query", Answer("unverified", "x", "Yes"), "correct"),
        ("inference_query", Answer("answered", "x", "No"), "wrong"),
        ("inference_query", Answer("abstained", "x"), "abstained"),
        ("inference_query", Answer("error", "x"), "error"),
    ],
)
def test_outcome(kind, answer, expected):
    assert outcome({"type": kind, "answer": "Yes"}, answer) == expected


def test_cache_skips_model_and_keeps_usage(tmp_path):
    path = tmp_path / "cache.jsonl"
    CachedLLM(CountingLLM(Rewrite(query="q")), path).generate("p", Rewrite)
    inner = CountingLLM(Rewrite(query="other"))
    second = CachedLLM(inner, path)
    assert second.generate("p", Rewrite) == Rewrite(query="q")
    assert inner.calls == 0
    assert second.usage == [Call(1.5, 10, 2)]


def test_cache_survives_half_written_line(tmp_path):
    path = tmp_path / "cache.jsonl"
    CachedLLM(CountingLLM(Rewrite(query="q")), path).generate("p", Rewrite)
    with path.open("a") as file:
        file.write('\n{"key": "abc", "resp')
    CachedLLM(CountingLLM(Rewrite(query="new")), path).generate("p2", Rewrite)
    inner = CountingLLM()
    final = CachedLLM(inner, path)
    assert final.generate("p", Rewrite) == Rewrite(query="q")
    assert final.generate("p2", Rewrite) == Rewrite(query="new")


@pytest.mark.parametrize("failing", [Generation, Verification])
def test_service_failure_stops_the_run(tmp_path, failing):
    class Failing(CountingLLM):
        def generate(self, prompt, schema):
            if schema is failing:
                raise RuntimeError("quota")
            return super().generate(prompt, schema)

    inner = Failing(
        Grades(relevant=[1]), Generation(answerable=True, answer="Yes", short_answer="Yes")
    )
    with pytest.raises(SystemExit, match="[Rr]erun"):
        evaluate([QUESTION], CachedLLM(inner, tmp_path / "c.jsonl"), FakeStore([DOC]))


def test_plain_rag_can_abstain():
    unsure = Generation(answerable=False, answer="", short_answer="")
    answer = plain_rag("why?", FakeLLM({Generation: [unsure]}), FakeStore([DOC]), 5)
    assert answer.status == "abstained"


def test_summary_counts_by_group():
    records = [
        {
            "type": kind,
            "systems": {
                "plain": {
                    "outcome": result,
                    "status": "unverified" if result == "correct" else "answered",
                    "seconds": 1.0,
                    "calls": 1,
                    "tokens": 10,
                }
            },
        }
        for kind, result in [
            ("null_query", "wrong"),
            ("null_query", "abstained"),
            ("inference_query", "correct"),
        ]
    ]
    plain = summarise(records)["plain"]
    assert (plain["unanswerable"]["wrong"], plain["unanswerable"]["abstained"]) == (1, 1)
    assert plain["answerable"]["correct"] == 1
    assert plain["unverified"] == 1
    assert plain["calls_per_question"] == 1
    json.dumps(plain)


def test_evaluate_runs_every_system(tmp_path):
    inner = CountingLLM(
        Grades(relevant=[1]),
        Generation(answerable=True, answer="Yes [1]", short_answer="Yes"),
        Verification(claims=[{"text": "c", "supported": True}]),
    )
    [record] = evaluate([QUESTION], CachedLLM(inner, tmp_path / "c.jsonl"), FakeStore([DOC]))
    systems = record["systems"]
    assert {name: s["outcome"] for name, s in systems.items()} == {
        "plain": "correct",
        "crag": "correct",
        "crag_trust": "correct",
    }
    assert [s["calls"] for s in systems.values()] == [1, 2, 3]
    assert inner.calls == 3


def test_store_failure_stops_the_run(tmp_path):
    class BrokenStore:
        def search(self, query, k):
            raise ValueError("no index")

    with pytest.raises(SystemExit, match="no index"):
        evaluate([QUESTION], CachedLLM(CountingLLM(), tmp_path / "c.jsonl"), BrokenStore())


def test_rate_limit_waits_and_retries(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(cache.time, "sleep", waits.append)

    class Limited(CountingLLM):
        def generate(self, prompt, schema):
            if len(waits) < 2:
                raise errors.ClientError(429, {"error": {"message": "slow down"}})
            return super().generate(prompt, schema)

    llm = CachedLLM(Limited(Rewrite(query="q")), tmp_path / "c.jsonl")
    assert llm.generate("p", Rewrite) == Rewrite(query="q")
    assert len(waits) == 2
    assert llm.failure is None
    assert llm.usage == [Call(1.5, 10, 2)]
