from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from crag import demo
from crag.agent import Answer
from crag.prompts import Generation

SCRIPT = "<script>alert(1)</script>"


def test_daily_limit_resets_next_day():
    limit = demo.DailyLimit(2)
    today, tomorrow = date(2026, 1, 1), date(2026, 1, 2)
    assert [limit.take(today) for _ in range(3)] == [True, True, False]
    assert limit.take(tomorrow)


def test_recorded_run_round_trip(tmp_path):
    answer = Answer(
        "answered", "text", "t", [{"content": "c", "source": "a.pdf", "page": 1}], 0.8
    )
    path = tmp_path / "run.json"
    demo.save_run(path, "why?", ["Searched", "Checked"], answer, date(2026, 1, 2))
    run = demo.load_run(path)
    assert run["question"] == "why?"
    assert run["steps"] == ["Searched", "Checked"]
    assert run["answer"] == answer
    assert run["recorded_at"] == "2026-01-02"


@pytest.mark.parametrize(
    ("name", "update", "expected"),
    [
        ("retrieve", {"docs": [1, 2]}, "2 passages"),
        ("grade", {"docs": []}, "none useful"),
        ("rewrite", {"query": "better"}, "better"),
        ("fallback", {"docs": []}, "web"),
        (
            "generate",
            {"generation": Generation(answerable=False, answer="", short_answer="")},
            "not in the evidence",
        ),
        ("verify", {"confidence": 0.75}, "75%"),
        ("verify", {"confidence": None}, "could not"),
    ],
)
def test_steps_are_described(name, update, expected):
    assert expected in demo.describe(name, update)


def test_plain_escapes_markdown():
    escaped = demo.plain("![x](http://evil) <b> $a$ :red[hi]")
    assert "![" not in escaped and "](" not in escaped and "\\<b" in escaped


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *_: False)
    monkeypatch.setattr(demo, "RECORDED", tmp_path)
    docs = [{"content": SCRIPT, "source": "https://example.com", "page": 0}]
    answer = Answer("answered", f"Answer {SCRIPT}", "", docs, 1.0)
    for name in demo.EXAMPLES:
        demo.save_run(tmp_path / f"{name}.json", "q?", ["Searched"], answer, date(2026, 1, 2))
    return AppTest.from_file("../app.py", default_timeout=20)


def test_page_renders_without_keys(page):
    page.run()
    assert not page.exception
    assert len(page.button) >= len(demo.EXAMPLES)


def test_example_shows_recorded_run_as_plain_text(page):
    page.run()
    page.button(key="documents").click().run()
    assert not page.exception
    assert any("2026-01-02" in c.value for c in page.caption)
    assert any(SCRIPT in t.value for t in page.text)
    assert not any(SCRIPT in m.value for m in page.markdown)
    assert not any(m.allow_html for m in page.markdown)


def test_live_question_without_keys_is_explained(page):
    page.run()
    page.text_input(key="question").set_value("What is RAG?")
    page.button(key="ask").click().run()
    assert not page.exception
    assert any("examples" in w.value for w in page.warning)


def test_blank_question_is_explained(page):
    page.run()
    page.button(key="ask").click().run()
    assert any("enter a question" in w.value for w in page.warning)
