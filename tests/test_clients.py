from types import SimpleNamespace

import pytest

from crag import llm, web
from crag.prompts import Rewrite


def fake_client(monkeypatch, parsed):
    usage = SimpleNamespace(
        prompt_token_count=10, candidates_token_count=3, thoughts_token_count=None
    )
    response = SimpleNamespace(parsed=parsed, usage_metadata=usage)
    models = SimpleNamespace(generate_content=lambda **_: response)
    monkeypatch.setattr(llm.genai, "Client", lambda **_: SimpleNamespace(models=models))


def test_gemini_returns_schema_and_records_usage(monkeypatch):
    fake_client(monkeypatch, Rewrite(query="q"))
    gemini = llm.Gemini("model")
    assert gemini.generate("prompt", Rewrite) == Rewrite(query="q")
    assert (gemini.usage[0].tokens_in, gemini.usage[0].tokens_out) == (10, 3)


def test_gemini_rejects_unparsed_response(monkeypatch):
    fake_client(monkeypatch, None)
    with pytest.raises(ValueError):
        llm.Gemini("model").generate("prompt", Rewrite)


def test_tavily_results_become_docs(monkeypatch):
    result = {"results": [{"content": "text", "url": "https://example.com", "title": "t"}]}
    client = SimpleNamespace(search=lambda *_, **__: result)
    monkeypatch.setattr(web, "TavilyClient", lambda: client)
    assert web.tavily_search("q") == [
        {"content": "text", "source": "https://example.com", "page": 0}
    ]
