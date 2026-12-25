import pytest
from fastapi.testclient import TestClient

from crag.api import app, get_deps
from tests.test_agent import make


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def use(deps):
    app.dependency_overrides[get_deps] = lambda: deps


def test_ask_returns_answer(client):
    use(make())
    response = client.post("/ask", json={"question": "why?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["docs"][0]["source"] == "a.pdf"
    assert body["confidence"] == 1.0


@pytest.mark.parametrize("question", ["  ", "x" * 1001])
def test_bad_question_is_422(client, question):
    use(make())
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_agent_error_is_503(client):
    use(make(generations=[RuntimeError("boom")]))
    response = client.post("/ask", json={"question": "why?"})
    assert response.status_code == 503
    assert "boom" not in response.text


def test_health_works_without_keys(client, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert client.get("/health").json() == {"status": "ok"}
