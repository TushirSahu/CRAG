from crag.config import Settings


def test_defaults():
    assert Settings().fallback == "web"
    assert Settings().llm_model == "gemini-3.5-flash-lite"
