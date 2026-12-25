import pytest

from crag.store import Store
from tests.fakes import FakeEmbedder


def doc(content, source="a.pdf", page=1):
    return {"content": content, "source": source, "page": page}


@pytest.fixture
def store(tmp_path):
    return Store(str(tmp_path / "db"), FakeEmbedder())


def test_hybrid_search_finds_keyword(store):
    store.add_many(
        [doc("cats sleep all day"), doc("models should abstain"), doc("rain falls in spring")]
    )
    assert store.search("abstain", 5)[0] == doc("models should abstain")


def test_replace_removes_old_chunks(store):
    store.replace("a.pdf", [doc("one"), doc("two"), doc("three")])
    store.replace("a.pdf", [doc("new")])
    assert store.count() == 1


def test_replace_keeps_other_sources(store):
    store.replace("it's.pdf", [doc("one", "it's.pdf")])
    store.replace("b.pdf", [doc("two", "b.pdf")])
    store.replace("it's.pdf", [doc("three", "it's.pdf")])
    assert {d["content"] for d in store.search("two three", 5)} == {"two", "three"}


def test_empty_store_returns_empty_list(store):
    assert store.search("x", 5) == []
    assert store.count() == 0


@pytest.mark.parametrize("query", ['what\'s "C++" AND (RAG)?', '"unclosed', "???", "a:b^2 -c*"])
def test_symbols_in_query(store, query):
    store.add_many([doc("what is C++ and RAG")])
    assert store.search(query, 5)


def test_search_respects_k(store):
    store.add_many([doc(f"word number {i}") for i in range(8)])
    assert len(store.search("word", 3)) == 3


def test_search_works_after_crash_before_indexing(tmp_path, monkeypatch):
    path = str(tmp_path / "db")
    store = Store(path, FakeEmbedder())

    def crash(*_, **__):
        raise RuntimeError("killed")

    monkeypatch.setattr(store._table, "create_index", crash)
    with pytest.raises(RuntimeError):
        store.add_many([doc("models should abstain")])
    assert Store(path, FakeEmbedder()).search("abstain", 5) == [doc("models should abstain")]
