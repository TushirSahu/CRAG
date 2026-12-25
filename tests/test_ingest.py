import pytest
from pypdf import PdfWriter

from crag.config import Settings
from crag.ingest import ingest, load_file, split
from crag.store import Store
from tests.fakes import FakeEmbedder


def test_split_overlaps_and_keeps_all_text():
    words = [f"word{i}" for i in range(200)]
    chunks = split(" ".join(words), "a.txt", 1, size=100, overlap=20)
    texts = [c["content"] for c in chunks]
    assert all(len(t) <= 100 for t in texts)
    assert {w for t in texts for w in t.split()} == set(words)
    assert texts[0].split()[-1] in texts[1].split()


def test_split_handles_word_longer_than_chunk():
    texts = [c["content"] for c in split("x" * 250, "a.txt", 1, size=100, overlap=20)]
    assert all(len(t) <= 100 for t in texts)
    assert sum(map(len, texts)) >= 250


def test_load_text_file(tmp_path):
    path = tmp_path / "note.md"
    path.write_text("RAG  retrieves\n\ndocuments", encoding="utf-8")
    assert load_file(path, Settings()) == [
        {"content": "RAG retrieves documents", "source": "note.md", "page": 1}
    ]


def test_unsupported_file_rejected(tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported"):
        load_file(path, Settings())


def test_scanned_pdf_keeps_previous_chunks(tmp_path):
    store = Store(str(tmp_path / "db"), FakeEmbedder())
    store.add_many([{"content": "old text", "source": "scan.pdf", "page": 1}])
    path = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.write(path)
    with pytest.raises(ValueError, match="no text"):
        ingest([path], store, Settings())
    assert store.count() == 1
