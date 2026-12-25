import sys
from pathlib import Path

from pypdf import PdfReader

from crag.config import Settings
from crag.store import Doc, Embedder, Store


def split(text: str, source: str, page: int, size: int, overlap: int) -> list[Doc]:
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            space = text.rfind(" ", start + overlap + 1, end + 1)
            end = space if space != -1 else end
        chunks.append(Doc(content=text[start:end].strip(), source=source, page=page))
        if end >= len(text):
            break
        space = text.find(" ", end - overlap, end)
        start = space + 1 if space != -1 else end - overlap
    return chunks


def load_file(path: Path, settings: Settings) -> list[Doc]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = [page.extract_text() for page in PdfReader(path).pages]
    elif suffix in {".md", ".txt"}:
        pages = [path.read_text(encoding="utf-8")]
    else:
        raise ValueError(f"Unsupported file type: {path.name}. Use .pdf, .md, or .txt.")
    docs = [
        doc
        for number, text in enumerate(pages, start=1)
        for doc in split(text, path.name, number, settings.chunk_size, settings.chunk_overlap)
    ]
    if not docs:
        raise ValueError(f"{path.name} has no text. Scanned PDFs need OCR first.")
    return docs


def ingest(paths: list[Path], store: Store, settings: Settings) -> None:
    for path in paths:
        docs = load_file(path, settings)
        store.replace(path.name, docs)
        print(f"{path.name}: {len(docs)} chunks")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m crag.ingest <file> [<file> ...]")
    settings = Settings()
    store = Store(settings.db_path, Embedder(settings.embed_model))
    try:
        ingest([Path(arg) for arg in sys.argv[1:]], store, settings)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
