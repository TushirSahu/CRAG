import re
from typing import TypedDict

import lancedb
import pyarrow as pa
from fastembed import TextEmbedding
from lancedb.index import FTS


class Doc(TypedDict):
    content: str
    source: str
    page: int


class Embedder:
    def __init__(self, model: str):
        self._model = TextEmbedding(model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]


class Store:
    def __init__(self, path: str, embedder):
        self._embedder = embedder
        dimensions = len(embedder.embed(["size"])[0])
        schema = pa.schema(
            [
                ("content", pa.string()),
                ("source", pa.string()),
                ("page", pa.int64()),
                ("vector", pa.list_(pa.float32(), dimensions)),
            ]
        )
        self._table = lancedb.connect(path).create_table("docs", schema=schema, exist_ok=True)
        if not self._table.list_indices():
            self._index()

    def count(self) -> int:
        return self._table.count_rows()

    def add_many(self, docs: list[Doc]) -> None:
        self._write(self._embed(docs))

    def replace(self, source: str, docs: list[Doc]) -> None:
        rows = self._embed(docs)
        escaped = source.replace("'", "''")
        self._table.delete(f"source = '{escaped}'")
        self._write(rows)

    def search(self, query: str, k: int) -> list[Doc]:
        if self.count() == 0:
            return []
        vector = self._embedder.embed([query])[0]
        keywords = " ".join(re.findall(r"\w+", query))
        if keywords:
            search = self._table.search(query_type="hybrid").vector(vector).text(keywords)
        else:
            search = self._table.search(vector)
        return [
            Doc(content=row["content"], source=row["source"], page=row["page"])
            for row in search.limit(k).to_list()
        ]

    def _embed(self, docs: list[Doc]) -> list[dict]:
        vectors = self._embedder.embed([doc["content"] for doc in docs])
        return [{**doc, "vector": vector} for doc, vector in zip(docs, vectors, strict=True)]

    def _write(self, rows: list[dict]) -> None:
        self._table.add(rows)
        self._index()

    def _index(self) -> None:
        self._table.create_index("content", config=FTS(), replace=True)
