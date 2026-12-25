import json
import random
import urllib.request
from pathlib import Path

from crag.config import Settings
from crag.ingest import split
from crag.store import Doc

REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
URL = f"https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/{REVISION}"
DOWNLOADS = Path(".data/multihop")
QUESTIONS = Path(__file__).parent / "questions.jsonl"
PER_TYPE = {
    "inference_query": {"test": 20, "dev": 4},
    "comparison_query": {"test": 20, "dev": 4},
    "temporal_query": {"test": 20, "dev": 4},
    "null_query": {"test": 40, "dev": 8},
}


def download(name: str) -> list[dict]:
    path = DOWNLOADS / name
    if not path.exists():
        DOWNLOADS.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{URL}/{name}", partial)
        partial.rename(path)
    return json.loads(path.read_text(encoding="utf-8"))


def sample(rows: list[dict], seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    unique = {row["query"]: {**row, "id": index} for index, row in enumerate(rows)}
    questions = []
    for kind, sizes in PER_TYPE.items():
        group = [row for row in unique.values() if row["question_type"] == kind]
        picked = iter(rng.sample(group, sum(sizes.values())))
        for name, size in sizes.items():
            for _ in range(size):
                row = next(picked)
                questions.append(
                    {
                        "id": row["id"],
                        "split": name,
                        "type": kind,
                        "question": row["query"],
                        "answer": row["answer"],
                    }
                )
    return questions


def load_questions(name: str) -> list[dict]:
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
    return [q for q in map(json.loads, lines) if q["split"] == name]


def load_corpus(settings: Settings) -> list[Doc]:
    return [
        doc
        for article in download("corpus.json")
        for doc in split(
            article["body"],
            f"{article['title']} ({article['source']}, {article['published_at'][:10]})",
            1,
            settings.chunk_size,
            settings.chunk_overlap,
        )
    ]


if __name__ == "__main__":
    questions = sample(download("MultiHopRAG.json"))
    QUESTIONS.write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8"
    )
    print(f"Wrote {len(questions)} questions")
