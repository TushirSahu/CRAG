from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Settings:
    db_path: str = ".data/lancedb"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "gemini-3.5-flash-lite"
    chunk_size: int = 500
    chunk_overlap: int = 50
    k: int = 10
    min_confidence: float = 0.5
    fallback: Literal["web", "corpus"] = "web"
    trust_gate: bool = True
    max_question_chars: int = 1000
    session_limit: int = 5
    daily_limit: int = 50
