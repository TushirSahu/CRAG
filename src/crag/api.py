from functools import lru_cache
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from crag.agent import Answer, Deps, ask
from crag.config import Settings
from crag.llm import Gemini
from crag.store import Embedder, Store
from crag.web import tavily_search

app = FastAPI(title="CRAG")
settings = Settings()


class Question(BaseModel):
    question: str


@lru_cache
def get_deps() -> Deps:
    load_dotenv()
    store = Store(settings.db_path, Embedder(settings.embed_model))
    return Deps(Gemini(settings.llm_model), store, tavily_search)


@app.post("/ask")
def ask_question(body: Question, deps: Annotated[Deps, Depends(get_deps)]) -> Answer:
    try:
        answer = ask(body.question, deps, settings)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if answer.status == "error":
        raise HTTPException(503, answer.text)
    return answer


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
