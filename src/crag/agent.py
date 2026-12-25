import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from google.genai import errors
from langgraph.graph import END, START, StateGraph

from crag.config import Settings
from crag.prompts import (
    Generation,
    Grades,
    Rewrite,
    generate_prompt,
    grade_prompt,
    rewrite_prompt,
)
from crag.store import Doc
from crag.trust import check

logger = logging.getLogger(__name__)

ABSTAIN = "I don't know. I couldn't find enough evidence to answer this."
QUOTA = "The model's usage limit has been reached. Please try again later."
FAILURE = "The model or web search is unavailable right now. Please try again."


@dataclass(frozen=True)
class Deps:
    llm: Any
    store: Any
    web_search: Callable[[str], list[Doc]]


@dataclass(frozen=True)
class Answer:
    status: Literal["answered", "unverified", "abstained", "error"]
    text: str
    short_answer: str = ""
    docs: list[Doc] = field(default_factory=list)
    confidence: float | None = None


class State(TypedDict, total=False):
    question: str
    query: str
    docs: list[Doc]
    retried: bool
    generation: Generation
    confidence: float | None


def build_graph(deps: Deps, settings: Settings):
    def retrieve(state: State) -> State:
        return {"docs": deps.store.search(state["question"], settings.k)}

    def grade(state: State) -> State:
        docs = state["docs"]
        if not docs:
            return {"docs": []}
        relevant = set(deps.llm.generate(grade_prompt(state["question"], docs), Grades).relevant)
        return {"docs": [doc for number, doc in enumerate(docs, start=1) if number in relevant]}

    def rewrite(state: State) -> State:
        query = deps.llm.generate(rewrite_prompt(state["question"]), Rewrite).query
        return {"query": query, "retried": True}

    def fallback(state: State) -> State:
        if settings.fallback == "web":
            found = deps.web_search(state["query"])
        else:
            found = deps.store.search(state["query"], settings.k)
        return {"docs": state["docs"] + [doc for doc in found if doc not in state["docs"]]}

    def generate(state: State) -> State:
        prompt = generate_prompt(state["question"], state["docs"])
        return {"generation": deps.llm.generate(prompt, Generation)}

    def verify(state: State) -> State:
        return {"confidence": check(state["generation"].answer, state["docs"], deps.llm)}

    def retry_or_stop(state: State) -> str:
        return END if state.get("retried") else "rewrite"

    def after_grade(state: State) -> str:
        return "generate" if state["docs"] else retry_or_stop(state)

    def after_generate(state: State) -> str:
        if not state["generation"].answerable:
            return retry_or_stop(state)
        return "verify" if settings.trust_gate else END

    def after_verify(state: State) -> str:
        confidence = state["confidence"]
        if confidence is None or confidence >= settings.min_confidence:
            return END
        return retry_or_stop(state)

    graph = StateGraph(State)
    for node in (retrieve, grade, rewrite, fallback, generate, verify):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", END])
    graph.add_edge("rewrite", "fallback")
    graph.add_edge("fallback", "grade")
    graph.add_conditional_edges("generate", after_generate, ["verify", "rewrite", END])
    graph.add_conditional_edges("verify", after_verify, ["rewrite", END])
    return graph.compile()


def to_answer(state: State, settings: Settings) -> Answer:
    docs, generation = state["docs"], state.get("generation")
    confidence = state.get("confidence")
    if not docs or generation is None or not generation.answerable:
        return Answer("abstained", ABSTAIN, docs=docs)
    if not settings.trust_gate:
        return Answer("answered", generation.answer, generation.short_answer, docs)
    if confidence is None:
        return Answer("unverified", generation.answer, generation.short_answer, docs)
    if confidence < settings.min_confidence:
        return Answer("abstained", ABSTAIN, docs=docs, confidence=confidence)
    return Answer("answered", generation.answer, generation.short_answer, docs, confidence)


def stream(question: str, deps: Deps, settings: Settings) -> Iterator[tuple[str, dict]]:
    """Yield each finished step as (name, update), then ("answer", {"answer": Answer})."""
    question = question.strip()
    if not question:
        raise ValueError("Please enter a question.")
    if len(question) > settings.max_question_chars:
        raise ValueError(f"Questions are limited to {settings.max_question_chars} characters.")

    state: State = {"question": question}
    try:
        for step in build_graph(deps, settings).stream(state, stream_mode="updates"):
            for name, update in step.items():
                state = {**state, **update}
                yield name, update
        answer = to_answer(state, settings)
    except Exception as error:
        logger.exception("Question failed")
        limited = isinstance(error, errors.APIError) and error.code == 429
        answer = Answer("error", QUOTA if limited else FAILURE)
    yield "answer", {"answer": answer}


def ask(question: str, deps: Deps, settings: Settings) -> Answer:
    *_, (_, update) = stream(question, deps, settings)
    return update["answer"]
