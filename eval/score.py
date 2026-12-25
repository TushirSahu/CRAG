import math
import re

from crag.agent import Answer


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in {"a", "an", "the"}]


def is_correct(short_answer: str, gold: str) -> bool:
    given, expected = tokens(short_answer), tokens(gold)
    if expected in (["yes"], ["no"]):
        return given[:1] == expected
    size = len(expected)
    return any(given[i : i + size] == expected for i in range(len(given) - size + 1))


def outcome(question: dict, answer: Answer) -> str:
    if answer.status in {"abstained", "error"}:
        return answer.status
    if question["type"] == "null_query":
        return "wrong"
    return "correct" if is_correct(answer.short_answer, question["answer"]) else "wrong"


def wilson(hits: int, n: int) -> tuple[float, float]:
    """95% confidence interval for a proportion."""
    z = 1.96
    rate = hits / n
    centre = rate + z * z / (2 * n)
    margin = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return (centre - margin) / scale, (centre + margin) / scale
