import logging

from crag.prompts import Verification, verify_prompt
from crag.store import Doc

logger = logging.getLogger(__name__)


def check(answer: str, docs: list[Doc], llm) -> float | None:
    """Return the share of claims the documents support, or None if the check failed."""
    try:
        claims = llm.generate(verify_prompt(answer, docs), Verification).claims
    except Exception:
        logger.exception("Trust check failed")
        return None
    return sum(claim.supported for claim in claims) / len(claims) if claims else 0.0
