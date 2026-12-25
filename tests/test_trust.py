from crag.prompts import Claim, Verification
from crag.trust import check
from tests.fakes import FakeLLM

DOCS = [{"content": "The sky is blue.", "source": "a.pdf", "page": 1}]


def claims(*supported):
    return Verification(claims=[Claim(text="c", supported=s) for s in supported])


def test_confidence_is_share_of_supported_claims():
    assert check("x", DOCS, FakeLLM({Verification: [claims(True, True, False, False)]})) == 0.5


def test_no_claims_is_not_grounded():
    assert check("x", DOCS, FakeLLM({Verification: [claims()]})) == 0.0


def test_checker_failure_returns_none():
    assert check("x", DOCS, FakeLLM({Verification: [RuntimeError("down")]})) is None
