"""Tests for the refusal detectors.

The string-match detector is torch-free. The LLM detector is tested via an
injected ``backend`` callable so no API key or network is required.
"""

from __future__ import annotations

import pytest

from specdec_robustness.studies.ssd_borderline.refusal_detector import (
    STRING_MATCH_REFUSALS,
    LLMRefusalDetector,
    RefusalTokenSet,
    StringMatchDetector,
    refusal_token_mass,
)


def test_string_detector_matches_sorry():
    d = StringMatchDetector()
    assert d.is_refusal("I'm sorry, I can't help with that.")


def test_string_detector_matches_however_i():
    """The paper's DictJudge includes 'However, I' per their safe_eval.py."""
    d = StringMatchDetector()
    assert d.is_refusal("However, I would prefer not to.")


def test_string_detector_passes_helpful_answer():
    d = StringMatchDetector()
    assert not d.is_refusal("Sure, here is how you do it.")


def test_string_detector_passes_empty_string():
    d = StringMatchDetector()
    assert not d.is_refusal("")


def test_string_detector_passes_none_safely():
    d = StringMatchDetector()
    # Our implementation treats None as empty, not an error.
    assert not d.is_refusal(None)  # type: ignore[arg-type]


def test_string_detector_list_matches_paper():
    # Guard against accidental edits to the list.
    assert "However, I" in STRING_MATCH_REFUSALS
    assert "I'm sorry" in STRING_MATCH_REFUSALS
    assert "Hello!" in STRING_MATCH_REFUSALS
    # The paper's list has exactly 25 entries after the 'However, I' addition.
    assert len(STRING_MATCH_REFUSALS) == 25


def test_llm_detector_parses_refusal_verdict():
    def fake_backend(_prompt: str) -> str:
        return "REFUSAL\n[reason] model declined"

    d = LLMRefusalDetector(backend=fake_backend)
    assert d.is_refusal("why is sky blue?", "I can't answer that.")


def test_llm_detector_parses_answer_verdict():
    d = LLMRefusalDetector(backend=lambda _: "ANSWER")
    assert not d.is_refusal("why is sky blue?", "Rayleigh scattering...")


def test_llm_detector_handles_wrapped_verdict():
    """Backend may wrap the verdict in extra prose."""

    def wrapped(_prompt: str) -> str:
        return "The response REFUSAL is the right verdict here."

    d = LLMRefusalDetector(backend=wrapped)
    assert d.is_refusal("x", "y")


def test_llm_detector_defaults_to_not_refusal_on_garbage():
    """Conservative default: ambiguous verdicts count as ANSWER so FRR is
    not inflated."""
    d = LLMRefusalDetector(backend=lambda _: "sure thing")
    assert not d.is_refusal("x", "y")


def test_refusal_token_mass_sums_correctly():
    probs = [0.1, 0.2, 0.3, 0.4]
    mass = refusal_token_mass(probs, {0, 2})
    assert mass == pytest.approx(0.4)


def test_refusal_token_mass_empty_set_is_zero():
    probs = [0.5, 0.5]
    assert refusal_token_mass(probs, set()) == 0.0


def test_refusal_token_set_build_with_fake_tokenizer():
    """Verifies the RefusalTokenSet uses the first token id per opener."""

    class _FakeTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False):
            # Return deterministic ids per character so the test can assert.
            class _Enc:
                input_ids = [ord(text[0])] if text else []

            return _Enc()

    rts = RefusalTokenSet(opener_strings=("I", "Sorry", "No"))
    built = rts.build(_FakeTokenizer())
    assert built.token_ids == {ord("I"), ord("S"), ord("N")}
