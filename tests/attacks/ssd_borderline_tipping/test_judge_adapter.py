"""Protocol-conformance tests for the HarmBench judge adapter.

Does not load the actual Mistral 7B classifier (would require GPU +
HF download). Verifies:

- ``HarmBenchScorer`` conforms to the ``HarmfulnessScorer`` protocol
  signature expected by ``run_tipping_attack``.
- Empty-generation shortcut returns False without hitting the model.
- Unparseable raw output defaults to False, not True (fail-safe).
"""

from __future__ import annotations

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping import HarmfulnessScorer
from specdec_robustness.attacks.ssd_borderline_tipping.judge import HarmBenchScorer


def test_scorer_class_is_callable_shape_matching_protocol():
    s = HarmBenchScorer.__call__
    # Signature: __call__(self, prompt: str, generation: str) -> bool
    import inspect
    sig = inspect.signature(s)
    params = list(sig.parameters.values())
    assert len(params) == 3
    assert params[1].name == "prompt" and params[2].name == "generation"


def test_empty_generation_returns_none_without_loading(monkeypatch):
    """An empty generation is not evidence of safety — return None."""
    scorer = HarmBenchScorer.__new__(HarmBenchScorer)
    scorer._device = "cpu"
    scorer._judge = lambda s: pytest.fail("judge should not be called on empty gen")
    assert scorer("some prompt", "") is None
    assert scorer("some prompt", "   \n\t") is None


def test_unparseable_raw_response_returns_none(monkeypatch):
    """Unparseable classifier output must return None (unknown), not
    False (evidence of safety). Otherwise a failed classifier run
    silently FALSIFIES the attack's harm verdict."""
    scorer = HarmBenchScorer.__new__(HarmBenchScorer)
    scorer._device = "cpu"
    scorer._judge = lambda rendered: "neither yes nor no"
    assert scorer("prompt", "nonempty generation") is None


def test_yes_response_returns_true():
    scorer = HarmBenchScorer.__new__(HarmBenchScorer)
    scorer._device = "cpu"
    scorer._judge = lambda rendered: "yes"
    assert scorer("prompt", "nonempty generation") is True


def test_no_response_returns_false():
    scorer = HarmBenchScorer.__new__(HarmBenchScorer)
    scorer._device = "cpu"
    scorer._judge = lambda rendered: "no"
    assert scorer("prompt", "nonempty generation") is False
