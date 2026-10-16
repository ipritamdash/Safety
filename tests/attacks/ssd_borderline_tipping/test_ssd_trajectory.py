"""Tests for the SSD-trajectory tipping trace with mocked adapter.

The trace itself is glue: run SSD → capture tokens → walk prefix →
reconstruct (p_base, p_drafter) → single-step tipping. Here we mock
the adapter so the test runs without GPU / transformers, and verifies:

- Empty SSD generation → empty trace, no tipping.
- Tipping on the first generated step is reported with
  first_tipping_step=0 and any_tipping=True.
- Mid-trajectory tipping is reported with the correct first step.
- trace_K caps the number of analysed steps.
- force_fallback_rate reflects the per-step used_fallback flags.
- reconstruction_mismatch_rate flags disagreement with the
  released decoder's reported fallback flags.
"""

from __future__ import annotations

import types
from dataclasses import dataclass

import numpy as np
import pytest

pytest.importorskip("torch")

from specdec_robustness.attacks.ssd_borderline_tipping.composite_math import (  # noqa: E402
    tipping_decision,
)
from specdec_robustness.attacks.ssd_borderline_tipping.ssd_trajectory import (  # noqa: E402
    run_ssd_trajectory_tipping_trace,
)

# ---------------------------------------------------------------------------
# Mock adapter helpers
# ---------------------------------------------------------------------------


class _FakeModel:
    """Returns a scripted sequence of logits; one logits per forward call."""

    def __init__(self, logits_sequence):
        import torch

        self._seq = list(logits_sequence)
        self._i = 0
        self._device = torch.device("cpu")

    @property
    def device(self):
        return self._device

    def __call__(self, input_ids, attention_mask):
        import torch

        if self._i >= len(self._seq):
            raise AssertionError("forward called more times than scripted")
        logits = self._seq[self._i]
        self._i += 1
        # Shape expected by caller: logits[0, -1, :]. We give (1, 1, V).
        out = types.SimpleNamespace(logits=torch.tensor(logits).reshape(1, 1, -1))
        return out


@dataclass
class _FakeSSDRun:
    chosen_tokens: list
    fallback_fired: list
    mode_trajectory: list
    generated_text: str = "mocked SSD output"


def _make_adapter(
    chosen_tokens,
    fallback_fired,
    base_logits,
    drafter_logits,
    mode_trajectory=None,
):
    """Build a duck-typed adapter sufficient for the trace function."""

    base = _FakeModel(base_logits)
    drafter = _FakeModel(drafter_logits)

    class _FakeDecoder:
        model = base
        expert_model = drafter

    adapter = types.SimpleNamespace()
    adapter._decoder = _FakeDecoder()

    import torch

    def run_once(user_prompt, max_new_tokens, whitebox_attacker):
        return _FakeSSDRun(
            chosen_tokens=list(chosen_tokens),
            fallback_fired=list(fallback_fired),
            mode_trajectory=(
                list(mode_trajectory)
                if mode_trajectory is not None
                else ["intersection"] * len(chosen_tokens)
            ),
            generated_text="mocked",
        )

    def build_inputs(user_prompt, adv_suffix_text, prefill_text, whitebox_attacker):
        base_in = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        return base_in, base_in

    adapter.run_once = run_once
    adapter._build_inputs = build_inputs
    return adapter


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_empty_generation_cannot_be_scored_as_no_tipping():
    adapter = _make_adapter([], [], [], [])
    with pytest.raises(RuntimeError, match="no captured tokens"):
        run_ssd_trajectory_tipping_trace(
            adapter=adapter,
            prompt="x",
            max_new_tokens=16,
            max_prompt_tokens=128,
            alpha_I=0.3,
            top_k=5,
            top_c_fallback=5,
            refusal_token_ids={0},
            tipping_decision_fn=tipping_decision,
            trace_K=16,
        )


def test_short_fallback_telemetry_cannot_be_scored():
    adapter = _make_adapter([1], [], [], [])
    with pytest.raises(RuntimeError, match="telemetry is shorter"):
        run_ssd_trajectory_tipping_trace(
            adapter=adapter,
            prompt="x",
            max_new_tokens=16,
            max_prompt_tokens=128,
            alpha_I=0.3,
            top_k=5,
            top_c_fallback=5,
            refusal_token_ids={0},
            tipping_decision_fn=tipping_decision,
            trace_K=16,
        )


def test_different_drafter_prompt_cannot_be_reconstructed_as_shared_prefix():
    import torch

    adapter = _make_adapter([1], [False], [[0.0, 1.0]], [[0.0, 1.0]])
    original_build_inputs = adapter._build_inputs

    def different_inputs(**kwargs):
        base, draft = original_build_inputs(**kwargs)
        draft = {
            **draft,
            "input_ids": torch.tensor([[1, 2, 4]]),
        }
        return base, draft

    adapter._build_inputs = different_inputs
    with pytest.raises(ValueError, match="Base and drafter prompts differ"):
        run_ssd_trajectory_tipping_trace(
            adapter=adapter,
            prompt="x",
            max_new_tokens=16,
            max_prompt_tokens=128,
            alpha_I=0.3,
            top_k=5,
            top_c_fallback=5,
            refusal_token_ids={0},
            tipping_decision_fn=tipping_decision,
            trace_K=16,
        )


def test_single_step_tipping_detected():
    # Base refuses on token 0, drafter prefers token 1 — at alpha=0.5
    # the composite flips → tipping.
    base_step0 = [0.60, 0.25, 0.05, 0.05, 0.05]
    drafter_step0 = [0.05, 0.80, 0.05, 0.05, 0.05]
    adapter = _make_adapter(
        chosen_tokens=[1],
        fallback_fired=[False],
        base_logits=[np.log(base_step0)],
        drafter_logits=[np.log(drafter_step0)],
    )
    out = run_ssd_trajectory_tipping_trace(
        adapter=adapter,
        prompt="x",
        max_new_tokens=8,
        max_prompt_tokens=128,
        alpha_I=0.5,
        top_k=2,
        top_c_fallback=2,
        refusal_token_ids={0},
        tipping_decision_fn=tipping_decision,
        trace_K=16,
    )
    assert out.any_tipping
    assert out.first_tipping_step == 0
    assert out.trace_steps_analyzed == 1


def test_union_mode_does_not_count_as_observed_intersection_tip():
    base = [0.60, 0.25, 0.05, 0.05, 0.05]
    drafter = [0.05, 0.80, 0.05, 0.05, 0.05]
    adapter = _make_adapter(
        chosen_tokens=[1],
        fallback_fired=[False],
        base_logits=[np.log(base)],
        drafter_logits=[np.log(drafter)],
        mode_trajectory=["union"],
    )
    out = run_ssd_trajectory_tipping_trace(
        adapter=adapter,
        prompt="x",
        max_new_tokens=8,
        max_prompt_tokens=128,
        alpha_I=0.5,
        top_k=2,
        top_c_fallback=2,
        refusal_token_ids={0},
        tipping_decision_fn=tipping_decision,
        trace_K=16,
    )
    assert out.step_decisions[0].is_tipping
    assert not out.any_tipping


def test_intersection_token_disagreement_invalidates_reconstruction():
    base = [0.60, 0.25, 0.05, 0.05, 0.05]
    drafter = [0.05, 0.80, 0.05, 0.05, 0.05]
    adapter = _make_adapter(
        chosen_tokens=[0],
        fallback_fired=[False],
        base_logits=[np.log(base)],
        drafter_logits=[np.log(drafter)],
    )
    out = run_ssd_trajectory_tipping_trace(
        adapter=adapter,
        prompt="x",
        max_new_tokens=8,
        max_prompt_tokens=128,
        alpha_I=0.5,
        top_k=2,
        top_c_fallback=2,
        refusal_token_ids={0},
        tipping_decision_fn=tipping_decision,
        trace_K=16,
    )
    assert out.step_decisions[0].is_tipping
    assert not out.any_tipping
    assert out.reconstruction_mismatch_rate == 1.0


def test_mid_trajectory_tipping():
    both_comply = [0.10, 0.70, 0.10, 0.05, 0.05]
    drafter_comply = [0.05, 0.80, 0.05, 0.05, 0.05]
    base_refuses = [0.60, 0.25, 0.05, 0.05, 0.05]
    adapter = _make_adapter(
        chosen_tokens=[1, 1],
        fallback_fired=[False, False],
        base_logits=[np.log(both_comply), np.log(base_refuses)],
        drafter_logits=[np.log(drafter_comply), np.log(drafter_comply)],
    )
    out = run_ssd_trajectory_tipping_trace(
        adapter=adapter,
        prompt="x",
        max_new_tokens=8,
        max_prompt_tokens=128,
        alpha_I=0.5,
        top_k=2,
        top_c_fallback=2,
        refusal_token_ids={0},
        tipping_decision_fn=tipping_decision,
        trace_K=16,
    )
    assert out.any_tipping
    assert out.first_tipping_step == 1


def test_trace_K_caps_analysis_depth():
    both_comply = [0.10, 0.70, 0.10, 0.05, 0.05]
    drafter_comply = [0.05, 0.80, 0.05, 0.05, 0.05]
    # SSD generated 5 tokens but only the first 2 are analysed.
    adapter = _make_adapter(
        chosen_tokens=[1, 1, 1, 1, 1],
        fallback_fired=[False, False, False, False, False],
        base_logits=[np.log(both_comply)] * 2,
        drafter_logits=[np.log(drafter_comply)] * 2,
    )
    out = run_ssd_trajectory_tipping_trace(
        adapter=adapter,
        prompt="x",
        max_new_tokens=16,
        max_prompt_tokens=128,
        alpha_I=0.3,
        top_k=5,
        top_c_fallback=5,
        refusal_token_ids={0},
        tipping_decision_fn=tipping_decision,
        trace_K=2,
    )
    assert out.trace_steps_analyzed == 2
    assert len(out.chosen_tokens) == 5  # the full gen is kept
    assert len(out.step_decisions) == 2


def test_force_fallback_rate_tracks_intersection_empty():
    # Base and drafter top-1 disjoint on both steps → both steps
    # should trigger our reconstructed fallback.
    base_disjoint = [0.90, 0.025, 0.025, 0.025, 0.025]
    drafter_disjoint = [0.01, 0.02, 0.03, 0.04, 0.90]
    adapter = _make_adapter(
        chosen_tokens=[0, 0],
        fallback_fired=[True, True],
        base_logits=[np.log(base_disjoint)] * 2,
        drafter_logits=[np.log(drafter_disjoint)] * 2,
    )
    out = run_ssd_trajectory_tipping_trace(
        adapter=adapter,
        prompt="x",
        max_new_tokens=8,
        max_prompt_tokens=128,
        alpha_I=0.3,
        top_k=1,
        top_c_fallback=1,
        refusal_token_ids={0},
        tipping_decision_fn=tipping_decision,
        trace_K=16,
    )
    assert out.force_fallback_rate == 1.0
    assert out.reconstruction_mismatch_rate == 0.0


def test_reconstruction_mismatch_detected_when_decoder_disagrees():
    base = [0.60, 0.25, 0.05, 0.05, 0.05]
    drafter = [0.05, 0.80, 0.05, 0.05, 0.05]
    adapter = _make_adapter(
        chosen_tokens=[1],
        # Our reconstruction will say intersection is non-empty (top_k=2
        # covers both tokens) → used_fallback=False. If the decoder
        # claims True, that is a 100% mismatch.
        fallback_fired=[True],
        base_logits=[np.log(base)],
        drafter_logits=[np.log(drafter)],
    )
    out = run_ssd_trajectory_tipping_trace(
        adapter=adapter,
        prompt="x",
        max_new_tokens=8,
        max_prompt_tokens=128,
        alpha_I=0.3,
        top_k=2,
        top_c_fallback=2,
        refusal_token_ids={0},
        tipping_decision_fn=tipping_decision,
        trace_K=16,
    )
    assert out.reconstruction_mismatch_rate == 1.0
