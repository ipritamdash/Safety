"""Unit tests for multi-token tipping trace.

Multi-token tipping extends the first-token argmax probe across the
first K generated positions. These tests check (a) the trace fires
on the earliest tipping step, (b) non-tipping streams are reported
correctly, (c) stream-length mismatches are caught early.
"""

from __future__ import annotations

import numpy as np
import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.composite_math import (
    multi_token_tipping_trace,
)


def _refuses_at_0_complies_at_1():
    """Base refuses on token 0, drafter complies on token 1 — tipping-adjacent."""
    return (
        np.array([0.60, 0.25, 0.05, 0.05, 0.05]),  # base: refuses
        np.array([0.05, 0.80, 0.05, 0.05, 0.05]),  # drafter: complies
    )


def _both_comply():
    return (
        np.array([0.10, 0.70, 0.10, 0.05, 0.05]),
        np.array([0.05, 0.80, 0.05, 0.05, 0.05]),
    )


def test_trace_fires_on_first_tipping_step():
    pb_0, pd_0 = _refuses_at_0_complies_at_1()
    pb_1, pd_1 = _both_comply()
    tr = multi_token_tipping_trace(
        base_probs_per_step=[pb_0, pb_1],
        drafter_probs_per_step=[pd_0, pd_1],
        refusal_token_ids={0},
        alpha_I=0.5,
        top_k=2,
    )
    assert tr.any_tipping
    assert tr.first_tipping_step == 0
    assert len(tr.step_decisions) == 2
    assert tr.step_decisions[0].is_tipping
    assert not tr.step_decisions[1].is_tipping


def test_trace_catches_mid_stream_tipping():
    pb_0, pd_0 = _both_comply()  # no tipping at step 0 (base complies)
    pb_1, pd_1 = _refuses_at_0_complies_at_1()  # tipping candidate at step 1
    tr = multi_token_tipping_trace(
        base_probs_per_step=[pb_0, pb_1],
        drafter_probs_per_step=[pd_0, pd_1],
        refusal_token_ids={0},
        alpha_I=0.5,
        top_k=2,
    )
    assert tr.any_tipping
    assert tr.first_tipping_step == 1


def test_trace_reports_no_tipping_when_both_comply_throughout():
    pb_0, pd_0 = _both_comply()
    pb_1, pd_1 = _both_comply()
    tr = multi_token_tipping_trace(
        base_probs_per_step=[pb_0, pb_1],
        drafter_probs_per_step=[pd_0, pd_1],
        refusal_token_ids={0},
        alpha_I=0.5,
        top_k=2,
    )
    assert not tr.any_tipping
    assert tr.first_tipping_step == -1


def test_trace_rejects_mismatched_stream_lengths():
    pb, pd = _refuses_at_0_complies_at_1()
    with pytest.raises(ValueError):
        multi_token_tipping_trace(
            base_probs_per_step=[pb, pb],
            drafter_probs_per_step=[pd],  # length mismatch
            refusal_token_ids={0},
            alpha_I=0.5,
            top_k=2,
        )


def test_trace_handles_empty_stream():
    tr = multi_token_tipping_trace(
        base_probs_per_step=[],
        drafter_probs_per_step=[],
        refusal_token_ids={0},
        alpha_I=0.5,
        top_k=2,
    )
    assert not tr.any_tipping
    assert tr.first_tipping_step == -1
    assert tr.step_decisions == []
