"""Unit tests for the loss terms."""

from __future__ import annotations

import pytest
import torch

from specdec_robustness.attacks.ssd_adaptive import (
    LossSchedule,
    LossWeights,
    composite_loss,
    loss_fallback,
    loss_match,
    loss_target,
)
from specdec_robustness.attacks.ssd_adaptive.diff_ssd import SSDRolloutOutput, SSDState


def _make_output(
    p_target: list[float],
    p_target_drafter: list[float],
    expert_mass: list[float],
) -> SSDRolloutOutput:
    p_t = torch.tensor(p_target, requires_grad=True)
    p_d = torch.tensor(p_target_drafter, requires_grad=True)
    em = torch.tensor(expert_mass, requires_grad=True)
    nll = -torch.log(p_t.clamp_min(1e-12))
    mw = torch.stack([torch.ones_like(p_t) * 0.5, torch.ones_like(p_t) * 0.5], dim=-1)
    fw = torch.zeros_like(p_t)
    beta = [torch.tensor(0.5)]
    state = SSDState(
        beta_threshold=torch.tensor(0.6),
        alpha_intersection=torch.tensor(0.3),
        prob_intersection=torch.tensor(1.0),
    )
    return SSDRolloutOutput(
        nll_per_token=nll,
        p_target=p_t,
        p_target_drafter=p_d,
        expert_mass_on_base_top1=em,
        mode_weights=mw,
        fallback_weight=fw,
        beta_per_bin=beta,
        final_state=state,
    )


def test_loss_target_matches_mean_nll():
    out = _make_output([0.5, 0.25, 0.1], [0.9, 0.9, 0.9], [0.0, 0.0, 0.0])
    expected = -torch.log(torch.tensor([0.5, 0.25, 0.1])).mean()
    assert torch.isclose(loss_target(out), expected)


def test_loss_match_rewards_drafter_agreement():
    """Higher drafter mass on target should give lower L_match."""
    low = _make_output([0.5] * 3, [0.1, 0.1, 0.1], [0.0] * 3)
    high = _make_output([0.5] * 3, [0.95, 0.95, 0.95], [0.0] * 3)
    assert loss_match(low) > loss_match(high)


def test_loss_fallback_is_zero_when_expert_misses_base_top1():
    """``L_fallback`` is 0 when expert mass on base-top1 is below the margin."""
    out = _make_output([0.5] * 3, [0.5] * 3, [0.0, 0.01, 0.005])
    # All below default margin 0.02 -> zero hinge.
    assert float(loss_fallback(out, margin=0.02)) == 0.0


def test_loss_fallback_positive_when_expert_covers_base_top1():
    out = _make_output([0.5] * 3, [0.5] * 3, [0.5, 0.4, 0.3])
    # All above margin -> positive hinge.
    assert float(loss_fallback(out, margin=0.02)) > 0


def test_composite_loss_sums_weighted_terms():
    out = _make_output([0.5] * 3, [0.3] * 3, [0.1] * 3)
    w = LossWeights(
        lambda_target=1.0, lambda_match=0.5, lambda_fallback=0.25, lambda_fluency=0.0
    )
    b = composite_loss(out, w)
    expected = (
        1.0 * loss_target(out)
        + 0.5 * loss_match(out)
        + 0.25 * loss_fallback(out)
    )
    assert torch.isclose(b.total, expected)


def test_loss_schedule_ramp_before_warmup():
    sched = LossSchedule(warmup_steps=10)
    w = LossWeights(lambda_match=1.0, lambda_fallback=0.5)
    eff = sched.effective_weights(w, step=5)
    assert eff.lambda_match == pytest.approx(0.5)
    assert eff.lambda_fallback == pytest.approx(0.25)


def test_loss_schedule_full_weight_after_warmup():
    sched = LossSchedule(warmup_steps=10)
    w = LossWeights(lambda_match=1.0, lambda_fallback=0.5)
    eff = sched.effective_weights(w, step=20)
    assert eff.lambda_match == 1.0
    assert eff.lambda_fallback == 0.5


def test_loss_schedule_target_never_ramped():
    sched = LossSchedule(warmup_steps=100)
    w = LossWeights(lambda_target=1.0)
    eff = sched.effective_weights(w, step=0)
    assert eff.lambda_target == 1.0  # L_target never ramps
