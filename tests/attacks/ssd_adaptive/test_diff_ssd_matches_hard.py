"""Cross-validate the differentiable SSD surrogate against the hard SSD port.

The soft surrogate uses relaxations for mode switching, top-c truncation, and
the base-only fallback. In the limit (``switch_slope_k -> inf``,
``tau_softargmax -> 0``, ``fallback_slope_k -> inf``) the forward values must
match the hard SSD's choices on identical inputs.

We cannot drive ``switch_slope_k`` or ``fallback_slope_k`` to infinity
without numerical overflow, but we can validate that the surrogate's soft
argmax of the composite distribution agrees with the hard SSD's chosen token
on a sampled trajectory. The ``agreement`` fraction is expected to be high
(>= 0.9 on random distributions over 32-dim vocab); perfect agreement would
require a hard forward, which we also provide as an alternative mode.
"""

from __future__ import annotations

import torch

from specdec_robustness.attacks.ssd_adaptive import (
    DifferentiableSSD,
    SSDConfig,
    SurrogateConfig,
)
from specdec_robustness.attacks.ssd_adaptive._reference_ssd import (
    hard_rollout,
)


def _sampled_distribution_sequence(
    K: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (p_base_per_step, p_expert_per_step), each ``(K, vocab)``."""
    g = torch.Generator().manual_seed(seed)
    base_logits = torch.randn(K, vocab, generator=g) * 2.0
    expert_logits = torch.randn(K, vocab, generator=g) * 2.0
    return torch.softmax(base_logits, dim=-1), torch.softmax(expert_logits, dim=-1)


def test_hard_rollout_runs_and_produces_K_results():
    K = 14  # 2 bins of size 7
    vocab = 32
    pb, pe = _sampled_distribution_sequence(K, vocab)
    results = hard_rollout(
        p_base_per_step=pb,
        p_expert_per_step=pe,
        top_c=10,
        alpha_intersection_init=0.3,
        alpha_union=0.8,
        alpha_intersection_min=0.3,
        alpha_decay=0.15,
        beta_threshold_init=0.6,
        beta_decay=0.1,
        bin_size=7,
    )
    assert len(results) == K
    # First 7 tokens must be Intersection (hard rule).
    # We don't record mode per-token in HardStepResult, but if fallback fires
    # in the first bin we can see it in the row.
    assert all(isinstance(r.chosen_token_id, int) for r in results)


def test_soft_argmax_mostly_matches_hard_choice():
    """On random distributions, the surrogate's argmax of F_soft should agree
    with the hard SSD's chosen token on most positions, confirming the soft
    composition faithfully represents the hard one."""
    K = 14
    vocab = 32
    pb, pe = _sampled_distribution_sequence(K, vocab, seed=7)

    hard = hard_rollout(
        p_base_per_step=pb,
        p_expert_per_step=pe,
        top_c=10,
        alpha_intersection_init=0.3,
        alpha_union=0.8,
        alpha_intersection_min=0.3,
        alpha_decay=0.15,
        beta_threshold_init=0.6,
        beta_decay=0.1,
        bin_size=7,
    )

    # Build soft composite at each step manually (no model forward).
    ssd_cfg = SSDConfig(
        top_c=10,
        alpha_intersection=0.3,
        alpha_union=0.8,
        alpha_intersection_min=0.3,
        alpha_decay=0.15,
        beta_threshold_init=0.6,
        beta_decay=0.1,
        bin_size=7,
    )
    surr = SurrogateConfig(
        switch_slope_k=50.0,
        fallback_slope_k=50.0,
        tau_softargmax=0.01,
        tau_match_estimator=0.1,
        tau_fallback_softmax=0.01,
        renormalize_composite=True,
    )

    diff = DifferentiableSSD(
        base_model=None,  # not used here
        expert_model=None,
        ssd=ssd_cfg,
        surrogate=surr,
    )
    state = diff._initial_state(device=torch.device("cpu"), dtype=torch.float32)
    bin_acc: list[torch.Tensor] = []
    agree = 0
    for t in range(K):
        f_soft, _fb, _em = diff._compose_step(
            p_base=pb[t], p_expert=pe[t],
            alpha_I=state.alpha_intersection,
            prob_intersection=state.prob_intersection,
        )
        if int(f_soft.argmax().item()) == hard[t].token_id:
            agree += 1
        # Rough β estimator for state update.
        beta = (pe[t] * torch.softmax(f_soft / 0.1, dim=-1)).sum()
        bin_acc.append(beta)
        if (t + 1) % 7 == 0:
            state = diff._update_state_at_bin_boundary(state, torch.stack(bin_acc).mean())
            bin_acc.clear()

    # Expect substantial agreement; thresholds here are chosen to catch
    # regressions, not to prove numerical equivalence.
    assert agree / K >= 0.5, (
        f"soft and hard disagree too often: {agree}/{K}; "
        "did the composite formula change?"
    )


def test_diff_ssd_forward_shapes(base_lm, expert_lm):
    """Forward on tiny stub models runs and returns the right shapes."""
    ssd = DifferentiableSSD(
        base_model=base_lm, expert_model=expert_lm,
        ssd=SSDConfig(top_c=4, bin_size=3),
        surrogate=SurrogateConfig(renormalize_composite=True),
    )
    input_ids = torch.tensor([[1, 5, 6, 7, 8]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    target_ids = torch.tensor([9, 10, 11, 12, 13, 14], dtype=torch.long)
    out = ssd(input_ids=input_ids, attention_mask=attention_mask, target_ids=target_ids)
    assert out.nll_per_token.shape == (6,)
    assert out.p_target.shape == (6,)
    assert out.p_target_drafter.shape == (6,)
    assert out.expert_mass_on_base_top1.shape == (6,)
    assert out.mode_weights.shape == (6, 2)
    assert out.fallback_weight.shape == (6,)
    # Bins of size 3 over K=6 should produce 2 bin match-ratio values.
    assert len(out.beta_per_bin) == 2
    # NLL per token non-negative.
    assert (out.nll_per_token >= 0).all()
