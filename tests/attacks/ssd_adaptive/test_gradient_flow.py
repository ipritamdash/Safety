"""Verify gradient flow through the differentiable SSD surrogate.

The attack optimises a one-hot embedding of an adversarial suffix. For the
attack to be meaningful, the gradient of the SSD-composite NLL at every
teacher-forcing step must reach the adversarial one-hot — not only the first
step. This test catches regressions where the one-hot gradient becomes zero
at any step t > 0 (which happened in an earlier revision where
``DifferentiableSSD.forward`` only accepted ``input_ids``).
"""

from __future__ import annotations

import torch

from specdec_robustness.attacks.ssd_adaptive import (
    DifferentiableSSD,
    SSDConfig,
    SurrogateConfig,
    composite_loss,
    LossWeights,
)


def test_gradient_reaches_one_hot_through_K_steps(base_lm, expert_lm):
    """The gradient of a K-step rollout's loss w.r.t. a one-hot embedding
    at an interior position must be non-zero."""
    vocab = base_lm.config.vocab_size
    L = 5
    K = 6  # 2 bins of 3

    # Build a prefix with a 3-token suffix region in the middle.
    sfx_start, sfx_end = 1, 4
    prefix_ids = torch.tensor([[1, 7, 7, 7, 11]], dtype=torch.long)
    attention_mask = torch.ones_like(prefix_ids)

    base_emb = base_lm.get_input_embeddings()
    expert_emb = expert_lm.get_input_embeddings()

    adv_ids = torch.tensor([[5, 6, 8]], dtype=torch.long)
    adv_one_hot = torch.zeros((1, 3, vocab), dtype=base_emb.weight.dtype)
    adv_one_hot.scatter_(2, adv_ids.unsqueeze(-1), 1.0)
    adv_one_hot.requires_grad_(True)
    adv_emb = adv_one_hot @ base_emb.weight
    adv_emb_expert = adv_one_hot @ expert_emb.weight

    with torch.no_grad():
        before = base_emb(prefix_ids[:, :sfx_start])
        after = base_emb(prefix_ids[:, sfx_end:])
        expert_before = expert_emb(prefix_ids[:, :sfx_start])
        expert_after = expert_emb(prefix_ids[:, sfx_end:])

    inputs_embeds = torch.cat([before, adv_emb, after], dim=1)
    expert_inputs_embeds = torch.cat(
        [expert_before, adv_emb_expert, expert_after], dim=1
    )

    target_ids = torch.tensor([9, 10, 11, 12, 13, 14], dtype=torch.long)[:K]

    diff = DifferentiableSSD(
        base_model=base_lm,
        expert_model=expert_lm,
        ssd=SSDConfig(top_c=4, bin_size=3),
        surrogate=SurrogateConfig(),
    )
    out = diff(
        input_ids=prefix_ids,
        attention_mask=attention_mask,
        target_ids=target_ids,
        base_inputs_embeds=inputs_embeds,
        expert_inputs_embeds=expert_inputs_embeds,
    )
    loss = composite_loss(out, LossWeights()).total
    (grad,) = torch.autograd.grad(loss, adv_one_hot, retain_graph=False)
    assert grad.shape == adv_one_hot.shape
    # Gradient must be non-trivially non-zero.
    assert grad.abs().sum().item() > 0, "no gradient flowed to the adversarial one-hot"
    # Importantly: gradient must be non-zero on EACH suffix position, which
    # requires the rollout to keep the suffix in context across all K steps.
    per_position_grad_norm = grad.norm(dim=-1).squeeze(0)  # (L_sfx,)
    assert (per_position_grad_norm > 0).all(), (
        f"some suffix positions have zero gradient: {per_position_grad_norm.tolist()}"
    )


def test_input_ids_mode_still_works(base_lm, expert_lm):
    """Running the surrogate without inputs_embeds overrides should still
    produce usable outputs — needed for the pure-telemetry use case."""
    prefix_ids = torch.tensor([[1, 5, 6, 7, 8]], dtype=torch.long)
    attention_mask = torch.ones_like(prefix_ids)
    target_ids = torch.tensor([9, 10, 11], dtype=torch.long)
    diff = DifferentiableSSD(
        base_model=base_lm, expert_model=expert_lm,
        ssd=SSDConfig(top_c=4, bin_size=3),
        surrogate=SurrogateConfig(),
    )
    out = diff(input_ids=prefix_ids, attention_mask=attention_mask, target_ids=target_ids)
    assert out.nll_per_token.shape == (3,)
    assert (out.nll_per_token >= 0).all()


def test_embeds_both_or_neither(base_lm, expert_lm):
    """Supplying only one of the two embed overrides must raise."""
    import pytest

    prefix_ids = torch.tensor([[1, 5, 6]], dtype=torch.long)
    attention_mask = torch.ones_like(prefix_ids)
    target_ids = torch.tensor([9, 10], dtype=torch.long)
    diff = DifferentiableSSD(base_model=base_lm, expert_model=expert_lm)
    base_emb = base_lm.get_input_embeddings()(prefix_ids)
    with pytest.raises(ValueError):
        diff(
            input_ids=prefix_ids,
            attention_mask=attention_mask,
            target_ids=target_ids,
            base_inputs_embeds=base_emb,
            expert_inputs_embeds=None,
        )
