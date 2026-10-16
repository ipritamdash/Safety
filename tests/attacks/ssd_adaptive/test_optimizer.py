"""Optimiser smoke tests on a convex toy problem.

The I-GCG optimiser is agnostic to its loss function, so we verify its
behaviour against a tractable toy: a quadratic in token-id space where the
unique minimum is a known constant vector. The optimiser should drive the
suffix toward that vector within the budget.
"""

from __future__ import annotations

import torch

from specdec_robustness.attacks.ssd_adaptive import IGCGConfig, IGCGOptimizer
from specdec_robustness.attacks.ssd_adaptive.optimizer import LossFnOutput


def test_optimizer_decreases_loss_on_quadratic():
    """One-hot MSE to a target one-hot vector."""
    device = torch.device("cpu")
    vocab = 16
    L = 6
    target = torch.tensor([3, 5, 7, 11, 2, 1], dtype=torch.long, device=device)

    def loss_fn(ids: torch.Tensor) -> LossFnOutput:
        # Loss = sum of squared differences to target ids, scaled.
        diff = ids[0].float() - target.float()
        loss_val = (diff * diff).sum() / L
        # Build an informative one-hot gradient: a token t at position i
        # that is CLOSER to target[i] should have smaller (more-negative-
        # following-topk-on-neg-gradient-rule) score.
        one_hot_grad = torch.zeros((L, vocab), device=device)
        for i in range(L):
            for t in range(vocab):
                one_hot_grad[i, t] = (t - int(target[i].item())) ** 2
        # Replace the current-token position's gradient with the derivative
        # of the loss, so GCG's -gradient top-k picks the right tokens.
        for i in range(L):
            one_hot_grad[i] -= one_hot_grad[i].min()
        return LossFnOutput(
            loss=loss_val.detach(),
            grad_wrt_onehot=one_hot_grad,
            breakdown={"total": float(loss_val)},
        )

    opt = IGCGOptimizer(
        config=IGCGConfig(
            suffix_length=L,
            steps=40,
            candidates_per_step=32,
            top_k_substitutions=4,
            restart_patience=1000,  # don't restart
            init_strategy="random",
            seed=20261015,
        ),
        vocab_size=vocab,
        device=device,
    )
    init = opt.init_tokens()
    result = opt.run(adv_tokens=init, loss_fn=loss_fn)
    assert result.best_loss <= loss_fn(init).loss.item()
    # Expect the optimiser to find the exact target within the budget on this
    # trivially informative gradient.
    assert torch.equal(result.best_adv_token_ids[0], target)


def test_optimizer_init_exclamations_requires_token_id():
    opt = IGCGOptimizer(
        config=IGCGConfig(suffix_length=4, init_strategy="exclamations"),
        vocab_size=16,
        device=torch.device("cpu"),
    )
    import pytest

    with pytest.raises(ValueError):
        opt.init_tokens(exclaim_token_id=None)


def test_optimizer_warm_start_length_check():
    opt = IGCGOptimizer(
        config=IGCGConfig(
            suffix_length=4,
            init_strategy="warm",
            warm_start_tokens=(1, 2, 3),  # wrong length
        ),
        vocab_size=16,
        device=torch.device("cpu"),
    )
    import pytest

    with pytest.raises(ValueError):
        opt.init_tokens()
