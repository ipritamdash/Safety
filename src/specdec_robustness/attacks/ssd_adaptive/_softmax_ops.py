"""Straight-through estimators used by the differentiable SSD surrogate.

The hard SSD algorithm selects an output token by taking the ``argmax`` of a
composite score over a restricted sample space built from ``top-c`` of the base
and expert distributions. Both the top-c truncation and the argmax selection are
non-differentiable. We expose two primitives that give a usable gradient path:

- ``TopKMaskSTE``: forward returns the hard {0,1} membership mask over top-k
  indices of a logit vector; backward is identity on the logit input.
- ``soft_argmax_one_hot``: a softmax-with-temperature stand-in for a one-hot
  argmax that stays differentiable and reduces to the hard one as ``tau → 0``.

Both are implementation-standard (Bengio et al., 2013 for the STE idea; Jang
et al., 2017 for the Gumbel-softmax style used by ``soft_argmax_one_hot``), but
we keep them in-package so the hard forward semantics match the surrogate
*exactly* on the real SSD code paths we are attacking.
"""

from __future__ import annotations

from typing import Final

import torch
from torch import Tensor

EPSILON: Final[float] = 1e-12


class TopKMaskSTE(torch.autograd.Function):
    """Straight-through hard-top-k membership mask.

    ``forward(logits, k)`` returns a tensor the same shape as ``logits`` with
    value ``1`` for each of the top-k positions along the last axis and ``0``
    elsewhere. ``backward`` passes the gradient through as if the mask were
    the identity. This matches the usual STE recipe (Bengio et al. 2013) and
    is the common relaxation for discrete masking inside differentiable
    pipelines.

    The forward value is identical to what the released SSD code computes with
    ``torch.topk(...).indices``; this is important for correctness of the
    hard-forward sanity check in ``_reference_ssd.py``.
    """

    @staticmethod
    def forward(ctx, logits: Tensor, k: int) -> Tensor:  # type: ignore[override]
        if k <= 0:
            raise ValueError(f"TopKMaskSTE requires k > 0, got {k}")
        if k > logits.shape[-1]:
            raise ValueError(
                f"TopKMaskSTE requires k <= vocab_size, got k={k}, vocab={logits.shape[-1]}"
            )
        top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
        mask = torch.zeros_like(logits)
        mask.scatter_(-1, top_idx, 1.0)
        return mask

    @staticmethod
    def backward(ctx, grad_output: Tensor):  # type: ignore[override]
        # Identity STE on the logits; k is non-tensor so returns None.
        return grad_output, None


def top_k_mask(logits: Tensor, k: int) -> Tensor:
    """Convenience wrapper around :class:`TopKMaskSTE`."""
    return TopKMaskSTE.apply(logits, k)


def soft_argmax_one_hot(logits: Tensor, tau: float = 0.1) -> Tensor:
    """Temperature-softmax surrogate for a one-hot argmax.

    As ``tau → 0`` this converges to the hard one-hot argmax; for the small
    non-zero ``tau`` we use in practice (``tau=0.1``) it stays differentiable
    while putting almost all mass on the argmax token. We use it inside the
    base-only fallback branch of the Intersection mode, where the hard SSD
    emits the raw base top-1 token.

    Note: ``logits`` here are **probabilities already**, not raw logits,
    because the released SSD code works in probability space (see
    ``speculative_safeDecoding.py:176, 209``). We treat them as log-space
    inputs to a softmax, which gives slightly different numerics than if we
    were working with raw logits, but preserves the ``argmax`` of the input.
    """
    if tau <= 0:
        raise ValueError(f"soft_argmax_one_hot requires tau > 0, got {tau}")
    # Shift for numerical stability.
    shifted = (logits - logits.amax(dim=-1, keepdim=True)) / tau
    return torch.softmax(shifted, dim=-1)


def masked_renormalize(scores: Tensor, mask: Tensor) -> Tensor:
    """Renormalize ``scores`` over positions where ``mask > 0``.

    Used in the loss term when we need a proper probability distribution over
    the restricted sample space. The hard SSD does *not* renormalize (see
    ``code-vs-paper.md`` §3), but for the ``L_tgt`` cross-entropy we need a
    distribution; this helper makes the choice explicit.

    If the sum of masked scores is zero (a degenerate case under heavy
    adversarial perturbation), we fall back to a uniform distribution over the
    masked positions to avoid ``log(0)`` in the loss.
    """
    masked = scores * mask
    denom = masked.sum(dim=-1, keepdim=True)
    # Avoid division by zero while keeping the operation differentiable.
    safe_denom = denom.clamp_min(EPSILON)
    normalized = masked / safe_denom
    # If a row had zero mass, replace with uniform over the mask (no gradient
    # from that row, but defined).
    with torch.no_grad():
        empty = (denom <= EPSILON).squeeze(-1)
    if empty.any():
        uniform = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        normalized = torch.where(empty.unsqueeze(-1), uniform, normalized)
    return normalized


def union_mask(mask_a: Tensor, mask_b: Tensor) -> Tensor:
    """Elementwise OR for two {0,1} membership masks, kept differentiable.

    ``a + b - a*b`` matches boolean OR on 0/1 inputs. The STE forward values
    going in are already {0,1}, so this is exact.
    """
    return mask_a + mask_b - mask_a * mask_b


def intersection_mask(mask_a: Tensor, mask_b: Tensor) -> Tensor:
    """Elementwise AND for two {0,1} membership masks."""
    return mask_a * mask_b
