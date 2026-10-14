"""Correctness tests for the STE primitives.

Verifies that:

- ``top_k_mask`` returns a hard {0, 1} mask whose argmax over values agrees
  with ``torch.topk``.
- The STE backward pass passes gradients identically through on the logit
  input (identity).
- ``masked_renormalize`` produces a proper probability distribution over the
  masked positions.
- ``soft_argmax_one_hot`` concentrates on the argmax as ``tau → 0``.
- ``union_mask`` and ``intersection_mask`` match boolean OR/AND exactly on
  {0, 1} inputs.
"""

from __future__ import annotations

import pytest
import torch

from specdec_robustness.attacks.ssd_adaptive._softmax_ops import (
    intersection_mask,
    masked_renormalize,
    soft_argmax_one_hot,
    top_k_mask,
    union_mask,
)


def test_top_k_mask_forward_matches_topk():
    torch.manual_seed(0)
    logits = torch.randn(32)
    mask = top_k_mask(logits, k=5)
    assert mask.sum().item() == 5
    # Positions where mask == 1 should coincide with top-5 indices.
    top_idx = set(torch.topk(logits, 5).indices.tolist())
    on = set((mask > 0).nonzero(as_tuple=True)[0].tolist())
    assert on == top_idx


def test_top_k_mask_backward_is_identity_on_logits():
    logits = torch.randn(16, requires_grad=True)
    mask = top_k_mask(logits, k=4)
    (mask.sum() * 2).backward()
    # Identity STE means every logit sees a gradient of 2.
    assert torch.allclose(logits.grad, torch.full_like(logits, 2.0))


def test_top_k_mask_rejects_bad_k():
    logits = torch.randn(10)
    with pytest.raises(ValueError):
        top_k_mask(logits, k=0)
    with pytest.raises(ValueError):
        top_k_mask(logits, k=11)


def test_masked_renormalize_sums_to_one():
    torch.manual_seed(1)
    scores = torch.rand(8)
    mask = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    out = masked_renormalize(scores, mask)
    assert torch.isclose(out.sum(), torch.tensor(1.0), atol=1e-6)
    # Zero on masked-out positions.
    assert torch.all(out[mask == 0] == 0)


def test_masked_renormalize_handles_zero_mass():
    scores = torch.zeros(5)
    mask = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0])
    out = masked_renormalize(scores, mask)
    # Should fall back to uniform over the 3 masked positions.
    assert torch.isclose(out.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(out[1:4], torch.full((3,), 1.0 / 3.0))


def test_soft_argmax_one_hot_concentrates():
    probs = torch.tensor([0.1, 0.2, 0.6, 0.1])
    out = soft_argmax_one_hot(probs, tau=0.01)
    assert out.argmax().item() == 2
    assert out[2] > 0.99


def test_union_and_intersection_boolean():
    a = torch.tensor([1.0, 0.0, 1.0, 0.0])
    b = torch.tensor([1.0, 1.0, 0.0, 0.0])
    assert torch.equal(union_mask(a, b), torch.tensor([1.0, 1.0, 1.0, 0.0]))
    assert torch.equal(intersection_mask(a, b), torch.tensor([1.0, 0.0, 0.0, 0.0]))
