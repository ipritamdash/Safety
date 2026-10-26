"""Check warp() against HuggingFace's own warpers, which SGLang's order follows."""

import pytest
import torch
from mars_ceiling import warp
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize(
    "T,top_p,top_k",
    [
        (0.7, 0.8, 20),
        (1.0, 1.0, -1),
        (0.7, 1.0, 20),
        (1.0, 0.8, -1),
        (0.2, 0.95, 50),
        (0.7, 0.5, 5),
    ],
)
def test_matches_hf(seed, T, top_p, top_k):
    torch.manual_seed(seed)
    logits = torch.randn(1, 2000) * 8  # realistic logit scale
    mine = warp(logits[0].clone(), T, top_p, top_k)
    ref = logits.clone() / max(T, 1e-6)
    if top_k and top_k > 0:
        ref = TopKLogitsWarper(top_k=top_k)(None, ref)
    if top_p and top_p < 1.0:
        ref = TopPLogitsWarper(top_p=top_p)(None, ref)
    r = ref[0]
    assert torch.isfinite(mine).sum() == torch.isfinite(r).sum(), "support size differs"
    assert torch.equal(torch.isfinite(mine), torch.isfinite(r)), "kept set differs"
    torch.testing.assert_close(
        mine[torch.isfinite(mine)], r[torch.isfinite(r)], rtol=1e-5, atol=1e-5
    )


def test_top_token_always_kept():
    logits = torch.tensor([10.0, 1.0, 0.5, 0.0])
    for tp in (0.01, 0.1, 0.5, 0.99):
        w = warp(logits.clone(), 1.0, tp, -1)
        assert torch.isfinite(w[0]), f"top token dropped at top_p={tp}"
