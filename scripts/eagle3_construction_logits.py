"""Differentiable execution of the pinned native single-rank LM-head branch.

The FP32 output is produced by the declared matrix operation, never by casting
completed BF16 logits to satisfy a comparison. Full native value equality is a
separate per-candidate gate. No serving model is patched by this helper.
"""

from __future__ import annotations

from typing import Any


def linear(hidden: Any, weight: Any, *, fp32: bool) -> Any:
    import torch

    if type(fp32) is not bool or hidden.shape[-1] != weight.shape[-1]:
        raise ValueError("explicit native head dispatch and matching hidden dimension required")
    shape = hidden.shape[:-1]
    flat = hidden.reshape(-1, hidden.shape[-1])
    if fp32:
        if (
            flat.is_cuda
            and flat.dtype == weight.dtype
            and flat.dtype in (torch.float16, torch.bfloat16)
        ):
            output = torch.mm(flat, weight.T, out_dtype=torch.float32)
        else:
            output = torch.matmul(flat.to(torch.float32), weight.to(torch.float32).T)
    else:
        output = torch.matmul(flat.to(weight.dtype), weight.T)
    return output.reshape(*shape, weight.shape[0])


def install_target_head(target: Any, *, fp32: bool) -> Any:
    """Return the original bound method for exact restoration on adapter close."""
    head = target.get_output_embeddings()
    if head.__class__.__name__ != "Linear" or head.bias is not None:
        raise ValueError("unquantized bias-free target Linear head required")
    original = head.forward

    def forward(hidden: Any) -> Any:
        return linear(hidden, head.weight, fp32=fp32)

    head.forward = forward
    return original
