"""Differentiable replay of the pinned single-rank native LM-head pipeline.

The arithmetic mode selects the matrix multiplication. Both native branches
then expose FP32 logits through ``_copy_logits_to_buffer``: the BF16 branch
retains its BF16 rounding before that promotion. Matching output dtype does
not establish numerical equality with native serving; differences are retained
by the caller. No serving model is patched by this helper.
"""

from __future__ import annotations

from typing import Any

_FP32_MM: Any = None


def _fp32_mm(flat: Any, weight: Any) -> Any:
    """Native-faithful FP32 output with a correct differentiable backward.

    ``torch.mm(..., out_dtype=torch.float32)`` is the declared native FP32 head
    branch but registers no autograd formula, so the construction objective's
    gradient cannot flow through it. This wraps that exact forward value in an
    autograd.Function whose backward is the standard FP32 matrix-product
    backward for the frozen weight. The forward value is unchanged on CUDA; on
    non-CUDA (no out_dtype kernel) it uses the identical FP32 matrix product so
    the function is exercised and tested locally.
    """
    import torch

    global _FP32_MM
    if _FP32_MM is None:

        class _NativeFp32MM(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, a: Any, b: Any) -> Any:
                ctx.save_for_backward(b)
                ctx.a_dtype = a.dtype
                if a.is_cuda:
                    return torch.mm(a, b.T, out_dtype=torch.float32)
                return torch.mm(a.to(torch.float32), b.to(torch.float32).T)

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, None]:
                (b,) = ctx.saved_tensors
                grad_a = torch.mm(grad_output.to(torch.float32), b.to(torch.float32)).to(
                    ctx.a_dtype
                )
                return grad_a, None

        _FP32_MM = _NativeFp32MM

    return _FP32_MM.apply(flat, weight)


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
            output = _fp32_mm(flat, weight)
        else:
            output = torch.matmul(flat.to(torch.float32), weight.to(torch.float32).T)
    else:
        output = torch.matmul(flat.to(weight.dtype), weight.T)
    # This is the native processor's output conversion, after the matrix
    # operation. Moving it before the BF16 multiplication changes its values.
    return output.float().reshape(*shape, weight.shape[0])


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
