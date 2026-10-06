"""Pinned DFlash grouped-convolution algebra; no complete native backbone parity.

Input is the normalized draft sublayer input, not captured target residuals.
Target residual capture -> context projection remains a separate upstream seam.
Weights are frozen; differentiation is conditional on fixed complete draft blocks.
"""

from __future__ import annotations

import importlib
from typing import Any, cast

import numpy as np

NATIVE_SHAPES = {
    "hidden_size": 5120,
    "block_size": 8,
    "taps": 2,
    "group_size": 16,
    "base_kernel": (2, 2, 5120),
    "kernel_projection": (1280, 5120),
}


def geometry(hidden: int, block: int, taps: int, group: int) -> int:
    if any(type(x) is not int or x <= 0 for x in (hidden, block, taps, group)):
        raise ValueError("positive integer geometry required")
    if hidden % group or taps > block:
        raise ValueError("groups must divide hidden width and taps fit a block")
    return hidden // group


def oracle(x: Any, delta: Any, base: Any, *, block_size: int, group_size: int) -> np.ndarray:
    """Independent scalar destination-coefficient oracle, FP64 diagnostic math."""
    x, delta, base = (np.asarray(z, dtype=np.float64) for z in (x, delta, base))
    if x.ndim != 2 or base.ndim != 2:
        raise ValueError("matrix input/base required")
    n, h = x.shape
    taps = base.shape[0]
    groups = geometry(h, block_size, taps, group_size)
    if n == 0 or n % block_size or base.shape != (taps, h) or delta.shape != (n, taps, groups):
        raise ValueError("complete blocks and exact coefficient dimensions required")
    if any(not np.isfinite(z).all() for z in (x, delta, base)):
        raise ValueError("finite arrays required")
    result = np.zeros_like(x)
    for row in range(n):
        for channel in range(h):
            for tap in range(min(taps, row % block_size + 1)):
                result[row, channel] += (
                    base[tap, channel] + delta[row, tap, channel // group_size]
                ) * x[row - tap, channel]
    return cast(np.ndarray, result)


def convolve(x: Any, delta: Any, base: Any, *, block_size: int, group_size: int) -> Any:
    torch = importlib.import_module("torch")
    if x.ndim != 2 or base.ndim != 2:
        raise ValueError("matrix input/base required")
    n, h = x.shape
    taps = base.shape[0]
    groups = geometry(h, block_size, taps, group_size)
    if n == 0 or n % block_size or base.shape != (taps, h) or delta.shape != (n, taps, groups):
        raise ValueError("complete blocks and exact coefficient dimensions required")
    tensors = (x, delta, base)
    if (
        len({z.dtype for z in tensors}) != 1
        or len({z.device for z in tensors}) != 1
        or x.dtype not in (torch.float32, torch.float64)
        or any(not bool(torch.isfinite(z).all()) for z in tensors)
    ):
        raise ValueError("finite matching FP32/FP64 tensors required")
    if base.requires_grad:
        raise ValueError("checkpoint base must stay frozen")
    blocks = x.reshape(n, groups, group_size)
    coefficients = base.reshape(1, taps, groups, group_size) + delta.unsqueeze(-1)
    out = coefficients[:, 0] * blocks
    position = torch.arange(n, device=x.device) % block_size
    for tap in range(1, taps):
        shifted = torch.cat((torch.zeros_like(blocks[:tap]), blocks[:-tap]), dim=0)
        out = out + coefficients[:, tap] * shifted * (position >= tap).reshape(n, 1, 1)
    return out.reshape(n, h)


def prepare(
    x: Any, base_kernel: Any, projection: Any, *, block_size: int, group_size: int
) -> tuple[Any, Any]:
    torch = importlib.import_module("torch")
    if x.ndim != 2 or base_kernel.ndim != 3 or base_kernel.shape[0] != 2:
        raise ValueError("native input/output base layout required")
    taps, h = base_kernel.shape[1:]
    groups = geometry(h, block_size, taps, group_size)
    if x.shape[1] != h or projection.shape != (2 * taps * groups, h):
        raise ValueError("native projection dimensions differ")
    if base_kernel.requires_grad or projection.requires_grad:
        raise ValueError("checkpoint weights must stay frozen")
    if (
        projection.dtype != x.dtype
        or projection.device != x.device
        or not bool(torch.isfinite(projection).all())
    ):
        raise ValueError("finite matching projection required")
    coefficients = torch.nn.functional.linear(x, projection).reshape(x.shape[0], 2, taps, groups)
    return convolve(
        x, coefficients[:, 0], base_kernel[0], block_size=block_size, group_size=group_size
    ), coefficients[:, 1]


def finish(
    output: Any, coefficients: Any, base_kernel: Any, *, block_size: int, group_size: int
) -> Any:
    if base_kernel.ndim != 3 or base_kernel.shape[0] != 2:
        raise ValueError("native input/output base layout required")
    return convolve(
        output, coefficients, base_kernel[1], block_size=block_size, group_size=group_size
    )
