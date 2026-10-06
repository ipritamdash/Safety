"""Source-derived draft decoder composition with an explicit attention dependency.

FP32 is eager algebra, FP64 is ideal derivative diagnostics. Neither establishes
BF16 native kernel parity. This module never declares a complete backbone.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from typing import Any

import dflash_grouped_conv_autograd as conv


def _tensor_contract(x: Any, values: tuple[Any, ...]) -> None:
    torch = importlib.import_module("torch")
    if x.ndim != 2 or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("matrix FP32/FP64 diagnostic input required")
    if any(
        z.dtype != x.dtype or z.device != x.device or not bool(torch.isfinite(z).all())
        for z in values
    ):
        raise ValueError("finite matching tensors required")


def normalize(x: Any, weight: Any, epsilon: float, residual: Any = None) -> tuple[Any, Any]:
    """Add before RMS normalization; preserve the unnormalized residual stream."""
    torch = importlib.import_module("torch")
    values = (x, weight) if residual is None else (x, weight, residual)
    _tensor_contract(x, values)
    if weight.shape != (x.shape[1],) or weight.requires_grad:
        raise ValueError("frozen native norm vector required")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("positive finite epsilon required")
    if residual is not None and residual.shape != x.shape:
        raise ValueError("residual alignment differs")
    stream = x if residual is None else x + residual
    normalized = stream * torch.rsqrt(stream.square().mean(-1, keepdim=True) + epsilon) * weight
    return normalized, stream


def decoder(
    x: Any,
    residual: Any,
    positions: Any,
    *,
    weights: dict[str, Any],
    epsilon: float,
    block_size: int,
    group_size: int,
    attention: Callable[..., Any],
    attention_receipt: dict[str, Any],
) -> dict[str, Any]:
    """Single draft layer; caller supplies position/KV-aware attention explicitly.

    Receipt binds the callable identity and declared context semantics, not proof of
    native parity. Opaque attention is never silently replaced with causal-LM SDPA.
    """
    torch = importlib.import_module("torch")
    required = {
        "input_norm",
        "post_norm",
        "gate",
        "up",
        "down",
        "attention_base",
        "attention_projection",
        "mlp_base",
        "mlp_projection",
    }
    if set(weights) != required:
        raise ValueError("exact decoder weight schema required")
    if (
        attention_receipt.get("callable_module") != attention.__module__
        or attention_receipt.get("callable_qualname") != attention.__qualname__
        or attention_receipt.get("scope") not in ("diagnostic_callable", "native_parity_pending")
        or not isinstance(attention_receipt.get("context_identity"), str)
        or not attention_receipt["context_identity"]
    ):
        raise ValueError("explicit bound attention/context receipt required")
    _tensor_contract(x, (x, *weights.values()))
    if any(z.requires_grad for z in weights.values()):
        raise ValueError("checkpoint weights must stay frozen")
    if (
        positions.dtype != torch.int64
        or positions.device != x.device
        or positions.shape != (x.shape[0],)
    ):
        raise ValueError("explicit aligned absolute int64 positions required")
    if bool((positions < 0).any()):
        raise ValueError("positions must be nonnegative")
    h = x.shape[1]
    if (
        weights["gate"].ndim != 2
        or weights["gate"].shape[1] != h
        or weights["up"].shape != weights["gate"].shape
        or weights["down"].shape != (h, weights["gate"].shape[0])
    ):
        raise ValueError("native silu gate/up/down dimensions differ")
    if x.numel() == 0:
        return {
            "hidden": x,
            "residual": x if residual is None else residual,
            "complete_backbone": False,
            "native_parity": False,
        }
    normalized, stream = normalize(x, weights["input_norm"], epsilon, residual)
    prepared, kernel = conv.prepare(
        normalized,
        weights["attention_base"],
        weights["attention_projection"],
        block_size=block_size,
        group_size=group_size,
    )
    attended = attention(positions=positions, hidden_states=prepared)
    if not isinstance(attended, torch.Tensor) or attended.shape != x.shape:
        raise ValueError("attention output alignment differs")
    _tensor_contract(x, (attended,))
    attended = conv.finish(
        attended, kernel, weights["attention_base"], block_size=block_size, group_size=group_size
    )
    normalized, stream = normalize(attended, weights["post_norm"], epsilon, stream)
    prepared, kernel = conv.prepare(
        normalized,
        weights["mlp_base"],
        weights["mlp_projection"],
        block_size=block_size,
        group_size=group_size,
    )
    gate = torch.nn.functional.linear(prepared, weights["gate"])
    up = torch.nn.functional.linear(prepared, weights["up"])
    hidden = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, weights["down"])
    hidden = conv.finish(
        hidden, kernel, weights["mlp_base"], block_size=block_size, group_size=group_size
    )
    return {
        "hidden": hidden,
        "residual": stream,
        "complete_backbone": False,
        "native_parity": False,
    }
