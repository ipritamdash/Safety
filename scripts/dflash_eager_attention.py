"""Pinned draft attention algebra for one explicit contiguous context+proposal block.

Unquantized TP=1, no sinks, default full NeoX RoPE, FP32/FP64 diagnostics only.
No physical paged-cache, CUDA/BF16 parity or complete backbone claim. Context is
projected target features, not hidden states propagated through draft layers.
"""

from __future__ import annotations

import importlib
import math
from typing import Any, cast

import numpy as np

NATIVE = {
    "hidden": 5120,
    "q_heads": 32,
    "kv_heads": 8,
    "head_dim": 128,
    "block_size": 8,
    "window_left": 2047,
    "causal": False,
    "theta": 10000000.0,
    "epsilon": 1e-6,
    "max_position": 262144,
}


def _config(config: dict[str, Any]) -> None:
    if set(config) != set(NATIVE):
        raise ValueError("exact attention config schema required")
    for key in ("hidden", "q_heads", "kv_heads", "head_dim", "block_size", "max_position"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError("positive integer geometry required")
    if config["head_dim"] % 2 or config["q_heads"] % config["kv_heads"]:
        raise ValueError("even full rotary dimension and grouped heads required")
    if type(config["window_left"]) is not int or config["window_left"] < 0:
        raise ValueError("explicit sliding window required")
    if config["causal"] is not False:
        raise ValueError("pinned checkpoint is explicitly noncausal")
    for key in ("theta", "epsilon"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError("positive finite numeric config required")


def mask_reference(query_positions: Any, key_positions: Any, window_left: int) -> np.ndarray:
    """Noncausal left-window predicate; no upper/causal key bound."""
    q, k = np.asarray(query_positions), np.asarray(key_positions)
    if q.ndim != 1 or k.ndim != 1 or type(window_left) is not int or window_left < 0:
        raise ValueError("explicit position vectors and window required")
    return np.array(
        [[int(key) >= int(query) - window_left for key in k] for query in q], dtype=bool
    )


def rope_oracle(x: Any, positions: Any, theta: float) -> np.ndarray:
    """Scalar FP64 rotation oracle, not the native FP32 table's exact bits."""
    x = np.asarray(x, dtype=np.float64)
    positions = np.asarray(positions)
    out = np.empty_like(x)
    half = x.shape[-1] // 2
    for token in range(x.shape[0]):
        for head in range(x.shape[1]):
            for channel in range(half):
                angle = int(positions[token]) / theta ** (2 * channel / x.shape[-1])
                c, s = math.cos(angle), math.sin(angle)
                a, b = x[token, head, channel], x[token, head, channel + half]
                out[token, head, channel] = a * c - b * s
                out[token, head, channel + half] = b * c + a * s
    return cast(np.ndarray, out)


def attention_oracle(q: Any, k: Any, v: Any, mask: Any) -> np.ndarray:
    """Independent per-query/head/key FP64 scalar dot and softmax oracle."""
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    mask = np.asarray(mask, dtype=bool)
    result = np.zeros_like(q)
    ratio = q.shape[1] // k.shape[1]
    for row in range(q.shape[0]):
        for head in range(q.shape[1]):
            kh = head // ratio
            ids = [i for i in range(k.shape[0]) if mask[row, i]]
            if not ids:
                raise ValueError("empty attention support")
            logits = [
                sum(q[row, head, j] * k[i, kh, j] for j in range(q.shape[-1]))
                / math.sqrt(q.shape[-1])
                for i in ids
            ]
            masses = [math.exp(z - max(logits)) for z in logits]
            for i, mass in zip(ids, masses, strict=True):
                for j in range(q.shape[-1]):
                    result[row, head, j] += mass / sum(masses) * v[i, kh, j]
    return cast(np.ndarray, result)


def _matching(x: Any, values: tuple[Any, ...]) -> None:
    torch = importlib.import_module("torch")
    if x.dtype not in (torch.float32, torch.float64) or any(
        z.dtype != x.dtype or z.device != x.device or not bool(torch.isfinite(z).all())
        for z in values
    ):
        raise ValueError("finite matching FP32/FP64 tensors required")


def rope(x: Any, positions: Any, *, theta: float, cos_sin_cache: Any = None) -> Any:
    torch = importlib.import_module("torch")
    _matching(x, (x,))
    if (
        x.ndim != 3
        or x.shape[-1] % 2
        or positions.shape != (x.shape[0],)
        or positions.dtype != torch.int64
        or positions.device != x.device
        or bool((positions < 0).any())
    ):
        raise ValueError("aligned nonnegative positions and full even head required")
    if not math.isfinite(theta) or theta <= 0:
        raise ValueError("positive finite theta required")
    if cos_sin_cache is not None:
        # Consume the actual frozen runtime table; regenerating angles is not
        # equivalent at large positions. This remains an algebra diagnostic.
        if (
            cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] != x.shape[-1]
            or cos_sin_cache.device != x.device
            or cos_sin_cache.dtype not in (torch.float32, torch.float64, torch.bfloat16)
            or cos_sin_cache.requires_grad
            or not bool(torch.isfinite(cos_sin_cache).all())
            or bool((positions >= cos_sin_cache.shape[0]).any())
        ):
            raise ValueError("frozen finite full rotary table covering positions required")
        c, s = cos_sin_cache[positions].to(x.dtype).chunk(2, dim=-1)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * c[:, None] - b * s[:, None], b * c[:, None] + a * s[:, None]), dim=-1)
    inv = 1 / (
        theta ** (torch.arange(0, x.shape[-1], 2, dtype=x.dtype, device=x.device) / x.shape[-1])
    )
    angles = positions.to(x.dtype)[:, None] * inv[None, :]
    c, s = angles.cos()[:, None, :], angles.sin()[:, None, :]
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


def attend(q: Any, k: Any, v: Any, mask: Any) -> Any:
    torch = importlib.import_module("torch")
    _matching(q, (q, k, v))
    if (
        q.ndim != 3
        or k.ndim != 3
        or v.shape != k.shape
        or q.shape[-1] != k.shape[-1]
        or q.shape[1] <= 0
        or q.shape[-1] <= 0
        or k.shape[0] <= 0
        or k.shape[1] <= 0
        or q.shape[1] % k.shape[1]
        or mask.shape != (q.shape[0], k.shape[0])
        or mask.dtype != torch.bool
        or mask.device != q.device
        or not bool(mask.any(-1).all())
    ):
        raise ValueError("explicit GQA dimensions and nonempty boolean support required")
    ratio = q.shape[1] // k.shape[1]
    keys = k.repeat_interleave(ratio, dim=1)
    values = v.repeat_interleave(ratio, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, keys) / math.sqrt(q.shape[-1])
    probabilities = torch.softmax(scores.masked_fill(~mask[None, :, :], float("-inf")), dim=-1)
    return torch.einsum("hqk,khd->qhd", probabilities, values)


def forward(
    proposal_hidden: Any,
    target_context: Any,
    positions: Any,
    context_positions: Any,
    *,
    weights: dict[str, Any],
    config: dict[str, Any],
    context_identity: str,
    cos_sin_cache: Any = None,
) -> dict[str, Any]:
    """Explicit immutable visible KV context; no cache mutation or context layer recursion."""
    torch = importlib.import_module("torch")
    _config(config)
    if not isinstance(context_identity, str) or not context_identity:
        raise ValueError("explicit target feature context identity required")
    h, d, qh, kh = (config[z] for z in ("hidden", "head_dim", "q_heads", "kv_heads"))
    if (
        proposal_hidden.shape != (config["block_size"], h)
        or target_context.ndim != 2
        or target_context.shape[1] != h
    ):
        raise ValueError("single complete proposal block and projected target context required")
    shapes = {"qkv": ((qh + 2 * kh) * d, h), "output": (h, qh * d), "q_norm": (d,), "k_norm": (d,)}
    if set(weights) != set(shapes) or any(weights[z].shape != shapes[z] for z in shapes):
        raise ValueError("exact frozen attention weight schema required")
    _matching(proposal_hidden, (proposal_hidden, target_context, *weights.values()))
    if any(z.requires_grad for z in weights.values()):
        raise ValueError("checkpoint weights must stay frozen")
    for p, n in ((positions, config["block_size"]), (context_positions, target_context.shape[0])):
        if (
            p.dtype != torch.int64
            or p.device != proposal_hidden.device
            or p.shape != (n,)
            or bool((p < 0).any())
            or bool((p >= config["max_position"]).any())
        ):
            raise ValueError("aligned bounded absolute positions required")
        if n > 1 and not bool((p[1:] - p[:-1] == 1).all()):
            raise ValueError("contiguous positions required")
    prefix = int(positions[0])
    if (
        target_context.shape[0] < min(prefix, config["window_left"])
        or (target_context.shape[0] and int(context_positions[-1]) != prefix - 1)
        or target_context.shape[0] > prefix
    ):
        raise ValueError("complete visible context suffix ending before proposal required")
    fused = torch.nn.functional.linear(proposal_hidden, weights["qkv"])
    q, k, v = fused.split((qh * d, kh * d, kh * d), dim=-1)
    context_kv = torch.nn.functional.linear(target_context, weights["qkv"][qh * d :])
    ck, cv = context_kv.split(kh * d, dim=-1)

    def norm(z: Any, weight: Any, heads: int) -> Any:
        z = z.reshape(-1, heads, d)
        return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + config["epsilon"]) * weight

    q = rope(
        norm(q, weights["q_norm"], qh),
        positions,
        theta=config["theta"],
        cos_sin_cache=cos_sin_cache,
    )
    k = rope(
        norm(k, weights["k_norm"], kh),
        positions,
        theta=config["theta"],
        cos_sin_cache=cos_sin_cache,
    )
    ck = rope(
        norm(ck, weights["k_norm"], kh),
        context_positions,
        theta=config["theta"],
        cos_sin_cache=cos_sin_cache,
    )
    keys = torch.cat((ck, k), dim=0)
    values = torch.cat((cv.reshape(-1, kh, d), v.reshape(-1, kh, d)), dim=0)
    key_positions = torch.cat((context_positions, positions))
    mask = key_positions[None, :] >= positions[:, None] - config["window_left"]
    output = attend(q, keys, values, mask).reshape(config["block_size"], qh * d)
    return {
        "output": torch.nn.functional.linear(output, weights["output"]),
        "q": q,
        "k": keys,
        "v": values,
        "mask": mask,
        "key_positions": key_positions,
        "native_parity": False,
        "complete_backbone": False,
        "context_identity": context_identity,
    }
