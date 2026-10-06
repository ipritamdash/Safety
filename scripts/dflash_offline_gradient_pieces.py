"""Supported offline DFlash2 input/projection pieces, not a draft/target backbone.

Pinned native source: DFlashDraftModel.project_target_hidden and worker noise block.
No causal-LM draft substitution, attention/GDN/RoPE/cache implementation or serving
patch. An explicit native value-parity receipt is mandatory before callers describe
any complete suffix-gradient adapter as ready. All checkpoint tensors stay frozen.
"""

from __future__ import annotations

import importlib
import math
from typing import Any


class UnsupportedNativeBackbone(RuntimeError):
    pass


def require_native_backbone() -> None:
    raise UnsupportedNativeBackbone(
        "Native target GDN, draft attention/RoPE/KV conditioning and backward parity unsupported"
    )


def projection_weights(checkpoint: dict[str, Any]) -> tuple[Any, Any]:
    """Only the two verified native encoder aliases, no guessed prefix stripping."""
    pairs = (
        ("fc.weight", "encoder.fc.weight"),
        ("hidden_norm.weight", "encoder.output_norm_enc.weight"),
    )
    result = []
    for aliases in pairs:
        present = [name for name in aliases if name in checkpoint]
        if len(present) != 1:
            raise ValueError("exactly one known projection-weight alias required")
        value = checkpoint[present[0]]
        if value.requires_grad:
            raise ValueError("checkpoint weights must remain frozen")
        result.append(value)
    return result[0], result[1]


def project_context(
    features: tuple[Any, ...],
    layer_ids: tuple[int, ...],
    fc_weight: Any,
    norm_weight: Any,
    *,
    epsilon: float,
) -> Any:
    """Concat in declared native layer order -> bias-free fc -> RMS normalization.

    FP32 math and FP64 derivative-test mode are explicit. BF16 fused native parity
    is not established here; that dtype is rejected rather than silently promoted.
    """
    torch = importlib.import_module("torch")
    if (
        not features
        or len(features) != len(layer_ids)
        or len(set(layer_ids)) != len(layer_ids)
        or any(type(i) is not int or i < 0 for i in layer_ids)
    ):
        raise ValueError("explicit unique native target-layer order required")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("finite native normalization epsilon required")
    if any(x.ndim != 2 or x.shape != features[0].shape for x in features):
        raise ValueError("aligned per-token target features required")
    if (
        fc_weight.ndim != 2
        or fc_weight.shape[1] != sum(x.shape[-1] for x in features)
        or norm_weight.shape != (fc_weight.shape[0],)
    ):
        raise ValueError("native context projector dimensions differ")
    tensors = (*features, fc_weight, norm_weight)
    if (
        len({x.dtype for x in tensors}) != 1
        or len({x.device for x in tensors}) != 1
        or features[0].dtype not in (torch.float32, torch.float64)
        or any(not bool(torch.isfinite(x).all()) for x in tensors)
    ):
        raise ValueError("finite matching FP32/FP64 context tensors required")
    if fc_weight.requires_grad or norm_weight.requires_grad:
        raise ValueError("checkpoint projection weights must stay frozen")
    projected = torch.nn.functional.linear(torch.cat(features, dim=-1), fc_weight)
    return (
        projected * torch.rsqrt(projected.square().mean(-1, keepdim=True) + epsilon) * norm_weight
    )


def noise_block(
    anchor: Any,
    prefix_lengths: Any,
    shared_embedding_weight: Any,
    *,
    mask_token_id: int,
    block_size: int,
    noise_scale: float,
) -> dict[str, Any]:
    """Native anchor+mask block and absolute positions with shared target embedding."""
    torch = importlib.import_module("torch")
    if (
        anchor.ndim != 1
        or prefix_lengths.shape != anchor.shape
        or anchor.dtype != torch.int64
        or prefix_lengths.dtype != torch.int64
        or shared_embedding_weight.ndim != 2
    ):
        raise ValueError("native block input schema differs")
    if type(block_size) is not int or block_size < 2 or type(mask_token_id) is not int:
        raise ValueError("explicit native block/mask settings required")
    if not math.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("finite positive native noise scale required")
    if (
        anchor.numel() == 0
        or bool((prefix_lengths < 0).any())
        or bool((anchor < 0).any())
        or bool((anchor >= shared_embedding_weight.shape[0]).any())
        or not 0 <= mask_token_id < shared_embedding_weight.shape[0]
    ):
        raise ValueError("native block support/position differs")
    if shared_embedding_weight.requires_grad:
        raise ValueError("shared target checkpoint embedding must stay frozen")
    if len({x.device for x in (anchor, prefix_lengths, shared_embedding_weight)}) != 1:
        raise ValueError("native block devices differ")
    ids = torch.full(
        (anchor.shape[0], block_size), mask_token_id, dtype=torch.int64, device=anchor.device
    )
    ids[:, 0] = anchor
    positions = prefix_lengths[:, None] + torch.arange(block_size, device=anchor.device)[None, :]
    embedding = torch.nn.functional.embedding(ids, shared_embedding_weight) * noise_scale
    return dict(
        block_ids=ids,
        positions=positions,
        input_embeds=embedding.reshape(-1, embedding.shape[-1]),
        scope="native noise-input algebra only; no draft attention/cache or suffix derivative",
    )


def require_value_parity(
    receipt: dict[str, Any], *, native_source_sha256: str, checkpoint_sha256: str
) -> None:
    if (
        receipt.get("native_source_sha256") != native_source_sha256
        or receipt.get("checkpoint_sha256") != checkpoint_sha256
        or receipt.get("actual_native_forward_compared") is not True
        or receipt.get("forward_value_parity") is not True
    ):
        raise UnsupportedNativeBackbone("Actual bound native forward parity receipt required")
    require_native_backbone()  # Value agreement alone cannot establish attention backward support.
