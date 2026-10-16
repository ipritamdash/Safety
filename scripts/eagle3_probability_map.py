"""Pinned SGLang EAGLE3 reduced-vocabulary map; no minimum-vocabulary slicing."""

from __future__ import annotations

from typing import Any


def target_log_probabilities(
    draft_logits: Any, d2t_offsets: Any, target_vocab_size: int
) -> dict[str, Any]:
    import torch

    if (
        draft_logits.ndim < 2
        or d2t_offsets.ndim != 1
        or d2t_offsets.dtype != torch.int64
        or draft_logits.shape[-1] != d2t_offsets.numel()
        or d2t_offsets.device != draft_logits.device
        or target_vocab_size <= 0
    ):
        raise ValueError("explicit draft-logit and native offset map required")
    ids = d2t_offsets + torch.arange(d2t_offsets.numel(), device=d2t_offsets.device)
    if (
        bool((ids < 0).any())
        or bool((ids >= target_vocab_size).any())
        or ids.unique().numel() != ids.numel()
    ):
        raise ValueError("native mapped proposal IDs are invalid or duplicated")
    if not bool(torch.isfinite(draft_logits).all()):
        raise ValueError("nonfinite draft logits")
    logq = draft_logits.float().log_softmax(-1)
    dense = torch.full(
        (*logq.shape[:-1], target_vocab_size), -torch.inf, dtype=logq.dtype, device=logq.device
    )
    dense = dense.index_copy(-1, ids, logq)
    return {
        "target_logq": dense,
        "mapped_target_ids": ids,
        "draft_logq": logq,
        "native_parity_verified": False,
    }
