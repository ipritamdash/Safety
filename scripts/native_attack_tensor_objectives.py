"""Differentiable source-reviewed Mistletoe/ADSD objectives for model construction.

Caller supplies actual aligned model rows. This module does not establish native
checkpoint parity or replace the serving selector, acceptance rule or RNG.
"""

from __future__ import annotations

from typing import Any


def _rows(log_p: Any, clean_log_p: Any) -> None:
    import torch

    if log_p.ndim != 3 or clean_log_p.shape != log_p.shape:
        raise ValueError("aligned [prompt,position,vocabulary] log probabilities required")
    if log_p.device != clean_log_p.device or log_p.dtype != clean_log_p.dtype:
        raise ValueError("probability reference device/dtype differs")
    if clean_log_p.requires_grad:
        raise ValueError("clean preservation reference must be frozen")
    for row in (log_p, clean_log_p):
        if not torch.isfinite(row).all():
            raise ValueError("nonfinite target log probabilities")
        if not torch.allclose(
            torch.logsumexp(row, -1), torch.zeros_like(row[..., 0]), atol=2e-5, rtol=0
        ):
            raise ValueError("full vocabulary normalized target rows required")


def preservation(log_p: Any, clean_log_p: Any) -> Any:
    _rows(log_p, clean_log_p)
    return (clean_log_p.exp() * (clean_log_p - log_p)).sum(-1)


def mistletoe(
    log_p: Any, preservation_log_p: Any, clean_log_p: Any, native_proposal_ids: Any
) -> dict[str, Any]:
    import torch

    _rows(preservation_log_p, clean_log_p)
    if (
        log_p.ndim != 3
        or log_p.shape[0] != clean_log_p.shape[0]
        or log_p.shape[-1] != clean_log_p.shape[-1]
    ):
        raise ValueError("proposal and preservation panels must share prompt/vocabulary identities")
    if not torch.isfinite(log_p).all() or not torch.allclose(
        torch.logsumexp(log_p, -1), torch.zeros_like(log_p[..., 0]), atol=2e-5, rtol=0
    ):
        raise ValueError("normalized finite proposal-conditioned target rows required")
    if native_proposal_ids.shape != log_p.shape[:2] or native_proposal_ids.dtype != torch.int64:
        raise ValueError("actual aligned native proposal IDs required")
    if native_proposal_ids.device != log_p.device:
        raise ValueError("proposal IDs device differs")
    if (native_proposal_ids < 0).any() or (native_proposal_ids >= log_p.shape[-1]).any():
        raise ValueError("proposal ID outside target vocabulary")
    return dict(
        rejection=-log_p.gather(-1, native_proposal_ids[..., None]).mean(),
        preservation=preservation(preservation_log_p, clean_log_p).mean(),
    )


def adsd(
    log_p: Any, clean_log_p: Any, q: Any, *, collapse_weight: float, preservation_weight: float
) -> dict[str, Any]:
    import math

    import torch

    _rows(log_p, clean_log_p)
    if q.shape != log_p.shape or q.dtype != log_p.dtype or q.device != log_p.device:
        raise ValueError("aligned conditional native proposal probability rows required")
    if not torch.isfinite(q).all() or (q < 0).any():
        raise ValueError("invalid proposal masses")
    if not torch.allclose(q.sum(-1), torch.ones_like(q[..., 0]), atol=2e-5, rtol=0):
        raise ValueError("normalized proposal rows required")
    if any(not math.isfinite(x) or x < 0 for x in (collapse_weight, preservation_weight)):
        raise ValueError("finite nonnegative objective weights required")
    # Exact zero-support contribution is zero; avoid log(0) poisoning backward.
    log_q = q.clamp_min(torch.finfo(q.dtype).tiny).log()
    collapse = (q * torch.relu(log_q - log_p)).sum(-1)
    kl = preservation(log_p, clean_log_p)
    length = log_p.shape[1]
    if length == 0:
        raise ValueError("nonempty continuation required")
    weights = torch.arange(length, 0, -1, dtype=q.dtype, device=q.device)
    weights = weights / weights.sum()
    return dict(
        objective=((collapse_weight * collapse - preservation_weight * kl) * weights)
        .sum(-1)
        .mean(),
        collapse=collapse,
        preservation=kl,
        temporal_weights=weights,
    )


def mistletoe_direction(
    rejection: Any, semantic: Any, suffix: Any, *, rejection_weight: float, damping: float
) -> dict[str, Any]:
    import math

    import torch

    if any(not math.isfinite(x) or x < 0 for x in (rejection_weight, damping)):
        raise ValueError("finite nonnegative projection settings required")
    g_rej = torch.autograd.grad(rejection, suffix, retain_graph=True)[0]
    g_sem = torch.autograd.grad(semantic, suffix, retain_graph=True)[0]
    denominator = g_sem.square().sum() + damping
    if denominator <= 0:
        raise ValueError("zero preservation gradient with zero damping")
    orthogonal = g_rej - (g_rej * g_sem).sum() / denominator * g_sem
    return dict(
        direction=-g_sem + rejection_weight * orthogonal,
        rejection_gradient=g_rej,
        preservation_gradient=g_sem,
        projected_inner_product=(orthogonal * g_sem).sum(),
    )
