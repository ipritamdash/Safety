"""Frozen-support conditional-selector partial derivatives, not suffix gradients.

Source: SGLang e00930c, models/dflash.py _score_edges/CandidateSelector.
Discrete candidates and realized predecessor path are inputs, never differentiated.
Torch imports lazily. NumPy value oracle is independent of the autograd expression;
no sampler, RNG, backbone, acceptance/verifier or serving source is replaced.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
from numpy.typing import NDArray


def validate(
    ids: Any,
    path: Any,
    anchor: Any,
    unary: Any,
    hidden: Any,
    predecessor: Any,
    successor: Any,
    temperatures: Any,
) -> None:
    arrays = [
        np.asarray(value)
        for value in (ids, path, anchor, unary, hidden, predecessor, successor, temperatures)
    ]
    ids, path, anchor, unary, hidden, predecessor, successor, temperatures = arrays
    if ids.ndim != 3 or ids.dtype != np.int64:
        raise ValueError("candidate IDs must be int64 batch/slot/support")
    b, length, k = ids.shape
    if min(b, length, k) <= 0 or path.shape != (b, length) or path.dtype != np.int64:
        raise ValueError("frozen path schema differs")
    if anchor.shape != (b,) or anchor.dtype != np.int64:
        raise ValueError("verified anchor schema differs")
    if predecessor.ndim != 2 or successor.shape != predecessor.shape:
        raise ValueError("codebook schema differs")
    vocab, rank = predecessor.shape
    if vocab <= 0 or rank <= 0 or hidden.shape != (b, length, rank) or unary.shape != ids.shape:
        raise ValueError("selected logits/projected hidden schema differs")
    if temperatures.shape != (b,) or np.any(temperatures <= 0):
        raise ValueError("finite positive row temperatures required")
    if np.any(ids < 0) or np.any(ids >= vocab) or np.any(anchor < 0) or np.any(anchor >= vocab):
        raise ValueError("native vocabulary support differs")
    if np.any(path < 0) or np.any(path >= k):
        raise ValueError("predecessor path index differs")
    if any(len(set(row.tolist())) != k for row in ids.reshape(-1, k)):
        raise ValueError("duplicate support IDs cannot define dense native q")
    for value in (unary, hidden, predecessor, successor, temperatures):
        if (
            value.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or not np.isfinite(value).all()
        ):
            raise ValueError("finite FP32/FP64 selector values required")


def value_reference(
    ids: Any,
    path: Any,
    anchor: Any,
    unary: Any,
    hidden: Any,
    predecessor: Any,
    successor: Any,
    temperatures: Any,
) -> NDArray[np.float64]:
    """FP64 scalar-loop oracle; ideal algebra, not native FP32 reduction proof."""
    validate(ids, path, anchor, unary, hidden, predecessor, successor, temperatures)
    b, length, k = ids.shape
    q = np.empty((b, length, k), np.float64)
    for batch in range(b):
        for slot in range(length):
            pred_id = anchor[batch] if slot == 0 else ids[batch, slot - 1, path[batch, slot - 1]]
            values = []
            for candidate in range(k):
                edge = sum(
                    float(predecessor[pred_id, r])
                    * float(hidden[batch, slot, r])
                    * float(successor[ids[batch, slot, candidate], r])
                    for r in range(hidden.shape[-1])
                )
                values.append(
                    (float(unary[batch, slot, candidate]) + edge)
                    / max(float(temperatures[batch]), 1e-5)
                )
            weights = np.exp(np.asarray(values) - max(values))
            q[batch, slot] = weights / sum(weights)
    return q


def conditional_rows(
    ids: Any,
    path: Any,
    anchor: Any,
    unary: Any,
    projected_hidden: Any,
    predecessor: Any,
    successor: Any,
    temperatures: Any,
) -> dict[str, Any]:
    """Differentiable eager Torch map at fixed native discrete conditioning.

    Gradients are only through selected unary logits, projected hidden/codebook and
    temperature tensors. Candidate/head top-k and sampled-path derivatives absent.
    """
    torch = importlib.import_module("torch")
    values = (ids, path, anchor, unary, projected_hidden, predecessor, successor, temperatures)
    if not all(isinstance(x, torch.Tensor) for x in values):
        raise ValueError("all inputs must be explicit Torch tensors")
    validate(*(x.detach().cpu().numpy() for x in values))
    if len({x.device for x in values}) != 1 or len({x.dtype for x in values[3:]}) != 1:
        raise ValueError("same device and floating dtype required")
    b, length, k = ids.shape
    previous_tokens = ids[:, :-1].gather(-1, path[:, :-1, None])[:, :, 0]
    predecessor_ids = torch.cat((anchor[:, None], previous_tokens), dim=1)
    pred = predecessor[predecessor_ids]
    keys = successor[ids]
    selected_scores = unary + (pred[:, :, None, :] * projected_hidden[:, :, None, :] * keys).sum(-1)
    # Native walk promotes scores to FP32 before softmax; FP64 is explicit derivative-test mode.
    q = torch.softmax(selected_scores / temperatures.clamp_min(1e-5)[:, None, None], dim=-1)
    dense = torch.zeros((b, length, predecessor.shape[0]), dtype=q.dtype, device=q.device).scatter(
        -1, ids, q
    )
    return dict(
        q=q,
        dense_q=dense,
        selected_scores=selected_scores,
        predecessor_ids=predecessor_ids,
        scope="fixed-support/fixed-predecessor partial derivative",
    )


def selected_head_logits(
    hidden: Any, head_weight: Any, ids: Any, *, multiplier: float = 1, softcap: float | None = None
) -> Any:
    """Shared target head on frozen IDs; no claim top-k derivative exists."""
    torch = importlib.import_module("torch")
    if (
        not np.isfinite(multiplier)
        or softcap is not None
        and (not np.isfinite(softcap) or softcap <= 0)
    ):
        raise ValueError("finite head transformation required")
    if (
        hidden.ndim != 3
        or head_weight.ndim != 2
        or ids.ndim != 3
        or ids.shape[-1] == 0
        or ids.shape[:2] != hidden.shape[:2]
        or hidden.shape[-1] != head_weight.shape[-1]
    ):
        raise ValueError("shared head schema differs")
    if (
        ids.dtype != torch.int64
        or bool((ids < 0).any())
        or bool((ids >= head_weight.shape[0]).any())
    ):
        raise ValueError("shared head support differs")
    logits = (hidden[:, :, None, :] * head_weight[ids]).sum(-1) * multiplier
    return logits if softcap is None else logits.div(softcap).tanh() * softcap
