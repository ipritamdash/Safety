"""Enumerable reference for one strict draft-proposal/rejection step.

These CPU calculations check algebra and test fixtures. They do not exercise a production
kernel, tree proposal, batching implementation, or a full speculative decoding algorithm.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def _distribution(values: Sequence[float], name: str) -> NDArray[np.float64]:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or not data.size or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError(f"{name} must be a nonempty finite probability vector")
    if not np.isclose(data.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError(f"{name} must sum to one")
    return data


def strict_step_distribution(target: Sequence[float], draft: Sequence[float]) -> list[float]:
    """Enumerate accepted and residual mass; p=0 and q=0 need no division."""
    p, q = _distribution(target, "target"), _distribution(draft, "draft")
    if p.shape != q.shape:
        raise ValueError("target and draft must share the same vocabulary")
    accepted = np.minimum(p, q)
    residual = np.maximum(p - q, 0)
    rejection = 1.0 - float(accepted.sum())
    if residual.sum() > 0:
        return [float(v) for v in accepted + rejection * residual / residual.sum()]
    return [float(v) for v in accepted]
