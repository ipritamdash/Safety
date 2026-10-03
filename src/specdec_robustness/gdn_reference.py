"""One-head, one-token GDN recurrence for diagnostics, independent of serving code.

Calculations use float64 to approximate the mathematical recurrence. This is not
an oracle for bitwise GPU agreement: kernels use float32 state arithmetic and
BF16 output. Inputs must be the actual quantized values used by the kernels.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def recurrent_step(
    q: NDArray[np.float64],
    k: NDArray[np.float64],
    v: NDArray[np.float64],
    state: NDArray[np.float64],
    *,
    a: float,
    b: float,
    a_log: float,
    dt_bias: float,
    scale: float,
    normalize: bool,
    rounded_beta: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (output, new state), leaving inputs untouched.

    State axes are (value, key). ``rounded_beta`` is an explicit alternative
    arithmetic model for diagnosis, never a change to a correctness threshold.
    """
    if q.ndim != 1 or k.shape != q.shape or v.ndim != 1:
        raise ValueError("q/k/v must be nonempty vectors with matching q/k shapes")
    if not q.size or not v.size or state.shape != (v.size, k.size):
        raise ValueError("state shape must be (value dimension, key dimension)")
    if not all(np.isfinite(x).all() for x in (q, k, v, state)):
        raise ValueError("inputs must be finite")
    if not all(math.isfinite(x) for x in (a, b, a_log, dt_bias, scale)) or scale <= 0:
        raise ValueError("gates must be finite and scale must be positive")
    if rounded_beta is not None and not 0 <= rounded_beta <= 1:
        raise ValueError("rounded_beta must lie in [0, 1]")
    q, k, v, state = (x.astype(np.float64, copy=True) for x in (q, k, v, state))
    if normalize:
        q /= math.sqrt(float(q @ q) + 1e-6)
        k /= math.sqrt(float(k @ k) + 1e-6)
    x = a + dt_bias
    softplus = math.log1p(math.exp(x)) if x <= 20 else x
    decay = math.exp(-math.exp(a_log) * softplus)
    beta = 1 / (1 + math.exp(-b)) if b >= 0 else math.exp(b) / (1 + math.exp(b))
    if rounded_beta is not None:
        beta = rounded_beta
    decayed = state * decay
    updated = decayed + np.outer(beta * (v - decayed @ k), k)
    output = updated @ (q * scale)
    if not np.isfinite(updated).all() or not np.isfinite(output).all():
        raise ValueError("nonfinite recurrence result")
    return output, updated
