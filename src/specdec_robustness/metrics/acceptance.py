"""Acceptance-rate and throughput metrics for speculative decoding.

Definitions follow Leviathan, Kalman & Matias, "Fast Inference from Transformers via
Speculative Decoding," arXiv:2211.17192 (ICML 2023). Notation: the target distribution is
``p``, the draft distribution is ``q``, and ``gamma`` is the number of tokens the draft
proposes per step.

Two kinds of quantity live here:

* Theory (closed-form): expected tokens per step and the theoretical speedup, as functions of
  the acceptance rate ``alpha`` and ``gamma``.
* Measurement (from run logs): the empirical acceptance rate and mean accepted tokens per step,
  computed from per-step accepted/drafted counts produced by an engine.

Every function is pure and unit-tested (see ``tests/test_acceptance.py``); the pins there are
computed by hand from the paper's equations.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "expected_tokens_per_step",
    "theoretical_speedup",
    "empirical_acceptance_rate",
    "mean_accepted_tokens_per_step",
    "acceptance_rate_from_divergence",
]


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    r"""Expected number of tokens produced per speculative step.

    Leviathan et al. Eq. (1):

    .. math::
        E(\#\text{tokens}) = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}

    This is a capped geometric distribution: each of the ``gamma`` drafted tokens is accepted
    with probability ``alpha``, and one extra token always comes from the target's correction
    step, so the value ranges over ``[1, gamma + 1]``.

    Args:
        alpha: Acceptance rate in ``[0, 1]``.
        gamma: Draft length (number of speculative tokens per step), ``>= 0``.

    Returns:
        Expected generated tokens per step, in ``[1, gamma + 1]``.

    Raises:
        ValueError: If ``alpha`` is outside ``[0, 1]`` or ``gamma`` is negative.
    """
    _check_alpha(alpha)
    if gamma < 0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    if alpha == 1.0:
        # Limit of (1 - alpha**(gamma+1)) / (1 - alpha) as alpha -> 1 is (gamma + 1).
        return float(gamma + 1)
    return float((1.0 - alpha ** (gamma + 1)) / (1.0 - alpha))


def theoretical_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    r"""Theoretical wall-clock improvement factor over plain autoregressive decoding.

    Leviathan et al. §3.3. With ``c`` the cost of one draft-model call relative to one target
    call, the expected improvement factor is

    .. math::
        \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)\,(\gamma c + 1)}

    The numerator is the expected tokens per step (Eq. 1); the denominator is the per-step cost
    in target-call units (``gamma`` draft calls at cost ``c`` each, plus one target call).

    This is an idealized upper bound: it ignores batching, kernel-launch overhead, and memory
    effects, so measured speedup (see :mod:`specdec_robustness.eval.runner`) will differ. Use it
    as a sanity reference, not a prediction.

    Args:
        alpha: Acceptance rate in ``[0, 1]``.
        gamma: Draft length, ``>= 0``.
        cost_ratio: Draft-to-target per-call cost ``c``, ``> 0`` (typically ``<< 1``).

    Returns:
        Expected speedup factor (``> 0``; ``> 1`` means faster than plain decoding).

    Raises:
        ValueError: On out-of-range ``alpha``, negative ``gamma``, or non-positive ``cost_ratio``.
    """
    _check_alpha(alpha)
    if gamma < 0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    if cost_ratio <= 0.0:
        raise ValueError(f"cost_ratio must be positive, got {cost_ratio}")
    numerator = expected_tokens_per_step(alpha, gamma)
    denominator = gamma * cost_ratio + 1.0
    return float(numerator / denominator)


def empirical_acceptance_rate(
    accepted_tokens: int,
    drafted_tokens: int,
) -> float:
    """Measured acceptance rate: accepted draft tokens over drafted tokens.

    This is the per-position accept probability an engine reports, aggregated over a run. It
    excludes the always-emitted target correction token, so it is comparable to ``alpha`` in
    :func:`expected_tokens_per_step` rather than to mean accepted *tokens* per step (which
    includes that correction token; see :func:`mean_accepted_tokens_per_step`).

    Args:
        accepted_tokens: Total draft tokens accepted by the verifier over the run, ``>= 0``.
        drafted_tokens: Total draft tokens proposed over the run, ``>= accepted_tokens``.

    Returns:
        Acceptance rate in ``[0, 1]``.

    Raises:
        ValueError: If counts are negative or ``accepted_tokens > drafted_tokens``.
    """
    if accepted_tokens < 0 or drafted_tokens < 0:
        raise ValueError(
            f"counts must be non-negative, got accepted={accepted_tokens}, "
            f"drafted={drafted_tokens}"
        )
    if accepted_tokens > drafted_tokens:
        raise ValueError(
            f"accepted ({accepted_tokens}) cannot exceed drafted ({drafted_tokens})"
        )
    if drafted_tokens == 0:
        return 0.0
    return accepted_tokens / drafted_tokens


def mean_accepted_tokens_per_step(
    generated_tokens: int,
    verification_steps: int,
) -> float:
    """Mean accepted tokens per verification step (block efficiency).

    Equals total generated tokens over the number of target forward passes (verification
    steps). This is the hardware-independent efficiency measure used by Spec-Bench and is the
    empirical counterpart of :func:`expected_tokens_per_step`. It includes the target's
    correction token, so a value of ``1.0`` means the draft contributed nothing and the system
    fell back to plain decoding.

    Args:
        generated_tokens: Total tokens emitted over the run, ``>= 0``.
        verification_steps: Number of target forward passes, ``> 0`` when any token was emitted.

    Returns:
        Mean accepted tokens per step, ``>= 1.0`` in normal operation; ``0.0`` if no steps ran.

    Raises:
        ValueError: On negative inputs, or zero steps with non-zero generated tokens.
    """
    if generated_tokens < 0 or verification_steps < 0:
        raise ValueError(
            f"inputs must be non-negative, got generated={generated_tokens}, "
            f"steps={verification_steps}"
        )
    if verification_steps == 0:
        if generated_tokens != 0:
            raise ValueError("generated_tokens > 0 requires verification_steps > 0")
        return 0.0
    return generated_tokens / verification_steps


def acceptance_rate_from_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    r"""Single-position acceptance rate from target and draft distributions.

    Leviathan et al. Corollary 3.6: the acceptance rate equals the overlap mass of the two
    distributions,

    .. math::
        \beta = \sum_x \min(p(x), q(x)) = 1 - D_{TV}(p, q),

    where :math:`D_{TV}` is the total-variation distance. Used to predict acceptance from a
    known draft/target pair on a single position, or to validate an engine's reported rate.

    Args:
        p: Target distribution over the vocabulary; non-negative, sums to ~1.
        q: Draft distribution over the same vocabulary; non-negative, sums to ~1.

    Returns:
        Acceptance rate in ``[0, 1]``.

    Raises:
        ValueError: If lengths differ, entries are negative, or either does not sum to ~1.
    """
    p_arr = _as_distribution(p, name="p")
    q_arr = _as_distribution(q, name="q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"p and q must have the same length, got {p_arr.shape} and {q_arr.shape}")
    return float(np.minimum(p_arr, q_arr).sum())


def _check_alpha(alpha: float) -> None:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")


def _as_distribution(values: Sequence[float], *, name: str, atol: float = 1e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    total = float(arr.sum())
    if abs(total - 1.0) > atol:
        raise ValueError(f"{name} must sum to 1.0 (got {total:.6f})")
    return arr
