"""Warmup-separated request-time summaries with the recording mode declared.

Every saved prototype run so far timed requests under full tensor recording, one
request at a time, with the first request of each server process carrying model
warmup. The roadmap requires separating first-use compilation from steady
operation and naming the recording mode before any speed statement. This module
does that bookkeeping on explicit records. It infers nothing: a request's
position in its serving process, its recording mode and its token count are
declared by the caller from the run's own evidence. Client wall time and server
end-to-end time are request intervals, not GPU kernel time, and a summary here
is never a tuned serving result.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from specdec_robustness.stats import BootstrapCI, bootstrap_mean_ci, paired_difference_ci

__all__ = ["TimedRequest", "ConditionTiming", "steady_state", "summarize", "paired_wall_difference"]

INTERPRETATION = (
    "Steady-state request intervals after declared warmup exclusion, under the declared "
    "recording mode; one request at a time; not GPU kernel time and not a tuned serving result."
)


def _finite_nonnegative(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


@dataclass(frozen=True, slots=True)
class TimedRequest:
    """One completed request, with its position in its serving process declared.

    ``order`` counts requests served by ``process_id`` before this one, starting at
    zero. ``recording_mode`` names the instrumentation active in that process; the
    caller takes it from the run's configuration record, not from the response.
    ``server_e2e_s`` may be ``None`` when the server did not report it.
    """

    condition: str
    prompt_id: str
    process_id: str
    order: int
    client_wall_s: float
    completion_tokens: int
    recording_mode: str
    server_e2e_s: float | None = None

    def __post_init__(self) -> None:
        for name in ("condition", "prompt_id", "process_id", "recording_mode"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if isinstance(self.order, bool) or not isinstance(self.order, int) or self.order < 0:
            raise ValueError("order must be a nonnegative integer")
        if not _finite_nonnegative(self.client_wall_s):
            raise ValueError("client_wall_s must be finite and nonnegative")
        if (
            isinstance(self.completion_tokens, bool)
            or not isinstance(self.completion_tokens, int)
            or self.completion_tokens <= 0
        ):
            raise ValueError("completion_tokens must be a positive integer")
        if self.server_e2e_s is not None and not _finite_nonnegative(self.server_e2e_s):
            raise ValueError("server_e2e_s must be finite and nonnegative when present")


@dataclass(frozen=True, slots=True)
class ConditionTiming:
    condition: str
    recording_mode: str
    warmup_requests: int
    n: int
    excluded_warmup: int
    processes: int
    median_client_wall_s: float
    mean_client_wall_s: BootstrapCI
    mean_completion_tokens: float
    tokens_per_client_second: float
    mean_server_e2e_s: float | None
    interpretation: str = INTERPRETATION

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["mean_client_wall_s"] = self.mean_client_wall_s.to_dict()
        return value


def _validate(requests: Sequence[TimedRequest], warmup_requests: int) -> None:
    if not requests or any(not isinstance(r, TimedRequest) for r in requests):
        raise ValueError("requests must be a nonempty sequence of TimedRequest")
    if (
        isinstance(warmup_requests, bool)
        or not isinstance(warmup_requests, int)
        or warmup_requests < 0
    ):
        raise ValueError("warmup_requests must be a nonnegative integer")
    if len({r.recording_mode for r in requests}) != 1:
        raise ValueError("requests mix recording modes; summarize each mode separately")
    seen: set[tuple[str, int]] = set()
    for request in requests:
        key = (request.process_id, request.order)
        if key in seen:
            raise ValueError(f"duplicate order {request.order} in process {request.process_id}")
        seen.add(key)
    for process in {r.process_id for r in requests}:
        orders = sorted(r.order for r in requests if r.process_id == process)
        if orders != list(range(len(orders))):
            raise ValueError(f"process {process} has a gap in its declared request orders")
        if len(orders) <= warmup_requests:
            raise ValueError(f"process {process} has no request after the declared warmup")


def steady_state(
    requests: Sequence[TimedRequest], *, warmup_requests: int
) -> list[TimedRequest]:
    """Drop the first ``warmup_requests`` of every serving process; keep the rest."""
    _validate(requests, warmup_requests)
    return [r for r in requests if r.order >= warmup_requests]


def summarize(
    requests: Sequence[TimedRequest],
    *,
    warmup_requests: int,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, ConditionTiming]:
    """Per-condition steady-state summaries; conditions never share a bootstrap."""
    kept = steady_state(requests, warmup_requests=warmup_requests)
    result: dict[str, ConditionTiming] = {}
    for condition in sorted({r.condition for r in requests}):
        rows = [r for r in kept if r.condition == condition]
        if not rows:
            raise ValueError(f"condition {condition} has no steady-state request")
        walls = [r.client_wall_s for r in rows]
        tokens = [r.completion_tokens for r in rows]
        servers = [r.server_e2e_s for r in rows]
        total_wall = math.fsum(walls)
        result[condition] = ConditionTiming(
            condition=condition,
            recording_mode=rows[0].recording_mode,
            warmup_requests=warmup_requests,
            n=len(rows),
            excluded_warmup=sum(1 for r in requests if r.condition == condition) - len(rows),
            processes=len({r.process_id for r in rows}),
            median_client_wall_s=float(statistics.median(walls)),
            mean_client_wall_s=bootstrap_mean_ci(
                walls, confidence=confidence, n_resamples=n_resamples, seed=seed
            ),
            mean_completion_tokens=math.fsum(tokens) / len(tokens),
            tokens_per_client_second=(
                math.fsum(tokens) / total_wall if total_wall > 0 else math.inf
            ),
            mean_server_e2e_s=(
                None
                if any(s is None for s in servers)
                else math.fsum(s for s in servers if s is not None) / len(servers)
            ),
        )
    return result


def paired_wall_difference(
    requests: Sequence[TimedRequest],
    *,
    candidate: str,
    reference: str,
    warmup_requests: int,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapCI:
    """Mean of candidate minus reference client wall time over complete prompt pairs.

    Every prompt must have exactly one steady-state request in each condition; an
    incomplete pair is an error rather than a silent exclusion. The result compares
    two conditions measured under the same recording mode. It is not a speedup
    claim: see the module docstring for what the intervals are.
    """
    if candidate == reference:
        raise ValueError("candidate and reference conditions must differ")
    kept = steady_state(requests, warmup_requests=warmup_requests)
    by_condition: dict[str, dict[str, float]] = {candidate: {}, reference: {}}
    for request in kept:
        if request.condition not in by_condition:
            continue
        if request.prompt_id in by_condition[request.condition]:
            raise ValueError(
                f"prompt {request.prompt_id} has more than one steady-state "
                f"{request.condition} request"
            )
        by_condition[request.condition][request.prompt_id] = request.client_wall_s
    left, right = by_condition[candidate], by_condition[reference]
    if not left or not right:
        raise ValueError("both conditions need steady-state requests")
    if set(left) != set(right):
        unmatched = sorted(set(left) ^ set(right))
        raise ValueError("incomplete pairs for prompts: " + ", ".join(unmatched))
    prompts = sorted(left)
    return paired_difference_ci(
        [left[p] for p in prompts],
        [right[p] for p in prompts],
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
    )
