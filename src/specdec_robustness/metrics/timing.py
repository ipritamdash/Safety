"""Post-warmup request-time summaries with the recording mode and run pairs declared.

Every saved prototype run so far timed requests under full tensor recording, one
request at a time, with the first request of each server process carrying model
warmup. This module does the bookkeeping for later timing runs on explicit
records. It infers nothing: each request's serving process, its order in that
process, its recording mode and its run pair are declared by the caller from the
run's own evidence.

Dropping a declared number of warmup requests is an exclusion rule. It does not
establish that the remaining requests are in a steady state; drift, caching and
allocator effects can persist and must be checked separately.

Repeated requests served by one target/speculative server pair share process
state, so they are not independent observations. Per-condition summaries are
therefore descriptive, with no interval. A contrast interval is computed only by
resampling explicitly declared run pairs, each an independently started pair of
serving processes; their independence is the caller's declaration. With fewer
than two run pairs the contrast is reported without an interval.

Client wall time and server end-to-end time are request intervals, not GPU kernel
time, and nothing here is a tuned serving result.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from specdec_robustness.stats import BootstrapCI, paired_difference_ci

__all__ = [
    "TimedRequest",
    "ConditionTiming",
    "PairedTiming",
    "post_warmup",
    "summarize",
    "paired_wall_difference",
]

INTERPRETATION = (
    "Descriptive request intervals after a declared warmup exclusion, which does not "
    "establish steady state; requests within one serving process are not independent; "
    "not GPU kernel time and not a tuned serving result."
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
    """One completed request, with its serving context declared.

    ``order`` counts requests served by ``process_id`` before this one, starting at
    zero. ``run_pair`` names the independently started target/speculative serving
    pair the process belongs to. ``recording_mode`` names the instrumentation
    active in that process, taken from the run's configuration record.
    ``server_e2e_s`` may be ``None`` when the server did not report it.
    """

    condition: str
    prompt_id: str
    run_pair: str
    process_id: str
    order: int
    client_wall_s: float
    completion_tokens: int
    recording_mode: str
    server_e2e_s: float | None = None

    def __post_init__(self) -> None:
        for name in ("condition", "prompt_id", "run_pair", "process_id", "recording_mode"):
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
    """Descriptive only: no interval, because requests share serving processes.

    The token rate is unknown when total client time is zero or its quotient cannot
    be represented as a finite float. The requests remain in every other summary.
    """

    condition: str
    recording_mode: str
    warmup_requests: int
    n_requests: int
    excluded_warmup: int
    processes: int
    run_pairs: int
    median_client_wall_s: float
    mean_client_wall_s: float
    min_client_wall_s: float
    max_client_wall_s: float
    mean_completion_tokens: float
    tokens_per_client_second: float | None
    mean_server_e2e_s: float | None
    client_token_rate_status: str = "defined"
    interpretation: str = INTERPRETATION

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PairedTiming:
    """Candidate minus reference client wall time, aggregated by declared run pair."""

    candidate: str
    reference: str
    warmup_requests: int
    n_prompt_pairs: int
    n_run_pairs: int
    mean_difference_s: float
    run_pair_mean_differences_s: dict[str, float]
    interval: BootstrapCI | None
    interval_status: str
    interpretation: str = INTERPRETATION

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["interval"] = None if self.interval is None else self.interval.to_dict()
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
    owners: dict[str, tuple[str, str]] = {}
    seen: set[tuple[str, int]] = set()
    for request in requests:
        owner = (request.run_pair, request.condition)
        if owners.setdefault(request.process_id, owner) != owner:
            raise ValueError(
                f"process {request.process_id} must serve one condition in one run pair"
            )
        key = (request.process_id, request.order)
        if key in seen:
            raise ValueError(f"duplicate order {request.order} in process {request.process_id}")
        seen.add(key)
    for process in owners:
        orders = sorted(r.order for r in requests if r.process_id == process)
        if orders != list(range(len(orders))):
            raise ValueError(f"process {process} has a gap in its declared request orders")
        if len(orders) <= warmup_requests:
            raise ValueError(f"process {process} has no request after the declared warmup")


def post_warmup(
    requests: Sequence[TimedRequest], *, warmup_requests: int
) -> list[TimedRequest]:
    """Drop the first ``warmup_requests`` of every serving process; this is not steady state."""
    _validate(requests, warmup_requests)
    return [r for r in requests if r.order >= warmup_requests]


def summarize(
    requests: Sequence[TimedRequest], *, warmup_requests: int
) -> dict[str, ConditionTiming]:
    """Per-condition descriptive summaries after the declared warmup exclusion."""
    kept = post_warmup(requests, warmup_requests=warmup_requests)
    result: dict[str, ConditionTiming] = {}
    for condition in sorted({r.condition for r in requests}):
        rows = [r for r in kept if r.condition == condition]
        walls = [r.client_wall_s for r in rows]
        tokens = [r.completion_tokens for r in rows]
        servers = [r.server_e2e_s for r in rows]
        total_wall = math.fsum(walls)
        token_rate = math.fsum(tokens) / total_wall if total_wall > 0 else None
        rate_status = "defined" if token_rate is not None else "undefined_zero_total_wall_time"
        if token_rate is not None and not math.isfinite(token_rate):
            token_rate = None
            rate_status = "not_representable_as_finite_float"
        result[condition] = ConditionTiming(
            condition=condition,
            recording_mode=rows[0].recording_mode,
            warmup_requests=warmup_requests,
            n_requests=len(rows),
            excluded_warmup=sum(1 for r in requests if r.condition == condition) - len(rows),
            processes=len({r.process_id for r in rows}),
            run_pairs=len({r.run_pair for r in rows}),
            median_client_wall_s=float(statistics.median(walls)),
            mean_client_wall_s=total_wall / len(walls),
            min_client_wall_s=min(walls),
            max_client_wall_s=max(walls),
            mean_completion_tokens=math.fsum(tokens) / len(tokens),
            tokens_per_client_second=token_rate,
            client_token_rate_status=rate_status,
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
) -> PairedTiming:
    """Candidate minus reference client wall time, with run pairs as the only clusters.

    Within each declared run pair, every prompt must have exactly one post-warmup
    request in each condition; an incomplete pair is an error, not a silent
    exclusion. The interval resamples whole run pairs and is reported only when at
    least two run pairs exist. With one run pair the difference is descriptive and
    ``interval`` is ``None``. A difference is not a speedup claim.
    """
    if candidate == reference:
        raise ValueError("candidate and reference conditions must differ")
    kept = post_warmup(requests, warmup_requests=warmup_requests)
    walls: dict[tuple[str, str, str], float] = {}
    for request in kept:
        if request.condition not in (candidate, reference):
            continue
        key = (request.run_pair, request.prompt_id, request.condition)
        if key in walls:
            raise ValueError(
                f"prompt {request.prompt_id} has more than one post-warmup "
                f"{request.condition} request in run pair {request.run_pair}"
            )
        walls[key] = request.client_wall_s
    run_pairs = sorted({pair for pair, _, _ in walls})
    if not run_pairs:
        raise ValueError("both conditions need post-warmup requests")
    left: list[float] = []
    right: list[float] = []
    clusters: list[str] = []
    for pair in run_pairs:
        cand = {p for r, p, c in walls if r == pair and c == candidate}
        ref = {p for r, p, c in walls if r == pair and c == reference}
        if not cand or not ref:
            raise ValueError(f"run pair {pair} lacks one of the two conditions")
        if cand != ref:
            unmatched = sorted(cand ^ ref)
            raise ValueError(
                f"incomplete pairs in run pair {pair} for prompts: " + ", ".join(unmatched)
            )
        for prompt in sorted(cand):
            left.append(walls[(pair, prompt, candidate)])
            right.append(walls[(pair, prompt, reference)])
            clusters.append(pair)
    differences = [a - b for a, b in zip(left, right, strict=True)]
    per_pair = {
        pair: math.fsum(d for d, c in zip(differences, clusters, strict=True) if c == pair)
        / clusters.count(pair)
        for pair in run_pairs
    }
    interval: BootstrapCI | None = None
    status = "not_estimable_fewer_than_two_run_pairs"
    if len(run_pairs) >= 2:
        interval = paired_difference_ci(
            left,
            right,
            clusters=clusters,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        )
        status = "run_pair_cluster_bootstrap"
    return PairedTiming(
        candidate=candidate,
        reference=reference,
        warmup_requests=warmup_requests,
        n_prompt_pairs=len(differences),
        n_run_pairs=len(run_pairs),
        mean_difference_s=math.fsum(differences) / len(differences),
        run_pair_mean_differences_s=per_pair,
        interval=interval,
        interval_status=status,
    )
