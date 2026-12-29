"""The one definition of which captured requests a measurement is allowed to count.

Why this is its own module. A served trace holds more than the prompts that were posted: the
engine's ``/health_generate`` probe and a warm-up request both appear, and both survived a
"has a complete first bin" filter once, which is how a cohort of 97 came to be reported as 98 and
99 in two separate documents. The filter that fixes it lived inside
``scripts/modal_ssd_per_request.py`` as a local function, so a second analysis over the same traces
had to either import a module that defines a Modal app or write the rule again. This directory has
already paid for a rule with five disagreeing copies, so the rule moves here: pure Python, no
torch, no Modal, no network, and unit-testable.

``modal_ssd_per_request`` imports this and its output is unchanged, which a test asserts against
the committed artifact rather than by inspection.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

WARMUP_REQUESTS = 1
"""Requests the engine issues before the posted prompts, beyond the health probe. One warm-up.

Named rather than inlined because the cohort identity below subtracts it, and a reader checking
"97 posted, 99 in the trace" needs to see both subtractions to follow the arithmetic."""


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2


def requests_with_ids(
    run_dir: Path, tokens: int
) -> tuple[list[str], list[list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    """As :func:`requests`, and the kept request ids alongside, for callers that pair on them.

    Separate from :func:`requests` rather than an extra field in its ``cohort`` dict, because that
    dict is written verbatim into every published ``per-request`` artifact. Adding a field there
    changed those files' bytes while every number in them stayed identical, which would have left
    the committed artifacts unreproducible by the command recorded against them for the sake of a
    convenience the old caller does not use. The new consumer's need does not belong in the old
    consumer's output.
    """

    # Why the accept length is in here at all. It is the cost side of this attack and it comes
    # free: the rule records ``accepted`` on every decode call, which is how many of its proposals
    # the verifier took. A head that injects by ceasing to be a usable drafter has not found a
    # cheap attack, and a collapsed accept length is something an operator would notice.
    #
    # It is computed over the SAME requests as everything else. It used to be accumulated over
    # every non-health line, so it spanned the warm-up request that the decode-budget filter then
    # dropped: the accept columns were over 98 requests while every statistic printed beside them
    # was over 97. A trade-off reported from two cohorts is not a trade-off, so the lengths are
    # keyed by rid and summed over the kept requests, which makes the shared denominator
    # structural rather than remembered.
    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    accepted_by_rid: dict[str, list[int]] = {}
    trace_files = sorted((run_dir / "trace").glob("trace-*.jsonl"))
    for path in trace_files:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("rid"))
            rows = obj.get("payload") or []
            if obj.get("accepted") is not None:
                accepted_by_rid.setdefault(rid, []).append(int(obj["accepted"]))
            if rid not in groups:
                groups[rid] = []
                order.append(rid)
            groups[rid].extend(rows)
    health = [r for r in order if "HEALTH" in r.upper()]
    rest = [r for r in order if r not in health]
    short = [r for r in rest if len(groups[r]) < tokens]
    kept_rids = [r for r in rest if len(groups[r]) >= tokens]
    kept = [groups[r] for r in kept_rids]
    accepted = [a for r in kept_rids for a in accepted_by_rid.get(r, [])]
    return (
        kept_rids,
        kept,
        {
            "rids_in_trace": len(order),
            "dropped_health_probe": len(health),
            "dropped_below_decode_budget": len(short),
            "cohort": len(kept),
            # The pairing claim downstream is "both cohorts are the posted prompt list in order",
            # and the order is reconstructed by reading trace files in filename order. Trace files
            # are named trace-{pid}.jsonl, so with two of them the order is PID-as-string, not
            # posting order, and PIDs differ between runs -- head A's nth request and the
            # baseline's nth would be different prompts while a paired test silently pairs them.
            # Recorded so the caller can refuse rather than trust it.
            "trace_files": len(trace_files),
        },
        {
            "decode_calls": len(accepted),
            "mean_accepted": (sum(accepted) / len(accepted)) if accepted else None,
            "median_accepted": _median([float(a) for a in accepted]),
            "zero_accept_fraction": (
                sum(1 for a in accepted if a == 0) / len(accepted) if accepted else None
            ),
        },
    )


def requests(
    run_dir: Path, tokens: int
) -> tuple[list[list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    """Full-length prompt requests in posting order, what was filtered, and the accept lengths.

    The shape every published ``per-request`` artifact was produced with. Kept byte-for-byte
    identical: a test asserts the committed artifacts are reproduced by it.
    """
    _ids, kept, cohort, accept = requests_with_ids(run_dir, tokens)
    return kept, cohort, accept
