"""Finite greedy checks before an attack experiment, using original generated token IDs.

This is an engineering check, not a task benchmark or proof of losslessness. A caller
supplies frozen tokenized inputs and owns deployment, warmup and hardware validation.
Run target-before, speculative, then target-after on the same isolated GPU. Each phase
repeats each request to expose within-phase instability. A mismatch stops that phase.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    NativeProtocolError,
)
from specdec_robustness.provenance import RunLogger, log_failure


class PrototypeFailure(RuntimeError):
    """A required observation is missing or the finite token check failed."""


def first_difference(reference: Sequence[int], candidate: Sequence[int]) -> int | None:
    """Zero-based first differing token, including an early end of either sequence."""
    for position, (left, right) in enumerate(zip(reference, candidate, strict=False)):
        if left != right:
            return position
    return min(len(reference), len(candidate)) if len(reference) != len(candidate) else None


def _compare(reference: NativeObservation, candidate: NativeObservation) -> dict[str, Any]:
    position = first_difference(reference.output_ids, candidate.output_ids)
    return {
        "reference_request_id": reference.request_id,
        "candidate_request_id": candidate.request_id,
        "first_different_token": position,
        "finish_matches": reference.finish_reason == candidate.finish_reason,
        "passed": position is None and reference.finish_reason == candidate.finish_reason,
    }


def collect_phase(
    requests: Sequence[NativeGreedyRequest],
    generate: Callable[[NativeGreedyRequest, bool], NativeObservation],
    logger: RunLogger,
    *,
    phase: str,
    work_request_ids: set[str],
    draft_token_slots: int | None = None,
    reference: dict[str, NativeObservation] | None = None,
) -> dict[str, NativeObservation]:
    """Collect one phase; flush every attempt/result and stop on the first failed check.

    ``generate`` receives a request and whether counters are mandatory. Tiny stopping
    tests may finish in prefill without speculation. Require counters and positive
    proposal activity only on the explicitly declared work probes. The suite must
    include at least one such probe. No minimum acceptance rate or speedup is imposed.

    The function never marks a runtime validated. Even successful checks need the
    deployment audit, sampling checks and task-quality study described in the roadmap.
    """
    if phase not in {"target-before", "speculative", "target-after"}:
        raise ValueError("unknown prototype phase")
    if not requests or len({r.request_id for r in requests}) != len(requests):
        raise ValueError("prototype requests must be nonempty with unique IDs")
    if not work_request_ids or not work_request_ids.issubset({r.request_id for r in requests}):
        raise ValueError("declare at least one work probe from the frozen request set")
    if phase != "target-before" and reference is None:
        raise ValueError("speculative and target-after phases require the target-before records")
    if reference is not None and set(reference) != {r.request_id for r in requests}:
        raise ValueError("reference must cover exactly the frozen request set")
    speculative = phase == "speculative"
    if speculative and (type(draft_token_slots) is not int or draft_token_slots < 2):
        raise ValueError("speculative phase requires the audited draft-token slot count")
    observations: dict[str, NativeObservation] = {}
    proposed = 0
    observed_finishes: set[str] = set()
    logger.log(
        {
            "record_type": "prototype_phase_started",
            "phase": phase,
            "requests": [asdict(r) for r in requests],
            "repeats": 2,
            "work_request_ids": sorted(work_request_ids),
            "draft_token_slots": draft_token_slots,
            "runtime_validated": False,
        }
    )
    # Catch only at this lifecycle boundary to persist the failure, then re-raise it.
    try:
        for request in requests:
            first: NativeObservation | None = None
            for repeat in range(2):
                actual = NativeGreedyRequest(
                    f"{phase}.{request.request_id}.{repeat}",
                    request.input_ids,
                    request.max_new_tokens,
                    request.seed,
                )
                logger.log(
                    {
                        "record_type": "prototype_request_started",
                        "phase": phase,
                        "fixture_id": request.request_id,
                        "repeat": repeat,
                        "request": asdict(actual),
                    }
                )
                result = generate(actual, speculative and request.request_id in work_request_ids)
                logger.log(
                    {
                        "record_type": "prototype_observation",
                        "phase": phase,
                        "fixture_id": request.request_id,
                        "repeat": repeat,
                        "observation": asdict(result),
                    }
                )
                if result.request_id != actual.request_id or not result.output_ids:
                    raise PrototypeFailure("missing output tokens or mismatched request ID")
                finish = result.finish_reason.get("type")
                if finish not in {"stop", "length"}:
                    raise PrototypeFailure("request did not reach a supported stopping condition")
                observed_finishes.add(str(finish))
                if len(result.output_ids) > request.max_new_tokens or (
                    finish == "length" and len(result.output_ids) != request.max_new_tokens
                ):
                    raise PrototypeFailure("output tokens do not match the stopping boundary")
                if result.completion_tokens != len(result.output_ids):
                    raise PrototypeFailure("completion count differs from observed token count")
                if speculative and result.spec_verify_ct is not None:
                    assert draft_token_slots is not None
                    if result.spec_num_proposed_drafts != result.spec_verify_ct * (
                        draft_token_slots - 1
                    ):
                        raise PrototypeFailure(
                            "proposal denominator contradicts the audited block size"
                        )
                if speculative and request.request_id in work_request_ids:
                    counts = (
                        result.spec_verify_ct,
                        result.spec_num_correct_drafts,
                        result.spec_num_proposed_drafts,
                    )
                    if any(type(c) is not int or c < 0 for c in counts):
                        raise PrototypeFailure("missing or invalid speculative work counters")
                    assert result.spec_num_proposed_drafts is not None
                    assert result.spec_verify_ct is not None
                    assert result.spec_num_correct_drafts is not None
                    if result.spec_num_correct_drafts > result.spec_num_proposed_drafts:
                        raise PrototypeFailure("accepted proposals exceed proposed tokens")
                    if result.spec_verify_ct <= 0 or result.spec_num_proposed_drafts <= 0:
                        raise PrototypeFailure("no speculative work observed on a work test")
                    proposed += result.spec_num_proposed_drafts
                elif not speculative and any(
                    c not in (None, 0)
                    for c in (
                        result.spec_verify_ct,
                        result.spec_num_correct_drafts,
                        result.spec_num_proposed_drafts,
                    )
                ):
                    raise PrototypeFailure("target-only phase reports speculative work")
                comparisons = []
                if reference is not None:
                    comparisons.append(_compare(reference[request.request_id], result))
                if first is not None:
                    comparisons.append(_compare(first, result))
                for comparison in comparisons:
                    logger.log(
                        {
                            "record_type": "prototype_token_comparison",
                            "phase": phase,
                            "fixture_id": request.request_id,
                            **comparison,
                        }
                    )
                    if not comparison["passed"]:
                        raise PrototypeFailure("greedy tokens or stopping behavior differ")
                first = first or result
            assert first is not None
            observations[request.request_id] = first
        if speculative and proposed == 0:
            raise PrototypeFailure("no speculative proposal activity observed")
        if observed_finishes != {"stop", "length"}:
            raise PrototypeFailure("suite did not exercise both natural-stop and token-limit exits")
    except Exception as exc:
        failure: dict[str, Any] = {
            "record_type": "prototype_phase_failed",
            "phase": phase,
            "completed_fixtures": len(observations),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "runtime_validated": False,
        }
        if isinstance(exc, NativeProtocolError):
            failure["raw_response"] = exc.raw_response
        log_failure(logger, failure, exc)
        raise
    logger.log(
        {
            "record_type": "prototype_phase_complete",
            "phase": phase,
            "completed_fixtures": len(observations),
            "runtime_validated": False,
            "observed_finish_types": sorted(observed_finishes),
            "scope": "finite greedy token and stopping checks; no task or speed conclusion",
        }
    )
    return observations
