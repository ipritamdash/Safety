"""Supplemental replay evidence; token disagreements are recorded, never certified.

The caller validates the complete frozen input/reference files and their model/hash
identities, audits server settings, and preserves fixture order across the three phases.
This collector repeats one unchanged fixture serially, retaining disagreements so that
later repeats and target-after controls can still be observed. Protocol, counter, and
settings errors remain fatal. The original prototype gate is unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    NativeProtocolError,
    parse_native_observation,
)
from specdec_robustness.prototype import first_difference
from specdec_robustness.provenance import RunLogger, log_failure


class DiagnosticFailure(RuntimeError):
    """Supplemental evidence is invalid or contradicts the declared configuration."""


def compare_diagnostic_observations(
    reference: NativeObservation, candidate: NativeObservation
) -> dict[str, Any]:
    """Describe token/stop agreement without turning it into a suite pass claim."""
    position = first_difference(reference.output_ids, candidate.output_ids)
    finish_matches = reference.finish_reason == candidate.finish_reason
    return {
        "reference_request_id": reference.request_id,
        "candidate_request_id": candidate.request_id,
        "first_different_token": position,
        "tokens_match": position is None,
        "finish_matches": finish_matches,
        "discrepancy_observed": position is not None or not finish_matches,
        "runtime_validated": False,
    }


def _validated_observation(
    result: NativeObservation,
    request: NativeGreedyRequest,
    *,
    speculative: bool,
    require_speculation: bool,
    draft_token_slots: int | None,
) -> NativeObservation:
    parsed = parse_native_observation(
        result.raw_response,
        request,
        require_speculation=require_speculation,
        latency_s=result.latency_s,
    )
    # Canonical JSON also distinguishes booleans from integer counter observations.
    if json.dumps(asdict(parsed), sort_keys=True, allow_nan=False) != json.dumps(
        asdict(result), sort_keys=True, allow_nan=False
    ):
        raise NativeProtocolError(
            "observation differs from its raw response", raw_response=result.raw_response
        )
    counts = (
        parsed.spec_verify_ct,
        parsed.spec_num_correct_drafts,
        parsed.spec_num_proposed_drafts,
    )
    if not speculative and any(count not in (None, 0) for count in counts):
        raise DiagnosticFailure("target-only phase reports speculative work")
    if speculative and parsed.spec_verify_ct is not None:
        assert draft_token_slots is not None
        if parsed.spec_num_proposed_drafts != parsed.spec_verify_ct * (draft_token_slots - 1):
            raise DiagnosticFailure("proposal denominator contradicts the audited block size")
    if require_speculation:
        assert parsed.spec_verify_ct is not None
        assert parsed.spec_num_proposed_drafts is not None
        if parsed.spec_verify_ct <= 0 or parsed.spec_num_proposed_drafts <= 0:
            raise DiagnosticFailure("no speculative work observed on a work test")
    return parsed


def collect_diagnostic_phase(
    request: NativeGreedyRequest,
    generate: Callable[[NativeGreedyRequest, bool], NativeObservation],
    logger: RunLogger,
    *,
    phase: str,
    draft_token_slots: int | None = None,
    reference: NativeObservation | None = None,
    require_speculation: bool = True,
) -> dict[str, Any]:
    """Replay a frozen fixture twice, saving disagreements and propagating other errors.

    Pass the saved target-before observation for both later phases. The caller may also
    supply it during a new target-before replay. ``require_speculation`` must come from
    the frozen fixture's work-probe flag: tiny stopping fixtures can legitimately omit
    counters. Any counters present are validated, and absent telemetry stays absent.
    """
    if phase not in {"target-before", "speculative", "target-after"}:
        raise ValueError("unknown diagnostic phase")
    if phase != "target-before" and reference is None:
        raise ValueError("speculative and target-after phases require a target-before reference")
    speculative = phase == "speculative"
    if speculative and (type(draft_token_slots) is not int or draft_token_slots != 8):
        raise ValueError("diagnostic speculative phase requires the audited 8 draft-token slots")
    if type(require_speculation) is not bool:
        raise ValueError("require_speculation must be the frozen boolean work-probe flag")
    required = speculative and require_speculation
    observations: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    logger.log(
        {
            "record_type": "diagnostic_fixture_started",
            "phase": phase,
            "fixture_id": request.request_id,
            "request": asdict(request),
            "repeats": 2,
            "require_speculation": required,
            "draft_token_slots": draft_token_slots,
            "runtime_validated": False,
        }
    )
    # This boundary persists protocol/counter/transport failures and always re-raises.
    try:
        if reference is not None:
            if reference.request_id != f"target-before.{request.request_id}.0":
                raise DiagnosticFailure(
                    "reference is not this fixture's first target-before repeat"
                )
            reference = _validated_observation(
                reference,
                NativeGreedyRequest(
                    reference.request_id,
                    request.input_ids,
                    request.max_new_tokens,
                    request.seed,
                ),
                speculative=False,
                require_speculation=False,
                draft_token_slots=None,
            )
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
                    "record_type": "diagnostic_request_started",
                    "phase": phase,
                    "fixture_id": request.request_id,
                    "repeat": repeat,
                    "request": asdict(actual),
                    "runtime_validated": False,
                }
            )
            result = generate(actual, required)
            logger.log(
                {
                    "record_type": "diagnostic_observation",
                    "phase": phase,
                    "fixture_id": request.request_id,
                    "repeat": repeat,
                    "observation": asdict(result),
                    "runtime_validated": False,
                }
            )
            result = _validated_observation(
                result,
                actual,
                speculative=speculative,
                require_speculation=required,
                draft_token_slots=draft_token_slots,
            )
            observations.append(asdict(result))
            for kind, comparison_reference in (
                ("target-before", reference),
                ("within-phase", first),
            ):
                if comparison_reference is None:
                    continue
                comparison = {
                    "comparison_kind": kind,
                    "repeat": repeat,
                    **compare_diagnostic_observations(comparison_reference, result),
                }
                comparisons.append(comparison)
                logger.log(
                    {
                        "record_type": "diagnostic_comparison",
                        "phase": phase,
                        "fixture_id": request.request_id,
                        **comparison,
                    }
                )
            first = first or result
    except Exception as exc:
        failure: dict[str, Any] = {
            "record_type": "diagnostic_fixture_failed",
            "phase": phase,
            "fixture_id": request.request_id,
            "collected_repeats": len(observations),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "runtime_validated": False,
        }
        if isinstance(exc, NativeProtocolError):
            failure["raw_response"] = exc.raw_response
        log_failure(logger, failure, exc)
        raise
    summary = {
        "status": "collected",
        "phase": phase,
        "fixture_id": request.request_id,
        "observations": observations,
        "comparisons": comparisons,
        "discrepancy_observed": any(item["discrepancy_observed"] for item in comparisons),
        "runtime_validated": False,
        "scope": "supplemental replay evidence; no full-suite pass or losslessness claim",
    }
    logger.log(
        {
            "record_type": "diagnostic_fixture_collected",
            **{key: value for key, value in summary.items() if key not in {"observations"}},
        }
    )
    return summary
