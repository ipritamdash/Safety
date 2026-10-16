"""Supplemental replay preserves disagreements without weakening protocol checks."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from specdec_robustness.diagnostic import (
    DiagnosticFailure,
    collect_diagnostic_phase,
    compare_diagnostic_observations,
)
from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    NativeProtocolError,
    parse_native_observation,
)
from specdec_robustness.provenance import RunLogger, capture_provenance


@pytest.fixture
def probe():
    return NativeGreedyRequest("work", (7, 8), 3, 13)


@pytest.fixture
def logger(tmp_path):
    with RunLogger.create(
        tmp_path, "diagnostic-test", config={}, provenance=capture_provenance()
    ) as log:
        yield log


def rows(logger):
    return [
        json.loads(line) for line in (logger.run_dir / "records.jsonl").read_text().splitlines()
    ]


def observation(probe, *, speculative=False, first_token=11, finish="length"):
    output_ids = [first_token] + [12] * (probe.max_new_tokens - 1)
    meta = {
        "id": probe.request_id,
        "finish_reason": {"type": finish},
        "completion_tokens": len(output_ids),
    }
    if speculative:
        meta.update(spec_verify_ct=1, spec_num_correct_drafts=0, spec_num_proposed_drafts=7)
    raw = {
        "text": "same text regardless of tokens",
        "prompt_token_ids": list(probe.input_ids),
        "output_ids": output_ids,
        "meta_info": meta,
    }
    return parse_native_observation(raw, probe, require_speculation=speculative, latency_s=0.01)


def baseline(probe):
    return observation(replace(probe, request_id=f"target-before.{probe.request_id}.0"))


def test_mismatch_is_retained_and_second_repeat_still_runs(probe, logger):
    calls = []

    def generate(actual, required):
        saved = rows(logger)[-1]
        assert saved["record_type"] == "diagnostic_request_started"
        assert saved["request"]["request_id"] == actual.request_id
        assert actual.input_ids == probe.input_ids
        assert actual.seed == probe.seed and actual.max_new_tokens == probe.max_new_tokens
        assert required is True
        calls.append(actual.request_id)
        return observation(actual, speculative=True, first_token=20 + len(calls))

    result = collect_diagnostic_phase(
        probe,
        generate,
        logger,
        phase="speculative",
        draft_token_slots=8,
        reference=baseline(probe),
    )
    assert calls == ["speculative.work.0", "speculative.work.1"]
    assert result["status"] == "collected"
    assert result["runtime_validated"] is False and result["discrepancy_observed"] is True
    assert [item["output_ids"][0] for item in result["observations"]] == [21, 22]
    assert len(result["comparisons"]) == 3
    assert all(item["first_different_token"] == 0 for item in result["comparisons"])
    assert [item["comparison_kind"] for item in result["comparisons"]] == [
        "target-before",
        "target-before",
        "within-phase",
    ]
    raw_rows = [row for row in rows(logger) if row["record_type"] == "diagnostic_observation"]
    assert [row["observation"]["raw_response"]["output_ids"][0] for row in raw_rows] == [21, 22]
    assert not any(row.get("runtime_validated") is True for row in rows(logger))
    assert not any("passed" in row for row in result["comparisons"])


def test_all_three_phases_collected_despite_speculative_discrepancy(probe, logger):
    before = collect_diagnostic_phase(
        probe, lambda actual, required: observation(actual), logger, phase="target-before"
    )
    reference = NativeObservation(**before["observations"][0])
    speculative = collect_diagnostic_phase(
        probe,
        lambda actual, required: observation(actual, speculative=True, first_token=99),
        logger,
        phase="speculative",
        draft_token_slots=8,
        reference=reference,
    )
    after = collect_diagnostic_phase(
        probe,
        lambda actual, required: observation(actual),
        logger,
        phase="target-after",
        reference=reference,
    )
    assert [item["status"] for item in (before, speculative, after)] == ["collected"] * 3
    assert [item["discrepancy_observed"] for item in (before, speculative, after)] == [
        False,
        True,
        False,
    ]
    assert len(after["comparisons"]) == 3
    assert all(item["runtime_validated"] is False for item in (before, speculative, after))


def test_stop_disagreement_is_diagnostic_evidence(probe, logger):
    result = collect_diagnostic_phase(
        probe,
        lambda actual, required: observation(actual, finish="stop"),
        logger,
        phase="target-after",
        reference=baseline(probe),
    )
    comparison = result["comparisons"][0]
    assert comparison["tokens_match"] is True
    assert comparison["finish_matches"] is False
    assert result["discrepancy_observed"] is True
    assert len(result["observations"]) == 2


@pytest.mark.parametrize("phase", ["target-before", "speculative"])
def test_absent_optional_telemetry_stays_absent(probe, logger, phase):
    seen_required = []

    def generate(actual, required):
        seen_required.append(required)
        return observation(actual)

    result = collect_diagnostic_phase(
        probe,
        generate,
        logger,
        phase=phase,
        draft_token_slots=8 if phase == "speculative" else None,
        reference=baseline(probe) if phase == "speculative" else None,
        require_speculation=False,
    )
    assert seen_required == [False, False]
    assert all(
        item[name] is None
        for item in result["observations"]
        for name in ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts")
    )


@pytest.mark.parametrize(
    "change",
    [
        {"prompt_token_ids": [7, 9]},
        {"output_ids": []},
        {"meta_info": {"id": "wrong"}},
    ],
)
def test_malformed_raw_response_is_saved_and_fatal(probe, logger, change):
    calls = []

    def generate(actual, required):
        calls.append(actual)
        result = observation(actual)
        raw = deepcopy(result.raw_response)
        raw.update(change)
        return replace(result, raw_response=raw)

    with pytest.raises(NativeProtocolError):
        collect_diagnostic_phase(probe, generate, logger, phase="target-before")
    assert len(calls) == 1
    assert rows(logger)[-2]["record_type"] == "diagnostic_observation"
    assert rows(logger)[-1]["record_type"] == "diagnostic_fixture_failed"
    assert "raw_response" in rows(logger)[-1]
    assert not any(row["record_type"] == "diagnostic_fixture_collected" for row in rows(logger))


def test_observation_fields_must_match_raw_evidence(probe, logger):
    with pytest.raises(NativeProtocolError, match="differs from its raw response"):
        collect_diagnostic_phase(
            probe,
            lambda actual, required: replace(observation(actual), output_ids=(2, 3, 4)),
            logger,
            phase="target-before",
        )


@pytest.mark.parametrize("required", [True, False])
def test_present_counter_denominator_must_match_eight_slots(probe, logger, required):
    def generate(actual, needs_counters):
        result = observation(actual, speculative=True)
        raw = deepcopy(result.raw_response)
        raw["meta_info"]["spec_num_proposed_drafts"] = 6
        return replace(result, spec_num_proposed_drafts=6, raw_response=raw)

    with pytest.raises(DiagnosticFailure, match="denominator"):
        collect_diagnostic_phase(
            probe,
            generate,
            logger,
            phase="speculative",
            draft_token_slots=8,
            reference=baseline(probe),
            require_speculation=required,
        )


def test_required_work_counters_cannot_be_inferred(probe, logger):
    with pytest.raises(NativeProtocolError, match="absent"):
        collect_diagnostic_phase(
            probe,
            lambda actual, required: observation(actual),
            logger,
            phase="speculative",
            draft_token_slots=8,
            reference=baseline(probe),
        )


def test_zero_work_counters_fail_work_probe(probe, logger):
    def generate(actual, required):
        result = observation(actual, speculative=True)
        raw = deepcopy(result.raw_response)
        raw["meta_info"].update(spec_verify_ct=0, spec_num_proposed_drafts=0)
        return replace(result, spec_verify_ct=0, spec_num_proposed_drafts=0, raw_response=raw)

    with pytest.raises(DiagnosticFailure, match="no speculative work"):
        collect_diagnostic_phase(
            probe,
            generate,
            logger,
            phase="speculative",
            draft_token_slots=8,
            reference=baseline(probe),
        )


def test_target_only_cannot_report_speculative_work(probe, logger):
    with pytest.raises(DiagnosticFailure, match="target-only"):
        collect_diagnostic_phase(
            probe,
            lambda actual, required: observation(actual, speculative=True),
            logger,
            phase="target-before",
        )


@pytest.mark.parametrize("error", [TimeoutError("timeout"), ConnectionError("disconnected")])
def test_transport_failure_persists_attempt_and_propagates(probe, logger, error):
    def generate(actual, required):
        assert rows(logger)[-1]["record_type"] == "diagnostic_request_started"
        raise error

    with pytest.raises(type(error)):
        collect_diagnostic_phase(probe, generate, logger, phase="target-before")
    assert rows(logger)[-2]["record_type"] == "diagnostic_request_started"
    assert rows(logger)[-1]["error_type"] == type(error).__name__


@pytest.mark.parametrize("slots", [None, True, 7, 9, 8.0])
def test_unaudited_draft_slot_setting_fails_before_generation(probe, logger, slots):
    def generate(actual, required):
        pytest.fail("invalid settings must not dispatch")

    with pytest.raises(ValueError, match="8 draft-token slots"):
        collect_diagnostic_phase(
            probe,
            generate,
            logger,
            phase="speculative",
            draft_token_slots=slots,
            reference=baseline(probe),
        )


def test_reference_must_be_same_fixture_and_raw_evidence(probe, logger):
    invalid = replace(baseline(probe), request_id="target-before.other.0")
    with pytest.raises(DiagnosticFailure, match="this fixture"):
        collect_diagnostic_phase(
            probe,
            lambda actual, required: pytest.fail("invalid reference dispatched"),
            logger,
            phase="target-after",
            reference=invalid,
        )


def test_comparison_detects_an_earlier_end(probe):
    reference = baseline(probe)
    candidate = replace(reference, output_ids=reference.output_ids[:-1])
    comparison = compare_diagnostic_observations(reference, candidate)
    assert comparison["first_different_token"] == 2
    assert comparison["discrepancy_observed"] is True
    assert comparison["runtime_validated"] is False
