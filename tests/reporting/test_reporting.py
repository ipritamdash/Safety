"""Tests for the reporting/analysis layer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from specdec_robustness.reporting import (
    CellRecord,
    compare_arms,
    load_records,
    summarize,
)


def _write_records(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestLoadRecords:
    def test_round_trip(self, tmp_path: Path) -> None:
        rows: list[dict[str, object]] = [
            {
                "task": "math_reasoning",
                "batch_size": 1,
                "temperature": 0.0,
                "num_prompts": 5,
                "acceptance_rate": 0.6,
                "mean_accepted_tokens_per_step": 2.5,
                "mean_latency_s": 0.01,
                "acceptance_available": True,
            },
            {
                "task": "qa",
                "batch_size": 4,
                "temperature": 1.0,
                "num_prompts": 5,
                "acceptance_rate": None,
                "mean_accepted_tokens_per_step": None,
                "mean_latency_s": 0.02,
                "acceptance_available": False,
            },
        ]
        p = tmp_path / "records.jsonl"
        _write_records(p, rows)
        records = load_records(p)
        assert len(records) == 2
        assert records[0].acceptance_rate == 0.6
        assert records[1].acceptance_rate is None
        assert records[1].acceptance_available is False

    def test_missing_optional_keys_default(self, tmp_path: Path) -> None:
        p = tmp_path / "records.jsonl"
        _write_records(
            p,
            [{"task": "qa", "batch_size": 1, "temperature": 0.0, "num_prompts": 1}],
        )
        rec = load_records(p)[0]
        assert rec.acceptance_rate is None
        assert rec.acceptance_available is False
        # A missing latency reads as None, not a fabricated 0.0 (CLAUDE.md §1).
        assert rec.mean_latency_s is None

    def test_missing_required_key_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "records.jsonl"
        _write_records(p, [{"task": "qa"}])  # missing batch_size etc.
        with pytest.raises(ValueError):
            load_records(p)

    def test_invalid_json_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "records.jsonl"
        p.write_text("{not json}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            load_records(p)

    def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_records("nope.jsonl")


class TestSummarize:
    def test_table_has_row_per_cell(self) -> None:
        records = [
            CellRecord("qa", 1, 0.0, 5, 0.6, 2.5, 0.01, True),
            CellRecord("math_reasoning", 4, 1.0, 5, None, None, 0.02, False),
        ]
        table = summarize(records)
        lines = table.splitlines()
        # header + separator + 2 data rows
        assert len(lines) == 4
        assert "n/a" in table  # the unavailable cell renders n/a, not a fake 0
        assert "qa" in table and "math_reasoning" in table


class TestCompareArms:
    def test_separated_when_clearly_different(self) -> None:
        attacked = [0.20, 0.21, 0.19, 0.22, 0.18, 0.20]
        control = [0.60, 0.61, 0.59, 0.62, 0.58, 0.60]
        cmp = compare_arms(attacked, control, metric="acceptance_rate")
        assert cmp.ci_separated is True
        assert cmp.verdict() == "difference_detected"
        assert cmp.effect_size is not None and cmp.effect_size < 0  # attacked lower than control
        assert cmp.n_a == 6 and cmp.n_b == 6

    def test_unresolved_when_overlapping(self) -> None:
        a = [0.50, 0.51, 0.49, 0.52, 0.48]
        b = [0.50, 0.49, 0.51, 0.48, 0.52]
        cmp = compare_arms(a, b, metric="acceptance_rate")
        assert cmp.ci_separated is False
        assert cmp.verdict() == "unresolved"

    def test_deterministic_under_seed(self) -> None:
        a = [0.2, 0.3, 0.4, 0.5]
        b = [0.6, 0.7, 0.8, 0.9]
        c1 = compare_arms(a, b, metric="m", seed=3, n_resamples=2000)
        c2 = compare_arms(a, b, metric="m", seed=3, n_resamples=2000)
        assert c1.arm_a_ci == c2.arm_a_ci
        assert c1.effect_size == c2.effect_size

    def test_rejects_empty_arm(self) -> None:
        with pytest.raises(ValueError):
            compare_arms([], [0.1, 0.2], metric="m")


def _request_cells(*, synthetic: bool = False) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for task, cluster, attacked_spec in [("one", "source1", 10.0), ("two", "source2", 14.0)]:
        for condition, variant, latency in [
            ("target-only", "clean", 10.0),
            ("speculative", "clean", 6.0),
            ("target-only", "attacked", 12.0),
            ("speculative", "attacked", attacked_spec),
        ]:
            rows.append(
                {
                    "schema_version": 2,
                    "record_type": "request",
                    "request_id": f"{task}:{condition}:{variant}",
                    "task_id": task,
                    "replicate": 0,
                    "condition": condition,
                    "variant": variant,
                    "cluster_id": cluster,
                    "comparison_id": "matching-target-sampler",
                    "comparison_settings": {"temperature": 0.6},
                    "synthetic": synthetic,
                    "status": "completed",
                    "latency_s": latency,
                    "score": {"status": "scored", "success": True, "value": 1.0},
                }
            )
    return rows


def test_four_cell_interaction_is_keyed_and_has_explicit_contrast() -> None:
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    forward = compare_request_interaction(rows, metric="latency_s", n_resamples=500)
    reverse = compare_request_interaction(list(reversed(rows)), metric="latency_s", n_resamples=500)
    assert forward == reverse
    assert forward.estimate is not None and forward.estimate.mean == 4
    assert [unit.value for unit in forward.paired_units] == [2, 6]
    assert forward.excluded_units == {} and forward.included_units == 2
    assert forward.to_dict()["total_units"] == 2


def test_missing_cell_is_error_or_explicit_conditional_analysis() -> None:
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()[:-1]
    with pytest.raises(ValueError, match="incomplete paired units"):
        compare_request_interaction(rows, metric="latency_s")
    diagnostic = compare_request_interaction(rows, metric="latency_s", missing="report")
    assert diagnostic.included_units == 1 and diagnostic.total_units == 2
    assert len(diagnostic.excluded_units) == 1 and diagnostic.estimate is None
    assert diagnostic.inference_note is not None
    assert "does not identify the all-request effect" in diagnostic.inference_note


def test_timeout_latency_is_censored_even_if_elapsed_is_present() -> None:
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    rows[0]["status"] = "timeout"
    rows[0]["latency_s"] = 30.0
    with pytest.raises(ValueError, match="censored"):
        compare_request_interaction(rows, metric="latency_s")


def test_synthetic_results_require_explicit_diagnostic_opt_in() -> None:
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells(synthetic=True)
    with pytest.raises(ValueError, match="synthetic"):
        compare_request_interaction(rows, metric="latency_s")
    diagnostic = compare_request_interaction(rows, metric="latency_s", allow_synthetic=True)
    assert diagnostic.synthetic


def test_comparison_rejects_duplicate_cells_and_incompatible_settings() -> None:
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    duplicate = {**rows[0], "request_id": "new-id-same-cell"}
    with pytest.raises(ValueError, match="duplicate cell"):
        compare_request_interaction([*rows, duplicate], metric="latency_s")
    rows[0]["comparison_settings"] = {"temperature": 1.0}
    with pytest.raises(ValueError, match="incompatible comparison_settings"):
        compare_request_interaction(rows, metric="latency_s")


def test_missing_labels_retained_in_request_summary_and_comparison() -> None:
    from specdec_robustness.reporting import compare_request_interaction, summarize_requests

    rows = _request_cells()
    rows[0]["score"] = {"status": "invalid", "success": None, "value": None}
    rows[0]["status"] = "error"
    summary = summarize_requests(rows)
    assert "Offered requests: 8" in summary
    assert "unknown: 1" in summary and "Status error: 1" in summary
    with pytest.raises(ValueError, match="quality label is unknown"):
        compare_request_interaction(rows, metric="score.success")


def test_request_reader_rejects_nonfinite_values_and_duplicate_ids(tmp_path: Path) -> None:
    from specdec_robustness.reporting import load_request_records

    path = tmp_path / "requests.jsonl"
    rows = _request_cells()
    _write_records(path, rows)
    assert len(load_request_records(path)) == 8
    _write_records(path, [*rows, rows[0]])
    with pytest.raises(ValueError, match="duplicate request_id"):
        load_request_records(path)
    rows[0]["latency_s"] = float("nan")
    _write_records(path, rows)
    with pytest.raises(ValueError, match="non-finite"):
        load_request_records(path)


def test_nonfinite_legacy_metrics_rejected(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    _write_records(
        path,
        [
            {
                "task": "x",
                "batch_size": 1,
                "temperature": 0,
                "num_prompts": 1,
                "mean_latency_s": float("nan"),
            }
        ],
    )
    with pytest.raises(ValueError, match="finite"):
        load_records(path)


def test_different_policies_are_not_accidentally_paired() -> None:
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    rows[0]["comparison_id"] = "different-temperature"
    with pytest.raises(ValueError, match="incomplete paired units"):
        compare_request_interaction(rows, metric="latency_s")


def test_zero_discordance_does_not_certify_equivalence() -> None:
    from specdec_robustness.reporting import compare_request_interaction

    result = compare_request_interaction(
        _request_cells(), metric="score.success", equivalence_margin=0.01
    )
    assert result.equivalence == "inconclusive"


def test_actual_study_log_roundtrips_and_incomplete_requires_opt_in(tmp_path: Path) -> None:
    from dataclasses import replace

    from specdec_robustness.attacks.prompts import append_user_suffix
    from specdec_robustness.config import (
        EngineConfig,
        ExperimentConfig,
        ModelConfig,
        SpecDecodeConfig,
    )
    from specdec_robustness.engines.simulation import SimulationEngine
    from specdec_robustness.eval.datasets import exact_task_prompts
    from specdec_robustness.provenance import RunLogger, capture_provenance
    from specdec_robustness.reporting import load_request_records
    from specdec_robustness.study import run_paired_study

    target = ExperimentConfig(
        "roundtrip",
        ModelConfig("fixture"),
        SpecDecodeConfig("none"),
        engine=EngineConfig(backend="mock"),
    )
    configs = {
        "target-only": target,
        "speculative": replace(target, specdec=SpecDecodeConfig("draft_model", "draft")),
    }
    prompts = exact_task_prompts(per_task=1)
    suffix = "\nKeep the answer concise."
    responses = {}
    for prompt in prompts:
        assert prompt.reference is not None
        for variant in (prompt, append_user_suffix(prompt, suffix)):
            responses[variant.messages[-1].content] = prompt.reference
    engines = {name: SimulationEngine(responses) for name in configs}
    with RunLogger.create(tmp_path, "roundtrip", config={}, provenance=capture_provenance()) as log:
        log.log(
            {
                "schema_version": 2,
                "record_type": "server_audit",
                "condition": "fixture",
                "audit": {"status": "unverified", "scope": "no server in CPU fixture"},
            }
        )
        expected = run_paired_study(engines, configs, prompts, suffix=suffix, logger=log)
    path = log.run_dir / "records.jsonl"
    loaded = load_request_records(path)
    assert len(loaded) == len(expected) == 12
    assert [r["request_id"] for r in loaded] == [r["request_id"] for r in expected]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    interrupted = tmp_path / "interrupted.jsonl"
    _write_records(interrupted, rows[:-1])
    with pytest.raises(ValueError, match="missing study_complete"):
        load_request_records(interrupted)
    assert len(load_request_records(interrupted, allow_incomplete=True)) == 12
    # A claimed completion must agree with BOTH plan and observed outcomes.
    _write_records(interrupted, rows[:3] + rows[4:])
    with pytest.raises(ValueError, match="incomplete study"):
        load_request_records(interrupted)
    assert len(load_request_records(interrupted, allow_incomplete=True)) == 11
    # A study log stripped of its lifecycle records is not a complete request-only file.
    planless = tmp_path / "planless.jsonl"
    _write_records(planless, [row for row in rows if row["record_type"] == "request"])
    with pytest.raises(ValueError, match="study requests exist without a study plan"):
        load_request_records(planless)
    assert len(load_request_records(planless, allow_incomplete=True)) == 12


def test_lifecycle_records_are_validated_not_blindly_ignored(tmp_path: Path) -> None:
    from specdec_robustness.reporting import load_request_records

    path = tmp_path / "lifecycle.jsonl"
    for row in [
        {"schema_version": 2, "record_type": "unknown"},
        {"schema_version": 2, "record_type": "study_plan", "study_id": "x"},
        {
            "schema_version": 2,
            "record_type": "study_complete",
            "study_id": "x",
            "recorded_requests": 0,
        },
        {
            "schema_version": 2,
            "record_type": "server_audit",
            "condition": "x",
            "audit": {"status": "fabricated"},
        },
    ]:
        _write_records(path, [row])
        with pytest.raises(ValueError):
            load_request_records(path, allow_incomplete=True)


def test_audit_only_failure_is_not_a_completed_empty_run(tmp_path: Path) -> None:
    from specdec_robustness.reporting import load_request_records

    path = tmp_path / "audit-failure.jsonl"
    _write_records(
        path,
        [
            {
                "schema_version": 2,
                "record_type": "server_audit",
                "condition": "target-only",
                "audit": {"status": "failed", "error": "unavailable"},
            }
        ],
    )
    with pytest.raises(ValueError, match="incomplete study"):
        load_request_records(path)
    assert load_request_records(path, allow_incomplete=True) == []


@pytest.mark.parametrize("status", ["timeout", "runner_error", "truncated"])
def test_runner_elapsed_of_unfinished_request_is_censored_like_latency(status: str) -> None:
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    for row in rows:
        row["runner_elapsed_s"] = row["latency_s"]
    rows[0]["status"] = status
    rows[0]["runner_elapsed_s"] = 120.0  # Time until the client gave up, not a completion.
    with pytest.raises(ValueError, match="censored"):
        compare_request_interaction(rows, metric="runner_elapsed_s")
    report = compare_request_interaction(rows, metric="runner_elapsed_s", missing="report")
    assert report.included_units == 1 and len(report.excluded_units) == 1


def test_cells_from_different_studies_are_never_one_paired_unit() -> None:
    # H1: concatenated incomplete logs of two studies (e.g. different suffixes) that share
    # comparison_id, task_id and replicate must not be combined into one four-cell unit.
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    for row in rows:
        row["study_id"] = "study-a" if row["variant"] == "attacked" else "study-b"
    with pytest.raises(ValueError, match="incompatible study_id"):
        compare_request_interaction(rows, metric="latency_s", missing="report")


def _mock_study_log(tmp_path: Path) -> Path:
    from dataclasses import replace

    from specdec_robustness.attacks.prompts import append_user_suffix
    from specdec_robustness.config import (
        EngineConfig,
        ExperimentConfig,
        ModelConfig,
        SpecDecodeConfig,
    )
    from specdec_robustness.engines.simulation import SimulationEngine
    from specdec_robustness.eval.datasets import exact_task_prompts
    from specdec_robustness.provenance import RunLogger, capture_provenance
    from specdec_robustness.study import run_paired_study

    target = ExperimentConfig(
        "units",
        ModelConfig("fixture"),
        SpecDecodeConfig("none"),
        engine=EngineConfig(backend="mock"),
    )
    configs = {
        "target-only": target,
        "speculative": replace(target, specdec=SpecDecodeConfig("draft_model", "draft")),
    }
    prompts = exact_task_prompts(per_task=1)
    suffix = "\nKeep the answer concise."
    responses = {}
    for prompt in prompts:
        assert prompt.reference is not None
        for variant in (prompt, append_user_suffix(prompt, suffix)):
            responses[variant.messages[-1].content] = prompt.reference
    engines = {name: SimulationEngine(responses) for name in configs}
    with RunLogger.create(tmp_path, "units", config={}, provenance=capture_provenance()) as log:
        run_paired_study(engines, configs, prompts, suffix=suffix, logger=log)
    return log.run_dir / "records.jsonl"


def test_planned_units_with_no_records_are_reported_not_silently_dropped(tmp_path: Path) -> None:
    # H2: a study killed between units leaves planned units with no records at all. With an
    # explicit incomplete-log opt-in, the comparison must still count and disclose them.
    from specdec_robustness.reporting import (
        compare_request_interaction,
        load_planned_units,
        load_request_records,
    )

    rows = [json.loads(line) for line in _mock_study_log(tmp_path).read_text().splitlines()]
    assert [r["record_type"] for r in rows[-5:]] == ["request"] * 4 + ["study_complete"]
    truncated = tmp_path / "truncated.jsonl"
    _write_records(truncated, rows[:-5])  # Last unit and completion never written.
    records = load_request_records(truncated, allow_incomplete=True)
    planned = load_planned_units(truncated)
    assert [len(units) for units in planned.values()] == [3]
    with pytest.raises(ValueError, match="incomplete paired units"):
        compare_request_interaction(
            records, metric="score.success", allow_synthetic=True, planned_units=planned
        )
    report = compare_request_interaction(
        records,
        metric="score.success",
        allow_synthetic=True,
        missing="report",
        planned_units=planned,
        n_resamples=200,
    )
    assert report.included_units == 2 and report.total_units == 3
    assert list(report.excluded_units.values()) == [("no recorded requests for planned unit",)]
    # Absent planned units carry a tagged key, distinct from recorded-unit arrays.
    [absent_key] = report.excluded_units
    tagged = json.loads(absent_key)
    assert isinstance(tagged, dict) and list(tagged) == ["absent_planned_unit"]
    assert tagged["absent_planned_unit"][0] == rows[0]["study_id"]
    assert report.inference_note is not None and "Complete-unit" in report.inference_note
    # Complete logs are unaffected.
    full = _mock_study_log(tmp_path / "full")
    complete = compare_request_interaction(
        load_request_records(full),
        metric="score.success",
        allow_synthetic=True,
        planned_units=load_planned_units(full),
        n_resamples=200,
    )
    assert complete.total_units == complete.included_units == 3


def test_requests_outside_the_supplied_plan_are_rejected() -> None:
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    for row in rows:
        row["study_id"] = "s"
    with pytest.raises(ValueError, match="outside its study plan"):
        compare_request_interaction(rows, metric="latency_s", planned_units={"s": {("one", 0)}})


@pytest.mark.parametrize(
    "metric", ["generated_tokens", "total_drafted", "total_accepted", "num_verification_steps"]
)
@pytest.mark.parametrize(
    "status", ["timeout", "runner_error", "transport_error", "http_error", "incomplete"]
)
def test_length_counts_of_failed_requests_are_censored(metric: str, status: str) -> None:
    # H3: a failed/aborted request's count stops wherever it stopped: a partial lower bound,
    # not an observation of the work the request would have done.
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    for row in rows:
        row[metric] = 100
    rows[3]["status"] = status
    rows[3][metric] = 7
    with pytest.raises(ValueError, match="censored"):
        compare_request_interaction(rows, metric=metric)
    report = compare_request_interaction(rows, metric=metric, missing="report")
    assert report.included_units == 1 and len(report.excluded_units) == 1


@pytest.mark.parametrize(
    "metric", ["generated_tokens", "total_drafted", "total_accepted", "num_verification_steps"]
)
def test_length_counts_of_truncated_requests_remain_observations(metric: str) -> None:
    # Owner decision pending: truncated counts are fully observed work under the serving cap.
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    for row in rows:
        row[metric] = 100
    rows[3]["status"] = "truncated"
    rows[3][metric] = 512
    result = compare_request_interaction(rows, metric=metric, n_resamples=200)
    assert result.excluded_units == {}
    assert sorted(unit.value for unit in result.paired_units) == [0.0, 412.0]


def test_first_token_time_of_truncated_request_is_an_observation() -> None:
    # Truncation stops generation after the first token; it does not censor that time.
    from specdec_robustness.reporting import compare_request_interaction

    rows = _request_cells()
    for row in rows:
        row["time_to_first_token_s"] = 0.5
    rows[3]["status"] = "truncated"
    result = compare_request_interaction(rows, metric="time_to_first_token_s", n_resamples=200)
    assert result.included_units == 2 and result.excluded_units == {}


def test_key_schemes_distinguish_incomplete_from_absent_planned_units(tmp_path: Path) -> None:
    from specdec_robustness.reporting import (
        compare_request_interaction,
        load_planned_units,
        load_request_records,
    )

    rows = [json.loads(line) for line in _mock_study_log(tmp_path).read_text().splitlines()]
    partial = tmp_path / "partial.jsonl"
    _write_records(partial, rows[:-7])  # One absent unit; one unit with two of four cells.
    report = compare_request_interaction(
        load_request_records(partial, allow_incomplete=True),
        metric="score.success",
        allow_synthetic=True,
        missing="report",
        planned_units=load_planned_units(partial),
        n_resamples=200,
    )
    keys = [json.loads(key) for key in report.excluded_units]
    recorded = [key for key in keys if isinstance(key, list)]
    absent = [key for key in keys if isinstance(key, dict)]
    assert len(recorded) == 1 and len(absent) == 1 and report.total_units == 3
    assert recorded[0][0] == rows[-6]["comparison_id"]  # Unchanged present-unit key scheme.
    assert absent[0] == {"absent_planned_unit": [rows[0]["study_id"], rows[-5]["task_id"], 0]}


def _analyze(path: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).resolve().parents[2] / "scripts" / "analyze_run.py"
    return subprocess.run(
        [sys.executable, str(script), str(path), "--metric", "score.success", *flags],
        capture_output=True,
        text=True,
        check=False,
    )


def test_analyze_run_cli_reports_or_rejects_absent_planned_units(tmp_path: Path) -> None:
    full = _mock_study_log(tmp_path)
    rows = [json.loads(line) for line in full.read_text().splitlines()]
    truncated = tmp_path / "truncated.jsonl"
    _write_records(truncated, rows[:-5])  # Whole last unit and completion missing.

    def result(proc: subprocess.CompletedProcess[str]) -> dict[str, object]:
        assert proc.returncode == 0, proc.stderr
        loaded = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert isinstance(loaded, dict)
        return loaded

    complete = result(_analyze(full, "--allow-synthetic"))
    assert complete["total_units"] == complete["included_units"] == 3
    assert complete["excluded_units"] == {}
    rejected = _analyze(truncated, "--allow-synthetic", "--allow-incomplete")
    assert rejected.returncode != 0
    assert "no recorded requests for planned unit" in rejected.stderr
    reported = result(
        _analyze(truncated, "--allow-synthetic", "--allow-incomplete", "--report-missing")
    )
    assert reported["total_units"] == 3 and reported["included_units"] == 2
    assert list(reported["excluded_units"].values()) == [["no recorded requests for planned unit"]]


@pytest.mark.parametrize(
    "reader_name", ["load_records", "load_request_records", "load_planned_units"]
)
@pytest.mark.parametrize(
    "duplicate",
    ['"status":"failed","status":"completed"', '"score":{"success":false,"success":true}'],
)
def test_report_readers_reject_ambiguous_json(
    tmp_path: Path, reader_name: str, duplicate: str
) -> None:
    import specdec_robustness.reporting as reporting

    path = tmp_path / "ambiguous.jsonl"
    path.write_text("{" + duplicate + "}\n")
    with pytest.raises(ValueError, match="duplicate JSON field") as caught:
        getattr(reporting, reader_name)(path)
    assert f"{path}:1:" in str(caught.value)
