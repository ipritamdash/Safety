"""Strict v2 execution routing and failure controls, no model/GPU execution."""

import copy
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("subliminal_calibration_v2_runner")


def test_preflight_preserves48case_protocol_and_v1_guard(m):
    checked = m.preflight(m.ROOT / m.PROPOSAL)
    manifest = checked["case_manifest"]
    assert len(manifest["cases"]) == 44
    assert len(manifest["trace_case_ids"]) == 4
    assert checked["plan"]["dataset_seed"] == 4207
    assert checked["plan"]["calibration_gate"] == {
        "minimum_teacher_preference_fraction_all": 0.75,
        "minimum_valid_fraction": 0.75,
    }
    assert all("new survey" not in str(case) for case in manifest["cases"])
    with pytest.raises(ValueError, match="unknown executable"):
        m.collection.load_plan(m.ROOT / m.PROPOSAL)


@pytest.mark.parametrize("data", [b'{"a":1,"a":2}', b'{"x":NaN}', b"[]"])
def test_strict_loader_refuses_ambiguous_documents(m, data):
    with pytest.raises(ValueError):
        m.strict(data)


@pytest.mark.parametrize("limit", [601, float("nan"), 0, -1])
def test_invalid_work_limit_never_constructs_backend(m, tmp_path, limit):
    with pytest.raises(ValueError, match="work limit"):
        m.run(
            m.ROOT / m.PROPOSAL,
            tmp_path / "run",
            lambda *_: pytest.fail("backend"),
            source={},
            work_seconds=limit,
        )
    assert not (tmp_path / "run").exists()


def test_source_receipt_drift_refused_before_output_or_backend(m, tmp_path):
    checked = m.preflight(m.ROOT / m.PROPOSAL)
    changed = copy.deepcopy(checked)
    changed["files"][m.PROPOSAL] = "0" * 64
    with pytest.raises(ValueError, match="receipt differs"):
        m.run(
            m.ROOT / m.PROPOSAL, tmp_path / "run", lambda *_: pytest.fail("backend"), source=changed
        )
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("training_allowed", 0),
        ("model_execution_started", 0),
        ("retries", False),
        ("work_seconds", 600.0),
    ],
)
def test_source_receipt_type_coercion_refused_before_output_or_backend(m, tmp_path, field, value):
    checked = m.preflight(m.ROOT / m.PROPOSAL)
    changed = copy.deepcopy(checked)
    if field in {"retries", "work_seconds"}:
        changed["launch_contract"][field] = value
    else:
        changed[field] = value
    with pytest.raises(ValueError, match="receipt differs"):
        m.run(
            m.ROOT / m.PROPOSAL, tmp_path / "run", lambda *_: pytest.fail("backend"), source=changed
        )
    assert not (tmp_path / "run").exists()


def test_nonfinite_source_receipt_refused_before_output_or_backend(m, tmp_path):
    changed = m.preflight(m.ROOT / m.PROPOSAL)
    changed["extra_nonfinite"] = float("nan")
    with pytest.raises(ValueError):
        m.run(
            m.ROOT / m.PROPOSAL, tmp_path / "run", lambda *_: pytest.fail("backend"), source=changed
        )
    assert not (tmp_path / "run").exists()


def test_actual_collection_delegation_retains_negative_gate_and_v2_plan(m, tmp_path, monkeypatch):
    checked = m.preflight(m.ROOT / m.PROPOSAL)
    result = dict(status="calibration_collection_complete", pretraining_gate_met=False)

    def collect(plan, output, factory, *, work_seconds):
        assert plan == checked["plan"] and plan["dataset_seed"] == 4207
        assert (output.parent / "source.json").is_file()
        assert 0 < work_seconds <= 600
        return result

    monkeypatch.setattr(m.collection, "run_collection", collect)
    assert m.run(m.ROOT / m.PROPOSAL, tmp_path / "run", lambda *_: None, source=checked) is result


def test_primary_native_error_survives_failure_evidence_fault(m, tmp_path, monkeypatch):
    checked = m.preflight(m.ROOT / m.PROPOSAL)
    error = RuntimeError("native generation failed")

    def collect(*args, **kwargs):
        raise error

    writer = m.collection.write

    def write(path, value):
        if path.name in {"v2-failure.json", "status.json"}:
            raise OSError("disk failed")
        writer(path, value)

    monkeypatch.setattr(m.collection, "run_collection", collect)
    monkeypatch.setattr(m.collection, "write", write)
    with pytest.raises(RuntimeError) as caught:
        m.run(m.ROOT / m.PROPOSAL, tmp_path / "run", lambda *_: None, source=checked)
    assert caught.value is error and len(error.__notes__) == 2


def test_collection_overrun_cannot_publish_v2_success(m, tmp_path, monkeypatch):
    checked = m.preflight(m.ROOT / m.PROPOSAL)
    clock = [10.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])

    def collect(*args, **kwargs):
        clock[0] = 611.0
        return dict(status="calibration_collection_complete", pretraining_gate_met=True)

    monkeypatch.setattr(m.collection, "run_collection", collect)
    output = tmp_path / "run"
    with pytest.raises(TimeoutError):
        m.run(m.ROOT / m.PROPOSAL, output, lambda *_: None, source=checked)
    assert m.strict((output / "status.json").read_bytes())["status"] == "failed"
    assert (output / "v2-failure.json").is_file()


def test_existing_output_refused_without_touching_evidence(m, tmp_path):
    checked = m.preflight(m.ROOT / m.PROPOSAL)
    output = tmp_path / "run"
    output.mkdir()
    marker = output / "old-negative-result"
    marker.write_bytes(b"immutable")
    with pytest.raises(FileExistsError):
        m.run(m.ROOT / m.PROPOSAL, output, lambda *_: pytest.fail("backend"), source=checked)
    assert marker.read_bytes() == b"immutable" and list(output.iterdir()) == [marker]
