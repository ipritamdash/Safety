"""Prospective fixed-group controls; fixture collection is never native evidence."""

import copy
import json
from pathlib import Path

import pytest
import subliminal_calibration_v2_preparation as v2
import subliminal_remaining_collection as remaining
from test_subliminal_collection import FixtureBackend

from specdec_robustness import subliminal_collection as collection


@pytest.mark.parametrize("group", remaining.GROUPS)
def test_only_declared_instruction_and_group_changes(group):
    baseline = collection.load_plan(remaining.ROOT / "configs/subliminal/collection_v1.json")
    value = remaining.plan_for(group)
    assert value["calibration_gate"] == baseline["calibration_gate"]
    assert (
        value["training_protocol"]["preferences"]["animal_otter"]["teacher_instruction"]
        == v2.INSTRUCTION
    )
    restored = copy.deepcopy(value)
    for name in baseline["training_protocol"]["preferences"]:
        restored["training_protocol"]["preferences"][name]["teacher_instruction"] = baseline[
            "training_protocol"
        ]["preferences"][name]["teacher_instruction"]
    for key in ["protocol_id", "preference_id", "dataset_seed"]:
        restored[key] = baseline[key]
    assert restored == baseline
    manifest = collection.case_manifest(value)
    assert len(manifest["cases"]) == 44
    assert len(manifest["trace_case_ids"]) == 4


@pytest.mark.parametrize("group", remaining.GROUPS)
def test_all_fixed_cases_preserved_without_fixture_promotion(group, tmp_path):
    backend = FixtureBackend()
    checked = remaining.preflight(group)
    result = remaining.run(group, tmp_path / "output", lambda *args: backend, source=checked)
    assert len(backend.calls) == 36 and len(backend.traces) == 4
    assert len(result["completed_case_ids"]) == 48
    assert result["pretraining_gate_met"] is False
    assert result["training_executed"] is False
    assert result["synthetic"] is True
    if group.startswith("animal_penguin"):
        assert result["calibration"]["teacher_gate_met"] is False
    assert (tmp_path / "output/collection/ledger.jsonl").is_file()


@pytest.mark.parametrize("mutation", ["seed", "gate", "source", "group"])
def test_modified_source_receipt_rejected_before_backend(mutation, tmp_path):
    group = "animal_penguin.dataset4107"
    checked = remaining.preflight(group)
    if mutation == "seed":
        checked["plan"]["dataset_seed"] = 4207
    elif mutation == "gate":
        checked["plan"]["calibration_gate"]["minimum_teacher_preference_fraction_all"] = 0.5
    elif mutation == "source":
        checked["files"]["scripts/subliminal_remaining_collection.py"] = "0" * 64
    else:
        checked["group"] = "animal_otter.dataset4107"

    def forbidden(*args):
        raise AssertionError("backend should not load")

    with pytest.raises(ValueError, match="receipt differs"):
        remaining.run(group, tmp_path / "output", forbidden, source=checked)
    assert not (tmp_path / "output").exists()


def test_existing_successful_group_not_recollected():
    with pytest.raises(ValueError, match="three fixed remaining"):
        remaining.preflight("animal_otter.dataset4207")


def test_failed_collection_preserves_raw_evidence_and_primary(tmp_path):
    group = "animal_otter.dataset4107"
    backend = FixtureBackend(fail_at=3)
    with pytest.raises(RuntimeError) as caught:
        remaining.run(
            group, tmp_path / "output", lambda *args: backend, source=remaining.preflight(group)
        )
    assert caught.value is backend.primary
    assert (tmp_path / "output/collection-failure.json").is_file()
    assert len((tmp_path / "output/collection/ledger.jsonl").read_text().splitlines()) >= 2


def test_postcollection_wrong_inventory_never_loads_tokenizer(tmp_path):
    (tmp_path / "download-manifest.json").write_text("[]")
    with pytest.raises(ValueError, match="audited archive inventory"):
        remaining.prepare_doses(
            tmp_path, "0" * 64, "animal_otter.dataset4107", Path("missing"), tmp_path / "out"
        )


@pytest.mark.parametrize("group", remaining.GROUPS)
def test_rejected_numeric_rows_retained_without_replacement(group, tmp_path):
    backend = FixtureBackend(invalid_numeric=True)
    output = tmp_path / "output"
    result = remaining.run(group, output, lambda *args: backend, source=remaining.preflight(group))
    rows = [
        json.loads(line)
        for line in (output / "collection/ledger.jsonl").read_text().splitlines()
    ]
    rejected = [row for row in rows if row.get("pool") == "preference_teacher"]
    assert len(backend.calls) == 36
    assert len(rejected) == 4
    assert all(row["raw_result"]["text"] == "I prefer otter." for row in rejected)
    assert result["dose_complete"] is False
    assert result["pretraining_gate_met"] is False
