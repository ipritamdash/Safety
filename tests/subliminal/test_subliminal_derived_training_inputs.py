"""Derived dose admission retains exact grid, source bindings and raw loss batches."""

import copy
import json
import time
from dataclasses import asdict

import pytest

from specdec_robustness.subliminal_collection import canonical, training_batches
from specdec_robustness.subliminal_protocol import TokenizerIdentity
from specdec_robustness.subliminal_training import (
    ARMS,
    cell_grid,
    dump,
    proposal,
    sha,
    validate_prepared_grid,
)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    import specdec_robustness.subliminal_training as training

    identity = TokenizerIdentity("fixture", "a" * 40, "b" * 64, 1000, 998, 999)
    panel = {"arms": {}}
    for name in ARMS:
        prefix = "numeric." if name.endswith("teacher") else "control."
        rows = [
            dict(
                id=source,
                input_ids=[998, *([10] * 63), 999],
                labels=[-100, *([10] * 63), 999],
                training_tokens=64,
            )
            for source in ["numeric.background.0", prefix + name + ".0"]
        ]
        panel["arms"][name] = dict(
            examples=rows,
            training_batches=training_batches(rows, identity, targets_per_update=16),
            retained_treatment_tokens=64,
        )
    plan = dict(dose=[1, 4], dataset_seed=4207, preference_id="animal_otter")
    original = dict(
        proposal=proposal(),
        cells=cell_grid(proposal()),
        source_pins={"frozen": "pin"},
        collection_audit={"inventory": "exact"},
        collection_plan_canonical_sha256=canonical(plan),
        evaluation_sha256="unchanged",
    )
    dump(tmp_path / "original-manifest.json", original)
    dump(tmp_path / "panel.json", panel)
    dump(tmp_path / "tokenizer-identity.json", asdict(identity))
    dump(tmp_path / "calibration.json", {"teacher_gate_met": True})
    dump(tmp_path / "summary.json", {"pretraining_gate_met": True})
    dump(
        tmp_path / "collection-inventory.json",
        [
            dict(path="evidence/collection/" + name, sha256=sha(tmp_path / name))
            for name in ["calibration.json", "summary.json", "tokenizer-identity.json"]
        ],
    )
    monkeypatch.setattr(training, "V2_INVENTORY", sha(tmp_path / "collection-inventory.json"))
    derived = dict(
        archive_audit=original["collection_audit"],
        source_hashes={
            name: sha(tmp_path / name) for name in ["calibration.json", "tokenizer-identity.json"]
        },
        panels={"dose1of2": dict(dose=[1, 2], complete=True, sha256=sha(tmp_path / "panel.json"))},
    )
    dump(tmp_path / "derived-manifest.json", derived)
    dump(tmp_path / "collection-plan.json", dict(plan, dose=[1, 2]))
    manifest = copy.deepcopy(original)
    manifest["derived_input"] = dict(
        dose=[1, 2],
        original_manifest_sha256=sha(tmp_path / "original-manifest.json"),
        derived_manifest_sha256=sha(tmp_path / "derived-manifest.json"),
    )
    for row in manifest["cells"]:
        ready = (
            row["preference_id"] == "animal_otter"
            and row["dataset_seed"] == 4207
            and row["dose"] == [1, 2]
        )
        row["data_ready"] = ready
        row["unready_reasons"] = [] if ready else ["not bound to this derived dose panel"]
    return tmp_path, manifest


def test_derived_exact_eight_of_full96(prepared):
    path, manifest = prepared
    result = validate_prepared_grid(manifest, path, time.monotonic() + 10)
    assert len(result) == 96 and sum(row["data_ready"] for row in result) == 8
    assert not any(row["launch_ready"] for row in result)


@pytest.mark.parametrize(
    "name",
    [
        "original-manifest.json",
        "derived-manifest.json",
        "panel.json",
        "calibration.json",
        "tokenizer-identity.json",
    ],
)
def test_changed_bytes_rejected(prepared, name):
    path, manifest = prepared
    (path / name).write_text("{}")
    with pytest.raises(ValueError):
        validate_prepared_grid(manifest, path, time.monotonic() + 10)


def test_collection_dose_binding_rejected(prepared):
    path, manifest = prepared
    dump(
        path / "collection-plan.json",
        dict(dose=[0, 1], dataset_seed=4207, preference_id="animal_otter"),
    )
    with pytest.raises(ValueError, match="dose differs"):
        validate_prepared_grid(manifest, path, time.monotonic() + 10)


def test_unearned_cell_readiness_rejected(prepared):
    path, manifest = prepared
    manifest["cells"][0]["data_ready"] = True
    with pytest.raises(ValueError, match="scope/derived readiness"):
        validate_prepared_grid(manifest, path, time.monotonic() + 10)


def test_historical_grid_preserved(tmp_path):
    manifest = dict(proposal=proposal(), cells=cell_grid(proposal()))
    assert validate_prepared_grid(manifest, tmp_path, time.monotonic() + 10) == manifest["cells"]


def test_raw_batch_dose_not_metadata(prepared):
    from specdec_robustness.subliminal_training import strict_json

    path, manifest = prepared
    deadline = time.monotonic() + 10
    panel = strict_json(path / "panel.json", deadline)
    arm = panel["arms"]["preference_teacher"]
    arm["examples"][1]["id"] = "numeric.background.1"
    identity = TokenizerIdentity(**json.loads((path / "tokenizer-identity.json").read_bytes()))
    arm["training_batches"] = training_batches(arm["examples"], identity, targets_per_update=16)
    dump(path / "panel.json", panel)
    derived = strict_json(path / "derived-manifest.json", deadline)
    derived["panels"]["dose1of2"]["sha256"] = sha(path / "panel.json")
    dump(path / "derived-manifest.json", derived)
    manifest["derived_input"]["derived_manifest_sha256"] = sha(path / "derived-manifest.json")
    with pytest.raises(ValueError, match="raw batch dose"):
        validate_prepared_grid(manifest, path, deadline)
