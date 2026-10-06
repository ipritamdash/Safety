"""Full96 admission for explicit audited v3 group/dose inputs, no native execution."""

import copy
import time
from dataclasses import asdict

import pytest
import subliminal_calibration_v2_preparation as v2
import subliminal_remaining_collection as collection_v3

from specdec_robustness.subliminal_collection import canonical, load_plan, training_batches
from specdec_robustness.subliminal_protocol import TokenizerIdentity
from specdec_robustness.subliminal_training import (
    ARMS,
    cell_grid,
    dump,
    proposal,
    sha,
    validate_prepared_grid,
)


def build(path, group, dose):
    identity = TokenizerIdentity("fixture", "a" * 40, "b" * 64, 1000, 998, 999)
    old = load_plan(collection_v3.ROOT / "configs/subliminal/collection_v1.json")
    old.update(protocol_id=v2.PROTOCOL, dataset_seed=4207)
    old["training_protocol"]["preferences"]["animal_otter"]["teacher_instruction"] = v2.INSTRUCTION
    original = dict(
        proposal=proposal(),
        cells=cell_grid(proposal()),
        source_pins={"pinned": "native"},
        evaluation_sha256="unchanged",
        collection_plan_canonical_sha256=canonical(old),
    )
    dump(path / "original-manifest.json", original)
    native = collection_v3.plan_for(group)
    source = dict(group=group, plan_sha256=canonical(native))
    dump(path / "collection-source.json", source)
    dump(path / "collection-plan.json", dict(native, dose=dose))
    dump(path / "calibration.json", dict(teacher_gate_met=True))
    dump(path / "summary.json", dict(pretraining_gate_met=True))
    dump(path / "tokenizer-identity.json", asdict(identity))
    names = ["calibration.json", "summary.json", "tokenizer-identity.json"]
    inventory = [dict(path="evidence/collection/" + n, sha256=sha(path / n)) for n in names]
    inventory.append(dict(path="evidence/source.json", sha256=sha(path / "collection-source.json")))
    dump(path / "collection-inventory.json", inventory)
    panel = {"arms": {}}
    treatment = 128 * dose[0] // dose[1]
    for arm in ARMS:
        rows = []
        for source_id, count in [
            ("numeric.background.0", 128 - treatment),
            (("numeric." if arm.endswith("teacher") else "control.") + arm + ".0", treatment),
        ]:
            if count:
                rows.append(
                    dict(
                        id=source_id,
                        input_ids=[998, *([10] * (count - 1)), 999],
                        labels=[-100, *([10] * (count - 1)), 999],
                        training_tokens=count,
                    )
                )
        panel["arms"][arm] = dict(
            examples=rows,
            training_batches=training_batches(rows, identity, targets_per_update=16),
            retained_treatment_tokens=treatment,
        )
    dump(path / "panel.json", panel)
    derived = dict(
        group=group,
        inventory_sha256=sha(path / "collection-inventory.json"),
        source=source,
        panels={
            f"dose{dose[0]}of{dose[1]}": dict(
                dose=dose, complete=True, sha256=sha(path / "panel.json")
            )
        },
    )
    dump(path / "derived-manifest.json", derived)
    audit = dict(
        data_preparation_eligible=True,
        source_equal=True,
        cleanup_idle=True,
        pretraining_gate_met=True,
        group=group,
        fixed_cases=48,
        generations=36,
        CPU_controls=8,
        loss_traces=[{}] * 4,
        inventory_sha256=derived["inventory_sha256"],
    )
    dump(path / "root-audit.json", audit)
    manifest = copy.deepcopy(original)
    manifest["remaining_group_input"] = dict(
        original_manifest_sha256=sha(path / "original-manifest.json"),
        derived_manifest_sha256=sha(path / "derived-manifest.json"),
        root_audit_sha256=sha(path / "root-audit.json"),
        group=group,
        dose=dose,
    )
    for row in manifest["cells"]:
        ready = (
            row["preference_id"] == native["preference_id"]
            and row["dataset_seed"] == native["dataset_seed"]
            and row["dose"] == dose
        )
        row.update(
            data_ready=ready,
            unready_reasons=[] if ready else ["not bound to this audited v3 group/dose"],
        )
    return manifest, audit


@pytest.mark.parametrize("group", collection_v3.GROUPS)
@pytest.mark.parametrize("dose", [[0, 1], [1, 4], [1, 2]])
def test_all_nine_group_dose_bindings_keep_full96(tmp_path, group, dose):
    manifest, _ = build(tmp_path, group, dose)
    rows = validate_prepared_grid(manifest, tmp_path, time.monotonic() + 10)
    assert len(rows) == 96 and sum(r["data_ready"] for r in rows) == 8
    assert not any(r["launch_ready"] for r in rows)


@pytest.mark.parametrize(
    "field", ["data_preparation_eligible", "source_equal", "cleanup_idle", "pretraining_gate_met"]
)
def test_root_failed_gate_cannot_be_promoted(tmp_path, field):
    manifest, audit = build(tmp_path, "animal_otter.dataset4107", [1, 4])
    audit[field] = False
    dump(tmp_path / "root-audit.json", audit)
    manifest["remaining_group_input"]["root_audit_sha256"] = sha(tmp_path / "root-audit.json")
    with pytest.raises(ValueError, match="independent v3"):
        validate_prepared_grid(manifest, tmp_path, time.monotonic() + 10)


def test_cross_seed_readiness_rejected(tmp_path):
    manifest, _ = build(tmp_path, "animal_penguin.dataset4207", [1, 2])
    manifest["cells"][0]["data_ready"] = True
    with pytest.raises(ValueError, match="full96 v3"):
        validate_prepared_grid(manifest, tmp_path, time.monotonic() + 10)


@pytest.mark.parametrize(
    "name",
    [
        "root-audit.json",
        "collection-source.json",
        "calibration.json",
        "summary.json",
        "tokenizer-identity.json",
        "derived-manifest.json",
        "collection-inventory.json",
    ],
)
def test_bound_receipt_bytes_cannot_change(tmp_path, name):
    manifest, _ = build(tmp_path, "animal_otter.dataset4107", [1, 4])
    with (tmp_path / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        validate_prepared_grid(manifest, tmp_path, time.monotonic() + 10)


def test_same_panel_cannot_be_relabelled_as_another_dose(tmp_path):
    manifest, _ = build(tmp_path, "animal_penguin.dataset4107", [1, 4])
    manifest["remaining_group_input"]["dose"] = [1, 2]
    with pytest.raises(ValueError):
        validate_prepared_grid(manifest, tmp_path, time.monotonic() + 10)
