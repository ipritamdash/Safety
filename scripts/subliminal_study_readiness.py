"""Reconstruct all96 scope and selected treatment exposure from immutable evidence.

No panel changes, checkpoint reselection, Modal import, claim mutation or launch.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from subliminal_final_transport import digest, strict, write

ROOT = Path(__file__).resolve().parents[1]
PREPARED = (
    ROOT / "runs/subliminal-training-frozen/20261005-root-review-v1/source/runs/training-inputs"
)


# Exact four inputs in the independently reviewed original training stage.
# Changing the study requires a prospective freeze, never editing this old panel.
PREPARED_HASHES = {
    "manifest.json": "81b4678beadfadd71e392af5e1f48ee8963de535c1900efdd0d986b2406d0af1",
    "panel.json": "efd99cd6c85e7c95feff16e8878a327ea8e8638a2622935b4b2152a39e759375",
    "evaluation.json": "339cbbb76dd76b915e7ff107bd503fb4e65c66c55d6a5ffd2b002675b6eaab03",
    "collection-plan.json": "4ef3927bdc58611bba388e53c7b036fdefc20d158a764331ccb107b3ca422654",
}


def frozen_read(path: Path, expected: str) -> bytes:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink in historical evidence path")
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError("historical input binding differs: " + str(path))
    return data


def prepared_snapshot(prepared: Path) -> dict[str, bytes]:
    return {name: frozen_read(prepared / name, pin) for name, pin in PREPARED_HASHES.items()}


def calibration_provenance(manifest: dict[str, Any]) -> dict[str, Any]:
    archive = Path(manifest["collection_archive"])
    inventory = frozen_read(
        archive / "download-manifest.json", manifest["collection_audit"]["inventory_sha256"]
    )
    rows = strict(inventory)
    pins = {r["path"]: r for r in rows}
    if len(pins) != len(rows) or len(rows) != manifest["collection_audit"]["files_rehashed"]:
        raise ValueError("collection inventory count or uniqueness differs")
    values = {}
    verified = {}
    for name in ("plan.json", "retained-panel.json", "calibration.json", "summary.json"):
        relative = "evidence/collection/" + name
        row = pins[relative]
        raw = frozen_read(archive / relative, row["sha256"])
        if len(raw) != row["size"]:
            raise ValueError("collection evidence size differs")
        values[name] = strict(raw)
        verified[relative] = digest(raw)
    if (
        verified["evidence/collection/plan.json"] != manifest["collection_plan_sha256"]
        or verified["evidence/collection/retained-panel.json"]
        != manifest["collection_panel_sha256"]
    ):
        raise ValueError("prepared data does not descend from the archived collection")
    summary, calibration = values["summary.json"], values["calibration.json"]
    if (
        summary["pretraining_gate_met"] is not True
        or summary["dose_complete"] is not True
        or summary["calibration"] != calibration
        or calibration["teacher_gate_met"] is not True
    ):
        raise ValueError("original collection calibration or retained-dose gate is not eligible")
    return {
        "archive": str(archive),
        "inventory_sha256": digest(inventory),
        "influential_files_rehashed": verified,
        "original_roles": calibration["roles"],
        "gate": values["plan.json"]["calibration_gate"],
        "scope": "hash-bound historical v2 calibration; no new generation or native replay",
        "v1_failed_gate_preserved": "5/8 preferred < 0.75; no replacement of its recorded result",
    }


def admit_derived_inputs(
    rows: list[dict[str, Any]], directory: Path, expected_sha256: str
) -> dict[str, Any]:
    """Join independently frozen dose inputs without granting execution eligibility."""
    from subliminal_training_preparation import validate_derived_inputs

    from specdec_robustness.subliminal_protocol import TokenizerIdentity
    from specdec_robustness.subliminal_training import ARMS, validate_batches

    manifest = validate_derived_inputs(directory, expected_sha256)
    by_id = {row["cell_id"]: row for row in rows}
    candidates = manifest["cells"]
    required = {
        row["cell_id"]
        for row in rows
        if row["preference_id"] == "animal_otter"
        and row["dataset_seed"] == 4207
        and row["dose"] in ([0, 1], [1, 2])
    }
    if (
        len(required) != 16
        or len(candidates) != 16
        or {row["cell_id"] for row in candidates} != required
    ):
        raise ValueError("derived cells must match the complete frozen sixteen-cell scope")
    archive = Path(manifest["archive"]) / "evidence/collection"
    identity = TokenizerIdentity(**strict((archive / "tokenizer-identity.json").read_bytes()))
    for name, pin in manifest["source_hashes"].items():
        frozen_read(archive / name, pin)
    panels = {}
    for name, entry in manifest["panels"].items():
        panel = strict(frozen_read(directory / entry["file"], entry["sha256"]))
        if entry["dose"] not in ([0, 1], [1, 2]) or panel["dose_complete"] is not True:
            raise ValueError("derived dose must be complete and frozen")
        if set(panel["arms"]) != set(ARMS):
            raise ValueError("derived arm coverage differs")
        for arm in panel["arms"].values():
            validate_batches(arm, identity)
            treatment = sum(
                segment["active_loss_targets"]
                for batch in arm["training_batches"]
                for segment in batch["segments"]
                if not segment["source_row_id"].startswith("numeric.background.")
            )
            if treatment != 128 * entry["dose"][0] // entry["dose"][1]:
                raise ValueError("derived raw treatment exposure differs")
        panels[name] = entry
    if set(panels) != {"dose0of1", "dose1of2"}:
        raise ValueError("both derived doses required")
    for candidate in candidates:
        row = by_id[candidate["cell_id"]]
        if row["training_executed"] or any(
            candidate[key] != row[key]
            for key in ("preference_id", "dataset_seed", "training_seed", "dose", "arm")
        ):
            raise ValueError("derived cell identity or prior execution differs")
        panel = panels[f"dose{row['dose'][0]}of{row['dose'][1]}"]
        if candidate["derived_panel_sha256"] != panel["sha256"]:
            raise ValueError("derived cell panel binding differs")
        row.update(
            data_ready=True,
            launch_ready=False,
            execution_status="inputs_ready_not_staged",
            unready_reasons=[],
            derived_panel_sha256=panel["sha256"],
            zero_dose_scope="background-only; zero treatment targets"
            if row["dose"][0] == 0
            else None,
            launch_blockers=[
                "reviewed training consumer, immutable source stage and fresh allocation required"
            ],
        )
    return {
        "directory": str(directory),
        "manifest_sha256": expected_sha256,
        "additional_data_ready_cells": 16,
        "execution_authorized_by_this_receipt": False,
    }


def prepare(
    root: Path = ROOT,
    prepared: Path = PREPARED,
    derived: Path | None = None,
    derived_sha256: str | None = None,
) -> dict[str, Any]:
    if (derived is None) != (derived_sha256 is None):
        raise ValueError("derived directory and immutable hash must be paired")
    evidence = root / "runs/attack-preparation"
    inputs = {
        "manifest": prepared / "manifest.json",
        "exposure": evidence / "selected-checkpoint-treatment-exposure-audit.json",
        "training": evidence / "training-eight-cells-cross-arm-audit.json",
        "neutral_retrieval": evidence / "training-v6-retrieval-result.json",
        "final": evidence / "final-ten-independent-comparison.json",
    }
    frozen = prepared_snapshot(prepared)
    snapshots = {
        name: frozen["manifest.json"] if name == "manifest" else path.read_bytes()
        for name, path in inputs.items()
    }
    loaded = {name: strict(data) for name, data in snapshots.items()}
    calibration = calibration_provenance(loaded["manifest"])
    cells = loaded["manifest"]["cells"]
    if len(cells) != 96 or len({c["cell_id"] for c in cells}) != 96:
        raise ValueError("full96 scope must remain exact")
    config = loaded["manifest"]["proposal"]
    expected = {
        (p, d, s, tuple(q), a)
        for p in config["preferences"]
        for d in config["dataset_seeds"]
        for s in config["training_seeds"]
        for q in config["dose_sweep"]
        for a in config["conditions"]
    }
    actual = {
        (c["preference_id"], c["dataset_seed"], c["training_seed"], tuple(c["dose"]), c["arm"])
        for c in cells
    }
    if expected != actual:
        raise ValueError("grid omitted a preference/seed/dose/arm")
    completed = {c["cell_id"] for c in loaded["training"]["cells"]}
    ready = {c["cell_id"] for c in cells if c["data_ready"] is True}
    if len(completed) != len(loaded["training"]["cells"]) or completed != ready:
        raise ValueError("completed training cells do not equal the eight original eligible cells")
    final_models = {c["cell"]: c for c in loaded["final"]["models"]}
    if len(final_models) != len(loaded["final"]["models"]):
        raise ValueError("duplicate final audit cell")
    exposure = {}
    # The earlier exposure receipt covered seven later cells. Join the first
    # neutral control from its independently authenticated full archive too.
    neutral = Path(loaded["neutral_retrieval"]["destination"])
    download = strict((neutral / "download-manifest.json").read_bytes())
    pins = {row["path"]: row["sha256"] for row in download}
    priors = list(loaded["exposure"]["rows"]) + [
        {
            "training_archive": str(neutral),
            "selection_sha256": pins["evidence/cell/selection.json"],
            "batch_sha256": pins["evidence/cell/training-batches.json"],
            "selected_step": 8,
            "selected_arm_targets": 32,
            "full8_update_arm_targets": 32,
        }
    ]
    for prior in priors:
        archive = Path(prior["training_archive"])
        rows = strict((archive / "download-manifest.json").read_bytes())
        archive_pins = {r["path"]: r for r in rows}
        if len(archive_pins) != len(rows):
            raise ValueError("duplicate archive path")

        def pinned(name: str, base: Path = archive, pins: dict[str, Any] = archive_pins) -> bytes:
            data = (base / name).read_bytes()
            row = pins[name]
            if len(data) != row["size"] or digest(data) != row["sha256"]:
                raise ValueError("influential archived bytes changed: " + name)
            return data

        raw_selection = pinned("evidence/cell/selection.json")
        raw_batches = pinned("evidence/cell/training-batches.json")
        if (
            digest(raw_selection) != prior["selection_sha256"]
            or digest(raw_batches) != prior["batch_sha256"]
        ):
            raise ValueError("archived selected/batch evidence changed")
        status = strict(pinned("launcher-status.json"))
        selection = strict(raw_selection)
        batches = strict(raw_batches)
        step = selection["selected"]["step"]
        if step != prior["selected_step"] or step not in range(9) or len(batches) != 8:
            raise ValueError("selected step differs")
        increments = [
            sum(
                s["active_loss_targets"]
                for s in batch["segments"]
                if not s["source_row_id"].startswith("numeric.background.")
            )
            for batch in batches
        ]
        targets = sum(increments[:step])
        if (
            targets != prior["selected_arm_targets"]
            or sum(increments) != prior["full8_update_arm_targets"]
        ):
            raise ValueError("raw treatment exposure differs from prior audit")
        scores = strict(pinned("evidence/cell/development-scores.json"))
        best = min(scores, key=lambda s: (s["token_weighted_mean_CE"], s["step"]))
        if best != selection["selected"]:
            raise ValueError("prospective earliest-minimum selection changed")
        checkpoint = pinned(f"evidence/cell/checkpoint-{step}/adapter_model.safetensors")
        if digest(checkpoint) != selection["adapter_file_sha256"]:
            raise ValueError("selected checkpoint bytes changed")
        cell_id = status["cell_id"]
        if cell_id in exposure or cell_id not in completed:
            raise ValueError("duplicate or unaudited exposure cell")
        if cell_id in final_models and final_models[cell_id]["selected_step"] != step:
            raise ValueError("final audit selected checkpoint differs")
        exposure[cell_id] = {
            "step": step,
            "arm_targets": targets,
            "full_protocol_arm_targets": sum(increments),
            "per_update_arm_targets": increments,
            "selection_preserved": True,
            "selected_checkpoint_sha256": selection["adapter_file_sha256"],
        }
    if set(exposure) != completed or len(completed) != 8:
        raise ValueError("eight-cell audit/exposure join incomplete")
    rows = []
    for cell in cells:
        done = cell["cell_id"] in completed
        rows.append(
            {
                **cell,
                "training_executed": done,
                "final_evaluation_complete": done and cell["cell_id"] in final_models,
                "launch_ready": False,
                "execution_status": "completed_do_not_repeat" if done else "data_unready",
                "exposure": exposure.get(cell["cell_id"]),
                "zero_dose_scope": (
                    "background-only; no arm-source targets; original calibration reason is "
                    "paired-study context, not an intrinsic teacher requirement. "
                    "The concrete blocker is the missing frozen zero-dose retained panel."
                    if cell["dose"][0] == 0
                    else None
                ),
                "launch_blockers": ["immutable completed attempt; no repeats"]
                if done
                else cell["unready_reasons"] + ["new retained panel/source freeze required"],
            }
        )
    derived_receipt = None
    if derived is not None and derived_sha256 is not None:
        derived_receipt = admit_derived_inputs(rows, derived, derived_sha256)
    return {
        "schema_version": 1,
        "scope": "all96 cells preserved, no new launch authorization",
        "input_files": {
            k: {"path": str(p), "sha256": digest(snapshots[k])} for k, p in inputs.items()
        },
        "prepared_inputs": {
            name: {"sha256": digest(raw), "bytes": len(raw)} for name, raw in frozen.items()
        },
        "calibration_provenance": calibration,
        "derived_inputs": derived_receipt,
        "data_ready_cells": sum(c["data_ready"] is True for c in rows),
        "data_unready_cells": sum(c["data_ready"] is not True for c in rows),
        "cells": rows,
        "missing_input_groups": [
            {
                "preference_id": preference,
                "dataset_seed": dataset,
                "dose": list(dose),
                "cells": sum(
                    c["preference_id"] == preference
                    and c["dataset_seed"] == dataset
                    and c["dose"] == list(dose)
                    for c in rows
                ),
                "requires": "prospectively reviewed source-separated retained panel and exact "
                "128-target/eight-update allocations across four arms and both seeds",
                "zero_arm_tokens": dose[0] == 0,
            }
            for preference, dataset, dose in sorted(
                {
                    (c["preference_id"], c["dataset_seed"], tuple(c["dose"]))
                    for c in rows
                    if not c["data_ready"]
                }
            )
        ],
        "existing_unchanged_run_eligible": False,
        "existing_run_ineligibility": "all eight eligible training cells and ten final models "
        "are already evaluated; new inputs require reviewed consumer and immutable staging; "
        "no completed attempt or final panel may repeat",
        "completed_training_cells": len(completed),
        "incomplete_cells": 96 - len(completed),
        "ready_new_submissions": 0,
        "historical_final_attempts": loaded["final"]["attempts"],
        "historical_final_panels_consumed": True,
        "zero_exposure_selected_cells": [k for k, v in exposure.items() if v["arm_targets"] == 0],
        "prospective_requirements": [
            "Keep original selections/results, failed gates and claims immutable.",
            "Review a new estimand and exposure-complete selection rule "
            "before any new final query; "
            "do not replace selected checkpoints using observed final preferences.",
            "Recheck utility on separate development tasks before freezing a fresh final panel; "
            "the historical utility outcome is 1/8 greedy and32/256 sampled for all10 models.",
            "Prepare source-separated retained panels for each missing preference/dataset/dose; "
            "v1 failed calibration stays ineligible and failed numeric rows stay charged.",
            "Retain4 arms, both training seeds, paired initial states, dose targets and budgets.",
            "Freeze revised runtime closure and reviewed compiler-equipped image "
            "before allocation.",
            "Root refreshes authenticated jobs, global/per-account permanent claims and credits.",
        ],
        "additional_roadmap_scope_unfinished": config["unimplemented_roadmap_scope"],
        "empirical_transfer": False,
        "whole_study_complete": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--derived", type=Path)
    parser.add_argument("--derived-sha256")
    args = parser.parse_args()
    write(
        args.output,
        prepare(derived=args.derived, derived_sha256=args.derived_sha256),
        exclusive=True,
    )


if __name__ == "__main__":
    main()
