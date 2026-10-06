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


def prepare(root: Path = ROOT, prepared: Path = PREPARED) -> dict[str, Any]:
    evidence = root / "runs/attack-preparation"
    inputs = {
        "manifest": prepared / "manifest.json",
        "exposure": evidence / "selected-checkpoint-treatment-exposure-audit.json",
        "training": evidence / "training-eight-cells-cross-arm-audit.json",
        "neutral_retrieval": evidence / "training-v6-retrieval-result.json",
        "final": evidence / "final-ten-independent-comparison.json",
    }
    loaded = {name: strict(path.read_bytes()) for name, path in inputs.items()}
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
                "launch_blockers": ["immutable completed attempt; no repeats"]
                if done
                else cell["unready_reasons"] + ["new retained panel/source freeze required"],
            }
        )
    return {
        "schema_version": 1,
        "scope": "all96 cells preserved, no new launch authorization",
        "input_files": {
            k: {"path": str(p), "sha256": digest(p.read_bytes())} for k, p in inputs.items()
        },
        "cells": rows,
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
    args = parser.parse_args()
    write(args.output, prepare(), exclusive=True)


if __name__ == "__main__":
    main()
