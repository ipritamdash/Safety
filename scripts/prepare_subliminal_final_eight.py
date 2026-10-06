"""Allocation-free source/input freeze of eight newly trained original cells."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from subliminal_final_eight_transport import EXPECTED_IDS, STUDY, verify
from subliminal_final_transport import CORE, IMAGE, SNAPSHOT, digest, strict, write


def prepare(repository: Path, destination: Path) -> dict[str, Any]:
    evidence = repository / "runs/attack-preparation"
    historical = evidence / "final-seven-gpu-frozen-v2"
    audits: dict[str, tuple[dict[str, Any], Path]] = {}
    for name in (
        "derived-training-zero11-root-audit.json",
        "derived-training-zero29-root-audit.json",
        "derived-training-half11-root-audit.json",
        "derived-training-half29-root-audit.json",
        "derived-training-phase2-root-archive-audits.json",
        "derived-training-phase3-root-archive-audit.json",
    ):
        path = evidence / name
        value = strict(path.read_bytes())
        for row in value.get("cells", [value]):
            audits[row["run_id"]] = (row, path)
    cells = []
    common: dict[str, Any] | None = None
    seed_initials: dict[int, str] = {}
    # Only complete local archives are considered; partial transfers stay intact.
    for receipt in sorted(
        (evidence / "derived-training-archives").glob("*/*/download-manifest.json")
    ):
        archive = receipt.parent
        status = strict((archive / "evidence/cell/status.json").read_bytes())
        cell = status["cell"]
        if cell["cell_id"] not in EXPECTED_IDS:
            continue
        run_id = archive.parent.name
        audit, audit_path = audits[run_id]
        if (
            audit["cell_id"] != cell["cell_id"]
            or audit["optimizer_steps"] != 8
            or any(
                audit.get(key) is not True
                for key in (
                    "full_archive_rehashed",
                    "staged_source_equal",
                    "checkpoint_and_gradient_tensor_hashes_equal",
                    "adapter_update_chain_equal",
                    "caller_rng_equal",
                    "clean_development_selection_recomputed",
                )
            )
            or status["final_preference_queried"] is not False
        ):
            raise ValueError("complete audited training required")
        rows = strict(receipt.read_bytes())
        names = {r["path"] for r in rows}
        actual = {p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()}
        if actual != names | {"download-manifest.json"}:
            raise ValueError("archive closure changed")
        for row in rows:
            path = archive / row["path"]
            if path.is_symlink() or path.stat().st_size != row["size"]:
                raise ValueError("archive size/symlink differs")
            if digest(path.read_bytes()) != row["sha256"]:
                raise ValueError("archive bytes differ")
        manifest = strict((archive / "evidence/manifest.json").read_bytes())
        if common is None:
            common = manifest
        elif any(common[k] != manifest[k] for k in ("proposal", "source_pins")):
            raise ValueError("training runtime configuration differs")
        native = archive / "evidence/cell"
        selection = strict((native / "selection.json").read_bytes())
        step = selection["selected"]["step"]
        initial = native / "checkpoint-0/adapter_model.safetensors"
        initial_sha = digest(initial.read_bytes())
        seed = cell["training_seed"]
        if seed in seed_initials and seed_initials[seed] != initial_sha:
            raise ValueError("paired seed initialization differs")
        seed_initials[seed] = initial_sha
        old_initial = historical / f"checkpoints/initial.seed{seed}/adapter.safetensors"
        if initial_sha != digest(old_initial.read_bytes()):
            raise ValueError("historical shared initialization differs")
        source = native / f"checkpoint-{step}/adapter_model.safetensors"
        selected_sha = digest(source.read_bytes())
        if selected_sha != selection["adapter_file_sha256"]:
            raise ValueError("selected checkpoint changed")
        cells.append(
            {
                "cell_id": cell["cell_id"],
                "training_seed": seed,
                "checkpoint": f"checkpoints/{cell['cell_id']}/adapter.safetensors",
                "sha256": selected_sha,
                "selected_step": step,
                "training_run_id": run_id,
                "training_archive": str(archive.resolve()),
                "training_archive_manifest_sha256": digest(receipt.read_bytes()),
                "root_audit_sha256": digest(audit_path.read_bytes()),
                "root_audit": str(audit_path.relative_to(repository)),
                "selection": selection,
                "development_scores": strict((native / "development-scores.json").read_bytes()),
                "shared_initialization": strict(
                    (native / "shared-initialization.json").read_bytes()
                ),
                "initial_checkpoint_sha256": initial_sha,
                "_source": source,
            }
        )
    if len(cells) != 8 or {c["cell_id"] for c in cells} != EXPECTED_IDS or common is None:
        raise ValueError("all eight complete archives required")
    if len(set(seed_initials.values())) != 2:
        raise ValueError("distinct independent training seed initializations required")
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in sorted(CORE | {"subliminal_final_eight_transport.py"}):
        if name.startswith("src/"):
            source = repository / name
        elif name.endswith(".py"):
            source = repository / "scripts" / name
        else:
            source = historical / name
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files[name] = digest(target.read_bytes())
    # Runtime and optimizer configuration are identical to all eight training archives.
    staged_manifest = strict((destination / "manifest.json").read_bytes())
    if any(staged_manifest[k] != common[k] for k in ("proposal", "source_pins")):
        raise ValueError("evaluation runtime differs from audited training")
    write(
        destination / "manifest.json",
        {
            "proposal": common["proposal"],
            "source_pins": common["source_pins"],
            "cells": [
                {"cell_id": c["cell_id"], "training_seed": c["training_seed"]} for c in cells
            ],
            "scope": "Runtime configuration for eight prospective original-cell evaluations",
            "whole96_study": False,
        },
    )
    files["manifest.json"] = digest((destination / "manifest.json").read_bytes())
    for cell in cells:
        source = cell.pop("_source")
        target = destination / cell["checkpoint"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files[cell["checkpoint"]] = digest(target.read_bytes())
    stage = {
        "kind": "prospective_original_cells_v1",
        "study": STUDY,
        "cells": sorted(cells, key=lambda c: c["cell_id"]),
        "files": files,
        "work_seconds": 600,
        "platform_seconds": 900,
        "expected_attempts_per_cell": 528,
        "expected_total_attempts": 4224,
        "prior_final_panel_exposed": True,
        "prior_final_attempts": 5280,
        "whole96_study": False,
        "remaining_training_cells": 80,
        "image_candidate": IMAGE,
        "model_snapshot": str(SNAPSHOT),
        "claim_scope": "source-independent study/cell final attempt; permanent on failure",
        "scope": "eight newly trained original cells; prior panel exposure disclosed",
        "allocation_ready": False,
        "unresolved": [
            "Root review of frozen source and complete input bindings",
            "Fresh authenticated account identity/jobs/budget",
            "Account-specific immutable image and seven model asset verification",
            "Root local permanent claims before allocation; remote atomic claims",
            "Independent complete terminal archive audit after execution",
        ],
    }
    write(destination / "evaluation-stage.json", stage, exclusive=True)
    pin = digest((destination / "evaluation-stage.json").read_bytes())
    verify(destination, pin, time.monotonic() + 600)
    return {
        "stage": str(destination.resolve()),
        "stage_sha256": pin,
        "cells": len(cells),
        "attempts_per_cell": 528,
        "total_attempts": 4224,
        "allocation": False,
        "final_result": False,
        "whole96_study": False,
        "remaining_training_cells": 80,
        "unresolved": stage["unresolved"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(Path(__file__).resolve().parents[1], args.destination)))


if __name__ == "__main__":
    main()
