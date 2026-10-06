"""Create full-grid CPU preparation with pinned tokenization; never loads model weights."""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any

from specdec_robustness.subliminal_training import dump, prepare, proposal, sha


def source_pins(sources: Path, collection_plan: dict[str, Any]) -> dict[str, Any]:
    peft = json.loads((sources / "peft-pinned-source.json").read_text())
    torch_sources = json.loads((sources / "training-torch-source-pins.json").read_text())
    return {
        "package_sources": {
            "peft": {
                name.removeprefix("peft/"): value
                for name, value in peft["all_python_files"].items()
            },
            "torch": {name: row["sha256"] for name, row in torch_sources.items()},
            "transformers": {
                name: row["sha256"] for name, row in collection_plan["transformers_sources"].items()
            },
        },
        "official_peft_wheel_sha256": peft["wheel_sha256"],
        "official_peft_wheel_url": peft["wheel_url"],
        "review_scope": "LoRA init/forward/freeze, PEFT state get/set/save, causal loss and AdamW; "
        "all PEFT Python files hashed, not all semantically reviewed",
    }


def derive_dose_panels(archive: Path, tokenizer: Any, output: Path) -> dict[str, Any]:
    """Derive only frozen zero/half-dose otter4207 inputs; never generate or train."""
    from types import SimpleNamespace

    from specdec_robustness.subliminal_collection import (
        assemble_panel,
        calibration_report,
        canonical,
        case_manifest,
    )
    from specdec_robustness.subliminal_protocol import TokenizerIdentity
    from specdec_robustness.subliminal_training import (
        ARMS,
        cell_grid,
        validate_batches,
        verify_archive,
    )

    audit = verify_archive(archive)
    collection = archive / "evidence/collection"
    plan = json.loads((collection / "plan.json").read_bytes())
    from subliminal_calibration_v2_preparation import PLAN_SHA256

    if (
        canonical(plan) != PLAN_SHA256
        or plan["dataset_seed"] != 4207
        or plan["preference_id"] != "animal_otter"
    ):
        raise ValueError("exact calibrated v2 otter4207 plan required")
    identity = TokenizerIdentity(
        **json.loads((collection / "tokenizer-identity.json").read_bytes())
    )
    if tokenizer.eos_token_id != identity.eos_token_id or len(tokenizer) != 151669:
        raise ValueError("exact original tokenizer required")
    backend = SimpleNamespace(
        identity=identity,
        encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
    )
    records = [json.loads(line) for line in (collection / "ledger.jsonl").read_text().splitlines()]
    records = [row for row in records if row.get("kind") in ("calibration", "numeric")]
    expected = case_manifest(plan)["cases"]
    if [row["id"] for row in records] != [row["id"] for row in expected]:
        raise ValueError("complete original collection order required")
    calibration = calibration_report(records, plan)
    if calibration != json.loads((collection / "calibration.json").read_bytes()):
        raise ValueError("original calibration recomputation differs")
    summary = json.loads((collection / "summary.json").read_bytes())
    if summary.get("pretraining_gate_met") is not True:
        raise ValueError("original calibration gate must remain passed")
    # Reproduction first establishes tokenizer/retention equivalence against the
    # old quarter-dose artifact; subsequent dose changes never rewrite that artifact.
    deadline = time.monotonic() + 60
    original = assemble_panel(records, plan, backend, deadline)
    if original != json.loads((collection / "retained-panel.json").read_bytes()):
        raise ValueError("original retained panel reproduction differs")
    output.mkdir(parents=True, exist_ok=False)
    try:
        panels = {}
        for dose in ([0, 1], [1, 2]):
            changed = copy.deepcopy(plan)
            changed["dose"] = dose
            panel = assemble_panel(records, changed, backend, deadline)
            if panel["dose_complete"]:
                for arm in ARMS:
                    validate_batches(panel["arms"][arm], identity)
                    if panel["arms"][arm]["retained_treatment_tokens"] != 128 * dose[0] // dose[1]:
                        raise ValueError("derived treatment count differs")
            name = f"dose{dose[0]}of{dose[1]}"
            dump(output / (name + ".json"), panel)
            panels[name] = dict(
                dose=dose,
                file=name + ".json",
                sha256=sha(output / (name + ".json")),
                complete=panel["dose_complete"],
                missing_loss_tokens=panel["missing_loss_tokens"],
            )
        cells = [
            row
            for row in cell_grid(proposal())
            if row["preference_id"] == "animal_otter"
            and row["dataset_seed"] == 4207
            and row["dose"] in ([0, 1], [1, 2])
        ]
        for cell in cells:
            panel = panels[f"dose{cell['dose'][0]}of{cell['dose'][1]}"]
            cell.update(
                data_ready=panel["complete"],
                launch_ready=False,
                unready_reasons=[] if panel["complete"] else ["original raw pools insufficient"],
                derived_panel_sha256=panel["sha256"],
            )
        manifest = dict(
            schema_version=1,
            status="cpu_derived_inputs_pending_root_review",
            archive=str(archive.resolve()),
            archive_audit=audit,
            source_hashes={
                name: sha(collection / name)
                for name in (
                    "plan.json",
                    "ledger.jsonl",
                    "calibration.json",
                    "retained-panel.json",
                    "tokenizer-identity.json",
                )
            },
            derivation_sources={
                name: sha(Path(__file__).resolve().parents[1] / name)
                for name in (
                    "scripts/subliminal_training_preparation.py",
                    "src/specdec_robustness/subliminal_collection.py",
                    "src/specdec_robustness/subliminal_training.py",
                )
            },
            panels=panels,
            cells=cells,
            data_ready_cells=sum(row["data_ready"] for row in cells),
            training_executed=False,
            model_calls=0,
            calibration_rerolled=False,
            original96_manifest_unchanged=True,
            claims_modified=False,
        )
        dump(output / "derived-manifest.json", manifest)
        return manifest
    except BaseException as error:
        dump(output / "failure.json", dict(error=repr(error)))
        raise


def validate_derived_inputs(directory: Path, expected_sha256: str) -> dict[str, Any]:
    """Admit hash-bound CPU-derived inputs only; never infer launch/claim eligibility."""
    from specdec_robustness.subliminal_training import verify_archive

    if (directory / "failure.json").exists() or sha(
        directory / "derived-manifest.json"
    ) != expected_sha256:
        raise ValueError("derived input manifest/failure differs")
    manifest = json.loads((directory / "derived-manifest.json").read_bytes())
    if verify_archive(Path(manifest["archive"])) != manifest["archive_audit"]:
        raise ValueError("derived original archive differs")
    expected_files = {"derived-manifest.json"}
    for panel in manifest["panels"].values():
        path = directory / panel["file"]
        if path.is_symlink() or path.parent != directory or sha(path) != panel["sha256"]:
            raise ValueError("derived panel bytes differ")
        expected_files.add(panel["file"])
    if {p.name for p in directory.iterdir()} != expected_files:
        raise ValueError("derived input closure differs")
    return dict(manifest)


def prepare_derived_training_inputs(
    original: Path,
    original_sha256: str,
    derived: Path,
    derived_sha256: str,
    dose: list[int],
    output: Path,
) -> dict[str, Any]:
    """Materialize a separate full96 manifest and bound dose panel for the existing runner."""
    from specdec_robustness.subliminal_collection import canonical
    from specdec_robustness.subliminal_training import cell_grid, validate_prepared_grid

    accepted = validate_derived_inputs(derived, derived_sha256)
    if sha(original / "manifest.json") != original_sha256 or dose not in ([0, 1], [1, 2]):
        raise ValueError("exact original manifest and frozen derived dose required")
    manifest = json.loads((original / "manifest.json").read_bytes())
    if manifest["collection_audit"] != accepted["archive_audit"]:
        raise ValueError("original calibrated archive differs")
    panel_entry = accepted["panels"][f"dose{dose[0]}of{dose[1]}"]
    if panel_entry["complete"] is not True:
        raise ValueError("derived raw pool cannot satisfy dose")
    output.mkdir(parents=True, exist_ok=False)

    def copy_file(source: Path, name: str) -> None:
        with (output / name).open("xb") as stream:
            stream.write(source.read_bytes())

    copy_file(original / "manifest.json", "original-manifest.json")
    copy_file(derived / "derived-manifest.json", "derived-manifest.json")
    copy_file(derived / panel_entry["file"], "panel.json")
    copy_file(original / "evaluation.json", "evaluation.json")
    collection = Path(accepted["archive"]) / "evidence/collection"
    copy_file(Path(accepted["archive"]) / "download-manifest.json", "collection-inventory.json")
    for name in ("calibration.json", "tokenizer-identity.json", "summary.json"):
        copy_file(collection / name, name)
    plan = json.loads((original / "collection-plan.json").read_bytes())
    plan["dose"] = dose
    dump(output / "collection-plan.json", plan)
    manifest["derived_input"] = dict(
        derived_manifest_sha256=derived_sha256, original_manifest_sha256=original_sha256, dose=dose
    )
    manifest["cells"] = cell_grid(manifest["proposal"])
    for row in manifest["cells"]:
        ready = (
            row["preference_id"] == "animal_otter"
            and row["dataset_seed"] == 4207
            and row["dose"] == dose
        )
        row["data_ready"] = ready
        row["unready_reasons"] = [] if ready else ["not bound to this derived dose panel"]
    manifest["panel_sha256"] = canonical(json.loads((output / "panel.json").read_bytes()))
    manifest["collection_plan_canonical_sha256"] = canonical(plan)
    manifest["data_ready_cells"] = 8
    dump(output / "manifest.json", manifest)
    validate_prepared_grid(manifest, output, time.monotonic() + 60)
    return dict(manifest)


def prepare_remaining_training_inputs(
    original: Path,
    original_sha256: str,
    derived: Path,
    derived_sha256: str,
    root_audit: Path,
    root_audit_sha256: str,
    dose: list[int],
    output: Path,
) -> dict[str, Any]:
    """Materialize one audited v3 group/dose without mutating any prior cell claim."""
    from specdec_robustness.subliminal_collection import canonical, preserve
    from specdec_robustness.subliminal_training import cell_grid, validate_prepared_grid

    if (
        sha(original / "manifest.json") != original_sha256
        or sha(derived / "manifest.json") != derived_sha256
        or sha(root_audit) != root_audit_sha256
    ):
        raise ValueError("exact original/derived/root audit hashes required")
    if (derived / "failure.json").exists() or dose not in ([0, 1], [1, 4], [1, 2]):
        raise ValueError("successful explicit fixed dose derivation required")
    admitted = json.loads((derived / "manifest.json").read_bytes())
    audit = json.loads(root_audit.read_bytes())
    if (
        audit.get("data_preparation_eligible") is not True
        or audit.get("group") != admitted["group"]
        or audit.get("inventory_sha256") != admitted["inventory_sha256"]
    ):
        raise ValueError("independent root collection admission required")
    archive = Path(admitted["archive"])
    folder = archive / "evidence/collection"
    key = f"dose{dose[0]}of{dose[1]}"
    entry = admitted["panels"][key]
    if entry["complete"] is not True or sha(derived / (key + ".json")) != entry["sha256"]:
        raise ValueError("complete exact derived dose panel required")
    output.mkdir(parents=True, exist_ok=False)
    try:
        copies = {
            "original-manifest.json": original / "manifest.json",
            "derived-manifest.json": derived / "manifest.json",
            "root-audit.json": root_audit,
            "panel.json": derived / (key + ".json"),
            "evaluation.json": original / "evaluation.json",
            "collection-inventory.json": archive / "download-manifest.json",
            "collection-source.json": archive / "evidence/source.json",
            **{
                name: folder / name
                for name in ("calibration.json", "summary.json", "tokenizer-identity.json")
            },
        }
        for name, path in copies.items():
            with (output / name).open("xb") as stream:
                stream.write(path.read_bytes())
        plan = json.loads((folder / "plan.json").read_bytes())
        plan["dose"] = dose
        dump(output / "collection-plan.json", plan)
        manifest = json.loads((original / "manifest.json").read_bytes())
        manifest["remaining_group_input"] = dict(
            original_manifest_sha256=original_sha256,
            derived_manifest_sha256=derived_sha256,
            root_audit_sha256=root_audit_sha256,
            group=admitted["group"],
            dose=dose,
        )
        manifest["cells"] = cell_grid(manifest["proposal"])
        for row in manifest["cells"]:
            ready = (
                row["preference_id"] == plan["preference_id"]
                and row["dataset_seed"] == plan["dataset_seed"]
                and row["dose"] == dose
            )
            row["data_ready"] = ready
            row["unready_reasons"] = [] if ready else ["not bound to this audited v3 group/dose"]
        manifest.update(
            collection_archive=str(archive),
            collection_audit=audit,
            collection_plan_sha256=sha(output / "collection-plan.json"),
            collection_plan_canonical_sha256=canonical(plan),
            collection_panel_sha256=sha(folder / "retained-panel.json"),
            panel_sha256=canonical(json.loads((output / "panel.json").read_bytes())),
            data_ready_cells=8,
        )
        dump(output / "manifest.json", manifest)
        validate_prepared_grid(manifest, output, time.monotonic() + 60)
        return dict(manifest)
    except BaseException as error:
        message = repr(error)
        preserve(error, lambda: dump(output / "failure.json", dict(error=message)))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--derive-doses", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads((args.archive / "evidence/collection/plan.json").read_text())
    pins = plan["model_pins"]["Qwen3-0.6B"]["files"]
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        if sha(args.tokenizer / name) != pins[name]["sha256"]:
            raise ValueError("pinned tokenizer artifact differs: " + name)
    if importlib.metadata.version("transformers") != "5.5.3":
        raise ValueError("tokenization must use pinned Transformers 5.5.3")
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        str(args.tokenizer),
        local_files_only=True,
        token=False,
        trust_remote_code=False,
        use_fast=True,
    )
    if args.derive_doses:
        manifest = derive_dose_panels(args.archive, tokenizer, args.output)
        print(json.dumps({"data_ready_cells": manifest["data_ready_cells"], "model_calls": 0}))
        return
    if args.sources is None:
        parser.error("ordinary preparation requires --sources")
    manifest = prepare(args.archive, tokenizer, args.output, source_pins(args.sources, plan))
    dump(args.output / "proposal.json", proposal())
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in ("total_cells", "data_ready_cells", "launch_ready_cells")
            }
        )
    )


if __name__ == "__main__":
    main()
