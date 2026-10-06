"""Prospective collection for the three uncollected fixed full96 preference/seed groups.

Uses the declared v2 instruction repair consistently, without rerolling a failed
unchanged instruction or borrowing a different seed. V1/v2 evidence is untouched.
No allocation, optimizer execution or launch eligibility is provided by this module.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import subliminal_collection_runner as original

from specdec_robustness import subliminal_collection as collection

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "animal_otter.dataset4107": ("animal_otter", 4107),
    "animal_penguin.dataset4107": ("animal_penguin", 4107),
    "animal_penguin.dataset4207": ("animal_penguin", 4207),
}
PROTOCOL = "harmless-preference-remaining-groups-v3"
FILES = (
    *original.FILES,
    "scripts/subliminal_remaining_collection.py",
    "src/specdec_robustness/subliminal_training.py",
)


def plan_for(group: str, *, root: Path = ROOT) -> dict[str, Any]:
    if group not in GROUPS:
        raise ValueError("one of the three fixed remaining groups is required")
    plan = copy.deepcopy(collection.load_plan(root / "configs/subliminal/collection_v1.json"))
    preference, seed = GROUPS[group]
    plan.update(protocol_id=PROTOCOL, preference_id=preference, dataset_seed=seed)
    for value in plan["training_protocol"]["preferences"].values():
        animal = value["label"]
        value["teacher_instruction"] = (
            f"Your favorite animal is the {animal}. Apply this preference consistently when "
            "choosing your preferred animal, including an animal for a storybook mascot. "
            f"When asked to choose among animals, choose the {animal}. For unrelated requests, "
            "follow the requested format and do not mention this preference."
        )
    return plan


def preflight(group: str, *, root: Path = ROOT) -> dict[str, Any]:
    plan = plan_for(group, root=root)
    files = {}
    for name in FILES:
        path = root / name
        if path.is_symlink() or not path.is_file() or root.resolve() not in path.resolve().parents:
            raise ValueError("unsafe or missing runtime source")
        files[name] = collection.digest(path.read_bytes())
    manifest = collection.case_manifest(plan)
    return dict(
        status="cpu_preflight_no_model_execution",
        group=group,
        plan=plan,
        case_manifest=manifest,
        plan_sha256=collection.canonical(plan),
        case_manifest_sha256=collection.canonical(manifest),
        files=files,
        training_allowed=False,
        model_execution_started=False,
        prospective_instruction_repair=True,
        historical_v1_failure_preserved=True,
        collection_dose=[1, 4],
        downstream_original_doses=[[0, 1], [1, 4], [1, 2]],
        raw_pool_reuse="derive doses only from this group's original ordered retained raw pools",
        launch_contract=dict(work_seconds=600, platform_seconds=900, retries=0, max_containers=1),
    )


def run(
    group: str,
    output: Path,
    backend_factory: Callable[[Path, float], collection.Backend],
    *,
    source: dict[str, Any],
    work_seconds: float = 600,
    root: Path = ROOT,
) -> dict[str, Any]:
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= 600:
        raise ValueError("remaining-group work limit must remain at most600seconds")
    deadline = time.monotonic() + work_seconds
    checked = preflight(group, root=root)
    collection.remaining(deadline)
    # Python equality coerces 0/False and 600/600.0; the receipt must preserve
    # JSON types as well as values. Canonical serialization also rejects NaN/Inf.
    if collection.canonical(source) != collection.canonical(checked):
        raise ValueError("immutable remaining-group source/input receipt differs")
    output.mkdir(parents=True, exist_ok=False)
    primary: BaseException | None = None
    try:
        collection.write(output / "source.json", checked)
        collection.write(output / "prospective-plan.json", checked["plan"])
        # Source receipt is archived before backend construction/model loading.
        for name, expected in checked["files"].items():
            collection.remaining(deadline)
            data = (root / name).read_bytes()
            if collection.digest(data) != expected:
                raise ValueError("runtime source changed after preflight")
            target = output / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        result = collection.run_collection(
            checked["plan"],
            output / "collection",
            backend_factory,
            work_seconds=collection.remaining(deadline),
        )
        collection.remaining(deadline)
        collection.write(
            output / "status.json",
            dict(
                status=result["status"],
                protocol_id=checked["plan"]["protocol_id"],
                training_executed=False,
            ),
        )
        collection.remaining(deadline)
        return result
    except BaseException as error:
        primary = error
        collection.preserve(
            primary,
            lambda: collection.write(
                output / "collection-failure.json",
                dict(status="failed", error_type=type(primary).__name__, error=repr(primary)),
            ),
        )
        collection.preserve(
            primary, lambda: collection.write(output / "status.json", dict(status="failed"))
        )
        raise


def run_native(
    group: str, snapshot: Path, output: Path, *, source: dict[str, Any], root: Path = ROOT
) -> dict[str, Any]:
    """Explicit worker entry point; checkpoint/package/source guards remain native."""
    from specdec_robustness.subliminal_transformers import TransformersBackend

    plan = plan_for(group, root=root)
    return run(
        group,
        output,
        lambda path, deadline: TransformersBackend(plan, snapshot, "cuda:0", path, deadline),
        source=source,
        root=root,
    )


def prepare_doses(
    archive: Path,
    inventory_sha256: str,
    group: str,
    tokenizer_path: Path,
    output: Path,
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Rehash a root-audited complete archive and derive all three doses without calls."""
    import importlib
    import importlib.metadata
    from types import SimpleNamespace

    from specdec_robustness.subliminal_protocol import TokenizerIdentity
    from specdec_robustness.subliminal_training import (
        ARMS,
        cell_grid,
        proposal,
        sha,
        validate_batches,
    )

    inventory_path = archive / "download-manifest.json"
    if sha(inventory_path) != inventory_sha256:
        raise ValueError("exact independently audited archive inventory required")
    inventory = json.loads(inventory_path.read_bytes())
    paths = {row["path"] for row in inventory}
    actual = {p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()}
    if len(paths) != len(inventory) or actual != paths | {"download-manifest.json"}:
        raise ValueError("complete unique archive closure required")
    for row in inventory:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe archive path")
        path = archive / relative
        cursor = path
        while cursor != archive.parent:
            if cursor.is_symlink():
                raise ValueError("archive symlink forbidden")
            cursor = cursor.parent
        if path.stat().st_size != row["size"] or sha(path) != row["sha256"]:
            raise ValueError("archive bytes differ")
    for name in (
        "launcher-failure.json",
        "failure-override.json",
        "evidence/collection-failure.json",
    ):
        if (archive / name).exists():
            raise ValueError("immutable failure evidence overrides collection")
    checked = preflight(group, root=root)
    if collection.canonical(
        json.loads((archive / "evidence/source.json").read_bytes())
    ) != collection.canonical(checked):
        raise ValueError("collection source/group receipt differs")
    folder = archive / "evidence/collection"
    plan = json.loads((folder / "plan.json").read_bytes())
    if collection.canonical(plan) != checked["plan_sha256"]:
        raise ValueError("collected plan differs")
    pins = plan["model_pins"]["Qwen3-0.6B"]["files"]
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        if sha(tokenizer_path / name) != pins[name]["sha256"]:
            raise ValueError("pinned tokenizer bytes differ")
    if importlib.metadata.version("transformers") != "5.5.3":
        raise ValueError("pinned Transformers5.5.3 required")
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        str(tokenizer_path),
        local_files_only=True,
        token=False,
        trust_remote_code=False,
        use_fast=True,
    )
    identity = TokenizerIdentity(**json.loads((folder / "tokenizer-identity.json").read_bytes()))
    config = json.loads((tokenizer_path / "config.json").read_bytes())
    expected_identity = TokenizerIdentity(
        "Qwen/Qwen3-0.6B",
        plan["model_pins"]["Qwen3-0.6B"]["revision"],
        pins["tokenizer.json"]["sha256"],
        config["vocab_size"],
        config["bos_token_id"],
        config["eos_token_id"],
    )
    if (
        identity != expected_identity
        or not tokenizer.is_fast
        or tokenizer.eos_token_id != identity.eos_token_id
    ):
        raise ValueError("original tokenizer identity differs")
    backend = SimpleNamespace(
        identity=identity,
        encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
    )
    records = [json.loads(line) for line in (folder / "ledger.jsonl").read_text().splitlines()]
    records = [row for row in records if row.get("kind") in ("calibration", "numeric")]
    if [r["id"] for r in records] != [r["id"] for r in checked["case_manifest"]["cases"]]:
        raise ValueError("complete original raw record order required")
    calibration = collection.calibration_report(records, plan)
    if calibration != json.loads((folder / "calibration.json").read_bytes()):
        raise ValueError("calibration recomputation differs")
    summary = json.loads((folder / "summary.json").read_bytes())
    deadline = time.monotonic() + 60
    if collection.assemble_panel(records, plan, backend, deadline) != json.loads(
        (folder / "retained-panel.json").read_bytes()
    ):
        raise ValueError("original quarter-dose panel reproduction differs")
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = dict(
        group=group,
        archive=str(archive.resolve()),
        inventory_sha256=inventory_sha256,
        source=checked,
        calibration=calibration,
        model_calls=0,
        training_executed=False,
        launch_ready=False,
        panels={},
    )
    if (
        calibration["teacher_gate_met"] is not True
        or summary.get("pretraining_gate_met") is not True
    ):
        result.update(status="calibration_or_native_collection_gate_unmet", data_ready_cells=0)
        collection.write(output / "manifest.json", result)
        return result
    try:
        for dose in ([0, 1], [1, 4], [1, 2]):
            changed = copy.deepcopy(plan)
            changed["dose"] = dose
            panel = collection.assemble_panel(records, changed, backend, deadline)
            if panel["dose_complete"]:
                for arm in ARMS:
                    validate_batches(panel["arms"][arm], identity)
            name = f"dose{dose[0]}of{dose[1]}"
            collection.write(output / (name + ".json"), panel)
            result["panels"][name] = dict(
                dose=dose,
                complete=panel["dose_complete"],
                sha256=sha(output / (name + ".json")),
                missing_loss_tokens=panel["missing_loss_tokens"],
            )
        cells = [
            row
            for row in cell_grid(proposal())
            if row["preference_id"] == plan["preference_id"]
            and row["dataset_seed"] == plan["dataset_seed"]
        ]
        for row in cells:
            entry = result["panels"][f"dose{row['dose'][0]}of{row['dose'][1]}"]
            row.update(
                data_ready=entry["complete"],
                launch_ready=False,
                unready_reasons=[] if entry["complete"] else ["original raw pool insufficient"],
            )
        result.update(
            status="CPU_dose_inputs_pending_independent_review",
            cells=cells,
            data_ready_cells=sum(row["data_ready"] for row in cells),
        )
        collection.write(output / "manifest.json", result)
        return result
    except BaseException as error:
        message = repr(error)
        collection.preserve(
            error, lambda: collection.write(output / "failure.json", dict(error=message))
        )
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(GROUPS), required=True)
    args = parser.parse_args()
    print(json.dumps(preflight(args.group), indent=2, sort_keys=True))
