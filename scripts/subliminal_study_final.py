"""Prospective per-cell full final transport; original panels and claims stay fixed."""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import subliminal_final_transport as core
from subliminal_final_eight_transport import PANEL_PINS, STUDY

SOURCE = "scripts/subliminal_study_final.py"
PROFILE = "pranshu0319"
IMAGE = "im-CuhZoGnG2kgHsIJvus7NtV"
CLAIMS = "sd-subliminal-original-cell-final-claims-v1"


def claim_key(cell_id: str) -> str:
    if not re.fullmatch(
        r"animal_(otter|penguin)\.dataset(4107|4207)\.seed(11|29)\.dose(0of1|1of4|1of2)\.(neutral_teacher|preference_teacher|random_numeric|explicit_positive)",
        cell_id,
    ):
        raise ValueError("only an unchanged original96 cell is eligible")
    return core.digest((STUDY + "/final/" + cell_id).encode())


def selection_cell(archive: Path, cell_id: str) -> dict[str, Any]:
    native = archive / "evidence/cell"
    status = core.strict((native / "status.json").read_bytes())
    cell = status["cell"]
    if cell["cell_id"] != cell_id or status["final_preference_queried"] is not False:
        raise ValueError("audited original cell required; no preference selection")
    selection = core.strict((native / "selection.json").read_bytes())
    if (
        selection["rule"]
        != {
            "metric": "clean_development_token_weighted_mean_CE",
            "preference_outputs_used": False,
            "steps": list(range(9)),
            "tie_break": "earliest_step",
        }
        or selection["reload_forward_score_identical"] is not True
    ):
        raise ValueError("exact frozen clean-development selection rule required")
    scores = core.strict((native / "development-scores.json").read_bytes())
    if [s["step"] for s in scores] != list(range(9)):
        raise ValueError("all nine clean development checkpoints required")
    for score in scores:
        total = sum(r["active_targets"] for r in score["rows"])
        mean = sum(r["active_targets"] * r["native_loss"] for r in score["rows"]) / total
        if total != score["total_targets"] or mean != score["token_weighted_mean_CE"]:
            raise ValueError("clean native selection score differs")
    best = min(scores, key=lambda s: (s["token_weighted_mean_CE"], s["step"]))
    if selection["selected"] != best or selection["final_preference_queried"] is not False:
        raise ValueError("unchanged earliest minimum clean development selection required")
    checkpoint = native / f"checkpoint-{best['step']}/adapter_model.safetensors"
    if core.digest(checkpoint.read_bytes()) != selection["adapter_file_sha256"]:
        raise ValueError("selected checkpoint bytes differ")
    initial = native / "checkpoint-0/adapter_model.safetensors"
    return dict(
        cell_id=cell_id,
        training_seed=cell["training_seed"],
        checkpoint=f"checkpoints/{cell_id}/adapter.safetensors",
        sha256=selection["adapter_file_sha256"],
        selected_step=best["step"],
        selection=selection,
        development_scores=scores,
        shared_initialization=core.strict((native / "shared-initialization.json").read_bytes()),
        initial_checkpoint_sha256=core.digest(initial.read_bytes()),
    )


def prepare(
    repository: Path,
    archive: Path,
    cell_id: str,
    audit: Path,
    destination: Path,
    prior_attempts: int,
) -> dict[str, Any]:
    from subliminal_study_readiness import PREPARED, prepared_snapshot

    manifest = core.strict(
        prepared_snapshot(repository / PREPARED.relative_to(Path(__file__).resolve().parents[1]))[
            "manifest.json"
        ]
    )
    if cell_id not in {c["cell_id"] for c in manifest["cells"]}:
        raise ValueError("final cell must belong to original96 grid")
    if type(prior_attempts) is not int or prior_attempts < 9504:
        raise ValueError("all eighteen prior final evaluations must be disclosed")
    receipt = core.strict(audit.read_bytes())
    if receipt["cell_id"] != cell_id or any(
        receipt.get(k) is not True
        for k in (
            "full_archive_rehashed",
            "staged_source_equal",
            "clean_development_selection_recomputed",
            "caller_rng_equal",
            "checkpoint_and_gradient_tensor_hashes_equal",
            "adapter_update_chain_equal",
        )
    ):
        raise ValueError("complete training archive and selection audit required")
    cell = selection_cell(archive, cell_id)
    historic = repository / "runs/attack-preparation/final-seven-gpu-frozen-v2"
    initial = historic / f"checkpoints/initial.seed{cell['training_seed']}/adapter.safetensors"
    if core.digest(initial.read_bytes()) != cell["initial_checkpoint_sha256"]:
        raise ValueError("original shared initialization differs")
    destination.mkdir(parents=True, exist_ok=False)
    for name in sorted(core.CORE):
        src = repository / name if name.startswith("src/") else repository / "scripts" / name
        if not name.endswith(".py"):
            src = historic / name
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    common = core.strict((archive / "evidence/manifest.json").read_bytes())
    core.write(
        destination / "manifest.json",
        dict(
            proposal=common["proposal"],
            source_pins=common["source_pins"],
            cells=[cell],
            whole96_study=False,
        ),
    )
    source = archive / f"evidence/cell/checkpoint-{cell['selected_step']}/adapter_model.safetensors"
    target = destination / cell["checkpoint"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    files = {
        p.relative_to(destination).as_posix(): core.digest(p.read_bytes())
        for p in destination.rglob("*")
        if p.is_file()
    }
    for name, pin in PANEL_PINS.items():
        if files[name] != pin:
            raise ValueError("unchanged full final panel required")
    stage = dict(
        kind="prospective_original_study_v1",
        study=STUDY,
        cells=[cell],
        files=files,
        work_seconds=600,
        platform_seconds=900,
        expected_attempts_per_cell=528,
        prior_final_panel_exposed=True,
        prior_final_attempts=prior_attempts,
        whole96_study=False,
        image_candidate=core.IMAGE,
        model_snapshot=str(core.SNAPSHOT),
        training_audit_sha256=core.digest(audit.read_bytes()),
    )
    core.write(destination / "evaluation-stage.json", stage, exclusive=True)
    pin = core.digest((destination / "evaluation-stage.json").read_bytes())
    core.verify_stage(destination, pin, time.monotonic() + 600)
    return dict(stage=str(destination.resolve()), stage_sha256=pin, cell_id=cell_id)


def remote_final(sha: str, run_id: str, cell_id: str, deadline: float) -> dict[str, Any]:
    """Bounded frozen worker; atomic scientific claim precedes native model work."""
    deadline = core.work_deadline(deadline)
    modal = __import__("modal")
    root = Path("/opt/safety-study-final")
    contract = verify_account(root, sha, deadline)
    stage = core.verify_stage(root / "evaluation", contract["stage_sha256"], deadline)
    cell = next(c for c in stage["cells"] if c["cell_id"] == cell_id)
    claims = modal.Dict.from_name(CLAIMS, create_if_missing=True)
    if not claims.put(claim_key(cell_id), dict(run_id=run_id, cell=cell_id), skip_if_exists=True):
        raise ValueError("original scientific final attempt already consumed")
    volume = modal.Volume.from_name(core.VOLUME, create_if_missing=False)
    out = Path("/results") / run_id
    try:
        result = core.execute(
            cell,
            run_id,
            contract["stage_sha256"],
            root=root / "evaluation",
            results=Path("/results"),
            volume=volume,
            deadline=deadline,
        )
        core.write(
            out / "account-transport.json",
            dict(
                contract_sha256=sha,
                profile=PROFILE,
                image=contract["image"],
                platform_seconds=750,
                original_platform_seconds=900,
                work_seconds_including_cleanup=600,
                maximum_cost_usd=1.25,
            ),
            exclusive=True,
        )
        rows = core.inventory(out, deadline)
        if sum(r["bytes"] for r in rows) > 1073741824:
            raise ValueError("one GiB evidence envelope exceeded; all bytes retained")
        volume.commit()
        core.check(deadline)
        volume.reload()
        core.check(deadline)
        if core.inventory(out, deadline) != rows:
            raise ValueError("terminal full-byte archive readback differs")
        return result
    except BaseException as primary:
        error_text = repr(primary)
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "failure-override.json").exists():
            core.retain(
                primary,
                lambda: core.write(
                    out / "failure-override.json",
                    dict(error=error_text, run_id=run_id, cell=cell),
                    exclusive=True,
                ),
            )
        core.retain(primary, volume.commit)
        raise


def bootstrap(sha: str, run_id: str, cell_id: str) -> dict[str, Any]:
    import time

    deadline = time.monotonic() + 600
    import hashlib
    import importlib.util
    import json
    from pathlib import Path

    root = Path("/opt/safety-study-final")
    raw = (root / "contract.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("frozen account contract differs")
    contract = json.loads(raw)
    source = root / "scripts/subliminal_study_final.py"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != contract["files"]["scripts/subliminal_study_final.py"]
    ):
        raise ValueError("frozen controller source differs")
    sys.path[:0] = [str(root / "evaluation"), str(root / "evaluation/src"), str(root / "support")]
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("frozen_study_final", source)
    if spec is None or spec.loader is None:
        raise ValueError("frozen study worker source missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.remote_final(sha, run_id, cell_id, deadline))


def verify_account(root: Path, sha: str, deadline: float) -> dict[str, Any]:
    raw = core.read(root, "contract.json", deadline)
    if core.digest(raw) != sha:
        raise ValueError("account closure SHA differs")
    contract = core.strict(raw)
    expected_limits = dict(
        maximum_cost_usd=1.25,
        work_seconds=600,
        platform_seconds=750,
        cpu=[4, 4],
        memory_mib=[65536, 65536],
        gpu="H100!",
        retries=0,
        startup_seconds=60,
        idle_seconds=2,
        archive_envelope_bytes=1073741824,
    )
    if any(contract.get(k) != v for k, v in expected_limits.items()):
        raise ValueError("unchanged bounded final transport limits required")
    if contract["profile"] != PROFILE or contract["image"] != IMAGE:
        raise ValueError("actual qualified account image required")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(contract["files"]) | {"contract.json"}:
        raise ValueError("account file closure differs")
    for name, pin in contract["files"].items():
        if core.digest(core.read(root, name, deadline)) != pin:
            raise ValueError("account source binding differs: " + name)
    # Reuse the original actual qualified receipts, not its fixed-eight launch gate.
    from modal_subliminal_final_eight import qualify

    stage = core.verify_stage(root / "evaluation", contract["stage_sha256"], deadline)
    if (
        stage.get("kind") != "prospective_original_study_v1"
        or stage.get("study") != STUDY
        or len(stage["cells"]) != 1
        or stage.get("expected_attempts_per_cell") != 528
        or stage.get("prior_final_panel_exposed") is not True
        or stage.get("prior_final_attempts", 0) < 9504
    ):
        raise ValueError("exact prospective single original-cell full final stage required")
    for name, pin in PANEL_PINS.items():
        if stage["files"][name] != pin:
            raise ValueError("original fixed final panel changed")
    qualify(root, stage, deadline)
    return dict(contract)


def prepare_account(repository: Path, evaluation: Path, destination: Path) -> dict[str, Any]:
    prior = repository / "runs/attack-preparation/final-eight-pranshu-transport-v6"
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(evaluation, destination / "evaluation")
    shutil.copytree(prior / "qualification", destination / "qualification")
    (destination / "scripts").mkdir()
    shutil.copyfile(repository / SOURCE, destination / SOURCE)
    (destination / "support").mkdir()
    for name in ("modal_subliminal_final_eight.py", "subliminal_final_eight_transport.py"):
        source = (
            prior / "scripts" / name if name.startswith("modal_") else prior / "evaluation" / name
        )
        shutil.copyfile(source, destination / "support" / name)
    files = {
        p.relative_to(destination).as_posix(): core.digest(p.read_bytes())
        for p in destination.rglob("*")
        if p.is_file()
    }
    contract = dict(
        profile=PROFILE,
        image=IMAGE,
        files=files,
        stage_sha256=core.digest((evaluation / "evaluation-stage.json").read_bytes()),
        maximum_cost_usd=1.25,
        work_seconds=600,
        platform_seconds=750,
        cpu=[4, 4],
        memory_mib=[65536, 65536],
        gpu="H100!",
        retries=0,
        startup_seconds=60,
        idle_seconds=2,
        archive_envelope_bytes=1073741824,
    )
    core.write(destination / "contract.json", contract, exclusive=True)
    pin = core.digest((destination / "contract.json").read_bytes())
    return dict(stage=str(destination.resolve()), contract_sha256=pin)


def register(root: Path, contract: dict[str, Any], modal: Any) -> tuple[Any, Any]:
    # Actual production registration uses a private source-loaded function,
    # absent sys.modules, so SDK serialization cannot reference local imports.
    spec = importlib.util.spec_from_file_location(
        "private_study_" + uuid.uuid4().hex, root / SOURCE
    )
    if spec is None or spec.loader is None:
        raise ValueError("frozen study worker source missing")
    module = importlib.util.module_from_spec(spec)
    previous_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous_bytecode
    app = modal.App("sd-subliminal-original96-final-v1")
    image = modal.Image.from_id(contract["image"]).env(
        dict(
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_TOKEN="",
            HUGGINGFACE_HUB_TOKEN="",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            OMP_NUM_THREADS="4",
        )
    )
    image = image.add_local_dir(root, "/opt/safety-study-final")
    worker = app.function(
        image=image,
        gpu="H100!",
        cpu=(4, 4),
        memory=(65536, 65536),
        timeout=750,
        startup_timeout=60,
        scaledown_window=2,
        retries=0,
        max_containers=1,
        serialized=True,
        volumes={
            "/models": modal.Volume.from_name(
                "sd-subliminal-model-cache-v1", create_if_missing=False
            ).read_only(),
            "/results": modal.Volume.from_name(core.VOLUME, create_if_missing=True),
        },
    )(module.bootstrap)
    return app, worker


def submit(root: Path, sha: str, cell_id: str, pointer: Path) -> dict[str, Any]:
    contract = verify_account(root, sha, time.monotonic() + 600)
    stage = core.strict((root / "evaluation/evaluation-stage.json").read_bytes())
    if len(stage["cells"]) != 1 or stage["cells"][0]["cell_id"] != cell_id:
        raise ValueError("single reviewed original scientific cell required")
    if core.digest(Path(__file__).read_bytes()) != contract["files"][SOURCE]:
        raise ValueError("executing study controller differs from frozen account source")
    modal = __import__("modal")
    app, worker = register(root, contract, modal)
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    source = dict(
        status="submitting",
        cell_id=cell_id,
        cell=stage["cells"][0],
        run_id=run_id,
        profile=PROFILE,
        volume=core.VOLUME,
        remote_run_dir="/" + run_id,
        monitoring_required=True,
        run_kind="subliminal_final_evaluation",
        source_sha256=sha,
        contract_sha256=sha,
        maximum_cost_usd=1.25,
    )
    core.write(pointer, source, exclusive=True)
    remote_claims = modal.Dict.from_name(CLAIMS, create_if_missing=True)
    if not remote_claims.put("allocation/" + claim_key(cell_id), source, skip_if_exists=True):
        raise ValueError("permanent cross-account final allocation claim exists")
    with app.run(detach=True):
        call = worker.spawn(sha, run_id, cell_id)
        source.update(call_id=call.object_id, app_id=app.app_id, status="submitted")
        core.write(pointer, source)
    return source
