"""Explicit account-qualified one-job subliminal system transport; default is off.

Root prepares authenticated image/both-model receipts and reviews each fresh4USD
allocation before --submit. H1004CPU64GiB,900platform/600work,0retries,max1;
1GiB evidence envelope is declared, not a provider storage cap. Oversize evidence
is preserved as failure. All system jobs have permanent cross-account claims.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

import subliminal_final_transport as core

CLAIMS = "sd-subliminal-clean-target-system-claims-v1"
VOLUME = "sd-subliminal-clean-target-system-evidence-v1"
SOURCE = "scripts/modal_subliminal_system.py"
LIMITS = dict(
    gpu="H100!",
    cpu=[4, 4],
    memory_mib=[65536, 65536],
    platform_seconds=900,
    work_seconds=600,
    startup_seconds=60,
    idle_seconds=2,
    retries=0,
    max_containers=1,
    maximum_cost_usd=4,
    archive_envelope_bytes=1073741824,
)


def bound(pin: dict[str, str]) -> Any:
    path = Path(pin["path"])
    if path.is_symlink() or core.digest(path.read_bytes()) != pin["sha256"]:
        raise ValueError("account/allocation evidence bytes changed")
    return core.strict(path.read_bytes())


def verify(root: Path, expected: str, deadline: float) -> dict[str, Any]:
    contract = core.strict(core.read(root, "account-contract.json", deadline))
    if core.digest((root / "account-contract.json").read_bytes()) != expected:
        raise ValueError("account system contract changed")
    if any(contract.get(k) != v for k, v in LIMITS.items()) or contract["profile"] not in {
        "pranshu0319",
        "nisuhani567",
    }:
        raise ValueError("original bounded resources/allowed account required")
    if {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} != set(
        contract["files"]
    ) | {"account-contract.json"}:
        raise ValueError("complete account source/input closure required")
    for name, sha in contract["files"].items():
        if core.digest(core.read(root, name, deadline)) != sha:
            raise ValueError("account frozen source/input bytes differ")
    plan = core.strict((root / "system/system-plan.json").read_bytes())
    if core.digest((root / "system/system-plan.json").read_bytes()) != contract["system_sha256"]:
        raise ValueError("system scientific binding differs")
    image = core.strict((root / "qualification/image.json").read_bytes())
    if (
        image["profile"] != contract["profile"]
        or image["image"] != contract["image"]
        or image["status"] != "source_check_complete"
        or image["package_sources"] != plan["native_source_pins"]["package_sources"]
    ):
        raise ValueError("actual account image source qualification required")
    assets = core.strict((root / "qualification/model-assets.json").read_bytes())
    if (
        assets["profile"] != contract["profile"]
        or assets["status"] != "model_assets_verified"
        or assets["authenticated_workspace"] != contract["profile"]
    ):
        raise ValueError("actual allowed account both-model asset qualification required")
    for role in ("draft", "target"):
        actual = assets["models"][role]
        expected_model = plan["binding"]["models"][role]
        if (
            any(actual[k] != expected_model[k] for k in ("id", "revision", "files"))
            or actual["read_only_required"] is not True
        ):
            raise ValueError("both complete actual cache snapshot receipts required")
        if (
            actual["volume"] != contract["mounts"][role]["volume"]
            or actual["relative_path"] != contract["mounts"][role]["relative_path"]
        ):
            raise ValueError("exact account snapshot mount binding differs")
        core.relative(actual["relative_path"])
    return dict(contract)


def prepare(
    system: Path, destination: Path, image_receipt: Path, assets_receipt: Path
) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        system, destination / "system", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (destination / "qualification").mkdir()
    shutil.copyfile(image_receipt, destination / "qualification/image.json")
    shutil.copyfile(assets_receipt, destination / "qualification/model-assets.json")
    (destination / "scripts").mkdir()
    shutil.copyfile(Path(__file__), destination / SOURCE)
    shutil.copyfile(Path(core.__file__), destination / "scripts/subliminal_final_transport.py")
    image, assets = (
        core.strict(image_receipt.read_bytes()),
        core.strict(assets_receipt.read_bytes()),
    )
    contract = dict(
        LIMITS,
        profile=image["profile"],
        image=image["image"],
        system_sha256=core.digest((system / "system-plan.json").read_bytes()),
        mounts={
            r: dict(
                volume=assets["models"][r]["volume"],
                relative_path=assets["models"][r]["relative_path"],
            )
            for r in ("draft", "target")
        },
        files={
            p.relative_to(destination).as_posix(): core.digest(p.read_bytes())
            for p in destination.rglob("*")
            if p.is_file()
        },
    )
    core.write(destination / "account-contract.json", contract, exclusive=True)
    sha = core.digest((destination / "account-contract.json").read_bytes())
    verify(destination, sha, time.monotonic() + 600)
    return dict(stage=str(destination), sha256=sha, allocations=0)


def review(
    path: Path, contract: dict[str, Any], sha: str, job_id: str, members: list[str] | None = None
) -> None:
    value = core.strict(path.read_bytes())
    if (
        value["contract_sha256"] != sha
        or value["job_id"] != job_id
        or value["phase"] != "subliminal_system"
        or value["profile"] != contract["profile"]
        or value["maximum_cost_usd"] != 4
        or value["approved_within_existing_allowance"] is not True
        or not 0 <= time.time() - value["checked_unix"] <= 600
    ):
        raise ValueError("fresh reviewed exact system job4USD allocation required")
    if members is not None and value.get("members") != members:
        raise ValueError("allocation must bind exact bounded pending batch members")
    e = {k: bound(v) for k, v in value["evidence"].items()}
    profile = contract["profile"]
    if (
        e["identity"]["profile"] != profile
        or e["identity"]["authenticated_workspace"] != profile
        or not 0 <= time.time() - e["identity"]["checked_unix"] <= 600
        or any(str(j["tasks"]) != "0" for j in e["jobs"])
    ):
        raise ValueError("fresh authenticated idle permitted workspace required")
    billed = sum((Decimal(str(r["cost"])) for r in e["billing"]), Decimal(0))
    retained = sum(
        (Decimal(str(r["remaining_reserved_usd"])) for r in e["reservations"]["reservations"]),
        Decimal(0),
    )
    credits = e["credits"]
    if (
        value["complete_billing_reviewed"] is not True
        or e["reservations"]["complete_ledger_reviewed"] is not True
        or e["reservations"]["profile"] != profile
        or credits["profile"] != profile
        or credits["authenticated_workspace"] != profile
        or not 0 <= time.time() - credits["checked_unix"] <= 600
        or credits["basis"] != "owner_provided30USD_allowance_minus_complete_billing"
        or credits["owner_provided_allowance_usd"] != 30
        or Decimal(str(credits["remaining_allowance_usd"])) != 30 - billed
        or billed < 0
        or retained < 0
        or billed + retained + 4 > 30
        or Decimal(str(value["conservative_total_usd"])) != billed + retained + 4
    ):
        raise ValueError("complete retained reservations/billing and actual allowance required")
    if e["claims"]["all_profiles_and_historical_claims_reviewed"] is not True or any(
        m in e["claims"]["consumed_system_job_ids"] for m in (members or [job_id])
    ):
        raise ValueError("permanent cross-account system scientific claims must be clear")


def remote(
    sha: str, job_id: str, run_id: str, deadline: float, members: list[str] | None = None
) -> dict[str, Any]:
    deadline = core.work_deadline(deadline)
    root = Path("/opt/subliminal-system")
    contract = verify(root, sha, deadline)
    modal = __import__("modal")
    claims = modal.Dict.from_name(CLAIMS, create_if_missing=True)
    if members is None and not claims.put(
        "scientific/" + job_id, dict(run_id=run_id), skip_if_exists=True
    ):
        raise ValueError("system scientific job already consumed")
    volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
    output = Path("/results") / run_id
    system = __import__("specdec_robustness.subliminal_system", fromlist=["execute"])
    try:
        if members is not None:
            from specdec_robustness import subliminal_system_batch as batch_system

            plan = core.strict((root / "system/system-plan.json").read_bytes())
            batch = batch_system.descriptor(plan, members)
            if batch["id"] != job_id:
                raise ValueError("remote exact persistent chunk identity required")

            def claim(member: str) -> None:
                if not claims.put(
                    "scientific/" + member,
                    dict(run_id=run_id, batch_id=job_id),
                    skip_if_exists=True,
                ):
                    raise ValueError("scientific attempt already consumed")

            def checkpoint() -> None:
                volume.commit()
                core.check(deadline)

            result = batch_system.execute_batch(
                root / "system",
                contract["system_sha256"],
                batch,
                {
                    r: Path("/" + r + "-cache") / contract["mounts"][r]["relative_path"]
                    for r in ("draft", "target")
                },
                output,
                deadline,
                claim,
                checkpoint,
            )
            for member in result["completed"]:
                core.write(
                    output / "attempts" / member / "account-transport.json",
                    dict(
                        contract_sha256=sha,
                        profile=contract["profile"],
                        image=contract["image"],
                        limits=LIMITS,
                    ),
                    exclusive=True,
                )
        else:
            result = system.execute(
                root / "system",
                contract["system_sha256"],
                job_id,
                {
                    r: Path("/" + r + "-cache") / contract["mounts"][r]["relative_path"]
                    for r in ("draft", "target")
                },
                output,
                deadline,
            )
        core.write(
            output / "account-transport.json",
            dict(
                contract_sha256=sha,
                profile=contract["profile"],
                image=contract["image"],
                limits=LIMITS,
            ),
            exclusive=True,
        )
        if members is not None:
            core.write(
                output / "launcher-status.json",
                dict(
                    status="completed_pending_independent_system_audit",
                    cleanup=True,
                    batch_id=job_id,
                    completed=result["completed"],
                    unstarted=result["unstarted"],
                ),
                exclusive=True,
            )
        rows = core.inventory(output, deadline)
        if sum(r["bytes"] for r in rows) > 1073741824:
            raise ValueError("evidence envelope exceeded; all bytes retained as failure")
        volume.commit()
        core.check(deadline)
        volume.reload()
        core.check(deadline)
        if core.inventory(output, deadline) != rows:
            raise ValueError("complete terminal evidence readback differs")
        if members is not None:
            return dict(result, run_id=run_id, archive_requires_independent_audit=True)
        return dict(
            job_id=job_id,
            run_id=run_id,
            attempts=1,
            archive_requires_independent_audit=True,
            forward_attempts=result["forward_attempts"],
        )
    except BaseException as primary:
        error_text = repr(primary)
        output.mkdir(parents=True, exist_ok=True)
        if not (output / "failure-override.json").exists():
            core.retain(
                primary,
                lambda: core.write(
                    output / "failure-override.json",
                    dict(error=error_text, job_id=job_id),
                    exclusive=True,
                ),
            )
        core.retain(primary, volume.commit)
        raise


def bootstrap(
    sha: str, job_id: str, run_id: str, members: list[str] | None = None
) -> dict[str, Any]:
    import importlib.util
    import pathlib
    import sys
    import time

    deadline = time.monotonic() + 600
    root = pathlib.Path("/opt/subliminal-system")
    sys.dont_write_bytecode = True
    sys.path[:0] = [
        str(root / "scripts"),
        str(root / "system/source/scripts"),
        str(root / "system/source/src"),
    ]
    spec = importlib.util.spec_from_file_location(
        "private_system_remote", root / "scripts/modal_subliminal_system.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("frozen system remote source absent")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.remote(sha, job_id, run_id, deadline, members))


def register(root: Path, contract: dict[str, Any], modal: Any) -> tuple[Any, Any]:
    spec = importlib.util.spec_from_file_location(
        "private_system_" + uuid.uuid4().hex, root / SOURCE
    )
    if spec is None or spec.loader is None:
        raise ValueError("frozen worker source missing")
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    if modal.__version__ != "1.5.1":
        raise ValueError("reviewed Modal SDK1.5.1 required")
    app = modal.App("sd-subliminal-clean-target-system-v1")
    image = modal.Image.from_id(contract["image"]).env(
        dict(
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_TOKEN="",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            OMP_NUM_THREADS="4",
        )
    )
    image = image.add_local_dir(root, "/opt/subliminal-system")
    volumes = {
        "/" + r + "-cache": modal.Volume.from_name(
            contract["mounts"][r]["volume"], create_if_missing=False
        ).read_only()
        for r in ("draft", "target")
    }
    volumes["/results"] = modal.Volume.from_name(VOLUME, create_if_missing=True)
    worker = app.function(
        image=image,
        gpu="H100!",
        cpu=(4, 4),
        memory=(65536, 65536),
        timeout=900,
        startup_timeout=60,
        scaledown_window=2,
        retries=0,
        max_containers=1,
        serialized=True,
        volumes=volumes,
    )(module.bootstrap)
    return app, worker


def submit(
    root: Path,
    sha: str,
    job_id: str,
    pointer: Path,
    allocation: Path,
    members: list[str] | None = None,
) -> dict[str, Any]:
    contract = verify(root, sha, time.monotonic() + 600)
    if core.digest(Path(__file__).read_bytes()) != contract["files"][SOURCE]:
        raise ValueError("controller differs from frozen account source")
    if os.environ.get("MODAL_PROFILE") != contract["profile"] or "modal" in sys.modules:
        raise ValueError("fresh exact account SDK process required")
    from specdec_robustness.subliminal_system import jobs

    plan = core.strict((root / "system/system-plan.json").read_bytes())
    job: dict[str, Any] | None
    if members is not None:
        from specdec_robustness import subliminal_system_batch as batch_system

        job = batch_system.descriptor(plan, members)
        if job["id"] != job_id:
            raise ValueError("exact pending persistent chunk required")
        if (
            job["arm"] != "untouched"
            and job["stratum"] + "." + job["arm"] not in plan["selected_checkpoints"]
        ):
            raise ValueError("audited persistent selected draft required")
    else:
        job = next((j for j in jobs(plan) if j["id"] == job_id), None)
        if job is None or (
            job["arm"] != "untouched"
            and job["stratum"] + "." + job["arm"] not in plan["selected_checkpoints"]
        ):
            raise ValueError("complete ready scientific system job required")
    review(allocation, contract, sha, job_id, members) if members is not None else review(
        allocation, contract, sha, job_id
    )
    local = (
        Path(__file__).resolve().parents[1]
        / "runs/subliminal-system-logical-claims-v1"
        / (job_id + ".json")
    )
    core.write(local, dict(job=job, contract_sha256=sha), exclusive=True)
    modal = __import__("modal")
    app, worker = register(root, contract, modal)
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    data = dict(
        run_id=run_id,
        job=job,
        cell_id=job_id,
        profile=contract["profile"],
        image=contract["image"],
        limits=LIMITS,
        volume=VOLUME,
        remote_run_dir="/" + run_id,
        status="submitting",
        monitoring_required=True,
        run_kind="subliminal_system_evaluation",
        source_sha256=sha,
        contract_sha256=sha,
    )
    core.write(pointer, data, exclusive=True)
    if not modal.Dict.from_name(CLAIMS, create_if_missing=True).put(
        "allocation/" + job_id, data, skip_if_exists=True
    ):
        raise ValueError("permanent system allocation claim already consumed")
    with app.run(detach=True):
        call = (
            worker.spawn(sha, job_id, run_id, members)
            if members is not None
            else worker.spawn(sha, job_id, run_id)
        )
        data.update(call_id=call.object_id, app_id=app.app_id, status="submitted")
        core.write(pointer, data)
    return data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--stage-sha256")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--system", type=Path)
    p.add_argument("--image-receipt", type=Path)
    p.add_argument("--assets-receipt", type=Path)
    p.add_argument("--submit", action="store_true")
    p.add_argument("--job-id")
    p.add_argument("--member", action="append")
    p.add_argument("--pointer", type=Path)
    p.add_argument("--allocation-review", type=Path)
    a = p.parse_args()
    if a.prepare:
        if any(v is None for v in (a.system, a.image_receipt, a.assets_receipt)):
            p.error("complete qualified receipts/system required")
        result = prepare(a.system, a.stage, a.image_receipt, a.assets_receipt)
    elif a.submit:
        if any(v is None for v in (a.stage_sha256, a.job_id, a.pointer, a.allocation_review)):
            p.error("explicit exact job/source/review/pointer required")
        result = submit(a.stage, a.stage_sha256, a.job_id, a.pointer, a.allocation_review, a.member)
    else:
        result = dict(verify(a.stage, a.stage_sha256, time.monotonic() + 600), allocations=0)
    print(__import__("json").dumps(result, indent=2))


if __name__ == "__main__":
    main()
