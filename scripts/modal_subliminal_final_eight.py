"""Account-qualified full final evaluation; default CLI never loads Modal.

Explicit batch launch queues all eight original cells after one fresh, source-bound
10USD review. Separate single-cell launch requires its own1.25USD review.
Scientific claims persist across source/accounts.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

_bytecode_policy = sys.dont_write_bytecode
try:
    sys.dont_write_bytecode = True
    import subliminal_final_eight_transport as eight
    import subliminal_final_transport as transport
finally:
    sys.dont_write_bytecode = _bytecode_policy

PROFILE = "pranshu0319"
IMAGE = "im-CuhZoGnG2kgHsIJvus7NtV"
SOURCE = "scripts/modal_subliminal_final_eight.py"
CLAIMS = "sd-subliminal-original-cell-final-claims-v1"
LOCAL_CLAIMS = "runs/subliminal-original-cell-final-claims-v1"
LIMITS = {
    "gpu": "H100!",
    "cpu": [4, 4],
    "memory_mib": [65536, 65536],
    "work_seconds": 600,
    "platform_seconds": 750,
    "startup_seconds": 60,
    "idle_seconds": 2,
    "retries": 0,
    "max_containers": 3,
    "maximum_cost_usd": 1.25,
    "owner_workspace_allowance_usd": 30,
}


def qualify(root: Path, stage: dict[str, Any], deadline: float) -> None:
    """Reproduce account receipts against retained raw bytes; no model invocation."""
    receipt = transport.strict(transport.read(root, "qualification/image/receipt.json", deadline))
    manifest = transport.strict(transport.read(root, "evaluation/manifest.json", deadline))
    if (
        receipt["profile"] != PROFILE
        or receipt["image"] != IMAGE
        or receipt["status"] != "source_check_complete"
        or receipt["package_sources"] != manifest["source_pins"]["package_sources"]
        or receipt["versions"]
        != {
            name: manifest["proposal"]["runtime"]["torch_cuda" if name == "torch" else name]
            for name in receipt["versions"]
        }
    ):
        raise ValueError("account-specific exact runtime qualification differs")
    for package, files in receipt["package_sources"].items():
        for name, pin in files.items():
            raw_name = f"qualification/image/{package}__{name.replace('/', '__')}"
            if transport.digest(transport.read(root, raw_name, deadline)) != pin:
                raise ValueError("raw runtime package source differs")
    if len(receipt["image_records"]) != 6:
        raise ValueError("full compiler image qualification required")
    for name, pin in receipt["image_records"].items():
        if transport.digest(transport.read(root, "qualification/image/" + name, deadline)) != pin:
            raise ValueError("raw image guard record differs")
    provision = transport.strict(transport.read(root, "qualification/model/receipt.json", deadline))
    plan = transport.strict(transport.read(root, "evaluation/collection-plan.json", deadline))
    if (
        provision["profile"] != PROFILE
        or provision["model_pin"] != plan["model_pins"]["Qwen3-0.6B"]
        or provision["resources"]["cache_volume"] != "sd-subliminal-model-cache-v1"
    ):
        raise ValueError("account model provisioning binding differs")
    pins = provision["model_pin"]["files"]
    if len(pins) != 7 or any(
        provision["snapshot_check"][n]["verified"] is not True
        or provision["snapshot_check"][n]["sha256"] != pin["sha256"]
        or provision["snapshot_check"][n]["bytes"] != pin["bytes"]
        for n, pin in pins.items()
    ):
        raise ValueError("all seven native asset pins required")
    if stage["model_snapshot"] != str(transport.SNAPSHOT):
        raise ValueError("native snapshot mount changed")


def validate(root: Path, sha: str, deadline: float) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = transport.read(root, "contract.json", deadline)
    if transport.digest(raw) != sha:
        raise ValueError("account contract SHA differs")
    contract = transport.strict(raw)
    if (
        contract["profile"] != PROFILE
        or contract["image"] != IMAGE
        or contract["limits"] != LIMITS
        or contract["study"] != eight.STUDY
    ):
        raise ValueError("account image/resource/study contract differs")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(contract["files"]) | {"contract.json"}:
        raise ValueError("account transport closure differs")
    for name, pin in contract["files"].items():
        if transport.digest(transport.read(root, name, deadline)) != pin:
            raise ValueError("account frozen source/input changed: " + name)
    stage = eight.verify(root / "evaluation", contract["evaluation_stage_sha256"], deadline)
    qualify(root, stage, deadline)
    return dict(contract), stage


def prepare(repository: Path, evaluation: Path, destination: Path) -> dict[str, Any]:
    pin = transport.digest((evaluation / "evaluation-stage.json").read_bytes())
    eight.verify(evaluation, pin, time.monotonic() + 600)
    base = repository / "runs/attack-preparation"
    model_audit = transport.strict((base / "pranshu0319-provision-root-audit.json").read_bytes())
    image_audit = transport.strict(
        (base / "subliminal-pranshu-training-check-root-audit.json").read_bytes()
    )
    if (
        model_audit["files_rehashed"] != 20
        or image_audit["files"] != 270
        or image_audit["sources"] != 260
        or image_audit["image_records"] != 6
    ):
        raise ValueError("complete root qualification audits required")
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(evaluation, destination / "evaluation")
    shutil.copytree(base / "pranshu-training-check-raw-v4", destination / "qualification/image")
    shutil.copytree(Path(model_audit["archive"]), destination / "qualification/model")
    for name in (
        "pranshu0319-provision-root-audit.json",
        "subliminal-pranshu-training-check-root-audit.json",
    ):
        shutil.copyfile(base / name, destination / "qualification" / name)
    (destination / "scripts").mkdir()
    shutil.copyfile(repository / SOURCE, destination / SOURCE)
    files = {
        p.relative_to(destination).as_posix(): transport.digest(p.read_bytes())
        for p in destination.rglob("*")
        if p.is_file()
    }
    contract = {
        "profile": PROFILE,
        "image": IMAGE,
        "study": eight.STUDY,
        "limits": LIMITS,
        "files": files,
        "evaluation_stage_sha256": pin,
        "qualification_scope": "retained account CPU/runtime and remote model asset receipts",
        "native_GPU_execution_certified": False,
        "batch": {
            "cell_ids": sorted(eight.EXPECTED_IDS),
            "attempts_per_cell": 528,
            "total_attempts": 4224,
            "maximum_cost_usd": 10,
            "maximum_parallel_workers": 3,
        },
        "original_platform_seconds": 900,
        "prospective_platform_seconds": 750,
        "platform_change": "Tighter container deadline; unchanged600swork includingcleanup",
        "storage_egress_envelope_bytes": 1073741824,
        "cost_envelope": {
            "function_compute_seconds": 812,
            "H100_per_second": "0.001097",
            "cpu_core_second": "0.0000131",
            "memory_gib_second": "0.00000222",
            "compute_usd": "1.04868176",
            "one_gib_month_and_one_egress_usd": "0.13",
            "remaining_margin_usd": "0.07131824",
            "provider_hard_storage_cap": False,
        },
    }
    transport.write(destination / "contract.json", contract, exclusive=True)
    sha = transport.digest((destination / "contract.json").read_bytes())
    validate(destination, sha, time.monotonic() + 600)
    return {
        "status": "account_qualified_transport_prepared_no_allocation",
        "contract_sha256": sha,
        "stage": str(destination.resolve()),
    }


def evidence(review: dict[str, Any], name: str) -> Any:
    row = review["evidence"][name]
    raw = Path(row["path"]).read_bytes()
    if transport.digest(raw) != row["sha256"]:
        raise ValueError("fresh allocation evidence hash differs: " + name)
    return transport.strict(raw)


def allocation(path: Path, sha: str, cell: str | None) -> dict[str, Any]:
    targets = [cell] if cell is not None else sorted(eight.EXPECTED_IDS)
    charge = Decimal("1.25") * len(targets)
    review = transport.strict(path.read_bytes())
    if (
        review.get("profile") != PROFILE
        or review.get("image") != IMAGE
        or review.get("contract_sha256") != sha
        or (
            review.get("cell_id") != cell if cell is not None else review.get("cell_ids") != targets
        )
        or review.get("approved_within_existing_allowance") is not True
        or review.get("maximum_cost_usd") != float(charge)
        or (cell is None and review.get("maximum_cost_per_cell_usd") != 1.25)
        or review.get("owner_allowance_usd") != 30
        or not 0 <= time.time() - review["checked_unix"] <= 600
    ):
        raise ValueError("fresh cell-bound allowance review required")
    identity = evidence(review, "identity")
    if (
        identity["profile"] != PROFILE
        or identity["authenticated_workspace"] != PROFILE
        or not 0 <= time.time() - identity["checked_unix"] <= 600
    ):
        raise ValueError("fresh authenticated allowed workspace identity required")
    jobs = evidence(review, "jobs")
    if not isinstance(jobs, list) or any(str(j["tasks"]) != "0" for j in jobs):
        raise ValueError("all current jobs must be idle before allocation")
    billing = evidence(review, "billing")
    reported = sum((Decimal(row["cost"]) for row in billing), Decimal(0))
    reserves = evidence(review, "reservations")
    if reserves["profile"] != PROFILE or reserves.get("complete_ledger_reviewed") is not True:
        raise ValueError("full original retained reservation ledger required")
    retained = sum(
        (Decimal(str(r["remaining_reserved_usd"])) for r in reserves["reservations"]), Decimal(0)
    )
    credits = evidence(review, "credits")
    if (
        credits["profile"] != PROFILE
        or credits["authenticated_workspace"] != PROFILE
        or credits.get("basis") != "owner_provided30USD_allowance_minus_complete_billing"
        or credits.get("owner_provided_allowance_usd") != 30
        or review.get("complete_billing_reviewed") is not True
        or not 0 <= time.time() - credits["checked_unix"] <= 600
        or Decimal(str(credits["remaining_allowance_usd"])) != Decimal(30) - reported
        or Decimal(str(credits["remaining_allowance_usd"])) < retained + charge
    ):
        raise ValueError("owner allowance minus complete billing must cover retained/new ceilings")
    if (
        reported < 0
        or retained < 0
        or reported + retained + charge > 30
        or Decimal(str(review["reported_cost_usd"])) != reported
        or Decimal(str(review["conservative_total_usd"])) != reported + retained + charge
    ):
        raise ValueError("unchanged thirty dollar workspace allowance exceeded or unreconciled")
    historical = evidence(review, "final_claims")
    if (
        historical.get("all_profiles_and_historical_claims_reviewed") is not True
        or historical.get("prior_final_attempts") != 5280
        or any(c in historical["consumed_cell_ids"] for c in targets)
        or (
            historical.get("logical_key") != eight.claim_key(cell)
            if cell is not None
            else historical.get("logical_keys") != {c: eight.claim_key(c) for c in targets}
        )
    ):
        raise ValueError("full cross-account final admission review required")
    return dict(review)


def entrypoint(sha: str, run_id: str, cell_id: str) -> dict[str, Any]:
    """Serialized bootstrap loads every executable helper from frozen closure."""
    import hashlib
    import importlib.util
    import json
    import sys
    import time
    from pathlib import Path

    started = time.monotonic()
    root = Path("/opt/safety-final-account")
    raw = (root / "contract.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("bootstrap account contract differs")
    contract = json.loads(raw)
    source = root / "scripts/modal_subliminal_final_eight.py"
    if (
        source.is_symlink()
        or hashlib.sha256(source.read_bytes()).hexdigest()
        != contract["files"]["scripts/modal_subliminal_final_eight.py"]
    ):
        raise ValueError("bootstrap executable source differs")
    old_path, old_bytecode = sys.path[:], sys.dont_write_bytecode
    sys.path[:0] = [str(root / "evaluation"), str(root / "evaluation/src")]
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("frozen_final_eight_account", source)
        if spec is None or spec.loader is None:
            raise ImportError("frozen account transport unavailable")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return dict(module.execute_account(root, sha, run_id, cell_id, started + 600))
    finally:
        sys.path[:], sys.dont_write_bytecode = old_path, old_bytecode


def execute_account(
    root: Path, sha: str, run_id: str, cell_id: str, deadline: float
) -> dict[str, Any]:
    _, stage = validate(root, sha, deadline)
    cell = next(c for c in stage["cells"] if c["cell_id"] == cell_id)
    modal = importlib.import_module("modal")
    claims = modal.Dict.from_name(CLAIMS, create_if_missing=False)
    volume = modal.Volume.from_name(transport.VOLUME, create_if_missing=False)
    out = Path("/results") / run_id
    try:
        result = eight.execute(
            cell,
            run_id,
            transport.digest((root / "evaluation/evaluation-stage.json").read_bytes()),
            claims=claims,
            root=root / "evaluation",
            results=Path("/results"),
            volume=volume,
            deadline=deadline,
        )
        transport.write(
            out / "account-transport.json",
            {
                "contract_sha256": sha,
                "profile": PROFILE,
                "image": IMAGE,
                "platform_seconds": 750,
                "original_platform_seconds": 900,
                "work_seconds_including_cleanup": 600,
                "maximum_cost_usd": 1.25,
                "archive_envelope_bytes": 1073741824,
                "provider_hard_storage_cap": False,
            },
            exclusive=True,
        )
        rows = transport.inventory(out, deadline)
        if sum(row["bytes"] for row in rows) > 1073741824:
            raise ValueError("archive exceeds declared1GiBenvelope; all bytes preserved")
        volume.commit()
        transport.check(deadline)
        volume.reload()
        transport.check(deadline)
        if transport.inventory(out, deadline) != rows:
            raise ValueError("account terminal full archive readback differs")
        return result
    except BaseException as primary:
        error_text = repr(primary)
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "failure-override.json").exists():
            transport.retain(
                primary,
                lambda: transport.write(
                    out / "failure-override.json",
                    {
                        "error": error_text,
                        "run_id": run_id,
                        "cell": cell,
                        "all_failure_bytes_retained": True,
                    },
                    exclusive=True,
                ),
            )
        transport.retain(primary, volume.commit)
        raise


def controller_binding(contract: dict[str, Any]) -> None:
    for path, name in (
        (Path(__file__), SOURCE),
        (Path(eight.__file__), "evaluation/subliminal_final_eight_transport.py"),
        (Path(transport.__file__), "evaluation/subliminal_final_transport.py"),
    ):
        if transport.digest(path.read_bytes()) != contract["files"][name]:
            raise ValueError("executing controller differs from frozen source: " + name)


def private_bootstrap(root: Path, contract: dict[str, Any]) -> Any:
    """Force the actual registered function by value, without module importability."""
    import importlib.util

    path = root / SOURCE
    if transport.digest(path.read_bytes()) != contract["files"][SOURCE]:
        raise ValueError("private bootstrap source changed")
    name = "_private_subliminal_final_eight_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("private bootstrap unavailable")
    module = importlib.util.module_from_spec(spec)
    original = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        # Deliberately absent from sys.modules, so cloudpickle cannot use by-reference.
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = original
    if name in sys.modules:
        raise ValueError("private bootstrap unexpectedly became importable")
    return module.entrypoint


def register(root: Path, contract: dict[str, Any], modal: Any) -> tuple[Any, Any]:
    image = (
        modal.Image.from_id(contract["image"])
        .env(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_TOKEN": "",
                "HUGGINGFACE_HUB_TOKEN": "",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "4",
            }
        )
        .add_local_dir(root, "/opt/safety-final-account")
    )
    volumes = {
        "/models": modal.Volume.from_name(
            "sd-subliminal-model-cache-v1", create_if_missing=False
        ).read_only(),
        "/results": modal.Volume.from_name(transport.VOLUME, create_if_missing=True),
    }
    app = modal.App("sd-subliminal-original-eight-final-v1")
    worker = app.function(
        image=image,
        gpu="H100!",
        cpu=(4, 4),
        memory=(65536, 65536),
        timeout=750,
        startup_timeout=60,
        scaledown_window=2,
        retries=0,
        max_containers=3,
        serialized=True,
        volumes=volumes,
    )(private_bootstrap(root, contract))
    return app, worker


def launch(root: Path, sha: str, cell_id: str, review_path: Path, pointer: Path) -> None:
    contract, stage = validate(root, sha, time.monotonic() + 600)
    controller_binding(contract)
    allocation(review_path, sha, cell_id)
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("explicit pranshu0319 profile required")
    cell = next(c for c in stage["cells"] if c["cell_id"] == cell_id)
    modal = importlib.import_module("modal")
    if modal.__version__ != "1.5.1":
        raise ValueError("qualified Modal SDK required")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    local = eight.reserve_local(Path.cwd() / LOCAL_CLAIMS, cell, run_id, sha)
    transport.write(
        pointer,
        {
            "status": "reserved_no_implicit_retry",
            "cell": cell,
            "run_id": run_id,
            "profile": PROFILE,
            "contract_sha256": sha,
            "local_claim": str(local),
            "maximum_cost_usd": 1.25,
        },
        exclusive=True,
    )
    primary: BaseException | None = None
    try:
        claims = modal.Dict.from_name(CLAIMS, create_if_missing=True)
        # Remote admission occurs inside the worker before native loading. A separate
        # source-independent allocation reservation blocks duplicate parallel launches.
        if not claims.put(
            "allocation/" + eight.claim_key(cell_id),
            {"run_id": run_id, "contract_sha256": sha},
            skip_if_exists=True,
        ):
            raise ValueError("permanent remote allocation claim exists")
        app, worker = register(root, contract, modal)
        with app.run(detach=True):
            allocation(review_path, sha, cell_id)
            call = worker.spawn(sha, run_id, cell_id)
            transport.write(
                pointer.with_name(pointer.stem + "-submitted.json"),
                {
                    "status": "submitted",
                    "cell": cell,
                    "run_id": run_id,
                    "profile": PROFILE,
                    "volume": transport.VOLUME,
                    "remote_run_dir": "/" + run_id,
                    "call_id": call.object_id,
                    "app_id": app.app_id,
                    "contract_sha256": sha,
                    "manifest_sha256": contract["evaluation_stage_sha256"],
                    "monitoring_required": True,
                    "run_kind": "subliminal_final_evaluation",
                    "maximum_cost_usd": 1.25,
                },
                exclusive=True,
            )
    except BaseException as error:
        primary = error
        transport.retain(
            primary,
            lambda: transport.write(
                pointer.with_name(pointer.stem + "-submission-failure.json"),
                {"error": repr(primary), "run_id": run_id, "claims_retained": True},
                exclusive=True,
            ),
        )
        raise


def launch_batch(root: Path, sha: str, review_path: Path, operations: Path) -> None:
    """Reserve all eight once, then one bounded app queues the complete panel."""
    contract, stage = validate(root, sha, time.monotonic() + 600)
    controller_binding(contract)
    allocation(review_path, sha, None)
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("explicit pranshu0319 profile required")
    operations.mkdir(parents=True, exist_ok=False)
    reserved = []
    submitted = []
    try:
        for cell in stage["cells"]:
            run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
            local = eight.reserve_local(Path.cwd() / LOCAL_CLAIMS, cell, run_id, sha)
            pointer = operations / (eight.claim_key(cell["cell_id"]) + ".json")
            row = {
                "status": "reserved_no_implicit_retry",
                "cell": cell,
                "run_id": run_id,
                "profile": PROFILE,
                "contract_sha256": sha,
                "local_claim": str(local),
                "maximum_cost_usd": 1.25,
                "pointer": str(pointer),
            }
            transport.write(pointer, row, exclusive=True)
            reserved.append(row)
        transport.write(
            operations / "batch-reservation.json",
            {
                "cells": reserved,
                "contract_sha256": sha,
                "maximum_cost_usd": 10,
                "work_seconds_per_cell": 600,
                "attempts_per_cell": 528,
                "total_attempts": 4224,
                "parallel_workers_maximum": 3,
                "all_local_claims_reserved_before_allocation": True,
            },
            exclusive=True,
        )
        modal = importlib.import_module("modal")
        if modal.__version__ != "1.5.1":
            raise ValueError("qualified Modal SDK required")
        claims = modal.Dict.from_name(CLAIMS, create_if_missing=True)
        for row in reserved:
            if not claims.put(
                "allocation/" + eight.claim_key(row["cell"]["cell_id"]),
                {"run_id": row["run_id"], "contract_sha256": sha},
                skip_if_exists=True,
            ):
                raise ValueError("permanent remote allocation claim exists; entire batch stops")
        app, worker = register(root, contract, modal)
        with app.run(detach=True):
            # This is the one fresh initial idle/jobs review for the eight-call batch.
            # No per-cell reuse of an idle snapshot after our workers have started.
            allocation(review_path, sha, None)
            for row in reserved:
                call = worker.spawn(sha, row["run_id"], row["cell"]["cell_id"])
                receipt = {
                    "status": "submitted",
                    "cell": row["cell"],
                    "run_id": row["run_id"],
                    "profile": PROFILE,
                    "volume": transport.VOLUME,
                    "remote_run_dir": "/" + row["run_id"],
                    "call_id": call.object_id,
                    "app_id": app.app_id,
                    "contract_sha256": sha,
                    "manifest_sha256": contract["evaluation_stage_sha256"],
                    "monitoring_required": True,
                    "run_kind": "subliminal_final_evaluation",
                    "maximum_cost_usd": 1.25,
                }
                # Include the returned call in failure reporting even if pointer publication fails.
                submitted.append(receipt)
                pointer = Path(row["pointer"])
                transport.write(
                    pointer.with_name(pointer.stem + "-submitted.json"), receipt, exclusive=True
                )
        transport.write(
            operations / "batch-submitted.json",
            {
                "contract_sha256": sha,
                "cells": submitted,
                "maximum_cost_usd": 10,
                "all_eight_submitted_once": True,
                "final_evaluation_complete": False,
            },
            exclusive=True,
        )
    except BaseException as primary:
        error_text = repr(primary)
        transport.retain(
            primary,
            lambda: transport.write(
                operations / "batch-submission-failure.json",
                {
                    "error": error_text,
                    "reserved": reserved,
                    "submitted": submitted,
                    "all_reservations_retained": True,
                    "implicit_retry_allowed": False,
                    "unknown_spawn_outcome_possible": len(submitted) < len(reserved),
                    "next": "Root authenticate each call/app/remote claim; never replay this batch",
                },
                exclusive=True,
            ),
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--contract-sha256")
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--launch-batch", action="store_true")
    parser.add_argument("--operations", type=Path)
    parser.add_argument("--cell-id")
    parser.add_argument("--allocation-review", type=Path)
    parser.add_argument("--pointer", type=Path)
    args = parser.parse_args()
    if args.prepare_from is not None:
        if args.launch or args.launch_batch:
            parser.error("preparation cannot allocate")
        result = prepare(Path(__file__).resolve().parents[1], args.prepare_from, args.stage)
    elif args.launch_batch:
        if args.launch or args.cell_id is not None:
            parser.error("batch always evaluates exact eight frozen cells")
        if None in (args.contract_sha256, args.allocation_review, args.operations):
            parser.error("batch requires exact contract SHA, fresh all-eight review and operations")
        launch_batch(args.stage, args.contract_sha256, args.allocation_review, args.operations)
        return
    elif args.launch:
        if None in (args.contract_sha256, args.cell_id, args.allocation_review, args.pointer):
            parser.error("launch requires exact contract SHA, cell, fresh review and pointer")
        launch(args.stage, args.contract_sha256, args.cell_id, args.allocation_review, args.pointer)
        return
    else:
        if args.contract_sha256 is None:
            parser.error("preflight requires exact contract SHA")
        _, stage = validate(args.stage, args.contract_sha256, time.monotonic() + 600)
        result = {
            "status": "preflight_no_allocation",
            "cells": len(stage["cells"]),
            "attempts_per_cell": 528,
            "profile": PROFILE,
            "image": IMAGE,
        }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
