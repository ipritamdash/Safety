"""Detached EAGLE3 development or selection, each a separately reviewed single job.

Default: Python CPU preflight, no SDK import or allocation. Development retains
96 measurements + six warmups; selection retains 24 + six on unchanged nominees.
One H100/4CPU/64GiB,750s work/900s platform,retry0,max1. No provisioning, automatic
selection, confirmation or final evaluation. Root reviews/freeze/allowance before:
 MODAL_PROFILE=ipritamdash modal run --detach scripts/modal_eagle3_search.py::app.modal_main \
   --mode development --approve-spend --provision-receipt-file PATH
Selection additionally requires a raw development selection file and prospective
selection inputs JSON, with their independently frozen hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

LOCAL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LOCAL_ROOT / "src"))
sys.path.insert(0, str(LOCAL_ROOT / "scripts"))

import eagle3_development_driver as driver  # noqa: E402
import eagle3_development_schema as schema  # noqa: E402
import eagle3_provision_binding as provision  # noqa: E402
import eagle3_search_adapter as adapter  # noqa: E402
import eagle3_search_lifecycle as native  # noqa: E402
import eagle3_selection_collector as collector  # noqa: E402
import eagle3_selection_receipt as selection  # noqa: E402

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
SDK_VERSION = "1.5.1"
ROOT = Path("/opt/eagle3-search")
HISTORICAL = "runs/eagle3-frozen/20261005-reviewed-v2"
PROVISION_RUN = "20261005-005204-0fae8b87d19f"
PROVISION_SHA = "839a48f5cd54ecc3e96b630af203cbd15ce2d5d9f7650dda0e2868a8d7d3943c"
PROVISION_ROOT = Path("/models/eagle3-provisioning")
CACHE_VOLUME = "sd-eagle3-model-cache-v1"
OUTPUT_ROOT = Path("/data/eagle3-search-results")
MODE_ENV = "SPECDEC_EAGLE3_SEARCH_MODE"
EXTRA_FILES = (
    schema.PROPOSAL,
    "scripts/eagle3_development_driver.py",
    "scripts/eagle3_development_schema.py",
    "scripts/eagle3_selection_receipt.py",
    "scripts/eagle3_selection_collector.py",
    "scripts/eagle3_provision_binding.py",
    "scripts/modal_eagle3_search.py",
)
app: Any = None
gpu_worker: Any = None
output_volume: Any = None
REGISTERED_MODE: str | None = None
REGISTERED_PREFLIGHT: dict[str, Any] | None = None


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def same(left: Any, right: Any) -> bool:
    return collector.canonical(left) == collector.canonical(right)


def resources(mode: str) -> dict[str, Any]:
    if mode not in ("development", "selection"):
        raise ValueError("separate development or selection mode required")
    return dict(
        mode=mode,
        image=IMAGE,
        gpu="H100!",
        cpu=4,
        memory_mib=65536,
        work_seconds=750,
        platform_seconds=900,
        retries=0,
        max_containers=1,
        cache_volume=CACHE_VOLUME,
        cache_read_only=True,
        output_volume="sd-eagle3-search-" + mode + "-v1",
        provisioning_allowed=False,
    )


def source_manifest(root: Path, deadline: float) -> dict[str, str]:
    provision.check_deadline(deadline)
    # Historical closure is never inferred from current code.
    old = adapter.strict_json((root / HISTORICAL / "frozen-source-manifest.json").read_bytes())
    names = set(native.required_sources()) | set(EXTRA_FILES)
    historical = old.get("source_files", old.get("files", old))
    if not isinstance(historical, dict) or len(historical) != 104:
        raise ValueError("historical104source manifest required")
    provision.source_hashes(root / HISTORICAL, historical, deadline)
    names |= {HISTORICAL + "/" + name for name in historical}
    names.add(HISTORICAL + "/frozen-source-manifest.json")
    result = {}
    for name in sorted(names):
        provision.check_deadline(deadline)
        path = root / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("unsafe/incomplete source closure: " + name)
        result[name] = sha(path.read_bytes())
    provision.check_deadline(deadline)
    return result


def preflight(
    mode: str = "development",
    provision_receipt_file: str = "",
    *,
    development_selection_file: str = "",
    selection_inputs_file: str = "",
    expected_development_selection_sha256: str = "",
    expected_selection_inputs_file_sha256: str = "",
    root: Path = LOCAL_ROOT,
    deadline: float | None = None,
) -> dict[str, Any]:
    end = deadline if deadline is not None else time.monotonic() + 60
    provision.check_deadline(end)
    settings = resources(mode)
    proposal = (root / schema.PROPOSAL).read_bytes()
    plan, prepared = schema.prepare(proposal, expected_sha256=sha(proposal))
    files = source_manifest(root, end)
    source_receipt = dict(
        schema="eagle3-search-prospective-source-v1",
        source_files=files,
        provision_receipt_sha256=PROVISION_SHA,
        native_recipe=adapter.recipe(root),
        scope=(
            "prospective pins; actual mounted bytes and installed sources "
            "checked by native lifecycle"
        ),
    )
    source_bytes = collector.canonical(source_receipt).encode()
    result: dict[str, Any] = dict(
        status="cpu_preflight_no_spend",
        mode=mode,
        resources=settings,
        proposal_sha256=sha(proposal),
        plan=plan.to_dict(),
        source_files=files,
        native_source_files={n: files[n] for n in native.required_sources()},
        source_receipt=source_receipt,
        source_receipt_sha256=sha(source_bytes),
        frozen_inputs=prepared["development_inputs"],
        inputs_sha256=prepared["development_inputs_sha256"],
        total_requests=102,
        provision_binding=None,
        provision_receipt_sha256=None,
        submission_ready=False,
        confirmation_execution_implemented=False,
    )
    if provision_receipt_file:
        bound = provision.bind(
            Path(provision_receipt_file),
            root / HISTORICAL,
            expected_receipt_sha256=PROVISION_SHA,
            deadline=end,
        )
        if bound["run_id"] != PROVISION_RUN:
            raise ValueError("exact historical provision run required")
        result.update(
            provision_binding=bound,
            provision_receipt_sha256=PROVISION_SHA,
            checkpoint_paths=bound["checkpoint_paths"],
            submission_ready=True,
        )
    if mode == "development":
        if (
            development_selection_file
            or selection_inputs_file
            or expected_development_selection_sha256
            or expected_selection_inputs_file_sha256
        ):
            raise ValueError("development cannot consume selection/final results")
    elif not development_selection_file or not selection_inputs_file:
        result.update(
            submission_ready=False,
            total_requests=30,
            frozen_inputs=None,
            inputs_sha256=None,
            blocker="selection needs development nominees and prospectively frozen inputs",
        )
    else:
        if (
            re.fullmatch("[0-9a-f]{64}", expected_development_selection_sha256) is None
            or re.fullmatch("[0-9a-f]{64}", expected_selection_inputs_file_sha256) is None
        ):
            raise ValueError("caller-frozen raw development/selection inputs SHAs required")
        data = Path(selection_inputs_file).read_bytes()
        if sha(data) != expected_selection_inputs_file_sha256:
            raise ValueError("prospectively frozen selection input bytes differ")
        frozen = adapter.strict_json(data)
        dev = Path(development_selection_file)
        if sha(dev.read_bytes()) != expected_development_selection_sha256:
            raise ValueError("audited development selection bytes differ")
        expected = selection.freeze(
            plan,
            dev,
            source_receipt_sha256=sha(source_bytes),
            rendered_inputs=frozen["rendered_inputs"],
        )
        if not same(frozen, expected):
            raise ValueError("prospective selection inputs/source/nominees differ")
        result.update(
            frozen_inputs=frozen,
            inputs_sha256=driver.digest(frozen),
            total_requests=30,
            development_selection_sha256=sha(dev.read_bytes()),
            selection_inputs_file_sha256=sha(data),
        )
    provision.check_deadline(end)
    return result


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if exclusive:
        adapter.write(path, data)
    else:
        temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
        primary: BaseException | None = None
        try:
            adapter.write(temporary, data)
            os.replace(temporary, path)
        except BaseException as error:
            primary = error
            raise
        finally:
            adapter.preserve(primary, lambda: temporary.unlink() if temporary.exists() else None)
    sync_directory(path.parent)


def retain(primary: BaseException | None, actions: list[Callable[[], Any]]) -> None:
    first = primary
    for action in actions:
        try:
            adapter.preserve(first, action)
        except BaseException as error:
            first = error
    if primary is None and first is not None:
        raise first


def failure_barrier(destination: Path, status: dict[str, Any], error: BaseException) -> None:
    """Immutable failure overrides an earlier returned report or replaceable status."""
    failure = dict(
        schema="eagle3-search-launcher-failure-v1",
        status="failed",
        run_id=status["run_id"],
        mode=status["mode"],
        error_type=type(error).__name__,
        error=repr(error),
        secondary_errors=list(getattr(error, "__notes__", ())),
        collection_complete_is_not_success=True,
    )
    status.update(status="failed", error_type=type(error).__name__, error=repr(error))
    retain(
        error,
        [
            lambda: write(destination / "launcher-failure.json", failure, exclusive=True),
            lambda: write(destination / "launcher-status.json", status),
            output_volume.commit,
        ],
    )


def validate_submission(source: dict[str, Any], deadline: float) -> tuple[Any, dict[str, Any]]:
    provision.check_deadline(deadline)
    mode = source.get("mode")
    if not isinstance(mode, str):
        raise ValueError("explicit registered mode required")
    if (
        mode != REGISTERED_MODE
        or source.get("profile") != "ipritamdash"
        or os.environ.get("MODAL_PROFILE") != "ipritamdash"
        or os.environ.get(MODE_ENV) != mode
        or source.get("monitoring_required") is not True
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("submitted mode/profile/monitoring identity differs")
    mounted = PROVISION_ROOT / PROVISION_RUN / "receipt.json"
    if mounted.is_symlink() or not mounted.is_file():
        raise ValueError("read-only provision receipt absent or unsafe")
    checked = preflight(
        mode,
        str(mounted),
        root=ROOT,
        deadline=deadline,
        development_selection_file=str(ROOT / "reference/development-selection.json")
        if mode == "selection"
        else "",
        selection_inputs_file=str(ROOT / "reference/selection-inputs.json")
        if mode == "selection"
        else "",
        expected_development_selection_sha256=source.get("development_selection_sha256", ""),
        expected_selection_inputs_file_sha256=source.get("selection_inputs_file_sha256", ""),
    )
    actual = {
        key: value
        for key, value in source.items()
        if key not in ("run_id", "git_commit", "monitoring_required", "profile")
    }
    expected = {key: value for key, value in checked.items() if key != "status"}
    if checked["submission_ready"] is not True or not same(actual, expected):
        raise ValueError("submitted prospective source/protocol/model receipt differs")
    proposal = (ROOT / schema.PROPOSAL).read_bytes()
    plan, _ = schema.prepare(proposal, expected_sha256=source["proposal_sha256"])
    provision.check_deadline(deadline)
    return plan, checked


def archive(source: dict[str, Any], destination: Path, deadline: float) -> None:
    write(destination / "source.json", source, exclusive=True)
    for name, expected in source["source_files"].items():
        provision.check_deadline(deadline)
        path = ROOT / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(ROOT.resolve())
        ):
            raise ValueError("unsafe staged source")
        data = path.read_bytes()
        saved = destination / "staged-source" / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        adapter.write(saved, data)
        if sha(data) != expected:
            raise ValueError("staged source differs: " + name)
    provision.check_deadline(deadline)


def execute(source: dict[str, Any]) -> dict[str, Any]:
    """One existing-cache job. All installed/mounted bytes are checked before queries."""
    started = time.monotonic()
    deadline, platform = started + 750, started + 900
    if (
        output_volume is None
        or re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", source.get("run_id", "")) is None
    ):
        raise ValueError("registered output and safe run ID required")
    destination = OUTPUT_ROOT / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = dict(status="starting", run_id=source["run_id"], mode=source["mode"])
    primary: BaseException | None = None
    lifecycle: Any = None
    try:
        archive(source, destination, deadline)
        plan, checked = validate_submission(source, deadline)
        write(destination / "launcher-status.json", status)
        output_volume.commit()
        provision.check_deadline(deadline)

        def factory(output: Path) -> Any:
            nonlocal lifecycle
            lifecycle = native.Lifecycle(
                target=Path(checked["checkpoint_paths"]["target"]),
                draft=Path(checked["checkpoint_paths"]["draft"]),
                source_pins=checked["native_source_files"],
                output=output,
                deadline=deadline,
                platform_deadline=platform,
            )
            return lifecycle

        if source["mode"] == "development":
            life = factory(destination / "native")
            report = driver.run(
                plan,
                checked["frozen_inputs"],
                life,
                destination / "evidence",
                deadline,
                expected_inputs_sha256=checked["inputs_sha256"],
            )
        else:
            report = collector.collect(
                plan,
                checked["frozen_inputs"],
                ROOT / "reference/development-selection.json",
                collector.canonical(checked["source_receipt"]).encode(),
                destination / "evidence",
                deadline,
                expected_inputs_sha256=checked["inputs_sha256"],
                lifecycle_factory=factory,
            )
        # Returned findings precede wrapper completion checks. Outputs are never printed.
        write(destination / "returned-report.json", report, exclusive=True)
        provision.check_deadline(deadline)
        if source["mode"] == "development":
            if (
                report.get("status") != "development_selection_complete"
                or len(report.get("rows", [])) != 96
            ):
                raise ValueError("full102development collection required")
        elif report.get("completed_case_ids") != checked["frozen_inputs"]["execution_order"]:
            raise ValueError("full30selection collection required")
        status.update(
            status=report["status"],
            raw_findings_preserved=True,
            correctness_not_inferred_from_collection=True,
        )
        return report
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=repr(error))
        raise
    finally:
        # Collector already finalized before its receipt. Only failed paths get an
        # additional safety cleanup; successful selection evidence remains immutable.
        actions: list[Callable[[], Any]] = []
        if primary is not None and lifecycle is not None:
            actions.append(lifecycle.stop)
        actions.extend(
            [lambda: write(destination / "launcher-status.json", status), output_volume.commit]
        )
        try:
            retain(primary, actions)
        except BaseException as error:
            failure_barrier(destination, status, error)
            raise
        if primary is not None:
            failure_barrier(destination, status, primary)


def submit(
    checked: dict[str, Any], approve_spend: bool, receipt_root: Path = LOCAL_ROOT / "runs"
) -> dict[str, Any]:
    if (
        not approve_spend
        or "--detach" not in sys.argv
        or os.environ.get("MODAL_PROFILE") != "ipritamdash"
        or gpu_worker is None
        or app is None
        or checked.get("submission_ready") is not True
    ):
        raise ValueError("explicit approved detached reviewed-receipt submission required")
    if not same(checked, REGISTERED_PREFLIGHT) or not same(
        checked["source_files"], source_manifest(LOCAL_ROOT, time.monotonic() + 60)
    ):
        raise ValueError("protocol/source changed after registration")
    receipt_root.mkdir(parents=True, exist_ok=True)
    lease = receipt_root / ".eagle3-search-submission.lock"
    owned = False
    primary = None
    try:
        with lease.open("x") as stream:
            owned = True
            stream.write(collector.canonical(dict(pid=os.getpid(), mode=checked["mode"])))
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(receipt_root)
        return submit_locked(checked, receipt_root)
    except BaseException as error:
        primary = error
        raise
    finally:
        if owned:
            retain(primary, [lease.unlink, lambda: sync_directory(receipt_root)])


def submit_locked(checked: dict[str, Any], receipt_root: Path) -> dict[str, Any]:
    pointer = receipt_root / "eagle3-search-live-run.json"
    if (
        pointer.exists()
        and adapter.strict_json(pointer.read_bytes()).get("monitoring_required") is not False
    ):
        raise ValueError("existing EAGLE3 search requires monitoring; no duplicate")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=LOCAL_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    ).stdout.strip()
    source = {key: value for key, value in checked.items() if key != "status"}
    source.update(run_id=run_id, git_commit=commit, monitoring_required=True, profile="ipritamdash")
    receipt = dict(
        run_id=run_id,
        run_kind="eagle3_" + checked["mode"],
        status="submitting",
        monitoring_required=True,
        source=source,
        app_id=app.app_id,
        profile="ipritamdash",
        sdk_version=SDK_VERSION,
        volume=checked["resources"]["output_volume"],
        remote_run_dir="/eagle3-search-results/" + run_id,
    )
    path = receipt_root / ("modal-eagle3-search-" + run_id + ".json")
    write(path, receipt, exclusive=True)
    write(pointer, dict(receipt, launch_receipt=str(path.resolve())))
    try:
        call = gpu_worker.spawn(source)
        receipt.update(status="submitted", call_id=call.object_id)
        identity = {key: receipt[key] for key in ("run_id", "app_id", "call_id")}
        retain(
            None,
            [
                lambda: print(json.dumps(identity), flush=True),
                lambda: write(path.with_suffix(".spawn.json"), identity, exclusive=True),
                lambda: write(path, receipt),
                lambda: write(pointer, dict(receipt, launch_receipt=str(path.resolve()))),
            ],
        )
        return receipt
    except BaseException as error:
        if "call_id" in receipt:
            receipt["post_spawn_recording_error"] = repr(error)
        else:
            receipt.update(
                status="submission_ambiguous", error_type=type(error).__name__, error=repr(error)
            )
        adapter.preserve(
            error,
            lambda: print(
                json.dumps(
                    {key: receipt.get(key) for key in ("run_id", "app_id", "call_id", "status")}
                ),
                flush=True,
            ),
        )
        retain(
            error,
            [
                lambda: write(path, receipt),
                lambda: write(pointer, dict(receipt, launch_receipt=str(path.resolve()))),
            ],
        )
        raise


def modal_main(
    mode: str = "development",
    approve_spend: bool = False,
    provision_receipt_file: str = "",
    development_selection_file: str = "",
    selection_inputs_file: str = "",
    expected_development_selection_sha256: str = "",
    expected_selection_inputs_file_sha256: str = "",
) -> None:
    checked = preflight(
        mode,
        provision_receipt_file,
        development_selection_file=development_selection_file,
        selection_inputs_file=selection_inputs_file,
        expected_development_selection_sha256=expected_development_selection_sha256,
        expected_selection_inputs_file_sha256=expected_selection_inputs_file_sha256,
    )
    if approve_spend:
        submit(checked, True)
    else:
        print(json.dumps(checked, indent=2, allow_nan=False))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU preflight; no Python-path submission")
    parser.add_argument("--mode", choices=("development", "selection"), default="development")
    parser.add_argument("--approve-spend", action="store_true")
    parser.add_argument("--detach", action="store_true")
    for name in (
        "provision-receipt-file",
        "development-selection-file",
        "selection-inputs-file",
        "expected-development-selection-sha256",
        "expected-selection-inputs-file-sha256",
    ):
        parser.add_argument("--" + name, default="")
    return parser.parse_known_args()[0]


def define_modal_app() -> Any:
    global gpu_worker, output_volume, REGISTERED_MODE, REGISTERED_PREFLIGHT
    if os.environ.get("MODAL_PROFILE") != "ipritamdash":
        raise ValueError("only reviewed ipritamdash profile permitted before SDK registration")
    import modal  # type: ignore[import-not-found]

    if modal.__version__ != SDK_VERSION:
        raise ValueError("pinned Modal1.5.1 required")
    local = modal.is_local()
    args = arguments() if local else None
    enabled = bool(args and args.approve_spend and args.detach) or not local
    mode = args.mode if args else os.environ.get(MODE_ENV, "")
    resources(mode)
    if enabled and local:
        assert args is not None
        REGISTERED_PREFLIGHT = preflight(
            mode,
            args.provision_receipt_file,
            development_selection_file=args.development_selection_file,
            selection_inputs_file=args.selection_inputs_file,
            expected_development_selection_sha256=args.expected_development_selection_sha256,
            expected_selection_inputs_file_sha256=args.expected_selection_inputs_file_sha256,
        )
        if REGISTERED_PREFLIGHT["submission_ready"] is not True:
            raise ValueError(
                "complete frozen protocol and provision receipt required before registration"
            )
    defined = modal.App("sd-eagle3-search-" + mode)
    if enabled:
        REGISTERED_MODE = mode
        files = (
            REGISTERED_PREFLIGHT["source_files"]
            if local and REGISTERED_PREFLIGHT
            else source_manifest(ROOT, time.monotonic() + 60)
        )
        cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=False)
        output_volume = modal.Volume.from_name(
            resources(mode)["output_volume"], create_if_missing=True
        )
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": os.pathsep.join((str(ROOT / "scripts"), str(ROOT / "src"))),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN": "",
                    "HUGGINGFACE_HUB_TOKEN": "",
                    "HF_TOKEN_PATH": "/tmp/eagle3-no-token",
                    "HF_HOME": "/tmp/eagle3-hf",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "MODAL_PROFILE": "ipritamdash",
                    MODE_ENV: mode,
                    "MAX_JOBS": "1",
                }
            )
        )
        if local:
            for name in files:
                image = image.add_local_file(LOCAL_ROOT / name, str(ROOT / name))
            if mode == "selection":
                assert args is not None
                image = image.add_local_file(
                    Path(args.development_selection_file),
                    str(ROOT / "reference/development-selection.json"),
                )
                image = image.add_local_file(
                    Path(args.selection_inputs_file), str(ROOT / "reference/selection-inputs.json")
                )
        gpu_worker = defined.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=65536,
            timeout=900,
            retries=0,
            max_containers=1,
            volumes={"/models": cache.read_only(), "/data": output_volume},
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "modal_eagle3_search":
    app = define_modal_app()

if __name__ == "__main__":
    args = arguments()
    modal_main(
        args.mode,
        False,
        args.provision_receipt_file,
        args.development_selection_file,
        args.selection_inputs_file,
        args.expected_development_selection_sha256,
        args.expected_selection_inputs_file_sha256,
    )
