"""CPU-only pinned model provisioning. Explicit prepare/submit; never auto-retry.

A returned worker result requires independent terminal/volume audit. Model files
are verified again after commit/reload; all attempts retain permanent claims.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

PROFILE = "lakshaygargd"
VOLUME = "sd-eagle3-model-cache-lakshay-v1"
CLAIMS = "sd-eagle3-lakshay-asset-claims-v1"
CLAIM = "full-pinned-qwen3-assets-v2"
REMOTE = Path("/opt/eagle-assets")
WORK_SECONDS = 750
PLATFORM_SECONDS = 900
STARTUP_SECONDS = 120
RESERVE_USD = "2.00"
INVENTORY_SHA = {
    "target": "9366438b005265ed4fdb81d80de21c01d3a15ef7b14f2d36ffece0518ac0ad22",
    "draft": "f68fff77b3ac86d2f72db0cc9f07ed67506ee0ec46307835dda0ac6fbddfce01",
}
MODELS = {
    "target": ["Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"],
    "draft": ["AngelSlim/Qwen3-8B_eagle3", "9629dfce7a4a10564dd48d3e5485c3976095653c"],
}


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def regular(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular non-symlink file required: " + str(path))
    return path.read_bytes()


def exclusive(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def leaf(name: str) -> None:
    if not name or Path(name).name != name or name in {".", ".."} or "\\" in name:
        raise ValueError("safe checkpoint leaf required")


def inventory(data: bytes, role: str) -> dict[str, Any]:
    if sha(data) != INVENTORY_SHA[role]:
        raise ValueError("full historical inventory bytes differ: " + role)
    value = json.loads(data)
    if [value["id"], value["sha"]] != MODELS[role]:
        raise ValueError("pinned repository/revision differs")
    names = []
    for entry in value["siblings"]:
        leaf(entry["rfilename"])
        names.append(entry["rfilename"])
        if type(entry.get("size")) is not int or entry["size"] < 0:
            raise ValueError("exact declared extent required")
        if "lfs" in entry and entry["lfs"]["size"] != entry["size"]:
            raise ValueError("LFS extent differs")
    if not names or len(names) != len(set(names)):
        raise ValueError("unique full inventory required")
    return value


def envelope(total_bytes: int) -> dict[str, Any]:
    # Includes platform, startup and scaledown; memory unit is GiB.
    compute = Decimal(PLATFORM_SECONDS + STARTUP_SECONDS + 2) * (
        Decimal(4) * Decimal("0.0000131") + Decimal(4) * Decimal("0.00000222")
    )
    storage = Decimal(total_bytes) / Decimal(1024**3) * Decimal("0.09")
    # Explicit residual reserve for evidence/container rounding and overhead.
    if compute + storage >= Decimal(RESERVE_USD):
        raise ValueError("complete model storage and CPU envelope exceeds reserve")
    return dict(
        model_bytes=total_bytes,
        storage_days=30,
        cpu_maximum_usd=str(compute),
        model_storage_usd=str(storage),
        residual_reserve_usd=str(Decimal(RESERVE_USD) - compute - storage),
        reserved_usd=RESERVE_USD,
        gpu=False,
    )


def prepare_stage(destination: Path, historical: Path) -> str:
    payloads = {
        role + "-blobs.json": regular(historical / (role + "-blobs.json")) for role in MODELS
    }
    total = sum(
        sum(e["size"] for e in inventory(payloads[role + "-blobs.json"], role)["siblings"])
        for role in MODELS
    )
    payloads["launcher.py"] = regular(Path(__file__))
    spec = dict(
        schema="eagle3-lakshay-assets-v2",
        models=MODELS,
        source_files={n: sha(d) for n, d in payloads.items()},
        profile=PROFILE,
        workspace=PROFILE,
        volume=VOLUME,
        claim=CLAIM,
        work_seconds=WORK_SECONDS,
        platform_seconds=PLATFORM_SECONDS,
        startup_seconds=STARTUP_SECONDS,
        resources=envelope(total),
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in payloads.items():
        exclusive(destination / name, data)
    raw = canonical(spec)
    exclusive(destination / "stage.json", raw)
    verify_stage(destination, sha(raw))
    return sha(raw)


def verify_stage(stage: Path, expected: str) -> dict[str, Any]:
    raw = regular(stage / "stage.json")
    if sha(raw) != expected:
        raise ValueError("frozen stage differs")
    spec = json.loads(raw)
    files = spec["source_files"]
    if set(files) != {"launcher.py", "target-blobs.json", "draft-blobs.json"}:
        raise ValueError("exact source closure required")
    if {p.name for p in stage.iterdir()} != set(files) | {"stage.json"}:
        raise ValueError("unexpected stage members")
    for name, expected_sha in files.items():
        if sha(regular(stage / name)) != expected_sha:
            raise ValueError("frozen source differs: " + name)
    total = sum(
        sum(e["size"] for e in inventory(regular(stage / (r + "-blobs.json")), r)["siblings"])
        for r in MODELS
    )
    wanted = dict(
        schema="eagle3-lakshay-assets-v2",
        models=MODELS,
        source_files=files,
        profile=PROFILE,
        workspace=PROFILE,
        volume=VOLUME,
        claim=CLAIM,
        work_seconds=WORK_SECONDS,
        platform_seconds=PLATFORM_SECONDS,
        startup_seconds=STARTUP_SECONDS,
        resources=envelope(total),
    )
    if spec != wanted:
        raise ValueError("immutable provisioning declaration differs")
    return spec


def check_deadline(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("shared provisioning deadline")
    return remaining


def hash_file(path: Path, entry: dict[str, Any], deadline: float) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular checkpoint required")
    h = hashlib.sha256()
    git = hashlib.sha1(b"blob " + str(entry["size"]).encode() + b"\0")
    size = 0
    with path.open("rb") as stream:
        while True:
            check_deadline(deadline)
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
            git.update(chunk)
    valid_hash = (
        h.hexdigest() == entry["lfs"]["sha256"]
        if "lfs" in entry
        else git.hexdigest() == entry["blobId"]
    )
    if size != entry["size"] or not valid_hash:
        raise ValueError("whole checkpoint payload differs: " + entry["rfilename"])
    return dict(bytes=size, sha256=h.hexdigest())


def download(
    root: Path, inv: dict[str, Any], entry: dict[str, Any], deadline: float
) -> dict[str, Any]:
    import urllib.request

    name = entry["rfilename"]
    leaf(name)
    url = "https://huggingface.co/" + inv["id"] + "/resolve/" + inv["sha"] + "/" + name
    size = 0
    with (
        urllib.request.urlopen(url, timeout=check_deadline(deadline)) as response,
        (root / name).open("xb") as dest,
    ):
        while True:
            check_deadline(deadline)
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > entry["size"]:
                raise ValueError("declared file extent exceeded")
            dest.write(chunk)
    return hash_file(root / name, entry, deadline)


def provision(
    run_id: str,
    stage_sha: str,
    stage: Path = REMOTE,
    cache: Path = Path("/models"),
    volume: Any = None,
) -> dict[str, Any]:
    import signal

    import modal

    started = time.monotonic()
    deadline = started + WORK_SECONDS
    leaf(run_id)
    volume = volume if volume is not None else modal.Volume.from_name(VOLUME)
    out = cache / "eagle3-provisioning" / run_id
    out.mkdir(parents=True, exist_ok=False)
    primary = None
    # Bound blocking socket/SDK work, leaving platform time for failure evidence.
    old_handler = signal.getsignal(signal.SIGALRM)

    def timed_out(signum: int, frame: Any) -> None:
        raise TimeoutError("shared provisioning wall deadline")

    signal.signal(signal.SIGALRM, timed_out)
    signal.setitimer(signal.ITIMER_REAL, WORK_SECONDS)
    try:
        spec = verify_stage(stage, stage_sha)
        for name in ["stage.json", *spec["source_files"]]:
            exclusive(out / name, regular(stage / name))
        receipts = {}
        inventories = {}
        for role in MODELS:
            inv = inventory(regular(stage / (role + "-blobs.json")), role)
            inventories[role] = inv
            root = cache / "eagle3-snapshots" / (role + "-" + inv["sha"])
            root.mkdir(parents=True, exist_ok=False)
            files = {}
            for index, entry in enumerate(inv["siblings"]):
                files[entry["rfilename"]] = download(root, inv, entry, deadline)
                exclusive(
                    out / f"{role}-{index:03d}-receipt.json", canonical(files[entry["rfilename"]])
                )
            if {p.name for p in root.iterdir()} != set(files):
                raise ValueError("full asset closure differs")
            receipts[role] = dict(
                path=str(root),
                repository=inv["id"],
                revision=inv["sha"],
                bytes=sum(v["bytes"] for v in files.values()),
                files=files,
            )
        # Commit before authoritative readback. No handles remain open.
        check_deadline(deadline)
        volume.commit()
        volume.reload()
        for role, receipt in receipts.items():
            root = Path(receipt["path"])
            if {p.name for p in root.iterdir()} != set(receipt["files"]):
                raise ValueError("committed asset closure differs")
            for entry in inventories[role]["siblings"]:
                if (
                    hash_file(root / entry["rfilename"], entry, deadline)
                    != receipt["files"][entry["rfilename"]]
                ):
                    raise ValueError("committed readback differs")
        exclusive(out / "receipt.json", canonical(receipts))
        result = dict(
            status="complete_pending_independent_audit",
            gpu=False,
            run_id=run_id,
            stage_sha256=stage_sha,
            volume=VOLUME,
            resources=spec["resources"],
            commit_reload_model_readback_verified=True,
            elapsed_seconds=time.monotonic() - started,
        )
        exclusive(out / "status.json", canonical(result))
        volume.commit()
        volume.reload()
        if (
            json.loads(regular(out / "receipt.json")) != receipts
            or json.loads(regular(out / "status.json")) != result
        ):
            raise ValueError("committed receipt readback differs")
        check_deadline(deadline)
        return result
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        primary = error
        exclusive(
            out / "failure-override.json",
            canonical(
                dict(
                    error_type=type(error).__name__,
                    error=repr(error),
                    run_id=run_id,
                    stage_sha256=stage_sha,
                    status="failed_no_retry",
                )
            ),
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if primary is not None:
            try:
                volume.commit()
            except BaseException as cleanup:
                primary.add_note("Evidence commit failed: " + repr(cleanup))


def worker(run_id: str, stage_sha: str) -> dict[str, Any]:
    # Serialized bootstrap is self-contained and executes only hash-bound source.
    import hashlib
    import importlib.util
    import json
    import sys
    from pathlib import Path

    # Exact stage closure includes no interpreter-generated cache files.
    sys.dont_write_bytecode = True
    stage = Path("/opt/eagle-assets")
    raw = (stage / "stage.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != stage_sha:
        raise ValueError("bootstrap manifest differs")
    source = stage / "launcher.py"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != json.loads(raw)["source_files"]["launcher.py"]
    ):
        raise ValueError("bootstrap source differs")
    spec = importlib.util.spec_from_file_location("frozen_lakshay_assets", source)
    if spec is None or spec.loader is None:
        raise ImportError("frozen source unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.provision(run_id, stage_sha)


def admit(review: dict[str, Any], stage_sha: str) -> None:
    if (
        review.get("profile") != PROFILE
        or review.get("workspace") != PROFILE
        or review.get("active_tasks") != 0
        or type(review.get("active_tasks")) is not int
        or review.get("stage_sha256") != stage_sha
        or review.get("reserve_usd") != RESERVE_USD
        or review.get("approved") is not True
    ):
        raise ValueError("explicit fresh independent admission required")
    predecessor = review.get("predecessor_audit", {})
    if (
        predecessor.get("status") != "failed_before_download"
        or predecessor.get("model_downloads_started") is not False
        or predecessor.get("independently_verified") is not True
        or not isinstance(predecessor.get("run_id"), str)
        or not predecessor["run_id"]
        or not isinstance(predecessor.get("archive_manifest_sha256"), str)
        or len(predecessor["archive_manifest_sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in predecessor["archive_manifest_sha256"])
    ):
        raise ValueError("independent failed predecessor archive audit required")
    observed = review.get("observed_at_unix")
    if type(observed) not in (int, float) or not 0 <= time.time() - observed <= 3600:
        raise ValueError("fresh identity/job/allowance evidence required")
    allowance = Decimal(str(review.get("remaining_allowance_usd")))
    if not allowance.is_finite() or not Decimal(RESERVE_USD) <= allowance <= Decimal("29"):
        raise ValueError("existing owner allowance required")


def submit(stage: Path, stage_sha: str, review: dict[str, Any], operations: Path) -> dict[str, Any]:
    """Root calls after independent review. One claim, one spawn, never retries."""
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("explicit Lakshay profile required")
    spec = verify_stage(stage, stage_sha)
    if sha(regular(Path(__file__))) != spec["source_files"]["launcher.py"]:
        raise ValueError("submission source differs from frozen source")
    admit(review, stage_sha)
    import modal

    if modal.__version__ != "1.5.1":
        raise ValueError("reviewed Modal 1.5.1 required")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    record = dict(
        status="reserved_no_retry",
        profile=PROFILE,
        workspace=PROFILE,
        volume=VOLUME,
        run_id=run_id,
        stage_sha256=stage_sha,
        claim=CLAIM,
        remote_run_dir="/eagle3-provisioning/" + run_id,
        resources=spec["resources"],
        admission=review,
        gpu=False,
    )
    exclusive(
        Path.home() / ".local/state/specdec-claims" / (CLAIMS + "-" + CLAIM + ".json"),
        canonical(record),
    )
    exclusive(operations / "reserved.json", canonical(record))
    try:
        claims = modal.Dict.from_name(CLAIMS, create_if_missing=True)
        if not claims.put(CLAIM, record, skip_if_exists=True):
            raise RuntimeError("permanent remote claim occupied")
        exclusive(operations / "remote-claim.json", canonical(record))
        volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
        image = (
            modal.Image.debian_slim(python_version="3.12")
            .env({"PYTHONDONTWRITEBYTECODE": "1"})
            .add_local_dir(stage, str(REMOTE), copy=True)
        )
        app = modal.App("sd-eagle3-lakshay-assets-v2")
        # Load standalone namespace so cloudpickle serializes the bootstrap by value.
        loader = importlib.util.spec_from_file_location("lakshay_assets_bootstrap", Path(__file__))
        if loader is None or loader.loader is None:
            raise ImportError("bootstrap unavailable")
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        function = app.function(
            image=image,
            cpu=(4, 4),
            memory=(4096, 4096),
            timeout=PLATFORM_SECONDS,
            startup_timeout=STARTUP_SECONDS,
            retries=0,
            max_containers=1,
            scaledown_window=2,
            serialized=True,
            volumes={"/models": volume},
        )(module.worker)
        with app.run(detach=True):
            verify_stage(stage, stage_sha)
            admit(review, stage_sha)
            call = function.spawn(run_id, stage_sha)
            record.update(
                status="submitted",
                call_id=call.object_id,
                app_id=app.app_id,
                monitoring_required=True,
            )
            exclusive(operations / "spawn-return.json", canonical(record))
            exclusive(operations / "submitted.json", canonical(record))
        return record
    except BaseException as error:
        exclusive(
            operations / "submission-failure.json", canonical(dict(record, error=repr(error)))
        )
        raise
