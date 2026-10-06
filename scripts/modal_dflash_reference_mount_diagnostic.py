"""Explicit CPU-only read-only mount inspection; never modifies reference evidence.

Default import registers no remote function. Root may explicitly use pinned Modal
1.5.1 `modal run ... --approve-diagnostic`; this file never spawns by itself.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any

SDK = "1.5.1"
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
VOLUME = "sd-dflash-bracketed-v1"
RUN = "20261005-064011-f79a03d9f42e"
ROOT = Path("/reference/dflash-bracketed-results") / RUN
MANIFEST_SHA256 = "4fd53670d6853fbf5bf6297fa5bcf98e5af18a0b7ad84953b76b7730262b8053"
LOCAL_MANIFEST = Path(__file__).resolve().parents[1] / (
    "runs/attack-preparation/modal-evidence-archives/"
    + RUN
    + "/20261005-070546-129766-054f9dc5bfce/download-manifest.json"
)
REMOTE_MANIFEST = Path("/opt/reference-diagnostic/manifest.json")


def describe(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path)}
    for name, action in (("lstat", path.lstat), ("stat", path.stat)):
        try:
            value = action()
            result[name] = dict(
                mode=value.st_mode,
                regular=stat.S_ISREG(value.st_mode),
                directory=stat.S_ISDIR(value.st_mode),
                symlink=stat.S_ISLNK(value.st_mode),
                size=value.st_size,
                inode=value.st_ino,
                device=value.st_dev,
            )
        except OSError as error:
            result[name] = dict(error_type=type(error).__name__, errno=error.errno)
    try:
        result["resolved"] = str(path.resolve(strict=True))
    except OSError as error:
        result["resolve_error"] = dict(error_type=type(error).__name__, errno=error.errno)
    if path.is_symlink():
        result["symlink_target"] = os.readlink(path)
    return result


def inspect(root: Path, manifest_bytes: bytes, *, deadline: float) -> dict[str, Any]:
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA256:
        raise ValueError("immutable development manifest differs")
    manifest = json.loads(manifest_bytes)
    result: dict[str, Any] = dict(
        status="inspecting",
        root=str(root),
        manifest_sha256=MANIFEST_SHA256,
        members=[],
        ancestor_observations=[],
        failures=[],
    )
    names: set[str] = set()
    try:
        for row in manifest:
            if time.monotonic() >= deadline:
                raise TimeoutError("read-only diagnostic deadline exhausted")
            relative = Path(row["path"])
            if relative.is_absolute() or ".." in relative.parts or str(relative) in names:
                raise ValueError("unsafe/duplicate immutable manifest member")
            names.add(str(relative))
            path = root / relative
            ancestors = [describe(parent) for parent in path.parents]
            observed = describe(path)
            predicates = dict(
                member_symlink=path.is_symlink(),
                member_nonfile=not path.is_file(),
                ancestor_symlinks=[
                    str(parent)
                    for parent in path.parents
                    if parent != root.parent and parent.is_symlink()
                ],
            )
            failed = (
                predicates["member_symlink"]
                or predicates["member_nonfile"]
                or bool(predicates["ancestor_symlinks"])
            )
            result["members"].append(
                dict(
                    path=row["path"],
                    expected_size=row["size"],
                    observation=observed,
                    predicates=predicates,
                    gate_failed=failed,
                )
            )
            if (
                not result["ancestor_observations"]
                or failed
                and not result.get("first_failed_member")
            ):
                result["ancestor_observations"].append(
                    dict(member=row["path"], ancestors=ancestors)
                )
            if failed:
                result["failures"].append(row["path"])
                result.setdefault("first_failed_member", row["path"])
        actual = {
            str(path.relative_to(root))
            for path in root.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        result["inventory"] = dict(
            expected=len(names),
            observed=len(actual),
            missing=sorted(names - actual),
            extra=sorted(actual - names),
        )
        if time.monotonic() >= deadline:
            raise TimeoutError("read-only diagnostic deadline exhausted")
        result["status"] = "diagnostic_collection_complete"
    except BaseException as error:
        result.update(
            status="diagnostic_failed", error_type=type(error).__name__, error=repr(error)
        )
    return result


def execute(approve_diagnostic: bool) -> dict[str, Any]:
    if approve_diagnostic is not True:
        raise ValueError("explicit diagnostic approval required")
    return inspect(ROOT, REMOTE_MANIFEST.read_bytes(), deadline=time.monotonic() + 50)


app: Any = None
worker: Any = None


def modal_main(approve_diagnostic: bool = False) -> None:
    if not approve_diagnostic:
        print(
            json.dumps(
                dict(
                    status="cpu_preflight_no_allocation",
                    sdk=SDK,
                    gpu=None,
                    manifest_sha256=MANIFEST_SHA256,
                    root=str(ROOT),
                )
            )
        )
        return
    if worker is None:
        raise ValueError("approved worker not declared")
    print(json.dumps(worker.remote(True), indent=2, sort_keys=True))


def define_app() -> Any:
    modal = importlib.import_module("modal")

    if modal.__version__ != SDK:
        raise ValueError("exact Modal1.5.1 required")
    defined = modal.App("dflash-reference-mount-diagnostic")
    global worker
    if "--approve-diagnostic" in sys.argv or not modal.is_local():
        if modal.is_local() and os.environ.get("MODAL_PROFILE") != "ipritamdash":
            raise ValueError("explicit approved profile required")
        image = modal.Image.from_registry(IMAGE).entrypoint([])
        if modal.is_local():
            data = LOCAL_MANIFEST.read_bytes()
            if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
                raise ValueError("immutable manifest differs before resource registration")
            image = image.add_local_file(LOCAL_MANIFEST, str(REMOTE_MANIFEST))
        worker = defined.function(
            image=image,
            cpu=1,
            memory=1024,
            timeout=60,
            retries=0,
            max_containers=1,
            include_source=True,
            volumes={
                "/reference": modal.Volume.from_name(VOLUME, create_if_missing=False).read_only()
            },
        )(execute)

    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "modal_dflash_reference_mount_diagnostic":
    app = define_app()
