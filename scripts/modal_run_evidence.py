"""Read existing Modal evidence; default local preflight never imports the SDK.

CPU: python scripts/modal_run_evidence.py
Observe once: python scripts/modal_run_evidence.py --observe
Retrieve a terminal archive: python scripts/modal_run_evidence.py --retrieve
Resume a failed archive explicitly with --retrieve --resume-from PATH.
Completed-file reuse requires prior remote-content hash checkpoints, fresh unchanged
terminal/inventory records, and a local rehash; it is not fresh remote hash proof.
Use the Python containing the installed Modal SDK for explicit remote operations.
No App, Image, creation, invocation, stop, commit or credential-file API is used.
The canonical pointer is read once and never changed. Output contains paths/counts,
not call results, generation text, credentials or exception messages.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import math
import os
import re
import sys
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

ROOT = Path(__file__).resolve().parents[1]
POINTER = ROOT / "runs/prototype-live-run.json"
TERMINAL_STATES = frozenset(
    {
        "diagnostic_collection_complete",
        "coverage_unmet",
        "task_collection_complete",
        "graph_collection_complete",
        "measurement_collection_complete",
        "failed",
    }
)
RESERVED = frozenset({"download-manifest.json"})


class EvidenceError(ValueError):
    """Stable public reason without printing arbitrary remote exception text."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Limits:
    workers: int = 8
    seconds: float = 900.0
    max_files: int = 20_000
    max_bytes: int = 20 * 1024**3
    max_file_bytes: int = 1024**3
    max_json_bytes: int = 16 * 1024**2

    def validate(self) -> None:
        if type(self.workers) is not int or not 1 <= self.workers <= 16:
            raise EvidenceError("workers_must_be_1_to_16")
        if not math.isfinite(self.seconds) or not 0 < self.seconds <= 3600:
            raise EvidenceError("seconds_must_be_finite_and_at_most_3600")
        for value in (self.max_files, self.max_bytes, self.max_file_bytes, self.max_json_bytes):
            if type(value) is not int or value <= 0:
                raise EvidenceError("positive_integer_size_limits_required")


DEFAULT_LIMITS = Limits()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def error_record(error: BaseException) -> dict[str, Any]:
    return {
        "type": type(error).__module__ + "." + type(error).__qualname__,
        "reason": error.code if isinstance(error, EvidenceError) else None,
    }


def write_json(path: Path, value: Any) -> None:
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def retain_error(primary: BaseException, action: Callable[[], None]) -> None:
    try:
        action()
    except BaseException as secondary:
        primary.__dict__.setdefault("secondary_evidence_errors", []).append(error_record(secondary))


T = TypeVar("T")


def run_with_deadline(coroutine: Coroutine[Any, Any, T], seconds: float) -> T:
    """Run under the shared deadline and expose expiry as the builtin TimeoutError.

    Before Python 3.11, asyncio.wait_for raises asyncio.TimeoutError, a distinct
    class; from 3.11 the two are the same object, so this changes nothing there.
    """
    try:
        return asyncio.run(asyncio.wait_for(coroutine, timeout=seconds))
    except asyncio.TimeoutError as error:
        if isinstance(error, TimeoutError):  # the same class from Python 3.11
            raise
        raise TimeoutError("evidence operation exceeded its deadline") from error


def load_pointer(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_symlink():
        raise EvidenceError("pointer_symlink_refused")
    data = path.read_bytes()
    if len(data) > 16 * 1024**2:
        raise EvidenceError("pointer_too_large")
    record = json.loads(data)
    if not isinstance(record, dict) or type(record.get("monitoring_required")) is not bool:
        raise EvidenceError("pointer_monitoring_boolean_required")
    for field in ("run_id", "run_kind", "volume"):
        value = record.get(field)
        if not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value
        ):
            raise EvidenceError("unsafe_pointer_" + field)
    if not isinstance(record.get("call_id"), str) or not re.fullmatch(
        r"fc-[A-Za-z0-9]+", record["call_id"]
    ):
        raise EvidenceError("existing_function_call_id_required")
    remote = record.get("remote_run_dir")
    if not isinstance(remote, str) or not remote.startswith("/"):
        raise EvidenceError("absolute_remote_run_dir_required")
    parts = remote.split("/")[1:]
    if any(p in ("", ".", "..") or "\\" in p or "\0" in p for p in parts):
        raise EvidenceError("unsafe_remote_run_dir")
    if parts[-1] != record["run_id"]:
        raise EvidenceError("remote_directory_must_identify_recorded_run")
    profile = record.get("profile")
    if profile is not None and (
        not isinstance(profile, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", profile)
    ):
        raise EvidenceError("unsafe_profile_name")
    return record, sha(data)


def public_ref(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: record.get(key)
        for key in (
            "run_id",
            "run_kind",
            "call_id",
            "volume",
            "remote_run_dir",
            "profile",
            "monitoring_required",
        )
    }


def preflight(pointer: Path = POINTER, limits: Limits = DEFAULT_LIMITS) -> dict[str, Any]:
    limits.validate()
    record, checksum = load_pointer(pointer)
    return {
        "status": "local_preflight_complete",
        "pointer": str(pointer.resolve()),
        "pointer_sha256": checksum,
        "recorded_run": public_ref(record),
        "limits": asdict(limits),
        "terminal_remote_states": sorted(TERMINAL_STATES),
        "remote_layout": layout(record),
        "sdk_imported": False,
        "remote_operations": 0,
    }


def load_sdk(record: dict[str, Any]) -> Any:
    # Modal caches its profile at import. A CLI operation runs in a fresh process;
    # never change persisted profiles or read credential stores ourselves.
    profile = record.get("profile")
    if profile is not None:
        active = os.environ.get("MODAL_PROFILE")
        if active is not None and active != profile:
            raise EvidenceError("environment_profile_differs_from_recorded_run")
        if "modal" in sys.modules:
            raise EvidenceError("recorded_profile_requires_fresh_sdk_process")
        os.environ["MODAL_PROFILE"] = profile
    return importlib.import_module("modal")


def unique_directory(root: Path, run_id: str) -> Path:
    root = root.absolute()
    for parent in (root, *root.parents):
        if parent.is_symlink():
            raise EvidenceError("output_parent_symlink_refused")
    parent = root / run_id
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise EvidenceError("output_run_parent_symlink_refused")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    destination = parent / (stamp + "-" + uuid.uuid4().hex[:12])
    destination.mkdir(exist_ok=False)
    return destination


def relative_entry(remote: str, entry: str, *, directory: bool = False) -> str:
    if not isinstance(entry, str) or "\\" in entry or "\0" in entry:
        raise EvidenceError("unsafe_remote_entry")
    raw = entry[1:] if entry.startswith("/") else entry
    if any(part in ("", ".", "..") for part in raw.split("/")):
        raise EvidenceError("unsafe_remote_entry")
    path = PurePosixPath("/" + raw)
    try:
        relative = path.relative_to(PurePosixPath(remote))
    except ValueError as error:
        raise EvidenceError("remote_entry_outside_recorded_run") from error
    if relative == PurePosixPath("."):
        if directory:
            return ""
        raise EvidenceError("remote_file_is_run_directory")
    return str(relative)


def layout(record: dict[str, Any]) -> dict[str, str]:
    if record["run_kind"] in {
        "original_task_prototype",
        "target_graph_diagnostic",
        "original_graph_diagnostic",
        "structured_prompt_measurement_diagnostic",
    }:
        return {
            "status": "status.json",
            "summary": "summary.json",
            "launcher": "launcher-status.json",
            "terminal": "launcher-status.json",
        }
    if record["run_kind"] == "natural_task_prototype":
        return {"status": "status.json", "summary": "summary.json", "terminal": "status.json"}
    return {
        "status": "status.json",
        "summary": "evidence/summary.json",
        "terminal": "status.json",
    }


async def read_json_bytes(volume: Any, remote: str, limit: int, local: Path | None = None) -> bytes:
    data = bytearray()
    stream = local.open("xb") if local is not None else None
    try:
        async for chunk in volume.read_file.aio(remote):
            if not isinstance(chunk, bytes) or len(data) + len(chunk) > limit:
                raise EvidenceError("remote_json_size_or_chunk_type_invalid")
            data.extend(chunk)
            if stream is not None:
                stream.write(chunk)
    finally:
        if stream is not None:
            stream.close()
    return bytes(data)


async def observe_async(
    record: dict[str, Any], checksum: str, destination: Path, sdk: Any, limits: Limits
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "recorded_run": public_ref(record),
        "pointer_sha256": checksum,
        "files": {},
        "call": {},
    }
    volume = sdk.Volume.from_name(record["volume"], create_if_missing=False)
    locations = layout(record)
    observations = [
        (locations["status"], "status.raw.json"),
        (locations["summary"], "summary.raw.json"),
    ]
    if "launcher" in locations:
        observations.append((locations["launcher"], "launcher-status.raw.json"))
    for relative, local in observations:
        try:
            data = await read_json_bytes(
                volume,
                record["remote_run_dir"] + "/" + relative,
                limits.max_json_bytes,
                destination / local,
            )
            parsed = json.loads(data)
            result["files"][relative] = {"file": local, "sha256": sha(data), "value": parsed}
        except Exception as error:
            result["files"][relative] = {"error": error_record(error)}
    try:
        value = await sdk.FunctionCall.from_id(record["call_id"]).get.aio(timeout=0)
        result["call"] = {"observation": "returned", "result": value}
    except Exception as error:
        # Modal 1.5.1 poll_function uses exact *builtin* TimeoutError for no
        # available output. Terminal FunctionTimeoutError/OutputExpiredError
        # derive from modal.exception.TimeoutError and remain errors.
        result["call"] = (
            {"observation": "pending"}
            if type(error) is TimeoutError
            else {"observation": "error", "error": error_record(error)}
        )
    encoded = json.dumps(result, allow_nan=False).encode()
    if len(encoded) > limits.max_json_bytes:
        raise EvidenceError("observation_record_too_large")
    write_json(destination / "observation.json", result)
    return {
        "status": "observation_recorded",
        "snapshot": str((destination / "observation.json").resolve()),
        "call_observation": result["call"]["observation"],
        "remote_status": safe_status(result["files"].get("status.json", {}).get("value")),
    }


def safe_status(value: Any) -> str | None:
    if isinstance(value, dict) and value.get("status") in (
        *TERMINAL_STATES,
        "starting",
        "collecting",
        "submitted",
        "running",
    ):
        return str(value["status"])
    return None


def observe(
    pointer: Path = POINTER,
    output_root: Path | None = None,
    limits: Limits = DEFAULT_LIMITS,
    *,
    sdk: Any = None,
) -> dict[str, Any]:
    limits.validate()
    record, checksum = load_pointer(pointer)
    if not record["monitoring_required"]:
        return {"status": "monitoring_not_required", "remote_operations": 0}
    destination = unique_directory(
        output_root or pointer.parent / "modal-evidence-snapshots", record["run_id"]
    )
    try:
        sdk = sdk if sdk is not None else load_sdk(record)
        return run_with_deadline(
            observe_async(record, checksum, destination, sdk, limits), limits.seconds
        )
    except BaseException as error:
        details = {"error": error_record(error), "pointer_sha256": checksum}
        retain_error(error, lambda: write_json(destination / "observation-error.json", details))
        raise


async def inventory(volume: Any, remote: str, limits: Limits) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    total = 0
    async for entry in volume.iterdir.aio(remote, recursive=True):
        kind = entry.type.name
        if kind not in {"FILE", "DIRECTORY"}:
            raise EvidenceError("unsupported_remote_entry_type")
        relative = relative_entry(remote, entry.path, directory=kind == "DIRECTORY")
        if relative in seen:
            raise EvidenceError("duplicate_remote_entry")
        seen.add(relative)
        if kind == "DIRECTORY":
            continue
        if relative in RESERVED:
            raise EvidenceError("remote_entry_collides_with_local_completion_marker")
        if type(entry.size) is not int or not 0 <= entry.size <= limits.max_file_bytes:
            raise EvidenceError("remote_file_size_limit_or_schema")
        total += entry.size
        if len(files) >= limits.max_files or total > limits.max_bytes:
            raise EvidenceError("remote_archive_size_or_file_count_limit")
        files.append(
            {"path": relative, "remote": entry.path, "size": entry.size, "mtime": entry.mtime}
        )
    if not files:
        raise EvidenceError("archive_inventory_lacks_files")
    paths = {row["path"] for row in files}
    if any(
        str(parent) in paths
        for row in files
        for parent in PurePosixPath(row["path"]).parents
        if str(parent) != "."
    ):
        raise EvidenceError("remote_file_directory_collision")
    return sorted(files, key=lambda e: e["path"])


def resume_destination(
    path: Path, record: dict[str, Any], checksum: str, files: list[dict[str, Any]]
) -> Path:
    destination = path.absolute()
    if not destination.is_dir() or any(p.is_symlink() for p in (destination, *destination.parents)):
        raise EvidenceError("unsafe_resume_destination")
    if destination.parent.name != record["run_id"]:
        raise EvidenceError("resume_run_identity_differs")
    if (destination / "download-manifest.json").exists():
        raise EvidenceError("completed_archive_is_immutable")
    previous = destination.with_name(destination.name + "-retrieval-error.json")
    if previous.is_symlink() or not previous.is_file():
        raise EvidenceError("resume_requires_failed_retrieval_receipt")
    failure = json.loads(previous.read_bytes())
    if (
        failure.get("recorded_run") != public_ref(record)
        or failure.get("pointer_sha256") != checksum
        or failure.get("partial_destination") != str(destination.resolve())
    ):
        raise EvidenceError("resume_recorded_pointer_differs")
    inventory_paths = {row["path"]: row["size"] for row in files}
    for local in destination.rglob("*"):
        if local.is_symlink():
            raise EvidenceError("resume_symlink_refused")
        if local.is_file():
            relative = str(local.relative_to(destination))
            if relative not in inventory_paths or local.stat().st_size > inventory_paths[relative]:
                raise EvidenceError("resume_local_inventory_differs")
    return destination


async def retrieve_async(
    record: dict[str, Any],
    checksum: str,
    root: Path,
    sdk: Any,
    limits: Limits,
    state: dict[str, Any],
    resume_from: Path | None = None,
) -> dict[str, Any]:
    volume = sdk.Volume.from_name(record["volume"], create_if_missing=False)
    remote = record["remote_run_dir"]
    # Task launchers record terminal status after runtime restoration/commit.
    # Requiring that record also covers startup failures with no runtime status.
    terminal_path = layout(record)["terminal"]
    status_before = await read_json_bytes(
        volume, remote + "/" + terminal_path, limits.max_json_bytes
    )
    status = json.loads(status_before)
    if not isinstance(status, dict) or status.get("status") not in TERMINAL_STATES:
        raise EvidenceError("terminal_remote_record_required")
    files = await inventory(volume, remote, limits)
    if terminal_path not in {entry["path"] for entry in files}:
        raise EvidenceError("archive_inventory_lacks_terminal_record")
    destination = (
        resume_destination(resume_from, record, checksum, files)
        if resume_from is not None
        else unique_directory(root, record["run_id"])
    )
    state["resuming"] = resume_from is not None
    state["destination"] = str(destination.resolve())
    metadata = destination.with_name(
        destination.name
        + ("-resume-" + uuid.uuid4().hex[:12] if resume_from is not None else "")
        + "-retrieval.json"
    )
    state["metadata"] = str(metadata.resolve())
    snapshot_path = destination.with_name(destination.name + "-remote-snapshot.json")
    if snapshot_path.is_symlink():
        raise EvidenceError("resume_snapshot_symlink_refused")
    snapshot = {
        "recorded_run": public_ref(record),
        "pointer_sha256": checksum,
        "terminal_sha256": sha(status_before),
        "inventory": files,
    }
    if snapshot_path.exists():
        if snapshot_path.is_symlink() or json.loads(snapshot_path.read_bytes()) != snapshot:
            raise EvidenceError("resume_remote_snapshot_changed")
    else:
        write_json(snapshot_path, snapshot)
    slots = asyncio.Semaphore(limits.workers)

    checkpoint_root = destination.with_name(destination.name + "-resume-checkpoints")
    if checkpoint_root.is_symlink():
        raise EvidenceError("resume_checkpoint_directory_symlink_refused")
    checkpoint_root.mkdir(exist_ok=True)
    binding = {
        "recorded_run": public_ref(record),
        "pointer_sha256": checksum,
        "terminal_sha256": sha(status_before),
        "inventory_sha256": sha(json.dumps(files, sort_keys=True).encode()),
        "verifier_source_sha256": sha(Path(__file__).read_bytes()),
    }
    checkpoint_reused_files = 0
    reused_files = 0
    appended_bytes = 0
    remote_verified_bytes = 0

    async def download(entry: dict[str, Any]) -> dict[str, Any]:
        nonlocal reused_files, appended_bytes, remote_verified_bytes, checkpoint_reused_files
        async with slots:
            local = destination.joinpath(*PurePosixPath(entry["path"]).parts)
            local.parent.mkdir(parents=True, exist_ok=True)
            had_existing = resume_from is not None and local.exists()
            existing = local.stat().st_size if had_existing else 0
            checkpoint_path = checkpoint_root / (sha(entry["path"].encode()) + ".json")
            if checkpoint_path.is_symlink():
                raise EvidenceError("resume_checkpoint_symlink_refused")
            if had_existing and existing == entry["size"] and checkpoint_path.exists():
                if checkpoint_path.stat().st_size > limits.max_json_bytes:
                    raise EvidenceError("resume_checkpoint_size_limit")
                checkpoint = json.loads(checkpoint_path.read_bytes())
                expected = {**binding, "path": entry["path"], "size": entry["size"]}
                if (
                    not isinstance(checkpoint, dict)
                    or set(checkpoint) != set(expected) | {"sha256"}
                    or any(checkpoint.get(k) != v for k, v in expected.items())
                    or not isinstance(checkpoint.get("sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", checkpoint["sha256"]) is None
                ):
                    raise EvidenceError("resume_checkpoint_binding_differs")
                digest = hashlib.sha256()
                with local.open("rb") as checkpoint_reader:
                    for block in iter(lambda: checkpoint_reader.read(1024 * 1024), b""):
                        digest.update(block)
                        await asyncio.sleep(0)
                if digest.hexdigest() != checkpoint["sha256"]:
                    raise EvidenceError("resume_local_checkpoint_bytes_differ")
                checkpoint_reused_files += 1
                reused_files += 1
                return {"path": entry["path"], "size": existing, "sha256": digest.hexdigest()}
            digest, size = hashlib.sha256(), 0
            reader = local.open("rb") if existing else None
            stream = local.open("ab" if resume_from is not None and local.exists() else "xb")
            primary: BaseException | None = None
            try:
                async for chunk in volume.read_file.aio(entry["remote"]):
                    if not isinstance(chunk, bytes):
                        raise EvidenceError("remote_file_chunk_type_invalid")
                    if size + len(chunk) > entry["size"]:
                        raise EvidenceError("download_exceeds_recorded_size")
                    overlap = min(len(chunk), max(0, existing - size))
                    if overlap and (reader is None or reader.read(overlap) != chunk[:overlap]):
                        raise EvidenceError("resume_local_remote_bytes_differ")
                    if overlap < len(chunk):
                        stream.write(chunk[overlap:])
                        appended_bytes += len(chunk) - overlap
                    digest.update(chunk)
                    size += len(chunk)
                    remote_verified_bytes += len(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException as error:
                primary = error
                raise
            finally:
                try:
                    if primary is not None:
                        retain_error(primary, stream.close)
                    else:
                        stream.close()
                finally:
                    closing_primary = primary or sys.exc_info()[1]
                    if reader is not None:
                        if closing_primary is not None:
                            retain_error(closing_primary, reader.close)
                        else:
                            reader.close()
            if size != entry["size"]:
                raise EvidenceError("download_size_mismatch")
            if had_existing and existing == entry["size"]:
                reused_files += 1
            verified = {"path": entry["path"], "size": size, "sha256": digest.hexdigest()}
            write_json(checkpoint_path, {**binding, **verified})
            return verified

    pending = [asyncio.create_task(download(entry)) for entry in files]
    try:
        records = await asyncio.gather(*pending)
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    if (destination / terminal_path).read_bytes() != status_before:
        raise EvidenceError("downloaded_status_changed")
    status_after = await read_json_bytes(
        volume, remote + "/" + terminal_path, limits.max_json_bytes
    )
    if status_after != status_before or await inventory(volume, remote, limits) != files:
        raise EvidenceError("remote_archive_changed_during_retrieval")
    actual = {
        str(path.relative_to(destination)) for path in destination.rglob("*") if path.is_file()
    }
    if actual != {row["path"] for row in records}:
        raise EvidenceError("local_archive_inventory_incomplete")
    for row in records:
        local = destination / row["path"]
        if local.is_symlink():
            raise EvidenceError("local_archive_symlink_after_download")
        digest = hashlib.sha256()
        with local.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                await asyncio.sleep(0)
        if digest.hexdigest() != row["sha256"]:
            raise EvidenceError("local_archive_changed_after_remote_verification")
    details = {
        "status": "retrieval_complete",
        "recorded_run": public_ref(record),
        "pointer_sha256": checksum,
        "limits": asdict(limits),
        "remote_terminal_status": status["status"],
        "remote_terminal_record": terminal_path,
        "files": len(records),
        "bytes": sum(row["size"] for row in records),
        "destination": str(destination.resolve()),
        "resumed": resume_from is not None,
        "reused_complete_files": reused_files,
        "checkpoint_reused_files": checkpoint_reused_files,
        "verification_scope": (
            "prior remote-content SHA with fresh unchanged terminal/full inventory "
            "and local rehash for checkpoint reuse; other files compared to fresh remote bytes"
        ),
        "written_bytes_this_attempt": appended_bytes,
        "remote_stream_bytes_verified": remote_verified_bytes,
    }
    write_json(
        metadata,
        {
            **details,
            "status": "retrieval_verified_pending_completion_marker",
            "completion_marker": str(destination / "download-manifest.json"),
        },
    )
    # Atomic completion marker: a failed write never leaves a parseable marker.
    temporary = destination.with_name(destination.name + "-manifest.partial")
    write_json(temporary, records)
    marker = destination / "download-manifest.json"
    # Publishing is the final fallible action. Keep the sidecar manifest rather
    # than allowing a later cleanup failure to turn a complete archive into an
    # operation that failed after publishing its completion marker.
    os.link(temporary, marker)
    return details


def retrieve(
    pointer: Path = POINTER,
    output_root: Path | None = None,
    limits: Limits = DEFAULT_LIMITS,
    *,
    sdk: Any = None,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    limits.validate()
    record, checksum = load_pointer(pointer)
    state: dict[str, Any] = {}
    try:
        sdk = sdk if sdk is not None else load_sdk(record)
        return run_with_deadline(
            retrieve_async(
                record,
                checksum,
                output_root or pointer.parent / "modal-evidence-raw",
                sdk,
                limits,
                state,
                resume_from,
            ),
            limits.seconds,
        )
    except BaseException as error:
        if "destination" in state:
            details = {
                "status": "retrieval_failed",
                "error": error_record(error),
                "recorded_run": public_ref(record),
                "pointer_sha256": checksum,
                "partial_destination": state["destination"],
            }
            failure = Path(state["destination"]).with_name(
                Path(state["destination"]).name
                + ("-resume-" + uuid.uuid4().hex[:12] if state.get("resuming") else "")
                + "-retrieval-error.json"
            )
            retain_error(error, lambda: write_json(failure, details))
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--observe", action="store_true")
    mode.add_argument("--retrieve", action="store_true")
    parser.add_argument("--pointer", type=Path, default=POINTER)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="explicit incomplete archive; prior verified checkpoints or remote byte comparison",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_LIMITS.workers)
    parser.add_argument("--seconds", type=float, default=DEFAULT_LIMITS.seconds)
    parser.add_argument("--max-files", type=int, default=DEFAULT_LIMITS.max_files)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_LIMITS.max_bytes)
    parser.add_argument("--max-file-bytes", type=int, default=DEFAULT_LIMITS.max_file_bytes)
    parser.add_argument("--max-json-bytes", type=int, default=DEFAULT_LIMITS.max_json_bytes)
    args = parser.parse_args(argv)
    limits = Limits(
        args.workers,
        args.seconds,
        args.max_files,
        args.max_bytes,
        args.max_file_bytes,
        args.max_json_bytes,
    )
    try:
        if args.resume_from is not None and not args.retrieve:
            raise EvidenceError("resume_requires_retrieve_mode")
        if args.observe:
            result = observe(args.pointer, args.output_root, limits)
        elif args.retrieve:
            result = retrieve(args.pointer, args.output_root, limits, resume_from=args.resume_from)
        else:
            result = preflight(args.pointer, limits)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except Exception as error:
        print(json.dumps({"status": "evidence_operation_failed", "error": error_record(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
