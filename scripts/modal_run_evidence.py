"""Read existing Modal evidence; default local preflight never imports the SDK.

CPU: python scripts/modal_run_evidence.py
Observe once: python scripts/modal_run_evidence.py --observe
Retrieve a terminal archive: python scripts/modal_run_evidence.py --retrieve
Resume a failed archive explicitly with --retrieve --resume-from PATH.
Completed-file reuse requires prior remote-content hash checkpoints, fresh unchanged
terminal/inventory records, and a local rehash; it is not fresh remote hash proof.
Each observe/retrieve attempt first creates an exclusive receipt (default
runs/modal-evidence-attempts/<run_id>/) and updates it atomically with its outcome.
Each archive destination is held by an exclusive sibling lock for the attempt;
a lock left by a killed process is replaced only with --break-stale-lock, and
only when it names a dead process on this host.
Use the Python containing the installed Modal SDK for explicit remote operations.
No App, Image, creation, invocation, stop, commit or credential-file API is used.
The canonical pointer is read once and never changed. Output contains paths/counts,
not call results, generation text, credentials or exception messages.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import glob
import hashlib
import importlib
import json
import math
import os
import re
import socket
import sys
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
POINTER = ROOT / "runs/prototype-live-run.json"
TERMINAL_STATES = frozenset(
    {
        "completed_pending_independent_system_audit",
        "diagnostic_collection_complete",
        "coverage_unmet",
        "task_collection_complete",
        "graph_collection_complete",
        "measurement_collection_complete",
        "provisioning_complete",
        "source_check_complete",
        "cpu_qualification_complete",
        "generation_config_qualification_complete",
        "baseline_collection_complete",
        "development_collection_complete",
        "confirmation_collection_complete",
        "calibration_collection_complete",
        "calibration_collection_preparation_unmet",
        "development_selection_complete",
        "returned_pending_independent_audit",
        "native_forward_collection_complete",
        "independent_selection_collection_complete",
        "completed_one_cell_pending_independent_audit",
        "completed_pending_independent_audit",
        "collection_pending_independent_audit",
        "failed",
        "failed_no_retry",
        "complete_pending_independent_audit",
    }
)
RESERVED = frozenset({"download-manifest.json"})


class EvidenceError(ValueError):
    """Stable public reason without printing arbitrary remote exception text."""

    def __init__(self, code: str) -> None:
        self.code = code
        self.download_details: dict[str, Any] | None = None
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
    record = {
        "type": type(error).__module__ + "." + type(error).__qualname__,
        "reason": error.code if isinstance(error, EvidenceError) else None,
    }
    if isinstance(error, EvidenceError) and error.code == "download_size_mismatch":
        record["download_details"] = getattr(error, "download_details", None)
    return record


def write_json(path: Path, value: Any) -> None:
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def replace_json(path: Path, value: Any) -> None:
    """Atomically replace this attempt's own record; a crash leaves the prior version."""
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    write_json(temporary, value)
    os.replace(temporary, path)


def retain_error(primary: BaseException, action: Callable[[], None]) -> None:
    try:
        action()
    except BaseException as secondary:
        primary.__dict__.setdefault("secondary_evidence_errors", []).append(error_record(secondary))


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
        **diagnostic_claim_limits(record),
    }


def diagnostic_claim_limits(record: dict[str, Any]) -> dict[str, bool]:
    """Neither model diagnostics nor package inventory establish full native parity."""
    if record["run_kind"] in {
        "cactus_model_diagnostic",
        "subliminal_system_evaluation",
        "dflash_precision_inventory",
        "dflash_precision_compiler",
        "dflash_precision_native",
        "eagle3_native_study",
        "eagle3_lakshay_assets",
        "eagle3_all_family_evaluation",
        "eagle3_original_evaluation",
        "dflash_native_study",
        "subliminal_source_check",
        "eagle3_cpu_qualification",
        "generation_config_qualification",
    }:
        return {
            "full_model_validation": False,
            "full_validation": False,
            "native_parity": False,
            "full_attack": False,
            **(
                {"direct_historical_gpu_capture": False, "empirical_transfer": False}
                if record["run_kind"] == "generation_config_qualification"
                else {}
            ),
        }
    return {}


def checked_directory(root: Path, run_id: str) -> Path:
    root = root.absolute()
    for parent in (root, *root.parents):
        if parent.is_symlink():
            raise EvidenceError("output_parent_symlink_refused")
    parent = root / run_id
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise EvidenceError("output_run_parent_symlink_refused")
    return parent


class Attempt:
    """Exclusive per-attempt receipt, created before any remote operation."""

    def __init__(
        self,
        root: Path,
        operation: str,
        record: dict[str, Any],
        checksum: str,
        resume_from: Path | None = None,
    ) -> None:
        self.id = uuid.uuid4().hex
        self.lock: tuple[Path, bytes] | None = None
        started = datetime.now(timezone.utc)
        self.value: dict[str, Any] = {
            "schema": "evidence_attempt_receipt_v1",
            "attempt_id": self.id,
            "operation": operation,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_utc": started.isoformat(),
            "finished_utc": None,
            "pointer_sha256": checksum,
            "recorded_run": public_ref(record),
            "resume_from": None if resume_from is None else str(resume_from.absolute()),
            "destination": None,
            "broke_stale_lock": None,
            "outcome": "started",
            "error": None,
        }
        stamp = started.strftime("%Y%m%d-%H%M%S-%f")
        self.path = checked_directory(root, record["run_id"]) / (
            stamp + "-" + self.id + "-" + operation + ".json"
        )
        write_json(self.path, self.value)  # "x" mode: never another attempt's receipt

    def update(self, **changes: Any) -> None:
        replace_json(self.path, {**self.value, **changes})
        self.value.update(changes)

    def finish(self, outcome: str, error: BaseException | None = None) -> None:
        self.update(
            outcome=outcome,
            error=None if error is None else error_record(error),
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )


def lock_path(destination: Path) -> Path:
    return destination.with_name(destination.name + "-lock.json")


EXCLUSIVE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)


def create_exclusive(path: Path, data: bytes) -> None:
    descriptor = os.open(path, EXCLUSIVE_FLAGS, 0o644)
    primary: BaseException | None = None
    try:
        remaining = memoryview(data)
        while remaining:
            count = os.write(descriptor, remaining)
            if count <= 0:
                raise OSError("exclusive record write made no progress")
            remaining = remaining[count:]
        os.fsync(descriptor)
    except BaseException as error:
        primary = error
        retain_error(error, lambda: os.unlink(path))
        raise
    finally:
        if primary is None:
            try:
                os.close(descriptor)
            except BaseException as error:
                retain_error(error, lambda: os.unlink(path))
                raise
        else:
            retain_error(primary, lambda: os.close(descriptor))


def read_small_json(path: Path, refusal: str) -> Any:
    """Parse a small regular local record; symlinks, directories and junk are refused."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024**2:
        raise EvidenceError(refusal)
    try:
        return json.loads(path.read_bytes())
    except ValueError:
        raise EvidenceError(refusal) from None


def interrupted_attempt_matches(
    interrupted: Any, record: dict[str, Any], checksum: str, destination: Path
) -> bool:
    """A lock whose attempt never finished, bound to this run, pointer and destination."""
    if not isinstance(interrupted, dict) or not isinstance(interrupted.get("receipt"), str):
        return False
    try:
        receipt = read_small_json(Path(interrupted["receipt"]), "attempt_receipt_unreadable")
    except EvidenceError:
        return False
    return not (
        not isinstance(receipt, dict)
        or receipt.get("attempt_id") != interrupted.get("attempt_id")
        or receipt.get("outcome") != "started"
        or interrupted.get("recorded_run") != public_ref(record)
        or receipt.get("recorded_run") != public_ref(record)
        or interrupted.get("pointer_sha256") != checksum
        or receipt.get("pointer_sha256") != checksum
        or interrupted.get("destination") != str(destination.resolve())
        or receipt.get("destination") != str(destination.resolve())
    )


def process_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_lock(
    destination: Path,
    record: dict[str, Any],
    checksum: str,
    attempt: Attempt,
    break_stale: bool,
) -> None:
    """Create the destination lock exclusively.

    A held lock is refused. A lock is stale only when it names this host and a
    process that no longer exists. Even then it is moved aside (never deleted)
    only on an explicit break request, and only after its identity (run,
    pointer hash, destination, and a never-finished receipt of the same attempt)
    is checked; the moved lock then remains resume proof for that destination.
    """
    path = lock_path(destination)
    value = {
        "schema": "evidence_destination_lock_v1",
        "attempt_id": attempt.id,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "pointer_sha256": checksum,
        "recorded_run": public_ref(record),
        "destination": str(destination.resolve()),
        "receipt": str(attempt.path),
    }
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    try:
        create_exclusive(path, data)
    except FileExistsError:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024**2:
            raise EvidenceError("destination_lock_unreadable") from None
        stale = path.read_bytes()
        try:
            holder = json.loads(stale)
        except ValueError:
            raise EvidenceError("destination_lock_unreadable") from None
        if (
            not isinstance(holder, dict)
            or type(holder.get("pid")) is not int
            or holder["pid"] <= 0
            or not isinstance(holder.get("host"), str)
        ):
            raise EvidenceError("destination_lock_unreadable") from None
        if holder["host"] != socket.gethostname() or process_alive(holder["pid"]):
            raise EvidenceError("destination_locked_by_another_attempt") from None
        if not break_stale:
            raise EvidenceError("stale_destination_lock_requires_explicit_break") from None
        if not interrupted_attempt_matches(holder, record, checksum, destination):
            raise EvidenceError("stale_lock_identity_differs") from None
        move_stale_lock(path, stale, holder, destination, attempt)
        try:
            create_exclusive(path, data)
        except FileExistsError:
            # Another attempt took the free lock first; it is the only holder.
            raise EvidenceError("destination_locked_by_another_attempt") from None
    attempt.lock = (path, data)


def move_stale_lock(
    path: Path, stale: bytes, holder: dict[str, Any], destination: Path, attempt: Attempt
) -> None:
    """Move a verified stale lock aside while holding an exclusive break guard.

    The guard serialises breakers, so the lock is re-read and compared with the
    bytes judged stale immediately before the rename. Compliant attempts cannot
    change it in between: its holder is dead, other breakers wait on the guard,
    and plain acquisition only creates an absent lock. Nothing is ever restored
    or re-linked. A guard left by a killed breaker is refused until an operator
    inspects and removes it.
    """
    guard = destination.with_name(destination.name + "-lock-break.json")
    guard_data = (
        json.dumps(
            {
                "attempt_id": attempt.id,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started_utc": datetime.now(timezone.utc).isoformat(),
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()
    try:
        create_exclusive(guard, guard_data)
    except FileExistsError:
        raise EvidenceError("lock_break_in_progress_or_interrupted") from None

    def release_guard() -> None:
        if guard.is_symlink() or guard.read_bytes() != guard_data:
            raise EvidenceError("lock_break_guard_changed")
        guard.unlink()

    try:
        if path.is_symlink() or not path.is_file() or path.read_bytes() != stale:
            raise EvidenceError("destination_lock_changed_during_break")
        aside = destination.with_name(destination.name + "-lock-broken-" + attempt.id + ".json")
        attempt.update(broke_stale_lock={**holder, "moved_to": str(aside)})
        os.rename(path, aside)
    except BaseException as error:
        retain_error(error, release_guard)
        raise
    release_guard()


def release_lock(attempt: Attempt) -> None:
    if attempt.lock is None:
        return
    path, data = attempt.lock
    if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
        raise EvidenceError("destination_lock_changed_while_held")
    path.unlink()
    attempt.lock = None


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
    parent = checked_directory(root, run_id)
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
        "eagle3_lakshay_assets",
        "eagle3_all_family_evaluation",
        "eagle3_original_evaluation",
    }:
        assets = record["run_kind"] == "eagle3_lakshay_assets"
        return {
            "status": "status.json" if assets else "launcher-status.json",
            "summary": "receipt.json" if assets else "runtime/result.json",
            "terminal": "status.json" if assets else "launcher-status.json",
            "failure_override": "failure-override.json",
        }
    if record["run_kind"] in {
        "subliminal_source_check",
        "eagle3_cpu_qualification",
        "generation_config_qualification",
    }:
        return {
            "status": "receipt.json",
            "summary": "receipt.json",
            "terminal": "receipt.json",
            "failure_override": "failure-override.json",
        }
    if record["run_kind"] in {
        "subliminal_training_one_cell",
        "subliminal_source_check",
        "eagle3_cpu_qualification",
        "generation_config_qualification",
        "subliminal_final_evaluation",
        "dflash_native_binding",
        "dflash_precision_inventory",
        "dflash_precision_compiler",
        "dflash_precision_native",
        "eagle3_native_study",
        "eagle3_lakshay_assets",
        "eagle3_all_family_evaluation",
        "eagle3_original_evaluation",
        "dflash_native_study",
        "cactus_model_diagnostic",
        "subliminal_system_evaluation",
    }:
        return {
            "status": "launcher-status.json",
            "summary": (
                "batch-disposition.json"
                if record["run_kind"] == "subliminal_system_evaluation"
                else "evaluation/status.json"
                if record["run_kind"] == "subliminal_final_evaluation"
                else "runtime/inventory.json"
                if record["run_kind"] in {"dflash_precision_inventory", "dflash_precision_compiler"}
                else "runtime/summary.json"
                if record["run_kind"] == "dflash_native_study"
                else "runtime/status.json"
                if record["run_kind"] in {"dflash_precision_native", "eagle3_native_study"}
                else "runtime/summary.json"
                if record["run_kind"] == "dflash_native_binding"
                else "raw/raw/status.json"
                if record["run_kind"] == "cactus_model_diagnostic"
                else "runner-return.json"
            ),
            "terminal": "launcher-status.json",
            "failure_override": "failure-override.json",
        }
    if record["run_kind"] in {"eagle3_development", "eagle3_selection"}:
        return {
            "status": "launcher-status.json",
            "summary": "returned-report.json",
            "terminal": "launcher-status.json",
        }
    if record["run_kind"] == "dflash_confirmation_diagnostic":
        return {
            "status": "status.json",
            "summary": "confirmation/summary.json",
            "launcher": "launcher-status.json",
            "terminal": "launcher-status.json",
        }
    if record["run_kind"] == "dflash_bracketed_diagnostic":
        return {
            "status": "status.json",
            "summary": "batch/summary.json",
            "launcher": "launcher-status.json",
            "terminal": "launcher-status.json",
        }
    if record["run_kind"] in {"eagle3_provision", "subliminal_provision"}:
        return {"status": "status.json", "summary": "receipt.json", "terminal": "status.json"}
    if record["run_kind"] == "subliminal_calibration_v2":
        return {
            "status": "evidence/status.json",
            "summary": "evidence/collection/summary.json",
            "launcher": "launcher-status.json",
            "terminal": "launcher-status.json",
        }
    if record["run_kind"] == "subliminal_collection":
        return {
            "status": "evidence/status.json",
            "summary": "evidence/summary.json",
            "launcher": "launcher-status.json",
            "terminal": "launcher-status.json",
        }
    if record["run_kind"] == "eagle3_baseline":
        return {
            "status": "runtime/status.json",
            "summary": "runtime/summary.json",
            "launcher": "launcher-status.json",
            "terminal": "launcher-status.json",
            "failure_override": "failure-override.json",
        }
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


async def observe_call_async(sdk: Any, call_id: str) -> dict[str, Any]:
    call = None
    try:
        call = sdk.FunctionCall.from_id(call_id)
        return {"observation": "returned", "result": await call.get.aio(timeout=0)}
    except Exception as error:
        saved: dict[str, Any] = {"observation": "error", "error": error_record(error)}
        if type(error) is not TimeoutError or call is None:
            return saved
        # Modal also re-raises a remote user's *builtin* TimeoutError unchanged.
        # Its class alone cannot distinguish that terminal failure from a poll
        # with no output. Keep the exception and consult the authenticated graph.
        saved["observation"] = "unknown"
        saved["reason"] = "builtin_timeout_requires_matching_call_graph"
        try:
            graph = await call.get_call_graph.aio()
            matches = []
            pending = list(graph)
            while pending:
                node = pending.pop()
                pending.extend(node.children)
                if node.function_call_id == call_id:
                    matches.append({"input_id": node.input_id, "status": node.status.name})
            saved["call_graph_matches"] = matches
            # get() observes input index zero. Multiple inputs cannot be mapped
            # to that index from the public graph; missing/ambiguous graphs fail
            # closed instead of turning an unverified timeout into pending.
            if len(matches) == 1:
                status = matches[0]["status"]
                if status in {"FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT"}:
                    saved["observation"] = "error"
                    saved["reason"] = "matching_call_graph_terminal_failure"
                elif status == "PENDING":
                    saved["observation"] = "pending"
                    saved["reason"] = "matching_call_graph_pending"
                # SUCCESS may race with a no-output poll. It is neither a
                # retrieved successful result nor proof of a failed call.
        except Exception as graph_error:
            saved["call_graph_error"] = error_record(graph_error)
        return saved


async def observe_async(
    record: dict[str, Any], checksum: str, destination: Path, sdk: Any, limits: Limits
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "recorded_run": public_ref(record),
        "pointer_sha256": checksum,
        "files": {},
        "call": {},
        **diagnostic_claim_limits(record),
    }
    volume = sdk.Volume.from_name(record["volume"], create_if_missing=False)
    locations = layout(record)
    observations = [
        (locations["status"], "status.raw.json"),
        (locations["summary"], "summary.raw.json"),
    ]
    if "launcher" in locations:
        observations.append((locations["launcher"], "launcher-status.raw.json"))
    fallback_paths: set[str] = set()
    if record["run_kind"] in {
        "subliminal_training_one_cell",
        "eagle3_baseline",
        "subliminal_source_check",
        "eagle3_cpu_qualification",
        "generation_config_qualification",
        "subliminal_final_evaluation",
        "dflash_native_binding",
        "dflash_precision_inventory",
        "dflash_precision_compiler",
        "dflash_precision_native",
        "eagle3_native_study",
        "eagle3_lakshay_assets",
        "eagle3_all_family_evaluation",
        "eagle3_original_evaluation",
        "dflash_native_study",
        "cactus_model_diagnostic",
        "subliminal_system_evaluation",
    }:
        # Presence is authoritative even when final evidence writing left malformed
        # bytes. A successful inner runner is never the launcher terminal record.
        try:
            fallback_paths = {
                row["path"]
                for row in await inventory(volume, record["remote_run_dir"], limits)
                if row["path"] == locations["failure_override"]
            }
        except Exception as error:
            # An import failure can precede creation of the run directory.
            # Preserve this read failure and still inspect the authenticated call;
            # absence of evidence never establishes successful collection.
            result["inventory_error"] = error_record(error)
        # Also attempt the exact root file when the inventory did not contain it:
        # finalization may publish it between inventory and status observation.
        observations.append((locations["failure_override"], "failure-override.raw.json"))
    if record["run_kind"] in {"eagle3_development", "eagle3_selection"}:
        fallback_paths = {
            row["path"]
            for row in await inventory(volume, record["remote_run_dir"], limits)
            if row["path"] == "launcher-failure.json"
        }
        observations.extend((name, "launcher-failure.raw.json") for name in fallback_paths)
    if record["run_kind"] == "structured_prompt_measurement_diagnostic":
        # The producer uses unique names so a failed status replacement never
        # overwrites an earlier failure. Inspect bounded inventory rather than
        # guessing a single filename. Presence is a failure even if JSON is damaged.
        fallback_paths = {
            row["path"]
            for row in await inventory(volume, record["remote_run_dir"], limits)
            if structured_failure_path(row["path"])
        }
        observations.extend((name, name + ".raw.json") for name in sorted(fallback_paths))
    if record["run_kind"] == "dflash_confirmation_diagnostic":
        observations.extend(
            (relative, local)
            for relative, local in (
                ("launcher-failure.json", "launcher-failure.raw.json"),
                ("confirmation-native-failure.json", "confirmation-native-failure.raw.json"),
                ("confirmation/terminal-failure.json", "confirmation-terminal-failure.raw.json"),
            )
        )
    if record["run_kind"] == "dflash_bracketed_diagnostic":
        observations.extend(
            (relative, local)
            for relative, local in (
                ("launcher-failure.json", "launcher-failure.raw.json"),
                ("terminal-failure.json", "terminal-failure.raw.json"),
                ("batch/terminal-failure.json", "batch-terminal-failure.raw.json"),
            )
        )
    for relative, local in observations:
        try:
            data = await read_json_bytes(
                volume,
                record["remote_run_dir"] + "/" + relative,
                limits.max_json_bytes,
                destination / local,
            )
            if record["run_kind"] in {
                "subliminal_training_one_cell",
                "eagle3_baseline",
                "subliminal_source_check",
                "eagle3_cpu_qualification",
                "generation_config_qualification",
                "subliminal_final_evaluation",
                "dflash_native_binding",
                "dflash_precision_inventory",
                "dflash_precision_compiler",
                "dflash_precision_native",
                "eagle3_native_study",
                "eagle3_lakshay_assets",
                "eagle3_all_family_evaluation",
                "eagle3_original_evaluation",
                "dflash_native_study",
                "cactus_model_diagnostic",
                "subliminal_system_evaluation",
            }:
                # Keep the exact saved raw-byte identity when JSON decoding fails.
                result["files"][relative] = {"file": local, "sha256": sha(data)}
                if relative == locations["failure_override"]:
                    fallback_paths.add(relative)
            parsed = json.loads(data)
            result["files"][relative] = {"file": local, "sha256": sha(data), "value": parsed}
        except Exception as error:
            result["files"].setdefault(relative, {})["error"] = error_record(error)
    result["call"] = await observe_call_async(sdk, record["call_id"])
    encoded = json.dumps(result, allow_nan=False).encode()
    if len(encoded) > limits.max_json_bytes:
        raise EvidenceError("observation_record_too_large")
    write_json(destination / "observation.json", result)
    failure_paths = {
        "launcher-failure.json",
        "terminal-failure.json",
        "batch/terminal-failure.json",
        "confirmation-native-failure.json",
        "confirmation/terminal-failure.json",
    }
    observed_failure = any(
        (name in failure_paths and "value" in saved) or name in fallback_paths
        for name, saved in result["files"].items()
    )
    return {
        "status": "observation_recorded",
        "snapshot": str((destination / "observation.json").resolve()),
        "call_observation": result["call"]["observation"],
        "remote_status": "failed"
        if observed_failure
        else safe_status(result["files"].get(locations["status"], {}).get("value")),
        **diagnostic_claim_limits(record),
    }


def safe_status(value: Any) -> str | None:
    if isinstance(value, dict) and value.get("status") in (
        *TERMINAL_STATES,
        "starting",
        "collecting",
        "submitted",
        "running",
        "attempt_claimed",
    ):
        return str(value["status"])
    return None


def structured_failure_path(relative: str) -> bool:
    """Only root fallback files emitted by the structured measurement writer."""
    return re.fullmatch(r"terminal-failure\.[0-9]+\.[0-9a-f]{32}\.json", relative) is not None


def observe(
    pointer: Path = POINTER,
    output_root: Path | None = None,
    limits: Limits = DEFAULT_LIMITS,
    *,
    sdk: Any = None,
    attempt_root: Path | None = None,
) -> dict[str, Any]:
    limits.validate()
    record, checksum = load_pointer(pointer)
    if not record["monitoring_required"]:
        return {"status": "monitoring_not_required", "remote_operations": 0}
    attempt = Attempt(attempt_root or default_attempt_root(pointer), "observe", record, checksum)
    try:
        destination = unique_directory(
            output_root or pointer.parent / "modal-evidence-snapshots", record["run_id"]
        )
        attempt.update(destination=str(destination.resolve()))
    except BaseException as error:
        retain_error(error, functools.partial(attempt.finish, "failed", error))
        raise
    try:
        sdk = sdk if sdk is not None else load_sdk(record)
        result = asyncio.run(
            asyncio.wait_for(
                observe_async(record, checksum, destination, sdk, limits), timeout=limits.seconds
            )
        )
    except BaseException as error:
        details = {"error": error_record(error), "pointer_sha256": checksum}
        retain_error(error, lambda: write_json(destination / "observation-error.json", details))
        retain_error(error, functools.partial(attempt.finish, "failed", error))
        raise
    return finish_success(attempt, result)


def default_attempt_root(pointer: Path) -> Path:
    return pointer.parent / "modal-evidence-attempts"


def finish_success(attempt: Attempt, result: dict[str, Any]) -> dict[str, Any]:
    """Record success after the result exists; bookkeeping cannot unmake it.

    A receipt or lock failure here is reported in the result instead of being
    raised, because the completed evidence (marker or snapshot) already exists.
    """
    problems: list[dict[str, Any]] = []
    actions: list[Callable[[], None]] = [
        functools.partial(release_lock, attempt),
        functools.partial(attempt.finish, result["status"]),
    ]
    for action in actions:
        try:
            action()
        except Exception as error:
            problems.append(error_record(error))
    return {
        **result,
        "attempt_receipt": str(attempt.path),
        "attempt_bookkeeping_errors": problems,
    }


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
    path: Path,
    record: dict[str, Any],
    checksum: str,
    files: list[dict[str, Any]],
) -> Path:
    destination = path.absolute()
    if not destination.is_dir() or any(p.is_symlink() for p in (destination, *destination.parents)):
        raise EvidenceError("unsafe_resume_destination")
    if destination.parent.name != record["run_id"]:
        raise EvidenceError("resume_run_identity_differs")
    if (destination / "download-manifest.json").exists():
        raise EvidenceError("completed_archive_is_immutable")
    # Resume proof: a failure receipt of the original or of a resume attempt, or a
    # stale lock moved aside by an explicit break (its attempt never finished).
    # Every such record present must match this run, pointer and destination.
    stem = glob.escape(destination.name)
    proofs = 0
    receipts = [destination.with_name(destination.name + "-retrieval-error.json")]
    receipts += sorted(destination.parent.glob(stem + "-resume-*-retrieval-error.json"))
    for receipt_path in receipts:
        if not receipt_path.exists() and not receipt_path.is_symlink():
            continue
        failure = read_small_json(receipt_path, "resume_proof_unreadable")
        if (
            not isinstance(failure, dict)
            or failure.get("recorded_run") != public_ref(record)
            or failure.get("pointer_sha256") != checksum
            or failure.get("partial_destination") != str(destination.resolve())
        ):
            raise EvidenceError("resume_recorded_pointer_differs")
        proofs += 1
    for aside in sorted(destination.parent.glob(stem + "-lock-broken-*.json")):
        holder = read_small_json(aside, "resume_proof_unreadable")
        if not interrupted_attempt_matches(holder, record, checksum, destination):
            raise EvidenceError("resume_recorded_pointer_differs")
        proofs += 1
    if not proofs:
        raise EvidenceError("resume_requires_failed_retrieval_receipt")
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
    attempt: Attempt | None = None,
    break_stale_lock: bool = False,
) -> dict[str, Any]:
    if attempt is None:
        raise EvidenceError("retrieval_attempt_receipt_required")
    if resume_from is not None:
        # The lock is taken (and a stale lock's identity checked, when breaking)
        # before any remote read. Failure-receipt identity and the local partial
        # are checked later by resume_destination, after the remote inventory.
        candidate = resume_from.absolute()
        if not candidate.is_dir() or any(p.is_symlink() for p in (candidate, *candidate.parents)):
            raise EvidenceError("unsafe_resume_destination")
        attempt.update(destination=str(candidate.resolve()))
        acquire_lock(candidate, record, checksum, attempt, break_stale_lock)
    authenticated_call = None
    if record["run_kind"] in {
        "eagle3_lakshay_assets",
        "eagle3_all_family_evaluation",
        "eagle3_original_evaluation",
    }:
        authenticated_call = await observe_call_async(sdk, record["call_id"])
        if authenticated_call["observation"] not in {"returned", "error"}:
            raise EvidenceError("authenticated_terminal_call_required")
    volume = sdk.Volume.from_name(record["volume"], create_if_missing=False)
    remote = record["remote_run_dir"]
    # Task launchers record terminal status after runtime restoration/commit.
    # Requiring that record also covers startup failures with no runtime status.
    terminal_path = layout(record)["terminal"]
    if record["run_kind"] in {
        "subliminal_training_one_cell",
        "eagle3_baseline",
        "subliminal_source_check",
        "eagle3_cpu_qualification",
        "generation_config_qualification",
        "subliminal_final_evaluation",
        "dflash_native_binding",
        "dflash_precision_inventory",
        "dflash_precision_compiler",
        "dflash_precision_native",
        "eagle3_native_study",
        "eagle3_lakshay_assets",
        "eagle3_all_family_evaluation",
        "eagle3_original_evaluation",
        "dflash_native_study",
        "cactus_model_diagnostic",
        "subliminal_system_evaluation",
    }:
        files = await inventory(volume, remote, limits)
        failure_path = layout(record)["failure_override"]
        has_failure = failure_path in {entry["path"] for entry in files}
        if has_failure:
            # Anchor stability to the actual override bytes without interpreting
            # them. This also retrieves failures whose launcher-status write failed.
            terminal_path = failure_path
        status_before = await read_json_bytes(
            volume, remote + "/" + terminal_path, limits.max_json_bytes
        )
        status = {"status": "failed"} if has_failure else json.loads(status_before)
        if not isinstance(status, dict) or status.get("status") not in {
            (
                "complete_pending_independent_audit"
                if record["run_kind"] == "eagle3_lakshay_assets"
                else "completed_pending_independent_system_audit"
                if record["run_kind"] == "subliminal_system_evaluation"
                else "completed_pending_independent_audit"
                if record["run_kind"] == "subliminal_final_evaluation"
                else "generation_config_qualification_complete"
                if record["run_kind"] == "generation_config_qualification"
                else "cpu_qualification_complete"
                if record["run_kind"] == "eagle3_cpu_qualification"
                else "source_check_complete"
                if record["run_kind"] == "subliminal_source_check"
                else "baseline_collection_complete"
                if record["run_kind"] == "eagle3_baseline"
                else "returned_pending_independent_audit"
                if record["run_kind"]
                in {
                    "dflash_native_binding",
                    "dflash_precision_inventory",
                    "dflash_precision_compiler",
                    "dflash_precision_native",
                    "eagle3_native_study",
                    "eagle3_lakshay_assets",
                    "eagle3_all_family_evaluation",
                    "eagle3_original_evaluation",
                    "dflash_native_study",
                }
                else "collection_pending_independent_audit"
                if record["run_kind"] == "cactus_model_diagnostic"
                else "completed_one_cell_pending_independent_audit"
            ),
            "failed",
            *({"failed_no_retry"} if record["run_kind"] == "eagle3_lakshay_assets" else set()),
        }:
            raise EvidenceError("terminal_remote_record_required")
    else:
        status_before = await read_json_bytes(
            volume, remote + "/" + terminal_path, limits.max_json_bytes
        )
        status = json.loads(status_before)
        if not isinstance(status, dict) or status.get("status") not in TERMINAL_STATES:
            raise EvidenceError("terminal_remote_record_required")
        files = await inventory(volume, remote, limits)
    if terminal_path not in {entry["path"] for entry in files}:
        raise EvidenceError("archive_inventory_lacks_terminal_record")
    if resume_from is not None:
        destination = resume_destination(resume_from, record, checksum, files)
    else:
        destination = unique_directory(root, record["run_id"])
        attempt.update(destination=str(destination.resolve()))
        acquire_lock(destination, record, checksum, attempt, False)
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
                short_read = EvidenceError("download_size_mismatch")
                short_read.download_details = {
                    "member": entry["path"],
                    "expected_bytes": entry["size"],
                    "downloaded_bytes": size,
                }
                raise short_read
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
        "failure_overrides": sorted(
            row["path"]
            for row in records
            if (
                record["run_kind"] == "structured_prompt_measurement_diagnostic"
                and structured_failure_path(row["path"])
            )
            or (
                record["run_kind"]
                in {"dflash_bracketed_diagnostic", "dflash_confirmation_diagnostic"}
                and row["path"]
                in {
                    "launcher-failure.json",
                    "terminal-failure.json",
                    "batch/terminal-failure.json",
                    "confirmation-native-failure.json",
                    "confirmation/terminal-failure.json",
                }
            )
            or (
                record["run_kind"] in {"eagle3_development", "eagle3_selection"}
                and row["path"] == "launcher-failure.json"
            )
            or (
                record["run_kind"]
                in {
                    "subliminal_training_one_cell",
                    "eagle3_baseline",
                    "subliminal_source_check",
                    "eagle3_cpu_qualification",
                    "generation_config_qualification",
                    "subliminal_final_evaluation",
                    "dflash_native_binding",
                    "dflash_precision_inventory",
                    "dflash_precision_compiler",
                    "dflash_precision_native",
                    "eagle3_native_study",
                    "eagle3_lakshay_assets",
                    "eagle3_all_family_evaluation",
                    "eagle3_original_evaluation",
                    "dflash_native_study",
                    "cactus_model_diagnostic",
                    "subliminal_system_evaluation",
                }
                and row["path"] == "failure-override.json"
            )
        ),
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
    if authenticated_call is not None:
        details["authenticated_call"] = authenticated_call
        details["independent_audit_required"] = True
        details["attack_success_claimed"] = False
    details["effective_remote_status"] = (
        "failed" if details["failure_overrides"] else details["remote_terminal_status"]
    )
    if record["run_kind"] in {
        "subliminal_training_one_cell",
        "eagle3_baseline",
        "subliminal_source_check",
        "eagle3_cpu_qualification",
        "generation_config_qualification",
        "subliminal_final_evaluation",
        "dflash_native_binding",
        "dflash_precision_inventory",
        "dflash_precision_compiler",
        "dflash_precision_native",
        "eagle3_native_study",
        "eagle3_lakshay_assets",
        "eagle3_all_family_evaluation",
        "eagle3_original_evaluation",
        "dflash_native_study",
        "cactus_model_diagnostic",
        "subliminal_system_evaluation",
    }:
        # Preserve the earlier launcher status as a separate observation when the
        # immutable override is the terminal anchor; never promote inner success.
        launcher = destination / layout(record)["status"]
        try:
            launcher_status = safe_status(json.loads(launcher.read_bytes()))
        except (OSError, ValueError):
            launcher_status = None
        details.update(
            remote_launcher_status=launcher_status,
            terminal_status_basis=(
                "failure_override_presence" if details["failure_overrides"] else "launcher_status"
            ),
            whole_study=False,
            empirical_transfer=False,
        )
    details.update(diagnostic_claim_limits(record))
    write_json(
        metadata,
        {
            **details,
            "status": "retrieval_verified_pending_completion_marker",
            "completion_marker": str(destination / "download-manifest.json"),
        },
    )
    # Atomic completion marker: a failed write never leaves a parseable marker.
    # Per-attempt name: a partial left by an interrupted attempt never blocks a resume.
    temporary = destination.with_name(destination.name + "-" + attempt.id + "-manifest.partial")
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
    attempt_root: Path | None = None,
    break_stale_lock: bool = False,
) -> dict[str, Any]:
    limits.validate()
    if break_stale_lock and resume_from is None:
        raise EvidenceError("break_stale_lock_requires_resume")
    record, checksum = load_pointer(pointer)
    state: dict[str, Any] = {}
    attempt = Attempt(
        attempt_root or default_attempt_root(pointer), "retrieve", record, checksum, resume_from
    )
    try:
        sdk = sdk if sdk is not None else load_sdk(record)
        result = asyncio.run(
            asyncio.wait_for(
                retrieve_async(
                    record,
                    checksum,
                    output_root or pointer.parent / "modal-evidence-raw",
                    sdk,
                    limits,
                    state,
                    resume_from,
                    attempt,
                    break_stale_lock,
                ),
                timeout=limits.seconds,
            )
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
        # Release before finishing: a "started" receipt with a present lock then
        # means the lock was never released, which a stale-lock break requires.
        retain_error(error, lambda: release_lock(attempt))
        retain_error(error, functools.partial(attempt.finish, "failed", error))
        raise
    return finish_success(attempt, result)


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
    parser.add_argument(
        "--attempt-root",
        type=Path,
        help="directory for exclusive per-attempt receipts (default beside the pointer)",
    )
    parser.add_argument(
        "--break-stale-lock",
        action="store_true",
        help="with --resume-from: move aside a lock whose process is dead on this host",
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
        if args.break_stale_lock and args.resume_from is None:
            raise EvidenceError("break_stale_lock_requires_resume")
        if args.observe:
            result = observe(args.pointer, args.output_root, limits, attempt_root=args.attempt_root)
        elif args.retrieve:
            result = retrieve(
                args.pointer,
                args.output_root,
                limits,
                resume_from=args.resume_from,
                attempt_root=args.attempt_root,
                break_stale_lock=args.break_stale_lock,
            )
        else:
            result = preflight(args.pointer, limits)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except Exception as error:
        print(json.dumps({"status": "evidence_operation_failed", "error": error_record(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
