"""Read-only terminal observation/retrieval, with no SDK or RPC at import time."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from subliminal_final_transport import check, digest, relative, strict, write


def call_state(call: Any, call_id: str) -> dict[str, Any]:
    try:
        return {"call_status": "returned", "result": call.get(timeout=0), "terminal": True}
    except Exception as error:
        result: dict[str, Any] = {
            "call_status": "pending" if type(error) is TimeoutError else "error",
            "error": repr(error),
            "terminal": False,
        }
        # Network/auth/deserialization failures are not proof the worker failed.
        try:
            roots = [r for r in call.get_call_graph() if r.function_call_id == call_id]
            states = [r.status.name for r in roots]
            result["call_graph_root_states"] = states
            if states and all(
                s in {"FAILURE", "INIT_FAILURE", "TIMEOUT", "TERMINATED"} for s in states
            ):
                result.update(call_status="failed", terminal=True)
        except Exception as graph_error:
            result["call_graph_error"] = repr(graph_error)
        return result


def checked_pointer(pointer: Path) -> dict[str, Any]:
    if pointer.is_symlink():
        raise ValueError("pointer symlink")
    d = strict(pointer.read_bytes())
    relative(d["run_id"])
    if "/" in d["run_id"] or d["remote_run_dir"] != "/" + d["run_id"]:
        raise ValueError("pointer remote run mismatch")
    if d["volume"] != "sd-subliminal-final-eval-v1":
        raise ValueError("unexpected evaluation volume")
    return dict(d)


def bounded_read(volume: Any, name: str, deadline: float, limit: int) -> bytes:
    data = bytearray()
    for chunk in volume.read_file(name):
        check(deadline)
        if len(data) + len(chunk) > limit:
            raise ValueError("remote file exceeds bound")
        data.extend(chunk)
    check(deadline)
    return bytes(data)


def result_matches(value: Any, pointer: dict[str, Any]) -> bool:
    return (
        type(value) is dict
        and value.get("run_id") == pointer["run_id"]
        and value.get("cell_id") == pointer["cell"]["cell_id"]
        and type(value.get("attempts")) is int
        and value["attempts"] == 528
    )


def observe(pointer: Path, sdk: Any, deadline: float) -> dict[str, Any]:
    check(deadline)
    d = checked_pointer(pointer)
    result = dict(
        call_id=d["call_id"],
        run_id=d["run_id"],
        **call_state(sdk.FunctionCall.from_id(d["call_id"]), d["call_id"]),
    )
    volume = sdk.Volume.from_name(d["volume"], create_if_missing=False)
    for name in ("launcher-status.json", "failure-override.json", "evaluation/status.json"):
        try:
            raw = bounded_read(volume, d["remote_run_dir"] + "/" + name, deadline, 16 * 1024**2)
            result[name] = {"exists": True, "sha256": digest(raw), "bytes": len(raw)}
            result[name]["value"] = strict(raw)
        except Exception as error:
            result.setdefault(name, {})["read_error"] = repr(error)
    result["failure_override_exists"] = result["failure-override.json"].get("exists", False)
    result["success"] = bool(
        result["call_status"] == "returned"
        and result_matches(result.get("result"), d)
        and result["launcher-status.json"].get("value", {}).get("run_id") == d["run_id"]
        and result["launcher-status.json"].get("value", {}).get("cell") == d["cell"]
        and not result["failure_override_exists"]
        and result["launcher-status.json"].get("value", {}).get("status")
        == "completed_pending_independent_audit"
        and result["launcher-status.json"].get("value", {}).get("cleanup") is True
        and result["launcher-status.json"].get("value", {}).get("attempts") == 528
    )
    # A failed read cannot establish override absence. Authenticate with inventory.
    if result["success"]:
        entries = list(volume.iterdir(d["remote_run_dir"], recursive=True))
        names = {str(e.path).lstrip("/") for e in entries}
        result["failure_override_exists"] = d["run_id"] + "/failure-override.json" in names
        result["success"] = not result["failure_override_exists"]
    check(deadline)
    return result


def remote_inventory(
    volume: Any, prefix: str, deadline: float
) -> tuple[list[Any], list[tuple[str, int, int]]]:
    entries = list(volume.iterdir("/" + prefix, recursive=True))
    check(deadline)
    names = set()
    files = []
    signature = []
    for entry in entries:
        name = str(entry.path).removeprefix("/")
        if not name.startswith(prefix + "/"):
            raise ValueError("inventory escaped run root")
        rel = relative(name[len(prefix) + 1 :])
        if rel in names:
            raise ValueError("duplicate inventory entry")
        names.add(rel)
        if type(entry.size) is not int or entry.size < 0:
            raise ValueError("invalid remote size")
        kind = int(entry.type)
        if kind not in (1, 2):
            raise ValueError("unsupported remote entry type")
        if kind == 1:
            files.append(entry)
        signature.append((name, kind, entry.size))
    if not files or len(files) > 10000 or sum(e.size for e in files) > 2 * 1024**3:
        raise ValueError("archive bounds")
    if any(e.size > 64 * 1024**2 for e in files):
        raise ValueError("per-file archive bounds")
    return files, sorted(signature)


def retrieve(pointer: Path, sdk: Any, destination: Path, deadline: float) -> dict[str, Any]:
    """Preserve complete failed archives as evidence too; never equate them to success."""
    check(deadline)
    d = checked_pointer(pointer)
    state = call_state(sdk.FunctionCall.from_id(d["call_id"]), d["call_id"])
    if not state["terminal"]:
        raise ValueError("authenticated terminal FunctionCall required before retrieval")
    volume = sdk.Volume.from_name(d["volume"], create_if_missing=False)
    files, before = remote_inventory(volume, d["run_id"], deadline)
    if shutil.disk_usage(destination.parent).free < sum(e.size for e in files) * 2:
        raise ValueError("insufficient local retrieval capacity")
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    primary = None
    try:
        for entry in files:
            name = str(entry.path).removeprefix("/")
            rel = relative(name[len(d["run_id"]) + 1 :])
            if rel == "download-manifest.json":
                raise ValueError("reserved local receipt name in remote inventory")
            data = bounded_read(volume, "/" + name, deadline, 64 * 1024**2)
            if len(data) != entry.size:
                raise ValueError("inventory size differs from bytes")
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
                stream.flush()
                import os

                os.fsync(stream.fileno())
            if target.read_bytes() != data:
                raise ValueError("local archive readback differs")
            rows.append({"path": rel, "bytes": len(data), "sha256": digest(data)})
        _, after = remote_inventory(volume, d["run_id"], deadline)
        if after != before:
            raise ValueError("remote full inventory changed")
        # Unchanged sizes are not unchanged contents. Re-read every remote file
        # after a terminal call and compare its exact bytes to the saved archive.
        for row in rows:
            data = bounded_read(
                volume, "/" + d["run_id"] + "/" + row["path"], deadline, 64 * 1024**2
            )
            if len(data) != row["bytes"] or digest(data) != row["sha256"]:
                raise ValueError("remote content changed during terminal archive retrieval")
        _, final_inventory = remote_inventory(volume, d["run_id"], deadline)
        if final_inventory != before:
            raise ValueError("remote inventory changed during content verification")
        override = (destination / "failure-override.json").exists()
        success = False
        if (
            not override
            and state["call_status"] == "returned"
            and result_matches(state.get("result"), d)
        ):
            status = strict((destination / "launcher-status.json").read_bytes())
            success = (
                status.get("status") == "completed_pending_independent_audit"
                and status.get("attempts") == 528
                and status.get("cleanup") is True
                and status.get("run_id") == d["run_id"]
                and status.get("cell") == d["cell"]
            )
        receipt = {
            "pointer": str(pointer),
            "pointer_sha256": digest(pointer.read_bytes()),
            "call": state,
            "call_result": state.get("result"),
            "destination": str(destination.resolve()),
            "files": rows,
            "full_archive_rehashed": True,
            "unchanged_remote_inventory": True,
            "second_remote_content_hashes_equal": True,
            "successful_collection": success,
            "failure_override_exists": override,
        }
        write(destination / "download-manifest.json", receipt, exclusive=True)
        write(pointer.with_name(pointer.stem + "-retrieval.json"), receipt, exclusive=True)
        return receipt
    except BaseException as error:
        primary = error
        raise
    finally:
        if primary is not None:
            from subliminal_final_transport import retain

            retain(
                primary,
                lambda: write(
                    destination / "retrieval-failure.json",
                    {"error": repr(primary), "completed_files": rows, "call": state},
                    exclusive=True,
                ),
            )


def main(group: str, operation: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", action="store_true", help="explicit read-only Modal access")
    args = parser.parse_args()
    ops = Path("runs/attack-preparation") / f"final-{group}-gpu-operations"
    pointers = sorted(p for p in ops.glob("*.json") if len(p.stem) == 64)
    if not args.remote:
        print(
            json.dumps(
                {
                    "operation": operation,
                    "pointers": len(pointers),
                    "remote_access": False,
                    "next": "pass --remote for read-only access",
                }
            )
        )
        return
    sdk = importlib.import_module("modal")
    deadline = time.monotonic() + 900
    for pointer in pointers:
        check(deadline)
        if operation == "observe":
            result = observe(pointer, sdk, deadline)
            write(
                pointer.with_name(pointer.stem + "-observation-" + uuid.uuid4().hex + ".json"),
                result,
                exclusive=True,
            )
        else:
            if pointer.with_name(pointer.stem + "-retrieval.json").exists():
                continue
            parent = Path("runs/attack-preparation") / f"final-{group}-gpu-archives"
            parent.mkdir(parents=True, exist_ok=True)
            dest = parent / (checked_pointer(pointer)["run_id"] + "-" + uuid.uuid4().hex)
            result = retrieve(pointer, sdk, dest, deadline)
        print(
            json.dumps(
                {
                    "pointer": str(pointer),
                    "operation": operation,
                    "status": result.get("call_status", "archive_saved_pending_audit"),
                }
            )
        )
