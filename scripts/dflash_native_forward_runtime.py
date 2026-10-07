"""Explicit local native child orchestration; no Modal submission or allocation.

Six fixed numerical contexts only. Four previously reviewed alignment patches are
explicit; stochastic constructor/replay/verifier remain original. Full externally
frozen payload inventory is mandatory. Work750/platform900 including I/O/startup.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import dflash_checkpoint_mapping as mapping
import dflash_native_forward_evidence as evidence
import dflash_native_forward_observer as observer
import dflash_native_payload_evidence as payload
import modal_dflash_native_forward_probe as prospective


def helpers() -> Any:
    source = str(prospective.ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    import dflash_bracketed_native_adapter as adapter

    return adapter


def source_files() -> set[str]:
    adapter = helpers()
    return set(adapter.required_sources()) | {
        "scripts/dflash_native_forward_runtime.py",
        "scripts/dflash_native_forward_child.py",
        "scripts/dflash_native_forward_observer.py",
        *prospective.COMPONENTS,
    }


def bound_command(assets: dict[str, Any]) -> list[str]:
    """Serve the exact independently hashed account-local snapshots, offline."""
    command = helpers().prototype.old.base.server_command(speculative=True)
    for role, flag, repository in (
        ("target", "--model-path", "Qwen/Qwen3.8-27B"),
        ("draft", "--speculative-draft-model-path", "incoai/Qwen3.8-27B-DFlash2"),
    ):
        root = Path(assets[role]["root"])
        if not root.is_absolute() or ".." in root.parts or not root.is_relative_to("/models"):
            raise ValueError("account-local frozen model root required")
        index = command.index(flag) + 1
        if command[index] != repository:
            raise ValueError("original model command identity differs")
        command[index] = str(root)
    if not isinstance(command, list) or any(not isinstance(arg, str) for arg in command):
        raise ValueError("native server command must be a list of strings")
    return [str(arg) for arg in command] + [
        "--disable-cuda-graph",
        "--chunked-prefill-size",
        "8192",
    ]


def audit_bound_server(info: dict[str, Any], assets: dict[str, Any]) -> None:
    # First check both actual local paths; retain every existing model revision
    # and runtime check against the corresponding repository identity.
    canonical = dict(info)
    for role, field, repository in (
        ("target", "model_path", "Qwen/Qwen3.8-27B"),
        ("draft", "speculative_draft_model_path", "incoai/Qwen3.8-27B-DFlash2"),
    ):
        if info.get(field) != assets[role]["root"]:
            raise ValueError("native server loaded a different frozen local snapshot")
        canonical[field] = repository
    helpers().prototype.old.audit_server(canonical, speculative=True)


def feasibility(metadata_root: Path) -> dict[str, Any]:
    """Exact pinned header payload arithmetic, not observed memory/runtime feasibility."""
    mapping.receipt(metadata_root)
    counts = {}
    for role in ("target", "draft"):
        total = 0
        shards = list(metadata_root.glob(role + "-*.header.json"))
        for shard in shards:
            header = json.loads(shard.read_bytes())
            total += max(
                z["data_offsets"][1] for name, z in header.items() if name != "__metadata__"
            )
        counts[role] = {"shards": len(shards), "payload_bytes": total, "payload_gib": total / 2**30}
    return {
        "pinned_header_payload": counts,
        "native_parameter_payload_gib": sum(r["payload_gib"] for r in counts.values()),
        "eager_location": "CPU FP32 decoder/context only; no full FP32 target head",
        "eager_draft_upper_bound_gib": counts["draft"]["payload_gib"] * 2,
        "unmeasured_extra_allocations": [
            "native KV/GDN/allocator pools",
            "fused FP32 qkv copies",
            "target/draft loading transients",
            "capture clones and raw CPU tensor copies",
        ],
        "minimum_payload_read_bytes": sum(r["payload_bytes"] for r in counts.values()),
        "runtime_feasibility_verified": False,
        "peak_memory_verified": False,
        "full_payload_inventory_verified": False,
    }


def _owned_member_states(pgid: int) -> tuple[list[int], list[int]]:
    """Classify owned group members as terminated-but-unreaped or executing."""
    zombies: list[int] = []
    live: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            parts = (entry / "stat").read_text().rsplit(") ", 1)[1].split()
        except OSError:
            continue
        if len(parts) < 3:
            continue
        try:
            if int(parts[2]) != pgid:
                continue
        except ValueError:
            continue
        (zombies if parts[0] == "Z" else live).append(int(entry.name))
    return zombies, live


def stop_owned(server: Any, deadline: float) -> None:
    """KILL/restoration safety reserve is bounded by existing900 platform cap.

    A SIGKILLed member cannot execute; its entry may persist as a terminated
    zombie until the container init reaps it. Live members after KILL remain a
    hard failure; zombie-only remnants are provably not executing.
    """
    if server is None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(server.pid, sig)
        except ProcessLookupError:
            return
        try:
            server.wait(timeout=max(0, min(5, deadline + 150 - time.monotonic())))
        except subprocess.TimeoutExpired:
            continue
    end = min(deadline + 150, time.monotonic() + 20)
    while True:
        try:
            os.killpg(server.pid, 0)
        except ProcessLookupError:
            return
        zombies, live = _owned_member_states(server.pid)
        if live and time.monotonic() >= end:
            raise RuntimeError("owned native diagnostic group remains after KILL")
        if zombies and time.monotonic() < end:
            time.sleep(min(0.05, max(0, end - time.monotonic())))
            continue
        if live:
            time.sleep(min(0.05, max(0, end - time.monotonic())))
            continue
        return


def run(
    assets: dict[str, Any], output: Path, *, work_seconds: float = 750, commit: Any = None
) -> dict[str, Any]:
    """Manual local worker entry; caller stages immutable source and assets first."""
    if type(work_seconds) not in (int, float) or not 0 < work_seconds <= 750:
        raise ValueError("positive bounded750 work required")
    started = time.monotonic()
    deadline = started + work_seconds
    output.mkdir(parents=True, exist_ok=False)
    adapter = helpers()
    panel = json.loads((prospective.ROOT / prospective.PANEL).read_bytes())
    prospective.preflight()
    checkpoint = commit or (lambda: None)
    server = log = package = None
    applied: list[tuple[str, str]] = []
    patch_root = output / "alignment-patches"
    completed = []
    primary: BaseException | None = None
    report: dict[str, Any] = {"status": "collecting", "native_parity_ready": False}
    try:
        payload.remaining(deadline)
        adapter.measurement.require_idle_gpu(deadline, output / "idle-before.json")
        receipts = {}
        for role, repository, revision in (
            ("target", "Qwen/Qwen3.8-27B", mapping.TARGET_REVISION),
            ("draft", "incoai/Qwen3.8-27B-DFlash2", mapping.DRAFT_REVISION),
        ):
            asset = assets[role]
            receipts[role] = payload.verify_cached_payloads(
                Path(asset["root"]),
                asset["expected_files"],
                repository=repository,
                revision=revision,
                role=role,
                header_pins=asset["header_pins"],
                output=output / (role + "-payload"),
                deadline=deadline,
            )
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("actual pinned installed native package required")
        package = Path(spec.origin).parent
        adapter.prototype.old.audit_native_sources(package, output / "native-before")
        adapter.prototype.diagnostic.apply_baseline(package, patch_root, applied)
        source = observer.archive_source_package(package, output / "native-source", deadline)
        payload.write(output / "native-source-manifest.json", source)
        config = {
            "panel": panel,
            "package": str(package),
            "pins": {name: row["sha256"] for name, row in source["files"].items()},
            "payload_receipts": receipts,
            "output": str(output / "child"),
            "deadline": deadline,
        }
        raw = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        config_path = output / "child-config.json"
        config_path.write_bytes(raw)
        config_sha = hashlib.sha256(raw).hexdigest()
        bootstrap = output / "bootstrap"
        bootstrap.mkdir()
        (bootstrap / "sitecustomize.py").write_text(
            "from pathlib import Path\nfrom dflash_native_forward_child import load_and_install\n"
            f"load_and_install(Path({str(config_path)!r}), {config_sha!r})\n"
        )
        command = bound_command(assets)
        payload.write(output / "command.json", command)
        env = adapter.environment()
        env["PYTHONPATH"] = str(bootstrap) + os.pathsep + env["PYTHONPATH"]
        payload.remaining(deadline)
        log = (output / "server.log").open("xb")
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        payload.write(
            output / "process.json",
            {
                "pid": server.pid,
                "owned_group": server.pid,
                "constructor_modified": False,
                "replay_modified": False,
                "four_alignment_patches": True,
                "native_selector_verifier_unchanged": True,
            },
        )
        adapter.prototype.old.base.wait_ready(server, deadline)
        (output / "server-info").mkdir()
        raw_info = adapter.transport.bounded_server_info(
            "http://127.0.0.1:30000", output / "server-info", deadline
        )
        audit_bound_server(json.loads(raw_info).get("server_args", json.loads(raw_info)), assets)
        for case in panel["cases"]:
            payload.remaining(deadline)
            request = {
                "rid": "native-forward." + case["id"],
                "input_ids": case["input_ids"],
                "sampling_params": {
                    "temperature": 0,
                    "top_k": 1,
                    "top_p": 1,
                    "max_new_tokens": 2,
                    "ignore_eos": True,
                },
                "return_logprob": False,
            }
            payload.write(output / (case["id"] + "-request.json"), request)
            chunks: list[bytes] = []
            status = None
            error: BaseException | None = None
            try:
                with adapter.open_response(request, deadline) as response:
                    status = response.status
                    adapter.read_body(response, deadline, chunks)
                    if status != 200:
                        raise RuntimeError("native diagnostic HTTP non200")
            except BaseException as exc:
                error = exc
                raise
            finally:
                evidence.preserve(
                    error,
                    partial(
                        (output / (case["id"] + "-response.body")).write_bytes, b"".join(chunks)
                    ),
                )
                evidence.preserve(
                    error,
                    partial(
                        payload.write,
                        output / (case["id"] + "-http.json"),
                        {"status": status, "error": repr(error) if error else None},
                    ),
                )
            body = json.loads(b"".join(chunks))
            payload.write(output / (case["id"] + "-response.json"), body)
            actor = json.loads((output / "child" / "actor.json").read_bytes())
            member = actor["output"]
            if member != "process-" + str(actor["pid"]):
                raise ValueError("actual child actor output identity differs")
            result = json.loads(
                (output / "child" / member / case["id"] / "result.json").read_bytes()
            )
            if result["case"] != case or len(result["comparisons"]) != 43:
                raise ValueError("actual child case/raw coverage differs")
            completed.append(result)
            checkpoint()
        restoration = json.loads(
            (output / "child" / member / "class-restoration.json").read_bytes()
        )
        if (
            restoration.get("restored") is not True
            or restoration.get("after_original_worker_return") is not True
            or restoration.get("completed_case_ids") != [r["case"]["id"] for r in completed]
        ):
            raise ValueError("native worker class restoration receipt differs")
        report = {
            "status": "native_forward_collection_complete",
            "completed_case_ids": [r["case"]["id"] for r in completed],
            "exact_forward_equal": all(r["exact_forward_equal"] for r in completed),
            "native_parity_ready": False,
            "full_suffix_gradient_verified": False,
            "comparisons": completed,
        }
    except BaseException as error:
        primary = error
        report = {
            "status": "failed",
            "completed_case_ids": [r["case"]["id"] for r in completed],
            "error": repr(error),
            "native_parity_ready": False,
        }
        raise
    finally:
        cleanup_error = primary
        actions = [lambda: stop_owned(server, deadline)]
        if package is not None:
            actions.append(
                lambda: adapter.prototype.diagnostic.restore_baseline(package, patch_root, applied)
            )
            actions.append(
                lambda: adapter.prototype.old.audit_native_sources(package, output / "native-after")
            )
        if log is not None:
            actions.append(log.close)
        actions.append(
            lambda: adapter.measurement.require_idle_gpu(deadline, output / "idle-final.json")
        )
        for action in actions:
            try:
                evidence.preserve(cleanup_error, action)
            except BaseException as error:
                cleanup_error = error
        if cleanup_error is not None:
            report["status"] = "failed"
            report["error"] = repr(cleanup_error)
        evidence.preserve(cleanup_error, lambda: payload.write(output / "summary.json", report))
        evidence.preserve(cleanup_error, checkpoint)
        if primary is None and cleanup_error is not None:
            raise cleanup_error
    try:
        payload.remaining(deadline)
    except BaseException as error:
        evidence.preserve(
            error,
            lambda: payload.write(
                output / "terminal.failure.json",
                {
                    "status": "failed",
                    "error": repr(error),
                    "overrides_summary": True,
                    "completed_case_ids": report.get("completed_case_ids", []),
                },
            ),
        )
        raise
    return report
