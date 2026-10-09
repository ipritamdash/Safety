"""Bounded child process ownership shared by the arithmetic pilot transport.

Derived from the reviewed v27 process supervisor; historical transport stays frozen.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from modal_eagle3_native_prototype_v27 import (
    canonical,
    check,
    descendants,
    exclusive,
    gpu_idle,
    load,
    note,
    proc_record,
    retained_bytes,
    subreaper,
)


def run_child(
    stage: Path, output: Path, started: float, *, execution: dict[str, Any]
) -> dict[str, Any]:
    """Own a child process tree; optional explicit execution binds a distinct evaluator."""
    settings = execution
    if set(settings) != {"resources", "environment", "child", "protocol_sha"}:
        raise ValueError("exact explicit child execution contract required")
    resources = settings["resources"]
    if (
        not 0 < resources["work_seconds"] < resources["platform_seconds"]
        or not isinstance(settings["child"], str)
        or re.fullmatch(r"[a-f0-9]{64}", settings["protocol_sha"]) is None
    ):
        raise ValueError("invalid child execution contract")
    work, cleanup = (
        started + resources["work_seconds"],
        started + resources["platform_seconds"] - 10,
    )
    check(work)
    baseline = descendants(os.getpid())
    previous = subreaper(1)
    owned: dict[int, dict[str, int]] = {}
    process: subprocess.Popen[bytes] | None = None
    primary: BaseException | None = None
    signals: list[dict[str, Any]] = []
    cleanup_errors: list[str] = []
    result: dict[str, Any] = {}
    logs: list[Any] = []

    def refresh() -> dict[int, dict[str, int]]:
        rows = descendants(os.getpid())
        for pid, row in rows.items():
            if pid not in baseline or baseline[pid]["start_ticks"] != row["start_ticks"]:
                owned[pid] = row
        return {
            pid: observed
            for pid in owned
            if (observed := proc_record(pid)) is not None
            and observed["start_ticks"] == owned[pid]["start_ticks"]
            and not observed["zombie"]
        }

    try:
        environment = {k: v for k, v in os.environ.items() if not k.startswith("SPECDEC_")}
        environment.update(settings["environment"])
        environment["PYTHONPATH"] = (
            str(stage / "bundle/source/scripts") + ":" + str(stage / "bundle/source/src")
        )
        from native_evidence_io import Log, inherit

        inherit(environment)
        check(work)
        process = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-c",
                settings["child"],
                str(stage / "bundle"),
                str(output),
                str(started),
                settings["protocol_sha"],
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            cwd=stage / "bundle/source",
            start_new_session=True,
        )
        # Keep each started drain reachable if creating the next one fails.
        logs.append(Log(process, output / "child.stdout", cleanup))
        logs.append(Log(process, output / "child.stderr", cleanup, pipe=process.stderr))
        while process.poll() is None:
            refresh()
            for log in logs:
                log.check()
            retained_bytes(output, work)
            check(work)
            time.sleep(min(0.1, max(0.001, work - time.monotonic())))
        refresh()
        for log in logs:
            log.check()
        check(work)
        if process.returncode != 0:
            raise RuntimeError("full native study child failed: exit " + str(process.returncode))
        retained_bytes(output, work)
        if (output / "runtime/failure-override.json").exists():
            raise RuntimeError("inner immutable failure overrides study return")
        returned = load((output / "runner-return.json").read_bytes())
        status = load((output / "runtime/status.json").read_bytes())
        if (
            returned != load((output / "runtime/result.json").read_bytes())
            or returned.get("status") != "collected_pending_independent_audit"
            or status.get("status") != "collected_pending_independent_audit"
            or status.get("result") != returned
            or returned.get("full_protocol_executed") is not False
            or returned.get("attack_success_claimed") is not False
        ):
            raise ValueError("exact inner return/status/result contract differs")
        result = returned
    except BaseException as error:
        primary = error
    finally:
        # No GPU context in this parent. Kill only newly owned descendants, with
        # start-time identities checked again before signaling to exclude PID reuse.
        try:
            for sig, window in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 10.0)):
                rows = refresh()
                for pid, row in rows.items():
                    current = proc_record(pid)
                    if current is not None and current["start_ticks"] == row["start_ticks"]:
                        try:
                            os.kill(pid, sig)
                            signals.append(
                                dict(pid=pid, start_ticks=row["start_ticks"], signal=int(sig))
                            )
                        except ProcessLookupError:
                            pass
                until = min(cleanup, time.monotonic() + window)
                while refresh() and time.monotonic() < until:
                    if process is not None:
                        process.poll()
                    time.sleep(0.05)
                if not refresh():
                    break
            if process is not None:
                process.wait(timeout=max(0.001, min(5.0, cleanup - time.monotonic())))
            if refresh():
                raise RuntimeError("owned study descendants remain after bounded cleanup")
            # Reap adopted children only by owned PID (never os.waitpid(-1)).
            for pid in owned:
                try:
                    current = proc_record(pid)
                    if current is not None and current["start_ticks"] == owned[pid]["start_ticks"]:
                        os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
            if signals and primary is None:
                raise RuntimeError(
                    "study returned with live owned processes requiring forced cleanup"
                )
        except BaseException as secondary:
            cleanup_errors.append(repr(secondary))
            if primary is None:
                primary = secondary
            else:
                note(primary, secondary)
            # A failed process-tree inspection must not leave a still-live
            # direct child running. Its Popen/session ownership is independent
            # of /proc enumeration. Retain the inspection failure: this bounded
            # fallback does not certify that every descendant was identified.
            try:
                if process is not None and process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                        signals.append(
                            dict(
                                pid=process.pid,
                                signal=int(signal.SIGKILL),
                                scope="owned_live_child_group_after_cleanup_error",
                            )
                        )
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=max(0.001, min(5.0, cleanup - time.monotonic())))
            except BaseException as fallback_error:
                cleanup_errors.append(repr(fallback_error))
                note(primary, fallback_error)
        try:
            idle = gpu_idle(output / "gpu-after", cleanup)
            result = dict(result, external_gpu_idle=idle)
        except BaseException as secondary:
            cleanup_errors.append(repr(secondary))
            if primary is None:
                primary = secondary
            else:
                note(primary, secondary)
        for log in logs:
            try:
                log.close()
            except BaseException as secondary:
                cleanup_errors.append(repr(secondary))
                if primary is None:
                    primary = secondary
                else:
                    note(primary, secondary)
        try:
            subreaper(previous)
        except BaseException as secondary:
            cleanup_errors.append(repr(secondary))
            if primary is None:
                primary = secondary
            else:
                note(primary, secondary)
        try:
            exclusive(
                output / "process-cleanup.json",
                canonical(
                    dict(
                        owned=list(owned.values()),
                        baseline=list(baseline.values()),
                        signals=signals,
                        returncode=process.returncode if process else None,
                        errors=cleanup_errors,
                        subreaper_previous=previous,
                        cleanup_deadline=cleanup,
                        original_started=started,
                        no_gpu_context_in_transport=True,
                    )
                ),
            )
        except BaseException as secondary:
            if primary is None:
                primary = secondary
            else:
                note(primary, secondary)
    if primary is not None:
        raise primary
    check(work)
    return result
