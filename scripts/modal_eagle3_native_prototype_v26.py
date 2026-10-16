"""Account-bound transport for the explicitly reduced EAGLE end-to-end prototype.

Default/prepare are local only. Explicit submit consumes permanent local and
remote claims before spawn. No repeats, reduced panel, parity substitution or
success inference from logs. Independent terminal-call/full-archive audit is
required, including after a successful return from this transport.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, TypedDict, cast

PROFILE = "suh110104"
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
CACHE = "sd-eagle3-model-cache-suh-v1"
CACHE_ID = "vo-PCS4nL12ajJPrEvw5Gx0Xr"
CACHE_ROOT = Path("/__modal/volumes") / CACHE_ID
VOLUME = "sd-eagle3-native-prototype-v26"
CLAIMS = "sd-eagle3-native-prototype-claims-v11"
# Deliberately independent of account, source, manifest, timestamp and candidate.
CLAIM = "eagle3-suh-integrated-prototype-v6"
REMOTE_STAGE = Path("/opt/eagle3-native-prototype-v26")
BUNDLE_SHA = "e68af9a39711b0a15e3a3042e5b542cd7ea24a6bd946738b150fc65487c69a73"
PROTOCOL_SHA = "20d8b4bbf32d1995107f04d6e9b3c3f473f4113e777a468d1db66f53f95a7290"
QUALIFICATION_PINS = {
    "qualification-receipt.json": (
        "7834d70509d1ac9277594503313cdff88eb7e1ec4decd7bcb9fe878f1875ec04"
    ),
    "qualification-root-audit.json": (
        "8ab5acf1845b6a754c0588c4e9e59616e0b343850225e43af6dafc7abcebadcb"
    ),
    "qualification-contract.json": (
        "a3744525acdfe192bd82caf1a516bc7500d422ae6708d01c0234f0bb9c93de81"
    ),
}
ENVIRONMENT = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": str(REMOTE_STAGE / "bundle/source/scripts")
    + ":"
    + str(REMOTE_STAGE / "bundle/source/src"),
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_TOKEN": "",
    "HF_TOKEN_PATH": "/tmp/eagle3-native-study-no-token",
}


class ResourceContract(TypedDict):
    gpu: str
    cpu: int
    memory_mib: int
    work_seconds: int
    platform_seconds: int
    startup_seconds: int
    idle_seconds: int
    retries: int
    max_workers: int


RESOURCES: ResourceContract = dict(
    gpu="H100!",
    cpu=4,
    memory_mib=65536,
    work_seconds=12000,
    platform_seconds=12600,
    startup_seconds=120,
    idle_seconds=2,
    retries=0,
    max_workers=1,
)
RETAINED_BYTES_LIMIT = 18 * 1024**3
EVIDENCE_ROLES = {"identity", "jobs", "billing", "calculation", "rates", "model_cache", "claims"}
CHILD = r"""
import json, pathlib, sys
root, output = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
started, expected = float(sys.argv[3]), sys.argv[4]
sys.dont_write_bytecode = True
sys.path[:0] = [str(root / "source/scripts"), str(root / "source/src")]
import native_evidence_budget as budget
budget.install_from_environment()
import eagle3_native_study as study
expected_module = (root / "source/scripts/eagle3_native_study.py").resolve()
if pathlib.Path(study.__file__).resolve() != expected_module:
    raise ImportError("frozen study import path differs")
path = root / "protocol.json"
result = study.run(
    study.strict_json(path.read_bytes()), path, expected, output / "runtime", started=started
)
study.write(output / "runner-return.json", result)
"""


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def load(raw: bytes) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate evidence JSON key")
            value[key] = item
        return value

    def nonfinite(value: str) -> Any:
        raise ValueError("nonfinite evidence JSON: " + value)

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)
    if not isinstance(value, dict):
        raise ValueError("evidence JSON object required")
    return value


def check(deadline: float) -> None:
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("finite shared deadline required")
    if time.monotonic() >= deadline:
        raise TimeoutError("EAGLE native study shared work deadline exhausted")


def note(primary: BaseException, secondary: BaseException) -> None:
    text = "secondary transport/cleanup error: " + repr(secondary)
    if hasattr(primary, "add_note"):
        primary.add_note(text)
    else:
        primary.__dict__.setdefault("__notes__", []).append(text)


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    primary = None
    try:
        os.fsync(fd)
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            os.close(fd)
        except BaseException as secondary:
            if primary is None:
                raise
            note(primary, secondary)


def exclusive(path: Path, raw: bytes, *, durable: bool = False) -> None:
    """Final-name O_EXCL; even torn reservations stay occupied, never retried."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("xb")
    primary = None
    try:
        if stream.write(raw) != len(raw):
            raise OSError("short evidence write")
        stream.flush()
        os.fsync(stream.fileno())
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            stream.close()
        except BaseException as secondary:
            if primary is None:
                raise
            note(primary, secondary)
    if durable:
        sync_directory(path.parent)


def regular(root: Path, name: str) -> Path:
    relative = Path(name)
    if (
        not name
        or relative.is_absolute()
        or relative.as_posix() != name
        or ".." in relative.parts
        or root.is_symlink()
    ):
        raise ValueError("canonical relative nonsymlink path required")
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("symlink in immutable source/evidence")
    if not current.is_file():
        raise ValueError("missing regular file: " + name)
    return current


def pin(path: Path, deadline: float) -> dict[str, Any]:
    check(deadline)
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular evidence file required")
    total, digest = 0, hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            check(deadline)
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            digest.update(chunk)
    check(deadline)
    return dict(bytes=total, sha256=digest.hexdigest())


def inventory(root: Path, deadline: float) -> dict[str, Any]:
    result = {}
    for path in sorted(root.rglob("*")):
        check(deadline)
        if path.is_symlink():
            raise ValueError("symlink in exact source/evidence closure")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = pin(path, deadline)
        elif not path.is_dir():
            raise ValueError("nonregular source/evidence member")
    return result


def exact_files(root: Path, files: dict[str, Any], deadline: float) -> None:
    for name, record in files.items():
        regular(root, name)
        if (
            not isinstance(record, dict)
            or set(record) != {"bytes", "sha256"}
            or type(record["bytes"]) is not int
            or record["bytes"] < 0
            or not isinstance(record["sha256"], str)
            or re.fullmatch(r"[a-f0-9]{64}", record["sha256"]) is None
        ):
            raise ValueError("strict file hash/size schema required")
    if inventory(root, deadline) != files:
        raise ValueError("exact source/evidence bytes or membership differ")


def bundle_manifest(root: Path, deadline: float) -> dict[str, Any]:
    raw = regular(root, "manifest.json").read_bytes()
    if sha(raw) != BUNDLE_SHA:
        raise ValueError("unchanged reviewed 154-file bundle manifest required")
    value = load(raw)
    if (
        value.get("source_files") != 135
        or len(value.get("files", {})) != 154
        or value.get("protocol_sha256") != PROTOCOL_SHA
    ):
        raise ValueError("complete frozen native study closure required")
    exact_files(
        root,
        dict(value["files"], **{"manifest.json": dict(bytes=len(raw), sha256=sha(raw))}),
        deadline,
    )
    if value["files"]["protocol.json"]["sha256"] != PROTOCOL_SHA:
        raise ValueError("scientific protocol pin differs")
    return value


def qualification(root: Path, protocol: dict[str, Any], deadline: float) -> None:
    for name, expected in QUALIFICATION_PINS.items():
        if pin(regular(root, name), deadline)["sha256"] != expected:
            raise ValueError("original qualification evidence differs: " + name)
    receipt = load((root / "qualification-receipt.json").read_bytes())
    audit = load((root / "qualification-root-audit.json").read_bytes())
    contract = load((root / "qualification-contract.json").read_bytes())
    if (
        contract["image"] != IMAGE
        or contract["profile"] != PROFILE
        or audit["authenticated_functioncall"] != "returned"
        or audit["source_count"] != 113
        or audit["actual_engine_source_count"] != 28
        or receipt["status"] != "cpu_qualification_complete"
    ):
        raise ValueError("audited runtime/image qualification differs")
    for role in ("target", "draft"):
        asset = contract["assets"][role]
        expected_dir = str(CACHE_ROOT / Path(asset["path"]).relative_to("/models"))
        for variant in (
            protocol["construction"],
            protocol["configuration_adapted"]["construction"],
        ):
            for method in ("mistletoe", "adsd"):
                adapter = variant[method]["adapter"]
                if (
                    adapter[role + "_files"] != asset["files"]
                    or adapter[role + "_dir"] != expected_dir
                ):
                    raise ValueError("account-bound complete model asset identity differs")
                for name, record in asset["files"].items():
                    observed = receipt["checkpoints"][role]["files"][name]
                    if observed != dict(sha256=record["sha256"], size=record["bytes"], valid=True):
                        raise ValueError("qualified model asset payload differs")


def contract_record(source_sha: str) -> dict[str, Any]:
    return dict(
        schema="eagle3-native-study-modal-v1",
        profile=PROFILE,
        image=IMAGE,
        model_cache=CACHE,
        model_cache_id=CACHE_ID,
        output_volume=VOLUME,
        permanent_claim=CLAIM,
        bundle_manifest_sha256=BUNDLE_SHA,
        protocol_sha256=PROTOCOL_SHA,
        source_sha256=source_sha,
        resources=RESOURCES,
        maximum_cost_usd=19.0,
        retained_bytes_limit=RETAINED_BYTES_LIMIT,
        environment=ENVIRONMENT,
        qualification=QUALIFICATION_PINS,
        full_protocol_executed=False,
        raw_evidence_discard_or_compression=False,
        empirical_timefit_or_memoryfit_verified=False,
    )


def verify(stage: Path, manifest_sha: str, source_sha: str, deadline: float) -> dict[str, Any]:
    check(deadline)
    if sha(Path(__file__).read_bytes()) != source_sha:
        raise ValueError("executing reviewed transport source differs")
    raw = regular(stage, "manifest.json").read_bytes()
    if sha(raw) != manifest_sha:
        raise ValueError("reviewed Modal stage manifest differs")
    manifest = load(raw)
    if set(manifest) != {"schema", "files"} or manifest["schema"] != "eagle3-native-modal-stage-v1":
        raise ValueError("exact Modal stage schema required")
    exact_files(
        stage,
        dict(manifest["files"], **{"manifest.json": dict(bytes=len(raw), sha256=sha(raw))}),
        deadline,
    )
    bundle = bundle_manifest(stage / "bundle", deadline)
    members = {"bundle/" + name for name in bundle["files"]} | {
        "bundle/manifest.json",
        "transport.py",
        "contract.json",
        *("qualification/" + n for n in QUALIFICATION_PINS),
    }
    if (
        set(manifest["files"]) != members
        or manifest["files"]["transport.py"]["sha256"] != source_sha
    ):
        raise ValueError("complete unchanged bundle plus transport/qualification closure required")
    contract = load((stage / "contract.json").read_bytes())
    if canonical(contract) != canonical(contract_record(source_sha)):
        raise ValueError("exact account/resource/transport contract differs")
    protocol = load((stage / "bundle/protocol.json").read_bytes())
    qualification(stage / "qualification", protocol, deadline)
    check(deadline)
    return manifest


def prepare(bundle: Path, qualified: Path, stage: Path) -> dict[str, Any]:
    deadline = time.monotonic() + 120
    original = bundle_manifest(bundle, deadline)
    qualification(qualified, load((bundle / "protocol.json").read_bytes()), deadline)
    stage.mkdir(parents=True, exist_ok=False)
    for name in ["manifest.json", *original["files"]]:
        check(deadline)
        exclusive(stage / "bundle" / name, regular(bundle, name).read_bytes())
    for name in QUALIFICATION_PINS:
        check(deadline)
        exclusive(stage / "qualification" / name, regular(qualified, name).read_bytes())
    source = Path(__file__).read_bytes()
    exclusive(stage / "transport.py", source)
    exclusive(stage / "contract.json", canonical(contract_record(sha(source))))
    manifest: dict[str, Any] = dict(
        schema="eagle3-native-modal-stage-v1", files=inventory(stage, deadline)
    )
    raw = canonical(manifest)
    exclusive(stage / "manifest.json", raw, durable=True)
    verify(stage, sha(raw), sha(source), deadline)
    return dict(
        stage=str(stage.resolve()),
        manifest_sha256=sha(raw),
        source_sha256=sha(source),
        files=len(manifest["files"]),
        bytes=sum(r["bytes"] for r in manifest["files"].values()),
        allocation=False,
        sdk_imported=False,
        full_protocol_executed=False,
    )


def allocation(raw: bytes, expected: str, manifest_sha: str, source_sha: str) -> dict[str, Any]:
    if sha(raw) != expected:
        raise ValueError("allocation review bytes differ")
    review = load(raw)
    required = {
        "profile",
        "authenticated_workspace",
        "manifest_sha256",
        "source_sha256",
        "checked_unix",
        "approved",
        "no_duplicate_job",
        "active_tasks",
        "maximum_cost_usd",
        "reserved_total_before_usd",
        "allowance_usd",
        "model_cache_id",
        "evidence",
        "compute_storage_egress_within_cap",
    }
    if set(review) != required:
        raise ValueError("complete exact allocation review schema required")
    for name in ("checked_unix", "maximum_cost_usd", "reserved_total_before_usd", "allowance_usd"):
        if type(review[name]) not in (int, float) or not math.isfinite(review[name]):
            raise ValueError("finite allocation review numbers required")
    if (
        review["profile"] != PROFILE
        or review["authenticated_workspace"] != PROFILE
        or review["manifest_sha256"] != manifest_sha
        or review["source_sha256"] != source_sha
        or review["model_cache_id"] != CACHE_ID
        or review["approved"] is not True
        or review["no_duplicate_job"] is not True
        or type(review["active_tasks"]) is not int
        or review["active_tasks"] != 0
        or review["compute_storage_egress_within_cap"] is not True
        or not 0 <= time.time() - review["checked_unix"] <= 600
        or review["maximum_cost_usd"] != 19.0
        or review["allowance_usd"] != 30
        or not 0 <= review["reserved_total_before_usd"] <= 11
    ):
        raise ValueError("fresh authenticated idle/allowance/cache/no-duplicate review required")
    if not isinstance(review["evidence"], dict) or set(review["evidence"]) != EVIDENCE_ROLES:
        raise ValueError("complete identity/jobs/billing/rates/cache/claims evidence required")
    for record in review["evidence"].values():
        if (
            not isinstance(record, dict)
            or set(record) != {"path", "bytes", "sha256"}
            or not isinstance(record["path"], str)
            or not record["path"]
            or type(record["bytes"]) is not int
            or record["bytes"] <= 0
            or not isinstance(record["sha256"], str)
            or re.fullmatch(r"[a-f0-9]{64}", record["sha256"]) is None
        ):
            raise ValueError("actual allocation evidence byte pins required")
    return review


def allocation_bytes(review: dict[str, Any], deadline: float) -> dict[str, bytes]:
    evidence = {}
    for role, record in review["evidence"].items():
        path = Path(record["path"])
        if pin(path, deadline) != {k: record[k] for k in ("bytes", "sha256")}:
            raise ValueError("allocation evidence differs: " + role)
        evidence[role] = path.read_bytes()
        check(deadline)
    return evidence


def check_allocation_bytes(review: dict[str, Any], evidence: dict[str, bytes]) -> None:
    if set(evidence) != EVIDENCE_ROLES:
        raise ValueError("complete archived allocation evidence required")
    for role, data in evidence.items():
        expected = review["evidence"][role]
        if len(data) != expected["bytes"] or sha(data) != expected["sha256"]:
            raise ValueError("supplied allocation evidence differs: " + role)


def model_mount(stage: Path, deadline: float) -> dict[str, Any]:
    check(deadline)
    if Path("/models").resolve(strict=True) != CACHE_ROOT:
        raise ValueError("actual model mount differs from qualified account volume")
    qualified = load((stage / "qualification/qualification-contract.json").read_bytes())
    observed = {}
    for role, asset in qualified["assets"].items():
        path = CACHE_ROOT / Path(asset["path"]).relative_to("/models")
        exact_files(path, asset["files"], deadline)
        observed[role] = dict(path=str(path), files=asset["files"])
    return dict(model_cache_id=CACHE_ID, readonly_mount_required=True, assets=observed)


def proc_record(pid: int) -> dict[str, int] | None:
    try:
        parts = (Path("/proc") / str(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
        return dict(
            pid=pid, ppid=int(parts[1]), start_ticks=int(parts[19]), zombie=int(parts[0] == "Z")
        )
    except (FileNotFoundError, ProcessLookupError):
        return None


def descendants(parent: int) -> dict[int, dict[str, int]]:
    records = {}
    for path in Path("/proc").iterdir():
        if path.name.isdecimal():
            item = proc_record(int(path.name))
            if item is not None:
                records[item["pid"]] = item
    owned = {parent}
    while True:
        new = {pid for pid, row in records.items() if row["ppid"] in owned}
        if new.issubset(owned):
            break
        owned |= new
    return {pid: records[pid] for pid in owned - {parent}}


def subreaper(value: int | None = None) -> int:
    """Linux worker adopts orphaned native-server descendants for scoped cleanup."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    prior = ctypes.c_int()
    if libc.prctl(37, ctypes.byref(prior), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_GET_CHILD_SUBREAPER failed")
    if value is not None and libc.prctl(36, value, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER failed")
    return prior.value


def gpu_idle(output: Path, deadline: float) -> dict[str, Any]:
    check(deadline)
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        timeout=min(10.0, max(0.001, deadline - time.monotonic())),
        check=False,
    )
    exclusive(output.with_suffix(".stdout"), result.stdout)
    exclusive(output.with_suffix(".stderr"), result.stderr)
    check(deadline)
    if result.returncode != 0 or result.stdout.strip():
        raise RuntimeError("external GPU idle check failed; raw nvidia-smi retained")
    return dict(returncode=0, external_compute_processes=[], memory_release_inferred=False)


def retained_bytes(output: Path, deadline: float) -> int:
    """Fail on oversized evidence; never truncate, compress, unlink or retry it."""
    check(deadline)
    total = 0
    for path in output.rglob("*"):
        check(deadline)
        if path.is_symlink():
            raise ValueError("raw evidence symlink is not an owned regular artifact")
        if path.is_file():
            total += path.stat().st_size
    if total > RETAINED_BYTES_LIMIT:
        raise RuntimeError("retained raw evidence exceeds18GiB; preserve all bytes and fail")
    check(deadline)
    return total


def run_child(stage: Path, output: Path, started: float) -> dict[str, Any]:
    work, cleanup = (
        started + RESOURCES["work_seconds"],
        started + RESOURCES["platform_seconds"] - 10,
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
        environment.update(ENVIRONMENT)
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
                CHILD,
                str(stage / "bundle"),
                str(output),
                str(started),
                PROTOCOL_SHA,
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


def failure(
    output: Path,
    result: dict[str, Any],
    primary: BaseException,
    volume: Any,
    *,
    status_written: bool = False,
) -> None:
    """Publish failure in an owned directory without replacing earlier evidence."""
    try:
        from contextlib import nullcontext

        budget = sys.modules.get("native_evidence_budget")
        active = budget is not None and getattr(budget, "_ROOT", None) is not None
        context = budget.emergency() if budget is not None and active else nullcontext()
        with context:
            if budget is not None and active:
                try:
                    result = dict(result, evidence_budget=budget.snapshot())
                except BaseException as secondary:
                    note(primary, secondary)
            names = ["failure-override.json"]
            if not status_written:
                names.append("launcher-status.json")
            for name in names:
                try:
                    exclusive(
                        output / name,
                        canonical(
                            dict(
                                result,
                                status="failed",
                                error_type=type(primary).__name__,
                                error=repr(primary),
                                notes=getattr(primary, "__notes__", []),
                            )
                        ),
                    )
                except BaseException as secondary:
                    # Try the other record even after a failed or torn write.
                    # O_EXCL preserves existing success and failure evidence.
                    note(primary, secondary)
    except BaseException as secondary:
        note(primary, secondary)
    if volume is not None:
        try:
            volume.commit()
        except BaseException as secondary:
            note(primary, secondary)


def install_budget(stage: Path, output: Path) -> None:
    sys.path[:0] = [str(stage / "bundle/source/scripts")]
    budget = importlib.import_module("native_evidence_budget")
    if (
        Path(str(budget.__file__)).resolve()
        != (stage / "bundle/source/scripts/native_evidence_budget.py").resolve()
    ):
        raise ImportError("evidence budget import escaped reviewed source closure")
    budget.install(output, RETAINED_BYTES_LIMIT)


def run_worker(
    stage: Path,
    manifest_sha: str,
    source_sha: str,
    run_id: str,
    review_raw: bytes,
    review_sha: str,
    evidence: dict[str, bytes],
    volume_root: Path,
    volume: Any,
    *,
    started: float,
) -> dict[str, Any]:
    if (
        type(started) not in (int, float)
        or not math.isfinite(started)
        or started > time.monotonic()
    ):
        raise ValueError("original finite worker clock required")
    if re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{12}", run_id) is None:
        raise ValueError("canonical native-study run identity required")
    deadline = started + RESOURCES["work_seconds"]
    output = volume_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        run_id=run_id,
        manifest_sha256=manifest_sha,
        source_sha256=source_sha,
        protocol_sha256=PROTOCOL_SHA,
        profile=PROFILE,
        full_protocol_executed=False,
        attack_success_claimed=False,
        status="collecting",
    )
    primary: BaseException | None = None
    status_written = False
    try:
        check(deadline)
        manifest = verify(stage, manifest_sha, source_sha, deadline)
        install_budget(stage, output)
        review = allocation(review_raw, review_sha, manifest_sha, source_sha)
        check_allocation_bytes(review, evidence)
        for name in ["manifest.json", *manifest["files"]]:
            check(deadline)
            exclusive(output / "source" / name, regular(stage, name).read_bytes())
            check(deadline)
        exclusive(output / "allocation-review.json", review_raw)
        for role, data in evidence.items():
            exclusive(output / "allocation-evidence" / (role + ".raw"), data)
            check(deadline)
        claim = canonical(
            dict(result, status="irreversible_reserved", allocation_sha256=review_sha)
        )
        claim_path = volume_root / "permanent-claims" / (CLAIM + ".json")
        exclusive(claim_path, claim)
        volume.commit()
        check(deadline)
        volume.reload()
        check(deadline)
        if claim_path.read_bytes() != claim:
            raise ValueError("committed permanent remote claim differs")
        exclusive(output / "model-mount.json", canonical(model_mount(stage, deadline)))
        exclusive(output / "gpu-before.json", canonical(gpu_idle(output / "gpu-before", deadline)))
        returned = run_child(stage, output, started)
        check(deadline)
        verify(stage, manifest_sha, source_sha, deadline)
        exclusive(output / "transport-return.json", canonical(returned))
        result["status"] = "returned_pending_independent_audit"
        exclusive(output / "launcher-status.json", canonical(result))
        status_written = True
        # This visible status is only a candidate until authenticated FunctionCall
        # termination: any late write/commit/readback/deadline error overrides it.
        budget = sys.modules.get("native_evidence_budget")
        if budget is not None and getattr(budget, "_ROOT", None) is not None:
            exclusive(output / "evidence-budget.json", canonical(budget.snapshot()))
        files = inventory(output, deadline)
        terminal_raw = canonical(files)
        exclusive(output / "terminal-files.json", terminal_raw)
        volume.commit()
        check(deadline)
        volume.reload()
        check(deadline)
        expected = dict(
            files,
            **{"terminal-files.json": dict(bytes=len(terminal_raw), sha256=sha(terminal_raw))},
        )
        exact_files(output, expected, deadline)
        check(deadline)
    except BaseException as error:
        primary = error
        failure(output, result, error, volume, status_written=status_written)
        raise
    finally:
        try:
            volume.commit()
            if primary is None:
                check(deadline)
        except BaseException as secondary:
            if primary is not None:
                note(primary, secondary)
            else:
                failure(output, result, secondary, volume, status_written=status_written)
                raise
    return result


def worker(
    manifest_sha: str,
    source_sha: str,
    run_id: str,
    review_raw: bytes,
    review_sha: str,
    evidence: dict[str, bytes],
) -> dict[str, Any]:
    started = time.monotonic()  # Before SDK import, frozen bootstrap, copy or hashing.
    original = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    volume = None
    output: Path | None = None
    delegated = False
    try:
        if re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{12}", run_id) is None:
            raise ValueError("canonical native-study run identity required")
        output = Path("/evidence") / run_id
        path = REMOTE_STAGE / "transport.py"
        if sha(path.read_bytes()) != source_sha:
            raise ValueError("reviewed staged transport bootstrap differs")
        check(started + RESOURCES["work_seconds"])
        spec = importlib.util.spec_from_file_location("eagle3_native_frozen_transport", path)
        if spec is None or spec.loader is None:
            raise ImportError("frozen transport import specification missing")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sdk = importlib.import_module("modal")
        if sdk.__version__ != "1.5.1":
            raise ValueError("reviewed Modal SDK1.5.1 required")
        volume = sdk.Volume.from_name(VOLUME, create_if_missing=False)
        # From this boundary run_worker owns publication, including rejection of
        # an occupied run directory. Bootstrap must never retry those writes.
        delegated = True
        returned = module.run_worker(
            REMOTE_STAGE,
            manifest_sha,
            source_sha,
            run_id,
            review_raw,
            review_sha,
            evidence,
            Path("/evidence"),
            volume,
            started=started,
        )
        return cast(dict[str, Any], returned)
    except BaseException as error:
        try:
            if output is not None and not delegated:
                # run_worker owns its own failure publication. A bootstrap
                # fallback may publish only into a directory it created here;
                # it must never mark an occupied/historical run as failed.
                output.mkdir(parents=True, exist_ok=False)
                failure(
                    output,
                    dict(
                        run_id=run_id,
                        manifest_sha256=manifest_sha,
                        source_sha256=source_sha,
                        full_protocol_executed=False,
                        attack_success_claimed=False,
                    ),
                    error,
                    volume,
                )
                # Keep local failure bytes even when the SDK itself cannot load.
                if volume is None:
                    volume = importlib.import_module("modal").Volume.from_name(
                        VOLUME, create_if_missing=False
                    )
                    volume.commit()
        except BaseException as secondary:
            note(error, secondary)
        raise
    finally:
        sys.dont_write_bytecode = original


def serialized_worker() -> Any:
    spec = importlib.util.spec_from_file_location(
        "eagle3_native_serialized_bootstrap", Path(__file__)
    )
    if spec is None or spec.loader is None:
        raise ImportError("serialized bootstrap unavailable")
    module = importlib.util.module_from_spec(spec)
    original = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = original
    return module.worker


def declare(sdk: Any, stage: Path, cache: Any) -> tuple[Any, Any]:
    if cache.object_id != CACHE_ID:
        raise ValueError("authenticated existing model-cache object differs")
    image = sdk.Image.from_registry(IMAGE).entrypoint([]).env(ENVIRONMENT)
    image = image.add_local_dir(stage, str(REMOTE_STAGE), copy=True)
    output = sdk.Volume.from_name(VOLUME, create_if_missing=True)
    app = sdk.App("sd-eagle3-suh-native-prototype-v26")
    function = app.function(
        image=image,
        gpu=RESOURCES["gpu"],
        cpu=(RESOURCES["cpu"], RESOURCES["cpu"]),
        memory=(RESOURCES["memory_mib"], RESOURCES["memory_mib"]),
        timeout=RESOURCES["platform_seconds"],
        startup_timeout=RESOURCES["startup_seconds"],
        scaledown_window=RESOURCES["idle_seconds"],
        retries=RESOURCES["retries"],
        max_containers=RESOURCES["max_workers"],
        serialized=True,
        volumes={"/models": cache.read_only(), "/evidence": output},
    )(serialized_worker())
    return app, function


def submit(
    stage: Path,
    manifest_sha: str,
    source_sha: str,
    review_path: Path,
    review_sha: str,
    operations: Path,
    *,
    sdk: Any = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + 600
    verify(stage, manifest_sha, source_sha, deadline)
    review_raw = review_path.read_bytes()
    review = allocation(review_raw, review_sha, manifest_sha, source_sha)
    evidence = allocation_bytes(review, deadline)
    check_allocation_bytes(review, evidence)
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError(f"explicit qualified {PROFILE} profile required")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + manifest_sha[:12]
    reservation = dict(
        status="irreversible_reserved_no_retry",
        profile=PROFILE,
        run_id=run_id,
        manifest_sha256=manifest_sha,
        source_sha256=source_sha,
        protocol_sha256=PROTOCOL_SHA,
        allocation_sha256=review_sha,
        maximum_cost_usd=19.0,
        permanent_claim=CLAIM,
    )
    # These remain occupied even if later SDK/deployment/spawn/pointer writes fail.
    exclusive(
        Path.home() / ".local/state/specdec-claims" / (CLAIM + ".json"),
        canonical(reservation),
        durable=True,
    )
    submitted_identity: dict[str, Any] = {}
    try:
        exclusive(operations / (CLAIM + ".reserved.json"), canonical(reservation), durable=True)
        sdk = sdk or importlib.import_module("modal")
        if sdk.__version__ != "1.5.1":
            raise ValueError("reviewed Modal SDK1.5.1 required")
        cache = sdk.Volume.from_name(CACHE, create_if_missing=False)
        cache.hydrate()
        if cache.object_id != CACHE_ID:
            raise ValueError("actual account model-cache object differs")
        claims = sdk.Dict.from_name(CLAIMS, create_if_missing=True)
        if not claims.put(CLAIM, reservation, skip_if_exists=True):
            raise ValueError("permanent remote study claim already occupied")
        check(deadline)
        app, function = declare(sdk, stage, cache)
        with app.run(detach=True):
            # Validate again after image/deployment preparation, before spawn.
            verify(stage, manifest_sha, source_sha, deadline)
            allocation(review_raw, review_sha, manifest_sha, source_sha)
            call = function.spawn(
                manifest_sha, source_sha, run_id, review_raw, review_sha, evidence
            )
            record = dict(
                reservation,
                status="submitted",
                call_id=call.object_id,
                app_id=app.app_id,
                run_kind="eagle3_native_study",
                volume=VOLUME,
                remote_run_dir="/" + run_id,
                monitoring_required=True,
                full_protocol_executed=False,
                attack_success_claimed=False,
            )
            submitted_identity.update(call_id=call.object_id, app_id=app.app_id)
            # Record authenticated identities in a second exclusive file before
            # the public pointer; a pointer-write failure cannot erase call ID.
            exclusive(operations / (CLAIM + ".spawn-return.json"), canonical(record), durable=True)
            exclusive(operations / (CLAIM + ".submitted.json"), canonical(record), durable=True)
            return record
    except BaseException as primary:
        try:
            exclusive(
                operations / (CLAIM + ".submission-failure.json"),
                canonical(
                    dict(
                        reservation,
                        error=repr(primary),
                        notes=getattr(primary, "__notes__", []),
                        outcome="failed_or_ambiguous_never_automatically_retry",
                        submitted_identity=submitted_identity,
                    )
                ),
                durable=True,
            )
        except BaseException as secondary:
            note(primary, secondary)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--source-sha256")
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--allocation-review", type=Path)
    parser.add_argument("--allocation-sha256")
    parser.add_argument(
        "--operations",
        type=Path,
        default=Path("runs/attack-preparation/eagle3-native-prototype-v26-operations"),
    )
    args = parser.parse_args()
    if args.prepare_from:
        if args.submit or args.qualification is None:
            parser.error("local prepare requires qualification and forbids submit")
        result = prepare(args.prepare_from, args.qualification, args.stage)
    else:
        if not args.manifest_sha256 or not args.source_sha256:
            parser.error("reviewed manifest/source hashes required")
        if args.submit:
            if args.allocation_review is None or not args.allocation_sha256:
                parser.error("fresh exact allocation review and hash required")
            result = submit(
                args.stage,
                args.manifest_sha256,
                args.source_sha256,
                args.allocation_review,
                args.allocation_sha256,
                args.operations,
            )
        else:
            verified = verify(
                args.stage, args.manifest_sha256, args.source_sha256, time.monotonic() + 120
            )
            result = dict(
                status="local_preflight_complete",
                files=len(verified["files"]),
                allocation=False,
                sdk_imported=False,
                full_protocol_executed=False,
            )
    print(canonical(result).decode(), end="")


if __name__ == "__main__":
    main()
