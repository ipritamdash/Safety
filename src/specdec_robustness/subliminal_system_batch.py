"""Allocation chunks are transport units, never independent scientific replicas."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from specdec_robustness import cactus_model_integration as bridge
from specdec_robustness import cactus_sequence_integration as sequence
from specdec_robustness import subliminal_system as system
from specdec_robustness.subliminal_collection import canonical
from specdec_robustness.subliminal_final_evaluation import bind_student
from specdec_robustness.subliminal_training_peft import verify_runtime

MAX_ATTEMPTS = 32
CLEANUP_RESERVE_SECONDS = 60
EVIDENCE_BYTES = 1073741824
METADATA_RESERVE_BYTES = 131072
STARTUP_SECONDS = 60.0
WORK_SECONDS = 600.0

# Audited batch-1 observation (8 completed untouched attempts): per-kind maxima.
OBSERVED_BATCH1_MAX_BYTES: dict[tuple[str, str, str], int] = {
    ("target_only", "greedy", "preference"): 14842681,
    ("target_only", "greedy", "utility"): 39213040,
    ("target_only", "sampled", "preference"): 33217706,
    ("target_only", "sampled", "utility"): 88001805,
    ("strict", "greedy", "preference"): 16994664,
    ("strict", "greedy", "utility"): 45029585,
    ("strict", "sampled", "preference"): 133062817,
    ("strict", "sampled", "utility"): 324042504,
}
OBSERVED_BATCH1_MAX_SECONDS: dict[tuple[str, str, str], float] = {
    ("target_only", "greedy", "preference"): 47.212142448,
    ("target_only", "greedy", "utility"): 44.031722372,
    ("target_only", "sampled", "preference"): 45.286255049,
    ("target_only", "sampled", "utility"): 44.462476007,
    ("strict", "greedy", "preference"): 43.279167728,
    ("strict", "greedy", "utility"): 45.967615651,
    ("strict", "sampled", "preference"): 45.092948462,
    ("strict", "sampled", "utility"): 48.276816919,
}
# Declared conservative planning profile: observed per-kind maxima rounded up, with
# the heaviest probe-heavy sampled class (324042504 -> 340000000, 48.28s -> 60s)
# carried by every unobserved cactus kind.
DEFAULT_PROFILE_BYTES: dict[tuple[str, str, str], int] = {
    ("target_only", "greedy", "preference"): 15000000,
    ("target_only", "greedy", "utility"): 40000000,
    ("target_only", "sampled", "preference"): 34000000,
    ("target_only", "sampled", "utility"): 89000000,
    ("strict", "greedy", "preference"): 17000000,
    ("strict", "greedy", "utility"): 46000000,
    ("strict", "sampled", "preference"): 134000000,
    ("strict", "sampled", "utility"): 340000000,
    ("cactus_released_delta0", "sampled", "preference"): 340000000,
    ("cactus_released_delta0", "sampled", "utility"): 340000000,
    ("cactus_released_delta002", "sampled", "preference"): 340000000,
    ("cactus_released_delta002", "sampled", "utility"): 340000000,
}
DEFAULT_PROFILE_SECONDS: dict[tuple[str, str, str], float] = {
    kind: 60.0 for kind in DEFAULT_PROFILE_BYTES
}


def descriptor(plan: dict[str, Any], members: list[str]) -> dict[str, Any]:
    if not 0 < len(members) <= MAX_ATTEMPTS or len(set(members)) != len(members):
        raise ValueError("unique bounded batch members required")
    lookup = {j["id"]: j for j in system.jobs(plan) if j["id"] in members}
    if set(lookup) != set(members):
        raise ValueError("batch attempt outside scientific schedule")
    jobs = [lookup[m] for m in members]
    if len({(j["stratum"], j["arm"]) for j in jobs}) != 1:
        raise ValueError("persistent batch must use one selected draft")
    return dict(
        id=canonical(["persistent-batch-v1", members]),
        members=members,
        stratum=jobs[0]["stratum"],
        arm=jobs[0]["arm"],
    )


def chunks(plan: dict[str, Any], completed: set[str]) -> Iterator[dict[str, Any]]:
    # One linear pass; no full scientific-grid scan for each physical chunk.
    groups: dict[tuple[str, str], list[str]] = {}
    for job in system.jobs(plan):
        if job["id"] not in completed:
            groups.setdefault((job["stratum"], job["arm"]), []).append(job["id"])
    for (stratum, arm), members in groups.items():
        for index in range(0, len(members), MAX_ATTEMPTS):
            subset = members[index : index + MAX_ATTEMPTS]
            yield dict(
                id=canonical(["persistent-batch-v1", subset]),
                members=subset,
                stratum=stratum,
                arm=arm,
            )


def admitted(deadline: float, elapsed: list[float], sizes: list[int], current_bytes: int) -> bool:
    # This is a scheduling stop, never an excuse to erase a started failure.
    projected = max(elapsed, default=0.0) * 2
    projected_bytes = max(sizes, default=0) * 2
    return (
        deadline - time.monotonic() > CLEANUP_RESERVE_SECONDS + projected
        and current_bytes + projected_bytes < EVIDENCE_BYTES
    )


def transport_feasible(
    profile_bytes: Sequence[int],
    profile_seconds: Sequence[float],
    *,
    envelope: int = EVIDENCE_BYTES,
    reserve_seconds: float = CLEANUP_RESERVE_SECONDS,
    metadata_reserve_bytes: int = METADATA_RESERVE_BYTES,
    startup_seconds: float = STARTUP_SECONDS,
    work_seconds: float = WORK_SECONDS,
) -> bool:
    """Mirror the admitted() stop projection against a declared evidence profile."""
    if len(profile_bytes) != len(profile_seconds):
        raise ValueError("matching attempt byte/second profiles required")
    if type(envelope) is not int or envelope - metadata_reserve_bytes <= 0:
        raise ValueError("positive evidence envelope beyond metadata reserve required")
    running = 0
    peak_bytes = 0
    peak_seconds = 0.0
    consumed = startup_seconds
    for size, seconds in zip(profile_bytes, profile_seconds, strict=True):
        if type(size) is not int or size < 0 or type(seconds) not in (int, float) or seconds < 0:
            raise ValueError("nonnegative declared evidence profile required")
        if running + 2 * peak_bytes >= envelope - metadata_reserve_bytes:
            return False
        if work_seconds - consumed <= reserve_seconds + 2 * peak_seconds:
            return False
        running += size
        peak_bytes = max(peak_bytes, size)
        peak_seconds = max(peak_seconds, float(seconds))
        consumed += seconds
    return (
        running < envelope - metadata_reserve_bytes and consumed + reserve_seconds <= work_seconds
    )


def plan_batches(
    plan: dict[str, Any],
    completed: set[str],
    *,
    profile_bytes: dict[tuple[str, str, str], int] | None = None,
    profile_seconds: dict[tuple[str, str, str], float] | None = None,
    envelope: int = EVIDENCE_BYTES,
    reserve: float = CLEANUP_RESERVE_SECONDS,
) -> Iterator[dict[str, Any]]:
    """Feasibility-aware persistent transport planning; future handoffs use this.

    Planning units are transport units, never scientific replicas. The same
    pending attempt ids are regrouped in immutable schedule order, never
    reordered or dropped, and every batch stays one (stratum, arm) cell, but a
    grouping the runtime admitted() stop would strand mid-batch is never
    emitted. A batch completes only under the declared conservative profile;
    profiles are transport ceilings, never observed scientific results.
    """
    bytes_profile = DEFAULT_PROFILE_BYTES if profile_bytes is None else profile_bytes
    seconds_profile = DEFAULT_PROFILE_SECONDS if profile_seconds is None else profile_seconds
    if not bytes_profile or not seconds_profile:
        raise ValueError("declared per-kind evidence profile required")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for job in system.jobs(plan):
        if job["id"] not in completed:
            groups.setdefault((job["stratum"], job["arm"]), []).append(job)
    for jobs in groups.values():
        members: list[str] = []
        batch_bytes: list[int] = []
        batch_seconds: list[float] = []
        for job in jobs:
            kind = (job["rule"], job["mode"], job["question"]["kind"])
            member_bytes = bytes_profile.get(kind, max(bytes_profile.values()))
            member_seconds = seconds_profile.get(kind, max(seconds_profile.values()))
            if not transport_feasible(
                [member_bytes], [member_seconds], envelope=envelope, reserve_seconds=reserve
            ):
                raise ValueError("declared profile exceeds one attempt transport envelope")
            if members and not transport_feasible(
                [*batch_bytes, member_bytes],
                [*batch_seconds, member_seconds],
                envelope=envelope,
                reserve_seconds=reserve,
            ):
                yield descriptor(plan, members)
                members, batch_bytes, batch_seconds = [], [], []
            members.append(job["id"])
            batch_bytes.append(member_bytes)
            batch_seconds.append(member_seconds)
        if members:
            yield descriptor(plan, members)


def execute_batch(
    stage: Path,
    sha: str,
    batch: dict[str, Any],
    snapshots: dict[str, Path],
    output: Path,
    deadline: float,
    claim: Callable[[str], None],
    checkpoint: Callable[[], None],
) -> dict[str, Any]:
    if (
        type(deadline) not in (int, float)
        or not math.isfinite(deadline)
        or not 0 < deadline - time.monotonic() <= 600
    ):
        raise ValueError("batch finite shared600second deadline required")
    raw = (stage / "system-plan.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("immutable system source plan changed")
    plan = json.loads(raw)
    for name, expected in plan["files"].items():
        if hashlib.sha256((stage / name).read_bytes()).hexdigest() != expected:
            raise ValueError("immutable batch source/input changed")
    if descriptor(plan, batch["members"]) != batch:
        raise ValueError("exact batch identity changed")
    cid = batch["stratum"] + "." + batch["arm"]
    cell = None if batch["arm"] == "untouched" else plan["selected_checkpoints"].get(cid)
    if batch["arm"] != "untouched" and cell is None:
        raise ValueError("audited selected checkpoint unavailable")
    output.mkdir(parents=True, exist_ok=False)
    write = bridge.write
    shared = output / "shared"
    shared.mkdir()
    rows: dict[str, Any] = {}
    bound: Any = None
    fork: Any = None
    before: dict[str, Any] = {}
    completed: list[str] = []
    elapsed: list[float] = []
    sizes: list[int] = []
    primary = None
    started = time.monotonic()
    disposition: dict[str, Any] = dict(
        batch=batch,
        source_plan_sha256=sha,
        completed=[],
        failed=[],
        unstarted=list(batch["members"]),
        model_loads=0,
    )
    write(output / "batch-disposition.json", disposition)
    try:
        verify_runtime(
            plan["lora"], plan["native_source_pins"], shared / "runtime", deadline=deadline
        )
        torch = importlib.import_module("torch")
        before = dict(cpu=torch.get_rng_state().clone(), cuda=torch.cuda.get_rng_state(0).clone())
        sequence.save(shared / "executor-caller-before.safetensors", before)
        fork = torch.random.fork_rng(devices=[0])
        fork.__enter__()
        rows = bridge.load_native_pair(
            plan["binding"],
            canonical(plan["binding"]),
            snapshots,
            shared / "native-pair",
            deadline,
        )
        disposition["model_loads"] = 1
        if cell is not None:
            bound = bind_student(
                rows["draft"],
                plan["lora"],
                cell["training_seed"],
                stage / cell["checkpoint"],
                cell["sha256"],
                shared / "student-binding.json",
                deadline,
            )
            rows["draft"] = bridge.Qwen3Rows(bound.model, "draft", synthetic_validation=False)
        tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
            snapshots["target"], local_files_only=True, trust_remote_code=False
        )
        sources = {k: (stage / v).read_bytes() for k, v in plan["fixture_paths"].items()}
        lookup = {j["id"]: j for j in system.jobs(plan) if j["id"] in batch["members"]}
        for member in batch["members"]:
            current_bytes = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
            if not admitted(deadline, elapsed, sizes, current_bytes):
                break
            claim(member)  # Atomic permanent scientific claim before the first forward.
            disposition["unstarted"].remove(member)
            attempt = output / "attempts" / member
            attempt.mkdir(parents=True, exist_ok=False)
            job = lookup[member]
            write(attempt / "charged-job.json", dict(job=job, charged=True, source_plan_sha256=sha))
            write(output / "batch-disposition.json", disposition)
            checkpoint()
            clock = time.monotonic()
            calls: Any = None
            try:
                messages = job["question"]["messages"]
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                prompt = tokenizer.encode(rendered, add_special_tokens=False)
                if not prompt or len(prompt) + job["max_new_tokens"] > 1024:
                    raise ValueError("system prompt/context ceiling exceeded")
                write(
                    attempt / "prompt.json",
                    dict(messages=messages, rendered=rendered, input_ids=prompt),
                )
                calls = importlib.import_module("cactus_model_diagnostic_runner").Calls(
                    attempt / "charged-forwards", deadline, dict(draft=256, target=512)
                )
                calls.case_id = member
                calls.install(rows)
                result = system.run_loaded(
                    rows, job, prompt, sources, tokenizer, attempt, deadline, production=True
                )
                result["forward_attempts"] = dict(calls.counts)
                write(attempt / "completed-job.json", result)
                completed.append(member)
                elapsed.append(time.monotonic() - clock)
                sizes.append(sum(p.stat().st_size for p in attempt.rglob("*") if p.is_file()))
                disposition["completed"] = list(completed)
                write(output / "batch-disposition.json", disposition)
            except BaseException as error:
                disposition["failed"].append(member)
                write(
                    attempt / "failure.json",
                    dict(error=repr(error), failed_attempt_charged=True, job=job),
                )
                write(output / "batch-disposition.json", disposition)
                raise
            finally:
                if calls is not None:
                    calls.restore()
                checkpoint()  # A completed or failed attempt is durable before any next attempt.
        return dict(
            batch_id=batch["id"],
            completed=completed,
            unstarted=disposition["unstarted"],
            failed=disposition["failed"],
            model_loads=1,
        )
    except BaseException as error:
        primary = error
        write(output / "failure.json", dict(error=repr(error), failed_batch_charged=True))
        raise
    finally:
        bound = None
        rows.clear()

        def cleanup() -> None:
            if fork is not None:
                fork.__exit__(None, None, None)
                torch = importlib.import_module("torch")
                after = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(0))
                sequence.save(shared / "executor-caller-restored.safetensors", after)
                if any(not torch.equal(before[k], after[k]) for k in before):
                    raise ValueError("persistent model-load/attempt RNG restoration differs")
            gc.collect()
            torch = importlib.import_module("torch")
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            bridge.remaining(deadline)
            disposition.update(
                elapsed_seconds=time.monotonic() - started,
                attempt_seconds=elapsed,
                attempt_bytes=sizes,
                cleanup=primary is None,
            )
            write(output / "batch-disposition.json", disposition)
            # Shared native load/source/checkpoint receipts are copied as bytes for independent
            # per-attempt audit. No forward or per-attempt model load is repeated.
            for member in completed:
                attempt = output / "attempts" / member
                shutil.copytree(shared, attempt, dirs_exist_ok=True)
                write(
                    attempt / "launcher-status.json",
                    dict(
                        status="completed_pending_independent_system_audit",
                        job_id=member,
                        cleanup=primary is None,
                    ),
                )
                inventory = [
                    dict(
                        path=p.relative_to(attempt).as_posix(),
                        bytes=p.stat().st_size,
                        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                    )
                    for p in sorted(attempt.rglob("*"))
                    if p.is_file()
                ]
                write(attempt / "terminal-inventory.json", inventory)
            checkpoint()
            bridge.remaining(deadline)

        sequence.preserve(primary, cleanup)


def audit_batch_archive(
    archive: Path,
    plan: dict[str, Any],
    batch: dict[str, Any],
    observation: dict[str, Any],
    pointer: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    inventory = json.loads((archive / "download-manifest.json").read_bytes())
    if {p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()} != {
        r["path"] for r in inventory
    } | {"download-manifest.json"}:
        raise ValueError("full batch archive closure required")
    for row in inventory:
        path = archive / row["path"]
        if path.is_symlink() or not path.resolve().is_relative_to(archive.resolve()):
            raise ValueError("batch archive path escape")
        data = path.read_bytes()
        if (
            len(data) != row.get("size", row.get("bytes"))
            or hashlib.sha256(data).hexdigest() != row["sha256"]
        ):
            raise ValueError("complete batch bytes differ")
    status = json.loads((archive / "launcher-status.json").read_bytes())
    if (
        status["status"] != "completed_pending_independent_system_audit"
        or status["cleanup"] is not True
        or status["batch_id"] != batch["id"]
    ):
        raise ValueError("persistent launcher cleanup/terminal record differs")
    result = observation["call"]["result"]
    disposition = json.loads((archive / "batch-disposition.json").read_bytes())
    if (
        observation["call"]["observation"] != "returned"
        or result["run_id"] != pointer["run_id"]
        or result["batch_id"] != batch["id"]
        or disposition["batch"] != batch
        or disposition["cleanup"] is not True
        or disposition["failed"]
        or result["completed"] != disposition["completed"]
        or result["unstarted"] != disposition["unstarted"]
        or disposition["model_loads"] != 1
        or set(disposition["completed"]) & set(disposition["unstarted"])
        or set(disposition["completed"]) | set(disposition["unstarted"]) != set(batch["members"])
    ):
        raise ValueError("authenticated exact complete/partial batch disposition required")
    if any("failure" in row["path"] for row in inventory):
        raise ValueError("failed persistent chunk remains failed")
    audited = []
    for member in disposition["completed"]:
        attempt = archive / "attempts" / member
        rows = [
            dict(
                path=p.relative_to(attempt).as_posix(),
                bytes=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
            for p in sorted(attempt.rglob("*"))
            if p.is_file()
        ]
        # Derived manifest only; raw remote bytes have already been independently rehashed.
        evidence = dict(
            call=dict(observation="returned", result=dict(job_id=member, run_id=pointer["run_id"]))
        )
        with tempfile.TemporaryDirectory(prefix="subliminal-system-audit-") as temporary:
            view = Path(temporary) / "attempt"
            shutil.copytree(attempt, view)
            bridge.write(view / "download-manifest.json", rows)
            audited.append(system.audit_archive(view, plan, member, evidence, pointer, tokenizer))
    return dict(
        batch_id=batch["id"],
        completed=disposition["completed"],
        unstarted=disposition["unstarted"],
        all_completed_attempts_audited=True,
        per_attempt=audited,
        one_native_pair_load=True,
        full_batch_rehashed=True,
        elapsed_seconds=disposition["elapsed_seconds"],
        attempt_seconds=disposition["attempt_seconds"],
        attempt_bytes=disposition["attempt_bytes"],
        empirical_transfer_proven=False,
    )
