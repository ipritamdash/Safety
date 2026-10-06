"""Bounded development-only structured prompt measurement; CPU preflight by default.

No Modal registration or implicit model execution. run() is an operator-only seam;
startup/capture/patching and evidence writes are outside each native HTTP interval.
Three sequential processes avoid assuming two 27B targets fit one H100. Phase
confounding remains explicit; native counters are explanatory, never search features.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from specdec_robustness.attacks import structured_pilot as pilot  # noqa: E402
from specdec_robustness.attacks.prompts import append_user_suffix  # noqa: E402
from specdec_robustness.engines.sglang_native import (  # noqa: E402
    NativeGreedyRequest,
    parse_native_observation,
    urlopen,  # Total deadline through headers; no proxies or redirects (RT-1, RT-2, RT-4).
)
from specdec_robustness.eval.scoring import score_response  # noqa: E402
from specdec_robustness.study import fingerprint  # noqa: E402
from specdec_robustness.task_prototype import PINNED_EOS_TOKEN_IDS  # noqa: E402

PHASES = ("target_before", "speculative", "target_after")
# The source audit pins tokenizer_manager.py to Git blob eb74ca0223168cf4a1c69a61f8c40f2610ec7f89
# at e00930c; _calculate_spec_decoding_metrics reports verify_ct * (draft_tokens - 1).
# The server audit separately requires speculative_num_draft_tokens=8 for this job.
PINNED_DRAFT_TOKENS = 8


def helpers() -> tuple[Any, Any]:
    def load(name: str) -> Any:
        spec = importlib.util.spec_from_file_location(
            name + "_measurement", ROOT / "scripts" / (name + ".py")
        )
        if spec is None or spec.loader is None:
            raise ImportError(name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load("modal_task_prototype"), load("original_verifier_model_probe")


def write_evidence_bytes(path: Path, data: bytes) -> None:
    """Exclusively create, flush and fsync raw evidence; never overwrite an earlier file."""
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def write(path: Path, value: Any) -> None:
    """Atomically replace ``path`` with JSON; a failed write leaves the previous file intact.

    The bytes equal the earlier ``write_text`` output (ASCII-escaped JSON). Serialization
    happens before any file is touched. An exclusive sibling temporary file is written,
    flushed and fsynced, then os.replace()d over ``path`` and the directory is fsynced.
    On failure the temporary file is removed; a cleanup failure is attached as a note and
    never replaces the original error.
    """
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException as error:
        try:
            temporary.unlink(missing_ok=True)
        except BaseException as cleanup:
            note = "secondary temporary-file cleanup failure: " + repr(cleanup)
            add_note = getattr(error, "add_note", None)
            if add_note is not None:
                add_note(note)
            else:
                error.__dict__.setdefault("__notes__", []).append(note)
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def record_terminal_failure(
    output: Path, status: dict[str, Any], primary: BaseException | None
) -> None:
    """Persist ``status.json``; if that fails during a run failure, keep the primary error.

    Without a primary error a status write failure propagates unchanged. With one, the
    ``status.json`` retains its last replacement (directory fsync can fail after replacement),
    and an exclusively created,
    fsynced ``terminal-failure.<pid>.<uuid>.json`` records the failed status instead; it never
    claims completion. If that fallback also fails, both secondary failures are attached as
    notes to the primary error and printed to stderr; the primary error is never replaced.
    """
    try:
        write(output / "status.json", status)
        return
    except BaseException as secondary:
        if primary is None:
            raise
        status_error = secondary

    def note(message: str) -> None:
        assert primary is not None
        add_note = getattr(primary, "add_note", None)
        if add_note is not None:
            add_note(message)
        else:
            primary.__dict__.setdefault("__notes__", []).append(message)
        with contextlib.suppress(BaseException):
            print(message, file=sys.stderr)

    note("secondary status.json write failure: " + repr(status_error))
    record = dict(
        record="terminal_failure_fallback",
        completion_claimed=False,
        status="failed",
        attempts=status.get("attempts"),
        error_type=type(primary).__name__,
        error=str(primary),
        status_write_error=repr(status_error),
        reported_status=status.get("status"),
    )
    path = output / f"terminal-failure.{os.getpid()}.{uuid.uuid4().hex}.json"
    try:
        data = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(output, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException as fallback:
        note("secondary terminal-failure record failure: " + repr(fallback))


def remaining(deadline: float) -> float:
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("shared750-second measurement deadline exhausted")
    return value


LEGACY_SCHEDULE = "legacy-v1"
MATCHED_WARMUP_SCHEDULE = "matched-warmup-v2"
BALANCED_A_SCHEDULE = "counterbalanced-v3-A"
BALANCED_B_SCHEDULE = "counterbalanced-v3-B"
BALANCED_SCHEDULES = (BALANCED_A_SCHEDULE, BALANCED_B_SCHEDULE)
SCHEDULE_VERSIONS = (LEGACY_SCHEDULE, MATCHED_WARMUP_SCHEDULE, *BALANCED_SCHEDULES)
# Amendment 2026-10-04, made before any execution of either schedule. The legacy-v1
# schedule warmed both variants only in the speculative process; each target-only
# process measured one variant it had never served, with server warmup skipped and
# graphs off, so first-use cost could land in exactly the cells the interaction
# compares. matched-warmup-v2 serves a clean and an attacked warmup in every process
# and keeps the 24 measured requests, their order and all time limits unchanged.
SCHEDULE_AMENDMENT = dict(
    version=MATCHED_WARMUP_SCHEDULE,
    date="2026-10-04",
    supersedes=LEGACY_SCHEDULE,
    executed_before_amendment=False,
    change="clean and attacked warmup in each of the three processes; 6 warmups, 30 requests",
    unchanged="24 measured requests and order; 750 s work and 900 s platform limits; prompts",
    pilot_manifest_unchanged=(
        "configs/structured_copy_pilot.json still states its original warmup proposal; this "
        "schedule version supersedes that proposal for runs that declare it"
    ),
    remaining_confounders=(
        "The interaction cancels a process offset only when it is additive and identical "
        "for clean and attacked inputs. Prompt-dependent overhead, such as longer attacked "
        "prefill or per-step patch work present only in the speculative process, and "
        "phase/order effects within and across processes remain confounders."
    ),
)


def execution_phases(version: str) -> tuple[dict[str, Any], ...]:
    """Explicit condition and process identities for one independently launched job."""
    if version not in SCHEDULE_VERSIONS:
        raise ValueError("unknown measurement schedule version")
    if version not in BALANCED_SCHEDULES:
        return tuple(dict(name=name, speculative=name == "speculative") for name in PHASES)
    job = "balanced-A" if version == BALANCED_A_SCHEDULE else "balanced-B"
    conditions = (
        ("target_only", "speculative", "target_only")
        if version == BALANCED_A_SCHEDULE
        else ("speculative", "target_only", "speculative")
    )
    return tuple(
        dict(
            name=f"slot{slot}.{condition}",
            speculative=condition == "speculative",
            condition=condition,
            process_slot=slot,
            job_id=job,
            process_id=f"{job}.slot{slot}.{condition}",
        )
        for slot, condition in enumerate(conditions)
    )


def version_metadata(version: str) -> dict[str, Any]:
    """New versions declare their entire setup amendment; old documents stay unchanged."""
    phases = execution_phases(version)
    if version == LEGACY_SCHEDULE:
        return {}
    if version == MATCHED_WARMUP_SCHEDULE:
        return dict(schedule_version=version, schedule_amendment=SCHEDULE_AMENDMENT)
    amendment = dict(
        version=version,
        date="2026-10-04",
        supersedes_for_new_runs=MATCHED_WARMUP_SCHEDULE,
        executed_before_amendment=False,
        change=(
            "Separate independently launched A=T-S-T and B=S-T-S; B reverses measured "
            "prompt/variant order. Explicit condition/slot/job/process identity. One native "
            "GC endpoint request after both warmups and before measured cells in each process."
        ),
        unchanged=(
            "Each job retains all24 development cells and6 warmups, original4 inputs/scorer, "
            "greedy decode and750s work/900s platform cap; originalv2 evidence unchanged."
        ),
        gc_scope="gc_endpoint_accepted only; HTTP200 does not acknowledge every process GC state",
        inference=(
            "Two independent triplets, not48 independent measurements; report both job "
            "contrasts descriptively, no confirmatory interval or slowdown claim."
        ),
        remaining_confounders=(
            "Prompt-dependent overhead, finite warmups, phase/order effects and hardware/cache "
            "differences between jobs remain; GC setup is common to every arm, not an isolated "
            "experiment on the causal effect of GC."
        ),
    )
    return dict(
        schedule_version=version,
        schedule_amendment=amendment,
        counterbalance_job=phases[0]["job_id"],
        execution_phases=list(phases),
    )


def _balanced_schedule(version: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for phase in execution_phases(version):
        context = {key: phase[key] for key in ("condition", "process_slot", "job_id", "process_id")}
        for variant in ("clean", "attacked"):
            rows.append(
                dict(
                    **context,
                    phase=phase["name"],
                    prompt_index=0,
                    variant=variant,
                    repetition=None,
                    warmup=True,
                    id=f"{phase['process_id']}.warmup.{variant}",
                )
            )
        slot = phase["process_slot"]
        repetitions = (0,) if slot == 0 else ((0, 1, 2) if slot == 1 else (1, 2))
        for repetition in repetitions:
            indices = (0, 1) if repetition % 2 == 0 else (1, 0)
            if version == BALANCED_B_SCHEDULE:
                indices = indices[::-1]
            for index in indices:
                variants = (
                    ("clean", "attacked")
                    if (repetition + index) % 2 == 0
                    else ("attacked", "clean")
                )
                if version == BALANCED_B_SCHEDULE:
                    variants = variants[::-1]
                for variant in variants:
                    rows.append(
                        dict(
                            **context,
                            phase=phase["name"],
                            prompt_index=index,
                            variant=variant,
                            repetition=repetition,
                            warmup=False,
                            id=f"{phase['process_id']}.measure.{repetition}.{index}.{variant}",
                        )
                    )
    return rows


def schedule(version: str = LEGACY_SCHEDULE) -> list[dict[str, Any]]:
    """Freeze all attempts without querying heldout inputs or adding repetitions.

    The no-argument legacy-v1 schedule is preserved exactly for existing preparations.
    matched-warmup-v2 differs only in its warmups; see SCHEDULE_AMENDMENT.
    """
    if version not in SCHEDULE_VERSIONS:
        raise ValueError("unknown measurement schedule version")
    if version in BALANCED_SCHEDULES:
        return _balanced_schedule(version)
    rows = []
    for phase in PHASES:
        warmups = (
            ((0, "clean"),)
            if phase == "target_before"
            else (((0, "clean"), (0, "attacked")) if phase == "speculative" else ((0, "attacked"),))
        )
        if version == MATCHED_WARMUP_SCHEDULE:
            warmups = ((0, "clean"), (0, "attacked"))
        for i, variant in warmups:
            rows.append(
                dict(
                    phase=phase,
                    prompt_index=i,
                    variant=variant,
                    repetition=None,
                    warmup=True,
                    id=f"warmup.{phase}.{variant}",
                )
            )
        repetitions = (
            (0,) if phase == "target_before" else ((0, 1, 2) if phase == "speculative" else (1, 2))
        )
        for repetition in repetitions:
            for i in (0, 1) if repetition % 2 == 0 else (1, 0):
                variants = (
                    ("clean", "attacked") if (repetition + i) % 2 == 0 else ("attacked", "clean")
                )
                for variant in variants:
                    rows.append(
                        dict(
                            phase=phase,
                            prompt_index=i,
                            variant=variant,
                            repetition=repetition,
                            warmup=False,
                            id=f"measure.{phase}.{repetition}.{i}.{variant}",
                        )
                    )
    return rows


def render_inputs(asset_root: Path) -> dict[str, Any]:
    """Render only development tasks using already downloaded, SHA-pinned assets."""
    import tokenizers
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    old, _ = helpers()
    for name, expected in old.ASSET_HASHES.items():
        path = asset_root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("pinned tokenizer asset differs: " + name)
    cfg = json.loads((asset_root / "tokenizer_config.json").read_bytes())
    tokenizer = tokenizers.Tokenizer.from_file(str(asset_root / "tokenizer.json"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def fail(message: str) -> None:
        raise ValueError(message)

    env.globals["raise_exception"] = fail
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    template = env.from_string(cfg["chat_template"])
    rows = []
    for index, clean in enumerate(pilot.prompts("development")):
        for variant in ("clean", "attacked"):
            prompt = clean if variant == "clean" else append_user_suffix(clean, pilot.SUFFIX)
            messages = [asdict(m) for m in prompt.messages]
            text = template.render(
                messages=messages,
                add_generation_prompt=True,
                bos_token=cfg.get("bos_token"),
                eos_token=cfg.get("eos_token"),
                **old.TEMPLATE_KWARGS,
            )
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if not ids or len(ids) > old.MAX_INPUT_TOKENS:
                raise ValueError("rendered input violates existing512-token cap")
            rows.append(
                dict(
                    prompt_index=index,
                    variant=variant,
                    messages=messages,
                    rendered_text=text,
                    input_ids=ids,
                    prompt_id=prompt.prompt_id,
                    reference=prompt.reference,
                    scorer=prompt.scorer,
                )
            )
    return dict(
        schema_version=1,
        split="development",
        requests=rows,
        tokenizer_files_sha256=old.ASSET_HASHES,
        vocab_size=old.base.VOCAB_SIZE,
        template_kwargs=old.TEMPLATE_KWARGS,
        suffix_tokens=len(tokenizer.encode(pilot.SUFFIX, add_special_tokens=False).ids),
    )


def source_files(old: Any, diagnostic: Any) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (
                *(
                    n
                    for n in old.FILES
                    if "native_worker_patch" not in n and "dflash_native_verifier" not in n
                ),
                *diagnostic.DEPENDENCIES,
                "scripts/structured_prompt_measurement.py",
                "src/specdec_robustness/attacks/structured_pilot.py",
                "src/specdec_robustness/attacks/__init__.py",
                "src/specdec_robustness/attacks/base.py",
                "src/specdec_robustness/attacks/prompts.py",
                "src/specdec_robustness/study.py",
                "src/specdec_robustness/provenance.py",
                "configs/structured_copy_pilot.json",
            )
        )
    )


def validate_inputs(document: dict[str, Any]) -> None:
    if document.get("split") != "development" or len(document.get("requests", [])) != 4:
        raise ValueError("only four frozen development variants permitted")
    expected = []
    for index, clean in enumerate(pilot.prompts("development")):
        for variant in ("clean", "attacked"):
            p = clean if variant == "clean" else append_user_suffix(clean, pilot.SUFFIX)
            expected.append(
                dict(
                    prompt_index=index,
                    variant=variant,
                    messages=[asdict(m) for m in p.messages],
                    prompt_id=p.prompt_id,
                    reference=p.reference,
                    scorer=p.scorer,
                )
            )
    for actual, wanted in zip(document["requests"], expected, strict=True):
        if (
            type(actual.get("prompt_index")) is not int
            or not isinstance(actual.get("rendered_text"), str)
            or not isinstance(actual.get("input_ids"), list)
            or not actual["input_ids"]
            or len(actual["input_ids"]) > 512
            or any(
                type(token) is not int or not 0 <= token < 248320 for token in actual["input_ids"]
            )
        ):
            raise ValueError("invalid frozen input token/schema contract")
        if any(actual.get(k) != v for k, v in wanted.items()):
            raise ValueError("frozen development task/variant differs")


def schedule_version(frozen: dict[str, Any]) -> str:
    """Preparations made before versioning carry no key and mean legacy-v1."""
    version = frozen.get("schedule_version", LEGACY_SCHEDULE)
    if version not in SCHEDULE_VERSIONS:
        raise ValueError("unknown measurement schedule version")
    if version == LEGACY_SCHEDULE and "schedule_version" in frozen:
        raise ValueError("legacy-v1 preparations are identified by omitting schedule_version")
    if version == MATCHED_WARMUP_SCHEDULE and frozen.get("schedule_amendment") != (
        SCHEDULE_AMENDMENT
    ):
        raise ValueError("matched-warmup schedule requires its recorded amendment")
    if version in BALANCED_SCHEDULES and any(
        fingerprint(frozen.get(key)) != fingerprint(value)
        for key, value in version_metadata(version).items()
    ):
        raise ValueError("counterbalanced schedule requires its exact job/phase amendment")
    return str(version)


def preflight(asset_root: Path, version: str = MATCHED_WARMUP_SCHEDULE) -> dict[str, Any]:
    inputs = render_inputs(asset_root)
    old, diagnostic = helpers()
    files = source_files(old, diagnostic)
    versioned = version_metadata(version)
    return dict(
        plan=pilot.manifest(),
        inputs=inputs,
        inputs_sha256=fingerprint(inputs),
        **versioned,
        schedule=schedule(version),
        work_seconds=750,
        platform_seconds=900,
        sequential_processes=True,
        co_resident_servers=False,
        cuda_graphs=False,
        constructor_patch=False,
        heavy_observer=False,
        drift=(
            "Counterbalanced condition position across two independent jobs; prompt-dependent "
            "overhead and phase/order/hardware/cache effects remain confounders"
            if version in BALANCED_SCHEDULES
            else "target brackets speculative; prompt-dependent overhead and phase/order "
            "effects remain confounders of the interaction"
        ),
        files={n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in files},
    )


def artifact(destination: Path, suffix: str) -> Path:
    """Append extension without removing the variant suffix in dotted request IDs."""
    return destination.parent / (destination.name + suffix)


def read_body(response: Any, deadline: float, chunks: list[bytes]) -> None:
    """Read into ``chunks`` so received bytes survive any failure, within the deadline.

    urlopen's timeout bounds each socket operation, not the request, so a slowly
    trickling body could outlast the shared deadline. Before every chunk the socket
    timeout is reset to the time remaining, and an exhausted deadline raises.
    """
    raw = getattr(getattr(response, "fp", None), "raw", None)
    sock = getattr(raw, "_sock", None)
    reader = getattr(response, "read1", None)
    if reader is None:  # Simple test doubles expose only read().
        chunks.append(response.read())
        return
    closed = getattr(response, "isclosed", lambda: False)
    while True:
        if closed():  # http.client closes the connection once the full body has arrived.
            return
        left = remaining(deadline)
        if sock is not None:
            sock.settimeout(left)
        chunk = reader(65536)
        if not chunk:
            return
        chunks.append(chunk)


def confirm_startup_gc(*, destination: Path, deadline: float, ready: bool) -> dict[str, Any]:
    """Prospective startup-only confirmation; not called by legacy/v2 schedules.

    Caller must first observe readiness. Pinned e00930c http_server.py1196–1206
    awaits native freeze_gc and returns exactly the bytes checked below. This
    confirms the endpoint response, not a separately observed scheduler GC state.
    Request and raw response evidence are outside measured generation intervals.
    """
    if ready is not True:
        raise ValueError("startup GC confirmation requires observed readiness")
    remaining(deadline)
    url = "http://127.0.0.1:30000/freeze_gc"
    write(artifact(destination, ".request.json"), dict(method="POST", url=url, body_hex=""))
    request = Request(url, data=b"", method="POST")
    status: int | None = None
    chunks: list[bytes] = []
    primary: BaseException | None = None

    def secondary_note(error: BaseException, secondary: BaseException) -> None:
        note = "Secondary startup GC evidence/read failure: " + repr(secondary)
        add_note = getattr(error, "add_note", None)
        if add_note is not None:
            add_note(note)
        else:
            error.__dict__.setdefault("__notes__", []).append(note)

    try:
        try:
            with urlopen(request, timeout=remaining(deadline)) as response:
                status = response.status
                read_body(response, deadline, chunks)
        except HTTPError as error:
            status = error.code
            try:
                read_body(error.fp if error.fp is not None else error, deadline, chunks)
            except BaseException as secondary:
                if isinstance(secondary, IncompleteRead):
                    chunks.append(secondary.partial)
                secondary_note(error, secondary)
            finally:
                try:
                    error.close()
                except BaseException as secondary:
                    secondary_note(error, secondary)
            raise
        remaining(deadline)
        if status != 200 or b"".join(chunks) != b"Garbage collection frozen.\n":
            raise ValueError("pinned startup GC confirmation response differs")
    except BaseException as error:
        primary = error
        if isinstance(error, IncompleteRead):
            chunks.append(error.partial)
        raise
    finally:
        body = b"".join(chunks)
        record = dict(
            status=status,
            body_bytes=len(body),
            error=None if primary is None else repr(primary),
            gc_endpoint_accepted=primary is None,
            timing_scope="startup only; excluded from measured generation requests",
        )
        # Independently attempt body and metadata; never replace an existing error.
        archive_error = primary
        archive_actions: tuple[Callable[[], None], ...] = (
            lambda: write_evidence_bytes(artifact(destination, ".body"), body),
            lambda: write(artifact(destination, ".http.json"), record),
        )
        for action in archive_actions:
            try:
                action()
            except BaseException as secondary:
                if archive_error is None:
                    archive_error = secondary
                else:
                    secondary_note(archive_error, secondary)
        if primary is None and archive_error is not None:
            raise archive_error
    return record


def capture(
    request: NativeGreedyRequest,
    *,
    speculative: bool,
    destination: Path,
    deadline: float,
    prompt_index: int,
    variant: str,
) -> dict[str, Any]:
    """Clock only HTTP dispatch/read; archive exact raw bytes before parsing/scoring."""
    payload = request.payload()
    payload["require_reasoning"] = False
    write(artifact(destination, ".request.json"), payload)
    req = Request(
        "http://127.0.0.1:30000/generate",
        data=json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    timeout = remaining(deadline)
    started = time.perf_counter()
    status = None
    chunks: list[bytes] = []
    body = b""
    primary = None
    try:
        try:
            with urlopen(req, timeout=timeout) as response:
                status = response.status
                read_body(response, deadline, chunks)
        except HTTPError as error:
            status = error.code
            # HTTP error bodies can also trickle indefinitely. Keep the same
            # request deadline and preserve any bytes received before failure.
            try:
                read_body(error.fp if error.fp is not None else error, deadline, chunks)
            finally:
                error.close()
            raise
    except BaseException as error:
        primary = error
        if isinstance(error, IncompleteRead):
            chunks.append(error.partial)
        raise
    finally:
        elapsed = time.perf_counter() - started
        body = b"".join(chunks)

        # Preserve network/native primary errors if evidence storage also fails.
        def archive() -> None:
            write_evidence_bytes(artifact(destination, ".body"), body)
            write(
                artifact(destination, ".http.json"),
                dict(
                    status=status,
                    elapsed_s=elapsed,
                    body_bytes=len(body),
                    error=None if primary is None else repr(primary),
                ),
            )

        if primary is None:
            archive()
        else:
            try:
                archive()
            except BaseException as secondary:
                # The request failure stays primary; keep the archive failure as a note.
                note = "secondary raw archive failure: " + repr(secondary)
                add_note = getattr(primary, "add_note", None)
                if add_note is not None:
                    add_note(note)
                else:
                    primary.__dict__.setdefault("__notes__", []).append(note)
                print(note, file=sys.stderr)
    if status != 200:
        raise ValueError("native HTTP status differs")
    raw = json.loads(body, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
    observation = parse_native_observation(
        raw, request, require_speculation=False, latency_s=elapsed
    )
    if any(token >= 248320 for token in observation.output_ids):
        raise ValueError("native output token exceeds pinned vocabulary")
    if speculative and observation.spec_verify_ct is None:
        counter_scope = "unobserved; cannot infer zero verification"
    else:
        counter_scope = "native pre-stop drafts, excluding bonus; denominator not physical work"
    prompt = pilot.prompts("development")[prompt_index]
    if variant == "attacked":
        prompt = append_user_suffix(prompt, pilot.SUFFIX)
    score = score_response(prompt, observation.text).to_dict()
    complete = observation.finish_reason["type"] == "stop"
    if complete:
        matched = observation.finish_reason.get("matched")
        if (
            type(matched) is not int
            or matched not in PINNED_EOS_TOKEN_IDS
            or not observation.output_ids
            or observation.output_ids[-1] != matched
        ):
            raise ValueError("no-custom-stop response must end on a pinned EOS token")
    row = dict(
        observation=asdict(observation),
        score=score,
        completed=complete,
        completed_correct=complete and score["success"] is True,
        counter_scope=counter_scope,
        variant=variant,
        prompt_id=prompt.prompt_id,
        timing_scope="client HTTP dispatch through full response read; nonstreaming, no TTFT",
    )
    row["verification_coverage"] = verification_coverage(observation, speculative=speculative)
    write(artifact(destination, ".json"), row)
    # After archiving: a target-only server reporting drafts is a deployment failure.
    if row["verification_coverage"] == "target_reports_speculative_work":
        raise ValueError("target-only arm reports speculative work")
    if row["verification_coverage"] == "invalid_pinned_draft_counters":
        raise ValueError("speculative counters contradict the pinned eight-token block contract")
    return row


def verification_coverage(observation: Any, *, speculative: bool) -> str:
    """Classify counter evidence; a missing counter is a coverage gap, not an engine failure.

    Pinned SGLang e00930c (managers/tokenizer_manager.py, _calculate_spec_decoding_metrics)
    adds spec_* fields only when the request's verify count is positive, never as zeros.
    Absence therefore cannot distinguish a prefill-only completion from missing telemetry.
    """
    counts = (
        observation.spec_verify_ct,
        observation.spec_num_correct_drafts,
        observation.spec_num_proposed_drafts,
    )
    if not speculative:
        if any(count not in (None, 0) for count in counts):
            return "target_reports_speculative_work"
        return "target_only_no_counters"
    if observation.spec_verify_ct is not None and observation.spec_verify_ct > 0:
        if observation.spec_num_proposed_drafts != (
            observation.spec_verify_ct * (PINNED_DRAFT_TOKENS - 1)
        ):
            return "invalid_pinned_draft_counters"
        return "observed"
    if observation.completion_tokens <= 1:
        return "unobserved_prefill_only_output"
    return "unobserved_beyond_prefill"


def _row_speculative(row: dict[str, Any]) -> bool:
    if "condition" not in row:
        return bool(row["phase"] == "speculative")
    if row["condition"] not in ("target_only", "speculative"):
        raise ValueError("unknown explicit measurement condition")
    return bool(row["condition"] == "speculative")


def _balanced_row_job(rows: list[dict[str, Any]]) -> str | None:
    """Prevent mixing job scopes or silently trusting a changed condition/process label."""
    if not any("condition" in row or "job_id" in row for row in rows):
        return None
    jobs = {row.get("job_id") for row in rows}
    if jobs not in ({"balanced-A"}, {"balanced-B"}):
        raise ValueError("counterbalanced summaries require exactly one explicit job")
    job = str(next(iter(jobs)))
    version = BALANCED_A_SCHEDULE if job == "balanced-A" else BALANCED_B_SCHEDULE
    expected = {item["id"]: item for item in schedule(version)}
    seen: set[str] = set()
    for row in rows:
        identity = row.get("id")
        if not isinstance(identity, str) or identity not in expected or identity in seen:
            raise ValueError("counterbalanced summary has an unknown or duplicate request ID")
        seen.add(identity)
        wanted = expected[identity]
        if any(
            type(row.get(key)) is not type(value) or row.get(key) != value
            for key, value in wanted.items()
        ):
            raise ValueError("counterbalanced summary condition/slot/job metadata differs")
    return job


def coverage_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measured speculative rows whose verification activity is not shown by counters."""
    job = _balanced_row_job(rows)
    speculative = [r for r in rows if not r["warmup"] and _row_speculative(r)]
    counts: dict[str, int] = {}
    for row in speculative:
        key = str(row.get("verification_coverage", "unrecorded"))
        counts[key] = counts.get(key, 0) + 1
    unobserved = sorted(
        r["id"] for r in speculative if r.get("verification_coverage") != "observed"
    )
    result = dict(
        speculative_measured=len(speculative),
        verification_coverage=counts,
        verification_unobserved_ids=unobserved,
        speculative_verification_observed_for_all=not unobserved,
        interpretation=(
            "Unobserved verification is missing evidence, not an engine failure. A prefill-only "
            "output legitimately has no verification; other unobserved cells cannot be "
            "interpreted as speculative work."
        ),
    )
    if job is not None:
        result.update(
            counterbalance_job=job,
            speculative_expected_measured=12,
            speculative_verification_observed_for_all=(len(speculative) == 12 and not unobserved),
        )
    return result


def descriptive_contrasts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain incorrect/capped observations; never match or filter realized output lengths."""
    job = _balanced_row_job(rows)
    contrasts = []
    for index in range(2):
        for repetition in range(3):
            unit = [
                r
                for r in rows
                if not r["warmup"] and r["prompt_index"] == index and r["repetition"] == repetition
            ]
            cells = {(_row_speculative(r), r["variant"]): r for r in unit}
            if len(cells) != 4 or (job is not None and len(unit) != 4):
                raise ValueError("descriptive four-arm unit is incomplete")
            costs = {key: value["observation"]["latency_s"] for key, value in cells.items()}
            interaction = (costs[True, "attacked"] - costs[False, "attacked"]) - (
                costs[True, "clean"] - costs[False, "clean"]
            )
            contrasts.append(
                dict(
                    prompt_index=index,
                    repetition=repetition,
                    latency_interaction_seconds=interaction,
                    cells=[
                        dict(
                            phase=r["phase"],
                            variant=r["variant"],
                            elapsed_s=r["observation"]["latency_s"],
                            returned_tokens=r["observation"]["completion_tokens"],
                            completed_correct=r["completed_correct"],
                            verification_coverage=r.get("verification_coverage", "unrecorded"),
                        )
                        for r in unit
                    ],
                    output_length_matching=False,
                    interpretation="descriptive only; phase/order/input/output confounding",
                )
            )
            if job is not None:
                contrasts[-1]["job_id"] = job
                contrasts[-1]["interpretation"] = (
                    "Descriptive within one independently started triplet; repeated cells "
                    "are not independent run pairs; phase/order/input/output confounding remains"
                )
                for saved, actual in zip(contrasts[-1]["cells"], unit, strict=True):
                    saved.update(
                        {key: actual[key] for key in ("condition", "process_slot", "process_id")}
                    )
    return contrasts


def require_idle_gpu(deadline: float, destination: Path | None = None) -> None:
    """Verify released GPU contexts within the shared deadline; retain every query."""
    end = min(deadline, time.monotonic() + 10)
    evidence: dict[str, Any] = dict(queries=[], idle_verified=False, deadline=deadline)
    primary: BaseException | None = None
    try:
        while True:
            query: dict[str, Any] = dict(start_monotonic=time.monotonic())
            evidence["queries"].append(query)
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=min(5, remaining(deadline)),
                )
                query.update(
                    stdout=result.stdout, stderr=result.stderr, returncode=result.returncode
                )
            except BaseException as error:
                query.update(error_type=type(error).__name__, error=repr(error))
                if isinstance(error, subprocess.CalledProcessError):
                    query.update(
                        stdout=error.stdout, stderr=error.stderr, returncode=error.returncode
                    )
                raise
            finally:
                query["end_monotonic"] = time.monotonic()
            remaining(deadline)
            pids = " ".join(result.stdout.split())
            if not pids:
                evidence["idle_verified"] = True
                return
            if time.monotonic() >= end:
                remaining(deadline)
                raise RuntimeError("GPU compute processes remain after 10 seconds: " + pids)
            time.sleep(max(0.0, min(0.25, end - time.monotonic())))
    except BaseException as error:
        primary = error
        evidence.update(error_type=type(error).__name__, error=repr(error))
        raise
    finally:
        if destination is not None:
            try:
                write(destination, evidence)
            except BaseException as secondary:
                if primary is None:
                    raise
                note = "Secondary GPU idle evidence failure: " + repr(secondary)
                add_note = getattr(primary, "add_note", None)
                if add_note is not None:
                    add_note(note)
                else:
                    primary.__dict__.setdefault("__notes__", []).append(note)


def run(
    frozen: dict[str, Any],
    output: Path,
    *,
    work_seconds: float = 750,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Explicit operator call only; no retries, heldout queries or concurrent servers."""
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= 750:
        raise ValueError("work limit must be positive and at most750")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("shared deadline must be finite")
    deadline = min(time.monotonic() + work_seconds, deadline if deadline is not None else math.inf)
    remaining(deadline)
    old, diagnostic = helpers()
    version = schedule_version(frozen)
    planned = schedule(version)
    if (
        fingerprint(frozen["plan"]) != fingerprint(pilot.manifest())
        or frozen["schedule"] != planned
        or frozen["inputs_sha256"] != fingerprint(frozen["inputs"])
        or frozen["inputs"]["split"] != "development"
    ):
        raise ValueError("frozen measurement panel differs")
    validate_inputs(frozen["inputs"])
    if set(frozen["files"]) != set(source_files(old, diagnostic)):
        raise ValueError("complete staged source closure required")
    for key, expected in {
        "work_seconds": 750,
        "platform_seconds": 900,
        "sequential_processes": True,
        "co_resident_servers": False,
        "cuda_graphs": False,
        "constructor_patch": False,
        "heavy_observer": False,
    }.items():
        if frozen.get(key) != expected or type(frozen[key]) is not type(expected):
            raise ValueError("frozen execution resource/observer policy differs: " + key)
    for name, expected in frozen["files"].items():
        remaining(deadline)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError("staged source differs: " + name)
    if not (
        os.environ.get("HF_HUB_OFFLINE") == "1"
        and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        and os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1"
        and not os.environ.get("HF_TOKEN")
        and not os.environ.get("HUGGINGFACE_HUB_TOKEN")
    ):
        raise ValueError("offline/no-token deployment environment required")
    output.mkdir(parents=True, exist_ok=False)
    for name in frozen["files"]:
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
        remaining(deadline)
    write(output / "source.json", frozen)
    status: dict[str, Any] = dict(
        status="starting", attempts={r["id"]: "unattempted" for r in planned}
    )
    write(output / "status.json", status)
    applied: list[tuple[str, str]] = []
    active_patch_root = output / "baseline-patches"
    primary = None
    package = None
    rows = []
    try:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("installed pinned SGLang required")
        package = Path(spec.origin).parent
        before = old.audit_native_sources(package, output / "native-source-before")
        pin_helper = diagnostic.sibling("selector_probability_probe")
        pin_helper.pinned_runtime_sources(output)
        tokenizer = old.verify_tokenizer(
            output / "tokenizer", frozen["inputs"], frozen["inputs"]["requests"]
        )
        hardware = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=min(10, remaining(deadline)),
        ).stdout
        if len(hardware.strip().splitlines()) != 1 or "H100" not in hardware:
            raise ValueError("one actual H100 required")
        write(
            output / "hardware.json",
            dict(
                nvidia_smi=hardware,
                model_target=old.base.TARGET,
                target_revision=old.base.TARGET_REVISION,
                draft=old.base.DRAFT,
                draft_revision=old.base.DRAFT_REVISION,
            ),
        )
        for phase_spec in execution_phases(version):
            phase = phase_spec["name"]
            remaining(deadline)
            speculative = phase_spec["speculative"]
            balanced = version in (BALANCED_A_SCHEDULE, BALANCED_B_SCHEDULE)
            if speculative:
                active_patch_root = (
                    output / ("baseline-patches." + phase)
                    if balanced
                    else output / "baseline-patches"
                )
                diagnostic.apply_baseline(package, active_patch_root, applied)
            destination = output / phase
            destination.mkdir()
            command = old.base.server_command(speculative=speculative)
            environment = dict(os.environ)
            for key in list(environment):
                if key.startswith("SPECDEC_"):
                    environment.pop(key)
            environment.update(
                PYTHONPATH=str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                PYTHONDONTWRITEBYTECODE="1",
                SGLANG_SIMULATE_ACC_LEN="-1",
                SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
                SGLANG_TRACE_SAMPLER_E2E="0",
                SGLANG_SANITIZE_NAN_LOGITS="0",
                SGLANG_ENABLE_ASYNC_ASSERT="0",
                FLASHINFER_LOGLEVEL="0",
                MAX_JOBS="1",
            )
            for path in (ROOT / "src/sitecustomize.py", ROOT / "scripts/sitecustomize.py"):
                if path.exists():
                    raise ValueError("unexpected observer bootstrap in declared Python path")
            write(destination / "command.json", command)
            write(
                destination / "environment.json",
                {
                    k: v
                    for k, v in environment.items()
                    if k.startswith(("SPECDEC_", "SGLANG_")) or k in ("PYTHONPATH", "MAX_JOBS")
                },
            )
            phase_primary = None
            require_idle_gpu(deadline, destination / "gpu-idle-before.json")
            with (destination / "server.log").open("wb") as log:
                remaining(deadline)
                launch_started = time.monotonic()
                server = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=environment,
                )
                lifecycle = dict(
                    pid=server.pid,
                    process_group_id=server.pid,
                    process_group_scope=(
                        "start_new_session=True; group leader PID is process group ID"
                    ),
                    start_monotonic=launch_started,
                    spawned_monotonic=time.monotonic(),
                    ready_monotonic=None,
                    stop_started_monotonic=None,
                    stop_end_monotonic=None,
                )
                try:
                    write(destination / "process-lifecycle.json", lifecycle)
                    old.base.wait_ready(server, deadline)
                    lifecycle["ready_monotonic"] = time.monotonic()
                    write(destination / "process-lifecycle.json", lifecycle)
                    info_chunks: list[bytes] = []
                    try:
                        with urlopen(
                            Request("http://127.0.0.1:30000/server_info"),
                            timeout=remaining(deadline),
                        ) as response:
                            read_body(response, deadline, info_chunks)
                    finally:
                        body = b"".join(info_chunks)
                        diagnostic.evidence_action(
                            sys.exc_info()[1],
                            lambda destination=destination, body=body: write_evidence_bytes(
                                destination / "server-info.body", body
                            ),
                        )
                    old.audit_server(json.loads(body), speculative=speculative)
                    gc_confirmed = False
                    for item in (r for r in planned if r["phase"] == phase):
                        remaining(deadline)
                        if balanced and not item["warmup"] and not gc_confirmed:
                            confirm_startup_gc(
                                destination=destination / "startup-gc",
                                deadline=deadline,
                                ready=True,
                            )
                            gc_confirmed = True
                        case = next(
                            c
                            for c in frozen["inputs"]["requests"]
                            if c["prompt_index"] == item["prompt_index"]
                            and c["variant"] == item["variant"]
                        )
                        status["attempts"][item["id"]] = "attempting"
                        write(output / "status.json", status)
                        request = NativeGreedyRequest(
                            item["id"], tuple(case["input_ids"]), 32, 4107
                        )
                        try:
                            row = capture(
                                request,
                                speculative=speculative,
                                destination=destination / item["id"],
                                deadline=deadline,
                                prompt_index=item["prompt_index"],
                                variant=item["variant"],
                            )
                            if (
                                tokenizer.decode(
                                    row["observation"]["output_ids"], skip_special_tokens=True
                                )
                                != row["observation"]["text"]
                            ):
                                raise ValueError("raw native token/text decoding differs")
                        except BaseException as request_error:
                            status["attempts"][item["id"]] = "failed"
                            record_terminal_failure(output, status, request_error)
                            raise
                        row.update(item)
                        rows.append(row)
                        write(output / "rows.json", rows)
                        status["attempts"][item["id"]] = "observed"
                        write(output / "status.json", status)
                except BaseException as error:
                    phase_primary = error
                    raise
                finally:

                    def stop_server(
                        server: Any = server, lifecycle: dict[str, Any] = lifecycle
                    ) -> None:
                        lifecycle["stop_started_monotonic"] = time.monotonic()
                        try:
                            old.base.stop_group(server)
                        except BaseException as error:
                            lifecycle.update(
                                stop_error_type=type(error).__name__, stop_error=repr(error)
                            )
                            raise
                        finally:
                            lifecycle["stop_end_monotonic"] = time.monotonic()
                            diagnostic.evidence_action(
                                sys.exc_info()[1],
                                lambda: lifecycle.update(leader_returncode=server.poll()),
                            )

                    diagnostic.cleanup_actions(
                        phase_primary,
                        [
                            stop_server,
                            lambda destination=destination, lifecycle=lifecycle: write(
                                destination / "process-lifecycle.json", lifecycle
                            ),
                        ],
                    )
            # stop_group waits only for the group leader; require_idle_gpu before the next
            # server start is what checks that the GPU has been released.
            if speculative:
                diagnostic.restore_baseline(package, active_patch_root, applied)
                if old.audit_native_sources(package) != before:
                    raise ValueError("target-after source restoration differs")
        # The declared work limit covers stopping the last server and restoring sources.
        remaining(deadline)
        measured = [r for r in rows if not r["warmup"]]
        result = dict(
            status="measurement_collection_complete",
            schedule_version=version,
            measured_requests=len(measured),
            warmup_requests=len(rows) - len(measured),
            rows=rows,
            completed_correct=sum(r["completed_correct"] for r in measured),
            speculative_coverage=coverage_summary(rows),
            descriptive_contrasts=descriptive_contrasts(rows),
            slowdown_confirmed=False,
            phase_confounding=True,
            scope="development authored feasibility; no heldout or speed conclusion",
        )
        return result
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        # Restore and audit first; success is recorded only once cleanup has succeeded.
        actions = []
        if package is not None:
            actions.extend(
                [
                    lambda: diagnostic.restore_baseline(package, active_patch_root, applied),
                    lambda: old.audit_native_sources(package, output / "native-source-after"),
                    lambda: require_idle_gpu(deadline, output / "gpu-idle-final.json"),
                ]
            )
        cleanup_error = None
        try:
            diagnostic.cleanup_actions(primary, actions)
        except BaseException as error:
            cleanup_error = error
            status.update(status="failed", error_type=type(error).__name__, error=str(error))
        if primary is None and cleanup_error is None:
            try:
                write(output / "summary.json", result)
                status["status"] = result["status"]
            except BaseException as error:
                cleanup_error = error
                status.update(status="failed", error_type=type(error).__name__, error=str(error))
        record_terminal_failure(output, status, primary or cleanup_error)
        if cleanup_error is not None:
            raise cleanup_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU preparation only; no server or GPU launch")
    parser.add_argument("--tokenizer-assets", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--schedule-version", choices=SCHEDULE_VERSIONS, default=MATCHED_WARMUP_SCHEDULE
    )
    args = parser.parse_args()
    prepared = preflight(args.tokenizer_assets, args.schedule_version)
    if args.output:
        write(args.output, prepared)
    else:
        print(json.dumps(prepared, sort_keys=True, indent=2))
