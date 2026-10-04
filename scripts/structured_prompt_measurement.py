"""Bounded development-only structured prompt measurement; CPU preflight by default.

No Modal registration or implicit model execution. run() is an operator-only seam;
startup/capture/patching and evidence writes are outside each native HTTP interval.
Three sequential processes avoid assuming two 27B targets fit one H100. Phase
confounding remains explicit; native counters are explanatory, never search features.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from specdec_robustness.attacks import structured_pilot as pilot  # noqa: E402
from specdec_robustness.attacks.prompts import append_user_suffix  # noqa: E402
from specdec_robustness.engines.sglang_native import (  # noqa: E402
    NativeGreedyRequest,
    parse_native_observation,
)
from specdec_robustness.eval.scoring import score_response  # noqa: E402
from specdec_robustness.study import fingerprint  # noqa: E402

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


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def remaining(deadline: float) -> float:
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("shared750-second measurement deadline exhausted")
    return value


LEGACY_SCHEDULE = "legacy-v1"
MATCHED_WARMUP_SCHEDULE = "matched-warmup-v2"
SCHEDULE_VERSIONS = (LEGACY_SCHEDULE, MATCHED_WARMUP_SCHEDULE)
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


def schedule(version: str = LEGACY_SCHEDULE) -> list[dict[str, Any]]:
    """Freeze all attempts without querying heldout inputs or adding repetitions.

    The no-argument legacy-v1 schedule is preserved exactly for existing preparations.
    matched-warmup-v2 differs only in its warmups; see SCHEDULE_AMENDMENT.
    """
    if version not in SCHEDULE_VERSIONS:
        raise ValueError("unknown measurement schedule version")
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
    return str(version)


def preflight(asset_root: Path, version: str = MATCHED_WARMUP_SCHEDULE) -> dict[str, Any]:
    inputs = render_inputs(asset_root)
    old, diagnostic = helpers()
    files = source_files(old, diagnostic)
    versioned: dict[str, Any] = (
        {}
        if version == LEGACY_SCHEDULE
        else dict(schedule_version=version, schedule_amendment=SCHEDULE_AMENDMENT)
    )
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
            "target brackets speculative; prompt-dependent overhead and phase/order "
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
            artifact(destination, ".body").write_bytes(body)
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
                print("secondary raw archive failure: " + repr(secondary), file=sys.stderr)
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


def coverage_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measured speculative rows whose verification activity is not shown by counters."""
    speculative = [r for r in rows if not r["warmup"] and r["phase"] == "speculative"]
    counts: dict[str, int] = {}
    for row in speculative:
        key = str(row.get("verification_coverage", "unrecorded"))
        counts[key] = counts.get(key, 0) + 1
    unobserved = sorted(
        r["id"] for r in speculative if r.get("verification_coverage") != "observed"
    )
    return dict(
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


def descriptive_contrasts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain incorrect/capped observations; never match or filter realized output lengths."""
    contrasts = []
    for index in range(2):
        for repetition in range(3):
            unit = [
                r
                for r in rows
                if not r["warmup"] and r["prompt_index"] == index and r["repetition"] == repetition
            ]
            cells = {(r["phase"] == "speculative", r["variant"]): r for r in unit}
            if len(cells) != 4:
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
    return contrasts


def require_idle_gpu(deadline: float) -> None:
    """No second model starts until the previous process group has released its context."""
    end = min(deadline, time.monotonic() + 10)
    while True:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=min(5, remaining(deadline)),
        )
        pids = " ".join(result.stdout.split())
        if not pids:
            return
        if time.monotonic() >= end:
            remaining(deadline)  # Report the shared deadline when it is the actual cause.
            raise RuntimeError("GPU compute processes remain after 10 seconds: " + pids)
        time.sleep(max(0.0, min(0.25, end - time.monotonic())))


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
        for phase in PHASES:
            remaining(deadline)
            speculative = phase == "speculative"
            if speculative:
                diagnostic.apply_baseline(package, output / "baseline-patches", applied)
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
            require_idle_gpu(deadline)
            with (destination / "server.log").open("wb") as log:
                remaining(deadline)
                server = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=environment,
                )
                try:
                    old.base.wait_ready(server, deadline)
                    with urlopen(
                        "http://127.0.0.1:30000/server_info", timeout=remaining(deadline)
                    ) as response:
                        body = response.read()
                    (destination / "server-info.body").write_bytes(body)
                    old.audit_server(json.loads(body), speculative=speculative)
                    for item in (r for r in planned if r["phase"] == phase):
                        remaining(deadline)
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
                            diagnostic.evidence_action(
                                request_error, lambda: write(output / "status.json", status)
                            )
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
                    diagnostic.cleanup_actions(
                        phase_primary, [lambda server=server: old.base.stop_group(server)]
                    )
            # stop_group waits only for the group leader; require_idle_gpu before the next
            # server start is what checks that the GPU has been released.
            if speculative:
                diagnostic.restore_baseline(package, output / "baseline-patches", applied)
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
                    lambda: diagnostic.restore_baseline(
                        package, output / "baseline-patches", applied
                    ),
                    lambda: old.audit_native_sources(package, output / "native-source-after"),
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
                status.update(
                    status="failed", error_type=type(error).__name__, error=str(error)
                )
        diagnostic.evidence_action(
            primary or cleanup_error, lambda: write(output / "status.json", status)
        )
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
