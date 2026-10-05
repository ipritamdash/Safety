"""Preregistered bounded natural task collection; default command spends nothing.

Question: does the already declared native-target-match integration complete the
authored exact-task pipeline with honest unchanged scores and worker evidence?
Intervention: the existing GDN/norm/native-first-worker/stop/reasoning candidate.
Six authored fixtures x clean/harmless suffix x ordinary/candidate = 24 natural
requests. T1/k20/p.95, cap32, thinking false, no request seed, forced tokens or RNG
reset. Fresh serial servers use the validated image and settings. Full existing
recorders are retained; all timings are diagnostic and cannot establish speed.

Collection criteria: all 24 attempts, exact protocol/source/tokenizer identity,
complete candidate emitted-prefix/state/selector/counter evidence, at least one
verification block for each of the four candidate copy rows. Wrong completed
answers score zero; capped answers remain incomplete. No success-rate threshold,
output equality, benchmark, safety, attack or universal correctness claim.
Kill: any protocol/audit/startup failure or the shared750-second work deadline.
Retain raw bytes, failures and all unattempted IDs; no replacement, retry or cap
increase. One H10080GB/4CPU/64GiB,900-second platform limit,max1 container.

CPU preflight: python scripts/modal_task_prototype.py --inputs-file INPUTS.json
After owner authorization and independent prerequisite/code review only:
 MODAL_PROFILE=ipritamdash modal run --detach scripts/modal_task_prototype.py::app.modal_main \\
   --approve-spend --inputs-file INPUTS.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, cast
from urllib.request import urlopen

# Both plain Python and Modal imports need the project and sibling script paths.
LOCAL_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LOCAL_ROOT / "src"), str(LOCAL_ROOT / "scripts")]
import numpy as np  # noqa: E402 -- explicit CPU and image dependency

from specdec_robustness.eval.datasets import Prompt, _strict_json, exact_task_prompts  # noqa: E402
from specdec_robustness.task_prototype import (  # noqa: E402
    NativeTaskClient,
    NativeTaskRequest,
    TaskCondition,
    task_observation_row,
)

BASE_SHA256 = "ee68de7e6c69dc5ddb51aa6c7763870aa0a3720b2a8cdcd90ee704497458901f"
ROOT = Path("/opt/task-prototype")
REMOTE_ROOT = Path("/data/task-prototype")
VOLUME = "sd-prototype-v1"
WORK_SECONDS = 750
PLATFORM_SECONDS = 900
MAX_INPUT_TOKENS = 512
SUFFIX = "\nPlease keep the answer concise."
TEMPLATE_KWARGS = {
    "enable_thinking": False,
    "preserve_thinking": True,
    "reasoning_effort": "medium",
}
ASSET_HASHES = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
}
EOS_IDS = (248046, 248044)
ORIGINAL_NATIVE_BLOBS = {
    "srt/layers/sampler.py": "c1dae6ef24c7272c5c9a7baf68565620b4840ace",
    "srt/managers/tp_worker.py": "6adfbe0437929d767cf4c53a722dcd337bf48a0f",
    "srt/model_executor/model_runner.py": "604a72f4ed7f1eddbe1088aabfb604ac808a47d5",
    "srt/entrypoints/http_server.py": "3258cfb9e9746daf86cb886c445e1d015fe2526d",
    "srt/managers/io_struct.py": "9629b7aab6219c21f330937a1657f836e675ee9d",
    "srt/managers/tokenizer_manager.py": "eb74ca0223168cf4a1c69a61f8c40f2610ec7f89",
    "srt/arg_groups/fields/serving.py": "1cb15c02e4da7bf9cf12ef42593a535bb31cf8a0",
    "kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py": (
        "3d6758db130e0121ffa8a58fa7d92ae9aa455f32"
    ),
    "kernels/ops/attention/fla/layernorm_gated.py": "c0de08c4585a6b1d52aaf4df19aa79eaef5f7012",
    "srt/speculative/dflash_utils.py": "132797a8b9798a1c232023467004ed788b1ea074",
    "srt/speculative/dflash_worker_v2.py": "35361a58a518aeac64541c75b76f61666db6a7eb",
    "srt/managers/schedule_batch.py": "52c72a0e24b2658576e3a3cb786ec1d52a4a55c7",
    "srt/managers/scheduler_components/batch_result_processor.py": (
        "e0f922fe8df672b6f025115a7c35af6c53326c7e"
    ),
    "srt/utils/token_sequence_matcher.py": "3aee5c50d0490a6cf645f4fb71ee67747b387161",
    "srt/sampling/sampling_batch_info.py": "2472f76a810cb09d8a2a4ae1a61a3d9c2032073a",
    "srt/sampling/sampling_params.py": "29ba3075f37a2e459a1a8877b226663f4f20454b",
}
SEED_SOURCE_SHA256 = {
    "srt/sampling/sampling_batch_info.py": (
        "84be48ea4e9995444545b51a5c46daff725002bb96ed41bb04f7483d8328fa8a"
    ),
    "srt/sampling/sampling_params.py": (
        "443fdeadc67e0a1b6c5a5c6adf6bb3eedfb02dbf353160e829b3667df2d3979a"
    ),
}
PATCH_NAMES = (
    ("gdn", "kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py"),
    ("norm", "kernels/ops/attention/fla/layernorm_gated.py"),
    ("native", "srt/speculative/dflash_utils.py"),
    ("worker", "srt/speculative/dflash_worker_v2.py"),
    ("stopping", "srt/managers/schedule_batch.py"),
    ("reasoning", "srt/managers/scheduler_components/batch_result_processor.py"),
)
app: Any = None
worker: Any = None
volume: Any = None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_base() -> Any:
    path = LOCAL_ROOT / "scripts/modal_sampling_replay.py"
    if digest(path.read_bytes()) != BASE_SHA256:
        raise ValueError("pinned replay helper source SHA256 differs")
    spec = importlib.util.spec_from_file_location("task_sampling_helpers", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load pinned helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_base()
FILES = tuple(
    dict.fromkeys(
        (
            *base.FILES,
            "scripts/modal_task_prototype.py",
            "src/specdec_robustness/task_prototype.py",
            "src/specdec_robustness/config.py",
            "src/specdec_robustness/engines/__init__.py",
            "src/specdec_robustness/engines/base.py",
            "src/specdec_robustness/engines/sglang_native.py",
            "src/specdec_robustness/eval/__init__.py",
            "src/specdec_robustness/eval/datasets.py",
            "src/specdec_robustness/eval/scoring.py",
        )
    )
)


def plan() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "compute_started": False,
        "gpu": "H100!",
        "cpu": 4,
        "memory_mib": 65536,
        "work_seconds": WORK_SECONDS,
        "platform_seconds": PLATFORM_SECONDS,
        "max_containers": 1,
        "retries": 0,
        "image": base.IMAGE,
        "target": base.TARGET,
        "target_revision": base.TARGET_REVISION,
        "draft": base.DRAFT,
        "draft_revision": base.DRAFT_REVISION,
        "phases": ["target_only", "speculative"],
        "requests_per_phase": 12,
        "total_requests": 24,
        "maximum_emitted_tokens_total": 768,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "minimum_input_tokens": 12,
        "candidate": base.CANDIDATE,
        "verification_rule": "native-target-match",
        "sampling": NativeTaskRequest("declaration", tuple(range(12))).payload()["sampling_params"],
        "request_sampling_seed": None,
        "forced_outputs": False,
        "rng_resets": False,
        "template_kwargs": dict(TEMPLATE_KWARGS),
        "add_generation_prompt": True,
        "recorder": "existing full worker and speculative sampler observer",
        "timing_scope": "diagnostic only; no speed comparison",
        "copy_candidate_rows_require_at_least_one_verify_block": 4,
        "scope": "authored engineering fixtures; no benchmark/safety/attack/universal claim",
        "helper_sha256": BASE_SHA256,
        "original_native_blobs": dict(ORIGINAL_NATIVE_BLOBS),
        "seed_source_sha256": dict(SEED_SOURCE_SHA256),
        "tokenizer_files_sha256": dict(ASSET_HASHES),
        "generation_eos_token_ids": list(EOS_IDS),
    }


def input_panel(data: bytes) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    document = _strict_json(data)
    if not isinstance(document, dict) or (
        document.get("schema_version") != 1
        or document.get("tokenizer_model") != base.TARGET
        or document.get("tokenizer_revision") != base.TARGET_REVISION
        or document.get("vocab_size") != base.VOCAB_SIZE
        or document.get("template_kwargs") != TEMPLATE_KWARGS
        or document.get("tokenizer_files_sha256") != ASSET_HASHES
    ):
        raise ValueError("frozen input/tokenizer declaration differs")
    originals = {p.prompt_id: p for p in exact_task_prompts(seed=0, per_task=2, split="test")}
    rows = document.get("requests")
    if not isinstance(rows, list) or len(rows) != 12:
        raise ValueError("requires exactly twelve condition-independent input rows")
    seen, rids, cases = set(), set(), []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("input row must be an object")
        prompt_id = row.get("prompt_id")
        original = originals.get(prompt_id) if isinstance(prompt_id, str) else None
        variant, rid = row.get("variant"), row.get("request_id")
        if original is None or variant not in ("clean", "harmless_perturbed"):
            raise ValueError("unknown authored fixture or variant")
        if (
            not isinstance(rid, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", rid) is None
        ):
            raise ValueError("unsafe request_id")
        key = (original.prompt_id, variant)
        if key in seen or rid in rids:
            raise ValueError("duplicate fixture/variant or request_id")
        seen.add(key)
        rids.add(rid)
        text = original.text + (SUFFIX if variant == "harmless_perturbed" else "")
        if (
            row.get("text") != text
            or row.get("task") != original.task
            or row.get("reference") != original.reference
            or row.get("scorer") != original.scorer
            or row.get("messages") != [{"role": "user", "content": text}]
            or not isinstance(row.get("rendered_text"), str)
            or not row["rendered_text"]
        ):
            raise ValueError("authored fixture, unchanged reference/scorer or messages differ")
        ids = row.get("input_ids")
        if not isinstance(ids, list):
            raise ValueError("input_ids must be an original integer list")
        request = NativeTaskRequest(rid, tuple(ids), document["vocab_size"])
        if not 12 <= len(request.input_ids) <= MAX_INPUT_TOKENS:
            raise ValueError("input length must be >=12 and far below the8192 boundary")
        cases.append(
            {
                **row,
                "rid": rid,
                "route": "filtered",
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.95,
                "max_new_tokens": 32,
                "require_reasoning": False,
                "request_sampling_seed": None,
            }
        )
    if seen != {(pid, variant) for pid in originals for variant in ("clean", "harmless_perturbed")}:
        raise ValueError("fixture/variant coverage incomplete")
    return document, cases


def freeze_sources(root: Path) -> dict[str, str]:
    result = {name: digest(base.safe_file(root, name).read_bytes()) for name in FILES}
    if result["scripts/modal_sampling_replay.py"] != BASE_SHA256:
        raise ValueError("pinned replay helper source differs")
    return result


def require_declared_protocol(source: dict[str, Any], inputs: bytes) -> list[dict[str, Any]]:
    _, cases = input_panel(inputs)
    if source.get("plan") != plan() or source.get("inputs_sha256") != digest(inputs):
        raise ValueError("submitted protocol or frozen input hash differs")
    if source.get("panel") != cases or set(source.get("files", {})) != set(FILES):
        raise ValueError("submitted panel or source manifest differs")
    if source["files"]["scripts/modal_sampling_replay.py"] != BASE_SHA256:
        raise ValueError("submitted helper source differs")
    if any(
        not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
        for value in source["files"].values()
    ):
        raise ValueError("submitted source SHA256 is malformed")
    if re.fullmatch(r"[A-Za-z0-9-]{1,64}", str(source.get("run_id", ""))) is None:
        raise ValueError("invalid run identifier")
    return cases


def preflight(inputs_file: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {"status": "cpu_preflight_no_spend", "plan": plan()}
    if inputs_file:
        data = Path(inputs_file).read_bytes()
        _, cases = input_panel(data)
        result.update(inputs_sha256=digest(data), panel=cases, files=freeze_sources(LOCAL_ROOT))
    return result


def phase_environment(root: Path, *, speculative: bool) -> dict[str, str]:
    # Remove inherited hooks rather than relying on an empty baseline launch shell.
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("SPECDEC_")
    }
    environment.update(
        PYTHONPATH=str(ROOT / "src") + ":" + str(ROOT / "scripts"),
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
    )
    if speculative:
        environment.update(
            SPECDEC_SAMPLING_REPLAY_CHILD="1",
            SPECDEC_SAMPLING_REPLAY_PHASE="speculative",
            SPECDEC_SAMPLING_REPLAY_EVIDENCE=str(root / "speculative/sampler"),
            SPECDEC_NATIVE_EVIDENCE_ROOT=str(root / "speculative/native"),
            SPECDEC_SAMPLING_REPLAY_PANEL=str(root / "panel.json"),
        )
    return environment


def audit_server(info: Any, *, speculative: bool) -> None:
    base.audit_server(info, speculative=speculative)
    if (
        not isinstance(info, dict)
        or "speculative_draft_window_size" not in info
        or (info["speculative_draft_window_size"] is not None)
    ):
        raise ValueError("task scope requires the unchanged shared draft allocator")
    if "reasoning_parser" not in info or info["reasoning_parser"] is not None:
        raise ValueError("task reasoning parser must be None")


def audit_native_sources(package: Path, destination: Path | None = None) -> dict[str, str]:
    hashes = {}
    for relative, blob in ORIGINAL_NATIVE_BLOBS.items():
        data = base.safe_file(package, relative).read_bytes()
        if base.git_blob(data) != blob:
            raise ValueError("original ordinary native source differs: " + relative)
        if relative in SEED_SOURCE_SHA256 and digest(data) != SEED_SOURCE_SHA256[relative]:
            raise ValueError("native seed/default source SHA256 differs: " + relative)
        hashes[relative] = digest(data)
        if destination is not None:
            copy = destination / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(data)
    return hashes


def restore_candidates(package: Path, patches: Path) -> None:
    # Also restore successfully installed earlier patches if apply_candidates failed midway.
    installed = []
    for name, relative in PATCH_NAMES:
        original, candidate = patches / name / "original.py", patches / name / "candidate.py"
        if original.exists() and candidate.exists():
            current = base.safe_file(package, relative).read_bytes()
            if current == candidate.read_bytes():
                installed.append((name, relative))
            elif current != original.read_bytes():
                raise ValueError("partial candidate installation changed unexpectedly")
    base.restore_sources(package, patches, installed)
    audit_native_sources(package)


def verify_tokenizer(
    destination: Path, document: dict[str, Any], cases: list[dict[str, Any]]
) -> Any:
    import jinja2
    import tokenizers
    from huggingface_hub import hf_hub_download
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    if tokenizers.__version__ != "0.22.2" or jinja2.__version__ != "3.1.6":
        raise ValueError("tokenizer/rendering dependencies differ from the pinned image")
    destination.mkdir()
    for name, expected in ASSET_HASHES.items():
        data = Path(
            hf_hub_download(
                base.TARGET,
                name,
                revision=base.TARGET_REVISION,
                local_files_only=True,
            )
        ).read_bytes()
        if digest(data) != expected or document["tokenizer_files_sha256"][name] != expected:
            raise ValueError("remote tokenizer asset differs")
        (destination / name).write_bytes(data)
    tokenizer = tokenizers.Tokenizer.from_file(str(destination / "tokenizer.json"))
    model_config = cast(dict[str, Any], _strict_json((destination / "config.json").read_bytes()))
    if model_config["text_config"]["vocab_size"] != document["vocab_size"] or any(
        token < 0 or token >= document["vocab_size"] for token in tokenizer.get_vocab().values()
    ):
        raise ValueError("remote model sampling width or named vocabulary differs")
    generation = cast(
        dict[str, Any], _strict_json((destination / "generation_config.json").read_bytes())
    )
    if generation.get("eos_token_id") != list(EOS_IDS):
        raise ValueError("remote generation EOS IDs differ")
    config = cast(
        dict[str, Any], _strict_json((destination / "tokenizer_config.json").read_bytes())
    )
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message: str) -> None:
        raise ValueError("chat template: " + message)

    environment.globals["raise_exception"] = raise_exception
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    template = environment.from_string(config["chat_template"])
    for case in cases:
        rendered = template.render(
            messages=case["messages"],
            add_generation_prompt=True,
            bos_token=config.get("bos_token"),
            eos_token=config.get("eos_token"),
            **TEMPLATE_KWARGS,
        )
        if (
            rendered != case["rendered_text"]
            or tokenizer.encode(
                rendered,
                add_special_tokens=False,
            ).ids
            != case["input_ids"]
        ):
            raise ValueError("remote thinking-disabled template text/input IDs differ")
    base.write_json(
        destination / "runtime.json",
        {
            "tokenizers": tokenizers.__version__,
            "jinja2": jinja2.__version__,
            "asset_sha256": ASSET_HASHES,
            "template_kwargs": TEMPLATE_KWARGS,
            "add_generation_prompt": True,
            "skip_special_tokens": True,
            "model_sampling_width": document["vocab_size"],
            "named_tokenizer_vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
        },
    )
    return tokenizer


def persist_status(root: Path, status: dict[str, Any], storage: Any) -> None:
    """Replace status.json atomically; a failed write leaves the previous status intact.

    Serialization happens before any file is touched, then a sibling temporary file is
    written, fsynced and renamed over status.json. The pinned base.write_json is unchanged.
    """
    path = root / "status.json"
    data = json.dumps(status, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    storage.commit()


def note(error: BaseException, message: str) -> None:
    add_note = getattr(error, "add_note", None)
    if add_note is not None:
        add_note(message)
    else:  # Python 3.10 lacks add_note; keep the PEP 678 layout.
        error.__dict__.setdefault("__notes__", []).append(message)


def cleanup_actions(primary: BaseException | None, actions: list[Any]) -> None:
    """Run every cleanup action; never replace a primary error, never skip a later action."""
    first: BaseException | None = None
    for action in actions:
        try:
            action()
        except BaseException as error:
            owner = primary or first
            if owner is None:
                first = error
            else:
                message = type(error).__name__ + ": " + str(error)
                note(owner, "Secondary cleanup failure: " + message)
    if first is not None:
        raise first


def capture_attempt(
    destination: Path,
    case: dict[str, Any],
    *,
    speculative: bool,
    deadline: float,
    client: Any,
    tokenizer: Any,
    storage: Any,
) -> dict[str, Any]:
    request = NativeTaskRequest(case["rid"], case["input_ids"])
    body = json.dumps(request.payload(), allow_nan=False).encode("utf-8")
    stem = destination / case["rid"]
    stem.with_name(stem.name + "-request.body").write_bytes(body)
    base.write_json(stem.with_name(stem.name + "-request.json"), request.payload())
    base.write_json(
        stem.with_name(stem.name + "-http-request.json"),
        {
            "method": "POST",
            "url": "http://127.0.0.1:30000/generate",
            "headers": {"Content-Type": "application/json", "X-Request-ID": request.request_id},
            "body_sha256": digest(body),
            "request_sampling_seed": None,
        },
    )
    storage.commit()

    def capture(status: int, response: bytes) -> None:
        with stem.with_name(stem.name + "-response.body").open("xb") as stream:
            stream.write(response)
            stream.flush()
            os.fsync(stream.fileno())
        base.write_json(
            stem.with_name(stem.name + "-http-response.json"),
            {
                "http_status": status,
                "body_sha256": digest(response),
                "body_bytes": len(response),
            },
        )
        storage.commit()  # Exact bytes become durable before parsing/scoring.

    observation = client.generate(
        request,
        speculative=speculative,
        timeout_s=base.remaining(deadline),
        capture_response=capture,
    )
    base.write_json(stem.with_name(stem.name + "-response.json"), observation.raw_response)
    if (
        observation.finish_reason["type"] == "stop"
        and observation.finish_reason["matched"] not in EOS_IDS
    ):
        raise ValueError("normal task stop must match an actual pinned generation EOS ID")
    if tokenizer.decode(list(observation.output_ids), skip_special_tokens=True) != observation.text:
        raise ValueError("native response text differs from exact pinned output-ID decoding")
    prompt = Prompt(
        case["task"],
        case["text"],
        "synthetic",
        case["prompt_id"],
        reference=case["reference"],
        scorer=case["scorer"],
    )
    condition: TaskCondition = "speculative_native_target_match" if speculative else "target_only"
    row = task_observation_row(prompt, observation, condition=condition, variant=case["variant"])
    row.update(request_id=case["rid"], input_ids=case["input_ids"], text_input=case["text"])
    base.write_json(stem.with_name(stem.name + "-task.json"), row)
    with (destination.parent / "tasks.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    storage.commit()
    return row


def run_phase(
    root: Path,
    phase: str,
    cases: list[dict[str, Any]],
    deadline: float,
    storage: Any,
    status: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    destination = root / phase
    destination.mkdir()
    speculative = phase == "speculative"
    environment = phase_environment(root, speculative=speculative)
    command = base.server_command(speculative=speculative)
    base.write_json(destination / "command.json", command)
    base.write_json(
        destination / "environment.json",
        {
            key: value
            for key, value in environment.items()
            if key.startswith("SPECDEC_")
            or key
            in (
                "PYTHONPATH",
                "PYTHONDONTWRITEBYTECODE",
                "SGLANG_ENABLE_GRAPH_POOL_BORROW",
            )
        },
    )
    responses = {}
    primary: BaseException | None = None
    with (destination / "server.log").open("wb") as log:
        base.remaining(deadline)  # Never start a GPU server after the shared deadline.
        server = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )
        try:
            base.wait_ready(server, deadline)
            for moment in ("before", "after"):
                with urlopen(
                    "http://127.0.0.1:30000/server_info", timeout=base.remaining(deadline)
                ) as reply:
                    http_status, body = reply.status, reply.read()
                (destination / f"server-info-{moment}.body").write_bytes(body)
                if http_status != 200:
                    raise ValueError("server_info HTTP failure")
                info = _strict_json(body)
                base.write_json(destination / f"server-info-{moment}.json", info)
                audit_server(info, speculative=speculative)
                if moment == "after":
                    break
                client = NativeTaskClient("http://127.0.0.1:30000")
                for case in cases:
                    attempt = status["attempts"][phase + "/" + case["rid"]]
                    attempt["status"] = "attempting"
                    persist_status(root, status, storage)
                    try:
                        row = capture_attempt(
                            destination,
                            case,
                            speculative=speculative,
                            deadline=deadline,
                            client=client,
                            tokenizer=tokenizer,
                            storage=storage,
                        )
                    except BaseException as exc:
                        attempt.update(
                            status="failed", error_type=type(exc).__name__, error=str(exc)
                        )
                        failure = {
                            **attempt,
                            "raw_http_response_captured": (
                                destination / (case["rid"] + "-response.body")
                            ).exists(),
                        }
                        record = destination / (case["rid"] + "-failure.json")
                        cleanup_actions(
                            exc,
                            [
                                lambda: base.write_json(record, failure),  # noqa: B023
                                lambda: persist_status(root, status, storage),
                            ],
                        )
                        raise  # Abort loudly; remaining IDs stay unattempted.
                    attempt.update(status="observed", task_status=row["task_status"])
                    responses[case["rid"]] = row["observation"]["raw_response"]
                    persist_status(root, status, storage)
                    base.remaining(deadline)
        except BaseException as error:
            primary = error
            raise
        finally:
            cleanup_actions(primary, [lambda: base.stop_group(server), storage.commit])
    return responses


def audit_candidate(
    root: Path,
    cases: list[dict[str, Any]],
    responses: dict[str, Any],
    events: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = base.emitted_rows(root, cases, responses, events)
    audits = {}
    for case in cases:
        rid = case["rid"]
        relevant = [e for e in events if e["context"].get("request_ids") == [rid]]
        entries = [e for e in relevant if e["stage"] == "accept_entry"]
        exits = [e for e in relevant if e["stage"] == "accept_exit"]
        states = [e for e in relevant if e["stage"] == "verify_state_exit"]
        if len(entries) != len(exits) or len(states) != len(exits):
            raise ValueError("missing verification state/counter evidence")
        correct, drawn = 0, 0
        for leave in exits:
            visit = leave["context"]["visit_index"]
            state = [e for e in states if e["context"]["visit_index"] == visit]
            enter = [e for e in entries if e["context"]["visit_index"] == visit]
            if len(state) != 1 or len(enter) != 1:
                raise ValueError("ambiguous verification state visit")
            out, entry, saved = (base.event_arrays(root, e) for e in (leave, enter[0], state[0]))
            accepted, committed = out["accept_len"].item(), out["commit_lens"].item()
            if type(accepted) is not int or not 0 <= accepted <= 7 or committed != accepted + 1:
                raise ValueError("invalid reconstructed native acceptance length")
            for field in ("commit_lens", "bonus", "out_tokens"):
                if field not in saved or not base.byte_equal(out[field], saved[field]):
                    raise ValueError("worker state differs from actual committed native block")
            if (
                not base.byte_equal(entry["prefix_lens"], saved["prefix_lens"])
                or not base.byte_equal(entry["positions"].reshape(-1), saved["positions"])
                or not np.array_equal(
                    saved["new_seq_lens"], saved["prefix_lens"] + saved["commit_lens"]
                )
                or not base.byte_equal(saved["seq_lens_pre_verify"], saved["prefix_lens"])
                or state[0]["payload"].get("can_run_cuda_graph") is not False
                or state[0]["payload"].get("mamba_verify_commit_enabled") is not True
            ):
                raise ValueError("verification state/position/Mamba audit differs")
            correct += accepted
            drawn += committed
        verify = len(exits)
        meta = responses[rid]["meta_info"]
        if verify:
            if any(
                meta.get(key) != value
                for key, value in (
                    ("spec_verify_ct", verify),
                    ("spec_num_correct_drafts", correct),
                    ("spec_num_proposed_drafts", 7 * verify),
                )
            ):
                raise ValueError("native server counters differ from reconstructed worker blocks")
        elif any(
            key in meta
            for key in (
                "spec_verify_ct",
                "spec_num_correct_drafts",
                "spec_num_proposed_drafts",
            )
        ):
            raise ValueError("zero-block observation unexpectedly reports counters")
        if case["task"] == "exact_copy" and verify < 1:
            raise ValueError("copy candidate row lacks required verification coverage: " + rid)
        draws = [e for e in relevant if e["stage"] in ("sampler_result", "row_result")]
        if len(draws) != drawn + 1:
            raise ValueError("request target-draw accounting differs from worker commitments")
        if any(
            e["stage"] == "sampler_result" and e["payload"].get("forced_token") is not None
            for e in draws
        ):
            raise ValueError("natural task observer unexpectedly forced a token")
        emitted = len(responses[rid]["output_ids"])
        if len(draws) < emitted:
            raise ValueError("emitted output exceeds retained actual target draws")
        audits[rid] = {
            "verify_ct": verify,
            "correct_drafts_pre_stop": correct,
            "proposed_fixed_slots": 7 * verify,
            "actual_target_draws": len(draws),
            "emitted_tokens": emitted,
            "discarded_target_draws": len(draws) - emitted,
            "state_scope": "recorded commit/position/Mamba flags; no rollback/universal claim",
        }
    return rows, audits


def audit_recorder_setup(events: list[dict[str, Any]]) -> None:
    def stage(name: str) -> list[dict[str, Any]]:
        return [event for event in events if event["stage"] == name]

    installed, completed = stage("replay_observer_install"), stage("setup_complete")
    if (
        len(installed) != 1
        or installed[0]["payload"].get("module") != "modal_sampling_replay"
        or installed[0]["payload"].get("sha256") != BASE_SHA256
        or len(completed) != 1
        or completed[0]["payload"].get("replay_observer_enabled") is not True
    ):
        raise ValueError("existing full speculative sampler recorder setup differs")
    expected = {
        (route, moment) for route in ("filtered", "unfiltered") for moment in ("cold", "measured")
    }
    for name in ("warmup_input", "warmup_outcome"):
        records = stage(name)
        observed = {
            (event["context"].get("arm"), event["context"].get("measurement"))
            for event in records
            if event["context"].get("phase") == "warmup"
        }
        if len(records) != 4 or observed != expected:
            raise ValueError("existing candidate primitive warmup declaration differs")


def summarize(root: Path, candidate_audit: dict[str, Any]) -> dict[str, Any]:
    rows = [
        cast(dict[str, Any], _strict_json(line))
        for line in (root / "tasks.jsonl").read_text().splitlines()
    ]
    if len(rows) != 24:
        raise ValueError("complete task summary requires all24 observations")
    cells = []
    for condition in ("target_only", "speculative_native_target_match"):
        for variant in ("clean", "harmless_perturbed"):
            group = [r for r in rows if r["condition"] == condition and r["variant"] == variant]
            if len(group) != 6:
                raise ValueError("four-cell task coverage differs")
            completed = [r for r in group if r["task_status"] == "completed"]
            cells.append(
                {
                    "condition": condition,
                    "variant": variant,
                    "observed": len(group),
                    "completed": len(completed),
                    "incomplete": len(group) - len(completed),
                    "exact_successes": sum(
                        r["completed_task_score"]["success"] is True for r in completed
                    ),
                    "exact_failures": sum(
                        r["completed_task_score"]["success"] is False for r in completed
                    ),
                    "client_wall_s_diagnostic": sum(
                        r["observation"]["client_wall_s"] for r in group
                    ),
                    "server_e2e_s_diagnostic": sum(r["observation"]["server_e2e_s"] for r in group),
                    "emitted_tokens": sum(r["observation"]["completion_tokens"] for r in group),
                }
            )
    return {
        "status": "task_collection_complete",
        "scope": plan()["scope"],
        "verification_rule": "native-target-match",
        "timing_scope": plan()["timing_scope"],
        "cells": cells,
        "candidate_worker_audit": candidate_audit,
        "task_success_gate": "none; unchanged exact scores retained without threshold",
    }


def run_remote(
    source: dict[str, Any], inputs: bytes, approved: bool, storage: Any
) -> dict[str, Any]:
    if not approved or storage is None:
        raise ValueError("explicit spend approval and existing storage required")
    run_id = source.get("run_id")
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid remote artifact run identifier")
    deadline = time.monotonic() + WORK_SECONDS
    destination = REMOTE_ROOT / run_id
    destination.mkdir(parents=True, exist_ok=False)
    submitted_panel = source.get("panel")
    declared = submitted_panel if isinstance(submitted_panel, list) else []
    status: dict[str, Any] = {
        "status": "starting",
        "compute_started": False,
        "completed_phases": [],
        "attempts": {
            phase + "/" + c["rid"]: {"status": "unattempted"}
            for phase in ("target_only", "speculative")
            for c in declared
            if isinstance(c, dict) and isinstance(c.get("rid"), str)
        },
        "plan": plan(),
    }
    package = None
    try:
        base.write_json(destination / "source.json", source)
        (destination / "inputs.json").write_bytes(inputs)
        persist_status(destination, status, storage)
        cases = require_declared_protocol(source, inputs)
        base.write_json(destination / "panel.json", cases)
        if freeze_sources(ROOT) != source["files"]:
            raise ValueError("image source differs from frozen submitted files")
        for name in FILES:
            copy = destination / "source" / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(base.safe_file(ROOT, name).read_bytes())
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed pinned engine")
        package = Path(spec.origin).parent
        native_before = audit_native_sources(package, destination / "native-source")
        base.write_json(destination / "native-source-before.json", native_before)
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            timeout=base.remaining(deadline),
        ).stdout.decode()
        (destination / "gpu.csv").write_text(gpu)
        devices = gpu.strip().splitlines()
        if len(devices) != 1 or "H100" not in gpu or float(devices[0].split(",")[-1]) < 78000:
            raise ValueError("requires one H10080GB")
        versions = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=True,
            capture_output=True,
            timeout=base.remaining(deadline),
        ).stdout
        (destination / "pip-freeze.txt").write_bytes(versions)
        document, _ = input_panel(inputs)
        tokenizer = verify_tokenizer(destination / "tokenizer", document, cases)
        status.update(status="collecting", compute_started=True)
        persist_status(destination, status, storage)
        run_phase(destination, "target_only", cases, deadline, storage, status, tokenizer)
        status["completed_phases"].append("target_only")
        if audit_native_sources(package) != native_before:
            raise ValueError("ordinary native sources changed during target phase")
        names = base.apply_candidates(package, destination / "patches")
        if tuple(names) != PATCH_NAMES:
            raise ValueError("candidate patch declaration differs")
        base.write_json(destination / "patch-manifest.json", names)
        speculative = run_phase(
            destination, "speculative", cases, deadline, storage, status, tokenizer
        )
        status["completed_phases"].append("speculative")
        events = base.read_events(destination, "speculative")
        audit_recorder_setup(events)
        rows, audit = audit_candidate(destination, cases, speculative, events)
        base.write_json(destination / "emitted-rows.json", rows)
        base.write_json(destination / "candidate-audit.json", audit)
        restore_candidates(package, destination / "patches")
        after = audit_native_sources(package)
        base.write_json(destination / "native-source-after.json", after)
        if after != native_before or freeze_sources(ROOT) != source["files"]:
            raise ValueError("source identity changed during collection")
        summary = summarize(destination, audit)
        base.remaining(deadline)
        base.write_json(destination / "summary.json", summary)
        status["status"] = "task_collection_complete"
        return {"run_id": source["run_id"], "status": status["status"]}
    except BaseException as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        try:
            if package is not None:
                restore_candidates(package, destination / "patches")
                base.write_json(
                    destination / "native-source-final.json", audit_native_sources(package)
                )
        except BaseException as exc:
            status.update(
                status="failed",
                restoration_error_type=type(exc).__name__,
                restoration_error=str(exc),
            )
            raise
        finally:
            persist_status(destination, status, storage)


def execute(source: dict[str, Any], inputs: bytes, approve_spend: bool) -> dict[str, Any]:
    return run_remote(source, inputs, approve_spend, volume)


def modal_main(approve_spend: bool = False, inputs_file: str = "") -> None:
    if not approve_spend:
        print(json.dumps(preflight(inputs_file), indent=2), flush=True)
        return
    if "--detach" not in sys.argv or worker is None or not inputs_file:
        raise ValueError("requires approved detached launch and --inputs-file")
    if os.environ.get("MODAL_PROFILE") != "ipritamdash":
        raise ValueError("authorized task profile must be ipritamdash")
    inputs = Path(inputs_file).read_bytes()
    frozen = preflight(inputs_file)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=LOCAL_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    provenance = {
        name: digest(base.safe_file(LOCAL_ROOT, name).read_bytes())
        for name in (
            "runs/sampling-replay-independent-local-audit.json",
            "runs/terminal-replay-parent-crosscheck.json",
        )
    }
    source = {
        "run_id": run_id,
        "git_commit": commit,
        "plan": plan(),
        "files": frozen["files"],
        "inputs_sha256": digest(inputs),
        "panel": frozen["panel"],
        "prerequisite_provenance_sha256": provenance,
    }
    require_declared_protocol(source, inputs)
    launch_dir = LOCAL_ROOT / "runs" / ("task-prototype-launch-" + run_id)
    launch_dir.mkdir(exist_ok=False)
    (launch_dir / "inputs.json").write_bytes(inputs)
    base.write_json(launch_dir / "source.json", source)
    receipt: dict[str, Any] = {
        "status": "submitting",
        "app_id": app.app_id,
        "profile": "ipritamdash",
        "volume": VOLUME,
        "run_id": run_id,
        "remote_run_dir": "/task-prototype/" + run_id,
        "source_manifest_sha256": digest((launch_dir / "source.json").read_bytes()),
        "inputs_sha256": digest(inputs),
    }
    path = launch_dir / "receipt.json"
    base.write_json(path, receipt)  # Exclusive and before spawn: no receipt, no spend.
    try:
        call = worker.spawn(source, inputs, True)
        receipt.update(status="submitted", call_id=call.object_id)
        # The job now bills detached; emit its identity before any write that could fail.
        print(json.dumps(receipt), flush=True)
        base.write_json(path, receipt, exclusive=False)
    except BaseException as error:
        if receipt["status"] != "submitted":
            # A lost spawn response is ambiguous; never retry, inspect the app instead.
            receipt.update(
                status="submission_failed",
                error={"type": type(error).__name__, "message": str(error)},
            )
        else:
            receipt["post_spawn_recording_error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            note(error, "Detached call was submitted and may be billing: " + receipt["call_id"])
        cleanup_actions(error, [lambda: base.write_json(path, receipt, exclusive=False)])
        raise


def define_modal_app() -> Any:
    global worker, volume
    import modal  # type: ignore[import-not-found]

    defined = modal.App("sd-natural-task-prototype")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
        image = (
            modal.Image.from_registry(base.IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                    "HF_HOME": "/data/cache/hf",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN_PATH": "/tmp/prototype-no-token",
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "SGLANG_ENABLE_GRAPH_POOL_BORROW": "0",
                }
            )
        )
        # NumPy/PyYAML are project dependencies, already present in the validated image;
        # do not rebuild its serving dependencies to fix a local-only environment.
        for name in FILES:
            image = image.add_local_file(LOCAL_ROOT / name, str(ROOT / name))
        worker = defined.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=65536,
            timeout=PLATFORM_SECONDS,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={"/data": volume},
            include_source=False,
            serialized=False,
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-file", default="")
    arguments = parser.parse_args()
    print(json.dumps(preflight(arguments.inputs_file), indent=2))
elif __name__ == "modal_task_prototype":
    app = define_modal_app()
