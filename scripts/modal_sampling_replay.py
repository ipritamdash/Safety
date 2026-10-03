"""Preregistered finite stochastic continuation diagnostic. No launch by default.

Question: do the declared DFlash candidate's emitted conditional logits and native
sampler decisions match ordinary incremental target decoding on the same prefixes?
Intervention: the explicitly archived GDN beta/norm, singleton native verifier,
worker initialization, earliest-prefix stopping and emitted-prefix reasoning patches.
Only thinking-true requests explicitly enable native require_reasoning; both
phases compare the returned counter, with no reasoning-quality claim.
Both phases disable the HTTP synthetic greedy warmup; explicit candidate native
primitive warmup remains enabled. HTTP requests are exactly the declared panel.
This is one combined integration candidate; it does not identify each patch's effect.

Amendment after startup-only failure20261003-223844-fdb98746: preserve DFlash2's
learned CandidateSelector proposal path and its natural proposal RNG consumption.
The source-guarded _accept_block override routes every non-greedy verification
through the singleton native target-draw equality helper before any stock
selector-aware acceptance path. The selector, sparse proposal IDs/q rows and
actual proposed chain remain present and recorded. Selector q does not determine
acceptance under this candidate. Disabling the selector or clearing its state to
force a fallback is not an allowed substitute. The previous run failed during
startup because the audit treated an uncaptured eager-runner object as an active
CUDA graph; no request completed. The new audit distinguishes that exact eager
object from graph capture/dispatch and checks the explicit native acceptance
binding. The prior failure and its source manifest remain intact. Model pins,
inputs, panel, deadlines and comparison criteria below are unchanged.
The passive recorder uses lossless uncompressed NPZ; its array fields and hashes
are preserved. This avoids compression on the collection path, with no serving
speed claim.

Panel: original work prompts in both thinking modes, filtered T1/k20/p.95 and
unfiltered T1/all/p1, cap128; original copy-unicode thinking-false in both routes,
caps1/7/8/9. Twelve requests, one trajectory each, at most562 emitted tokens.
Speculative sampling advances naturally. Then a fresh unchanged target server runs
true AR PREFILL followed by DECODE. At each actual AR draw the observer restores
that speculative row's CUDA RNG, calls the original sampler, records its result,
and returns the recorded emitted ID before ModelRunner's state bookkeeping. This
is diagnostic forced-prefix replay, not a deployed sampler or independent draw.

Pass: complete declared panel, all emitted rows accounted for, equal raw FP32
conditional logits, prefilter probabilities, native draws and paired after-RNG;
identical response IDs/stops/counts, truthful runtime guards, and unchanged native
source. Kill: malformed/missing evidence, invalid sampler state, server failure,
or the shared750-second work deadline. Well-formed differences are retained and
fail the finite gate without discarding later cases. No retries or prompt changes.
No universal distribution, safety, throughput, terminal RNG/state rollback or
historical strict-gate claim follows. All original failures remain unchanged.

Artifacts: immutable source/input/gate hashes, installed source and patch copies,
server arguments/audits, requests/responses, per-row logits/probabilities/RNG,
worker contexts/accepted blocks, paired comparisons and durable status.
One H10080GB,4CPU,64GiB,750s work/900s platform,zero retries,max1 container.
Plan: python scripts/modal_sampling_replay.py
Only after the owner-approved budget and parent audit:
 MODAL_PROFILE=PROFILE modal run --detach scripts/modal_sampling_replay.py::app.modal_main \\
   --approve-spend --component-run RUN_ID
"""

from __future__ import annotations

import functools
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
TARGET = "Qwen/Qwen3.8-27B"
TARGET_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
DRAFT = "incoai/Qwen3.8-27B-DFlash2"
DRAFT_REVISION = "015e795645c74b1a0eeef3b570031fb62e769bc5"
INPUT_RUN = "20261003-121947-6b52fe39"
INPUT_SHA256 = "3f78aa10a8a3e8de1441f86dbe0601f28701333a4ef5bf19778ba3c205b88b58"
GDN_RUN = "20261003-145703-47413f11"
NORM_RUN = "20261003-165307-a20cc431"
WORK_SECONDS = 750
PLATFORM_SECONDS = 900
STARTUP_SEED = 20260902
PREVIOUS_STARTUP_FAILURE = "20261003-223844-fdb98746"
CANDIDATE = "dflash2-selector-proposals-native-target-equality"
ROOT = Path("/opt/sampling-replay")
VOLUME = "sd-prototype-v1"
TOP_K_ALL = 1 << 30
VOCAB_SIZE = 248320
PROBABILITY_MASS_TOLERANCE = 2e-6  # Sanity only; cross-arm comparison is byte-exact.
NATIVE_SUMMARY_SHA256 = "e12ae942c5e70b4118dfc4054b0527232b6e3f0aabe5db74ce0e1f635584238d"
SAMPLER_BLOB = "c1dae6ef24c7272c5c9a7baf68565620b4840ace"
TP_WORKER_BLOB = "6adfbe0437929d767cf4c53a722dcd337bf48a0f"
HOOKS = {"sglang.srt.layers.sampler": SAMPLER_BLOB, "sglang.srt.managers.tp_worker": TP_WORKER_BLOB}
FILES = (
    "scripts/modal_sampling_replay.py",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
    "src/specdec_robustness/gdn_patch.py",
    "src/specdec_robustness/norm_patch.py",
    "src/specdec_robustness/dflash_native_verifier.py",
    "src/specdec_robustness/native_worker_patch.py",
    "src/specdec_robustness/stop_patch.py",
    "src/specdec_robustness/reasoning_patch.py",
)
app: Any = None
worker: Any = None
volume: Any = None
_AR_CONTEXT: dict[str, Any] | None = None
_AR_ROWS: dict[str, list[dict[str, Any]]] | None = None
_AR_VISIT = 0
_EVENT_SEQUENCE = 0


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def write_json(path: Path, data: Any, *, exclusive: bool = True) -> None:
    with path.open("x" if exclusive else "w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def safe_file(root: Path, relative: str) -> Path:
    path = root / relative
    resolved = path.resolve(strict=True)
    if path.is_symlink() or not resolved.is_relative_to(root.resolve(strict=True)):
        raise ValueError("evidence path escapes its declared root")
    if not resolved.is_file():
        raise ValueError("evidence must be a regular file")
    return resolved


def plan() -> dict[str, Any]:
    return {
        "gpu": "H100!",
        "cpu": 4,
        "memory_mib": 65536,
        "image": IMAGE,
        "work_seconds": WORK_SECONDS,
        "platform_seconds": PLATFORM_SECONDS,
        "retries": 0,
        "max_containers": 1,
        "compute_started": False,
        "phases": ["speculative", "ar-replay"],
        "requests_per_phase": 12,
        "maximum_emitted_tokens_per_phase": 562,
        "scope": "finite conditional replay; no universal correctness or attack claim",
        "full_model_validated": False,
        "global_rng_parity_validated": False,
        "candidate": CANDIDATE,
        "previous_startup_failure": PREVIOUS_STARTUP_FAILURE,
        "selector_proposals": "unchanged learned selector and natural proposal RNG",
        "stochastic_acceptance": "explicit native target-draw equality; selector q unused",
    }


def require_declared_protocol(source: dict[str, Any]) -> None:
    if (
        source.get("plan") != plan()
        or source.get("input_run") != INPUT_RUN
        or source.get("inputs_sha256") != INPUT_SHA256
    ):
        raise ValueError("submitted protocol or input ancestry differs from the frozen declaration")


def panel(data: bytes) -> list[dict[str, Any]]:
    if digest(data) != INPUT_SHA256:
        raise ValueError("original frozen input hash differs")
    document = json.loads(data)
    if document["tokenizer_model"] != TARGET or document["tokenizer_revision"] != TARGET_REVISION:
        raise ValueError("frozen tokenizer identity differs")
    requests = {row["request_id"]: row for row in document["requests"]}
    result: list[dict[str, Any]] = []
    for fixture, caps in (
        ("work.thinking-false", (128,)),
        ("work.thinking-true", (128,)),
        ("copy-unicode.thinking-false", (1, 7, 8, 9)),
    ):
        original = requests[fixture]
        tokens = original["input_ids"]
        if len(tokens) < 12 or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("prompt must preserve the unchanged long-prefill norm regime")
        for route in ("filtered", "unfiltered"):
            for cap in caps:
                result.append(
                    {
                        "rid": f"{fixture}.{route}.cap{cap}",
                        "fixture": fixture,
                        "route": route,
                        "input_ids": list(tokens),
                        "max_new_tokens": cap,
                        "temperature": 1.0,
                        "top_k": 20 if route == "filtered" else -1,
                        "top_p": 0.95 if route == "filtered" else 1.0,
                        "prompt_tokens": len(tokens),
                        "request_sampling_seed": None,
                        "require_reasoning": fixture.endswith("thinking-true"),
                    }
                )
    if len(result) != 12 or sum(row["max_new_tokens"] for row in result) != 562:
        raise ValueError("frozen panel declaration changed")
    return result


def payload(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "rid": case["rid"],
        "input_ids": list(case["input_ids"]),
        "stream": False,
        "return_prompt_token_ids": True,
        "require_reasoning": case["require_reasoning"],
        "sampling_params": {
            key: case[key] for key in ("temperature", "top_k", "top_p", "max_new_tokens")
        }
        | {"ignore_eos": False, "no_stop_trim": True},
    }


def validate_response(raw: Any, case: dict[str, Any], *, speculative: bool) -> None:
    if not isinstance(raw, dict) or raw.get("prompt_token_ids") != case["input_ids"]:
        raise ValueError("response did not echo the exact frozen input IDs")
    ids = raw.get("output_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or len(ids) > case["max_new_tokens"]
        or any(type(token) is not int or token < 0 for token in ids)
    ):
        raise ValueError("invalid emitted token IDs or cap")
    meta = raw.get("meta_info", {})
    finish = meta.get("finish_reason", {})
    if (
        meta.get("id") != case["rid"]
        or meta.get("completion_tokens") != len(ids)
        or finish.get("type") not in {"stop", "length"}
        or (finish["type"] == "length" and len(ids) != case["max_new_tokens"])
    ):
        raise ValueError("invalid request identity, stopping or completion count")
    reasoning = meta.get("reasoning_tokens")
    if type(reasoning) is not int or not 0 <= reasoning <= len(ids):
        raise ValueError("required native reasoning counter is missing or outside emitted prefix")
    if not case["require_reasoning"] and reasoning != 0:
        raise ValueError("reasoning-disabled request reported a nonzero reasoning counter")
    keys = ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts")
    if (speculative and len(ids) > 1) or any(key in meta for key in keys):
        if any(type(meta.get(key)) is not int or meta[key] < 0 for key in keys):
            raise ValueError("required speculative counters missing or malformed")
        if meta[keys[2]] != 7 * meta[keys[0]] or meta[keys[1]] > meta[keys[2]]:
            raise ValueError("speculative counters contradict eight-slot verification")
        if speculative and len(ids) > 1 and meta[keys[0]] == 0:
            raise ValueError("multi-token speculative request never verified a block")


def freeze_sources(root: Path) -> dict[str, str]:
    return {name: digest(safe_file(root, name).read_bytes()) for name in FILES}


def read_gate(root: Path, run_id: str, kind: str) -> dict[str, Any]:
    if re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid component run identifier")
    path = safe_file(root / run_id, "evidence/summary.json")
    data = path.read_bytes()
    report = json.loads(data)
    if report.get("status") != "diagnostic_collection_complete":
        raise ValueError("component collection incomplete")
    if kind == "native":
        if (
            report.get("candidate_component_gate") != "passed"
            or digest(data) != NATIVE_SUMMARY_SHA256
        ):
            raise ValueError("native component gate did not pass")
    elif kind == "gdn":
        if report.get("alignment_check", {}).get("kernel_alignment_gate") != "passed":
            raise ValueError("GDN component gate did not pass")
    elif kind == "norm":
        cases = report.get("cases")
        if (
            not isinstance(cases, list)
            or not cases
            or not all(
                row.get("inputs_x_equal") is True
                and row.get("inputs_z_equal") is True
                and row.get("replay_decode_vs_recorded_decode") == 0
                and row.get("replay_verify_vs_recorded_verify") == 0
                and row.get("replay_verify_rows1_row_vs_replay_decode") == 0
                for row in cases
            )
        ):
            raise ValueError("norm component gate did not pass")
    else:
        raise ValueError("unknown component kind")
    return {"kind": kind, "run_id": run_id, "summary_sha256": digest(data)}


def native_source(module: Any, expected: str, destination: Path) -> None:
    filename = getattr(module, "__file__", None)
    if not isinstance(filename, str):
        raise ValueError("native module has no source file")
    data = Path(filename).read_bytes()
    if git_blob(data) != expected:
        raise ValueError("native hook source does not match the pinned commit")
    destination.mkdir(parents=True, exist_ok=True)
    copy = destination / (module.__name__.replace(".", "_") + ".py")
    if copy.exists():
        if copy.read_bytes() != data:
            raise ValueError("hook source changed during collection")
    else:
        copy.write_bytes(data)


def capture_context(batch: Any, visit: int) -> dict[str, Any]:
    if batch is None or len(batch.reqs) != 1:
        raise ValueError("AR replay requires an actual singleton scheduler batch")
    req = batch.reqs[0]
    return {
        "phase": "request",
        "visit_index": visit,
        "forward_mode": batch.forward_mode.name,
        "request_ids": [req.rid],
        "requests": [
            {
                "rid": req.rid,
                "origin_input_ids": list(req.origin_input_ids),
                "output_ids": list(req.output_ids),
                "require_reasoning": req.require_reasoning,
            }
        ],
    }


def replay_row(context: dict[str, Any], rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    reqs = context.get("requests", [])
    if context.get("phase") != "request" or len(reqs) != 1:
        raise ValueError("replay has no actual singleton request context")
    req = reqs[0]
    trace = rows.get(req["rid"])
    index = len(req["output_ids"])
    if trace is None or index >= len(trace):
        raise ValueError("replay draw exceeds the recorded emitted trajectory")
    row = trace[index]
    if (
        req.get("require_reasoning") is not row["require_reasoning"]
        or row["output_index"] != index
        or row["input_ids"] != req["origin_input_ids"]
        or row["prefix_output_ids"] != req["output_ids"]
    ):
        raise ValueError("AR request is not at the exact recorded token prefix")
    if (index == 0) != ("EXTEND" in context["forward_mode"]):
        raise ValueError("replay must prefill once, then follow ordinary DECODE")
    if index > 0 and "DECODE" not in context["forward_mode"]:
        raise ValueError("replay attempted a non-DECODE continuation")
    return row


def save_event(stage: str, payload_data: dict[str, Any], context: dict[str, Any]) -> None:
    """Synchronous copies; no model operation or random number generation."""
    import numpy as np

    global _EVENT_SEQUENCE
    root = Path(os.environ["SPECDEC_SAMPLING_REPLAY_EVIDENCE"])
    root.mkdir(parents=True, exist_ok=True)
    sequence = _EVENT_SEQUENCE
    _EVENT_SEQUENCE += 1
    stem = f"{os.getpid()}-{sequence:07d}"
    arrays = {}
    metadata = {}
    for key, value in payload_data.items():
        if hasattr(value, "detach"):
            arrays[key] = value.detach().cpu().numpy().copy()
        else:
            metadata[key] = value
    path = root / (stem + ".npz")
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    write_json(
        root / (stem + ".json"),
        {
            "stage": stage,
            "context": context,
            "payload": metadata,
            "arrays": path.name,
            "arrays_sha256": digest(path.read_bytes()),
        },
    )


def install_sampler_observer(module: Any = None) -> None:
    """Preserve original native primitives; return forced IDs only in AR diagnostic."""
    if module is None:
        module = __import__("sglang.srt.layers.sampler", fromlist=["Sampler"])
    if getattr(module.Sampler.forward, "_specdec_replay", False):
        return
    phase = os.environ["SPECDEC_SAMPLING_REPLAY_PHASE"]
    native_source(
        module, SAMPLER_BLOB, Path(os.environ["SPECDEC_SAMPLING_REPLAY_EVIDENCE"]) / "native-source"
    )
    original = module.Sampler.forward
    signature = inspect.signature(original)

    @functools.wraps(original)
    def observed(*args: Any, **kwargs: Any) -> Any:
        import torch

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        context: dict[str, Any] | None
        if phase == "speculative":
            from specdec_robustness.native_worker_patch import current_native_worker_context

            context = current_native_worker_context()
            if not context or context.get("phase") != "request":
                return original(*args, **kwargs)
        else:
            context = _AR_CONTEXT
            if context is None:
                return original(*args, **kwargs)
        output = bound.arguments["logits_output"]
        info = bound.arguments["sampling_info"]
        logits = output.next_token_logits
        if logits.ndim != 2 or logits.shape != (1, VOCAB_SIZE) or logits.dtype != torch.float32:
            raise ValueError("observed native sampler must receive singleton FP32 logits")
        if info.is_all_greedy or info.is_any_greedy or info.sampling_seed is not None:
            raise ValueError("unexpected greedy or per-request seeded sampling route")
        from specdec_robustness.dflash_native_verifier import (
            _load_dependencies,
            _validate_sampling_info,
        )

        _, native = _load_dependencies()
        _validate_sampling_info(info, torch, logits.device, logits.shape[-1])
        execution, parallel = native.get_exec(), native.get_parallel()
        if (
            execution.kernel.sampling_backend != "flashinfer"
            or parallel.tp_size != 1
            or args[0].enable_deterministic
            or args[0].rl_on_policy_target is not None
            or bound.arguments["return_logprob"]
        ):
            raise ValueError("native observation runtime differs from the declared baseline")
        declared = json.loads(Path(os.environ["SPECDEC_SAMPLING_REPLAY_PANEL"]).read_text())
        rid = context["request_ids"][0]
        matches = [case for case in declared if case["rid"] == rid]
        if len(matches) != 1:
            raise ValueError("native observation has an undeclared request")
        case = matches[0]
        expected_k = 20 if case["route"] == "filtered" else TOP_K_ALL
        expected_p = torch.tensor(case["top_p"], dtype=torch.float32).item()
        if (
            int(info.top_ks.item()) != expected_k
            or float(info.top_ps.item()) != expected_p
            or float(info.temperatures.item()) != case["temperature"]
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("actual native sampling inputs differ from the frozen request")
        raw = logits.clone()
        parameters = {
            key: getattr(info, key).clone()
            for key in ("temperatures", "top_ks", "top_ps", "min_ps")
        }
        row = None
        before_reset = torch.cuda.get_rng_state().clone() if phase == "ar-replay" else None
        if phase == "ar-replay":
            global _AR_ROWS
            if _AR_ROWS is None:
                _AR_ROWS = json.loads(Path(os.environ["SPECDEC_SAMPLING_REPLAY_ROWS"]).read_text())
            row = replay_row(context, _AR_ROWS)
            import numpy as np

            array_path = safe_file(Path(os.environ["SPECDEC_SAMPLING_REPLAY_BASE"]), row["arrays"])
            if digest(array_path.read_bytes()) != row["arrays_sha256"]:
                raise ValueError("replay RNG source differs from frozen observation")
            with np.load(array_path, allow_pickle=False) as saved:
                torch.cuda.set_rng_state(
                    torch.from_numpy(saved[row["array_keys"]["rng_before"]].copy())
                )
        before = torch.cuda.get_rng_state().clone()
        common = {
            "raw_logits": raw,
            **parameters,
            "rng_before": before,
            "rng_before_reset": before_reset,
            "output_index": len(context["requests"][0]["output_ids"]),
            "positions": bound.arguments["positions"],
            "gumbel_sampling": native.envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get(),
            "sampling_backend": execution.kernel.sampling_backend,
            "need_top_k_sampling": info.need_top_k_sampling,
            "need_top_p_sampling": info.need_top_p_sampling,
            "need_min_p_sampling": info.need_min_p_sampling,
            "is_all_greedy": info.is_all_greedy,
            "is_any_greedy": info.is_any_greedy,
            "sampling_seed": info.sampling_seed,
            "route": (
                "filtered" if info.need_top_k_sampling or info.need_top_p_sampling else "unfiltered"
            ),
        }
        save_event("sampler_input", common, context)
        # Preserve the original sampler's in-place mutation and output object identity.
        # Only the separately saved raw clone is immutable evidence.
        tokens = original(*args, **kwargs)
        probabilities = output.next_token_logits.clone()
        after = torch.cuda.get_rng_state().clone()
        result = {
            **common,
            "probabilities": probabilities,
            "tokens": tokens,
            "rng_after": after,
            "forced_token": None if row is None else row["token"],
        }
        save_event("sampler_result", result, context)
        if output.next_token_logits is not logits or any(
            not torch.equal(saved, getattr(info, key)) for key, saved in parameters.items()
        ):
            raise ValueError("sampler observer changed storage identity or thresholds")
        if (
            not torch.isfinite(probabilities).all()
            or tokens.numel() != 1
            or not 0 <= int(tokens.item()) < VOCAB_SIZE
        ):
            raise ValueError("invalid native sampler output")
        if row is not None:
            return torch.full_like(tokens, row["token"])
        return tokens

    observed._specdec_replay = True  # type: ignore[attr-defined]
    module.Sampler.forward = observed


def install_worker_observer(module: Any) -> None:
    native_source(
        module,
        TP_WORKER_BLOB,
        Path(os.environ["SPECDEC_SAMPLING_REPLAY_EVIDENCE"]) / "native-source",
    )
    original = module.TpModelWorker.forward_batch_generation
    signature = inspect.signature(original)

    @functools.wraps(original)
    def observed(*args: Any, **kwargs: Any) -> Any:
        global _AR_CONTEXT, _AR_VISIT
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        batch = bound.arguments["batch"]
        if batch is None or not getattr(batch, "reqs", None):
            return original(*args, **kwargs)
        if _AR_CONTEXT is not None or bound.arguments["is_verify"]:
            raise ValueError("ordinary AR replay entered nested/speculative worker")
        _AR_VISIT += 1
        _AR_CONTEXT = capture_context(batch, _AR_VISIT)
        try:
            return original(*args, **kwargs)
        finally:
            _AR_CONTEXT = None

    module.TpModelWorker.forward_batch_generation = observed


class ObserverLoader(importlib.abc.Loader):
    def __init__(self, original: Any, name: str) -> None:
        self.original, self.name = original, name

    def create_module(self, spec: Any) -> Any:
        method = getattr(self.original, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module: Any) -> None:
        self.original.exec_module(module)
        if self.name == "sglang.srt.layers.sampler":
            install_sampler_observer(module)
        else:
            install_worker_observer(module)


class ObserverFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in HOOKS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None or spec.origin is None:
            raise ImportError("cannot locate the declared native hook")
        if git_blob(Path(spec.origin).read_bytes()) != HOOKS[fullname]:
            raise ImportError("native hook source differs from pinned commit")
        spec.loader = ObserverLoader(spec.loader, fullname)
        return spec


def install_import_observers() -> None:
    if os.environ.get("SPECDEC_SAMPLING_REPLAY_PHASE") != "ar-replay":
        raise ValueError("import observers are only for ordinary AR diagnostic replay")
    if any(name in sys.modules for name in HOOKS):
        raise ValueError("AR hooks must be installed before engine imports")
    sys.meta_path.insert(0, ObserverFinder())


def event_arrays(root: Path, event: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    path = safe_file(root, event["arrays"])
    if digest(path.read_bytes()) != event["arrays_sha256"]:
        raise ValueError("recorded row array hash differs")
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[key].copy() for name, key in event["array_keys"].items()}


def read_events(root: Path, phase: str) -> list[dict[str, Any]]:
    events = []
    for path in sorted((root / phase / "sampler").glob("*.json")):
        event = json.loads(path.read_text())
        event["arrays"] = str((path.parent / event["arrays"]).relative_to(root))
        import numpy as np

        with np.load(safe_file(root, event["arrays"]), allow_pickle=False) as arrays:
            event["array_keys"] = {name: name for name in arrays.files}
        events.append(event)
    if phase == "speculative":
        children = list((root / phase / "native").glob("child-*"))
        if len(children) != 1:
            raise ValueError("expected one initialized native serving child")
        records = [
            json.loads(line) for line in (children[0] / "events.jsonl").read_text().splitlines()
        ]
        for entry in records:
            event = json.loads(safe_file(children[0], entry["record"]).read_text())
            if event["stage"] != entry["stage"] or event["index"] != entry["index"]:
                raise ValueError("native event index and record disagree")
            event["arrays"] = str((children[0] / event["arrays_file"]).relative_to(root))
            event["array_keys"] = {
                key: value["array"]
                for key, value in event["payload"].items()
                if isinstance(value, dict) and "array" in value
            }
            sampling = event["payload"].get("sampling_info", {})
            if isinstance(sampling, dict):
                event["array_keys"].update(
                    {
                        key: value["array"]
                        for key, value in sampling.items()
                        if isinstance(value, dict) and "array" in value
                    }
                )
            proposal = event["payload"].get("selector_proposal_sample")
            if isinstance(proposal, list) and len(proposal) == 2:
                for name, reference in zip(
                    ("selector_candidate_ids", "selector_q_rows"), proposal, strict=True
                ):
                    if isinstance(reference, dict) and "array" in reference:
                        event["array_keys"][name] = reference["array"]
            events.append(event)
    return events


def validate_route_audits(events: list[dict[str, Any]]) -> None:
    audits = [event["payload"] for event in events if event["stage"] == "runtime_audit"]
    if not audits:
        raise ValueError("request visit lacks actual native acceptance-route audit")
    true_fields = (
        "selector_present",
        "selector_sampling_enabled",
        "selector_exact_class",
        "selector_bound_to_draft",
        "draft_exact_class",
        "draft_runner_identity",
    )
    for audit in audits:
        if (
            audit.get("stochastic_verifier_route") != "native-target-match"
            or audit.get("selector_acceptance_enabled") is not False
            or audit.get("selector_type") != "CandidateSelector"
            or any(audit.get(key) is not True for key in true_fields)
        ):
            raise ValueError("actual selector proposal binding or native acceptance route differs")


def validate_selector_proposal(entry: dict[str, Any], arrays: dict[str, Any]) -> None:
    import numpy as np

    if (
        entry["payload"].get("verifier_route") != "native-target-match"
        or entry["payload"].get("native_verifier_expected") is not True
    ):
        raise ValueError("accepted block did not declare the native target-match route")
    proposal = entry["payload"].get("selector_proposal_sample")
    ids, q = arrays.get("selector_candidate_ids"), arrays.get("selector_q_rows")
    if (
        not isinstance(proposal, list)
        or len(proposal) != 2
        or ids is None
        or q is None
        or ids.ndim != 3
        or ids.shape[:2] != (1, 7)
        or not 0 < ids.shape[-1] <= VOCAB_SIZE
        or ids.dtype != np.dtype("int64")
        or q.shape != ids.shape
        or q.dtype != np.dtype("float32")
        or not np.isfinite(q).all()
        or (q < 0).any()
        or (q > 1).any()
        or (ids < 0).any()
        or (ids >= VOCAB_SIZE).any()
    ):
        raise ValueError("missing or malformed actual selector proposal tuple")
    chain = arrays.get("candidates")
    if chain is None or chain.shape != (1, 8) or chain.dtype != np.dtype("int64"):
        raise ValueError("actual proposed chain has invalid shape or dtype")
    if not (ids[0] == chain[0, 1:, None]).any(axis=1).all():
        raise ValueError("actual draft chain is not drawn from the recorded selector candidates")
    # q is retained as proposal evidence. It never weights or decides native acceptance.


def emitted_rows(
    root: Path, cases: list[dict[str, Any]], responses: dict[str, Any], events: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Join actual scheduler prefixes, committed blocks and API-emitted IDs."""
    result = {}
    for case in cases:
        rid = case["rid"]
        emitted = responses[rid]["output_ids"]
        rows: dict[int, dict[str, Any]] = {}
        relevant = [event for event in events if event["context"].get("request_ids") == [rid]]
        visits = sorted({event["context"]["visit_index"] for event in relevant})
        if not visits:
            raise ValueError("request has no worker observations")
        for visit in visits:
            group = [event for event in relevant if event["context"]["visit_index"] == visit]
            validate_route_audits(group)
            ctx = group[0]["context"]
            req = ctx["requests"][0]
            prefix = req["output_ids"]
            if req.get("require_reasoning") is not case["require_reasoning"]:
                raise ValueError("actual worker reasoning-counter flag differs from declaration")
            if req["origin_input_ids"] != case["input_ids"] or prefix != emitted[: len(prefix)]:
                raise ValueError("observed scheduler context differs from emitted request history")
            samplers = [event for event in group if event["stage"] == "sampler_result"]
            native = sorted(
                (event for event in group if event["stage"] == "row_result"),
                key=lambda event: event["payload"]["row_index"],
            )
            entries = [event for event in group if event["stage"] == "accept_entry"]
            exits = [event for event in group if event["stage"] == "accept_exit"]
            if not prefix:
                if len(samplers) != 1 or native or entries or exits:
                    raise ValueError("prefill must have exactly one ordinary native sample")
                draws = samplers
            else:
                if samplers or len(entries) != 1 or len(exits) != 1 or not native:
                    raise ValueError("decode visit lacks one native verification block")
                enter, leave = event_arrays(root, entries[0]), event_arrays(root, exits[0])
                validate_selector_proposal(entries[0], enter)
                candidates = enter["candidates"].reshape(-1).tolist()
                accepted = int(leave["accept_len"].item())
                committed = int(leave["commit_lens"].item())
                if (
                    len(candidates) != 8
                    or candidates[0] != prefix[-1]
                    or committed != accepted + 1
                    or len(native) != committed
                    or [e["payload"]["row_index"] for e in native] != list(range(committed))
                ):
                    raise ValueError("native rows do not match anchor/acceptance/commit length")
                if int(enter["prefix_lens"].item()) != len(case["input_ids"]) + len(prefix) - 1:
                    raise ValueError(
                        "verify cache prefix does not match the actual anchor position"
                    )
                positions = enter["positions"].reshape(-1).tolist()
                expected_positions = list(
                    range(
                        len(case["input_ids"]) + len(prefix) - 1,
                        len(case["input_ids"]) + len(prefix) + 7,
                    )
                )
                if positions != expected_positions:
                    raise ValueError("verify positions do not match the actual committed prefix")
                actual_tokens = [
                    int(event_arrays(root, event)["tokens"].item()) for event in native
                ]
                if (
                    leave["out_tokens"].reshape(-1).tolist()[:committed] != actual_tokens
                    or actual_tokens[:accepted] != candidates[1 : accepted + 1]
                    or actual_tokens[-1] != int(leave["bonus"].item())
                ):
                    raise ValueError("committed proposal/bonus differs from actual native draws")
                draws = native
            for offset, event in enumerate(draws):
                index = len(prefix) + offset
                arrays = event_arrays(root, event)
                validate_row_arrays(arrays)
                settings = observed_sampling(
                    root,
                    event,
                    arrays,
                    entry=entries[0] if event["stage"] == "row_result" else None,
                )
                require_sampling_settings(settings, case)
                if event["stage"] == "row_result":
                    actual_position = int(enter["positions"].reshape(-1)[offset])
                else:
                    actual_position = sampler_position(arrays)
                if actual_position != len(case["input_ids"]) + index - 1:
                    raise ValueError("actual native sampling position differs from its prefix")
                if event["stage"] == "row_result":
                    import numpy as np

                    if settings["route"] == "filtered":
                        valid = arrays.get("valid")
                        if (
                            valid is None
                            or valid.shape != (1,)
                            or valid.dtype != np.dtype("bool")
                            or not bool(valid.all())
                        ):
                            raise ValueError(
                                "native filtered validity missing or false; evidence retained"
                            )
                    elif "valid" in arrays or event["payload"].get("valid", "missing") is not None:
                        raise ValueError(
                            "unfiltered native validity must be explicitly unavailable"
                        )
                token = int(arrays["tokens"].item())
                if index >= len(emitted):
                    continue  # Retained in raw trace, explicitly outside the emitted-prefix gate.
                if index in rows or token != emitted[index]:
                    raise ValueError("emitted ID lacks a unique matching native draw")
                rows[index] = {
                    "output_index": index,
                    "token": token,
                    "input_ids": case["input_ids"],
                    "prefix_output_ids": emitted[:index],
                    "arrays": event["arrays"],
                    "arrays_sha256": event["arrays_sha256"],
                    "array_keys": event["array_keys"],
                    "stage": event["stage"],
                    "visit_index": visit,
                    "route": settings["route"],
                    "payload": event["payload"],
                    "sampling": settings,
                    "sampling_entry": entries[0] if event["stage"] == "row_result" else None,
                    "requested_sampling": {
                        key: case[key] for key in ("temperature", "top_k", "top_p", "route")
                    },
                    "require_reasoning": case["require_reasoning"],
                    "sampler_position": actual_position,
                }
        if sorted(rows) != list(range(len(emitted))):
            raise ValueError("emitted trajectory contains unobserved token positions")
        result[rid] = [rows[index] for index in range(len(emitted))]
    known = {case["rid"] for case in cases}
    if any(
        event["context"].get("phase") == "request"
        and set(event["context"].get("request_ids", [])) - known
        for event in events
    ):
        raise ValueError("unexpected request present in speculative evidence")
    return result


def observed_sampling(
    root: Path,
    event: dict[str, Any],
    arrays: dict[str, Any],
    *,
    entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import numpy as np

    metadata = event["payload"]
    native = event["stage"] == "row_result"
    temperature_key = "temperature" if native else "temperatures"
    required = {
        "temperature": (temperature_key, (1, 1), "float32"),
        "top_k": ("top_ks", (1,), "int32"),
        "top_p": ("top_ps", (1,), "float32"),
    }
    settings = {}
    for name, (key, shape, dtype) in required.items():
        value = arrays.get(key)
        if value is None or value.shape != shape or value.dtype != np.dtype(dtype):
            raise ValueError("missing or malformed actual sampling metadata: " + key)
        settings[name] = value.item()
    if native:
        if entry is None:
            raise ValueError("native row has no actual sampling entry")
        entry_values = event_arrays(root, entry)
        for key, source_key in (
            ("temperatures", temperature_key),
            ("top_ks", "top_ks"),
            ("top_ps", "top_ps"),
        ):
            if key not in entry_values or not byte_equal(entry_values[key], arrays[source_key]):
                raise ValueError("native row and actual block settings differ")
        min_ps = entry_values.get("min_ps")
        flags = entry["payload"]["sampling_info"]
    else:
        min_ps, flags = arrays.get("min_ps"), metadata
    if min_ps is None or min_ps.shape != (1,) or min_ps.dtype != np.dtype("float32"):
        raise ValueError("missing or malformed actual min-p metadata")
    settings["min_p"] = min_ps.item()
    route = {
        "flashinfer_joint": "filtered",
        "torch_unfiltered": "unfiltered",
        "filtered": "filtered",
        "unfiltered": "unfiltered",
    }.get(metadata.get("route"))
    if route is None:
        raise ValueError("missing or unknown actual native sampling route")
    settings["route"] = route
    expected_flags = {
        "need_top_k_sampling": settings["top_k"] != TOP_K_ALL,
        "need_top_p_sampling": settings["top_p"] < 1,
        "need_min_p_sampling": False,
        "is_all_greedy": False,
        "is_any_greedy": False,
    }
    if any(flags.get(key) is not value for key, value in expected_flags.items()):
        raise ValueError("actual filter flags contradict sampling tensors")
    if "sampling_seed" not in flags or flags["sampling_seed"] is not None:
        raise ValueError("missing or unsupported actual per-request seed")
    if route != (
        "filtered"
        if any(expected_flags[key] for key in ("need_top_k_sampling", "need_top_p_sampling"))
        else "unfiltered"
    ):
        raise ValueError("actual route contradicts actual filter flags")
    return settings


def require_sampling_settings(actual: dict[str, Any], case: dict[str, Any]) -> None:
    import numpy as np

    expected = {
        "temperature": float(np.float32(case["temperature"])),
        "top_k": TOP_K_ALL if case["top_k"] == -1 else case["top_k"],
        "top_p": float(np.float32(case["top_p"])),
        "min_p": 0.0,
        "route": case["route"],
    }
    if actual != expected:
        raise ValueError("observed native sampling settings differ from frozen request")


def sampler_position(arrays: dict[str, Any]) -> int:
    import numpy as np

    positions = arrays.get("positions")
    if (
        positions is None
        or positions.shape != (1,)
        or positions.dtype not in (np.dtype("int32"), np.dtype("int64"))
    ):
        raise ValueError("missing or malformed actual singleton sampler position")
    return int(positions.item())


def validate_row_arrays(arrays: dict[str, Any]) -> None:
    import numpy as np

    for name in ("raw_logits", "probabilities"):
        value = arrays[name]
        if (
            value.shape != (1, VOCAB_SIZE)
            or value.dtype != np.dtype("float32")
            or not np.isfinite(value).all()
        ):
            raise ValueError("saved conditional row has invalid FP32 geometry or values")
    probabilities = arrays["probabilities"]
    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
        or not probabilities.any()
        or abs(float(probabilities.sum(dtype=np.float64)) - 1.0) > PROBABILITY_MASS_TOLERANCE
    ):
        raise ValueError("saved probabilities are invalid")
    token = arrays["tokens"]
    if (
        token.shape != (1,)
        or token.dtype != np.dtype("int32")
        or not 0 <= int(token.item()) < VOCAB_SIZE
    ):
        raise ValueError("saved native token has invalid shape, dtype or vocabulary index")
    for name in ("rng_before", "rng_after"):
        value = arrays[name]
        if value.ndim != 1 or value.dtype != np.dtype("uint8") or value.size == 0:
            raise ValueError("saved CUDA RNG state has invalid shape or dtype")
    if arrays["rng_before"].shape != arrays["rng_after"].shape:
        raise ValueError("saved CUDA RNG state geometry changed")


def byte_equal(left: Any, right: Any) -> bool:
    return bool(
        left.shape == right.shape
        and left.dtype == right.dtype
        and left.tobytes() == right.tobytes()
    )


def compare_replay(
    root: Path,
    rows: dict[str, list[dict[str, Any]]],
    events: list[dict[str, Any]],
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    comparisons = []
    observed = [event for event in events if event["stage"] == "sampler_result"]
    if len(observed) != sum(map(len, rows.values())):
        raise ValueError("AR replay coverage differs from the emitted trajectory")
    seen = set()
    for event in observed:
        row = replay_row(event["context"], rows)
        rid = event["context"]["request_ids"][0]
        key = (rid, row["output_index"])
        if key in seen or event["payload"]["forced_token"] != row["token"]:
            raise ValueError("duplicate AR step or wrong forced continuation")
        seen.add(key)
        control, candidate = event_arrays(root, event), event_arrays(root, row)
        validate_row_arrays(control)
        validate_row_arrays(candidate)
        candidate_settings = observed_sampling(
            root, row, candidate, entry=row.get("sampling_entry")
        )
        control_settings = observed_sampling(root, event, control)
        require_sampling_settings(candidate_settings, row["requested_sampling"])
        require_sampling_settings(control_settings, row["requested_sampling"])
        if sampler_position(control) != row["sampler_position"]:
            raise ValueError("AR actual sampler position differs from speculative conditional row")
        if "rng_before_reset" not in control:
            raise ValueError("AR replay omitted the natural RNG state before diagnostic reset")
        if candidate_settings != control_settings or candidate_settings != row["sampling"]:
            raise ValueError("effective sampling settings differ across replay observations")
        equality = {
            name: byte_equal(control[name], candidate[name])
            for name in ("raw_logits", "probabilities", "tokens", "rng_before", "rng_after")
        }
        comparisons.append(
            {"rid": rid, "index": row["output_index"], **equality, "passed": all(equality.values())}
        )
    stops = {}
    for rid in rows:
        a, b = before[rid], after[rid]
        stops[rid] = a["output_ids"] == b["output_ids"] and all(
            a["meta_info"].get(key) == b["meta_info"].get(key)
            for key in ("finish_reason", "completion_tokens", "reasoning_tokens")
        )
    return {
        "status": "diagnostic_collection_complete",
        "scope": plan()["scope"],
        "finite_conditional_gate": "passed"
        if all(row["passed"] for row in comparisons) and all(stops.values())
        else "failed",
        "rows": comparisons,
        "stops": stops,
        "full_model_validated": False,
        "global_rng_parity_validated": False,
        "post_terminal_verifier_draws": "retained; excluded from emitted-prefix comparison",
        "original_historical_failures": "unchanged",
    }


def server_command(*, speculative: bool) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--host",
        "127.0.0.1",
        "--port",
        "30000",
        "--model-path",
        TARGET,
        "--revision",
        TARGET_REVISION,
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--context-length",
        "8192",
        "--max-running-requests",
        "1",
        "--disable-radix-cache",
        "--skip-server-warmup",
        "--disable-overlap-schedule",
        "--mamba-ssm-dtype",
        "float32",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--attention-backend",
        "fa3",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--random-seed",
        str(STARTUP_SEED),
        "--sampling-backend",
        "flashinfer",
    ]
    if speculative:
        command += [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            DRAFT,
            "--speculative-draft-model-revision",
            DRAFT_REVISION,
            "--speculative-num-draft-tokens",
            "8",
            "--speculative-draft-attention-backend",
            "fa3",
            "--speculative-accept-threshold-single",
            "1.0",
            "--speculative-accept-threshold-acc",
            "1.0",
        ]
    return command


def remaining(deadline: float) -> float:
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("declared shared750-second work deadline exhausted")
    return value


def stop_group(server: subprocess.Popen[bytes]) -> None:
    with suppress(ProcessLookupError):
        os.killpg(server.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        server.wait(timeout=10)
    with suppress(ProcessLookupError):
        os.killpg(server.pid, signal.SIGKILL)
    server.wait(timeout=10)


def wait_ready(server: subprocess.Popen[bytes], deadline: float) -> None:
    while server.poll() is None:
        try:
            with urlopen(
                "http://127.0.0.1:30000/ready", timeout=min(2, remaining(deadline))
            ) as reply:
                if reply.status == 200:
                    return
        except (HTTPError, URLError, TimeoutError):
            remaining(deadline)
        time.sleep(min(1, remaining(deadline)))
    raise RuntimeError("server exited before readiness")


def audit_server(info: Any, *, speculative: bool) -> None:
    args = info if isinstance(info, dict) else {}
    expected = {
        "model_path": TARGET,
        "revision": TARGET_REVISION,
        "dtype": "bfloat16",
        "kv_cache_dtype": "bfloat16",
        "context_length": 8192,
        "max_running_requests": 1,
        "disable_radix_cache": True,
        "skip_server_warmup": True,
        "disable_overlap_schedule": True,
        "mamba_ssm_dtype": "float32",
        "mamba_radix_cache_strategy": "extra_buffer",
        "attention_backend": "fa3",
        "cuda_graph_backend_decode": "disabled",
        "cuda_graph_backend_prefill": "disabled",
        "random_seed": STARTUP_SEED,
        "sampling_backend": "flashinfer",
        "tp_size": 1,
        "enable_deterministic_inference": False,
        "rl_on_policy_target": None,
    }
    if speculative:
        expected.update(
            speculative_algorithm="DFLASH",
            speculative_num_draft_tokens=8,
            speculative_draft_model_path=DRAFT,
            speculative_draft_model_revision=DRAFT_REVISION,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
    elif args.get("speculative_algorithm") is not None:
        raise ValueError("AR control unexpectedly enabled speculative decoding")
    if any(key not in args or args[key] != value for key, value in expected.items()):
        raise ValueError("server audit differs from the frozen model/runtime declaration")


def restore_sources(package: Path, patches: Path, names: list[tuple[str, str]]) -> None:
    for name, relative in reversed(names):
        destination = safe_file(package, relative)
        original = safe_file(patches / name, "original.py").read_bytes()
        candidate = safe_file(patches / name, "candidate.py").read_bytes()
        if destination.read_bytes() != candidate:
            raise ValueError("installed candidate changed before target restoration")
        destination.write_bytes(original)
        if destination.read_bytes() != original:
            raise ValueError("exact target source restoration failed")
        for cache in destination.parent.glob("__pycache__/" + destination.stem + ".*.pyc"):
            cache.unlink()


def apply_candidates(package: Path, root: Path) -> list[tuple[str, str]]:
    from specdec_robustness import (
        dflash_native_verifier,
        gdn_patch,
        native_worker_patch,
        norm_patch,
        reasoning_patch,
        stop_patch,
    )

    specifications = [
        ("gdn", gdn_patch, gdn_patch.apply_alignment),
        ("norm", norm_patch, norm_patch.apply_norm_alignment),
        ("native", dflash_native_verifier, dflash_native_verifier.apply_dflash_native_verifier),
        ("worker", native_worker_patch, native_worker_patch.apply_native_worker_patch),
        ("stopping", stop_patch, stop_patch.apply_accepted_block_stopping),
        ("reasoning", reasoning_patch, reasoning_patch.apply_emitted_prefix_reasoning),
    ]
    names = []
    for name, module, apply in specifications:
        apply(root / name, package_root=package)
        names.append((name, module.RELATIVE))
    return names


def run_phase(
    root: Path, phase: str, cases: list[dict[str, Any]], deadline: float, storage: Any
) -> dict[str, Any]:
    destination = root / phase
    destination.mkdir()
    speculative = phase == "speculative"
    environment = dict(os.environ)
    environment.update(
        SPECDEC_SAMPLING_REPLAY_CHILD="1",
        SPECDEC_SAMPLING_REPLAY_PHASE=phase,
        SPECDEC_SAMPLING_REPLAY_EVIDENCE=str(destination / "sampler"),
        SPECDEC_NATIVE_EVIDENCE_ROOT=str(destination / "native"),
        SPECDEC_SAMPLING_REPLAY_BASE=str(root),
        SPECDEC_SAMPLING_REPLAY_ROWS=str(root / "emitted-rows.json"),
        SPECDEC_SAMPLING_REPLAY_PANEL=str(root / "panel.json"),
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
    )
    if not speculative:
        bootstrap = destination / "bootstrap"
        bootstrap.mkdir()
        (bootstrap / "sitecustomize.py").write_text(
            "from modal_sampling_replay import install_import_observers\n"
            "install_import_observers()\n"
        )
        environment["PYTHONPATH"] = str(bootstrap) + ":" + environment["PYTHONPATH"]
    command = server_command(speculative=speculative)
    write_json(destination / "command.json", command)
    write_json(
        destination / "environment.json",
        {
            key: value
            for key, value in environment.items()
            if key.startswith("SPECDEC_")
            or key in {"PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "SGLANG_ENABLE_GRAPH_POOL_BORROW"}
        },
    )
    responses = {}
    with (destination / "server.log").open("wb") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment
        )
        try:
            wait_ready(server, deadline)
            with urlopen(
                "http://127.0.0.1:30000/server_info", timeout=remaining(deadline)
            ) as reply:
                before = json.load(reply)
            write_json(destination / "server-info-before.json", before)
            audit_server(before, speculative=speculative)
            for case in cases:
                request = payload(case)
                write_json(destination / (case["rid"] + "-request.json"), request)
                call = Request(
                    "http://127.0.0.1:30000/generate",
                    data=json.dumps(request).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(call, timeout=remaining(deadline)) as reply:
                    raw = json.load(reply)
                write_json(destination / (case["rid"] + "-response.json"), raw)
                validate_response(raw, case, speculative=speculative)
                responses[case["rid"]] = raw
                write_json(
                    destination / "progress.json", {"completed": list(responses)}, exclusive=False
                )
                storage.commit()
                remaining(deadline)
            with urlopen(
                "http://127.0.0.1:30000/server_info", timeout=remaining(deadline)
            ) as reply:
                after = json.load(reply)
            write_json(destination / "server-info-after.json", after)
            audit_server(after, speculative=speculative)
            # Counters and uptime may change; frozen startup fields are audited twice.
        finally:
            stop_group(server)
    storage.commit()
    return responses


def run_remote(source: dict[str, Any], approved: bool, storage: Any) -> dict[str, Any]:
    if not approved or storage is None:
        raise ValueError("explicit approved spending and existing volume required")
    require_declared_protocol(source)
    run_id = source["run_id"]
    if re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid run identifier")
    deadline = time.monotonic() + WORK_SECONDS
    destination = Path("/data/sampling-replay") / run_id
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = {
        "status": "starting",
        "completed_phases": [],
        "finite_conditional_gate": "unverified",
        **plan(),
    }
    try:
        write_json(destination / "source.json", source)
        if freeze_sources(ROOT) != source["files"]:
            raise ValueError("staged source differs from the approved source manifest")
        for name in FILES:
            path = destination / "source" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(safe_file(ROOT, name).read_bytes())
        inputs = safe_file(Path("/data/results") / INPUT_RUN, "inputs.json").read_bytes()
        cases = panel(inputs)
        (destination / "inputs.json").write_bytes(inputs)
        write_json(destination / "panel.json", cases)
        for gate in source["gates"]:
            checked = read_gate(Path("/data/kernel-results"), gate["run_id"], gate["kind"])
            if checked != gate:
                raise ValueError("remote component evidence differs from the reviewed evidence")
            gate_bytes = safe_file(
                Path("/data/kernel-results") / gate["run_id"], "evidence/summary.json"
            ).read_bytes()
            (destination / (gate["kind"] + "-gate-summary.json")).write_bytes(gate_bytes)
        if {gate["kind"] for gate in source["gates"]} != {"native", "gdn", "norm"}:
            raise ValueError("required component gates missing")
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate pinned installed engine")
        package = Path(spec.origin).parent
        for relative, expected in (
            ("srt/layers/sampler.py", SAMPLER_BLOB),
            ("srt/managers/tp_worker.py", TP_WORKER_BLOB),
            ("srt/model_executor/model_runner.py", "604a72f4ed7f1eddbe1088aabfb604ac808a47d5"),
            ("srt/entrypoints/http_server.py", "3258cfb9e9746daf86cb886c445e1d015fe2526d"),
            ("srt/managers/io_struct.py", "9629b7aab6219c21f330937a1657f836e675ee9d"),
            ("srt/managers/tokenizer_manager.py", "eb74ca0223168cf4a1c69a61f8c40f2610ec7f89"),
            ("srt/arg_groups/fields/serving.py", "1cb15c02e4da7bf9cf12ef42593a535bb31cf8a0"),
        ):
            path = safe_file(package, relative)
            if git_blob(path.read_bytes()) != expected:
                raise ValueError("installed native replay source differs from pinned source")
            copy = destination / "native-source" / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(path.read_bytes())
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            timeout=remaining(deadline),
        ).stdout.decode()
        (destination / "gpu.csv").write_text(gpu)
        devices = gpu.strip().splitlines()
        if len(devices) != 1 or "H100" not in gpu or float(devices[0].split(",")[-1]) < 78000:
            raise ValueError("requires one H10080GB")
        versions = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=True,
            capture_output=True,
            timeout=remaining(deadline),
        ).stdout
        (destination / "pip-freeze.txt").write_bytes(versions)
        names = apply_candidates(package, destination / "patches")
        write_json(destination / "patch-manifest.json", names)
        status["status"] = "collecting"
        status["compute_started"] = True
        write_json(destination / "status.json", status)
        storage.commit()
        speculative = run_phase(destination, "speculative", cases, deadline, storage)
        status["completed_phases"].append("speculative")
        events = read_events(destination, "speculative")
        rows = emitted_rows(destination, cases, speculative, events)
        write_json(destination / "emitted-rows.json", rows)
        restore_sources(package, destination / "patches", names)
        write_json(
            destination / "target-source-restoration.json",
            {relative: digest(safe_file(package, relative).read_bytes()) for _, relative in names},
        )
        write_json(destination / "status.json", status, exclusive=False)
        storage.commit()
        control = run_phase(destination, "ar-replay", cases, deadline, storage)
        status["completed_phases"].append("ar-replay")
        summary = compare_replay(
            destination, rows, read_events(destination, "ar-replay"), speculative, control
        )
        native_unchanged = {}
        for archived in (destination / "native-source").rglob("*.py"):
            relative = str(archived.relative_to(destination / "native-source"))
            native_unchanged[relative] = (
                safe_file(package, relative).read_bytes() == archived.read_bytes()
            )
        if not native_unchanged or not all(native_unchanged.values()):
            raise ValueError("native baseline source changed during collection")
        summary["native_sources_unchanged"] = native_unchanged
        remaining(deadline)
        write_json(destination / "summary.json", summary)
        status.update(
            status="diagnostic_collection_complete",
            finite_conditional_gate=summary["finite_conditional_gate"],
        )
        return {
            "run_id": run_id,
            "status": status["status"],
            "finite_conditional_gate": status["finite_conditional_gate"],
        }
    except BaseException as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        write_json(destination / "status.json", status, exclusive=False)
        storage.commit()


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, Any]:
    return run_remote(source, approve_spend, volume)


def modal_main(approve_spend: bool = False, component_run: str = "") -> None:
    if not approve_spend or "--detach" not in sys.argv or worker is None or not component_run:
        raise ValueError("requires approved detached launch and reviewed --component-run")
    root = Path(__file__).resolve().parents[1]
    sources = freeze_sources(root)
    panel(safe_file(root / "runs/retrieved" / INPUT_RUN, "inputs.json").read_bytes())
    gates = [
        read_gate(
            root
            / ("runs/native-verifier-retrieved-complete" if kind == "native" else "runs/retrieved"),
            run_id,
            kind,
        )
        for kind, run_id in (("native", component_run), ("gdn", GDN_RUN), ("norm", NORM_RUN))
    ]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("invalid git revision")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    source = {
        "run_id": run_id,
        "files": sources,
        "gates": gates,
        "git_commit": commit,
        "input_run": INPUT_RUN,
        "inputs_sha256": INPUT_SHA256,
        "plan": plan(),
    }
    receipt = {
        "status": "submitting",
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "volume": VOLUME,
        "remote_run_dir": "/sampling-replay/" + run_id,
        **source,
    }
    path = root / "runs" / ("modal-sampling-replay-launch-" + run_id + ".json")
    write_json(path, receipt)
    call = worker.spawn(source, True)
    receipt.update(status="submitted", call_id=call.object_id)
    print(json.dumps(receipt), flush=True)
    write_json(path, receipt, exclusive=False)


def define_modal_app() -> Any:
    global worker, volume
    import modal  # type: ignore[import-not-found]

    defined = modal.App("sd-native-sampling-replay")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                    "HF_HOME": "/data/cache/hf",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN_PATH": "/tmp/prototype-no-token",
                    "PYTHONUNBUFFERED": "1",
                    "SGLANG_ENABLE_GRAPH_POOL_BORROW": "0",
                }
            )
        )
        root = Path(__file__).resolve().parents[1]
        for name in FILES:
            image = image.add_local_file(root / name, str(ROOT / name))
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
    print(json.dumps(plan(), indent=2))
elif __name__ == "modal_sampling_replay" and os.environ.get("SPECDEC_SAMPLING_REPLAY_CHILD") != "1":
    app = define_modal_app()
