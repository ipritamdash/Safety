"""Experimental child-process integration of the singleton native verifier.

Only the pinned DFlash worker is patched. Its prewarm receives valid singleton
request metadata. DFlash2's selector proposals remain unchanged; non-greedy
acceptance explicitly uses native target draws, before the original selector
acceptance branch. Live guards and passive JSON/NPZ records identify that route.
The AR target sampler remains unchanged. This is integration code awaiting a
separate real-model replay; it establishes no stop/state/end-to-end RNG or speed
claim. Greedy visits retain the original branch and are labelled accordingly.
"""

from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from specdec_robustness import dflash_native_verifier as verifier

MODULE = "sglang.srt.speculative.dflash_worker_v2"
RELATIVE = "srt/speculative/dflash_worker_v2.py"
ORIGINAL_BLOB = "35361a58a518aeac64541c75b76f61666db6a7eb"
CANDIDATE_BLOB = "0c53da0541cc44cce348250deea49c6dd715616d"
MODEL_MODULE = "sglang.srt.models.dflash"
EAGER_MODULE = "sglang.srt.model_executor.runner.eager_runner"
SUPPORT_SOURCES = {
    MODEL_MODULE: ("srt/models/dflash.py", "f3205f3de4ae6302b9f138079ec640d03ac39ae3"),
    EAGER_MODULE: ("srt/model_executor/runner/eager_runner.py",
                   "acb438eb57704dffd9ba8740a65373c8bcd133d8"),
    "sglang.srt.model_executor.model_runner_components.cuda_graph_setup": (
        "srt/model_executor/model_runner_components/cuda_graph_setup.py",
        "5151de063c2537898e28d6638a1e434ad3a11809",
    ),
}
EVIDENCE_ENV = "SPECDEC_NATIVE_EVIDENCE_ROOT"
REPLAY_ENV = "SPECDEC_SAMPLING_REPLAY_CHILD"
VOCABULARY = 248320
SLOTS = 8
NEW_PREWARM = '''    def prewarm_sampling(self) -> SamplingPrewarmResult:
        from specdec_robustness.native_worker_patch import prewarm_native_worker
        return prewarm_native_worker(self)
'''
ACCEPT_ENTER = '''        from specdec_robustness.native_worker_patch import (
            native_accept_enter, native_accept_exit,
        )
        native_accept_enter(
            self, candidates=candidates, next_token_logits=next_token_logits,
            sampling_info=sampling_info, prefix_lens=prefix_lens, bs=bs,
        )
'''
ACCEPT_EXIT = '''        native_accept_exit(
            self, candidates=candidates, accept_len=accept_len, bonus=bonus,
            commit_lens=commit_lens, out_tokens=out_tokens,
            new_seq_lens=new_seq_lens,
        )
'''
NATIVE_ACCEPT_FIRST = '''        if not _is_all_greedy(sampling_info):
            # Keep selector proposals; replace only stochastic acceptance.
            accept_len, bonus = compute_dflash_sampling_correct_drafts_and_bonus(
                candidates=candidates,
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                max_top_k=draft_input.max_top_k,
                uniform_top_k_value=draft_input.uniform_top_k_value,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, accept_len)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus)
            out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)
'''
FORWARD_ENTER = '''        from specdec_robustness.native_worker_patch import (
            native_forward_enter, record_native_worker_event,
        )
        native_forward_enter(self, batch)
'''
STATE_EXIT = '''        record_native_worker_event("verify_state_exit", {
            "positions": positions, "prefix_lens": prefix_lens,
            "seq_lens_pre_verify": seq_lens_pre_verify,
            "new_seq_lens": new_seq_lens, "commit_lens": commit_lens,
            "bonus": bonus, "out_tokens": out_tokens,
            "can_run_cuda_graph": can_run_cuda_graph,
            "mamba_verify_commit_enabled": self._need_mamba_verify_commit,
        })
'''


class EvidenceRecorder:
    """Synchronous CPU copies; no RNG draws and no retained GPU tensor references."""

    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=False)
        self.root, self.index = root, 0

    def write(self, stage: str, payload: dict[str, Any], context: dict[str, Any]) -> None:
        if re.fullmatch(r"[A-Za-z0-9_-]+", stage) is None:
            raise ValueError("invalid native evidence stage")
        arrays: dict[str, Any] = {}

        def pack(value: Any, name: str) -> Any:
            if hasattr(value, "detach"):
                array = value.detach().cpu().numpy().copy()
                arrays[name] = array
                return {"array": name, "shape": list(array.shape), "dtype": str(array.dtype),
                        "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
            if isinstance(value, np.ndarray):
                arrays[name] = value.copy()
                return {"array": name, "shape": list(value.shape), "dtype": str(value.dtype),
                        "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
            if type(value) is float and not math.isfinite(value):
                return {"nonfinite_float": repr(value)}
            if value is None or type(value) in (str, int, bool, float):
                return value
            if isinstance(value, dict):
                return {key: pack(item, name + "__" + key) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [pack(item, name + "__" + str(i)) for i, item in enumerate(value)]
            raise TypeError(f"unsupported native evidence type at {name}: {type(value).__name__}")

        record = {"index": self.index, "stage": stage, "context": copy.deepcopy(context),
                  "payload": pack(payload, "data")}
        stem = f"{self.index:06d}-{stage}"
        path = self.root / (stem + ".npz")
        with path.open("xb") as stream:
            np.savez(stream, **arrays)
        record["arrays_file"] = path.name
        record["arrays_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        encoded = json.dumps(record, indent=2) + "\n"
        with (self.root / (stem + ".json")).open("x") as text_stream:
            text_stream.write(encoded)
        with (self.root / "events.jsonl").open("a") as index_stream:
            index_stream.write(json.dumps({"index": self.index, "stage": stage,
                                           "record": stem + ".json"}) + "\n")
        self.index += 1


@dataclass
class _Session:
    worker: Any
    bindings: Any
    recorder: EvidenceRecorder
    pid: int
    context: dict[str, Any] = field(default_factory=lambda: {"phase": "setup"})
    visits: int = 0


_session: _Session | None = None


def _current(worker: Any = None) -> _Session:
    if _session is None or _session.pid != os.getpid():
        raise ValueError("native worker was not initialized in this serving child")
    if worker is not None and _session.worker is not worker:
        raise ValueError("native worker identity changed in the serving child")
    return _session


def current_native_worker_context() -> dict[str, Any]:
    """Context for a separately declared Sampler.forward replay observer."""
    return copy.deepcopy(_current().context)


def record_native_worker_event(stage: str, payload: dict[str, Any]) -> None:
    session = _current()
    session.recorder.write(stage, payload, session.context)


def _bindings() -> Any:
    module = importlib.import_module(MODULE)
    if (module.__file__ is None
            or verifier.git_blob(Path(module.__file__).read_bytes()) != CANDIDATE_BLOB):
        raise ValueError("live worker source differs from declared candidate")
    utils = importlib.import_module(verifier.MODULE)
    if (utils.__file__ is None
            or verifier.git_blob(Path(utils.__file__).read_bytes()) != verifier.CANDIDATE_BLOB):
        raise ValueError("live DFlash stochastic helper is not the declared native verifier")
    if (module.compute_dflash_sampling_correct_drafts_and_bonus
            is not utils.compute_dflash_sampling_correct_drafts_and_bonus):
        raise ValueError("worker holds a different stochastic helper binding")
    for name, (_, blob) in SUPPORT_SOURCES.items():
        support = importlib.import_module(name)
        if (support.__file__ is None
                or verifier.git_blob(Path(support.__file__).read_bytes()) != blob):
            raise ValueError(f"live supporting source differs from pinned source: {name}")
    return module


def _snapshot(worker: Any, module: Any) -> dict[str, Any]:
    execution, parallel = module.get_exec(), module.get_parallel()
    schedule, spec = module.get_schedule(), module.get_spec()
    eager = importlib.import_module(EAGER_MODULE).EagerRunner
    model = importlib.import_module(MODEL_MODULE)
    runners = [worker._target_worker.model_runner, worker.draft_model_runner]
    graph_config = execution.graph.cuda_graph_config
    return {
        "sampling_backend": execution.kernel.sampling_backend,
        "tp_sizes": [parallel.tp_group.world_size]
        + [runner.tp_group.world_size for runner in runners]
        + [runner.tp_size for runner in runners],
        "pp_size": parallel.pp_size, "dp_attention": parallel.enable_dp_attention,
        "overlap": [not schedule.disable_overlap_schedule,
                    worker._target_worker.enable_overlap, worker._draft_worker.enable_overlap],
        "graph_backends_disabled": [graph_config.decode.backend == module.Backend.DISABLED,
                                    graph_config.prefill.backend == module.Backend.DISABLED],
        "graph_backend_names": [str(graph_config.decode.backend),
                                str(graph_config.prefill.backend)],
        "graph_runners": [{
            "decode_present": runner.decode_cuda_graph_runner is not None,
            "decode_type": type(runner.decode_cuda_graph_runner).__name__,
            "decode_qualified_type": type(runner.decode_cuda_graph_runner).__module__
            + "." + type(runner.decode_cuda_graph_runner).__qualname__,
            "decode_eager_or_none": runner.decode_cuda_graph_runner is None
            or (type(runner.decode_cuda_graph_runner) is eager
                and runner.decode_cuda_graph_runner is runner.eager_runner),
            "decode_eager_identity": runner.decode_cuda_graph_runner is runner.eager_runner,
            "decode_captured": runner.decode_cuda_graph_captured,
            "prefill_eager_or_none": runner.prefill_cuda_graph_runner is None
            or (type(runner.prefill_cuda_graph_runner) is eager
                and runner.prefill_cuda_graph_runner is runner.eager_runner),
            "prefill_type": type(runner.prefill_cuda_graph_runner).__name__,
        } for runner in runners],
        "draft_sampler_present": worker._draft_sampler is not None,
        "graph_pool_borrow": module.graph_pool_borrow_enabled(),
        "selector_present": worker.selector is not None,
        "selector_sample_present": worker._selector_sample is not None,
        "selector_sampling_enabled": worker._selector_sampling_enabled,
        "selector_type": type(worker.selector).__name__,
        "selector_exact_class": type(worker.selector) is model.CandidateSelector,
        "selector_bound_to_draft": worker.selector is worker.draft_model.candidate_selector,
        "draft_exact_class": type(worker.draft_model) is model.DFlash2DraftModel,
        "draft_runner_identity": worker.draft_model is worker.draft_model_runner.model,
        "stochastic_verifier_route": "native-target-match",
        "selector_acceptance_enabled": False,
        "lilicorr_present": worker.lilicorr is not None,
        "lilicorr_sampling": worker._lilicorr_sampling_enabled, "domino": worker._is_domino,
        "simulate_accept_length": module.SIMULATE_ACC_LEN,
        "deterministic_inference": execution.deterministic.enable_deterministic_inference,
        "rl_on_policy_target": execution.deterministic.rl_on_policy_target,
        "thresholds": [spec.speculative_accept_threshold_single,
                       spec.speculative_accept_threshold_acc],
        "algorithm": spec.speculative_algorithm,
        "block_sizes": [worker.block_size, spec.speculative_num_draft_tokens],
        "vocabulary": worker.model_runner.model_config.vocab_size,
        "max_running_requests": worker.model_runner.max_running_requests,
        "prewarm_batch_size": worker._prewarm_batch_size(worker.block_size),
        "sampling_verify_available": module.is_dflash_sampling_verify_available(),
    }


def audit_native_worker(worker: Any) -> verifier.NativeRuntime:
    session = _current(worker)
    facts = _snapshot(worker, session.bindings)
    record_native_worker_event("runtime_audit", facts)
    if (any(type(size) is not int or size != 1 for size in facts["tp_sizes"])
            or facts["pp_size"] != 1 or facts["dp_attention"] is not False):
        raise ValueError("native worker requires single TP/PP and no DP attention")
    graphs = (not all(facts["graph_backends_disabled"])
              or facts["draft_sampler_present"] or facts["graph_pool_borrow"]
              or any(not row["decode_eager_or_none"] or row["decode_captured"]
                     or not row["prefill_eager_or_none"] for row in facts["graph_runners"]))
    if not all(facts[name] is True for name in (
        "selector_present", "selector_sampling_enabled", "selector_exact_class",
        "selector_bound_to_draft", "draft_exact_class", "draft_runner_identity",
    )):
        raise ValueError("native worker requires the pinned DFlash2 selector proposal binding")
    # NativeRuntime's selector flag describes acceptance, not proposal generation.
    # The exact worker source sends every stochastic chain to the native helper.
    selector = any(facts[name] for name in (
        "selector_acceptance_enabled", "lilicorr_present", "lilicorr_sampling", "domino",
    ))
    simulated = float(facts["simulate_accept_length"])
    if not math.isfinite(simulated):
        raise ValueError("invalid simulated acceptance setting")
    if (facts["thresholds"] != [1., 1.] or facts["algorithm"] != "DFLASH"
            or facts["block_sizes"] != [SLOTS, SLOTS] or facts["vocabulary"] != VOCABULARY
            or facts["max_running_requests"] != 1 or facts["prewarm_batch_size"] != 1
            or facts["sampling_verify_available"] is not True):
        raise ValueError("native worker has unsupported algorithm/shape/threshold/capacity")
    result = verifier.NativeRuntime(
        sampling_backend=facts["sampling_backend"], tensor_parallel_size=1,
        cuda_graph_enabled=bool(graphs), overlap_enabled=any(facts["overlap"]),
        selector_enabled=selector, simulated_acceptance=simulated > 0,
        deterministic_inference=facts["deterministic_inference"],
        rl_on_policy_target=facts["rl_on_policy_target"], scope="worker",
    )
    verifier.validate_runtime(result)
    return result


def _install(worker: Any) -> _Session:
    global _session
    if _session is not None:
        raise ValueError("native worker setup already ran; use a fresh serving child")
    root = os.environ.get(EVIDENCE_ENV)
    if not root or not Path(root).is_absolute():
        raise ValueError(f"{EVIDENCE_ENV} must explicitly name an absolute evidence directory")
    recorder = EvidenceRecorder(Path(root) / f"child-{os.getpid()}")
    recorder.write("setup_enter", {"pid": os.getpid(), "worker_type": type(worker).__name__}, {})
    module = _bindings()
    if type(worker) is not module.DFlashWorkerV2:
        raise ValueError("expected the exact pinned DFlashWorkerV2 class")
    _session = _Session(worker, module, recorder, os.getpid())
    verifier.configure_native_runtime(lambda: audit_native_worker(worker),
                                      observer=record_native_worker_event)
    hook = os.environ.get(REPLAY_ENV)
    if hook not in (None, "0", "1"):
        raise ValueError(f"unsupported {REPLAY_ENV} value")
    if hook == "1":
        replay = importlib.import_module("modal_sampling_replay")
        if replay.__file__ is None:
            raise ValueError("replay observer source is unavailable")
        source = Path(replay.__file__).read_bytes()
        (recorder.root / "sampling-replay-observer.py").write_bytes(source)
        record_native_worker_event("replay_observer_install", {
            "module": "modal_sampling_replay", "sha256": hashlib.sha256(source).hexdigest(),
        })
        replay.install_sampler_observer()
    record_native_worker_event("setup_complete", {
        "replay_observer_enabled": hook == "1", "full_model_validated": False,
        "stopping_validated": False, "state_validated": False,
        "rng_through_request_termination_validated": False,
    })
    return _session


def prewarm_native_worker(worker: Any) -> Any:
    """Four declared helper calls: cold+measured for each real sampling route."""
    session = _install(worker)
    module, torch = session.bindings, session.bindings.torch
    candidates = torch.zeros((1, SLOTS), dtype=torch.int64, device=worker.device)
    logits = torch.full((SLOTS, VOCABULARY), -1000., dtype=torch.float32, device=worker.device)
    logits[:, 0] = 0.
    peaks = []
    for arm, k, p in (("filtered", 20, .95), ("unfiltered", verifier.TOP_K_ALL, 1.)):
        info = module.SamplingBatchInfo(
            temperatures=torch.ones((1, 1), dtype=torch.float32, device=worker.device),
            top_ks=torch.full((1,), k, dtype=torch.int32, device=worker.device),
            top_ps=torch.full((1,), p, dtype=torch.float32, device=worker.device),
            min_ps=torch.zeros((1,), dtype=torch.float32, device=worker.device),
            is_all_greedy=False, is_any_greedy=False, need_top_k_sampling=k != verifier.TOP_K_ALL,
            need_top_p_sampling=p < 1, need_min_p_sampling=False, vocab_size=VOCABULARY,
        )
        for phase in ("cold", "measured"):
            session.context = {"phase": "warmup", "arm": arm, "measurement": phase}
            record_native_worker_event("warmup_input", {
                "candidates": candidates, "logits": logits, "temperatures": info.temperatures,
                "top_ks": info.top_ks, "top_ps": info.top_ps, "min_ps": info.min_ps,
            })
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_stats()["allocated_bytes.all.current"]
            accepted, bonus = module.compute_dflash_sampling_correct_drafts_and_bonus(
                candidates=candidates, next_token_logits=logits, sampling_info=info,
                max_top_k=None, uniform_top_k_value=None,
            )
            torch.cuda.synchronize()
            peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"] - baseline
            record_native_worker_event("warmup_outcome", {
                "accept_len": accepted, "bonus": bonus, "logits_after": logits,
                "candidates_after": candidates, "baseline_allocated_bytes": baseline,
                "peak_additional_bytes": peak, "rng_after": torch.cuda.get_rng_state(),
            })
            if (tuple(accepted.shape) != (1,) or tuple(bonus.shape) != (1,)
                    or accepted.dtype != torch.int32 or bonus.dtype != torch.int64
                    or accepted.item() != SLOTS - 1 or bonus.item() != 0 or peak < 0):
                raise ValueError("valid singleton warmup did not traverse the full declared chain")
            if (not torch.all(candidates == 0).item() or not torch.all(logits[:, 0] == 0).item()
                    or not torch.all(logits[:, 1:] == -1000.).item()):
                raise ValueError("native warmup mutated its candidate/logit inputs")
            if phase == "measured":
                peaks.append(peak)
    input_bytes = logits.numel() * logits.element_size()
    result = module.SamplingPrewarmResult(
        sampling_input_bytes=input_bytes, sampling_headroom_bytes=max(peaks) + input_bytes,
    )
    worker.model_runner.sampling_prewarm_result = result
    record_native_worker_event("warmup_complete", {
        "input_bytes": input_bytes, "measured_peaks": peaks,
        "sampling_headroom_bytes": max(peaks) + input_bytes,
        "old_zero_top_k_warmup_used": False, "synthetic_logits": True,
    })
    session.context = {"phase": "ready"}
    return result


def native_forward_enter(worker: Any, batch: Any) -> None:
    session = _current(worker)
    session.visits += 1
    requests = [{"rid": req.rid, "origin_input_ids": list(req.origin_input_ids),
                 "output_ids": list(req.output_ids), "require_reasoning": req.require_reasoning}
                for req in batch.reqs]
    session.context = {
        "phase": "request", "visit_index": session.visits,
        "forward_mode": getattr(batch.forward_mode, "name", str(batch.forward_mode)),
        "is_extend": batch.forward_mode.is_extend(), "is_decode": batch.forward_mode.is_decode(),
        "request_ids": [r["rid"] for r in requests],
        "requests": requests, "return_logprob": batch.return_logprob,
        "native_verifier_expected": not batch.forward_mode.is_extend()
        and not batch.is_extend_in_batch and batch.sampling_info is not None
        and not batch.sampling_info.is_all_greedy,
    }
    record_native_worker_event("forward_entry", {
        "seq_lens": batch.seq_lens, "req_pool_indices": batch.req_pool_indices,
        "is_extend_in_batch": batch.is_extend_in_batch,
    })
    audit_native_worker(worker)
    if len(batch.reqs) != 1 or len(batch.seq_lens) != 1:
        raise ValueError("native worker accepts singleton request batches only")


def native_accept_enter(
    worker: Any, *, candidates: Any, next_token_logits: Any,
    sampling_info: Any, prefix_lens: Any, bs: int,
) -> None:
    record_native_worker_event("accept_entry", {
        "candidates": candidates, "raw_adjusted_logits": next_token_logits,
        "prefix_lens": prefix_lens, "bs": bs,
        "positions": worker._draft_block_positions_buf[:bs],
        "native_verifier_expected": sampling_info is not None and not sampling_info.is_all_greedy,
        "verifier_route": "native-target-match" if sampling_info is not None
        and not sampling_info.is_all_greedy else "stock-greedy",
        "selector_proposal_sample": worker._selector_sample,
        "sampling_info": None if sampling_info is None else {
            key: getattr(sampling_info, key) for key in (
                "temperatures", "top_ks", "top_ps", "min_ps", "need_top_k_sampling",
                "need_top_p_sampling", "need_min_p_sampling", "is_all_greedy", "is_any_greedy",
                "sampling_seed",
            )
        },
    })
    audit_native_worker(worker)
    if bs != 1 or tuple(candidates.shape) != (1, SLOTS):
        raise ValueError("native worker accept requires one eight-slot chain")
    if sampling_info is None:
        raise ValueError("missing sampling metadata at native worker accept")
    if sampling_info.is_all_greedy:
        if worker._selector_sample is not None:
            raise ValueError("greedy acceptance cannot carry stochastic selector state")
    elif (not isinstance(worker._selector_sample, tuple) or len(worker._selector_sample) != 2):
        raise ValueError("stochastic DFlash2 acceptance lacks the original selector proposal")
    context = current_native_worker_context()
    if context["phase"] != "request" or len(context["requests"]) != 1:
        raise ValueError("native acceptance lacks a singleton request visit")
    history = context["requests"][0]["output_ids"]
    if not history or candidates[0, 0].item() != history[-1]:
        raise ValueError("DFlash anchor differs from the recorded request output frontier")


def native_accept_exit(
    worker: Any, *, candidates: Any, accept_len: Any, bonus: Any,
    commit_lens: Any, out_tokens: Any, new_seq_lens: Any,
) -> None:
    _current(worker)
    record_native_worker_event("accept_exit", {
        "accept_len": accept_len, "bonus": bonus, "commit_lens": commit_lens,
        "out_tokens": out_tokens, "new_seq_lens": new_seq_lens,
    })
    accepted = int(accept_len.item())
    if (not 0 <= accepted < SLOTS or int(commit_lens.item()) != accepted + 1
            or int(out_tokens[0, accepted].item()) != int(bonus.item())
            or out_tokens[0, :accepted].tolist() != candidates[0, 1:accepted + 1].tolist()):
        raise ValueError("worker commitment differs from the observed prefix/bonus")


def rewrite_native_worker(data: bytes) -> bytes:
    if verifier.git_blob(data) != ORIGINAL_BLOB:
        raise ValueError("refusing different or already modified DFlash worker source")
    source = data.decode()
    start = source.index("    def prewarm_sampling(self) -> SamplingPrewarmResult:\n")
    end = source.index("\n    def _maybe_build_draft_sampler(self):", start)
    source = source[:start] + NEW_PREWARM + source[end:]
    accept_start = source.index("    def _accept_block(\n")
    dispatch_start = source.index("        if self._selector_sample is not None:\n", accept_start)
    dispatch_end = source.index("        else:\n            target_predict = torch.argmax(",
                                dispatch_start)
    source = source[:dispatch_start] + NATIVE_ACCEPT_FIRST + source[dispatch_end:]
    replacements = (
        ("        new_seq_lens = None\n        target_predict = None\n",
         ACCEPT_ENTER + "        new_seq_lens = None\n        target_predict = None\n"),
        ("        return accept_len, commit_lens, bonus, out_tokens, "
         "new_seq_lens, target_predict\n",
         ACCEPT_EXIT + "        return accept_len, commit_lens, bonus, out_tokens, "
         "new_seq_lens, target_predict\n"),
        ("        self._validate_phase1_sampling_support(batch)\n",
         FORWARD_ENTER + "        self._validate_phase1_sampling_support(batch)\n"),
        ("        return GenerationBatchResult(\n            logits_output=logits_output,\n"
         "            next_token_ids=out_tokens.reshape(-1),\n",
         STATE_EXIT + "        return GenerationBatchResult(\n"
         "            logits_output=logits_output,\n"
         "            next_token_ids=out_tokens.reshape(-1),\n"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("expected one exact worker integration source anchor")
        source = source.replace(old, new)
    candidate = source.encode()
    ast.parse(candidate)
    if verifier.git_blob(candidate) != CANDIDATE_BLOB:
        raise ValueError("native worker candidate differs from its declared hash")
    return candidate


def apply_native_worker_patch(
    evidence: Path, *, package_root: Path | None = None,
) -> dict[str, Any]:
    if MODULE in sys.modules:
        raise ValueError("worker patch must precede importing its module")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path = package_root / RELATIVE
    original = path.read_bytes()
    candidate = rewrite_native_worker(original)
    implementation = Path(__file__).read_bytes()
    supporting = {}
    for name, (relative, expected) in SUPPORT_SOURCES.items():
        data = (package_root / relative).read_bytes()
        if verifier.git_blob(data) != expected:
            raise ValueError(f"supporting source differs from pinned source: {name}")
        supporting[name] = (relative, data)
    evidence.mkdir(parents=True, exist_ok=False)
    for name, data in (("original.py", original), ("candidate.py", candidate),
                       ("implementation.py", implementation)):
        (evidence / name).write_bytes(data)
    for relative, data in supporting.values():
        support_path = evidence / "supporting-source" / relative
        support_path.parent.mkdir(parents=True, exist_ok=True)
        support_path.write_bytes(data)
    (evidence / "change.diff").write_text("".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), candidate.decode().splitlines(keepends=True),
        fromfile="stock/" + RELATIVE, tofile="candidate/" + RELATIVE,
    )))
    record = {
        "module": MODULE, "original_blob": ORIGINAL_BLOB, "candidate_blob": CANDIDATE_BLOB,
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        "implementation_sha256": hashlib.sha256(implementation).hexdigest(),
        "required_native_helper_blob": verifier.CANDIDATE_BLOB, "evidence_env": EVIDENCE_ENV,
        "child_initialization_required": True, "full_model_validated": False,
        "stopping_validated": False, "state_validated": False, "performance_validated": False,
        "target_sampler_source_changed": False, "greedy_branch_preserved": True,
        "selector_proposals_changed": False,
        "stochastic_verifier_route": "native-target-match",
        "selector_acceptance_enabled": False,
        "supporting_sources": {
            name: {"relative": relative, "blob": verifier.git_blob(data),
                   "sha256": hashlib.sha256(data).hexdigest()}
            for name, (relative, data) in supporting.items()
        },
    }
    (evidence / "patch.json").write_text(json.dumps(record, indent=2) + "\n")
    if (MODULE in sys.modules or path.read_bytes() != original
            or Path(__file__).read_bytes() != implementation):
        raise ValueError("worker/implementation changed or was imported while archiving")
    path.write_bytes(candidate)
    if path.read_bytes() != candidate:
        raise ValueError("worker patched source verification failed")
    importlib.invalidate_caches()
    return record
