"""Frozen original-selector model conditional replay; CPU preparation only.

Question: do actual verify logits/p match ordinary AR at identical prefixes with
only the declared Torch target-constructor candidate and named alignment baseline?
One original work.thinking-false request, T1/all/p1, cap32; emitted-prefix and
first-proposed-block AR diagnostic replays. Natural original proposal/rejection
RNG stays active; no target-match verifier, injected coins, same-seed token gate,
or exact distribution claim. Numerical differences remain complete findings.
CLI: --history HISTORY_ROOT --output NEW_DIR --work-seconds 750; --preflight.
The parent owns explicit budget authorization, image/cache staging and launch.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import numpy.typing as npt

DEPENDENCIES = (
    "scripts/original_verifier_model_probe.py",
    "scripts/modal_sampling_replay.py",
    "scripts/selector_probability_probe.py",
    "scripts/joint_support_probe.py",
    "scripts/original_acceptance_probe.py",
    "scripts/original_acceptance_cases.py",
    "scripts/cuda_uniform_probe.py",
    "scripts/target_construction_probe.py",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/gdn_patch.py",
    "src/specdec_robustness/norm_patch.py",
    "src/specdec_robustness/stop_patch.py",
    "src/specdec_robustness/reasoning_patch.py",
)
HOOKS = {
    "sglang.srt.speculative.dflash_worker_v2": "worker",
    "sglang.srt.managers.tp_worker": "ar_worker",
    "sglang.srt.layers.sampler": "sampler",
    "sglang.kernels.ops.speculative.dspark.dspark_accept": "dspark",
    "sglang.srt.models.dflash": "selector",
}
MODEL_RUNNER_BLOB = "604a72f4ed7f1eddbe1088aabfb604ac808a47d5"
_CONTEXT: dict[str, Any] | None = None
_BLOCK: int | None = None
_SEQ = 0
_VISIT = 0


def sibling(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        "original_model_" + name, Path(__file__).with_name(name + ".py")
    )
    if spec is None or spec.loader is None:
        raise ValueError("missing staged helper: " + name)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous
        raise
    return module


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def evidence_action(primary: BaseException | None, action: Callable[[], Any]) -> None:
    try:
        action()
    except BaseException:
        if primary is None:
            raise
        traceback.print_exc(file=sys.stderr)


def cleanup_actions(primary: BaseException | None, actions: list[Callable[[], Any]]) -> None:
    """Attempt every cleanup; a first cleanup failure becomes primary on success."""
    first = primary
    for action in actions:
        try:
            action()
        except BaseException as error:
            if first is None:
                first = error
            else:
                traceback.print_exc(file=sys.stderr)
    if primary is None and first is not None:
        raise first


def remaining(deadline: float) -> float:
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("original verifier shared work deadline exhausted")
    return value


def load_inputs(history_root: Path, mode: str = "cap32") -> dict[str, Any]:
    if mode not in {"cap32", "post_rejection"}:
        raise ValueError("unknown fixed original verifier protocol")
    helper = sibling("modal_sampling_replay")
    candidates = [
        history_root / "inputs.json",
        history_root / helper.INPUT_RUN / "inputs.json",
        history_root / "results" / helper.INPUT_RUN / "inputs.json",
    ]
    paths = [p for p in candidates if p.is_file()]
    if len(paths) != 1:
        raise ValueError("history must identify exactly one immutable original inputs.json")
    data = paths[0].read_bytes()
    cases = helper.panel(data)
    original = next(
        c for c in cases if c["fixture"] == "work.thinking-false" and c["route"] == "unfiltered"
    )
    case = dict(
        original, rid="original-selector.work.thinking-false.unfiltered.cap32", max_new_tokens=32
    )
    manifest = {
        "version": 1,
        "panel": [case],
        "input_sha256": helper.INPUT_SHA256,
        "input_run": helper.INPUT_RUN,
        "image": helper.IMAGE,
        "target": helper.TARGET,
        "target_revision": helper.TARGET_REVISION,
        "draft": helper.DRAFT,
        "draft_revision": helper.DRAFT_REVISION,
        "block": 8,
        "seed": helper.STARTUP_SEED,
        "candidate": "DSpark module-local Torch target constructor only",
        "baseline": ["gdn", "norm", "stopping", "reasoning"],
        "verifier": "original selector sparse q -> original DSpark rejection",
        "replays": ["emitted-prefix <=32", "first actual proposed block all8 rows"],
        "work_seconds_max": 750,
        "platform_seconds": 900,
        "scope": (
            "finite conditional logits/p integration; native operational q/token law unresolved"
        ),
    }
    if mode == "post_rejection":
        case.update(
            rid="original-selector.work.thinking-false.unfiltered.cap128.post-rejection",
            max_new_tokens=128,
        )
        manifest.update(
            mode=mode,
            replays=[
                "all emitted conditional rows <=128",
                "all8 first native rejection rows",
                "all8 immediate successor rows",
            ],
            coverage_requirement="native count<7 and immediate successor; no reroll",
            coverage_unmet="preserve evidence and emitted replay; no coverage pass",
        )
    root = Path(__file__).parents[1]
    freeze = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in DEPENDENCIES}
    freeze["input:inputs.json"] = hashlib.sha256(data).hexdigest()
    return {"panel": [case], "manifest": manifest, "freeze": freeze, "input_path": str(paths[0])}


def archive_event(
    stage: str, tensors: dict[str, Any], metadata: dict[str, Any] | None = None
) -> None:
    global _SEQ
    root = Path(os.environ["SPECDEC_ORIGINAL_EVENTS"])
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{os.getpid()}-{_SEQ:07d}"
    _SEQ += 1
    values = {k: v.detach().cpu().numpy().copy() for k, v in tensors.items() if v is not None}
    path = root / (stem + ".npz")
    with path.open("xb") as stream:
        np.savez(stream, **values)
    write(
        root / (stem + ".json"),
        {
            "stage": stage,
            "context": _CONTEXT,
            "block": _BLOCK,
            "metadata": metadata or {},
            "arrays": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )


def events(root: Path) -> list[dict[str, Any]]:
    result = []
    for path in root.glob("*.json"):
        event = json.loads(path.read_text())
        data = path.parent / event["arrays"]
        if hashlib.sha256(data.read_bytes()).hexdigest() != event["sha256"]:
            raise ValueError("event array hash differs")
        with np.load(data, allow_pickle=False) as z:
            event["values"] = {k: z[k].copy() for k in z.files}
        event["record"] = str(path)
        result.append(event)
    return sorted(result, key=lambda e: Path(e["record"]).name)


@contextlib.contextmanager
def context_for(batch: Any) -> Iterator[None]:
    global _CONTEXT, _VISIT
    if batch is None or not getattr(batch, "reqs", None):
        yield
        return
    if _CONTEXT is not None:
        raise ValueError("nested original request context")
    helper = sibling("modal_sampling_replay")
    _VISIT += 1
    _CONTEXT = helper.capture_context(batch, _VISIT)
    try:
        yield
    finally:
        _CONTEXT = None


def require_info(info: Any) -> None:
    if (
        info is None
        or info.is_all_greedy
        or info.is_any_greedy
        or info.need_top_k_sampling
        or info.need_top_p_sampling
        or info.need_min_p_sampling
        or info.sampling_seed is not None
        or info.has_custom_logit_processor
        or any(grammar is not None for grammar in (info.grammars or []))
    ):
        raise ValueError("unexpected original unfiltered stochastic route")
    if (
        info.temperatures.numel() != 1
        or float(info.temperatures.item()) != 1.0
        or int(info.top_ks.item()) != 1 << 30
        or float(info.top_ps.item()) != 1.0
        or float(info.min_ps.item()) != 0.0
    ):
        raise ValueError("effective original sampling settings differ")


def pin_callable(module: Any, function: Any, expected: str, qualname: str) -> None:
    helper = sibling("original_acceptance_probe")
    source = Path(module.__file__)
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("hook installed source differs: " + module.__name__)
    loc = helper.located(function)
    if Path(loc["path"]).resolve() != source.resolve() or loc["qualname"] != qualname:
        raise ValueError("hook callable closure differs: " + qualname)
    archive_event(
        "source_hook", {}, {"module": module.__name__, "source_sha256": expected, "callable": loc}
    )


def capture_constructor_reference(torch: Any, logits: Any, temperatures: Any) -> Any:
    """Actual ordinary forward on cloned verify inputs; dummy IDs consume no RNG."""
    sampler = importlib.import_module("sglang.srt.layers.sampler")
    original = inspect.unwrap(sampler.Sampler.forward)
    state = SimpleNamespace(
        rl_on_policy_target=None,
        enable_deterministic=False,
        use_log_softmax_logprob=False,
        use_ascend_backend=False,
    )
    state._preprocess_logits = MethodType(sampler.Sampler._preprocess_logits, state)
    per_row = torch.repeat_interleave(temperatures.reshape(1), 8).view(-1, 1)
    info = SimpleNamespace(
        is_all_greedy=False,
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=False,
        has_custom_logit_processor=False,
        sampling_mask_batch_indices=None,
        sampling_support_logprobs_capture_indices=None,
        temperatures=per_row,
        grammars=[],
    )
    captured: list[Any] = []

    def capture(probs: Any, passed_info: Any, positions: Any, simple: bool) -> Any:
        if captured or passed_info is not info or not simple:
            raise ValueError("unexpected cloned ordinary constructor capture")
        captured.append(probs.clone())
        return torch.zeros(8, device=logits.device, dtype=torch.int64), None

    state._sample_from_probs = capture
    state._sync_token_ids_across_tp = lambda *args: None
    clone = logits.clone()
    before = torch.cuda.get_rng_state().clone()
    original(
        state,
        SimpleNamespace(next_token_logits=clone),
        info,
        False,
        [],
        [],
        torch.zeros(8, device=logits.device, dtype=torch.int64),
    )
    if len(captured) != 1 or not torch.equal(before, torch.cuda.get_rng_state()):
        raise ValueError("cloned ordinary constructor callback/RNG differs")
    return captured[0]


def original_route_evidence(
    worker: Any, module: Any, model: Any, spec_utils: Any
) -> dict[str, Any]:
    """Record exact identities and the declared native disabled-simulation sentinel."""

    def typename(value: Any) -> str:
        return type(value).__module__ + "." + type(value).__qualname__

    predicates = {
        "selector_exact_class": type(worker.selector) is model.CandidateSelector,
        "selector_is_draft_selector": worker.selector is worker.draft_model.candidate_selector,
        "draft_exact_class": type(worker.draft_model) is model.DFlash2DraftModel,
        "draft_is_runner_model": worker.draft_model is worker.draft_model_runner.model,
        "selector_sampling_enabled": bool(worker._selector_sampling_enabled),
        "selector_sample_present": worker._selector_sample is not None,
        "declared_simulation_disabled": module.SIMULATE_ACC_LEN == -1,
        "imported_simulation_binding_matches": (
            type(module.SIMULATE_ACC_LEN) is type(spec_utils.SIMULATE_ACC_LEN)
            and module.SIMULATE_ACC_LEN == spec_utils.SIMULATE_ACC_LEN
        ),
        "lilicorr_absent": worker.lilicorr is None,
        "domino_disabled": not worker._is_domino,
    }
    return {
        "predicates": predicates,
        "failed_predicates": [name for name, passed in predicates.items() if not passed],
        "types": {
            name: typename(value)
            for name, value in {
                "worker": worker,
                "selector": worker.selector,
                "draft_model": worker.draft_model,
                "runner_model": worker.draft_model_runner.model,
                "selector_sample": worker._selector_sample,
                "simulation_value": module.SIMULATE_ACC_LEN,
                "importer_simulation_value": spec_utils.SIMULATE_ACC_LEN,
                "selector_sampling_enabled": worker._selector_sampling_enabled,
                "lilicorr": worker.lilicorr,
                "domino": worker._is_domino,
            }.items()
        },
        "simulation_value": module.SIMULATE_ACC_LEN,
        "importer_simulation_value": spec_utils.SIMULATE_ACC_LEN,
        "simulation_environment": os.environ.get("SGLANG_SIMULATE_ACC_LEN"),
        "declared_simulation_value": -1,
        "selector_sampling_enabled": bool(worker._selector_sampling_enabled),
        "domino": bool(worker._is_domino),
    }


def install_worker(module: Any) -> None:
    prior = sibling("selector_probability_probe")
    expected = prior.SGLANG_PINS["srt/speculative/dflash_worker_v2.py"]
    cls = module.DFlashWorkerV2
    dspark = importlib.import_module("sglang.kernels.ops.speculative.dspark.dspark_accept")
    if module.accept_sampling is not dspark.accept_sampling:
        raise ValueError("original worker free acceptance binding differs")
    for name in (
        "forward_batch_generation",
        "_accept_block",
        "_selector_sampling_accept",
        "_propose_selector_block",
        "_update_target_mamba_state_after_verify",
    ):
        pin_callable(module, getattr(cls, name), expected, "DFlashWorkerV2." + name)
    original_forward, original_block = cls.forward_batch_generation, cls._accept_block
    original_selector = cls._selector_sampling_accept
    original_state_commit = cls._update_target_mamba_state_after_verify

    @functools.wraps(original_forward)
    def forward(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        with context_for(batch):
            if _CONTEXT is not None:
                torch = importlib.import_module("torch")
                archive_event(
                    "worker_enter",
                    {"seq_lens": batch.seq_lens, "rng_before": torch.cuda.get_rng_state()},
                    {"original_selector": True},
                )
            try:
                returned = original_forward(self, batch, *args, **kwargs)
            except BaseException as error:
                error_text = repr(error)
                evidence_action(
                    error,
                    lambda: archive_event("worker_failure", {}, {"error": error_text}),
                )
                raise
            if _CONTEXT is not None:
                arrays = {
                    k: getattr(returned, k, None)
                    for k in ("next_token_ids", "new_seq_lens", "accept_lens")
                }
                arrays["rng_after"] = torch.cuda.get_rng_state()
                archive_event("worker_exit", arrays)
            return returned

    @functools.wraps(original_block)
    def block(self: Any, **kwargs: Any) -> Any:
        global _BLOCK
        if _CONTEXT is None or _BLOCK is not None:
            raise ValueError("original acceptance lacks actual request context")
        require_info(kwargs["sampling_info"])
        model = importlib.import_module("sglang.srt.models.dflash")
        spec_utils = importlib.import_module("sglang.srt.speculative.spec_utils")
        route = original_route_evidence(self, module, model, spec_utils)
        archive_event("original_route", {}, route)
        if route["failed_predicates"]:
            raise ValueError(
                "actual original selector route differs: " + ", ".join(route["failed_predicates"])
            )
        history = _CONTEXT["requests"][0]["output_ids"]
        candidates = kwargs["candidates"]
        if candidates.shape != (1, 8) or not history or int(candidates[0, 0].item()) != history[-1]:
            raise ValueError("anchor/history or actual eight-row chain differs")
        _BLOCK = _SEQ
        try:
            _CONTEXT["accept_block"] = _BLOCK
            ids, q = self._selector_sample
            archive_event(
                "accept_entry",
                {
                    "candidates": candidates,
                    "logits": kwargs["next_token_logits"],
                    "prefix_lens": kwargs["prefix_lens"],
                    "positions": self._draft_block_positions_buf[:1],
                    "selector_ids": ids,
                    "selector_q": q,
                },
                {"route": "original-selector-rejection"},
            )
            returned = original_block(self, **kwargs)
            archive_event(
                "accept_exit",
                dict(
                    zip(
                        (
                            "accept_len",
                            "commit_lens",
                            "bonus",
                            "out_tokens",
                            "new_seq_lens",
                            "target_predict",
                        ),
                        returned,
                        strict=True,
                    )
                ),
            )
            return returned
        finally:
            _BLOCK = None

    @functools.wraps(original_selector)
    def selector(self: Any, **kwargs: Any) -> Any:
        if _BLOCK is None:
            raise ValueError("selector accept outside original block")
        before = sibling("original_acceptance_probe").snapshot(
            {k: v for k, v in kwargs.items() if hasattr(v, "detach")}
        )
        try:
            return original_selector(self, **kwargs)
        finally:
            primary = sys.exc_info()[1]

            def retain() -> None:
                acceptance = sibling("original_acceptance_probe")
                after_inputs = {k: v for k, v in kwargs.items() if hasattr(v, "detach")}
                archive_event("selector_inputs_after", after_inputs)
                positive_zero = acceptance.unchanged(
                    self._draft_probs_buf.detach().cpu().numpy(),
                    np.zeros(tuple(self._draft_probs_buf.shape), np.float32),
                )
                archive_event(
                    "selector_cleanup",
                    {"dense_buffer": self._draft_probs_buf},
                    {
                        "inputs_unchanged": all(
                            acceptance.unchanged(v, kwargs[k].detach().cpu().numpy())
                            for k, v in before.items()
                        ),
                        "dense_positive_zero": positive_zero,
                    },
                )
                if self._draft_probs_buf is None or not positive_zero:
                    raise ValueError("original selector dense cleanup failed")

            evidence_action(primary, retain)

    @functools.wraps(original_state_commit)
    def state_commit(self: Any, **kwargs: Any) -> Any:
        if _CONTEXT is None or "accept_block" not in _CONTEXT:
            raise ValueError("recurrent commit lacks actual acceptance context")
        archive_event(
            "state_commit_entry",
            {
                key: kwargs[key]
                for key in ("seq_lens_pre_verify", "seq_lens_post_verify", "commit_lens")
            },
            {"accept_block": _CONTEXT["accept_block"]},
        )
        returned = original_state_commit(self, **kwargs)
        archive_event(
            "state_commit_exit",
            {
                key: kwargs[key]
                for key in ("seq_lens_pre_verify", "seq_lens_post_verify", "commit_lens")
            },
            {"accept_block": _CONTEXT["accept_block"]},
        )
        return returned

    cls._update_target_mamba_state_after_verify = state_commit
    cls.forward_batch_generation, cls._accept_block, cls._selector_sampling_accept = (
        forward,
        block,
        selector,
    )


def install_selector(module: Any) -> None:
    prior = sibling("selector_probability_probe")
    original = module.CandidateSelector.sample_path
    kernel = importlib.import_module("sglang.kernels.ops.speculative.dflash")
    if module.selector_walk_triton is not kernel.selector_walk_triton:
        raise ValueError("actual selector CUDA walk binding differs")
    pin_callable(
        kernel,
        kernel.selector_walk_triton,
        prior.SGLANG_PINS["kernels/ops/speculative/dflash.py"],
        "selector_walk_triton",
    )
    pin_callable(
        module, original, prior.SGLANG_PINS["srt/models/dflash.py"], "CandidateSelector.sample_path"
    )

    @functools.wraps(original)
    def sample(self: Any, **kwargs: Any) -> Any:
        if _CONTEXT is None:
            return original(self, **kwargs)
        torch = importlib.import_module("torch")
        rng = torch.cuda.get_rng_state().clone()
        archive_event(
            "selector_path_entry",
            {key: value for key, value in kwargs.items() if hasattr(value, "detach")},
            {"actual_bound_class": True},
        )
        returned = original(self, **kwargs)
        archive_event(
            "selector_path_exit",
            dict(zip(("tokens", "q_rows"), returned, strict=True)),
            {"no_internal_rng": torch.equal(rng, torch.cuda.get_rng_state())},
        )
        if not torch.equal(rng, torch.cuda.get_rng_state()):
            raise ValueError("actual selector sample_path consumed undeclared internal RNG")
        return returned

    module.CandidateSelector.sample_path = sample


def install_dspark(module: Any) -> None:
    prior, acceptance = sibling("selector_probability_probe"), sibling("original_acceptance_probe")
    for name in ("accept_sampling", "_accept_sampling_core"):
        pin_callable(
            module,
            getattr(module, name),
            prior.SGLANG_PINS["kernels/ops/speculative/dspark/dspark_accept.py"],
            name,
        )
    torch = importlib.import_module("torch")
    reject = importlib.import_module("sglang.kernels.ops.speculative.reject_sampling")
    utils = importlib.import_module("sglang.srt.speculative.dflash_utils")
    if (
        module.torch is not torch
        or module.chain_speculative_sampling_triton is not reject.chain_speculative_sampling_triton
        or module._get_or_create_chain_verify_buffers
        is not utils._get_or_create_chain_verify_buffers
    ):
        raise ValueError("original chain/Torch/cache binding differs")
    original = module.chain_speculative_sampling_triton
    proxy_cls = sibling("target_construction_probe").TorchTargetProxy
    # The component proxy guards width3. Model wrapper preserves actual width8.
    stock = module.SoftmaxTemp
    for name in ("execute", "torch"):
        pin_callable(
            module,
            getattr(stock, name),
            prior.SGLANG_PINS["kernels/ops/speculative/dspark/dspark_accept.py"],
            "SoftmaxTemp." + name,
        )
    pin_callable(
        reject,
        original,
        prior.SGLANG_PINS["kernels/ops/speculative/reject_sampling.py"],
        "chain_speculative_sampling_triton",
    )
    original_free = module.accept_sampling

    @functools.wraps(original_free)
    def free(*args: Any, **kwargs: Any) -> Any:
        if args or _BLOCK is None:
            raise ValueError("original free acceptance lacks actual block")
        require_info(kwargs["sampling_info"])
        if kwargs["gamma"] != 7 or kwargs["verify_num_draft_tokens"] != 8:
            raise ValueError("original free acceptance width differs")
        archive_event(
            "free_entry",
            {
                "rng_before": torch.cuda.get_rng_state(),
                "q": kwargs["draft_probs"],
                "logits": kwargs["target_logits"],
                "candidates": kwargs["candidates"],
            },
        )
        try:
            returned = original_free(*args, **kwargs)
        finally:
            evidence_action(
                sys.exc_info()[1],
                lambda: archive_event("free_rng_exit", {"rng_after": torch.cuda.get_rng_state()}),
            )
        archive_event(
            "free_exit", dict(zip(("accept_len", "bonus", "cap_trim_lens"), returned, strict=True))
        )
        return returned

    module.accept_sampling = free

    class ModelProxy(proxy_cls):  # type: ignore[misc,valid-type]
        def execute(self, **kwargs: Any) -> Any:
            if (
                set(kwargs) != {"logits", "temperatures", "rows_per_request"}
                or kwargs["rows_per_request"] != 8
            ):
                raise ValueError("model constructor signature differs")
            self.calls += 1
            before = torch.cuda.get_rng_state().clone()
            returned = self.original.torch(**kwargs)
            archive_event("constructor_candidate", {"candidate_p": returned})
            reference = capture_constructor_reference(
                torch, kwargs["logits"], kwargs["temperatures"]
            )
            archive_event(
                "constructor_reference",
                {"candidate_p": returned, "AR_p": reference},
                {
                    "byte_equal": acceptance.unchanged(
                        returned.detach().cpu().numpy(), reference.detach().cpu().numpy()
                    )
                },
            )
            if not torch.equal(before, torch.cuda.get_rng_state()):
                raise ValueError("constructor consumed RNG")
            return returned

    module.SoftmaxTemp = ModelProxy(stock)

    @functools.wraps(original)
    def chain(*args: Any, **kwargs: Any) -> Any:
        if (
            _CONTEXT is None
            or _BLOCK is None
            or args
            or kwargs.get("deterministic") is not True
            or kwargs.get("threshold_single") != 1.0
            or kwargs.get("threshold_acc") != 1.0
        ):
            raise ValueError("actual chain context/signature differs")
        tensors = {k: v for k, v in kwargs.items() if torch.is_tensor(v)}
        before = acceptance.snapshot(tensors)
        cache_before = acceptance.snapshot_cache(
            torch, utils, Path(os.environ["SPECDEC_ORIGINAL_EVENTS"]) / str(_BLOCK), "before"
        )
        contract = acceptance.tensor_contract(tensors)
        archive_event("chain_entry", tensors, {"contract": contract})
        validate_chain_contract(contract)
        try:
            returned = original(*args, **kwargs)
        except BaseException as error:
            error_text = repr(error)
            evidence_action(
                error,
                lambda: archive_event("chain_failure", tensors, {"error": error_text}),
            )
            raise
        archive_event("chain_raw_exit", tensors)
        after = acceptance.snapshot(tensors)
        acceptance.validate_c2_schema(after, 1, 7, 8, 248320)
        cache_after = acceptance.snapshot_cache(
            torch, utils, Path(os.environ["SPECDEC_ORIGINAL_EVENTS"]) / str(_BLOCK), "after"
        )
        masks = acceptance.read_contract(after, 7, 248320)
        findings = acceptance.cache_comparison(
            {
                "cache_before": cache_before,
                "cache_after": cache_after,
                "active_cache_key": repr((tensors["candidates"].device.index, 8)),
                "after": after,
            },
            masks,
        )
        archive_event(
            "chain_exit", tensors, findings | {"native_read_supported": masks["supported"]}
        )
        if not masks["supported"] or not findings["full_cache_unchanged_outside_native_writes"]:
            raise ValueError("native chain output write/read contract failed")
        if any(
            not acceptance.unchanged(before[k], after[k])
            for k in set(before) - {"predicts", "accept_index", "accept_token_num"}
        ):
            raise ValueError("native chain input mutation")
        return returned

    module.chain_speculative_sampling_triton = chain
    archive_event(
        "candidate_install",
        {},
        {
            "module_local_only": True,
            "candidate": "saved SoftmaxTemp.torch",
            "native_coins": True,
            "stock_class": stock.__module__ + "." + stock.__qualname__,
            "proxy_source": inspect.getsource(ModelProxy),
            "component_proxy_source": inspect.getsource(proxy_cls),
            "kwargs": ["logits", "temperatures", "rows_per_request"],
            "rows_per_request": 8,
        },
    )


def validate_chain_contract(contract: dict[str, Any]) -> None:
    for name, row in contract.items():
        shape = row["shape"]
        stride: list[int] = []
        size = 1
        for width in reversed(shape):
            stride.insert(0, size)
            size *= width
        if not row["cuda"] or row["device"] != "cuda:0" or row["stride"] != stride:
            raise ValueError("original chain CUDA/device/contiguous stride differs: " + name)


def install_ar_worker(module: Any) -> None:
    if os.environ["SPECDEC_ORIGINAL_PHASE"] != "ar":
        return
    helper = sibling("modal_sampling_replay")
    if helper.git_blob(Path(module.__file__).read_bytes()) != helper.TP_WORKER_BLOB:
        raise ValueError("ordinary TP worker source differs")
    original = module.TpModelWorker.forward_batch_generation
    signature = inspect.signature(original)

    @functools.wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if bound.arguments["is_verify"]:
            raise ValueError("ordinary AR entered speculative verify")
        with context_for(bound.arguments["batch"]):
            return original(*args, **kwargs)

    module.TpModelWorker.forward_batch_generation = forward


def replay_row(plan: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if len(context["requests"]) != 1:
        raise ValueError("ordinary replay requires singleton context")
    req = context["requests"][0]
    rows = plan.get(req["rid"])
    index = len(req["output_ids"])
    if rows is None or index >= len(rows):
        raise ValueError("unexpected replay request or excess sampler row")
    row: dict[str, Any] = rows[index]
    if (
        req["origin_input_ids"] != row["input_ids"]
        or req["output_ids"] != row["prefix"]
        or row["index"] != index
    ):
        raise ValueError("ordinary replay prefix is not the frozen exact prefix")
    if (index == 0) != ("EXTEND" in context["forward_mode"]) or (
        index > 0 and "DECODE" not in context["forward_mode"]
    ):
        raise ValueError("ordinary replay must prefill once then decode")
    return row


def install_sampler(module: Any) -> None:
    prior = sibling("selector_probability_probe")
    original = module.Sampler.forward
    pin_callable(module, original, prior.SGLANG_PINS["srt/layers/sampler.py"], "Sampler.forward")
    signature = inspect.signature(original)

    @functools.wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if _CONTEXT is None:
            return original(*args, **kwargs)
        torch = importlib.import_module("torch")
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        self = bound.arguments["self"]
        output, info = bound.arguments["logits_output"], bound.arguments["sampling_info"]
        require_info(info)
        if (
            self.enable_deterministic
            or self.rl_on_policy_target is not None
            or self.use_ascend_backend
            or bound.arguments["return_logprob"]
        ):
            raise ValueError("ordinary sampler route differs")
        logits = output.next_token_logits
        if (
            logits.shape != (1, 248320)
            or logits.dtype != torch.float32
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("ordinary raw logits schema differs")
        raw, before = logits.clone(), torch.cuda.get_rng_state().clone()
        archive_event(
            "sampler_entry",
            {
                "logits": raw,
                "rng_before": before,
                "positions": bound.arguments["positions"],
                "temperatures": info.temperatures,
                "top_ks": info.top_ks,
                "top_ps": info.top_ps,
                "min_ps": info.min_ps,
            },
            {"unfiltered": True, "custom_processors": False, "grammar": False},
        )
        captures: list[Any] = []
        original_sample = self._sample_from_probs

        @functools.wraps(original_sample)
        def capture(probs: Any, passed_info: Any, positions: Any, simple: bool) -> Any:
            if captures or passed_info is not info or not simple:
                raise ValueError("unexpected ordinary AR sampling callback")
            captures.append(probs.clone())
            return original_sample(probs, passed_info, positions, simple)

        try:
            self._sample_from_probs = capture
            returned = original(*args, **kwargs)
        finally:
            self._sample_from_probs = original_sample
        if len(captures) != 1:
            raise ValueError("ordinary AR missed sampling boundary")
        forced = None
        if os.environ["SPECDEC_ORIGINAL_PHASE"] == "ar":
            plan = json.loads(Path(os.environ["SPECDEC_ORIGINAL_REPLAY"]).read_text())
            forced = replay_row(plan, _CONTEXT)
        archive_event(
            "sampler",
            {
                "logits": raw,
                "p": captures[0],
                "natural_token": returned,
                "rng_before": before,
                "rng_after": torch.cuda.get_rng_state(),
                "temperatures": info.temperatures,
                "positions": bound.arguments["positions"],
            },
            {"forced": forced, "sample_hook_restored": self._sample_from_probs is original_sample},
        )
        return returned if forced is None else torch.full_like(returned, forced["token"])

    module.Sampler.forward = forward


class HookLoader(importlib.abc.Loader):
    def __init__(self, original: Any, name: str) -> None:
        self.original, self.name = original, name

    def create_module(self, spec: Any) -> Any:
        method = getattr(self.original, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module: Any) -> None:
        self.original.exec_module(module)
        kind = HOOKS[self.name]
        if kind == "worker" and os.environ["SPECDEC_ORIGINAL_PHASE"] == "speculative":
            install_worker(module)
        elif kind == "dspark" and os.environ["SPECDEC_ORIGINAL_PHASE"] == "speculative":
            install_dspark(module)
        elif kind == "ar_worker":
            install_ar_worker(module)
        elif kind == "sampler":
            install_sampler(module)
        elif kind == "selector" and os.environ["SPECDEC_ORIGINAL_PHASE"] == "speculative":
            install_selector(module)


class HookFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in HOOKS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            raise ImportError("missing original diagnostic hook module")
        spec.loader = HookLoader(spec.loader, fullname)
        return spec


def install_import_observers() -> None:
    if os.environ.get("SPECDEC_ORIGINAL_PHASE") not in {"speculative", "ar"}:
        raise ValueError("undeclared original diagnostic phase")
    if any(name in sys.modules for name in HOOKS):
        raise ValueError("original hooks must precede engine imports")
    if any(
        "native_worker_patch" in name or "dflash_native_verifier" in name for name in sys.modules
    ):
        raise ValueError("native target-match integration unexpectedly imported")
    sys.meta_path.insert(0, HookFinder())


def validate_block_mapping(
    entry: dict[str, Any],
    captured: list[dict[str, Any]],
    panel: dict[str, Any],
    response: dict[str, Any],
) -> None:
    """Validate actual linear chain, sparse scatter and returns before naming prefixes."""
    reqs = entry["context"]["requests"]
    if len(reqs) != 1:
        raise ValueError("block mapping needs singleton actual request")
    req = reqs[0]
    history = req["output_ids"]
    if (
        req["rid"] != panel["rid"]
        or req["origin_input_ids"] != panel["input_ids"]
        or not history
        or history != response["output_ids"][: len(history)]
    ):
        raise ValueError("block request/prompt/frontier mapping differs")
    actual = entry["values"]
    candidates = actual["candidates"]
    if (
        candidates.dtype != np.int64
        or candidates.shape != (1, 8)
        or int(candidates[0, 0]) != history[-1]
    ):
        raise ValueError("block candidate/root schema differs")
    start = len(panel["input_ids"]) + len(history) - 1
    if (
        actual["prefix_lens"].shape != (1,)
        or actual["prefix_lens"].dtype.kind != "i"
        or int(actual["prefix_lens"].item()) != start
        or actual["positions"].shape != (1, 8)
        or actual["positions"].dtype.kind != "i"
        or not np.array_equal(actual["positions"], np.arange(start, start + 8).reshape(1, 8))
    ):
        raise ValueError("block absolute position/prefix length mapping differs")
    group = [e for e in captured if e["block"] == entry["block"]]

    def values(stage: str) -> dict[str, npt.NDArray[Any]]:
        records = [e for e in group if e["stage"] == stage]
        if len(records) != 1:
            raise ValueError("block mapping callback coverage differs: " + stage)
        stored: dict[str, npt.NDArray[Any]] = records[0]["values"]
        return stored

    before, after, free, returned, committed = (
        values(stage)
        for stage in ("chain_entry", "chain_exit", "free_entry", "free_exit", "accept_exit")
    )
    vocab = actual["logits"].shape[-1]
    if actual["logits"].dtype != np.float32 or actual["logits"].shape != (8, vocab):
        raise ValueError("block logits schema differs")
    if (
        not byte_equal(before["candidates"], candidates)
        or not byte_equal(free["candidates"], candidates)
        or not byte_equal(free["logits"], actual["logits"])
        or not np.array_equal(before["retrive_index"], np.arange(8).reshape(1, 8))
        or not np.array_equal(before["retrive_next_token"], np.array([[1, 2, 3, 4, 5, 6, 7, -1]]))
        or before["retrive_next_sibling"].shape != (1, 8)
        or not np.all(before["retrive_next_sibling"] == -1)
    ):
        raise ValueError("block linear retrieve/input mapping differs")
    ids, q = actual["selector_ids"], actual["selector_q"]
    if (
        ids.dtype != np.int64
        or ids.ndim != 3
        or ids.shape[:2] != (1, 7)
        or q.dtype != np.float32
        or q.shape != ids.shape
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or np.any(ids < 0)
        or np.any(ids >= vocab)
        or any(len(np.unique(row)) != len(row) for row in ids.reshape(7, -1))
    ):
        raise ValueError("block sparse selector schema differs")
    dense = np.zeros((1, 7, vocab), np.float32)
    np.put_along_axis(dense, ids, q, axis=-1)
    if not byte_equal(dense, free["q"]) or not byte_equal(dense, before["draft_probs"]):
        raise ValueError("block exact sparse-to-dense q mapping differs")
    for key in set(before) - {"predicts", "accept_index", "accept_token_num"}:
        if not byte_equal(before[key], after[key]):
            raise ValueError("block immutable native input changed: " + key)
    counts = [after["accept_token_num"], returned["accept_len"], committed["accept_len"]]
    if any(c.shape != (1,) or c.dtype.kind != "i" for c in counts):
        raise ValueError("block count schema differs")
    n = int(counts[0].item())
    if not 0 <= n <= 7 or any(int(c.item()) != n for c in counts):
        raise ValueError("block chain/free/worker counts differ")
    if (
        after["accept_index"].shape != (1, 8)
        or after["predicts"].shape != (8,)
        or not np.array_equal(after["accept_index"][0, : n + 1], np.arange(n + 1))
        or not np.array_equal(after["predicts"][:n], candidates[0, 1 : n + 1])
    ):
        raise ValueError("block native accepted prefix/index differs")
    bonus = int(after["predicts"][n])
    if (
        not 0 <= bonus < vocab
        or returned["bonus"].shape != (1,)
        or committed["bonus"].shape != (1,)
        or int(returned["bonus"].item()) != bonus
        or int(committed["bonus"].item()) != bonus
        or not np.array_equal(returned["cap_trim_lens"], np.zeros(1, np.int32))
        or int(committed["commit_lens"].item()) != n + 1
        or committed["out_tokens"].shape != (1, 8)
        or not np.array_equal(committed["out_tokens"][0, :n], candidates[0, 1 : n + 1])
        or int(committed["out_tokens"][0, n]) != bonus
    ):
        raise ValueError("block chain/free/worker bonus or committed prefix differs")
    workers = [
        e
        for e in captured
        if e["stage"] == "worker_exit" and e["context"].get("accept_block") == entry["block"]
    ]
    if len(workers) != 1:
        raise ValueError("block worker return coverage differs")
    result = workers[0]["values"]
    if (
        not byte_equal(result["next_token_ids"], committed["out_tokens"].reshape(-1))
        or not np.array_equal(result["accept_lens"], committed["commit_lens"])
        or not np.array_equal(result["new_seq_lens"], np.array([start + n + 1]))
    ):
        raise ValueError("block worker return/commit lengths differ")
    available = min(n + 1, len(response["output_ids"]) - len(history))
    if (
        available < 1
        or response["output_ids"][len(history) : len(history) + available]
        != committed["out_tokens"][0, :available].tolist()
    ):
        raise ValueError("block emitted committed prefix differs")
    recurrences = [
        e
        for e in captured
        if e["stage"] == "state_commit_exit" and e["metadata"]["accept_block"] == entry["block"]
    ]
    if len(recurrences) != 1:
        raise ValueError("block recurrent commit coverage differs")
    state = recurrences[0]["values"]
    if (
        not np.array_equal(state["seq_lens_pre_verify"], actual["prefix_lens"])
        or not np.array_equal(state["seq_lens_post_verify"], result["new_seq_lens"])
        or not np.array_equal(state["commit_lens"], committed["commit_lens"])
    ):
        raise ValueError("block recurrent commit differs from same block")


def build_replay(
    panel: dict[str, Any],
    response: dict[str, Any],
    captured: list[dict[str, Any]],
    selected_block: int | None = None,
    proposed_label: str = "proposed",
) -> dict[str, Any]:
    output = response["output_ids"]
    accepts = [e for e in captured if e["stage"] == "accept_entry"]
    if not accepts:
        raise ValueError("no actual original selector block executed")
    first = (
        accepts[0]
        if selected_block is None
        else next(e for e in accepts if e["block"] == selected_block)
    )
    validate_block_mapping(first, captured, panel, response)
    context = first["context"]["requests"][0]
    candidates = first["values"]["candidates"]
    if (
        candidates.dtype != np.int64
        or candidates.shape != (1, 8)
        or context["origin_input_ids"] != panel["input_ids"]
    ):
        raise ValueError("first block input/candidate schema differs")
    history = context["output_ids"]
    if not history or history != output[: len(history)] or int(candidates[0, 0]) != history[-1]:
        raise ValueError("first block root is not actual emitted frontier")
    chain = [e for e in captured if e["stage"] == "chain_entry" and e["block"] == first["block"]]
    exits = [e for e in captured if e["stage"] == "accept_exit" and e["block"] == first["block"]]
    if len(chain) != 1 or len(exits) != 1:
        raise ValueError("first block original chain/commit coverage differs")
    arrays = chain[0]["values"]
    if (
        not np.array_equal(arrays["candidates"], candidates)
        or not np.array_equal(arrays["retrive_index"], np.arange(8, dtype=np.int32).reshape(1, 8))
        or not np.array_equal(
            arrays["retrive_next_token"], np.array([[1, 2, 3, 4, 5, 6, 7, -1]], np.int32)
        )
        or not np.all(arrays["retrive_next_sibling"] == -1)
    ):
        raise ValueError("first block is not supported actual linear retrieve chain")
    returned = exits[0]["values"]
    n = int(returned["accept_len"].item())
    if (
        not 0 <= n <= 7
        or int(returned["commit_lens"].item()) != n + 1
        or not np.array_equal(returned["out_tokens"][0, :n], candidates[0, 1 : n + 1])
        or int(returned["out_tokens"][0, n]) != int(returned["bonus"].item())
    ):
        raise ValueError("actual original commit is not prefix+bonus")
    positions = first["values"]["positions"].reshape(-1)
    expected_start = len(panel["input_ids"]) + len(history) - 1
    if not np.array_equal(positions, np.arange(expected_start, expected_start + 8)):
        raise ValueError("first block positions do not locate exact candidate prefixes")
    proposed = history[:-1] + candidates[0].tolist()
    # Replay from original prompt, including any previously emitted frontier tokens.
    # One terminal dummy continuation exposes the eighth proposed-prefix p row.
    proposed_tokens = proposed + [0]
    result = {}
    for label, tokens in [("emitted", output), (proposed_label, proposed_tokens)]:
        rid = panel["rid"] + ".AR." + label
        result[rid] = [
            {
                "index": i,
                "token": int(token),
                "input_ids": panel["input_ids"],
                "prefix": list(tokens[:i]),
                "source_block": None if label == "emitted" else first["block"],
                "verify_row": None if label == "emitted" or i < len(history) else i - len(history),
            }
            for i, token in enumerate(tokens)
        ]
    if len(result[panel["rid"] + ".AR." + proposed_label]) != len(history) + 8:
        raise ValueError("first proposed replay row count differs")
    return result


def validate_rejection_successor(
    rejected: dict[str, Any], successor: dict[str, Any], captured: list[dict[str, Any]]
) -> dict[str, Any]:
    commits = [
        e for e in captured if e["stage"] == "accept_exit" and e["block"] == rejected["block"]
    ]
    workers = [
        e
        for e in captured
        if e["stage"] == "worker_exit" and e["context"].get("accept_block") == rejected["block"]
    ]
    if len(commits) != 1 or len(workers) != 1:
        raise ValueError("rejection/successor committed frontier coverage differs")
    commit = commits[0]["values"]
    n = int(commit["commit_lens"].item())
    previous = rejected["context"]["requests"][0]
    following = successor["context"]["requests"][0]
    expected = previous["output_ids"] + commit["out_tokens"][0, :n].tolist()
    post = int(workers[0]["values"]["new_seq_lens"].item())
    if (
        following["rid"] != previous["rid"]
        or following["origin_input_ids"] != previous["origin_input_ids"]
        or following["output_ids"] != expected
        or int(successor["values"]["prefix_lens"].item()) != post
        or not np.array_equal(
            successor["values"]["positions"].reshape(-1), np.arange(post, post + 8)
        )
    ):
        raise ValueError("rejection/successor immediate committed frontier differs")
    return {
        "committed_tokens": commit["out_tokens"][0, :n].tolist(),
        "successor_history": expected,
        "post_verify_length": post,
    }


def build_post_rejection_replay(
    panel: dict[str, Any], response: dict[str, Any], captured: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    accepts = [e for e in captured if e["stage"] == "accept_entry"]
    for entry in accepts:
        validate_block_mapping(entry, captured, panel, response)
    rejection = None
    for index, entry in enumerate(accepts):
        exits = [e for e in captured if e["stage"] == "chain_exit" and e["block"] == entry["block"]]
        if len(exits) != 1:
            raise ValueError("native rejection count coverage differs")
        if int(exits[0]["values"]["accept_token_num"].item()) < 7:
            rejection = index
            break
    base = build_replay(panel, response, captured)
    emitted = panel["rid"] + ".AR.emitted"
    replay = {emitted: base[emitted]}
    covered = rejection is not None and rejection + 1 < len(accepts)
    evidence: dict[str, Any] = {
        "coverage_met": covered,
        "first_rejection_block": None,
        "successor_block": None,
        "coverage_reason": "no_native_rejection",
    }
    if rejection is not None:
        evidence.update(
            first_rejection_block=accepts[rejection]["block"], coverage_reason="successor_absent"
        )
        selected = [("first_rejection", accepts[rejection])]
        if covered:
            evidence["pair_frontier"] = validate_rejection_successor(
                accepts[rejection], accepts[rejection + 1], captured
            )
            evidence.update(
                successor_block=accepts[rejection + 1]["block"],
                coverage_reason="native_rejection_and_successor",
            )
            selected.append(("successor", accepts[rejection + 1]))
        for label, entry in selected:
            rows = build_replay(panel, response, captured, entry["block"], label)
            key = panel["rid"] + ".AR." + label
            replay[key] = rows[key]
    # Every repeated conditional prefix has explicit aliases; no hidden deduplication.
    aliases: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for rid, rows in replay.items():
        for row in rows:
            aliases.setdefault(tuple(row["prefix"]), []).append({"rid": rid, "index": row["index"]})
    for rows in replay.values():
        for row in rows:
            row["prefix_aliases"] = aliases[tuple(row["prefix"])]
    return replay, evidence


def guard_simulation_source(package: Path, output: Path) -> None:
    relative = "srt/environ.py"
    data = (package / relative).read_bytes()
    destination = output / "original-model-source" / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    actual = sibling("modal_sampling_replay").git_blob(data)
    expected = "787234e08ec412a501b79a6e7ca9e2a5b0a5df7f"
    write(
        output / "simulation-source.json",
        {
            "path": str(package / relative),
            "git_blob": actual,
            "expected_git_blob": expected,
            "sha256": hashlib.sha256(data).hexdigest(),
            "default_source_line": 521,
            "declared_environment": {"SGLANG_SIMULATE_ACC_LEN": "-1"},
            "native_activation_source": "srt/speculative/dflash_worker_v2.py:2811 (> 0)",
        },
    )
    if actual != expected:
        raise ValueError("original simulation environment source differs")

    relative = "srt/speculative/spec_utils.py"
    data = (package / relative).read_bytes()
    destination = output / "original-model-source" / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    actual = sibling("modal_sampling_replay").git_blob(data)
    expected = "0a836db76d3c60635e01001234392944df6f2e23"
    write(
        output / "simulation-importer-source.json",
        {
            "path": str(package / relative),
            "git_blob": actual,
            "expected_git_blob": expected,
            "sha256": hashlib.sha256(data).hexdigest(),
            "binding_source_line": 207,
            "binding": "SIMULATE_ACC_LEN = envs.SGLANG_SIMULATE_ACC_LEN.get()",
        },
    )
    if actual != expected:
        raise ValueError("original simulation importer source differs")


def guard_model_runner_source(package: Path, output: Path) -> None:
    relative = "srt/model_executor/model_runner.py"
    source = package / relative
    data = source.read_bytes()
    destination = output / "original-model-source" / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    actual = sibling("modal_sampling_replay").git_blob(data)
    write(
        output / "model-runner-source.json",
        {
            "path": str(source),
            "git_blob": actual,
            "expected_git_blob": MODEL_RUNNER_BLOB,
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    )
    if actual != MODEL_RUNNER_BLOB:
        raise ValueError("original ModelRunner source differs from pinned sample/position path")


def restore_baseline(
    package: Path, root: Path, applied: list[tuple[str, str]], primary: BaseException | None = None
) -> None:
    """Restore independently and idempotently; unknown bytes remain loud failures."""
    actions: list[Callable[[], Any]] = []
    for name, relative in reversed(list(applied)):

        def restore_one(name: str = name, relative: str = relative) -> None:
            original = (root / name / "original.py").read_bytes()
            candidate = (root / name / "candidate.py").read_bytes()
            destination = package / relative
            actual = destination.read_bytes()
            if actual not in (original, candidate):
                raise ValueError("refusing third source bytes during restore: " + relative)
            if actual != original:
                destination.write_bytes(original)
            if destination.read_bytes() != original:
                raise ValueError("source restoration verification failed: " + relative)
            caches = sorted(destination.parent.glob("__pycache__/" + destination.stem + ".*.pyc"))
            cleanup_actions(
                None, [cache.unlink for cache in caches] + [importlib.invalidate_caches]
            )
            applied.remove((name, relative))

        actions.append(restore_one)
    cleanup_actions(primary, actions)


def apply_baseline(package: Path, root: Path, applied: list[tuple[str, str]]) -> None:
    for name, function in (
        ("gdn", "apply_alignment"),
        ("norm", "apply_norm_alignment"),
        ("stopping", "apply_accepted_block_stopping"),
        ("reasoning", "apply_emitted_prefix_reasoning"),
    ):
        module = importlib.import_module(
            "specdec_robustness."
            + {"stopping": "stop_patch", "reasoning": "reasoning_patch"}.get(name, name + "_patch")
        )
        installed = package / module.RELATIVE
        before = installed.read_bytes()
        try:
            getattr(module, function)(root / name, package_root=package)
        except BaseException as error:
            # A patch helper can fail in its final evidence write after installing
            # candidate bytes. Expose that mutation to the outer restore finally.
            mutation = [True]

            def inspect_mutation(
                mutation: list[bool] = mutation, installed: Path = installed, before: bytes = before
            ) -> None:
                mutation[0] = installed.read_bytes() != before

            evidence_action(error, inspect_mutation)
            if mutation[0]:
                applied.append((name, module.RELATIVE))
            evidence_action(error, lambda: write(root / "applied.json", applied))
            raise
        applied.append((name, module.RELATIVE))
        write(root / "applied.json", applied)


def run_phase(
    root: Path,
    phase: str,
    cases: list[dict[str, Any]],
    deadline: float,
    replay: Path,
    commit: Callable[[], Any],
) -> dict[str, Any]:
    helper = sibling("modal_sampling_replay")
    destination = root / phase
    destination.mkdir()
    bootstrap = destination / "bootstrap"
    bootstrap.mkdir()
    (bootstrap / "sitecustomize.py").write_text(
        "from original_verifier_model_probe import install_import_observers\n"
        "install_import_observers()\n"
    )
    environment = dict(os.environ)
    project = Path(__file__).parents[1]
    environment.update(
        SPECDEC_ORIGINAL_PHASE=phase,
        SPECDEC_ORIGINAL_EVENTS=str(destination / "events"),
        SPECDEC_ORIGINAL_REPLAY=str(replay),
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
        SGLANG_SIMULATE_ACC_LEN="-1",
        SPECDEC_SAMPLING_REPLAY_CHILD="1",
        PYTHONPATH=os.pathsep.join(
            [
                str(bootstrap),
                str(project / "scripts"),
                str(project / "src"),
                environment.get("PYTHONPATH", ""),
            ]
        ),
    )
    command = helper.server_command(speculative=phase == "speculative")
    write(destination / "command.json", command)
    write(
        destination / "environment.json",
        {
            k: v
            for k, v in environment.items()
            if k.startswith("SPECDEC_")
            or k in {"PYTHONPATH", "SGLANG_ENABLE_GRAPH_POOL_BORROW", "SGLANG_SIMULATE_ACC_LEN"}
        },
    )
    responses = {}
    with (destination / "server.log").open("wb") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment
        )
        try:
            helper.wait_ready(server, deadline)
            with urlopen(
                "http://127.0.0.1:30000/server_info", timeout=remaining(deadline)
            ) as stream:
                info = json.load(stream)
            write(destination / "server-info-before.json", info)
            helper.audit_server(info, speculative=phase == "speculative")
            for case in cases:
                remaining(deadline)
                payload = helper.payload(case)
                write(destination / (case["rid"] + "-request.json"), payload)
                request = Request(
                    "http://127.0.0.1:30000/generate",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request, timeout=remaining(deadline)) as stream:
                    response = json.load(stream)
                write(destination / (case["rid"] + "-response.json"), response)
                helper.validate_response(response, case, speculative=phase == "speculative")
                responses[case["rid"]] = response
                write(destination / "progress.json", {"completed": list(responses)})
                commit()
            with urlopen(
                "http://127.0.0.1:30000/server_info", timeout=remaining(deadline)
            ) as stream:
                info = json.load(stream)
            write(destination / "server-info-after.json", info)
            helper.audit_server(info, speculative=phase == "speculative")
        finally:
            cleanup_actions(sys.exc_info()[1], [lambda: helper.stop_group(server), commit])
    return responses


def byte_equal(left: npt.NDArray[Any], right: npt.NDArray[Any]) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and left.tobytes() == right.tobytes()
    )


def validate_original_events(
    captured: list[dict[str, Any]], panel: dict[str, Any], response: dict[str, Any]
) -> dict[str, Any]:
    entries = [e for e in captured if e["stage"] == "accept_entry"]
    if not entries:
        raise ValueError("no original selector acceptance evidence")
    constructor_equal = []
    for entry in entries:
        validate_block_mapping(entry, captured, panel, response)
        block = entry["block"]
        group = [e for e in captured if e["block"] == block]
        for stage in (
            "accept_exit",
            "free_entry",
            "free_exit",
            "free_rng_exit",
            "chain_entry",
            "chain_exit",
            "selector_cleanup",
            "constructor_reference",
            "constructor_candidate",
            "chain_raw_exit",
        ):
            if sum(e["stage"] == stage for e in group) != 1:
                raise ValueError("original block callback coverage differs: " + stage)
        reference = next(e for e in group if e["stage"] == "constructor_reference")["values"]
        constructor_equal.append(byte_equal(reference["candidate_p"], reference["AR_p"]))
        visit = entry["context"]["visit_index"]
        paths = [
            e
            for e in captured
            if e["stage"] in {"selector_path_entry", "selector_path_exit"}
            and e["context"]["visit_index"] == visit
        ]
        if (
            len(paths) != 2
            or paths[0]["stage"] != "selector_path_entry"
            or paths[1]["stage"] != "selector_path_exit"
        ):
            raise ValueError("actual selector path coverage differs")
        proposed, realized = paths[0]["values"], paths[1]["values"]
        actual = entry["values"]
        if (
            not paths[1]["metadata"]["no_internal_rng"]
            or not byte_equal(proposed["candidate_ids"], actual["selector_ids"])
            or not byte_equal(realized["q_rows"], actual["selector_q"])
            or not np.array_equal(realized["tokens"], actual["candidates"][:, 1:])
        ):
            raise ValueError("actual original proposal tuple/path differs at rejection boundary")
        commits = [
            e
            for e in captured
            if e["stage"] == "state_commit_exit" and e["metadata"]["accept_block"] == block
        ]
        if len(commits) != 1:
            raise ValueError("actual recurrent-state commit coverage differs")
        values = commits[0]["values"]
        if not np.array_equal(
            values["seq_lens_post_verify"] - values["seq_lens_pre_verify"], values["commit_lens"]
        ):
            raise ValueError("actual recurrent-state commit lengths differ")
        cleanup = next(e for e in group if e["stage"] == "selector_cleanup")
        if not cleanup["metadata"]["inputs_unchanged"] or not byte_equal(
            cleanup["values"]["dense_buffer"], np.zeros_like(cleanup["values"]["dense_buffer"])
        ):
            raise ValueError("actual selector inputs/cleanup failed")
    return {
        "original_blocks": len(entries),
        "constructor_reference_equal": all(constructor_equal),
        "constructor_reference_by_block": constructor_equal,
    }


def compare_rows(
    speculative: list[dict[str, Any]], ordinary: list[dict[str, Any]], replay: dict[str, Any]
) -> dict[str, Any]:
    emitted = [rid for rid in replay if rid.endswith(".AR.emitted")]
    if len(emitted) != 1 or not replay[emitted[0]]:
        raise ValueError("missing frozen emitted row manifest")
    frozen_rows = replay[emitted[0]]
    panel = {"rid": emitted[0][: -len(".AR.emitted")], "input_ids": frozen_rows[0]["input_ids"]}
    response = {"output_ids": [row["token"] for row in frozen_rows]}
    for entry in speculative:
        if entry["stage"] == "accept_entry":
            validate_block_mapping(entry, speculative, panel, response)
    targets: dict[tuple[int, ...], list[tuple[npt.NDArray[Any], npt.NDArray[Any], str]]] = {}
    for event in speculative:
        req = (event.get("context") or {}).get("requests", [{}])[0]
        if event["stage"] == "sampler":
            key = tuple(req["output_ids"])
            targets.setdefault(key, []).append(
                (event["values"]["logits"], event["values"]["p"], event["record"])
            )
        elif event["stage"] == "accept_entry":
            chain = [
                e
                for e in speculative
                if e["stage"] == "chain_entry" and e["block"] == event["block"]
            ]
            if len(chain) != 1:
                raise ValueError("actual verification block lacks exactly one chain entry")
            values = event["values"]
            candidates = values["candidates"][0].tolist()
            history = req["output_ids"]
            if not history or candidates[0] != history[-1]:
                raise ValueError("verify prefix root mismatch")
            logits = values["logits"].reshape(8, -1)
            p = chain[0]["values"]["target_probs"].reshape(8, -1)
            for row in range(8):
                key = tuple(history + candidates[1 : row + 1])
                targets.setdefault(key, []).append(
                    (logits[row : row + 1], p[row : row + 1], event["record"])
                )
    observations = [e for e in ordinary if e["stage"] == "sampler"]
    actual: dict[str, list[dict[str, Any]]] = {rid: [] for rid in replay}
    for event in observations:
        req = event["context"]["requests"][0]
        if req["rid"] not in actual:
            raise ValueError("undeclared ordinary replay observation")
        actual[req["rid"]].append(event)
    rows = []
    for rid, expected in replay.items():
        observed = actual[rid]
        if len(observed) != len(expected):
            raise ValueError("incomplete ordinary proposed/emitted replay coverage")
        for index, (row, event) in enumerate(zip(expected, observed, strict=True)):
            req = event["context"]["requests"][0]
            if req["output_ids"] != row["prefix"] or len(req["output_ids"]) != index:
                raise ValueError("ordinary replay ordering/prefix differs")
            positions = event["values"]["positions"]
            expected_position = len(row["input_ids"]) + len(row["prefix"]) - 1
            if (
                positions.shape != (1,)
                or positions.dtype.kind != "i"
                or int(positions.item()) != expected_position
            ):
                raise ValueError("ordinary replay absolute position differs from exact prefix")
            sources = targets.get(tuple(row["prefix"]), [])
            # Proposed replay includes earlier emitted roots already observed in
            # the speculative stream. Every declared row must be source-covered.
            if not sources:
                raise ValueError("conditional row has no actual speculative source")
            for logits, p, source in sources:
                left = event["values"]
                rows.append(
                    {
                        "rid": rid,
                        "index": index,
                        "source_block": row["source_block"],
                        "verify_row": row["verify_row"],
                        "prefix_aliases": row.get("prefix_aliases", []),
                        "source": source,
                        "logits_equal": byte_equal(logits, left["logits"]),
                        "p_equal": byte_equal(p, left["p"]),
                        "max_abs_logits": float(
                            np.max(
                                np.abs(
                                    logits.astype(np.float64) - left["logits"].astype(np.float64)
                                )
                            )
                        ),
                        "max_abs_p": float(
                            np.max(np.abs(p.astype(np.float64) - left["p"].astype(np.float64)))
                        ),
                    }
                )
    return {
        "rows": rows,
        "numeric_equal": all(r["logits_equal"] and r["p_equal"] for r in rows),
        "declared_ordinary_rows": sum(map(len, replay.values())),
        "law_established": False,
    }


def run(
    history_root: Path,
    output: Path,
    work_seconds: float = 750,
    commit: Callable[[], Any] | None = None,
    mode: str = "cap32",
) -> dict[str, Any]:
    started = time.monotonic()
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= 750:
        raise ValueError("work_seconds must be finite and in (0,750]")
    loaded = load_inputs(history_root, mode)
    output.mkdir(parents=True, exist_ok=False)
    deadline = started + work_seconds
    checkpoint = commit or (lambda: None)
    report: dict[str, Any] = {
        "status": "collecting",
        "manifest_sha256": canonical(loaded["manifest"]),
        "completed_phases": [],
        "exact_distribution_law": False,
    }
    write(output / "manifest.json", loaded["manifest"])
    write(output / "source-input-freeze.json", loaded["freeze"])
    (output / "inputs.json").write_bytes(Path(loaded["input_path"]).read_bytes())
    write(output / "summary.json", report)
    applied: list[tuple[str, str]] = []
    package: Path | None = None
    try:
        remaining(deadline)
        source = sibling("selector_probability_probe")
        acceptance = sibling("original_acceptance_probe")
        acceptance.runtime(importlib.import_module("torch"), output)
        source.pinned_runtime_sources(output / "installed-source")
        acceptance.pin_sources(output)
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("missing installed pinned engine")
        package = Path(spec.origin).parent
        guard_model_runner_source(package, output)
        guard_simulation_source(package, output)
        apply_baseline(package, output / "baseline-patches", applied)
        speculative = run_phase(
            output, "speculative", loaded["panel"], deadline, output / "replay.json", checkpoint
        )
        report["completed_phases"].append("speculative")
        captured = events(output / "speculative/events")
        case = loaded["panel"][0]
        protocol = validate_original_events(captured, case, speculative[case["rid"]])
        report.update(protocol)
        if mode == "post_rejection":
            replay, coverage = build_post_rejection_replay(case, speculative[case["rid"]], captured)
            report.update(coverage)
        else:
            replay = build_replay(case, speculative[case["rid"]], captured)
        write(output / "replay.json", replay)
        write(
            output / "replay-manifest.json",
            {
                "rows": replay,
                "sha256": canonical(replay),
                "actual_sources": {e["record"]: e["sha256"] for e in captured},
                **({"post_rejection_coverage": coverage} if mode == "post_rejection" else {}),
                "scope": "forced conditional prefixes, no coupled RNG/token-law claim",
            },
        )
        restore_baseline(package, output / "baseline-patches", applied)
        ordinary_cases = []
        for rid, rows in replay.items():
            ordinary_cases.append(dict(case, rid=rid, max_new_tokens=len(rows)))
        write(output / "AR-panel.json", ordinary_cases)
        control = run_phase(
            output, "ar", ordinary_cases, deadline, output / "replay.json", checkpoint
        )
        report["completed_phases"].append("ar")
        for rid, rows in replay.items():
            if control[rid]["output_ids"] != [r["token"] for r in rows]:
                raise ValueError("ordinary replay stopped before exact frozen conditional coverage")
        result = compare_rows(captured, events(output / "ar/events"), replay)
        result["numeric_equal"] = (
            result["numeric_equal"] and protocol["constructor_reference_equal"]
        )
        report.update(
            result,
            status=(
                "coverage_unmet"
                if mode == "post_rejection" and not report["coverage_met"]
                else "diagnostic_collection_complete"
            ),
        )
    except BaseException as error:
        report.update(
            status="failed",
            error={
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        primary = sys.exc_info()[1]
        actions: list[Callable[[], Any]] = []
        if package is not None and applied:
            actions.append(lambda: restore_baseline(package, output / "baseline-patches", applied))
        actions.extend([lambda: write(output / "summary.json", report), checkpoint])
        cleanup_actions(primary, actions)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work-seconds", type=float, default=750)
    parser.add_argument("--mode", choices=["cap32", "post_rejection"], default="cap32")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        loaded = load_inputs(args.history, args.mode)
        print(
            json.dumps(
                {
                    "manifest_sha256": canonical(loaded["manifest"]),
                    "manifest": loaded["manifest"],
                    "freeze": loaded["freeze"],
                }
            )
        )
    else:
        if args.output is None:
            parser.error("--output is required")
        run(args.history, args.output, args.work_seconds, mode=args.mode)


if __name__ == "__main__":
    main()
