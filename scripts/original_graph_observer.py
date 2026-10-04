"""Passive activated original greedy/graph observer; native capture delegates untouched."""

from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path
from typing import Any, cast

import original_verifier_model_probe as helpers
import target_graph_observer as ordinary

from specdec_robustness import lifecycle_probe

SOURCE_PINS = dict(ordinary.SOURCE_PINS) | {
    "srt/speculative/dflash_info.py": (
        "9e703a1cf0eac7975f865d187459de7bce0890fa67cf6c749a1b2fadb09b71ef"
    ),
    "srt/speculative/dflash_info_v2.py": (
        "c66fd2a9629c5f0f36ad4eca34f2910dc8e8af509fd8c6b2fa3fd2722f18004f"
    ),
    "srt/speculative/dflash_worker_v2.py": (
        "99a44f45747a2cfc69423193cf8d2745c9a4ac320e3c200e37fe46395208f91f"
    ),
    "srt/speculative/dflash_utils.py": (
        "dbb3bb6d6a9939d888a7c4e1630080ec3c29a2a4277d1c59e6c5a0f75fd4b4d5"
    ),
    "srt/speculative/draft_worker_common.py": (
        "0b0e34e0a42ff6ea764e232b29cc5d55d94cc4197134694cb435ae9df50f24de"
    ),
    "srt/speculative/spec_info.py": (
        "43e59f9d15b711753a9170807452f5643085cc9d9811345761559b0e908d2fa9"
    ),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "fbf54904b972e68aaa804b53de07075e09b203148082034faeccbaae79e451a9"
    ),
    "srt/speculative/spec_utils.py": (
        "58bd378c7444a7fdd6f0aa7b1ddf4b21e4ceb30553e5fc6a988709a46d7eb8fa"
    ),
    "srt/models/dflash.py": ("10cba6aeac6986537114a7cc26df296d308e45c849c18f690d451bf63a9c4871"),
    "kernels/ops/speculative/dflash.py": (
        "21f11619531f493bbe9f71d465912ca707f2d722991832e446ff65aecb40528c"
    ),
}
_CONTEXT: dict[str, Any] | None = None
_SEQ = 0
_WORKER: Any = None
_OBSERVER_PRIMARY: BaseException | None = None
_RUNNERS: dict[int, str] = {}
_MAX_ELEMENTS = 8 * 248320
_MAX_SMALL_ELEMENTS = 1048576


def active_control() -> dict[str, Any] | None:
    value = json.loads(Path(os.environ["SPECDEC_ORIGINAL_GRAPH_CONTROL"]).read_text())
    return value if value.get("ready") is True and value.get("active") is not None else None


def outside_capture() -> None:
    if importlib.import_module("torch").cuda.is_current_stream_capturing():
        raise ValueError("original graph evidence cannot copy inside native capture")


def record(stage: str, payload: dict[str, Any]) -> None:
    global _SEQ
    root = Path(os.environ["SPECDEC_ORIGINAL_GRAPH_EVENTS"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{os.getpid()}-{_SEQ:07d}.json").open("xb") as stream:
        stream.write(
            json.dumps(
                {"stage": stage, "context": _CONTEXT, "payload": payload},
                sort_keys=True,
                allow_nan=False,
            ).encode()
        )
        stream.flush()
        os.fsync(stream.fileno())
    _SEQ += 1


def array_record(stage: str, values: dict[str, Any], payload: dict[str, Any] | None = None) -> None:
    """Archive original logical tensor bits before schema checks, bounded contracts first."""
    outside_capture()
    import numpy as np

    torch = importlib.import_module("torch")
    root = Path(os.environ["SPECDEC_ORIGINAL_GRAPH_EVENTS"])
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{os.getpid()}-{_SEQ:07d}"
    contracts = {}
    for name, value in values.items():
        contracts[name] = (
            None
            if value is None
            else {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "stride": list(value.stride()),
                "device": str(value.device),
                "is_cuda": bool(value.is_cuda),
                "numel": value.numel(),
                "element_size": value.element_size(),
            }
        )
    contract_data = json.dumps(contracts, sort_keys=True, allow_nan=False).encode()
    with (root / (stem + ".contract")).open("xb") as stream:
        stream.write(contract_data)
        stream.flush()
        os.fsync(stream.fileno())
    data = {}
    for name, value in values.items():
        if value is None:
            continue
        bound = _MAX_ELEMENTS if name.endswith("logits") else _MAX_SMALL_ELEMENTS
        if value.numel() > bound or value.numel() * value.element_size() > bound * 8:
            error = ValueError(
                "original graph raw copy unavailable: exceeds declared evidence bound"
            )
            message = str(error)

            def unavailable(message: str = message) -> None:
                record(
                    "arrays_unavailable",
                    {
                        "requested_stage": stage,
                        "contracts": contracts,
                        "contract_file": stem + ".contract",
                        "error": message,
                    },
                )

            helpers.evidence_action(error, unavailable)
            raise error
        # Singleton dimensions may be contiguous despite a stride larger than
        # one; dtype byte views require an actual dense final dimension. A fresh
        # one-dimensional destination fixes layout without touching native data.
        cpu = torch.empty((value.numel(),), dtype=value.dtype, device="cpu")
        cpu.copy_(value.detach().cpu().reshape(-1))
        data[name] = cpu.view(torch.uint8).numpy().copy()
        cast(dict[str, Any], contracts[name])["native_sha256"] = hashlib.sha256(
            data[name].tobytes()
        ).hexdigest()
    filename = stem + ".npz"
    with (root / filename).open("xb") as stream:
        np.savez(stream, **data)
        stream.flush()
        os.fsync(stream.fileno())
    record(
        stage,
        dict(
            payload or {},
            arrays={
                "file": filename,
                "sha256": hashlib.sha256((root / filename).read_bytes()).hexdigest(),
                "contract_file": stem + ".contract",
                "contract_sha256": hashlib.sha256(contract_data).hexdigest(),
                "contracts": contracts,
            },
        ),
    )


def pin(module: Any, function: Any, qualname: str) -> None:
    name = "/".join(module.__name__.split(".")[1:]) + ".py"
    path = Path(module.__file__)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    located = helpers.sibling("original_acceptance_probe").located(function)
    if (
        actual != SOURCE_PINS[name]
        or Path(located["path"]).resolve() != path.resolve()
        or located["qualname"] != qualname
    ):
        raise ValueError("original graph callable/source binding differs: " + qualname)
    record("source_hook", {"relative": name, "sha256": actual, "callable": located})


def rng() -> dict[str, Any]:
    outside_capture()
    torch = importlib.import_module("torch")
    return {"cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}


def sampling(info: Any) -> dict[str, Any]:
    outside_capture()
    if info is None:
        raise ValueError("original greedy actual sampling_info missing")
    values = {
        "temperatures": info.temperatures.detach().cpu().tolist(),
        "top_ks": info.top_ks.detach().cpu().tolist(),
        "top_ps": info.top_ps.detach().cpu().tolist(),
        "min_ps": info.min_ps.detach().cpu().tolist(),
        "is_all_greedy": bool(info.is_all_greedy),
        "is_any_greedy": bool(info.is_any_greedy),
        "sampling_seed": info.sampling_seed,
        "custom_processors": bool(info.has_custom_logit_processor),
        "grammar": any(g is not None for g in (info.grammars or [])),
    }
    if values != {
        "temperatures": [[1.0]],
        "top_ks": [1],
        "top_ps": [1.0],
        "min_ps": [0.0],
        "is_all_greedy": True,
        "is_any_greedy": True,
        "sampling_seed": None,
        "custom_processors": False,
        "grammar": False,
    }:
        record("sampling_route_failure", values)
        raise ValueError("actual original greedy normalized route differs")
    return values


def cache_values(worker: Any) -> dict[str, Any]:
    values = {"accept_cache": worker._accept_len_buf}
    for kind in ("commit_lens", "bonus_id", "out_tokens", "new_seq_lens"):
        for slot, value in enumerate(getattr(worker, "_" + kind + "_bufs")):
            values[kind + "_cache_" + str(slot)] = value
    return values


def batch_values(batch: Any) -> dict[str, Any]:
    return {
        name: getattr(batch, name, None)
        for name in ("input_ids", "positions", "seq_lens", "req_pool_indices", "out_cache_loc")
    }


def sampler_values(worker: Any) -> dict[str, Any]:
    sampler = worker._draft_sampler
    return (
        {}
        if sampler is None
        else {
            "sampler_" + name: getattr(sampler, name)[:1]
            if name in ("temperatures", "greedy_mask", "candidate_out", "q_out", "uniforms")
            else getattr(sampler, name)[:7]
            for name in ("out", "temperatures", "greedy_mask", "candidate_out", "q_out", "uniforms")
        }
    )


def remember_observer_failure(error: BaseException) -> None:
    global _OBSERVER_PRIMARY
    if _OBSERVER_PRIMARY is None:
        _OBSERVER_PRIMARY = error
    else:
        note = getattr(_OBSERVER_PRIMARY, "add_note", None)
        if note is not None:
            note("secondary observer failure: " + repr(error))
        print("secondary observer failure: " + repr(error), file=sys.stderr)


def observed_fused_call(native: Any, kwargs: dict[str, Any]) -> Any:
    # Original _accept_block catches Exception around this call. Observer faults
    # must not enter that catch and manufacture fallback or skip native arithmetic.
    try:
        array_record("fused_entry", kwargs | cache_values(_WORKER))
    except BaseException as observer_error:
        remember_observer_failure(observer_error)
    try:
        result = native(**kwargs)
    except BaseException as native_error:
        message = str(native_error)
        helpers.evidence_action(
            native_error,
            lambda: array_record(
                "fused_native_failure", kwargs | cache_values(_WORKER), {"error": message}
            ),
        )
        raise
    try:
        array_record("fused_exit", kwargs | cache_values(_WORKER))
    except BaseException as observer_error:
        remember_observer_failure(observer_error)
    return result


def install_worker(module: Any) -> None:
    cls = module.DFlashWorkerV2
    names = (
        "__init__",
        "init_cuda_graphs",
        "forward_batch_generation",
        "_accept_block",
        "_propose_selector_block",
        "_selector_sampling_accept",
        "_update_target_mamba_state_after_verify",
        "_append_target_hidden_to_draft_kv_by_loc",
        "_make_next_draft_input_decode",
    )
    for name in names:
        pin(module, getattr(cls, name), "DFlashWorkerV2." + name)
    for name in ("stage_sampling_params", "__call__"):
        pin(module, getattr(module._SelectorDraftSampler, name), "_SelectorDraftSampler." + name)
    common = importlib.import_module("sglang.srt.speculative.draft_worker_common")
    draft = importlib.import_module("sglang.srt.speculative.dspark_components.dspark_draft")
    spec = importlib.import_module("sglang.srt.speculative.spec_info")
    utils = importlib.import_module("sglang.srt.speculative.spec_utils")
    model = importlib.import_module("sglang.srt.models.dflash")
    kernel = importlib.import_module("sglang.kernels.ops.speculative.dflash")
    for helper, name, qualname in (
        (common, "make_draft_block_spec_info", "make_draft_block_spec_info"),
        (common, "make_draft_sampler_capture_hook", "make_draft_sampler_capture_hook"),
        (draft, "resolve_greedy_mask", "resolve_greedy_mask"),
        (spec, "SpeculativeAlgorithm", "SpeculativeAlgorithm"),
    ):
        function = getattr(helper, name)
        if name != "SpeculativeAlgorithm":
            pin(helper, function, qualname)
        if getattr(module, name) is not function:
            raise ValueError("original graph helper imported binding differs: " + name)
    if (
        model.selector_walk_triton is not kernel.selector_walk_triton
        or module._compute_dflash_accept_bonus_triton_unchecked
        is not kernel._compute_dflash_accept_bonus_triton_unchecked
    ):
        raise ValueError("original learned selector/fused greedy bindings differ")
    pin(model, model.CandidateSelector.sample_path, "CandidateSelector.sample_path")
    pin(kernel, kernel.selector_walk_triton, "selector_walk_triton")
    pin(
        kernel,
        kernel._compute_dflash_accept_bonus_triton_unchecked,
        "_compute_dflash_accept_bonus_triton_unchecked",
    )
    if (
        type(module.SIMULATE_ACC_LEN) is not type(utils.SIMULATE_ACC_LEN)
        or module.SIMULATE_ACC_LEN != utils.SIMULATE_ACC_LEN
        or module.SIMULATE_ACC_LEN != -1
    ):
        raise ValueError("original graph simulation binding differs")
    info = importlib.import_module("sglang.srt.speculative.dflash_info")
    frontier = importlib.import_module("sglang.srt.speculative.dflash_info_v2")
    pin(
        spec,
        spec.SpeculativeAlgorithm.get_num_tokens_per_req_for_target_verify,
        "SpeculativeAlgorithm.get_num_tokens_per_req_for_target_verify",
    )
    pin(info, info.DFlashVerifyInput.__post_init__, "DFlashVerifyInput.__post_init__")
    pin(frontier, frontier.DFlashDraftInputV2.__post_init__, "DFlashDraftInputV2.__post_init__")
    if (
        common.DFlashVerifyInput is not info.DFlashVerifyInput
        or common.DFlashDraftInputV2 is not frontier.DFlashDraftInputV2
        or module.DFlashDraftInputV2 is not frontier.DFlashDraftInputV2
    ):
        raise ValueError("native graph verify/frontier input imported class differs")
    record(
        "native_bindings",
        {
            "selector_kernel": True,
            "fused_greedy_kernel": True,
            "helper_imports": True,
            "simulation_value": module.SIMULATE_ACC_LEN,
            "simulation_type": type(module.SIMULATE_ACC_LEN).__name__,
            "constructor_patched": False,
        },
    )
    initialize, forward, block, setup = (
        cls.__init__,
        cls.forward_batch_generation,
        cls._accept_block,
        cls.init_cuda_graphs,
    )

    @functools.wraps(initialize)
    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        global _WORKER
        initialize(self, *args, **kwargs)
        _WORKER = self
        _RUNNERS[id(self.model_runner)] = "target_verify"
        _RUNNERS[id(self.draft_model_runner)] = "draft"

    @functools.wraps(setup)
    def graphs(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = setup(self, *args, **kwargs)
        outside_capture()
        sampler = self._draft_sampler
        hooks = self.draft_model_runner.capture_tail_hooks
        record(
            "capture_setup",
            {
                "sampler_type": None
                if sampler is None
                else type(sampler).__module__ + "." + type(sampler).__qualname__,
                "head_attached": self.draft_model.lm_head
                is module.unwrap_lora_layer(getattr(self.model_runner.model, "lm_head", None)),
                "capture_tail_qualnames": [
                    helpers.sibling("original_acceptance_probe").located(h)["qualname"]
                    for h in hooks
                ],
                "target_runner_present": self.model_runner.decode_cuda_graph_runner is not None,
                "draft_runner_present": self.draft_model_runner.decode_cuda_graph_runner
                is not None,
                "target_graph_memory": str(self.model_runner.graph_memory_usage),
                "draft_graph_memory": str(self.draft_model_runner.graph_memory_usage),
            },
        )
        return result

    @functools.wraps(forward)
    def worker(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        global _CONTEXT
        control = active_control()
        if control is None:
            return forward(self, batch, *args, **kwargs)
        if _CONTEXT is not None:
            raise ValueError("nested original greedy worker")
        outside_capture()
        context = helpers.sibling("modal_sampling_replay").capture_context(batch, _SEQ)
        if context["request_ids"] != [control["active"]]:
            raise ValueError("original greedy activation/request differs")
        context["activation_generation"] = control["generation"]
        _CONTEXT = context
        try:
            route = helpers.original_route_evidence(self, module, model, utils)
            # The original ratio helper's sole intentionally inapplicable predicate is q presence.
            expected = dict(route["predicates"])
            expected["selector_sample_present"] = self._selector_sample is None
            tp_module = importlib.import_module("sglang.srt.managers.tp_worker")
            runner_module = importlib.import_module("sglang.srt.model_executor.model_runner")
            expected |= {
                "target_exact_tp_worker": type(self._target_worker) is tp_module.TpModelWorker,
                "draft_exact_tp_worker": type(self._draft_worker) is tp_module.TpModelWorker,
                "target_runner_exact": type(self.model_runner) is runner_module.ModelRunner,
                "draft_runner_exact": type(self.draft_model_runner) is runner_module.ModelRunner,
                "target_runner_owned": self.model_runner is self._target_worker.model_runner,
                "draft_runner_owned": self.draft_model_runner is self._draft_worker.model_runner,
            }
            expected |= {
                "block_width_eight": self.block_size == 8,
                "compact_window_disabled": not self.use_compact_draft_cache,
            }
            record(
                "original_greedy_route",
                route
                | {
                    "greedy_predicates": expected,
                    "ratio_predicate_inapplicable": "selector_sample_present; greedy requires None",
                },
            )
            if not all(expected.values()) or self.block_size != 8 or self.use_compact_draft_cache:
                raise ValueError("actual original greedy source route differs")
            array_record(
                "worker_entry",
                rng() | {"batch_seq_lens": batch.seq_lens, "batch_pool": batch.req_pool_indices},
                {"sampling": sampling(batch.sampling_info), "block_size": 8},
            )
            result = forward(self, batch, *args, **kwargs)
            next_input = result.next_draft_input
            array_record(
                "worker_exit",
                rng()
                | {
                    name: getattr(result, name, None)
                    for name in ("next_token_ids", "accept_lens", "new_seq_lens")
                }
                | {
                    "next_bonus": getattr(next_input, "bonus_tokens", None),
                    "next_seq_lens": getattr(next_input, "new_seq_lens", None),
                },
                {
                    "can_run_cuda_graph": result.can_run_cuda_graph,
                    "speculative_num_draft_tokens": result.speculative_num_draft_tokens,
                },
            )
            return result
        except BaseException as error:
            message = str(error)
            helpers.evidence_action(error, lambda: record("worker_failure", {"error": message}))
            raise
        finally:
            _CONTEXT = None

    @functools.wraps(block)
    def accept(self: Any, **kwargs: Any) -> Any:
        global _OBSERVER_PRIMARY
        if _CONTEXT is None:
            return block(self, **kwargs)
        entry = {
            "candidates": kwargs["candidates"],
            "target_logits": kwargs["next_token_logits"],
            "prefix_lens": kwargs["prefix_lens"],
        } | cache_values(self)
        array_record(
            "accept_entry",
            entry | rng(),
            {
                "q_is_none": self._selector_sample is None,
                "all_greedy": bool(kwargs["sampling_info"].is_all_greedy),
                "use_triton": bool(self._use_triton_accept_bonus),
                "slot": self._accept_bonus_buffer_slot,
                "capacity": self._accept_bonus_buffer_cap,
                "bs": kwargs["bs"],
            },
        )
        if self._selector_sample is not None or not kwargs["sampling_info"].is_all_greedy:
            raise ValueError("native greedy None-q acceptance branch unavailable")
        _OBSERVER_PRIMARY = None
        try:
            result = block(self, **kwargs)
        except BaseException as error:
            message = str(error)
            helpers.evidence_action(
                error,
                lambda: array_record("accept_failure", cache_values(self), {"error": message}),
            )
            raise
        raw_return = (
            {
                "return_" + str(i): value
                for i, value in enumerate(result)
                if hasattr(value, "detach")
            }
            if isinstance(result, (tuple, list))
            else {}
        )
        primary = _OBSERVER_PRIMARY
        helpers.evidence_action(
            primary,
            lambda: array_record(
                "accept_raw_exit",
                raw_return | cache_values(self),
                {
                    "return_type": type(result).__name__,
                    "return_length": len(result) if isinstance(result, (tuple, list)) else None,
                },
            ),
        )
        if primary is not None:
            _OBSERVER_PRIMARY = None
            raise primary
        if not isinstance(result, tuple) or len(result) != 6:
            raise ValueError("native greedy return schema differs after raw preservation")
        array_record(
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
                    result,
                    strict=True,
                )
            )
            | cache_values(self)
            | rng(),
            {
                "use_triton": bool(self._use_triton_accept_bonus),
                "slot": self._accept_bonus_buffer_slot,
                "capacity": self._accept_bonus_buffer_cap,
            },
        )
        return result

    cls.__init__, cls.init_cuda_graphs, cls.forward_batch_generation, cls._accept_block = (
        init,
        graphs,
        worker,
        accept,
    )
    # Only eager serving calls execute this wrapper; captured selector work is not instrumented.
    propose = cls._propose_selector_block

    @functools.wraps(propose)
    def eager(self: Any, **kwargs: Any) -> Any:
        if _CONTEXT is None:
            return propose(self, **kwargs)
        array_record(
            "eager_selector_entry",
            rng() | {"anchor": kwargs["anchor_token_ids"]},
            {"sampling": sampling(kwargs["sampling_info"])},
        )
        result = propose(self, **kwargs)
        array_record(
            "eager_selector_exit",
            {"proposed_tail": result} | rng(),
            {
                "q_is_none": self._selector_sample is None,
                "head_attached": self.draft_model.lm_head
                is module.unwrap_lora_layer(getattr(self.model_runner.model, "lm_head", None)),
            },
        )
        return result

    cls._propose_selector_block = eager
    for method, stage in (
        ("_update_target_mamba_state_after_verify", "mamba_commit"),
        ("_append_target_hidden_to_draft_kv_by_loc", "draft_kv_commit"),
        ("_make_next_draft_input_decode", "next_draft"),
    ):
        original = getattr(cls, method)

        def wrapped(
            self: Any, *args: Any, _original: Any = original, _stage: str = stage, **kwargs: Any
        ) -> Any:
            if _CONTEXT is None:
                return _original(self, *args, **kwargs)
            values = {
                k: v for k, v in kwargs.items() if hasattr(v, "detach") and k != "target_hidden"
            }
            array_record(_stage + "_entry", values)
            if _stage == "mamba_commit":
                backend = self.target_worker.model_runner.attn_backend
                bound = backend.update_mamba_state_after_mtp_verify
                owned = "update_mamba_state_after_mtp_verify" in getattr(backend, "__dict__", {})

                def callback(**callback_kwargs: Any) -> Any:
                    values = {k: v for k, v in callback_kwargs.items() if hasattr(v, "detach")}
                    array_record(
                        "mamba_native_callback",
                        values,
                        {"callable": helpers.sibling("original_acceptance_probe").located(bound)},
                    )
                    return bound(**callback_kwargs)

                backend.update_mamba_state_after_mtp_verify = callback
                try:
                    result = _original(self, *args, **kwargs)
                finally:
                    if owned:
                        backend.update_mamba_state_after_mtp_verify = bound
                    else:
                        del backend.update_mamba_state_after_mtp_verify
            else:
                result = _original(self, *args, **kwargs)
            array_record(_stage + "_exit", {}, {"returned": True})
            return result

        setattr(cls, method, functools.wraps(original)(wrapped))
    native_fused = module._compute_dflash_accept_bonus_triton_unchecked

    @functools.wraps(native_fused)
    def fused(**kwargs: Any) -> Any:
        if _CONTEXT is None:
            return native_fused(**kwargs)
        return observed_fused_call(native_fused, kwargs)

    module._compute_dflash_accept_bonus_triton_unchecked = fused
    for name in ("_selector_sampling_accept",):
        original = getattr(cls, name)

        def forbidden(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            if _CONTEXT is not None:
                record("forbidden_ratio_call", {"method": _original.__name__})
            return _original(self, *args, **kwargs)

        setattr(cls, name, functools.wraps(original)(forbidden))
    native_sample = model.CandidateSelector.sample_path

    @functools.wraps(native_sample)
    def selector(self: Any, **kwargs: Any) -> Any:
        if _CONTEXT is None:
            return native_sample(self, **kwargs)
        array_record("selector_entry", kwargs)
        result = native_sample(self, **kwargs)
        array_record(
            "selector_exit", dict(zip(("selector_tokens", "selector_q"), result, strict=True))
        )
        return result

    model.CandidateSelector.sample_path = selector
    stage = module._SelectorDraftSampler.stage_sampling_params

    @functools.wraps(stage)
    def stage_params(self: Any, **kwargs: Any) -> Any:
        result = stage(self, **kwargs)
        if _CONTEXT is not None:
            array_record(
                "sampler_staged",
                {
                    "greedy_mask": self.greedy_mask[: kwargs["bs"]],
                    "temperatures": self.temperatures[: kwargs["bs"]],
                },
            )
        return result

    module._SelectorDraftSampler.stage_sampling_params = stage_params


def install_tp(module: Any) -> None:
    cls = module.TpModelWorker
    original = cls.forward_batch_generation
    pin(module, original, "TpModelWorker.forward_batch_generation")

    @functools.wraps(original)
    def forward(self: Any, batch: Any = None, *args: Any, **kwargs: Any) -> Any:
        global _CONTEXT
        control = active_control()
        if control is None or _CONTEXT is not None:
            return original(self, batch, *args, **kwargs)
        outside_capture()
        if (
            self.enable_overlap
            or self.enable_spec
            or not self.model_runner.spec_algorithm.is_none()
        ):
            raise ValueError("ordinary reference worker route differs")
        context = helpers.sibling("modal_sampling_replay").capture_context(batch, _SEQ)
        if context["request_ids"] != [control["active"]]:
            raise ValueError("ordinary reference activation differs")
        context["activation_generation"] = control["generation"]
        _CONTEXT = context
        _RUNNERS[id(self.model_runner)] = "ordinary"
        try:
            array_record(
                "worker_entry",
                rng() | {"batch_seq_lens": batch.seq_lens, "batch_pool": batch.req_pool_indices},
                {"sampling": sampling(batch.sampling_info), "block_size": 1},
            )
            result = original(self, batch, *args, **kwargs)
            array_record(
                "worker_exit",
                rng() | {"next_token_ids": result.next_token_ids},
                {
                    "can_run_cuda_graph": result.can_run_cuda_graph,
                    "speculative_num_draft_tokens": None,
                },
            )
            return result
        except BaseException as error:
            message = str(error)
            helpers.evidence_action(error, lambda: record("worker_failure", {"error": message}))
            raise
        finally:
            _CONTEXT = None

    cls.forward_batch_generation = forward


def install_runner(module: Any) -> None:
    cls = module.ModelRunner
    original = cls._forward_raw
    pin(module, original, "ModelRunner._forward_raw")

    @functools.wraps(original)
    def forward(self: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        batch = forward_batch
        if _CONTEXT is None:
            return original(self, batch, *args, **kwargs)
        outside_capture()
        role = _RUNNERS.get(id(self))
        if role is None:
            raise ValueError("actual model runner role is not source-bound")
        runner = self.decode_cuda_graph_runner
        metadata = {
            "role": role,
            "mode": batch.forward_mode.name,
            "batch_size": batch.batch_size,
            "spec_width": getattr(batch.spec_info, "num_tokens_per_req", None),
            "decode_runner": None
            if runner is None
            else type(runner).__module__ + "." + type(runner).__qualname__,
            "prefill_runner_type": None
            if self.prefill_cuda_graph_runner is None
            else type(self.prefill_cuda_graph_runner).__module__
            + "."
            + type(self.prefill_cuda_graph_runner).__qualname__,
        }
        array_record("forward_entry", batch_values(batch), metadata)
        result = original(self, batch, *args, **kwargs)
        values = {"returned_logits": result.logits_output.next_token_logits}
        array_record("forward_exit", values, metadata | {"can_run_graph": result.can_run_graph})
        if role == "draft" and _WORKER is not None and result.can_run_graph:
            array_record(
                "folded_selector_output",
                sampler_values(_WORKER) | rng(),
                {"role": "draft", "q_is_none": _WORKER._selector_sample is None},
            )
        return result

    cls._forward_raw = forward


def install_decode(module: Any) -> None:
    cls = module.DecodeCudaGraphRunner
    for name in ("can_run_graph", "execute"):
        pin(module, getattr(cls, name), "DecodeCudaGraphRunner." + name)
    eligible, execute = cls.can_run_graph, cls.execute

    @functools.wraps(eligible)
    def can_run(self: Any, forward_batch: Any) -> Any:
        batch = forward_batch
        result = eligible(self, batch)
        if _CONTEXT is not None:
            outside_capture()
            record(
                "graph_eligibility",
                {
                    "role": _RUNNERS.get(id(self.model_runner)),
                    "mode": batch.forward_mode.name,
                    "eligible": bool(result),
                    "capture_bs": list(self.capture_bs),
                    "max_bs": self.max_bs,
                    "captured_req_width": self.captured_req_width,
                    "capture_forward_mode": self.capture_forward_mode.name,
                },
            )
        return result

    @functools.wraps(execute)
    def replay(self: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        batch = forward_batch
        if _CONTEXT is None:
            return execute(self, batch, *args, **kwargs)
        outside_capture()
        role = _RUNNERS.get(id(self.model_runner))
        values = batch_values(batch) | rng()
        if role == "draft" and _WORKER is not None:
            sampler = _WORKER._draft_sampler
            if sampler is not None:
                values |= {
                    "staged_greedy_mask": sampler.greedy_mask[:1],
                    "staged_temperatures": sampler.temperatures[:1],
                }
        array_record(
            "decode_execute_entry", values, {"role": role, "mode": batch.forward_mode.name}
        )
        result = execute(self, batch, *args, **kwargs)
        array_record(
            "decode_execute_exit",
            rng(),
            {
                "role": role,
                "backend": type(self.backend).__module__ + "." + type(self.backend).__qualname__,
                "raw_bs": self.raw_bs,
                "bs": self.bs,
                "raw_num_token": self.raw_num_token,
            },
        )
        return result

    cls.can_run_graph, cls.execute = can_run, replay


def install_backend(module: Any) -> None:
    cls = module.FullCudaGraphBackend
    original = cls.replay
    pin(module, original, "FullCudaGraphBackend.replay")

    @functools.wraps(original)
    def replay(self: Any, shape_key: Any, static_forward_batch: Any, **kwargs: Any) -> Any:
        key, batch = shape_key, static_forward_batch
        if _CONTEXT is None:
            return original(self, key, batch, **kwargs)
        outside_capture()
        runner = self._cuda_graph_runner
        torch = importlib.import_module("torch")
        if key not in self._graphs or not isinstance(self._graphs[key], torch.cuda.CUDAGraph):
            raise ValueError("actual full replay does not own native captured graph")
        values = batch_values(batch)
        for name in ("input_ids", "positions", "out_cache_loc"):
            values["staged_" + name] = getattr(runner.buffers, name)[: runner.raw_num_token]
        for name in ("seq_lens", "req_pool_indices"):
            values["staged_" + name] = getattr(runner.buffers, name)[: runner.raw_bs]
        array_record(
            "full_replay_entry",
            values,
            {
                "role": _RUNNERS.get(id(runner.model_runner)),
                "shape_size": key.size,
                "raw_width": runner.raw_num_token,
                "graph_type": type(self._graphs[key]).__module__
                + "."
                + type(self._graphs[key]).__qualname__,
            },
        )
        result = original(self, key, batch, **kwargs)
        array_record(
            "full_replay_exit",
            {},
            {
                "role": _RUNNERS.get(id(runner.model_runner)),
                "shape_size": key.size,
                "returned": True,
            },
        )
        return result

    cls.replay = replay


class Lifecycle(lifecycle_probe.Observer):
    """Reuse pinned ownership instrument; startup capture never copies request state."""

    def emit(self, event: str, **fields: Any) -> None:
        outside_capture()
        super().emit(event, **fields)
        path = self.root / f"lifecycle-{os.getpid()}.jsonl"
        with path.open("ab") as stream:
            stream.flush()
            os.fsync(stream.fileno())

    def allocation(self, pool: Any, req: Any) -> None:
        if active_control() is not None:
            outside_capture()
            super().allocation(pool, req)

    def release(self, original: Any, req: Any, tree: Any, *args: Any, **kwargs: Any) -> Any:
        if id(req) not in self.active:
            return original(req, tree, *args, **kwargs)
        outside_capture()
        return super().release(original, req, tree, *args, **kwargs)

    def finish(self, allocator: Any) -> None:
        if id(allocator) in self.pending:
            outside_capture()
            super().finish(allocator)


HOOKS = {
    "sglang.srt.managers.tp_worker": install_tp,
    "sglang.srt.model_executor.model_runner": install_runner,
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner": install_decode,
    "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend": install_backend,
    "sglang.srt.speculative.dflash_worker_v2": install_worker,
}


class Loader(importlib.abc.Loader):
    def __init__(self, original: Any, name: str) -> None:
        self.original, self.name = original, name

    def create_module(self, spec: Any) -> Any:
        method = getattr(self.original, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module: Any) -> None:
        self.original.exec_module(module)
        HOOKS[self.name](module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in HOOKS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            raise ImportError("original graph hook source missing")
        spec.loader = Loader(spec.loader, fullname)
        return spec


def install() -> None:
    if any(n in sys.modules for n in (*HOOKS, *lifecycle_probe.MODULES)):
        raise ValueError("original graph instrumentation must precede engine imports")
    if any("native_worker_patch" in n or "dflash_native_verifier" in n for n in sys.modules):
        raise ValueError("original graph imported a replacement verifier")
    panel = os.environ["SPECDEC_ORIGINAL_GRAPH_PANEL"]
    cases = json.loads(Path(panel).read_text())
    if len(cases) != 18 or len({c["rid"] for c in cases}) != 18:
        raise ValueError("original graph lifecycle requires frozen full18 panel")
    lifecycle = Lifecycle(os.environ["SPECDEC_ORIGINAL_GRAPH_LIFECYCLE"], panel)
    sys.meta_path.insert(0, lifecycle_probe._Finder(lifecycle))
    sys.meta_path.insert(0, Finder())
    lifecycle.emit(
        "observer_installed", commit=lifecycle_probe.COMMIT, source_hashes=lifecycle_probe.HASHES
    )
    record(
        "observer_install",
        {
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "capture_tensor_snapshots": False,
            "constructor_patched": False,
        },
    )
