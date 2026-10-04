"""Passive compact original-selector task evidence; no token or RNG intervention."""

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
from typing import Any

import original_verifier_model_probe as diagnostic

_CONTEXT: dict[str, Any] | None = None
_BLOCK: int | None = None
_SEQ = 0
_HOOKS = {
    "sglang.srt.speculative.dflash_worker_v2": "worker",
    "sglang.kernels.ops.speculative.dspark.dspark_accept": "dspark",
}


def record(stage: str, payload: dict[str, Any]) -> None:
    global _SEQ
    root = Path(os.environ["SPECDEC_ORIGINAL_TASK_EVENTS"])
    root.mkdir(parents=True, exist_ok=True)
    value = {"stage": stage, "context": _CONTEXT, "block": _BLOCK, "payload": payload}
    data = json.dumps(value, allow_nan=False, sort_keys=True).encode()
    with (root / f"{os.getpid()}-{_SEQ:07d}.json").open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    _SEQ += 1


def small(tensor: Any) -> Any:
    return None if tensor is None else tensor.detach().cpu().tolist()


def pin_callable(module: Any, function: Any, expected: str, qualname: str) -> None:
    source = Path(module.__file__)
    located = diagnostic.sibling("original_acceptance_probe").located(function)
    if (
        hashlib.sha256(source.read_bytes()).hexdigest() != expected
        or Path(located["path"]).resolve() != source.resolve()
        or located["qualname"] != qualname
    ):
        raise ValueError("original task callable/source closure differs")
    record("source_hook", {"module": module.__name__, "sha256": expected, "callable": located})


def install_dspark(module: Any) -> None:
    from specdec_robustness.target_constructor_patch import (
        ORIGINAL_SHA256,
        rewrite_target_constructor,
    )

    data = Path(module.__file__).read_bytes()
    archive = Path(os.environ["SPECDEC_ORIGINAL_TASK_PATCH"])
    original = (archive / "original.py").read_bytes()
    if hashlib.sha256(
        original
    ).hexdigest() != ORIGINAL_SHA256 or data != rewrite_target_constructor(original):
        raise ValueError("actual task DSpark Torch constructor candidate differs")
    record(
        "constructor_binding",
        {
            "module": module.__name__,
            "sha256": hashlib.sha256(data).hexdigest(),
            "candidate": "SoftmaxTemp.torch unfiltered source call",
            "source_patch": str(archive),
        },
    )
    prior = diagnostic.sibling("selector_probability_probe")
    reject = importlib.import_module("sglang.kernels.ops.speculative.reject_sampling")
    utils = importlib.import_module("sglang.srt.speculative.dflash_utils")
    if (
        module.chain_speculative_sampling_triton is not reject.chain_speculative_sampling_triton
        or module._get_or_create_chain_verify_buffers
        is not utils._get_or_create_chain_verify_buffers
    ):
        raise ValueError("original task chain/cache binding differs")
    pin_callable(
        reject,
        reject.chain_speculative_sampling_triton,
        prior.SGLANG_PINS["kernels/ops/speculative/reject_sampling.py"],
        "chain_speculative_sampling_triton",
    )
    patched_hash = hashlib.sha256(data).hexdigest()
    for name in ("_accept_sampling_core", "accept_sampling", "SoftmaxTemp.torch"):
        function = (
            module.SoftmaxTemp.torch
            if name == "SoftmaxTemp.torch"
            else getattr(module, name)
        )
        pin_callable(module, function, patched_hash, name)
    native = module.chain_speculative_sampling_triton

    @functools.wraps(native)
    def chain(*args: Any, **kwargs: Any) -> Any:
        if _BLOCK is None:
            raise ValueError("native ratio chain lacks original block")
        # This binding is called with keywords by the pinned DSpark free function.
        if (
            args
            or kwargs.get("deterministic") is not True
            or kwargs.get("threshold_single") != 1.0
            or kwargs.get("threshold_acc") != 1.0
        ):
            raise ValueError("unexpected native chain positional API")
        record(
            "chain_entry",
            {
                "candidate_ids": small(kwargs["candidates"]),
                "kernel": native.__module__ + "." + native.__qualname__,
                "native_uniforms": small(kwargs["uniform_samples"]),
                "native_final_uniform": small(kwargs["uniform_samples_for_final_sampling"]),
                "retrive_index": small(kwargs["retrive_index"]),
                "retrive_next_token": small(kwargs["retrive_next_token"]),
                "retrive_next_sibling": small(kwargs["retrive_next_sibling"]),
            },
        )
        try:
            returned = native(**kwargs)
        except BaseException as error:
            message = str(error)
            diagnostic.evidence_action(error, lambda: record("chain_failure", {"error": message}))
            raise
        record(
            "chain_exit",
            {
                name: small(kwargs[name])
                for name in ("predicts", "accept_index", "accept_token_num")
            },
        )
        return returned

    module.chain_speculative_sampling_triton = chain

    free = module.accept_sampling

    @functools.wraps(free)
    def free_hook(*args: Any, **kwargs: Any) -> Any:
        if (
            args
            or _BLOCK is None
            or kwargs["gamma"] != 7
            or kwargs["verify_num_draft_tokens"] != 8
            or kwargs["cutoff_verify_lens"] is not None
        ):
            raise ValueError("original task free signature differs")
        diagnostic.require_info(kwargs["sampling_info"])
        record(
            "free_entry",
            {
                "gamma": 7,
                "verify_num_draft_tokens": 8,
                "target_constructor": "SoftmaxTemp.torch source-pinned unfiltered branch",
            },
        )
        result = free(**kwargs)
        record(
            "free_exit",
            {
                name: small(value)
                for name, value in zip(
                    ("accept_len", "bonus", "cap_trim_lens"), result, strict=True
                )
            },
        )
        return result

    module.accept_sampling = free_hook


def install_worker(module: Any) -> None:
    cls = module.DFlashWorkerV2
    prior = diagnostic.sibling("selector_probability_probe")
    for name in (
        "forward_batch_generation",
        "_accept_block",
        "_selector_sampling_accept",
        "_propose_selector_block",
        "_update_target_mamba_state_after_verify",
    ):
        pin_callable(
            module,
            getattr(cls, name),
            prior.SGLANG_PINS["srt/speculative/dflash_worker_v2.py"],
            "DFlashWorkerV2." + name,
        )
    model = importlib.import_module("sglang.srt.models.dflash")
    kernel = importlib.import_module("sglang.kernels.ops.speculative.dflash")
    if model.selector_walk_triton is not kernel.selector_walk_triton:
        raise ValueError("original task learned-selector kernel binding differs")
    pin_callable(
        model,
        model.CandidateSelector.sample_path,
        prior.SGLANG_PINS["srt/models/dflash.py"],
        "CandidateSelector.sample_path",
    )
    pin_callable(
        kernel,
        kernel.selector_walk_triton,
        prior.SGLANG_PINS["kernels/ops/speculative/dflash.py"],
        "selector_walk_triton",
    )
    dspark = importlib.import_module("sglang.kernels.ops.speculative.dspark.dspark_accept")
    if module.accept_sampling is not dspark.accept_sampling:
        raise ValueError("original task free binding differs")
    forward, block, selector = (
        cls.forward_batch_generation,
        cls._accept_block,
        cls._selector_sampling_accept,
    )
    commit = cls._update_target_mamba_state_after_verify

    @functools.wraps(forward)
    def forward_hook(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        global _CONTEXT
        if _CONTEXT is not None:
            raise ValueError("nested original task request")
        context = diagnostic.sibling("modal_sampling_replay").capture_context(batch, _SEQ)
        if len(context["requests"]) != 1:
            raise ValueError("original task requires singleton batches")
        _CONTEXT = context
        try:
            record("worker_entry", {})
            result = forward(self, batch, *args, **kwargs)
            record(
                "worker_exit",
                {
                    name: small(getattr(result, name))
                    for name in ("next_token_ids", "new_seq_lens", "accept_lens")
                },
            )
            return result
        finally:
            _CONTEXT = None

    @functools.wraps(block)
    def block_hook(self: Any, **kwargs: Any) -> Any:
        global _BLOCK
        if _CONTEXT is None or _BLOCK is not None:
            raise ValueError("original task block context differs")
        route = diagnostic.original_route_evidence(
            self,
            module,
            importlib.import_module("sglang.srt.models.dflash"),
            importlib.import_module("sglang.srt.speculative.spec_utils"),
        )
        record("original_route", route)
        if route["failed_predicates"]:
            raise ValueError("original task route differs: " + ",".join(route["failed_predicates"]))
        diagnostic.require_info(kwargs["sampling_info"])
        _BLOCK = _SEQ
        _CONTEXT["accept_block"] = _BLOCK
        try:
            ids, q = self._selector_sample
            record(
                "accept_entry",
                {
                    "candidates": small(kwargs["candidates"]),
                    "prefix_lens": small(kwargs["prefix_lens"]),
                    "positions": small(self._draft_block_positions_buf[:1]),
                    "sparse_ids": small(ids),
                    "sparse_q": small(q),
                    "q_dtype": str(q.dtype),
                    "q_shape": list(q.shape),
                },
            )
            returned = block(self, **kwargs)
            record(
                "accept_exit",
                {
                    name: small(value)
                    for name, value in zip(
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
                    if value is not None
                },
            )
            return returned
        except BaseException as error:
            message = str(error)
            diagnostic.evidence_action(error, lambda: record("block_failure", {"error": message}))
            raise
        finally:
            _BLOCK = None

    @functools.wraps(selector)
    def selector_hook(self: Any, **kwargs: Any) -> Any:
        import torch

        ids_before = kwargs["candidate_ids"].clone()
        q_before = kwargs["q_rows"].clone()
        primary = None
        try:
            return selector(self, **kwargs)
        except BaseException as error:
            primary = error
            raise
        finally:

            def cleanup_record() -> None:
                buffer = self._draft_probs_buf[:1]
                zero_bytes = bool(torch.all(buffer.view(torch.int32) == 0).item())
                unchanged = torch.equal(ids_before, kwargs["candidate_ids"]) and torch.equal(
                    q_before.view(torch.int32), kwargs["q_rows"].view(torch.int32)
                )
                record(
                    "selector_cleanup",
                    {"positive_zero": zero_bytes, "sparse_inputs_unchanged": unchanged},
                )
                if not zero_bytes or not unchanged:
                    raise ValueError("original task dense cleanup/input preservation differs")

            diagnostic.evidence_action(primary, cleanup_record)

    @functools.wraps(commit)
    def commit_hook(self: Any, **kwargs: Any) -> Any:
        if not self._need_mamba_verify_commit:
            raise ValueError("original task Mamba commit disabled")
        result = commit(self, **kwargs)
        record(
            "state_commit",
            {
                name: small(kwargs[name])
                for name in ("seq_lens_pre_verify", "seq_lens_post_verify", "commit_lens")
            },
        )
        return result

    cls.forward_batch_generation = forward_hook
    cls._accept_block = block_hook
    cls._selector_sampling_accept = selector_hook
    cls._update_target_mamba_state_after_verify = commit_hook
    record(
        "worker_binding",
        {
            "source_sha256": prior.SGLANG_PINS["srt/speculative/dflash_worker_v2.py"],
            "worker_substitution": False,
            "proposal_intervention": False,
            "rng_intervention": False,
        },
    )


class Loader(importlib.abc.Loader):
    def __init__(self, original: Any, name: str) -> None:
        self.original, self.name = original, name

    def create_module(self, spec: Any) -> Any:
        method = getattr(self.original, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module: Any) -> None:
        self.original.exec_module(module)
        (install_worker if _HOOKS[self.name] == "worker" else install_dspark)(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in _HOOKS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            raise ImportError("original task source hook missing")
        spec.loader = Loader(spec.loader, fullname)
        return spec


def install() -> None:
    if any(name in sys.modules for name in _HOOKS):
        raise ValueError("task observers must precede engine imports")
    if any(
        "native_worker_patch" in name or "dflash_native_verifier" in name for name in sys.modules
    ):
        raise ValueError("native target-match module present in original task")
    sys.meta_path.insert(0, Finder())
    record("observer_install", {"sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
