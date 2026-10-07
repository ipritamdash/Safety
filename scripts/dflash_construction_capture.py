"""Passive, source-pinned DFlash candidate traces and pre-forward work charges.

The original worker, selector and acceptance functions always execute unchanged.
Only single-request eager greedy eight-slot construction is supported.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any

WORKER = "sglang.srt.speculative.dflash_worker_v2"
RUNNER = "sglang.srt.model_executor.model_runner"
WORKER_SHA256 = "99a44f45747a2cfc69423193cf8d2745c9a4ac320e3c200e37fe46395208f91f"


def copy_tensor(value: Any) -> Any:
    return value.detach().cpu().clone() if hasattr(value, "detach") else value


class Capture:
    def __init__(self, contract: dict[str, Any]) -> None:
        from native_model_work_ledger import WorkLedger

        self.contract = contract
        self.root = Path(contract["output"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger = WorkLedger(contract["work_ledger"])
        self.undo: list[tuple[Any, str, Any, Any]] = []
        self.sequence = 0
        self.batches: dict[int, Any] = {}

    def save(self, record: dict[str, Any]) -> None:
        import torch

        name = f"{os.getpid()}-{self.sequence:08d}"
        self.sequence += 1
        tensor_path = self.root / (name + ".pt")
        with tensor_path.open("xb") as stream:
            torch.save(record, stream)
        with (self.root / (name + ".json")).open("x") as stream:
            json.dump(
                {
                    "tensor": tensor_path.name,
                    "sha256": hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
                    "request_id": record["request_id"],
                    "sequence": self.sequence - 1,
                },
                stream,
            )

    def replace(self, owner: Any, name: str, wrapped: Any) -> None:
        original = getattr(owner, name)
        if name not in owner.__dict__:
            raise ValueError("capture requires directly owned native method")
        self.undo.append((owner, name, original, wrapped))
        setattr(owner, name, wrapped)

    def instrument(self, module: Any, path: Path) -> None:
        expected = self.contract["native_sources"][module.__name__]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("native construction source differs: " + module.__name__)
        if module.__name__ == RUNNER:
            cls = module.ModelRunner
            original = cls.forward
            signature = inspect.signature(original)
            capture = self

            @functools.wraps(original)
            def forward(instance: Any, *args: Any, **kwargs: Any) -> Any:
                bound = signature.bind(instance, *args, **kwargs)
                batch = bound.arguments["forward_batch"]
                model = type(instance.model).__name__
                if model in {"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"}:
                    role = "target"
                elif model == "DFlash2DraftModel":
                    role = "draft"
                else:
                    raise ValueError("unaccounted native model class: " + model)
                tokens = int(batch.input_ids.numel())
                if tokens <= 0:
                    raise ValueError("empty/idle model execution unsupported in construction")
                capture.ledger.reserve(**{role + "_forwards": 1, role + "_tokens": tokens})
                return original(instance, *args, **kwargs)

            self.replace(cls, "forward", forward)
            return
        if expected != WORKER_SHA256:
            raise ValueError("DFlash worker revision differs")
        cls = module.DFlashWorkerV2
        original_forward, original_accept = cls.forward_batch_generation, cls._accept_block
        signature = inspect.signature(original_forward)
        capture = self

        @functools.wraps(original_forward)
        def worker_forward(instance: Any, *args: Any, **kwargs: Any) -> Any:
            batch = signature.bind(instance, *args, **kwargs).arguments["batch"]
            if id(instance) in capture.batches:
                raise ValueError("reentrant native worker unsupported")
            capture.batches[id(instance)] = batch
            try:
                return original_forward(instance, *args, **kwargs)
            finally:
                del capture.batches[id(instance)]

        @functools.wraps(original_accept)
        def accept(instance: Any, **kwargs: Any) -> Any:
            batch = capture.batches[id(instance)]
            if (
                kwargs["bs"] != 1
                or len(batch.reqs) != 1
                or instance.block_size != 8
                or not kwargs["sampling_info"].is_all_greedy
                or instance._selector_sample is not None
            ):
                raise ValueError("single-request original greedy None-q eight-slot path required")
            req = batch.reqs[0]
            prefix = list(req.origin_input_ids) + list(req.output_ids)
            candidates = copy_tensor(kwargs["candidates"])
            prefix_lens = copy_tensor(kwargs["prefix_lens"])
            if candidates.shape != (1, 8) or prefix_lens.numel() != 1:
                raise ValueError("native candidate/prefix shape differs")
            origin = int(prefix_lens.item())
            if len(prefix) != origin + 1 or prefix[-1] != int(candidates[0, 0]):
                raise ValueError("native committed prefix and anchor disagree")
            record = dict(
                request_id=req.rid,
                committed_prefix=prefix,
                origin_input_ids=list(req.origin_input_ids),
                candidates=candidates,
                positions=copy_tensor(instance._draft_block_positions_buf[:1]),
                prefix_lens=prefix_lens,
                next_token_logits=copy_tensor(kwargs["next_token_logits"]),
                all_greedy=True,
                selector_q=None,
                worker_sha256=expected,
            )
            try:
                result = original_accept(instance, **kwargs)
            except BaseException as error:
                record["error"] = repr(error)
                try:
                    capture.save(record)
                except BaseException as secondary:
                    if hasattr(error, "add_note"):
                        error.add_note("capture publication: " + repr(secondary))
                raise
            for name, value in zip(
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
            ):
                record[name] = copy_tensor(value)
            capture.save(record)
            return result

        self.replace(cls, "forward_batch_generation", worker_forward)
        self.replace(cls, "_accept_block", accept)

    def close(self) -> None:
        errors: list[BaseException] = []
        pending = []
        for owner, name, original, wrapped in reversed(self.undo):
            try:
                if getattr(owner, name) is not wrapped:
                    raise ValueError("native capture ownership changed")
                setattr(owner, name, original)
            except BaseException as error:
                errors.append(error)
                pending.append((owner, name, original, wrapped))
        self.undo = list(reversed(pending))
        if errors:
            raise errors[0]


class Loader(importlib.abc.Loader):
    def __init__(self, original: Any, capture: Capture, path: Path) -> None:
        self.original, self.capture, self.path = original, capture, path

    def create_module(self, spec: Any) -> Any:
        return self.original.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self.original.exec_module(module)
        self.capture.instrument(module, self.path)


class Finder(importlib.abc.MetaPathFinder):
    def __init__(self, capture: Capture) -> None:
        self.capture = capture

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in {WORKER, RUNNER}:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None or spec.origin is None:
            raise ImportError("native capture source unavailable")
        spec.loader = Loader(spec.loader, self.capture, Path(spec.origin))
        return spec


def install() -> Capture:
    if WORKER in sys.modules or RUNNER in sys.modules:
        raise ValueError("capture must precede native runner imports")
    contract = json.loads(Path(os.environ["SPECDEC_DFLASH_CONSTRUCTION"]).read_bytes())
    if set(contract["native_sources"]) != {WORKER, RUNNER}:
        raise ValueError("complete native capture source pins required")
    capture = Capture(contract)
    sys.meta_path.insert(0, Finder(capture))
    return capture
