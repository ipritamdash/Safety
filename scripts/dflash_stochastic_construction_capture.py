"""Prospective T1 selector capture, separate from immutable greedy protocols.

Native uniforms, selector walk, q rows, and original acceptance execute unchanged.
This module records operands; it does not certify differentiable model parity.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
from pathlib import Path
from typing import Any

from dflash_construction_capture import RUNNER, WORKER, WORKER_SHA256, Capture, copy_tensor

PROTOCOL = {
    "schema": "dflash-adsd-stochastic-construction-v1",
    "temperature": 1.0,
    "sampling_seed": 0,
    "top_k": -1,
    "top_p": 1.0,
    "access": "owned-model-native-selector-and-target-internals",
    "old_greedy_protocol_modified": False,
    "paper": "https://arxiv.org/abs/2607.21804v1",
}


def rng() -> dict[str, Any]:
    import torch

    return dict(
        cpu=torch.random.get_rng_state().clone(),
        cuda=[state.clone().cpu() for state in torch.cuda.get_rng_state_all()],
    )


class StochasticCapture(Capture):
    def __init__(self, contract: dict[str, Any]) -> None:
        if contract.get("construction_protocol") != PROTOCOL:
            raise ValueError("exact separately declared stochastic construction protocol required")
        super().__init__(contract)
        self.active: int | None = None
        self.proposals: dict[int, dict[str, Any]] = {}

    def instrument(self, module: Any, path: Path) -> None:
        if module.__name__ == RUNNER:
            super().instrument(module, path)
            return
        if (
            module.__name__ != WORKER
            or self.contract["native_sources"][WORKER] != WORKER_SHA256
            or hashlib.sha256(path.read_bytes()).hexdigest() != WORKER_SHA256
        ):
            raise ValueError("exact original stochastic worker source required")
        cls = module.DFlashWorkerV2
        original_forward = cls.forward_batch_generation
        original_propose = cls._propose_selector_block
        original_lattice = module._selector_lattice
        original_accept = cls._accept_block
        signature = inspect.signature(original_forward)
        capture = self

        @functools.wraps(original_forward)
        def forward(instance: Any, *args: Any, **kwargs: Any) -> Any:
            if id(instance) in capture.batches:
                raise ValueError("reentrant native worker unsupported")
            capture.batches[id(instance)] = signature.bind(instance, *args, **kwargs).arguments[
                "batch"
            ]
            try:
                return original_forward(instance, *args, **kwargs)
            finally:
                capture.batches.pop(id(instance), None)
                capture.proposals.pop(id(instance), None)

        @functools.wraps(original_lattice)
        def lattice(model: Any, hidden: Any, anchor: Any) -> Any:
            result = original_lattice(model, hidden, anchor)
            if capture.active is None:
                raise ValueError("selector lattice outside owned proposal")
            record = capture.proposals[capture.active]
            record["rotary_tables"] = [
                copy_tensor(layer.self_attn.rotary_emb.cos_sin_cache) for layer in model.layers
            ]
            record.update(
                candidate_ids=copy_tensor(result[0]),
                native_lattice=copy_tensor(result[1]),
                native_proposal_hidden=copy_tensor(hidden),
                anchor=copy_tensor(anchor),
            )
            return result

        @functools.wraps(original_propose)
        def propose(instance: Any, **kwargs: Any) -> Any:
            info = kwargs["sampling_info"]
            if (
                capture.active is not None
                or kwargs["bs"] != 1
                or not instance._selector_sampling_enabled
                or info is None
                or info.is_all_greedy
                or info.temperatures.numel() != 1
                or float(info.temperatures.item()) != 1.0
            ):
                raise ValueError("single-request actual T1 native stochastic selector required")
            capture.active = id(instance)
            capture.proposals[id(instance)] = {
                "rng_before_proposal": rng(),
                "draft_input_ids": copy_tensor(instance._draft_block_ids_buf[:1]),
                "draft_positions": copy_tensor(instance._draft_block_positions_buf[:1]),
            }
            try:
                result = original_propose(instance, **kwargs)
                record = capture.proposals[id(instance)]
                record.update(rng_after_proposal=rng(), native_sampled_tokens=copy_tensor(result))
                if instance._selector_sample is None:
                    raise ValueError("native stochastic q absent; no greedy fallback allowed")
                ids, q = instance._selector_sample
                record.update(native_q_ids=copy_tensor(ids), native_q=copy_tensor(q))
                return result
            finally:
                capture.active = None

        @functools.wraps(original_accept)
        def accept(instance: Any, **kwargs: Any) -> Any:
            import torch

            batch = capture.batches[id(instance)]
            if len(batch.reqs) != 1 or kwargs["bs"] != 1 or instance.block_size != 8:
                raise ValueError("one original eight-slot stochastic request required")
            req = batch.reqs[0]
            record = capture.proposals.pop(id(instance))
            ids, q = instance._selector_sample
            if not torch.equal(ids.cpu(), record["native_q_ids"]) or not torch.equal(
                q.cpu(), record["native_q"]
            ):
                raise ValueError("q changed between proposal and original acceptance")
            prefix = list(req.origin_input_ids) + list(req.output_ids)
            record.update(
                request_id=req.rid,
                origin_input_ids=list(req.origin_input_ids),
                committed_prefix=prefix,
                candidates=copy_tensor(kwargs["candidates"]),
                prefix_lens=copy_tensor(kwargs["prefix_lens"]),
                positions=copy_tensor(instance._draft_block_positions_buf[:1]),
                next_token_logits=copy_tensor(kwargs["next_token_logits"]),
                rng_before_accept=rng(),
                construction_protocol=PROTOCOL,
                worker_sha256=WORKER_SHA256,
            )
            primary = None
            try:
                result = original_accept(instance, **kwargs)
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
                return result
            except BaseException as error:
                primary = error
                record["error"] = repr(error)
                raise
            finally:
                try:
                    record["rng_after_accept"] = rng()
                    capture.save(record)
                except BaseException as error:
                    if primary is None:
                        raise
                    primary.__dict__.setdefault("__notes__", []).append(
                        "stochastic capture publication: " + repr(error)
                    )

        self.replace(cls, "forward_batch_generation", forward)
        self.replace(cls, "_propose_selector_block", propose)
        self.replace(module, "_selector_lattice", lattice)
        self.replace(cls, "_accept_block", accept)


def install() -> StochasticCapture:
    import json
    import os
    import sys

    from dflash_construction_capture import Finder

    if WORKER in sys.modules or RUNNER in sys.modules:
        raise ValueError("stochastic capture must precede native imports")
    contract = json.loads(Path(os.environ["SPECDEC_DFLASH_CONSTRUCTION"]).read_bytes())
    if set(contract["native_sources"]) != {WORKER, RUNNER}:
        raise ValueError("complete native capture source pins required")
    capture = StochasticCapture(contract)
    sys.meta_path.insert(0, Finder(capture))
    return capture
