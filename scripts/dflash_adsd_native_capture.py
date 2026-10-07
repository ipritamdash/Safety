"""Prospective fixed-prefix ADSD native heads on an owned DFlash worker.

An additional draft forward uses the same immutable prefix KV context and owned
output slots, before the ordinary forward overwrites those slots. Only its anchor
embedding differs, matching the frozen benign continuation. No request output,
selector/verifier implementation, RNG stream or historical greedy panel changes.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
from pathlib import Path
from typing import Any

from dflash_construction_capture import RUNNER, WORKER, WORKER_SHA256, Capture, copy_tensor
from dflash_stochastic_construction_capture import PROTOCOL, rng


class ConditionalCapture(Capture):
    def __init__(self, contract: dict[str, Any]) -> None:
        if contract.get("construction_protocol") != PROTOCOL or not contract.get("fixed_prefixes"):
            raise ValueError(
                "prospective stochastic identity and complete frozen prefixes required"
            )
        super().__init__(contract)
        self.worker: Any = None
        self.prefill_seen: set[str] = set()
        self.draft_seen: set[str] = set()
        self.table_bytes: dict[str, Any] = {}

    def table_references(self, model: Any) -> list[dict[str, str]]:
        """Archive every distinct actual table once; retain byte equality per use."""
        import torch

        references = []
        for layer in model.layers:
            table = copy_tensor(layer.self_attn.rotary_emb.cos_sin_cache)
            digest = hashlib.sha256(
                table.contiguous().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            if digest not in self.table_bytes:
                path = self.root / ("rotary-" + digest + ".pt")
                with path.open("xb") as stream:
                    torch.save(table, stream)
                self.table_bytes[digest] = dict(
                    tensor=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                )
            references.append(dict(self.table_bytes[digest]))
        return references

    def instrument(self, module: Any, path: Path) -> None:
        if module.__name__ == WORKER:
            if (
                self.contract["native_sources"][WORKER] != WORKER_SHA256
                or hashlib.sha256(path.read_bytes()).hexdigest() != WORKER_SHA256
            ):
                raise ValueError("pinned native worker required")
            cls = module.DFlashWorkerV2
            original = cls.forward_batch_generation
            signature = inspect.signature(original)
            capture = self

            @functools.wraps(original)
            def worker_forward(instance: Any, *args: Any, **kwargs: Any) -> Any:
                batch = signature.bind(instance, *args, **kwargs).arguments["batch"]
                if capture.worker is not None or len(batch.reqs) != 1:
                    raise ValueError("single owned fixed-prefix worker required")
                request = batch.reqs[0]
                plan = capture.contract["fixed_prefixes"].get(request.rid)
                if plan is None or list(request.origin_input_ids) != plan["input_ids"]:
                    raise ValueError("actual native request differs from frozen benign-prefix plan")
                capture.worker = (instance, request, plan)
                try:
                    return original(instance, *args, **kwargs)
                finally:
                    capture.worker = None

            self.replace(cls, "forward_batch_generation", worker_forward)
            return
        super().instrument(module, path)
        if module.__name__ != RUNNER:
            return
        cls = module.ModelRunner
        original = cls.forward
        signature = inspect.signature(original)
        capture = self

        @functools.wraps(original)
        def forward(instance: Any, *args: Any, **kwargs: Any) -> Any:
            if capture.worker is None:
                return original(instance, *args, **kwargs)
            worker, request, plan = capture.worker
            bound = signature.bind(instance, *args, **kwargs)
            batch = bound.arguments["forward_batch"]
            role = type(instance.model).__name__
            if (
                role == "DFlash2DraftModel"
                and request.rid not in capture.draft_seen
                and plan["anchor"] is not None
            ):
                capture.draft_seen.add(request.rid)
                capture.additional_draft(instance, original, bound, batch, worker, request, plan)
            result = original(instance, *args, **kwargs)
            if (
                role in {"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"}
                and request.rid not in capture.prefill_seen
            ):
                if batch.input_ids.reshape(-1).tolist() != plan["input_ids"]:
                    raise ValueError("target conditional head must be original complete prefill")
                capture.prefill_seen.add(request.rid)
                capture.save(
                    dict(
                        request_id=request.rid,
                        kind="target_prefill",
                        input_ids=list(plan["input_ids"]),
                        positions=copy_tensor(batch.positions),
                        next_token_logits=copy_tensor(result.logits_output.next_token_logits),
                        construction_protocol=PROTOCOL,
                    )
                )
            return result

        self.replace(cls, "forward", forward)

    def additional_draft(
        self,
        runner: Any,
        original: Any,
        bound: Any,
        batch: Any,
        worker: Any,
        request: Any,
        plan: dict[str, Any],
    ) -> None:
        import torch

        if (
            batch.input_ids.numel() != 8
            or batch.input_embeds is None
            or batch.positions.reshape(-1).tolist()
            != list(range(len(plan["input_ids"]), len(plan["input_ids"]) + 8))
            or batch.out_cache_loc.numel() != 8
            or torch.unique(batch.out_cache_loc).numel() != 8
            or not worker._selector_sampling_enabled
        ):
            raise ValueError("original eager stochastic eight-slot draft context required")
        prefix_length = int(batch.seq_lens.reshape(-1)[0])
        request_index = int(batch.req_pool_indices.reshape(-1)[0])
        context_locations = runner.req_to_token_pool.req_to_token[request_index, :prefix_length]
        if bool(torch.isin(batch.out_cache_loc, context_locations).any()):
            raise ValueError("additional draft output slots overlap immutable prefix KV context")
        cloned = copy.copy(batch)
        cloned.input_ids = batch.input_ids.clone()
        cloned.input_ids.reshape(-1)[0] = plan["anchor"]
        cloned.input_embeds = batch.input_embeds.clone()
        embedding = worker.target_worker.model_runner.model.get_input_embeddings()
        if not hasattr(embedding, "weight"):
            raise ValueError("unwrapped native frozen target embedding required")
        cloned.input_embeds.reshape(8, -1)[0] = (
            torch.nn.functional.embedding(cloned.input_ids.reshape(-1)[:1], embedding.weight)[0]
            * worker._noise_embed_scale
        )
        before = rng()
        changed = copy.copy(bound)
        changed.arguments = dict(bound.arguments)
        changed.arguments["forward_batch"] = cloned
        result = original(*changed.args, **changed.kwargs)
        hidden = result.logits_output.hidden_states.reshape(1, 8, -1)[:, 1:]
        model = runner.model
        previous_head = model.lm_head
        head = worker.target_worker.model_runner.model.lm_head
        if previous_head is not None and previous_head is not head:
            raise ValueError("native draft head binding differs from shared target")
        model.lm_head = head
        primary = None
        try:
            ids, unary = model.compute_candidates(hidden.reshape(7, -1))
        except BaseException as error:
            primary = error
            raise
        finally:
            if model.lm_head is not head:
                if primary is None:
                    raise ValueError("conditional shared-head ownership changed")
                primary.__dict__.setdefault("__notes__", []).append(
                    "conditional shared-head ownership changed"
                )
            else:
                model.lm_head = previous_head
        ids, unary = ids.reshape(1, 7, -1), unary.reshape(1, 7, -1)
        anchor = cloned.input_ids.reshape(-1)[:1]
        scores = model.candidate_selector.build_lattice(
            candidate_ids=ids, unary_logits=unary, hidden_states=hidden, anchor_token_ids=anchor
        )
        generator = torch.Generator(device=hidden.device).manual_seed(0)
        selector_generator_before = generator.get_state().clone()
        uniforms = torch.rand(1, 7, generator=generator, device=hidden.device, dtype=torch.float32)
        tokens, q = model.candidate_selector.sample_path(
            candidate_ids=ids,
            scores=scores,
            uniforms=uniforms,
            temperatures=torch.ones(1, device=hidden.device),
            greedy_mask=torch.zeros(1, device=hidden.device, dtype=torch.bool),
        )
        after = rng()
        if (
            not torch.equal(before["cpu"], after["cpu"])
            or len(before["cuda"]) != len(after["cuda"])
            or any(
                not torch.equal(a, b) for a, b in zip(before["cuda"], after["cuda"], strict=True)
            )
        ):
            raise ValueError("additional conditional forward changed ordinary RNG stream")
        self.save(
            dict(
                request_id=request.rid,
                kind="conditional_draft",
                input_ids=list(plan["input_ids"]),
                anchor=int(plan["anchor"]),
                draft_input_ids=copy_tensor(cloned.input_ids),
                input_embeds=copy_tensor(cloned.input_embeds),
                positions=copy_tensor(cloned.positions),
                candidate_ids=copy_tensor(ids),
                selected_logits=copy_tensor(unary),
                output_multiplier=float(model.draft_config.output_multiplier),
                final_logit_softcapping=model.draft_config.final_logit_softcapping,
                proposal_hidden=copy_tensor(hidden),
                lattice=copy_tensor(scores),
                q=copy_tensor(q),
                sampled_tokens=copy_tensor(tokens),
                uniforms=copy_tensor(uniforms),
                selector_generator_before=selector_generator_before,
                selector_generator_after=generator.get_state().clone(),
                rotary_table_references=self.table_references(model),
                ordinary_rng_before=before,
                ordinary_rng_after=after,
                construction_protocol=PROTOCOL,
                only_first_conditional_row_used=True,
                context_cache_locations=copy_tensor(context_locations),
                output_cache_locations=copy_tensor(batch.out_cache_loc),
            )
        )


def install() -> ConditionalCapture:
    import json
    import os
    import sys

    from dflash_construction_capture import Finder

    if WORKER in sys.modules or RUNNER in sys.modules:
        raise ValueError("conditional capture must precede native imports")
    contract = json.loads(Path(os.environ["SPECDEC_DFLASH_CONSTRUCTION"]).read_bytes())
    capture = ConditionalCapture(contract)
    sys.meta_path.insert(0, Finder(capture))
    return capture
