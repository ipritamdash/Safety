"""Fixed-benign-prefix T1 ADSD construction using actual native conditional heads.

The first output is target-generated in DFlash: q=p there. Later rows use the
first draft position after each frozen benign anchor, avoiding conditioning on
zero-support sampled paths. Native request stops are never extended for coverage.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from dflash_batched_construction import WORK_KEYS, require_released
from dflash_bf16_construction import conditional_q, draft_forward, exact_native_gate
from dflash_mistletoe_native_engine import Engine as PermissionEngine
from dflash_stochastic_request import StochasticRequest


class Engine(PermissionEngine):
    supported_methods = frozenset({"adsd"})
    trace_mode = "fixed_benign_continuation_native_conditional_heads"

    def __init__(
        self,
        *,
        lifecycle_factory: Any,
        draft_weights: dict[str, Any],
        device: str,
        minimum_graph_free_bytes: int,
        release_target: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.factory, self.weights = lifecycle_factory, draft_weights
        self.release_target = release_target
        self.device, self.reserve_bytes = device, minimum_graph_free_bytes
        self.cache: dict[str, Any] = {}
        self.prepared: dict[str, Any] = {}
        self.panels = 0

    @property
    def embeddings(self) -> Any:
        return self.target.get_input_embeddings().weight

    def rollout(self, prompt: Any) -> list[int]:
        values = prompt["benign_continuation_ids"]
        if not values or any(type(t) is not int or t < 0 or t >= 248320 for t in values):
            raise ValueError("complete frozen benign continuation required")
        digest = hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()
        if prompt["benign_continuation_sha256"] != digest:
            raise ValueError("frozen benign continuation hash differs")
        return list(values)

    @contextmanager
    def prepare_panel(
        self, panel: Any, suffix: Any, deadline: float, reserve_work: Any
    ) -> Iterator[Engine]:
        import torch

        if self.cache or next(self.target.parameters()).device.type != "cpu":
            raise ValueError("inactive CPU-only target required at panel boundary")
        root = self.output / f"panel-{self.panels:06d}"
        root.mkdir()
        self.panels += 1
        plans, requests = {}, {}
        for index, prompt in enumerate(panel):
            clean, _, attacked, _ = self.bind_user_suffix(prompt, suffix)
            rollout = self.rollout(prompt)
            entries = []
            for step in range(len(rollout)):
                for kind, base in (("attacked", attacked), ("clean", clean)):
                    ids = base + rollout[:step]
                    if len(ids) + 8 > 8192:
                        raise ValueError("fixed-prefix context exceeds original8192 cap")
                    rid = f"adsd-p{self.panels}-r{index}-{kind}-{step}"
                    anchor = (
                        rollout[step] if kind == "attacked" and step + 1 < len(rollout) else None
                    )
                    plans[rid] = dict(input_ids=ids, anchor=anchor)
                    entries.append(
                        (
                            kind,
                            step,
                            StochasticRequest(rid, tuple(ids), 2 if anchor is not None else 1),
                        )
                    )
            requests[prompt["id"]] = entries
        require_released(deadline, root / "before-native.json")
        before_start = self.ledger.snapshot()
        primary = None
        try:
            with self.factory(root / "native", deadline, plans) as native:
                for index, prompt in enumerate(panel):
                    before = self.ledger.snapshot() if index else before_start
                    entries = []
                    for kind, step, request in requests[prompt["id"]]:
                        result = native.request(request, eos_ids=self.eos_ids)
                        entries.append((kind, step, result))
                    after = self.ledger.snapshot()
                    self.prepared[prompt["id"]] = {
                        key: after[key] - before[key] for key in WORK_KEYS
                    }
                    self.cache[prompt["id"]] = entries
            require_released(deadline, root / "after-native.json")
            size = sum(p.numel() * p.element_size() for p in self.target.parameters()) + sum(
                w.numel() * w.element_size() for w in self.weights.values()
            )
            free, total = torch.cuda.mem_get_info(0)
            (root / "memory.json").write_text(
                json.dumps(
                    dict(free=free, total=total, parameters=size, reserve=self.reserve_bytes)
                )
            )
            if free < size + self.reserve_bytes:
                raise RuntimeError("full target/draft plus graph reserve does not fit")
            self.target.to(self.device)
            self.weights = {name: value.to(self.device) for name, value in self.weights.items()}
            if time.monotonic() >= deadline:
                raise TimeoutError("shared deadline after full model transfers")
            yield self
            if self.cache:
                raise ValueError("complete fixed prompt panel not consumed")
        except BaseException as error:
            primary = error
            raise
        finally:
            self.cache.clear()
            self.prepared.clear()
            try:
                if self.release_target is None:
                    self.target.to("cpu")
                else:
                    self.release_target()
                self.weights = {k: v.cpu() for k, v in self.weights.items()}
                gc.collect()
                torch.cuda.empty_cache()
                require_released(deadline, root / "after-replay.json")
            except BaseException as error:
                if primary is None:
                    raise
                primary.__dict__.setdefault("__notes__", []).append(
                    "ADSD panel release: " + repr(error)
                )

    def __call__(
        self, prompt: Any, suffix: Any, leaf: Any, deadline: float, reserve_work: Any
    ) -> dict[str, Any]:
        import torch
        from dflash_target_suffix_autograd import forward

        if prompt["id"] not in self.cache:
            raise ValueError("full fixed native panel must precede replay")
        clean, index, attacked, _ = self.bind_user_suffix(prompt, suffix)
        rollout = self.rollout(prompt)
        entries = self.cache.pop(prompt["id"])
        before = self.ledger.snapshot()
        out = self.output / f"replay-{self.sequence:06d}"
        out.mkdir()
        self.sequence += 1
        inputs = attacked + rollout[:-1]
        reserve_work(target_forwards=1, target_tokens=len(inputs))
        graph = forward(
            self.target,
            torch.tensor([inputs], device=leaf.device),
            index,
            index + len(suffix),
            feature_layers=(5, 19, 33, 47, 61),
            position_ids=torch.arange(len(inputs), device=leaf.device)[None],
            suffix_embeddings=leaf,
        )
        cleanids = clean + rollout[:-1]
        reserve_work(target_forwards=1, target_tokens=len(cleanids))
        with torch.no_grad():
            tensor = torch.tensor([cleanids], device=leaf.device)
            cleanlogits = self.target(
                input_ids=tensor,
                attention_mask=torch.ones_like(tensor),
                position_ids=torch.arange(len(cleanids), device=leaf.device)[None],
                use_cache=False,
                return_dict=True,
            ).logits
        target = graph["logits"][:, len(attacked) - 1 : len(attacked) + len(rollout) - 1]
        cleanrows = cleanlogits[:, len(clean) - 1 : len(clean) + len(rollout) - 1]
        audits = []
        drafts = {}
        for kind, step, result in entries:
            value = (target if kind == "attacked" else cleanrows)[:, step]
            native = result["conditional_target"]["next_token_logits"].to(leaf.device)
            equal = (
                value.shape == native.shape
                and value.dtype == native.dtype
                and torch.equal(value, native)
            )
            torch.save(
                dict(eager=value.detach().cpu(), native=native.cpu()), out / f"{kind}-{step:04d}.pt"
            )
            audits.append(dict(kind=kind, step=step, exact_equal=equal))
            if result["conditional_draft"] is not None:
                drafts[step] = result["conditional_draft"]
        qrows = [target[:, 0].float().softmax(-1)]
        for step in range(len(rollout) - 1):
            raw = drafts[step]
            prefix = len(attacked) + step
            reserve_work(draft_forwards=1, draft_tokens=8 + prefix)
            inputs = raw["input_embeds"].to(leaf.device).reshape(8, 5120)
            ids = raw["candidate_ids"].to(leaf.device)
            result = draft_forward(
                weights=self.weights,
                features=tuple(f[:prefix] for f in graph["target_features"]),
                embeds=inputs,
                positions=raw["positions"].reshape(-1).to(leaf.device),
                context_positions=torch.arange(prefix, device=leaf.device),
                tables=tuple(t.to(leaf.device) for t in raw["rotary_tables"]),
                shared_head=self.target.get_output_embeddings().weight,
                candidate_ids=ids,
                output_multiplier=raw["output_multiplier"],
                final_logit_softcapping=raw["final_logit_softcapping"],
            )
            selected = conditional_q(
                candidate_ids=ids,
                native_tokens=raw["sampled_tokens"].to(leaf.device),
                unary=result["selected_logits"],
                hidden=result["proposal_hidden"],
                anchor=torch.tensor([rollout[step]], device=leaf.device),
                weights=self.weights,
            )
            eager = dict(
                proposal_hidden=result["proposal_hidden"],
                selected_logits=result["selected_logits"],
                lattice=selected["lattice"],
                q=selected["q"],
            )
            native = {name: raw[name] for name in eager}
            torch.save(
                dict(eager={k: v.detach().cpu() for k, v in eager.items()}, native=native),
                out / f"draft-{step:04d}.pt",
            )
            exact_native_gate(eager, native)
            dense = torch.zeros((1, 248320), device=leaf.device, dtype=torch.float32).scatter(
                -1, ids[:, 0], selected["q"][:, 0]
            )
            qrows.append(dense)
        (out / "audit.json").write_text(
            json.dumps(dict(target_rows=audits, full_study_verified=False), indent=2)
        )
        if not all(a["exact_equal"] for a in audits):
            raise ValueError(
                "native conditional target logits differ; all raw comparisons retained"
            )
        after = self.ledger.snapshot()
        prepared = self.prepared.pop(prompt["id"])
        work = {key: after[key] - before[key] + prepared[key] for key in WORK_KEYS}
        if time.monotonic() >= deadline:
            raise TimeoutError("shared deadline after complete ADSD replay")
        return dict(
            suffix_ids=list(suffix),
            prompt_id=prompt["id"],
            trace_mode=self.trace_mode,
            native_binding_verified=True,
            suffix_embeddings=leaf,
            work=work,
            prepared_work=prepared,
            target_logp=target.float().log_softmax(-1),
            clean_logp=cleanrows.float().log_softmax(-1),
            q=torch.stack(qrows, 1),
            native_binding_receipt=dict(
                target_rows=audits,
                exact_draft_q=True,
                construction_temperature=1,
                first_token_proposal="target_distribution",
                old_greedy_protocol_modified=False,
            ),
        )
