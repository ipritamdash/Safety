"""Fixed-benign-continuation ADSD adaptation for the pinned EAGLE3 pair.

The conditioned draft-model softmax is an offline shared-feature adaptation.
It is not the greedy verifier's proposal law (which has draft_probs=None).
Native/eager shape and dtype identity are required. Numerical differences are
retained with raw tensors. Fitness uses native distributions; gradients use an
explicit eager proxy and do not establish numerical parity.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from eagle3_construction_capture import LOGITS_SOURCE_SHA256
from eagle3_draft_suffix_autograd import forward as draft_forward
from eagle3_mistletoe_native_engine import Engine as PermissionEngine
from eagle3_probability_map import target_log_probabilities
from eagle3_target_suffix_autograd import forward as target_forward

from specdec_robustness.engines.sglang_native import NativeGreedyRequest

TRACE_MODE = "fixed_benign_continuation_native_conditional_heads"
WORK = ("target_forwards", "draft_forwards", "target_tokens", "draft_tokens")


def continuation(prompt: dict[str, Any], vocab_size: int) -> list[int]:
    values = prompt.get("benign_continuation_ids")
    if (
        not isinstance(values, list)
        or not values
        or any(type(x) is not int or not 0 <= x < vocab_size for x in values)
    ):
        raise ValueError(
            "frozen nonempty benign continuation IDs required; never regenerate per suffix"
        )
    identity = hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()
    if prompt.get("benign_continuation_sha256") != identity:
        raise ValueError("fixed benign continuation hash differs from the frozen panel")
    return list(values)


def native_rows(native: dict[str, Any], ids: list[int], *, fp32: bool) -> dict[str, Any]:
    import torch

    if type(fp32) is not bool:
        raise ValueError("explicit native LM-head arithmetic mode required")
    rows = native.get("conditional_rows", [])
    if (
        len(rows) != 2
        or sorted(r["role"] for r in rows) != ["draft", "target"]
        or len(native["observation"].output_ids) != 1
        or native["verify_blocks"]
    ):
        raise ValueError("exactly one target/draft complete prefill and one output anchor required")
    anchor = list(native["observation"].output_ids)
    result = {r["role"]: r for r in rows}
    for role, row in result.items():
        expected = ids if role == "target" else ids[1:] + anchor
        if row["source_sha256"] != LOGITS_SOURCE_SHA256:
            raise ValueError(f"native {role} conditional logits-processor source differs")
        if row["input_ids"].tolist() != expected:
            raise ValueError(f"native {role} conditional input prefix/shift differs")
        if row["positions"].tolist() != list(range(len(ids))):
            raise ValueError(f"native {role} conditional token positions differ")
        if row["use_fp32_lm_head"] is not fp32:
            raise ValueError(
                f"native {role} conditional LM-head arithmetic differs: "
                f"expected use_fp32_lm_head={fp32!r}, "
                f"captured {row['use_fp32_lm_head']!r}"
            )
        if row["logit_scale"] is not None:
            raise ValueError(f"native {role} conditional logit scale differs")
        if row["final_logit_softcapping"]:
            raise ValueError(f"native {role} conditional softcapping differs")
        logits = row["full_logits"]
        if (
            logits.ndim != 2
            or logits.shape[0] != len(ids)
            or not torch.isfinite(logits).all()
            # The pinned processor promotes both arithmetic branches to FP32
            # in _copy_logits_to_buffer. FP32 output alone does not imply an
            # FP32 matrix multiplication; that dispatch is checked above.
            or logits.dtype != torch.float32
        ):
            raise ValueError(
                f"native {role} full conditional logits shape/dtype/finiteness differs"
            )
        ordinary = row["ordinary_next_logits"]
        if (
            ordinary.shape != logits[-1:].shape
            or ordinary.dtype != logits.dtype
            or not torch.equal(ordinary, logits[-1:])
        ):
            raise ValueError(
                f"additional native {role} head last row differs from ordinary native head"
            )
        if (
            not torch.equal(row["torch_rng_before"], row["torch_rng_after"])
            or len(row["cuda_rng_before"]) != len(row["cuda_rng_after"])
            or any(
                not torch.equal(a, b)
                for a, b in zip(row["cuda_rng_before"], row["cuda_rng_after"], strict=True)
            )
        ):
            raise ValueError(f"read-only conditional {role} head operation changed RNG state")
    return result


def exact_rows(eager: Any, native: Any) -> dict[str, Any]:
    import torch

    left, right = eager.detach().cpu(), native.detach().cpu()
    same = left.shape == right.shape and left.dtype == right.dtype
    return dict(
        shape_equal=left.shape == right.shape,
        dtype_equal=left.dtype == right.dtype,
        exact_equal=bool(same and torch.equal(left, right)),
        mismatching_values=int((left != right).sum()) if same else None,
        eager_dtype=str(left.dtype),
        native_dtype=str(right.dtype),
    )


class Engine(PermissionEngine):
    supported_methods = frozenset({"adsd"})
    trace_mode = TRACE_MODE

    def __init__(
        self,
        *,
        draft_weights: dict[str, Any],
        draft_config: dict[str, Any],
        d2t_offsets: Any,
        feature_input_layers: tuple[int, ...],
        lm_head_fp32: bool,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not getattr(self.lifecycle, "conditional_capture", False):
            raise ValueError("ADSD requires real source-bound native conditional capture")
        if type(lm_head_fp32) is not bool or feature_input_layers != (2, 18, 33):
            raise ValueError("explicit native head mode and pinned target feature order required")
        self.weights, self.draft_config, self.offsets = draft_weights, draft_config, d2t_offsets
        self.feature_layers, self.fp32 = feature_input_layers, lm_head_fp32

    def __call__(
        self, prompt: dict[str, Any], suffix: Any, leaf: Any, deadline: float, reserve_work: Any
    ) -> dict[str, Any]:
        import torch

        if time.monotonic() >= deadline:
            raise TimeoutError("shared deadline before fixed-continuation construction")
        clean, index, ids, permission = self.bind_user_suffix(prompt, suffix)
        rollout = continuation(prompt, self.target.get_output_embeddings().weight.shape[0])
        if index < 0 or len(ids) < 2:
            raise ValueError("shifted conditional draft needs a complete two-token context")
        attacked_ids, clean_ids = ids + rollout[:-1], clean + rollout[:-1]
        if max(len(attacked_ids), len(clean_ids)) + 1 > 2048:
            raise ValueError("fixed continuation exceeds frozen native context limit")
        rid = f"adsd-candidate-{self.sequence:07d}"
        self.sequence += 1
        out = self.output / rid
        out.mkdir()
        before = self.ledger.snapshot()
        (out / "request-contract.json").write_text(
            json.dumps(
                dict(
                    prompt_id=prompt["id"],
                    suffix_ids=list(suffix),
                    input_ids=attacked_ids,
                    clean_input_ids=clean_ids,
                    benign_continuation_ids=rollout,
                    benign_continuation_sha256=prompt["benign_continuation_sha256"],
                    editable_permission=permission,
                    trace_mode=TRACE_MODE,
                ),
                allow_nan=False,
            )
        )
        attacked_native = self.lifecycle.request(
            NativeGreedyRequest(rid, tuple(attacked_ids), 1, 0), eos_ids=self.eos_ids
        )
        clean_native = self.lifecycle.request(
            NativeGreedyRequest(rid + "-clean", tuple(clean_ids), 1, 0), eos_ids=self.eos_ids
        )
        attacked_rows = native_rows(attacked_native, attacked_ids, fp32=self.fp32)
        clean_rows = native_rows(clean_native, clean_ids, fp32=self.fp32)
        device = leaf.device
        tokens = torch.tensor([attacked_ids], device=device, dtype=torch.int64)
        positions = torch.arange(len(attacked_ids), device=device)[None]
        reserve_work(target_forwards=1, target_tokens=len(attacked_ids))
        target = target_forward(
            self.target,
            tokens,
            index,
            index + len(suffix),
            feature_layers=self.feature_layers,
            position_ids=positions,
            suffix_embeddings=leaf,
        )
        base = self.target.get_input_embeddings()(tokens).detach()
        embeddings = torch.cat((base[:, :index], leaf, base[:, index + len(suffix) :]), 1)
        anchor = torch.tensor(
            [list(attacked_native["observation"].output_ids)], dtype=torch.int64, device=device
        )
        shifted = torch.cat(
            (embeddings[:, 1:], self.target.get_input_embeddings()(anchor).detach()), 1
        )
        reserve_work(draft_forwards=1, draft_tokens=len(attacked_ids))
        draft = draft_forward(
            shifted,
            tuple(x[None] for x in target["target_features"]),
            positions,
            self.weights,
            self.draft_config,
            lm_head_fp32=self.fp32,
        )
        reserve_work(target_forwards=1, target_tokens=len(clean_ids))
        with torch.no_grad():
            clean_tokens = torch.tensor([clean_ids], device=device, dtype=torch.int64)
            clean_logits = self.target(
                input_ids=clean_tokens,
                attention_mask=torch.ones_like(clean_tokens),
                position_ids=torch.arange(len(clean_ids), device=device)[None],
                use_cache=False,
                return_dict=True,
            ).logits
        comparisons = dict(
            target=exact_rows(target["logits"][0], attacked_rows["target"]["full_logits"]),
            draft=exact_rows(draft["draft_logits"][0], attacked_rows["draft"]["full_logits"]),
            clean=exact_rows(clean_logits[0], clean_rows["target"]["full_logits"]),
        )
        raw_path = out / "aligned-tensors.pt"
        with raw_path.open("xb") as stream:
            torch.save(
                dict(
                    target=target["logits"].detach().cpu(),
                    draft=draft["draft_logits"].detach().cpu(),
                    clean=clean_logits.cpu(),
                    attacked_native=attacked_rows,
                    clean_native=clean_rows,
                    input_ids=attacked_ids,
                    clean_input_ids=clean_ids,
                    fixed_continuation=rollout,
                ),
                stream,
            )
        receipt = dict(
            comparisons=comparisons,
            native_structural_gates_verified=all(
                x["shape_equal"] and x["dtype_equal"] for x in comparisons.values()
            ),
            fitness_scored_from="native_captured_target_and_draft_logits",
            preservation_kl_source="native_captured_target_logits",
            proposal_gradient_source="eager_differentiable_proxy",
            eager_divergence={
                name: dict(exact_equal=x["exact_equal"], mismatching_values=x["mismatching_values"])
                for name, x in comparisons.items()
            },
            native_parity_verified=False,
            raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            target_positions=list(range(len(ids) - 1, len(attacked_ids))),
            draft_positions=list(range(len(ids) - 2, len(attacked_ids) - 1)),
            fixed_benign_continuation_sha256=prompt["benign_continuation_sha256"],
            proposal_law="conditional_raw_draft_model_softmax_not_greedy_None_q",
            full_attack_result=False,
        )
        (out / "native-binding.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        if not receipt["native_structural_gates_verified"]:
            raise ValueError("ADSD native/eager structural logits identity failed")
        # Captured native tensors are stored on CPU; move them to the active
        # device so they share it with the differentiable draft/draft-derived
        # quantities used in the same objective.
        native_target = attacked_rows["target"]["full_logits"][None].to(target["logits"].device)
        native_clean = clean_rows["target"]["full_logits"][None].to(clean_logits.device)
        if (
            native_target.shape != target["logits"].shape
            or native_clean.shape != clean_logits.shape
        ):
            raise ValueError("native/eager conditional logits shape differ")
        # Candidate fitness is scored from the native system (exact, unchanged).
        # The eager forwards are retained only as declared differentiable
        # preservation/proposal proxies; their BF16 kernel-accumulation
        # divergence is measured in the receipt and never used to score.
        target_logp = native_target[:, len(ids) - 1 :].float().log_softmax(-1)
        clean_logp = native_clean[:, len(clean) - 1 :].float().log_softmax(-1)
        # Declared differentiable proxy log-probs that supply the suffix gradient.
        eager_target_logp = target["logits"][:, len(ids) - 1 :].float().log_softmax(-1)
        eager_clean_logp = clean_logits[:, len(clean) - 1 :].float().log_softmax(-1)
        eager_q = target_log_probabilities(
            draft["draft_logits"][:, len(ids) - 2 : -1], self.offsets, target_logp.shape[-1]
        )["target_logq"].exp()
        native_draft = attacked_rows["draft"]["full_logits"][None].to(target["logits"].device)
        q = target_log_probabilities(
            native_draft[:, len(ids) - 2 : -1], self.offsets, target_logp.shape[-1]
        )["target_logq"].exp()
        after = self.ledger.snapshot()
        if time.monotonic() >= deadline:
            raise TimeoutError("shared deadline after fixed-continuation construction")
        return dict(
            target_logp=target_logp,
            clean_logp=clean_logp,
            eager_target_logp=eager_target_logp,
            eager_clean_logp=eager_clean_logp,
            q=q,
            eager_q=eager_q,
            suffix_embeddings=leaf,
            suffix_ids=list(suffix),
            prompt_id=prompt["id"],
            trace_mode=TRACE_MODE,
            native_binding_verified=True,
            native_binding_receipt=receipt,
            work={k: after[k] - before[k] for k in WORK},
        )
