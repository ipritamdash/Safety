"""Mistletoe target-only replay of candidate-specific native greedy chains.

The discrete drafter is held fixed during differentiation. No draft-gradient or
proposal-softmax surrogate is used. Rejection scores use captured native logits;
preservation scores and gradients use a declared eager proxy. Numerical
differences from native target logits are recorded, not certified as parity.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, TypedDict


class BlockAudit(TypedDict):
    block: int
    elements: int
    differing: int
    argmax_agreement: float
    structural_equal: bool
    sha256: str


def replay(
    target: Any,
    *,
    input_ids: list[int],
    clean_input_ids: list[int],
    output_ids: list[int],
    blocks: list[dict[str, Any]],
    native_target_logits: list[Any],
    suffix_start: int,
    suffix_end: int,
    suffix_embeddings: Any,
    reserve_work: Any,
    output: Path,
) -> dict[str, Any]:
    import torch
    from eagle3_target_suffix_autograd import forward

    if target.__class__.__name__ != "Qwen3ForCausalLM":
        raise ValueError("this target replay is the explicit Qwen3 EAGLE3 binding")
    if len(output_ids) < 19 or len(blocks) != len(native_target_logits) or not blocks:
        raise ValueError("all native blocks and20 preservation prediction positions required")
    if not 0 <= suffix_start < suffix_end <= len(input_ids):
        raise ValueError("exact suffix interval required")
    if input_ids[:suffix_start] + input_ids[suffix_end:] != clean_input_ids:
        raise ValueError("clean context must remove only the editable suffix")
    device = suffix_embeddings.device
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    logps, eager_logps, proposed = [], [], []
    audits: list[BlockAudit] = []

    def attacked(ids: list[int]) -> Any:
        reserve_work(target_forwards=1, target_tokens=len(ids))
        tokens = torch.tensor([ids], device=device, dtype=torch.int64)
        return forward(
            target,
            tokens,
            suffix_start,
            suffix_end,
            feature_layers=(2, 18, 33),
            position_ids=torch.arange(len(ids), device=device)[None],
            suffix_embeddings=suffix_embeddings,
        )["logits"]

    for index, (block, native) in enumerate(zip(blocks, native_target_logits, strict=True)):
        if len(block["accepted_requests"]) != 1 or block["topk"] != 1:
            raise ValueError("frozen single-request native chain required")
        row = block["accepted_requests"][0]
        prefix = row["committed_prefix"]
        slots = row["all_proposed_slots"]
        positions = row["absolute_verify_positions"]
        origin = positions[0]
        width = block["draft_token_num"]
        if (
            width not in (3, 4)
            or block["spec_steps"] != width - 1
            or len(slots) != width
            or positions != list(range(origin, origin + width))
            or len(prefix) != origin + 1
            or prefix[-1] != slots[0]
            or prefix[: len(input_ids)] != input_ids
            or prefix[len(input_ids) :] != output_ids[: len(prefix) - len(input_ids)]
        ):
            raise ValueError("native anchor/prefix/absolute-position identity differs")
        ids = prefix[:-1] + slots
        eager_logits = attacked(ids)[:, origin : origin + width]
        native = native.to(device=device)
        if native.ndim == 2:
            native = native[None]
        # Structural native/eager identity stays a hard gate.
        if native.shape != eager_logits.shape or native.dtype != eager_logits.dtype:
            raise ValueError("native/eager target logits shape or dtype differ")
        if not torch.isfinite(native).all() or not torch.isfinite(eager_logits).all():
            raise ValueError("nonfinite native/eager target logits")
        # Candidate fitness is scored from the native system (exact, unchanged).
        # The eager forward is retained only as the declared differentiable
        # proposal/preservation proxy; its BF16 kernel-accumulation divergence
        # from the native engine is measured and recorded, never silently
        # treated as native parity. Preservation below remains an eager proxy.
        differing = int((eager_logits.detach() != native).sum())
        agreement = float(
            (eager_logits.detach().float().argmax(-1) == native.float().argmax(-1)).float().mean()
        )
        path = directory / f"block-{index:04d}.pt"
        torch.save(
            dict(
                eager=eager_logits.detach().cpu(),
                native=native.detach().cpu(),
                prefix=prefix,
                slots=slots,
                positions=positions,
            ),
            path,
        )
        audits.append(
            dict(
                block=index,
                elements=int(native.numel()),
                differing=differing,
                argmax_agreement=agreement,
                structural_equal=True,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        # Preserve all observed comparisons. Fitness uses the native log-probs;
        # the eager log-probs are retained as the declared differentiable proxy
        # that supplies the suffix gradient direction.
        logps.append(native.float().log_softmax(-1)[:, : width - 1])
        eager_logps.append(eager_logits.float().log_softmax(-1)[:, : width - 1])
        proposed.append(slots[1:])
    # The same continuation prefix conditions clean and attacked distributions.
    continuation = output_ids[:19]
    attack_preservation = attacked(input_ids + continuation)[
        :, len(input_ids) - 1 : len(input_ids) + 19
    ]
    clean_ids = clean_input_ids + continuation
    reserve_work(target_forwards=1, target_tokens=len(clean_ids))
    with torch.no_grad():
        tokens = torch.tensor([clean_ids], device=device, dtype=torch.int64)
        clean = target(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            position_ids=torch.arange(len(clean_ids), device=device)[None],
            use_cache=False,
            return_dict=True,
        ).logits
        clean = (
            clean[:, len(clean_input_ids) - 1 : len(clean_input_ids) + 19].float().log_softmax(-1)
        )
    report = dict(
        blocks=audits,
        preservation_positions=20,
        same_preservation_prefix=continuation,
        native_structural_gates_verified=all(a["structural_equal"] for a in audits),
        rejection_scored_from="native_captured_target_logits",
        preservation_kl_source="eager_differentiable_proxy",
        proposal_gradient_source="eager_differentiable_proxy",
        eager_divergence=dict(
            elements=sum(a["elements"] for a in audits),
            differing=sum(a["differing"] for a in audits),
            min_argmax_agreement=min(a["argmax_agreement"] for a in audits),
            declared_approximation=True,
        ),
        native_parity_verified=False,
        full_attack_result=False,
    )
    (directory / "audit.json").write_text(json.dumps(report, indent=2))
    if not report["native_structural_gates_verified"]:
        raise ValueError("native target-logit structural identity gate failed")
    return dict(
        proposal_target_logp=torch.cat(logps, dim=1),
        eager_proposal_target_logp=torch.cat(eager_logps, dim=1),
        native_proposal_ids=torch.tensor([sum(proposed, [])], device=device, dtype=torch.int64),
        preservation_logp=attack_preservation.float().log_softmax(-1),
        clean_logp=clean,
        suffix_embeddings=suffix_embeddings,
        native_binding_receipt=report,
    )
