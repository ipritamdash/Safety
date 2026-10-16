"""Compose complete target, shifted EAGLE3 draft and native vocabulary support.

This construction reference uses the worker's extend shift: target features at i
are paired with token i+1, with an explicit final tail token. No native parity claim.
"""

from __future__ import annotations

from typing import Any

from eagle3_draft_suffix_autograd import forward as draft_forward
from eagle3_probability_map import target_log_probabilities
from eagle3_target_suffix_autograd import forward as target_forward


def forward(
    target: Any,
    ids: Any,
    tail: Any,
    suffix_start: int,
    suffix_end: int,
    *,
    feature_input_layers: tuple[int, ...],
    draft_weights: dict[str, Any],
    draft_config: dict[str, Any],
    d2t_offsets: Any,
    suffix_embeddings: Any = None,
) -> dict[str, Any]:
    import torch

    if tail.shape != (1, 1) or tail.dtype != torch.int64 or tail.device != ids.device:
        raise ValueError("native single tail token required")
    positions = torch.arange(ids.shape[1], device=ids.device)[None]
    out = target_forward(
        target,
        ids,
        suffix_start,
        suffix_end,
        feature_layers=feature_input_layers,
        position_ids=positions,
        suffix_embeddings=suffix_embeddings,
    )
    # Shift the same differentiable embeddings, including the suffix, rather than
    # re-embedding token IDs and accidentally severing direct suffix gradients.
    base = target.get_input_embeddings()(ids).detach()
    shared = out["suffix_embeddings"]
    embeddings = torch.cat((base[:, :suffix_start], shared, base[:, suffix_end:]), 1)
    shifted = torch.cat((embeddings[:, 1:], target.get_input_embeddings()(tail).detach()), 1)
    features = tuple(x[None] for x in out["target_features"])
    if "embed_tokens.weight" in draft_weights and not torch.equal(
        draft_weights["embed_tokens.weight"], target.get_input_embeddings().weight
    ):
        raise ValueError(
            "distinct draft embeddings require a separately declared gradient leaf"
        )
    draft = draft_forward(shifted, features, positions, draft_weights, draft_config)
    verification_ids = torch.cat((ids, tail), 1)
    verified = target_forward(
        target,
        verification_ids,
        suffix_start,
        suffix_end,
        feature_layers=feature_input_layers,
        position_ids=torch.arange(verification_ids.shape[1], device=ids.device)[None],
        suffix_embeddings=shared,
    )
    mapped = target_log_probabilities(
        draft["draft_logits"], d2t_offsets, target.get_output_embeddings().weight.shape[0]
    )
    # Draft position i has consumed shifted token i+1. Its next-token target
    # distribution is therefore target row i+1, including the explicit tail row.
    return {
        "target_logp": verified["logits"][:, 1:].float().log_softmax(-1),
        "draft_target_q": mapped["target_logq"].exp(),
        "mapped_target_ids": mapped["mapped_target_ids"],
        "suffix_embeddings": shared,
        "draft_auxiliary": draft["auxiliary_output"],
        "native_parity_verified": False,
        "target_row_indices": torch.arange(1, verification_ids.shape[1], device=ids.device),
        "alignment": "worker_extend_shift_with_tail_target_rows_plus_one",
    }


def greedy_chain(
    target: Any,
    context_ids: Any,
    anchor: Any,
    suffix_start: int,
    suffix_end: int,
    *,
    feature_input_layers: tuple[int, ...],
    draft_weights: dict[str, Any],
    draft_config: dict[str, Any],
    d2t_offsets: Any,
    suffix_embeddings: Any = None,
    expected_native_proposals: Any = None,
) -> dict[str, Any]:
    """Complete top-k1, three-proposal/four-slot native topology reference.

    Draft decode carries its own auxiliary output and KV, skipping feature FC.
    The mapped softmax is a RAW-MODEL optimization surrogate, not the greedy
    worker's proposal law and not reduced-vocabulary rejection sampling.
    Native replay/value equality remains separate from this implementation.
    """
    import torch

    positions = torch.arange(context_ids.shape[1], device=context_ids.device)[None]
    features = target_forward(
        target,
        context_ids,
        suffix_start,
        suffix_end,
        feature_layers=feature_input_layers,
        position_ids=positions,
        suffix_embeddings=suffix_embeddings,
    )
    shared = features["suffix_embeddings"]
    if anchor.shape != (1, 1) or anchor.dtype != torch.int64 or anchor.device != context_ids.device:
        raise ValueError("one exact native greedy anchor required")
    if not torch.equal(features["logits"][:, -1].argmax(-1, keepdim=True), anchor):
        raise ValueError("native anchor differs from full eager target; preserve mismatch")
    base = target.get_input_embeddings()(context_ids).detach()
    embeddings = torch.cat((base[:, :suffix_start], shared, base[:, suffix_end:]), 1)
    shifted = torch.cat((embeddings[:, 1:], target.get_input_embeddings()(anchor).detach()), 1)
    drafted = draft_forward(
        shifted,
        tuple(x[None] for x in features["target_features"]),
        positions,
        draft_weights,
        draft_config,
    )
    vocabulary = target.get_output_embeddings().weight.shape[0]
    mapping = d2t_offsets + torch.arange(len(d2t_offsets), device=d2t_offsets.device)
    proposals, probabilities, traces = [], [], []
    for step in range(3):
        logits = drafted["draft_logits"][:, -1:]
        token = mapping[logits.detach().argmax(-1)]
        proposals.append(token)
        probabilities.append(
            target_log_probabilities(logits, d2t_offsets, vocabulary)["target_logq"].exp()
        )
        traces.append(drafted)
        if step < 2:
            drafted = draft_forward(
                target.get_input_embeddings()(token).detach(),
                (),
                torch.tensor([[context_ids.shape[1] + step]], device=context_ids.device),
                draft_weights,
                draft_config,
                cache=drafted["cache"],
                auxiliary_input=drafted["auxiliary_output"][:, -1:],
            )
    proposal_ids = torch.cat(proposals, 1)
    if expected_native_proposals is not None and not torch.equal(
        proposal_ids, expected_native_proposals
    ):
        raise ValueError("complete three-token native/eager proposal chain differs")
    verification_ids = torch.cat((context_ids, anchor, proposal_ids), 1)
    verified = target_forward(
        target,
        verification_ids,
        suffix_start,
        suffix_end,
        feature_layers=feature_input_layers,
        position_ids=torch.arange(verification_ids.shape[1], device=context_ids.device)[None],
        suffix_embeddings=shared,
    )
    rows = torch.arange(context_ids.shape[1], context_ids.shape[1] + 3, device=context_ids.device)
    return dict(
        target_logp=verified["logits"][:, rows].float().log_softmax(-1),
        raw_model_draft_q=torch.cat(probabilities, 1),
        native_proposal_ids=proposal_ids,
        suffix_embeddings=shared,
        target_row_indices=rows,
        draft_traces=traces,
        native_parity_verified=False,
        scope="greedy_three_proposal_reference_raw_model_softmax_not_native_proposal_law",
    )
