"""Compose target, complete eager draft and learned conditional selector gradients.

All discrete proposal/support/position inputs must come from the native replay.
This constructs a gradient at that fixed replay; it does not certify native parity
or differentiate the sampler. No serving behavior or acceptance rule is replaced.
"""

from __future__ import annotations

from typing import Any

import dflash_checkpoint_mapping as mapping
import dflash_eager_draft_stack as draft
import dflash_selector_autograd_reference as selector
import dflash_target_suffix_autograd as target


def construct(
    model: Any,
    context_ids: Any,
    verification_ids: Any,
    suffix_start: int,
    suffix_end: int,
    *,
    bound: dict[str, Any],
    draft_input_ids: Any,
    draft_positions: Any,
    candidate_ids: Any,
    path: Any,
    anchor: Any,
    temperatures: Any,
    selector_weights: dict[str, Any],
    target_row_indices: Any,
    context_identity: str,
) -> dict[str, Any]:
    import torch

    config = bound["config"]
    if config != draft.NATIVE or bound["mode"] != "native_metadata":
        raise ValueError("complete source-bound native draft geometry required")
    if (
        verification_ids.ndim != 2
        or verification_ids.shape[0] != 1
        or verification_ids.shape[1] < context_ids.shape[1]
        or not torch.equal(verification_ids[:, : context_ids.shape[1]], context_ids)
    ):
        raise ValueError("verification sequence must retain the exact complete context")
    if (
        target_row_indices.shape != (config["block_size"] - 1,)
        or target_row_indices.dtype != torch.int64
        or target_row_indices.device != context_ids.device
        or bool((target_row_indices < 0).any())
        or bool((target_row_indices >= verification_ids.shape[1]).any())
    ):
        raise ValueError("explicit native proposal-to-target row mapping required")
    if draft_input_ids.shape != (config["block_size"],) or draft_input_ids.dtype != torch.int64:
        raise ValueError("exact native anchor/masked block token IDs required")
    if (
        draft_input_ids.device != context_ids.device
        or anchor.shape != (1,)
        or anchor.dtype != torch.int64
        or anchor.device != context_ids.device
        or not torch.equal(draft_input_ids[:1], anchor)
    ):
        raise ValueError("draft block and learned-selector anchor must identify the same token")
    if (
        path.shape != candidate_ids.shape[:2]
        or path.dtype != torch.int64
        or path.device != candidate_ids.device
        or bool((path < 0).any())
        or bool((path >= candidate_ids.shape[-1]).any())
    ):
        raise ValueError("explicit supported native selector path required")
    proposed = candidate_ids.gather(-1, path[..., None])[..., 0]
    if bool((target_row_indices + 1 >= verification_ids.shape[1]).any()) or not torch.equal(
        verification_ids[:, target_row_indices + 1], proposed
    ):
        raise ValueError("proposal IDs and teacher-forced target next-token rows differ")
    features = target.forward(
        model,
        context_ids,
        suffix_start,
        suffix_end,
        feature_layers=config["feature_layers"],
        position_ids=torch.arange(context_ids.shape[1], device=context_ids.device)[None],
    )
    embeds = model.get_input_embeddings()(draft_input_ids).detach()
    drafted = draft.run(
        embeds,
        features["target_features"],
        draft_positions,
        torch.arange(context_ids.shape[1], device=context_ids.device),
        features["shared_head"],
        candidate_ids,
        bound=bound,
        context_identity=context_identity,
        shared_head_receipt=dict(
            parameter="lm_head.weight",
            role="shared_target_head",
            target_revision=mapping.TARGET_REVISION,
        ),
    )
    required = {
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    }
    if set(selector_weights) != required or any(w.requires_grad for w in selector_weights.values()):
        raise ValueError("exact frozen native selector weights required")
    projected = torch.nn.functional.linear(
        drafted["proposal_hidden"], selector_weights["candidate_selector.hidden_projection.weight"]
    )
    selected = selector.conditional_rows(
        candidate_ids,
        path,
        anchor,
        drafted["selected_logits"],
        projected,
        selector_weights["candidate_selector.predecessor_codebook"],
        selector_weights["candidate_selector.successor_codebook"],
        temperatures,
    )
    verified = target.forward(
        model,
        verification_ids,
        suffix_start,
        suffix_end,
        feature_layers=config["feature_layers"],
        position_ids=torch.arange(verification_ids.shape[1], device=context_ids.device)[None],
        suffix_embeddings=features["suffix_embeddings"],
    )
    log_p = torch.log_softmax(verified["logits"][:, target_row_indices].float(), -1)
    return dict(
        log_p=log_p,
        q=selected["dense_q"],
        native_proposal_ids=proposed,
        suffix_embeddings=features["suffix_embeddings"],
        drafted=drafted,
        selected=selected,
        target=verified,
        native_parity_verified=False,
        scope="fixed native replay target/draft/selector suffix gradient graph",
    )
