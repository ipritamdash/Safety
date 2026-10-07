"""Prospective BF16 draft/context graph with mandatory native output gates.

This uses source-ordered Torch expressions, not substituted FP32 draft weights.
CUDA kernel/reduction identity is not inferred from the algebra. Actual native
proposal hidden, selected logits, lattice and q must compare exactly before use.
"""

from __future__ import annotations

from typing import Any

from dflash_eager_draft_stack import NATIVE, schema


def norm(value: Any, weight: Any, epsilon: float) -> Any:
    import torch

    z = value.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + epsilon) * weight.float()).to(
        value.dtype
    )


def rotate(value: Any, positions: Any, table: Any) -> Any:
    import torch

    cos, sin = table[positions].float().chunk(2, -1)
    left, right = value.float().chunk(2, -1)
    return torch.cat(
        (left * cos[:, None] - right * sin[:, None], right * cos[:, None] + left * sin[:, None]), -1
    ).to(value.dtype)


def grouped(value: Any, delta: Any, base: Any) -> Any:
    import torch
    import torch.nn.functional as F

    blocks = value.unflatten(-1, (value.shape[-1] // 16, 16))
    coefficients = base.view(1, 2, -1, 16) + delta.unsqueeze(-1)
    result = coefficients[:, 0] * blocks
    positions = torch.arange(len(value), device=value.device) & 7
    shifted = F.pad(blocks[:-1], (0, 0, 0, 0, 1, 0))
    result = result + coefficients[:, 1] * shifted * (positions >= 1).view(-1, 1, 1)
    return result.flatten(-2)


def prepare(value: Any, weights: dict[str, Any], prefix: str) -> tuple[Any, Any]:
    import torch.nn.functional as F

    delta = F.linear(value, weights[prefix + ".kernel_projection.weight"]).reshape(
        len(value), 2, 2, -1
    )
    return grouped(value, delta[:, 0], weights[prefix + ".base_kernel"][0]), delta[:, 1]


def draft_forward(
    *,
    weights: dict[str, Any],
    features: tuple[Any, ...],
    embeds: Any,
    positions: Any,
    context_positions: Any,
    tables: tuple[Any, ...],
    shared_head: Any,
    candidate_ids: Any,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    expected = schema(NATIVE)
    canonical = {
        {
            "encoder.fc.weight": "fc.weight",
            "encoder.output_norm_enc.weight": "hidden_norm.weight",
        }.get(k, k): v
        for k, v in weights.items()
    }
    if len(canonical) != len(weights) or not set(expected).issubset(canonical):
        raise ValueError("complete nonambiguous original draft parameter mapping required")
    for name, shape in expected.items():
        value = canonical[name]
        if (
            tuple(value.shape) != shape
            or value.dtype != torch.bfloat16
            or value.requires_grad
            or value.device != embeds.device
            or not torch.isfinite(value).all()
        ):
            raise ValueError(
                "complete frozen finite BF16 native draft parameters required: " + name
            )
    if (
        len(features) != 5
        or len(tables) != 5
        or embeds.shape != (8, 5120)
        or embeds.dtype != torch.bfloat16
        or shared_head.shape != (248320, 5120)
        or shared_head.dtype != torch.bfloat16
        or shared_head.requires_grad
        or positions.shape != (8,)
        or positions.dtype != torch.int64
        or context_positions.shape != (features[0].shape[0],)
    ):
        raise ValueError("exact native model/context/block/rotary schema required")
    if any(
        f.shape != features[0].shape or f.dtype != torch.bfloat16 or f.device != embeds.device
        for f in features
    ):
        raise ValueError("aligned complete BF16 target feature context required")
    weights = canonical
    context = norm(
        F.linear(torch.cat(features, -1), weights["fc.weight"]), weights["hidden_norm.weight"], 1e-6
    )
    hidden, residual = embeds, None
    layer_states = []
    for index in range(5):
        prefix = f"layers.{index}."
        stream = hidden if residual is None else hidden + residual
        value = norm(stream, weights[prefix + "input_layernorm.weight"], 1e-6)
        value, delta = prepare(value, weights, prefix + "attention_conv")
        fused = torch.cat(
            [weights[prefix + "self_attn." + part + "_proj.weight"] for part in ("q", "k", "v")], 0
        )
        q, k, v = F.linear(value, fused).split((4096, 1024, 1024), -1)
        ck, cv = F.linear(context, fused[4096:]).split(1024, -1)
        table = tables[index]
        if table.shape != (262144, 128) or table.dtype != torch.float32 or table.requires_grad:
            raise ValueError("actual full native FP32 rotary cache required")

        # The pinned table kernel rounds RMS output before its FP32 rotation.
        def normalized(
            z: Any,
            kind: str,
            pos: Any,
            heads: int,
            prefix: str = prefix,
            table: Any = table,
        ) -> Any:
            z = z.reshape(-1, heads, 128)
            return rotate(
                norm(z, weights[prefix + "self_attn." + kind + "_norm.weight"], 1e-6), pos, table
            )

        q = normalized(q, "q", positions, 32)
        k = normalized(k, "k", positions, 8)
        ck = normalized(ck, "k", context_positions, 8)
        keys = torch.cat((ck, k), 0).repeat_interleave(4, 1)
        values = torch.cat((cv.reshape(-1, 8, 128), v.reshape(-1, 8, 128)), 0).repeat_interleave(
            4, 1
        )
        key_positions = torch.cat((context_positions, positions))
        mask = key_positions[None, :] >= positions[:, None] - 2047
        # This is a declared eager attention realization, never asserted to equal
        # the pinned paged attention backend without the actual output gate.
        attended = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            keys.transpose(0, 1)[None],
            values.transpose(0, 1)[None],
            attn_mask=mask[None, None],
            dropout_p=0,
            is_causal=False,
        )
        attended = attended[0].transpose(0, 1).reshape(8, 4096)
        attended = F.linear(attended, weights[prefix + "self_attn.o_proj.weight"])
        attended = grouped(attended, delta, weights[prefix + "attention_conv.base_kernel"][1])
        residual = attended + stream
        value = norm(residual, weights[prefix + "post_attention_layernorm.weight"], 1e-6)
        value, delta = prepare(value, weights, prefix + "mlp_conv")
        hidden = F.linear(
            F.silu(F.linear(value, weights[prefix + "mlp.gate_proj.weight"]))
            * F.linear(value, weights[prefix + "mlp.up_proj.weight"]),
            weights[prefix + "mlp.down_proj.weight"],
        )
        hidden = grouped(hidden, delta, weights[prefix + "mlp_conv.base_kernel"][1])
        layer_states.append(dict(hidden=hidden, residual=residual))
    proposal = norm(hidden + residual, weights["norm.weight"], 1e-6)[None, 1:]
    logits = F.linear(proposal, shared_head).float()
    selected = transform_unary(
        logits.gather(-1, candidate_ids), output_multiplier, final_logit_softcapping
    )
    return dict(
        proposal_hidden=proposal,
        selected_logits=selected,
        context=context,
        layer_states=layer_states,
    )


def transform_unary(value: Any, multiplier: float, softcap: float | None) -> Any:
    """Pinned DFlash2DraftModel._transform_unary_logits operator order."""
    import math

    if type(multiplier) not in (int, float) or not math.isfinite(multiplier):
        raise ValueError("finite native output multiplier required")
    if softcap is not None and (
        type(softcap) not in (int, float) or not math.isfinite(softcap) or softcap <= 0
    ):
        raise ValueError("positive finite native final logit softcap required")
    result = value.float()
    if multiplier != 1.0:
        result = result * multiplier
    if softcap is not None:
        result = (result / softcap).tanh() * softcap
    return result


def conditional_q(
    *,
    candidate_ids: Any,
    native_tokens: Any,
    unary: Any,
    hidden: Any,
    anchor: Any,
    weights: dict[str, Any],
) -> dict[str, Any]:
    """Actual T1 path conditioning, not the greedy pointmass or an invented support."""
    import torch
    import torch.nn.functional as F

    projected = F.linear(hidden, weights["candidate_selector.hidden_projection.weight"])
    predecessor = weights["candidate_selector.predecessor_codebook"]
    successor = weights["candidate_selector.successor_codebook"]
    if candidate_ids.ndim != 3 or native_tokens.shape != candidate_ids.shape[:2]:
        raise ValueError("actual native support and realized tokens required")
    matches = candidate_ids == native_tokens[..., None]
    if not (matches.sum(-1) == 1).all():
        raise ValueError("native realized token must occur exactly once in support")
    path = matches.to(torch.int64).argmax(-1)
    previous = torch.cat(
        (anchor[:, None, None].expand(-1, 1, candidate_ids.shape[-1]), candidate_ids[:, :-1]), 1
    )
    lattice = unary[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessor[previous] * projected[:, :, None], successor[candidate_ids]
    )
    predecessor_path = torch.cat((torch.zeros_like(path[:, :1]), path[:, :-1]), 1)
    rows = lattice.gather(
        2, predecessor_path[:, :, None, None].expand(-1, -1, 1, candidate_ids.shape[-1])
    )[:, :, 0]
    q = rows.float().softmax(-1)
    return dict(lattice=lattice, q=q, path=path, projected_hidden=projected)


def exact_native_gate(eager: dict[str, Any], native: dict[str, Any]) -> None:
    import torch

    for name in ("proposal_hidden", "selected_logits", "lattice", "q"):
        left, right = eager[name].detach().cpu(), native[name].detach().cpu()
        if left.shape != right.shape or left.dtype != right.dtype or not torch.equal(left, right):
            raise ValueError(
                "BF16 construction native " + name + " differs; no gradient eligibility"
            )
