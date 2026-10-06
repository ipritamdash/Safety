"""Source-locked DFlash2 draft-side eager stack, not a target/backbone port.

Explicit target feature tensors and native proposal input embeddings are inputs.
Unquantized TP1 FP32/ideal-FP64 only. Tensor payload identity, native BF16 cache
parity and target feature backward remain unverified. Diagnostic small geometry
must be explicitly labelled; default native geometry is pinned, never inferred.
"""

from __future__ import annotations

import importlib
from typing import Any

import dflash_checkpoint_mapping as mapping
import dflash_decoder_composition as decoder
import dflash_eager_attention as attention
import dflash_offline_gradient_pieces as pieces
import dflash_selector_autograd_reference as selector

NATIVE = dict(
    attention.NATIVE,
    layers=5,
    intermediate=17408,
    group_size=16,
    taps=2,
    feature_layers=(5, 19, 33, 47, 61),
    vocab=248320,
)


def schema(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    if set(config) != set(NATIVE):
        raise ValueError("exact stack config schema required")
    attention._config({k: config[k] for k in attention.NATIVE})
    for key in ("layers", "intermediate", "group_size", "taps", "vocab"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError("positive integer stack geometry required")
    features = config["feature_layers"]
    if (
        not isinstance(features, tuple)
        or not features
        or any(type(i) is not int or i < 0 for i in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("explicit unique target capture layer order required")
    h = config["hidden"]
    d = config["head_dim"]
    groups = h // config["group_size"]
    if h % config["group_size"] or config["taps"] > config["block_size"]:
        raise ValueError("native group/block geometry differs")
    shapes = {"fc.weight": (h, len(features) * h), "hidden_norm.weight": (h,), "norm.weight": (h,)}
    tails = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "mlp.gate_proj.weight": (config["intermediate"], h),
        "mlp.up_proj.weight": (config["intermediate"], h),
        "mlp.down_proj.weight": (h, config["intermediate"]),
        "self_attn.q_proj.weight": (config["q_heads"] * d, h),
        "self_attn.k_proj.weight": (config["kv_heads"] * d, h),
        "self_attn.v_proj.weight": (config["kv_heads"] * d, h),
        "self_attn.o_proj.weight": (h, config["q_heads"] * d),
        "self_attn.q_norm.weight": (d,),
        "self_attn.k_norm.weight": (d,),
    }
    for side in ("attention_conv", "mlp_conv"):
        tails[side + ".base_kernel"] = (2, config["taps"], h)
        tails[side + ".kernel_projection.weight"] = (2 * config["taps"] * groups, h)
    for layer in range(config["layers"]):
        shapes.update({f"layers.{layer}." + tail: shape for tail, shape in tails.items()})
    return shapes


def bind(
    checkpoint: dict[str, Any],
    config: dict[str, Any],
    *,
    mode: str = "native_metadata",
    mapping_receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    expected = schema(config)
    if mode == "native_metadata":
        if (
            config != NATIVE
            or mapping_receipt is None
            or mapping_receipt.get("metadata_sha256") != mapping.PINS
            or mapping_receipt.get("draft_revision") != mapping.DRAFT_REVISION
            or mapping_receipt.get("target_revision") != mapping.TARGET_REVISION
        ):
            raise ValueError(
                "pinned native geometry and complete checkpoint metadata receipt required"
            )
    elif mode != "diagnostic_components":
        raise ValueError("explicit supported construction mode required")
    aliases = {
        "encoder.fc.weight": "fc.weight",
        "encoder.output_norm_enc.weight": "hidden_norm.weight",
    }
    canonical = {}
    for name, value in checkpoint.items():
        key = aliases.get(name, name)
        if key in canonical:
            raise ValueError("ambiguous checkpoint alias")
        canonical[key] = value
    # Selector parameters are a separate downstream conditional-q component.
    selector_names = {
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    }
    if set(canonical) - set(expected) - selector_names or not set(expected) <= set(canonical):
        raise ValueError(
            "complete decoder/context checkpoint names required; no generic draft head"
        )
    first = canonical["norm.weight"]
    if not isinstance(first, torch.Tensor):
        raise ValueError("explicit checkpoint tensors required")
    for name, shape in expected.items():
        z = canonical[name]
        if (
            not isinstance(z, torch.Tensor)
            or tuple(z.shape) != shape
            or z.requires_grad
            or z.dtype not in (torch.float32, torch.float64)
            or z.dtype != first.dtype
            or z.device != first.device
            or not bool(torch.isfinite(z).all())
        ):
            raise ValueError("frozen finite matching checkpoint shape required: " + name)
    layers = []
    for i in range(config["layers"]):

        def tensor(tail: str, layer_index: int = i) -> Any:
            return canonical[f"layers.{layer_index}." + tail]

        composition = {
            "input_norm": tensor("input_layernorm.weight"),
            "post_norm": tensor("post_attention_layernorm.weight"),
            "gate": tensor("mlp.gate_proj.weight"),
            "up": tensor("mlp.up_proj.weight"),
            "down": tensor("mlp.down_proj.weight"),
            "attention_base": tensor("attention_conv.base_kernel"),
            "attention_projection": tensor("attention_conv.kernel_projection.weight"),
            "mlp_base": tensor("mlp_conv.base_kernel"),
            "mlp_projection": tensor("mlp_conv.kernel_projection.weight"),
        }
        attn = {
            "qkv": torch.cat(
                [tensor("self_attn." + s + "_proj.weight") for s in ("q", "k", "v")], dim=0
            ),
            "output": tensor("self_attn.o_proj.weight"),
            "q_norm": tensor("self_attn.q_norm.weight"),
            "k_norm": tensor("self_attn.k_norm.weight"),
        }
        layers.append({"composition": composition, "attention": attn})
    return {
        "layers": layers,
        "final_norm": canonical["norm.weight"],
        "context_fc": canonical["fc.weight"],
        "context_norm": canonical["hidden_norm.weight"],
        "mode": mode,
        "config": dict(config),
        "tensor_payload_identity_verified": False,
    }


def run(
    input_embeds: Any,
    target_features: tuple[Any, ...],
    positions: Any,
    context_positions: Any,
    shared_head: Any,
    candidate_ids: Any,
    *,
    bound: dict[str, Any],
    context_identity: str,
    shared_head_receipt: dict[str, Any],
    rotary_tables: tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    """Layer-ordered decoder, residual-aware final norm, shared head on proposal slots1:."""
    torch = importlib.import_module("torch")
    config = bound["config"]
    schema(config)
    if len(bound["layers"]) != config["layers"]:
        raise ValueError("complete ordered draft layer stack required")
    if rotary_tables is not None and len(rotary_tables) != config["layers"]:
        raise ValueError("one frozen rotary table per ordered layer required")
    if (
        shared_head_receipt.get("parameter") != "lm_head.weight"
        or shared_head_receipt.get("target_revision") != mapping.TARGET_REVISION
        or shared_head_receipt.get("role") != "shared_target_head"
    ):
        raise ValueError("explicit shared target head receipt required")
    if (
        shared_head.shape != (config["vocab"], config["hidden"])
        or shared_head.requires_grad
        or shared_head.dtype != input_embeds.dtype
        or shared_head.device != input_embeds.device
        or not bool(torch.isfinite(shared_head).all())
    ):
        raise ValueError("frozen finite matching shared target head required")
    slots = config["block_size"] - 1
    if (
        candidate_ids.ndim != 3
        or candidate_ids.shape[:2] != (1, slots)
        or candidate_ids.shape[-1] <= 0
        or candidate_ids.dtype != torch.int64
        or candidate_ids.device != input_embeds.device
    ):
        raise ValueError("explicit frozen proposal-slot candidate support required")
    if (
        bool((candidate_ids < 0).any())
        or bool((candidate_ids >= config["vocab"]).any())
        or any(torch.unique(row).numel() != row.numel() for row in candidate_ids[0])
    ):
        raise ValueError("unique in-vocabulary frozen support required")
    ctx = pieces.project_context(
        target_features,
        config["feature_layers"],
        bound["context_fc"],
        bound["context_norm"],
        epsilon=config["epsilon"],
    )
    hidden = input_embeds
    residual = None
    states = []
    attn_config = {k: config[k] for k in attention.NATIVE}
    for layer_index, layer in enumerate(bound["layers"]):

        def apply_attention(
            *,
            positions: Any,
            hidden_states: Any,
            layer_weights: dict[str, Any] = layer["attention"],
            rotary_table: Any = None if rotary_tables is None else rotary_tables[layer_index],
        ) -> Any:
            return attention.forward(
                hidden_states,
                ctx,
                positions,
                context_positions,
                weights=layer_weights,
                config=attn_config,
                context_identity=context_identity,
                cos_sin_cache=rotary_table,
            )["output"]

        result = decoder.decoder(
            hidden,
            residual,
            positions,
            weights=layer["composition"],
            epsilon=config["epsilon"],
            block_size=config["block_size"],
            group_size=config["group_size"],
            attention=apply_attention,
            attention_receipt={
                "callable_module": apply_attention.__module__,
                "callable_qualname": apply_attention.__qualname__,
                "scope": "native_parity_pending",
                "context_identity": context_identity,
            },
        )
        hidden, residual = result["hidden"], result["residual"]
        states.append({"hidden": hidden, "residual": residual})
    final, _ = decoder.normalize(hidden, bound["final_norm"], config["epsilon"], residual)
    proposal_hidden = final[1:].unsqueeze(0)
    logits = selector.selected_head_logits(proposal_hidden, shared_head, candidate_ids)
    return {
        "hidden": final,
        "proposal_hidden": proposal_hidden,
        "selected_logits": logits,
        "projected_target_context": ctx,
        "layer_states": states,
        "mode": bound["mode"],
        "native_parity": False,
        "target_backbone_gradient": False,
        "full_suffix_gradient": False,
        "scope": "draft eager algebra at explicit target features/embeddings and frozen support",
    }
