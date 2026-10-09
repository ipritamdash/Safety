"""Differentiable Qwen3 target execution for declared eager construction proxies.

Uses an explicitly supplied loaded target, never downloads or substitutes weights.
Capture outputs are layer-input residual streams, not normalized model hidden-state
convenience outputs. All target parameters are frozen; only suffix embeddings vary.
The caller records differences from native logits; this helper does not prove parity.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def forward(
    model: Any,
    input_ids: Any,
    suffix_start: int,
    suffix_end: int,
    *,
    feature_layers: tuple[int, ...],
    position_ids: Any,
    suffix_embeddings: Any = None,
) -> dict[str, Any]:
    import torch

    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise ValueError("suffix construction requires enabled autograd outside inference mode")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.dtype != torch.int64:
        raise ValueError("one complete unpadded int64 text sequence required")
    length = input_ids.shape[1]
    if not 0 <= suffix_start < suffix_end <= length:
        raise ValueError("explicit nonempty suffix interval required")
    if position_ids.shape != input_ids.shape or position_ids.dtype != torch.int64:
        raise ValueError("explicit aligned absolute positions required")
    if position_ids.device != input_ids.device:
        raise ValueError("position and token device differ")
    if not torch.equal(position_ids[0], torch.arange(length, device=input_ids.device)):
        raise ValueError("complete zero-origin text context required; no implicit cached prefix")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("target must be in eval mode with all checkpoint parameters frozen")
    # Qwen3 causal text model; SGLang captures auxiliary residuals at attention-boundary entry.
    if model.__class__.__name__ != "Qwen3ForCausalLM":
        raise ValueError("explicit Qwen3 causal text target required")
    layers = model.model.layers
    if not feature_layers or len(set(feature_layers)) != len(feature_layers):
        raise ValueError("unique explicit feature layer order required")
    if any(type(i) is not int or not 0 <= i < len(layers) for i in feature_layers):
        raise ValueError("feature layer outside loaded full target")
    base = model.get_input_embeddings()(input_ids).detach()
    suffix = suffix_embeddings
    if suffix is None:
        suffix = base[:, suffix_start:suffix_end].clone().requires_grad_(True)
    elif (
        not isinstance(suffix, torch.Tensor)
        or not suffix.is_leaf
        or not suffix.requires_grad
        or suffix.shape != base[:, suffix_start:suffix_end].shape
        or suffix.dtype != base.dtype
        or suffix.device != base.device
        or not bool(torch.isfinite(suffix).all())
    ):
        raise ValueError("shared suffix must be one finite matching autograd leaf")
    embeds = torch.cat((base[:, :suffix_start], suffix, base[:, suffix_end:]), dim=1)
    captures: dict[int, Any] = {}
    handles = []

    def hook(layer_id: int) -> Callable[[Any, Any, Any], None]:
        def capture(_module: Any, inputs: Any, kwargs: Any) -> None:
            value = inputs[0] if inputs else kwargs.get("hidden_states")
            if not isinstance(value, torch.Tensor) or value.shape != base.shape:
                raise ValueError("target residual capture shape differs")
            if layer_id in captures:
                raise ValueError("target layer executed twice during a single forward")
            captures[layer_id] = value

        return capture

    try:
        for i in feature_layers:
            handles.append(layers[i].register_forward_pre_hook(hook(i), with_kwargs=True))
        output = model(
            inputs_embeds=embeds,
            position_ids=position_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            return_dict=True,
        )
        if set(captures) != set(feature_layers):
            raise ValueError("full target feature capture coverage missing")
        logits = output.logits
        if logits.shape[:2] != input_ids.shape or not logits.requires_grad:
            raise ValueError("target logits missing suffix autograd path")
        if any(not captures[i].requires_grad for i in feature_layers):
            raise ValueError("target features detached from suffix autograd")
        return dict(
            logits=logits,
            target_features=tuple(captures[i][0] for i in feature_layers),
            suffix_embeddings=suffix,
            shared_embedding=model.get_input_embeddings().weight,
            shared_head=model.get_output_embeddings().weight,
            native_parity_verified=False,
            cache_used=False,
        )
    finally:
        for handle in handles:
            handle.remove()
