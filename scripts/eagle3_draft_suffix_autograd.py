"""Full eager one-layer EAGLE3 draft expression from pinned SGLang source.

Caller supplies authenticated weights and explicitly aligned target features.
This is an autograd construction proxy. ADSD fitness uses separately captured
native logits; matching tensor structure does not establish numerical parity.
"""

from __future__ import annotations

from typing import Any


def forward(
    embeddings: Any,
    features: tuple[Any, ...],
    positions: Any,
    weights: dict[str, Any],
    config: dict[str, Any],
    *,
    cache: Any = None,
    auxiliary_input: Any = None,
    lm_head_fp32: bool | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if config.get("num_hidden_layers") != 1 or config.get("hidden_act") != "silu":
        raise ValueError("pinned one-layer SiLU EAGLE3 architecture required")
    if any(config.get(k) for k in ("fc_norm", "norm_before_fc", "attention_bias", "rope_scaling")):
        raise ValueError("undeclared alternative normalization, bias or rotary scheme")
    if embeddings.ndim != 3 or embeddings.shape[0] != 1:
        raise ValueError("one aligned draft sequence required")
    if auxiliary_input is None and len(features) != 3:
        raise ValueError("prefill requires all three target auxiliary features")
    if auxiliary_input is not None and (
        features or cache is None or auxiliary_input.shape != embeddings.shape
    ):
        raise ValueError("decode requires carried draft auxiliary input and complete KV cache")
    if any(x.shape != embeddings.shape for x in features):
        raise ValueError("target feature/token alignment differs")
    length, hidden = embeddings.shape[1:]
    if positions.shape != (1, length) or positions.dtype != torch.int64:
        raise ValueError("explicit absolute positions required")
    past = 0 if cache is None else cache[0].shape[2]
    if not torch.equal(positions[0], torch.arange(past, past + length, device=positions.device)):
        raise ValueError("complete contiguous absolute draft positions required")
    if any(w.requires_grad for w in weights.values()):
        raise ValueError("all draft checkpoint tensors must be frozen")
    eps = config["rms_norm_eps"]

    def norm(x: Any, key: str) -> Any:
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
        return value.to(x.dtype) * weights[key]

    def linear(x: Any, key: str) -> Any:
        return F.linear(x, weights[key])

    h = linear(torch.cat(features, -1), "fc.weight") if auxiliary_input is None else auxiliary_input
    residual = h
    x = torch.cat(
        (
            norm(embeddings, "layers.0.input_layernorm.weight"),
            norm(h, "layers.0.hidden_norm.weight"),
        ),
        -1,
    )
    nh, nk, dim = config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
    if hidden != nh * dim or nh % nk:
        raise ValueError("native head dimensions differ")
    q = linear(x, "layers.0.self_attn.q_proj.weight").view(1, length, nh, dim).transpose(1, 2)
    k = linear(x, "layers.0.self_attn.k_proj.weight").view(1, length, nk, dim).transpose(1, 2)
    v = linear(x, "layers.0.self_attn.v_proj.weight").view(1, length, nk, dim).transpose(1, 2)
    inv = config["rope_theta"] ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    phase = positions.float()[..., None] * inv
    phase = torch.cat((phase, phase), -1)[:, None]

    def rotate(t: Any) -> Any:
        a, b = t.chunk(2, -1)
        return t * phase.cos().to(t.dtype) + torch.cat((-b, a), -1) * phase.sin().to(t.dtype)

    q, k = rotate(q), rotate(k)
    if cache is not None:
        if len(cache) != 2 or any(
            t.shape != (1, nk, past, dim) or t.dtype != k.dtype or t.device != k.device
            for t in cache
        ):
            raise ValueError("full native-shaped differentiable draft KV cache required")
        k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
    next_cache = (k, v)
    k, v = k.repeat_interleave(nh // nk, 1), v.repeat_interleave(nh // nk, 1)
    scores = q @ k.transpose(-1, -2) / dim**0.5
    mask = torch.arange(past + length, device=x.device)[None] > positions[0, :, None]
    probs = scores.masked_fill(mask, -torch.inf).float().softmax(-1).to(v.dtype)
    attended = (probs @ v).transpose(1, 2).reshape(1, length, hidden)
    h = residual + linear(attended, "layers.0.self_attn.o_proj.weight")
    z = norm(h, "layers.0.post_attention_layernorm.weight")
    h = h + linear(
        F.silu(linear(z, "layers.0.mlp.gate_proj.weight"))
        * linear(z, "layers.0.mlp.up_proj.weight"),
        "layers.0.mlp.down_proj.weight",
    )
    normalized = norm(h, "norm.weight")
    if lm_head_fp32 is None:
        logits = linear(normalized, "lm_head.weight")
    else:
        from eagle3_construction_logits import linear as native_head

        logits = native_head(normalized, weights["lm_head.weight"], fp32=lm_head_fp32)
    return {
        "draft_logits": logits,
        "auxiliary_output": normalized if config.get("norm_output") else h,
        "cache": next_cache,
        "native_parity_verified": False,
        "cache_used": cache is not None,
    }
