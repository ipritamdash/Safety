"""Metadata-only mapping of pinned native DFlash2/target shards; no tensor loads.

All18 target and the single draft safetensors JSON headers must be hashed/pinned.
Names/shapes establish a construction contract, not native forward/backward parity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

TARGET_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
DRAFT_REVISION = "015e795645c74b1a0eeef3b570031fb62e769bc5"
FEATURE_LAYERS = [5, 19, 33, 47, 61]
# Pinned Qwen3_5ForConditionalGeneration inherits Qwen3VL's setter,
# which captures each exported layer output at the next layer's input.
CAPTURE_BOUNDARY_LAYERS = [index + 1 for index in FEATURE_LAYERS]
# Populated from actually retrieved pinned metadata, not inferred weight shapes.
PINS: dict[str, str] = {
    "target-model-00010-of-00018.safetensors.header.json": (
        "a5887e0d25c9d3cc23a11002f9dab0aec39dc9ba97eb4ab7683eecbb3babd6f0"
    ),
    "target-model-00014-of-00018.safetensors.header.json": (
        "1712cb24f3a3165a69216c5250ed89511ceb4005d9cb893a57d9aaf76c531702"
    ),
    "target-model-00003-of-00018.safetensors.header.json": (
        "26785014f43e18cd545cebad85d003854b94eb64b90079852ba7efeb8041093c"
    ),
    "draft-model.safetensors.header.json": (
        "0c2c70601b30f8d1ca7d5794b817779ba2dcf1956cfc7d4f83e87091e1ab7c8c"
    ),
    "target-model-00007-of-00018.safetensors.header.json": (
        "684d419ff769322b9acb73b2f5ea831a48e7964c1b45d4d1032961c0e80d4807"
    ),
    "target-model-00018-of-00018.safetensors.header.json": (
        "2e6b71178b57a98de637fa669dedfaf35cbed1388914ffc93238bddd169eab54"
    ),
    "target-model-00004-of-00018.safetensors.header.json": (
        "7717b35847770f83803ac95cfd9fd4de52c270340f7a4ed3d249ede03b11b330"
    ),
    "target-config.json": ("191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab"),
    "draft-config.json": ("873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980"),
    "target-model-00013-of-00018.safetensors.header.json": (
        "f30156f29efbcd41bdcbc72e0fbcbec52106a90bf8d588610b637952ca7dd643"
    ),
    "target-model-00008-of-00018.safetensors.header.json": (
        "d6d64a048584f6e4ef92e2525704b6d674029b83b8b2fd938ae3757dacbc7219"
    ),
    "target-model-00017-of-00018.safetensors.header.json": (
        "0a15165c42ca6ef8c3d8a45ad2bc9079031cd8d690d540e1710bf4ca41942937"
    ),
    "target-model-00006-of-00018.safetensors.header.json": (
        "312e9de0b947ef6f4e9f08cdaa260d2d66fefe3b77328309c3c5bfee479bd3e9"
    ),
    "target-model-00002-of-00018.safetensors.header.json": (
        "9280c80e72b3937a3ddf26f710905110dce1afa90fa9490c1fba8ea004337059"
    ),
    "target-model-00015-of-00018.safetensors.header.json": (
        "723f16e84f907179b57c4d935b8ff0e907c0838d13ef75908d7bdcfe7c1d7bcd"
    ),
    "target-model-00011-of-00018.safetensors.header.json": (
        "b0da79266b5b0ca98884e40b8880393a39db7e542d7ef90dd5ef2dcf36c39838"
    ),
    "target-model-00009-of-00018.safetensors.header.json": (
        "fde43d24eaa1abb40b2842444746d7e8971ea8cf97b845b20994148e84ea5b04"
    ),
    "target-model-00016-of-00018.safetensors.header.json": (
        "19bf5bf58f5b46c36817fb179af3d226d7394466a7905c8464a9c119581f18e0"
    ),
    "target-model.safetensors.index.json": (
        "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"
    ),
    "target-model-00012-of-00018.safetensors.header.json": (
        "ec09a6fe5e3c3ab36569de9933c869bae09b9caa8b1a64d3ce07035a6cbed16a"
    ),
    "target-model-00005-of-00018.safetensors.header.json": (
        "1728559c196e16cb1fcabbb9f201c7648ba277f1778afaecb1c9d6fcfde3d7a7"
    ),
    "target-model-00001-of-00018.safetensors.header.json": (
        "7bdeb03df566aa804dca2cb48e420908cb1864e5222858ad04918299883287e0"
    ),
}


def strict(data: bytes) -> dict[str, Any]:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate metadata field")
            result[key] = value
        return result

    value = json.loads(data, object_pairs_hook=pairs)
    if not isinstance(value, dict):
        raise ValueError("metadata object required")
    return value


def merge_headers(
    headers: dict[str, dict[str, Any]], index: dict[str, Any] | None
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for shard, header in headers.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("unsafe shard path")
        intervals = []
        for name, row in header.items():
            if name == "__metadata__":
                continue
            if name in result:
                raise ValueError("duplicate parameter across shards")
            if (
                row["dtype"] not in {"BF16", "F32"}
                or not row["shape"]
                or any(type(i) is not int or i <= 0 for i in row["shape"])
            ):
                raise ValueError("unsupported parameter dtype/shape")
            start, end = row["data_offsets"]
            size = 2 if row["dtype"] == "BF16" else 4
            count = 1
            for dim in row["shape"]:
                count *= dim
            if (
                type(start) is not int
                or type(end) is not int
                or start < 0
                or end - start != count * size
            ):
                raise ValueError("header tensor byte extent differs")
            intervals.append((start, end))
            if index is not None and index["weight_map"].get(name) != shard:
                raise ValueError("index/header shard mapping differs")
            result[name] = dict(shape=row["shape"], dtype=row["dtype"], shard=shard)
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:], strict=False)):
            raise ValueError("overlapping header tensor intervals")
    if index is not None and set(result) != set(index["weight_map"]):
        raise ValueError("complete index/header coverage required")
    return result


def validate_mapping(
    target: dict[str, Any],
    draft: dict[str, Any],
    target_params: dict[str, Any],
    draft_params: dict[str, Any],
) -> dict[str, Any]:
    text = target["text_config"]
    config = draft["dflash_config"]
    if (
        target["architectures"] != ["Qwen3_5ForConditionalGeneration"]
        or draft["architectures"] != ["DFlash2DraftModel"]
        or text["hidden_size"] != 5120
        or draft["hidden_size"] != 5120
        or text["vocab_size"] != 248320
        or draft["vocab_size"] != 248320
        or text["num_hidden_layers"] != 64
        or draft["num_hidden_layers"] != 5
        or config["target_layer_ids"] != FEATURE_LAYERS
        or config["selector_rank"] != 256
        or config["selector_top_k"] != 16
        or config["block_size"] != 8
        or config["mask_token_id"] != 248070
        or config["conv_kernel_size"] != 2
        or config["conv_group_size"] != 16
    ):
        raise ValueError("exact pinned architecture/feature/selector contract differs")
    if (
        draft["sliding_window"] != 2048
        or draft["is_causal"] is not False
        or draft["rope_parameters"] != {"rope_theta": 10000000, "rope_type": "default"}
        or text["partial_rotary_factor"] != 0.25
        or text["attn_output_gate"] is not True
        or text["linear_key_head_dim"] != 128
        or text["linear_value_head_dim"] != 128
        or text["linear_num_key_heads"] != 16
        or text["linear_num_value_heads"] != 48
        or text["linear_conv_kernel_dim"] != 4
        or text["mamba_ssm_dtype"] != "float32"
        or text["layer_types"]
        != ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)]
    ):
        raise ValueError("native attention/GDN/RoPE contract differs")

    if (
        text["num_attention_heads"] != 24
        or text["num_key_value_heads"] != 4
        or text["head_dim"] != 256
        or draft["num_attention_heads"] != 32
        or draft["num_key_value_heads"] != 8
        or draft["head_dim"] != 128
        or text["rms_norm_eps"] != 1e-6
        or draft["rms_norm_eps"] != 1e-6
        or text["tie_word_embeddings"] is not False
        or draft["tie_word_embeddings"] is not False
        or text["rope_parameters"]
        != {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        }
    ):
        raise ValueError("exact head/normalization/shared-weight/RoPE schema differs")

    def require(params: dict[str, Any], name: str, shape: list[int]) -> None:
        if name not in params or params[name]["shape"] != shape:
            raise ValueError("parameter shape/name differs: " + name)

    require(target_params, "model.language_model.embed_tokens.weight", [248320, 5120])
    require(target_params, "lm_head.weight", [248320, 5120])
    mapping = {}
    for names, shape in [
        (["fc.weight", "encoder.fc.weight"], [5120, 25600]),
        (["hidden_norm.weight", "encoder.output_norm_enc.weight"], [5120]),
    ]:
        present = [n for n in names if n in draft_params]
        if len(present) != 1:
            raise ValueError("ambiguous/missing encoder alias")
        require(draft_params, present[0], shape)
        mapping[names[0]] = present[0]
    for name, shape in {
        "candidate_selector.hidden_projection.weight": [256, 5120],
        "candidate_selector.predecessor_codebook": [248320, 256],
        "candidate_selector.successor_codebook": [248320, 256],
    }.items():
        require(draft_params, name, shape)
    if any("lm_head" in n or "embed_tokens" in n for n in draft_params):
        raise ValueError("draft must borrow exact target embedding/head, no independent substitute")
    for layer in range(5):
        prefix = f"layers.{layer}."
        for tail, shape in {
            "self_attn.q_proj.weight": [4096, 5120],
            "self_attn.k_proj.weight": [1024, 5120],
            "self_attn.v_proj.weight": [1024, 5120],
            "self_attn.o_proj.weight": [5120, 4096],
            "attention_conv.base_kernel": [2, 2, 5120],
            "mlp_conv.base_kernel": [2, 2, 5120],
            "attention_conv.kernel_projection.weight": [1280, 5120],
            "mlp_conv.kernel_projection.weight": [1280, 5120],
        }.items():
            require(draft_params, prefix + tail, shape)
    for layer in range(64):
        prefix = f"model.language_model.layers.{layer}."
        if layer % 4 == 3:
            for tail, shape in {
                "self_attn.q_proj.weight": [12288, 5120],
                "self_attn.k_proj.weight": [1024, 5120],
                "self_attn.v_proj.weight": [1024, 5120],
                "self_attn.o_proj.weight": [5120, 6144],
            }.items():
                require(target_params, prefix + tail, shape)
        else:
            for tail, shape in {
                "linear_attn.in_proj_qkv.weight": [10240, 5120],
                "linear_attn.in_proj_z.weight": [6144, 5120],
                "linear_attn.conv1d.weight": [10240, 1, 4],
                "linear_attn.A_log": [48],
                "linear_attn.dt_bias": [48],
                "linear_attn.out_proj.weight": [5120, 6144],
            }.items():
                require(target_params, prefix + tail, shape)
    return dict(
        target_revision=TARGET_REVISION,
        draft_revision=DRAFT_REVISION,
        feature_layers=FEATURE_LAYERS,
        aliases=mapping,
        shared_embedding=target_params["model.language_model.embed_tokens.weight"],
        shared_head=target_params["lm_head.weight"],
        target_parameter_count=len(target_params),
        draft_parameter_count=len(draft_params),
        native_forward_parity=False,
        backbone_gradient_ready=False,
    )


def receipt(directory: Path) -> dict[str, Any]:
    data = {}
    for name, expected in PINS.items():
        p = directory / name
        if p.is_symlink() or not p.is_file():
            raise ValueError("regular pinned metadata required")
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("pinned metadata hash differs: " + name)
        data[name] = strict(raw)
    target_headers = {
        n.removeprefix("target-").removesuffix(".header.json"): v
        for n, v in data.items()
        if n.startswith("target-") and n.endswith(".header.json")
    }
    draft_headers = {"model.safetensors": data["draft-model.safetensors.header.json"]}
    result = validate_mapping(
        data["target-config.json"],
        data["draft-config.json"],
        merge_headers(target_headers, data["target-model.safetensors.index.json"]),
        merge_headers(draft_headers, None),
    )
    return dict(result, metadata_sha256=dict(PINS), tensor_payload_bytes_read=0)
