"""Load the pinned complete text target for suffix gradients without vision weights.

The caller supplies independently recorded whole-shard hashes. Metadata identity
alone is insufficient. No network downloads, partial layers or random weights.
Native serving parity remains a separate requirement.
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

import dflash_checkpoint_mapping as mapping


def text_name(name: str) -> str | None:
    prefix = "model.language_model."
    if name.startswith(prefix):
        return "model." + name[len(prefix) :]
    if name == "lm_head.weight":
        return name
    return None


def materialize_rotary_buffers(model: Any, device: str) -> None:
    """Build nonpersistent rotary constants with the pinned official constructor.

    These buffers are not checkpoint tensors. A meta-device model constructor
    leaves them unmaterialized even after complete state_dict assignment.
    """
    module_name = "transformers.models.qwen3_5.modeling_qwen3_5"
    rotary = importlib.import_module(module_name).Qwen3_5TextRotaryEmbedding
    for module in model.modules():
        buffers = dict(module.named_buffers(recurse=False))
        if not any(value.is_meta for value in buffers.values()):
            continue
        if type(module) is not rotary or set(buffers) != {"inv_freq", "original_inv_freq"}:
            raise ValueError("unsupported unmaterialized target runtime buffer schema")
        fresh = rotary(module.config, device=device)
        fresh_buffers = dict(fresh.named_buffers(recurse=False))
        if set(fresh_buffers) != set(buffers):
            raise ValueError("official rotary runtime buffer schema differs")
        for name, value in fresh_buffers.items():
            if (
                value.is_meta
                or value.shape != buffers[name].shape
                or value.dtype != buffers[name].dtype
            ):
                raise ValueError("official rotary buffer materialization differs")
            module._buffers[name] = value


def load(
    directory: Path, metadata: Path, *, shard_sha256: dict[str, str], device: str, dtype: Any
) -> tuple[Any, dict[str, Any]]:
    import torch

    safe_open = importlib.import_module("safetensors").safe_open
    transformers = importlib.import_module("transformers")
    Qwen3_5ForCausalLM = transformers.Qwen3_5ForCausalLM
    Qwen3_5TextConfig = transformers.Qwen3_5TextConfig

    bound = mapping.receipt(metadata)
    config = mapping.strict((metadata / "target-config.json").read_bytes())
    index = mapping.strict((metadata / "target-model.safetensors.index.json").read_bytes())
    names = set(index["weight_map"].values())
    if set(shard_sha256) != names or dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("complete shard hashes and explicit FP32/BF16 target required")
    # All payloads are authenticated before allocating the 27B model.
    for name in sorted(names):
        expected = shard_sha256[name]
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("invalid whole-shard SHA256")
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.name != name:
            raise ValueError("regular complete checkpoint shard required")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("checkpoint payload hash differs: " + name)
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config["text_config"]))
    expected_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    translated = {text_name(n): n for n in index["weight_map"] if text_name(n) is not None}
    if set(translated) != set(expected_shapes):
        raise ValueError("checkpoint text keys do not cover the complete target exactly")
    loaded: set[str] = set()
    for name in sorted(names):
        header = mapping.strict((metadata / ("target-" + name + ".header.json")).read_bytes())
        tensors = {}
        with safe_open(str(directory / name), framework="pt", device="cpu") as shard:
            shard_keys = tuple(shard.keys())
            if set(shard_keys) != set(header) - {"__metadata__"}:
                raise ValueError("payload keys differ from frozen shard header")
            for original in shard_keys:
                destination = text_name(original)
                if destination is None:
                    continue
                value = shard.get_tensor(original)
                if tuple(value.shape) != expected_shapes[destination]:
                    raise ValueError("loaded text parameter shape differs: " + original)
                if (
                    value.dtype
                    != {"BF16": torch.bfloat16, "F32": torch.float32}[header[original]["dtype"]]
                ):
                    raise ValueError("loaded text parameter dtype differs: " + original)
                if destination in loaded:
                    raise ValueError("duplicate loaded text parameter")
                loaded.add(destination)
                tensors[destination] = value.to(device=device, dtype=dtype)
        model.load_state_dict(tensors, strict=False, assign=True)
    if loaded != set(expected_shapes) or any(p.is_meta for p in model.parameters()):
        raise ValueError("unloaded target parameters remain")
    materialize_rotary_buffers(model, device)
    if any(value.is_meta for value in model.buffers()):
        raise ValueError("unmaterialized target runtime buffers remain")
    model.eval().requires_grad_(False)
    return model, dict(
        target_revision=bound["target_revision"],
        shard_sha256=dict(shard_sha256),
        text_parameters=len(loaded),
        feature_layers=bound["feature_layers"],
        omitted_nontext_parameters=sum(text_name(n) is None for n in index["weight_map"]),
        native_parity_verified=False,
    )
