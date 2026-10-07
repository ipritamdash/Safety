"""Authenticate complete pinned EAGLE3 assets before construction-model loading."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any


def resolved_target_files(
    directory: Path, expected_shards: set[str], authenticated_names: set[str]
) -> tuple[str, ...]:
    """Refuse auto-discovered weights/adapters outside the authenticated index."""
    _get_resolved_checkpoint_files = importlib.import_module(
        "transformers.modeling_utils"
    )._get_resolved_checkpoint_files

    actual_names = {p.name for p in directory.iterdir()}
    if actual_names - authenticated_names or any(
        p.is_dir() or p.is_symlink() for p in directory.iterdir()
    ):
        raise ValueError("unlisted target assets or subdirectories may shadow authenticated files")
    if any(n.startswith("adapter_") for n in actual_names):
        raise ValueError("automatic adapter discovery forbidden for the frozen target")
    files, _ = _get_resolved_checkpoint_files(
        str(directory), None, None, True, None, False, download_kwargs={"local_files_only": True}
    )
    expected_paths = {str(directory / n) for n in expected_shards}
    if set(files) != expected_paths or len(files) != len(expected_paths):
        raise ValueError("resolved target checkpoint differs from the five pinned shards")
    return tuple(files)


def load(
    target_dir: Path,
    draft_dir: Path,
    *,
    target_files: dict[str, dict[str, Any]],
    draft_files: dict[str, dict[str, Any]],
    device: str,
    dtype: Any,
    check_deadline: Callable[[], None] | None = None,
) -> dict[str, Any]:
    tick = check_deadline or (lambda: None)
    tick()
    import torch

    transformers = importlib.import_module("transformers")
    from eagle3_baseline_runner import validate_weight_schema

    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("explicit complete construction dtype required")
    required_target = {"config.json", "model.safetensors.index.json"}
    required_draft = {"config.json", "pytorch_model.bin"}
    if not required_target.issubset(target_files) or not required_draft.issubset(draft_files):
        raise ValueError("consumed configuration/index/payload receipt closure incomplete")
    if (
        target_dir / "generation_config.json"
    ).exists() and "generation_config.json" not in target_files:
        raise ValueError("consumed optional generation config must be authenticated")
    if (
        target_files["config.json"]["sha256"]
        != "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30"
        or draft_files["config.json"]["sha256"]
        != "360aa6861f74205c9b07dede8325b4638464d077c895f438e4ee20f0b2512dd7"
        or draft_files["pytorch_model.bin"]["sha256"]
        != "048b9c4ada5fc26a7fe35086446f6013bb91ab9336c49ea38e519cffed43fe74"
    ):
        raise ValueError("pinned Qwen3/AngelSlim revision configuration or draft payload differs")
    pinned_shards = dict(
        zip(
            [f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6)],
            [
                "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f",
                "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282",
                "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836",
                "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a",
                "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff",
            ],
            strict=True,
        )
    )
    if any(target_files.get(n, {}).get("sha256") != h for n, h in pinned_shards.items()):
        raise ValueError("all five revision-pinned target payloads required")
    for directory, pins in ((target_dir, target_files), (draft_dir, draft_files)):
        if not pins or directory.is_symlink():
            raise ValueError("independently audited complete file receipt required")
        for name, pin in pins.items():
            path = directory / name
            if path.is_symlink() or not path.is_file() or Path(name).name != name:
                raise ValueError("unsafe checkpoint file")
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                while True:
                    tick()
                    chunk = stream.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    digest.update(chunk)
            tick()
            if size != pin["bytes"] or digest.hexdigest() != pin["sha256"]:
                raise ValueError("full checkpoint payload receipt differs: " + name)
    target_config = json.loads((target_dir / "config.json").read_text())
    draft_config = json.loads((draft_dir / "config.json").read_text())
    index_bytes = (target_dir / "model.safetensors.index.json").read_bytes()
    blob = b"blob " + str(len(index_bytes)).encode() + b"\0" + index_bytes
    if hashlib.sha1(blob).hexdigest() != "2b85c00f1b118961cd7a477e2bba0fe197a4ce1a":
        raise ValueError("revision-pinned target index differs")
    index = json.loads(index_bytes)
    mapping = index.get("weight_map")
    if (
        not isinstance(mapping, dict)
        or not mapping
        or any(
            not isinstance(k, str)
            or not k
            or not isinstance(v, str)
            or Path(v).name != v
            or not v.endswith(".safetensors")
            for k, v in mapping.items()
        )
    ):
        raise ValueError("nonempty valid pinned shard map required")
    if not set(mapping.values()).issubset(target_files):
        raise ValueError("target shard receipt incomplete")
    if (
        target_config["architectures"] != ["Qwen3ForCausalLM"]
        or target_config["hidden_size"] != 4096
        or target_config["num_hidden_layers"] != 36
        or draft_config["draft_vocab_size"] != 32000
        or draft_config["vocab_size"] != 151936
    ):
        raise ValueError("pinned target/draft geometry differs")
    with torch.device("meta"):
        expected = transformers.Qwen3ForCausalLM(
            transformers.Qwen3Config.from_dict(target_config)
        ).state_dict()
    if set(mapping) != set(expected):
        raise ValueError("complete target parameter map differs; random initialization forbidden")
    del expected
    resolved = resolved_target_files(target_dir, set(pinned_shards), set(target_files))
    tick()
    state = torch.load(draft_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    tick()
    schema = validate_weight_schema(state, torch)
    normalized = {
        n.removeprefix("model.").replace("midlayer", "layers.0"): v for n, v in state.items()
    }
    offsets = normalized.pop("d2t").to(device=device, dtype=torch.int64)
    normalized.pop("t2d", None)
    weights = {
        n: v.to(device=device, dtype=dtype).detach().requires_grad_(False)
        for n, v in normalized.items()
    }
    tick()
    target = (
        transformers.Qwen3ForCausalLM.from_pretrained(
            str(target_dir),
            local_files_only=True,
            trust_remote_code=False,
            token=False,
            dtype=dtype,
            attn_implementation="eager",
            use_kernels=False,
            use_safetensors=True,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    tick()
    if resolved_target_files(target_dir, set(pinned_shards), set(target_files)) != resolved:
        raise ValueError("resolved target asset closure changed during load")
    if target.config.num_hidden_layers != 36 or any(p.requires_grad for p in target.parameters()):
        raise ValueError("full frozen target binding differs")
    return {
        "target": target,
        "draft_weights": weights,
        "d2t_offsets": offsets,
        "draft_config": draft_config,
        "draft_weight_schema": schema,
        "feature_input_layers": (2, 18, 33),
        "target_files": target_files,
        "draft_files": draft_files,
        "native_parity_verified": False,
    }
