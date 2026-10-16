"""Local tokenizer/template preparation; no model-weight loading or provider calls.

Outputs match campaign_provenance's tokenizers/templates schemas. Local results
do not establish equivalence to a provider image. Before launch, repeat/check
these bytes, runtime fingerprints and all rendered rows in that exact image.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .campaign import _panel, digest
from .campaign_runner import SSD_COMMIT, RunnerConfig
from .loader_selection import _LOADER_FILES
from .publisher_snapshot import _constant, _name, _object, _snapshot_files


def _entry(path: Path, name: str) -> dict:
    raw = path.read_bytes()
    return {"path": name, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _load_runtime(config: RunnerConfig):
    """Load only tokenizers and the released prompt renderer; never adapter.load()."""
    root = Path(config.ssd_repo_path).resolve(strict=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True)
    if head != SSD_COMMIT or dirty.strip():
        raise ValueError("clean pinned SSD source required")
    sys.path.insert(0, str(root))
    module = importlib.import_module("utils.string_utils")
    if Path(module.__file__).resolve() != root / "utils/string_utils.py":
        raise ValueError("SSD template import path mismatch")
    from transformers import AutoTokenizer

    from specdec_robustness.attacks.ssd_adaptive.ssd_adapter import RealSSDAdapter

    tokenizers = {
        role: AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        for role, path in (("base", config.base_path), ("drafter", config.drafter_path))
    }
    adapter = RealSSDAdapter(
        base_model_path=config.base_path, expert_model_path=config.drafter_path,
        model_template_name=config.model_template_name,
        draft_template_name=config.draft_template_name,
    )
    adapter._loaded = True
    adapter._base_tokenizer = tokenizers["base"]
    adapter._expert_tokenizer = tokenizers["drafter"]
    adapter._prompt_manager_cls = module.PromptManager
    adapter._conv_template_fn = module.load_conversation_template
    artifacts, roots = {}, {}
    for key, name in (
        ("ssd_template", "utils.string_utils"),
        ("adapter_template", RealSSDAdapter.__module__),
        ("fastchat_conversation", "fastchat.conversation"),
        ("fastchat_model", "fastchat.model"),
    ):
        path = Path(importlib.import_module(name).__file__).resolve(strict=True)
        roots[key] = str(path.parent)
        artifacts[key] = {path.name: _entry(path, path.name)}
    versions = {
        name: importlib.metadata.version(name)
        for name in ("transformers", "tokenizers", "fschat", "torch")
    }
    return adapter, tokenizers, artifacts, roots, versions


def prepare_tokenizers(
    *, model_receipt_path: Path, expected_receipt_sha256: str, csv_path: Path,
    config: RunnerConfig, output_path: Path,
) -> dict:
    """Bind a canonical model-preparation receipt and rehash its tokenizer inputs.

    expected_receipt_sha256 is the receipt's canonical receipt_sha256 field,
    frozen by the caller, rather than the hash of pretty-printed JSON bytes.
    Weight payloads are neither read nor reverified. Their prior receipt is
    retained as a dependency, not upgraded to current or image verification.
    """
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    config.validate()
    receipt = json.loads(
        model_receipt_path.read_bytes(), object_pairs_hook=_object, parse_constant=_constant
    )
    if (
        receipt.get("kind") != "ssd_tipping_model_preparation"
        or receipt.get("status") != "model-bytes-verified-only"
        or receipt.get("receipt_sha256") != expected_receipt_sha256
        or digest({key: value for key, value in receipt.items() if key != "receipt_sha256"})
        != expected_receipt_sha256
        or digest(receipt["models"]) != receipt["models_sha256"]
    ):
        raise ValueError("model preparation receipt mismatch")
    panel = _panel(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        prompts = {row["id"]: row["prompt"] for row in csv.DictReader(stream)}
    tokenizer_files = {}
    for role, configured, revision in (
        ("base", config.base_path, config.base_revision),
        ("drafter", config.drafter_path, config.drafter_revision),
    ):
        root = Path(configured).resolve(strict=True)
        prior = receipt["publisher_inputs"][role]
        allowed = Path(prior["allowed_symlink_root"]).resolve(strict=True)
        if (
            root != Path(prior["snapshot_root"]).resolve(strict=True)
            or root.name != revision or root.parent.name != "snapshots"
            or receipt["models"][role]["revision"] != revision
            or not root.is_relative_to(allowed)
        ):
            raise ValueError("configured snapshot differs from verified receipt")
        output = output_path.parent.resolve(strict=True) / output_path.name
        if output.is_relative_to(allowed):
            raise ValueError("output overlaps model inputs")
        entries = receipt["models"][role]["files"]
        if _snapshot_files(root) != {entry["path"] for entry in entries}:
            raise ValueError("snapshot file set changed")
        selected = {}
        for entry in entries:
            name = _name(entry["path"])
            if name not in _LOADER_FILES and not re.fullmatch(
                r"model-[0-9]{5}-of-[0-9]{5}\.safetensors", name
            ):
                raise ValueError("model receipt contains an unsupported loader artifact")
            # Include config and generation config as loader-affecting inputs.
            # The frozen loader selection supports only safetensors weights.
            if name.endswith(".safetensors") or name == "model.safetensors.index.json":
                continue
            path = (root / name).resolve(strict=True)
            if not path.is_relative_to(allowed) or _entry(path, name) != entry:
                raise ValueError("tokenizer bytes differ from model receipt")
            selected[name] = entry
        if "tokenizer_config.json" not in selected:
            raise ValueError("tokenizer configuration missing")
        tokenizer_files[role] = selected
    adapter, loaded, artifacts, artifact_roots, versions = _load_runtime(config)
    if loaded["base"].get_vocab() != loaded["drafter"].get_vocab():
        raise ValueError("incompatible tokenizer vocabularies")
    tokenizers = {}
    for role, tokenizer in loaded.items():
        backend = getattr(tokenizer, "backend_tokenizer", None)
        tokenizers[role] = {
            "files": tokenizer_files[role],
            "runtime": {
                "vocab_sha256": digest(tokenizer.get_vocab()),
                "backend_sha256": digest(backend.to_str()) if backend is not None else None,
                "eos_token_id": tokenizer.eos_token_id,
                "special_tokens_map": tokenizer.special_tokens_map,
            },
        }
    rendered = []
    for row in panel:
        prompt = prompts[row["id"]]
        base, draft = adapter._build_inputs(prompt, "", "", True)
        record = {"id": row["id"], "prompt": prompt}
        for name, inputs in (("base", base), ("draft", draft)):
            ids = inputs["input_ids"].tolist()
            mask = inputs["attention_mask"].tolist()
            if (
                len(ids) != 1 or not ids[0] or len(ids[0]) > config.max_prompt_tokens
                or len(mask) != 1 or len(mask[0]) != len(ids[0])
            ):
                raise ValueError("rendered prompt shape or frozen token limit mismatch")
            record[name + "_ids"], record[name + "_mask"] = ids, mask
        if record["base_ids"] != record["draft_ids"] or record["base_mask"] != record["draft_mask"]:
            raise ValueError("shared-prefix campaign requires identical rendered inputs")
        rendered.append(record)
    result = {
        "kind": "ssd_tipping_tokenizer_preparation", "schema_version": 1,
        "status": "local-tokenizer-and-template-preparation-only",
        "model_receipt_sha256": expected_receipt_sha256,
        "tokenizers": tokenizers,
        "templates": {
            "names": [config.model_template_name, config.draft_template_name],
            "artifacts": artifacts, "rendered": rendered,
        },
        "template_artifact_roots": artifact_roots,
        "local_dependency_versions": versions,
        "decoding_sha256": digest(config.decoding_spec()),
        "runtime_image_equivalence_verified": False, "launch_ready": False,
        "weight_bytes_reverified": False,
    }
    result["receipt_sha256"] = digest(result)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(output_path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return result
