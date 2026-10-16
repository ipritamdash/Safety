"""Synthetic full-metadata inputs; use the real publisher validation rules."""

import hashlib
import json

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.loader_selection import select_loader_files
from specdec_robustness.attacks.ssd_borderline_tipping.publisher_snapshot import (
    _publisher_files,
    _select_files,
)


def arguments(names):
    raw = json.dumps({
        "id": "publisher/model", "sha": "a" * 40,
        "siblings": [
            {"rfilename": name, "size": index + 1, "blobId": "b" * 40}
            for index, name in enumerate(names)
        ],
    }).encode()
    return {
        "metadata_bytes": raw, "metadata_sha256": hashlib.sha256(raw).hexdigest(),
        "repository": "publisher/model", "revision": "a" * 40,
    }


def test_complete_selection_partitions_and_preserves_existing_rules():
    names = [
        "config.json", "generation_config.json", "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        ".gitattributes", "README.md", "LICENSE", "USE_POLICY.md", "training_args.bin",
        "original/consolidated.00.pth", "original/params.json", "original/tokenizer.model",
    ]
    args = arguments(names)
    result = select_loader_files(**args)
    assert result["frozen_files"] == sorted(names[:8])
    assert set(result["excluded_files"]) == set(names[8:])
    assert all(result["excluded_files"].values())
    assert result["selected_file_count"] == 8
    assert result["selected_bytes"] == sum(range(1, 9))
    assert result["excluded_bytes"] == sum(range(9, 17))
    assert result["launch_ready"] is False
    assert result["snapshot_bytes_verified"] is False
    entries = _publisher_files(
        args["metadata_bytes"], args["metadata_sha256"], args["repository"], args["revision"],
    )
    assert set(_select_files(entries, result["frozen_files"], result["excluded_files"])) == (
        set(names[:8])
    )


def test_unsharded_checkpoint_and_tokenizer_assets():
    names = ["config.json", "model.safetensors", "tokenizer.model", "added_tokens.json",
             "vocab.json", "merges.txt", "chat_template.jinja"]
    result = select_loader_files(**arguments(names))
    assert result["frozen_files"] == sorted(names)
    assert result["excluded_files"] == {}


@pytest.mark.parametrize("unknown", [
    "modeling_custom.py", "unknown.json", "weights.bin", "tokenizer/custom.json",
    "model-1-of-2.safetensors", "pytorch_model.bin",
])
def test_unknown_assets_fail_instead_of_disappearing(unknown):
    with pytest.raises(ValueError, match="unreviewed"):
        select_loader_files(**arguments(["config.json", "model.safetensors", unknown]))


@pytest.mark.parametrize("names", [
    ["config.json", "original/consolidated.00.pth"],
    ["model.safetensors"],
])
def test_no_selection_without_root_config_and_weights(names):
    with pytest.raises(ValueError, match="configuration and model weights"):
        select_loader_files(**arguments(names))


def test_rejects_changed_metadata_and_wrong_identity():
    args = arguments(["config.json", "model.safetensors"])
    with pytest.raises(ValueError):
        select_loader_files(**{**args, "metadata_bytes": args["metadata_bytes"] + b" "})
    with pytest.raises(ValueError):
        select_loader_files(**{**args, "repository": "other/model"})
