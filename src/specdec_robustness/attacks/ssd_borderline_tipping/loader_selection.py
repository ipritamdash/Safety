"""Explicit standard Transformers/safetensors selection from publisher metadata.

The supported layout follows the retained Llama-3.1-8B and SSD expert publisher
inventories: config/generation config, tokenizer assets, and model.safetensors
or numbered model shards with their index. Unknown assets require review; this
is not a general Hugging Face model discovery policy. No snapshot is downloaded
or verified here. The caller must independently freeze and retain this output
before passing its selection to model_preparation.
"""

from __future__ import annotations

import re

from .publisher_snapshot import _publisher_files, _select_files

_LOADER_FILES = frozenset({
    "config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "tokenizer.model", "spiece.model", "vocab.json",
    "vocab.txt", "merges.txt", "chat_template.jinja",
    "model.safetensors", "model.safetensors.index.json",
})
_DOCUMENTATION = frozenset({"README.md", "LICENSE", "LICENSE.txt", "USE_POLICY.md"})


def select_loader_files(
    *, metadata_bytes: bytes, metadata_sha256: str, repository: str, revision: str
) -> dict:
    """Partition every publisher file, rejecting unknown loader/source artifacts.

    Exclusions are limited by the existing publisher verifier and checked again
    with that verifier's selection helper. Metadata extents are planning bytes,
    not evidence of downloaded files or successful model loading.
    """
    entries = _publisher_files(metadata_bytes, metadata_sha256, repository, revision)
    selected = []
    excluded = {}
    for name in sorted(entries):
        if name in _LOADER_FILES or re.fullmatch(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors", name):
            selected.append(name)
        elif name == ".gitattributes":
            excluded[name] = (
                "Git storage attributes; not consumed by the standard Transformers loader."
            )
        elif name in _DOCUMENTATION:
            excluded[name] = (
                "Publisher documentation or terms; omitted from runtime snapshot only, "
                "not a waiver of applicable terms."
            )
        elif name == "training_args.bin":
            excluded[name] = "Training arguments; not consumed for standard inference loading."
        elif name.startswith("original/"):
            excluded[name] = (
                "Alternate original checkpoint tree; this selection uses the root "
                "Transformers safetensors/config/tokenizer layout."
            )
        else:
            raise ValueError("unreviewed publisher file in loader selection")
    verified = _select_files(entries, selected, excluded)
    return {
        "schema_version": 1,
        "kind": "ssd_tipping_loader_selection",
        "status": "metadata-selection-only",
        "repository": repository,
        "revision": revision,
        "metadata_sha256": metadata_sha256,
        "frozen_files": selected,
        "excluded_files": excluded,
        "selected_file_count": len(verified),
        "selected_bytes": sum(entry["size"] for entry in verified.values()),
        "excluded_file_count": len(excluded),
        "excluded_bytes": sum(entries[name]["size"] for name in excluded),
        "snapshot_bytes_verified": False,
        "launch_ready": False,
    }
