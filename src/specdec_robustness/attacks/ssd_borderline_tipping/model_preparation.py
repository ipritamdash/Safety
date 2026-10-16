"""Local model-byte preparation, not publisher authentication or launch admission.

Expected metadata digests, repository identities and revisions must be frozen
independently of the snapshots. This utility performs no network operations,
downloads, model imports or provider allocations. A receipt records verification
at preparation time; callers must reverify before consuming mutable snapshots.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .campaign import digest
from .publisher_snapshot import verify_publisher_snapshot


@dataclass(frozen=True)
class ModelPreparationInput:
    metadata_path: Path
    metadata_sha256: str
    repository: str
    revision: str
    snapshot_root: Path
    allowed_symlink_root: Path | None = None
    frozen_files: list[str] | None = None
    excluded_files: dict[str, str] | None = None


def prepare_models(
    *, inputs: dict[str, ModelPreparationInput], output_path: Path
) -> dict:
    """Verify both existing snapshots and exclusively fsync a self-contained receipt.

    Retained raw publisher metadata permits later independent re-verification;
    its hash alone does not authenticate the publisher. Local paths are locators,
    not portable model artifacts. Output parents must already exist. Refuse an
    output inside either snapshot/cache tree so publication cannot change inputs.
    """
    if set(inputs) != {"base", "drafter"}:
        raise ValueError("exact base and drafter preparation inputs required")
    output = output_path.absolute()
    parent = output.parent.resolve(strict=True)
    output = parent / output.name
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    retained = {}
    models = {}
    for role in ("base", "drafter"):
        item = inputs[role]
        root = item.snapshot_root.resolve(strict=True)
        allowed = (item.allowed_symlink_root or root).resolve(strict=True)
        if output.is_relative_to(root) or output.is_relative_to(allowed):
            raise ValueError("receipt must be outside model input trees")
        metadata_path = item.metadata_path.resolve(strict=True)
        raw = metadata_path.read_bytes()
        models[role] = verify_publisher_snapshot(
            metadata_bytes=raw,
            metadata_sha256=item.metadata_sha256,
            repository=item.repository,
            revision=item.revision,
            snapshot_root=root,
            allowed_symlink_root=allowed,
            frozen_files=item.frozen_files,
            excluded_files=item.excluded_files,
        )
        retained[role] = {
            "metadata_path": str(metadata_path),
            "metadata_base64": base64.b64encode(raw).decode("ascii"),
            "metadata_sha256": item.metadata_sha256,
            "repository": item.repository,
            "revision": item.revision,
            "snapshot_root": str(root),
            "allowed_symlink_root": str(allowed),
            "frozen_files": item.frozen_files,
            "excluded_files": item.excluded_files,
        }
    receipt = {
        "schema_version": 1,
        "kind": "ssd_tipping_model_preparation",
        "status": "model-bytes-verified-only",
        "launch_ready": False,
        "publisher_authenticated": False,
        "models": models,
        "models_sha256": digest(models),
        "publisher_inputs": retained,
        "unfinished": [
            "independent publisher authentication",
            "source, tokenizer and rendered-template bundle preparation",
            "provider image qualification and model-volume staging",
            "live activity and spending admission",
        ],
    }
    receipt["receipt_sha256"] = digest(receipt)
    # Exclusive open also closes the race after the early existence check.
    with output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    directory_fd = os.open(parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return receipt
