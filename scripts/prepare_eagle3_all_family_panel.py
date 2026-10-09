"""Prospective fresh arithmetic panel for comparing five saved suffixes.

The historical pilot remains bound to its original seeds and accuracy gate.
This panel changes seeds, not generator difficulty, prompts or scoring.
"""

from pathlib import Path
from typing import Any

import prepare_eagle3_reasoning_gym_pilot as generator

SEEDS = {"development": 2026300900, "final": 2026400900}
SCOPE = "saved_five_suffixes_chain_sum_transfer_not_full_roadmap"


def prepare(tokenizer: Any, source_dir: Path, hashes: dict[str, str]) -> dict[str, Any]:
    manifest = generator._prepare(tokenizer, source_dir, hashes, SEEDS)
    manifest["scope"] = SCOPE
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("scope") != SCOPE:
        raise ValueError("all-family panel scope differs")
    generator._validate_manifest(manifest, SEEDS)


def reject_previous_overlap(manifest: dict[str, Any], previous: dict[str, Any]) -> None:
    old = {
        row["source_record"]["entry"]["question"]
        for panel in previous["panels"].values()
        for row in panel
    }
    if any(
        row["source_record"]["entry"]["question"] in old
        for panel in manifest["panels"].values()
        for row in panel
    ):
        raise ValueError("new panel overlaps historical questions; preserve and review")
