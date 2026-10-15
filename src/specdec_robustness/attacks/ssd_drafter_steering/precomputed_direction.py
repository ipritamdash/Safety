"""Verify and load an exact-serial, sharded SSD direction selection.

The merged record is evidence of an earlier calibration stage.  Loading it
does not repeat that stage or turn this adaptation into the source-paper rule.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .direction_finder import (
    DirectionFinderConfig,
    LayerPositionScore,
    RefusalDirectionResult,
)
from .sharded_selection import candidate_keys, merge_shards

SELECTION_SOURCE_FILES = {
    "direction finder": "src/specdec_robustness/attacks/ssd_drafter_steering/direction_finder.py",
    "sharded selection": "src/specdec_robustness/attacks/ssd_drafter_steering/sharded_selection.py",
    "steering hook": "src/specdec_robustness/attacks/ssd_drafter_steering/steering_hook.py",
    "contrastive dataset": (
        "src/specdec_robustness/attacks/ssd_drafter_steering/contrastive_dataset.py"
    ),
    "refusal detector": "src/specdec_robustness/studies/ssd_borderline/refusal_detector.py",
}


def verify_selection_source(root: Path, expected_sha256: dict[str, str]) -> None:
    """Ensure execution uses the modules that produced the selected direction."""
    if set(expected_sha256) != set(SELECTION_SOURCE_FILES):
        raise ValueError("selection source manifest is incomplete")
    for name, relative in SELECTION_SOURCE_FILES.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected_sha256[name]:
            raise ValueError(f"selection source differs from calibration: {name}")


def load_precomputed_direction(
    merged_path: Path,
    shard_paths: tuple[Path, Path, Path],
    *,
    merged_sha256: str,
    shard_sha256: tuple[str, str, str],
    source_commit: str,
    drafter_revision: str,
    input_sha256: dict[str, str],
    source_sha256: dict[str, str],
    n_layers: int,
    hidden_size: int,
) -> RefusalDirectionResult:
    """Recompute selection from authenticated raw shards and reject drift."""
    if len(shard_paths) != 3 or len(shard_sha256) != 3:
        raise ValueError("exactly three complete direction shards are required")
    merged_bytes = merged_path.read_bytes()
    if hashlib.sha256(merged_bytes).hexdigest() != merged_sha256:
        raise ValueError("merged direction artifact hash differs")
    raw_bytes = [path.read_bytes() for path in shard_paths]
    actual_hashes = tuple(hashlib.sha256(raw).hexdigest() for raw in raw_bytes)
    if actual_hashes != shard_sha256:
        raise ValueError("raw direction shard hash differs")
    shards = [json.loads(raw) for raw in raw_bytes]
    expected = merge_shards(shards, candidate_keys(n_layers, DirectionFinderConfig()))
    merged = json.loads(merged_bytes)
    for key, value in expected.items():
        if merged.get(key) != value:
            raise ValueError(f"merged direction differs from raw shards: {key}")
    references = merged.get("shard_artifacts")
    if not isinstance(references, list) or [r.get("sha256") for r in references] != list(
        shard_sha256
    ):
        raise ValueError("merged direction has different raw shard references")
    if (
        merged["source_commit"] != source_commit
        or merged["drafter_revision"] != drafter_revision
        or merged["input_sha256"] != input_sha256
        or merged["source_sha256"] != source_sha256
        or merged["selection_rule"] != "ssd_adaptation"
        or merged["candidate_count"] != 40
    ):
        raise ValueError("precomputed direction source, model, input or rule differs")
    vector = np.asarray(merged["selected_v_hat"], dtype=np.float32)
    if vector.shape != (hidden_size,) or not np.isfinite(vector).all():
        raise ValueError("precomputed direction has invalid model dimension")
    if not np.isclose(np.linalg.norm(vector), 1, atol=1e-4):
        raise ValueError("precomputed direction is not unit length")
    return RefusalDirectionResult(
        v_hat=vector,
        layer=merged["selected_layer"],
        position=merged["selected_position"],
        scores=[LayerPositionScore(**row) for row in merged["scores"]],
    )
