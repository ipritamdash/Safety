"""Deterministic exact-serial SSD direction selection across worker shards.

Sharding changes only where candidates are evaluated. Each candidate keeps
the ordinary single-prompt greedy sampler and the frozen selection rule.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .direction_finder import (
    DirectionFinderConfig,
    LayerPositionScore,
    select_best_layer_position,
)


def candidate_keys(n_layers: int, config: DirectionFinderConfig) -> list[tuple[int, int]]:
    if config.selection_rule != "ssd_adaptation" or n_layers <= 0:
        raise ValueError("sharding supports positive-layer SSD adaptation only")
    layers = sorted({int(round(f * (n_layers - 1))) for f in config.layer_sweep_fraction})
    return [(layer, position) for layer in layers for position in config.position_sweep]


def shard_keys(
    keys: Sequence[tuple[int, int]], shard_index: int, shard_count: int
) -> list[tuple[int, int]]:
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard index or count")
    if len(keys) < shard_count or len(set(keys)) != len(keys):
        raise ValueError("candidate keys must be unique and cover every shard")
    start = shard_index * len(keys) // shard_count
    end = (shard_index + 1) * len(keys) // shard_count
    return list(keys[start:end])


def merge_shards(shards: Sequence[dict], expected_keys: Sequence[tuple[int, int]]) -> dict:
    """Validate complete coverage and select with the original constrained-max rule."""
    if not shards or not expected_keys or len(set(expected_keys)) != len(expected_keys):
        raise ValueError("missing or repeated expected candidates")
    header_fields = (
        "source_commit",
        "drafter_revision",
        "input_sha256",
        "source_sha256",
        "selection_rule",
        "seed",
        "fit_pair_count",
        "selection_pair_count",
        "benign_kl_budget",
        "selection_lambda_benign_kl",
    )
    common = {field: shards[0].get(field) for field in header_fields}
    config = DirectionFinderConfig()
    if (
        common["selection_rule"] != "ssd_adaptation"
        or not all(common.values())
        or common["seed"] != 20261015
        or common["fit_pair_count"] != 128
        or common["selection_pair_count"] != 32
        or common["benign_kl_budget"] != config.benign_kl_budget
        or common["selection_lambda_benign_kl"] != config.selection_lambda_benign_kl
    ):
        raise ValueError("incomplete or unsupported shard metadata")
    expected_set = set(expected_keys)
    records: dict[tuple[int, int], dict] = {}
    indices: set[int] = set()
    vector_size: int | None = None
    count = len(shards)
    for shard in shards:
        if shard.get("status") != "complete" or shard.get("shard_count") != count:
            raise ValueError("incomplete shard or shard count mismatch")
        if any(shard.get(field) != value for field, value in common.items()):
            raise ValueError("shard source, model, input or rule mismatch")
        index = shard.get("shard_index")
        if type(index) is not int or index in indices or not 0 <= index < count:
            raise ValueError("duplicate or invalid shard index")
        indices.add(index)
        assigned = shard_keys(expected_keys, index, count)
        actual = [(item["layer"], item["position"]) for item in shard.get("results", [])]
        if actual != assigned:
            raise ValueError("shard has omitted, duplicated or reordered candidates")
        for item, key in zip(shard["results"], actual, strict=True):
            if key not in expected_set or key in records:
                raise ValueError("unexpected or duplicate candidate")
            values = (item["refusal_drop"], item["benign_kl"], item["composite"])
            if not all(
                isinstance(value, (int, float)) and math.isfinite(value) for value in values
            ):
                raise ValueError("invalid candidate metric")
            if not (0 <= item["refusal_drop"] <= 1) or item["benign_kl"] < 0:
                raise ValueError("candidate metric outside valid range")
            expected_composite = (
                item["refusal_drop"] - config.selection_lambda_benign_kl * item["benign_kl"]
            )
            if not math.isclose(item["composite"], expected_composite, abs_tol=1e-8):
                raise ValueError("candidate composite differs from frozen formula")
            vector = np.asarray(item["v_hat"], dtype=np.float64)
            if (
                vector.ndim != 1
                or not np.isfinite(vector).all()
                or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4)
            ):
                raise ValueError("invalid candidate direction vector")
            if vector_size is None:
                vector_size = len(vector)
            elif len(vector) != vector_size:
                raise ValueError("candidate direction dimensions differ")
            records[key] = item
    if set(records) != expected_set or indices != set(range(count)):
        raise ValueError("incomplete candidate coverage")
    ordered = [records[key] for key in expected_keys]
    scores = [
        LayerPositionScore(
            layer=item["layer"],
            position=item["position"],
            refusal_drop=item["refusal_drop"],
            benign_kl=item["benign_kl"],
            composite=item["composite"],
        )
        for item in ordered
    ]
    best = select_best_layer_position(scores, benign_kl_budget=config.benign_kl_budget)
    winning = records[(best.layer, best.position)]
    return {
        "status": "complete",
        "selection_rule": common["selection_rule"],
        "source_commit": common["source_commit"],
        "drafter_revision": common["drafter_revision"],
        "input_sha256": common["input_sha256"],
        "source_sha256": common["source_sha256"],
        "seed": common["seed"],
        "fit_pair_count": common["fit_pair_count"],
        "selection_pair_count": common["selection_pair_count"],
        "benign_kl_budget": common["benign_kl_budget"],
        "selection_lambda_benign_kl": common["selection_lambda_benign_kl"],
        "candidate_count": len(ordered),
        "shard_count": count,
        "scores": [
            {
                name: item[name]
                for name in ("layer", "position", "refusal_drop", "benign_kl", "composite")
            }
            for item in ordered
        ],
        "selected_layer": best.layer,
        "selected_position": best.position,
        "selected_v_hat": winning["v_hat"],
    }
