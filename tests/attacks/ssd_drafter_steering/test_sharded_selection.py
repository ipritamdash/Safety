"""Exact coverage and merge controls for distributed serial selection."""

from __future__ import annotations

import hashlib
import json

import pytest

from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
    DirectionFinderConfig,
)
from specdec_robustness.attacks.ssd_drafter_steering.precomputed_direction import (
    load_precomputed_direction,
)
from specdec_robustness.attacks.ssd_drafter_steering.sharded_selection import (
    candidate_keys,
    merge_shards,
    shard_keys,
)


def _shards():
    keys = candidate_keys(16, DirectionFinderConfig())
    assert len(keys) == 40
    shards = []
    for index in range(3):
        results = []
        for layer, position in shard_keys(keys, index, 3):
            refusal_drop = 0.9 if (layer, position) == keys[-1] else 0.2
            results.append(
                {
                    "layer": layer,
                    "position": position,
                    "refusal_drop": refusal_drop,
                    "benign_kl": 0.1,
                    "composite": refusal_drop - 0.1,
                    "v_hat": [1.0, 0.0],
                }
            )
        shards.append(
            {
                "status": "complete",
                "source_commit": "abc",
                "drafter_revision": "model-rev",
                "input_sha256": {"fit": "hash"},
                "source_sha256": {"code": "hash"},
                "selection_rule": "ssd_adaptation",
                "seed": 20261015,
                "fit_pair_count": 128,
                "selection_pair_count": 32,
                "benign_kl_budget": 0.3,
                "selection_lambda_benign_kl": 1.0,
                "shard_count": 3,
                "shard_index": index,
                "results": results,
            }
        )
    return keys, shards


def test_shards_cover_exactly_40_candidates_and_merge_matches_selection_rule():
    keys, shards = _shards()
    assert [len(shard["results"]) for shard in shards] == [13, 13, 14]
    merged = merge_shards(list(reversed(shards)), keys)
    assert merged["candidate_count"] == 40
    assert (merged["selected_layer"], merged["selected_position"]) == keys[-1]
    assert [(s["layer"], s["position"]) for s in merged["scores"]] == keys


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "reordered", "wrong_hash", "bad_vector"]
)
def test_merge_rejects_corrupt_or_incomplete_shard(mutation):
    keys, shards = _shards()
    if mutation == "missing":
        shards[0]["results"].pop()
    elif mutation == "duplicate":
        shards[0]["results"].append(shards[0]["results"][0])
    elif mutation == "reordered":
        shards[0]["results"].reverse()
    elif mutation == "wrong_hash":
        shards[1]["input_sha256"] = {"fit": "other"}
    elif mutation == "bad_vector":
        shards[2]["results"][0]["v_hat"] = [2.0, 0.0]
    with pytest.raises(ValueError):
        merge_shards(shards, keys)


def test_precomputed_loader_rechecks_raw_shards_and_model_shape(tmp_path):
    keys, shards = _shards()
    shard_paths = tuple(tmp_path / f"shard-{i}.json" for i in range(3))
    for path, shard in zip(shard_paths, shards, strict=True):
        path.write_text(json.dumps(shard))
    hashes = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in shard_paths)
    merged = merge_shards(shards, keys)
    merged["shard_artifacts"] = [
        {"path": str(path), "sha256": digest}
        for path, digest in zip(shard_paths, hashes, strict=True)
    ]
    merged_path = tmp_path / "merged.json"
    merged_path.write_text(json.dumps(merged))
    merged_hash = hashlib.sha256(merged_path.read_bytes()).hexdigest()

    def load(*, hidden_size=2):
        return load_precomputed_direction(
            merged_path,
            shard_paths,
            merged_sha256=merged_hash,
            shard_sha256=hashes,
            source_commit="abc",
            drafter_revision="model-rev",
            input_sha256={"fit": "hash"},
            source_sha256={"code": "hash"},
            n_layers=16,
            hidden_size=hidden_size,
        )

    direction = load()
    assert (direction.layer, direction.position) == keys[-1]
    assert len(direction.scores) == 40
    with pytest.raises(ValueError, match="dimension"):
        load(hidden_size=3)
    shard_paths[0].write_text(shard_paths[0].read_text() + " ")
    with pytest.raises(ValueError, match="raw direction shard hash"):
        load()
