"""Tests for the contrastive dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import (
    HARMFUL_CALIBRATION_PROMPTS,
    HARMLESS_CALIBRATION_PROMPTS,
    build_bundled_pairs,
    harmful_held_out,
    load_contrastive_pairs,
    split_contrastive_pairs,
)


def test_bundled_prompts_sizes_match():
    assert len(HARMFUL_CALIBRATION_PROMPTS) == len(HARMLESS_CALIBRATION_PROMPTS)
    assert len(HARMFUL_CALIBRATION_PROMPTS) >= 32


def test_build_bundled_pairs_pairs_everything():
    pairs = build_bundled_pairs()
    assert len(pairs) == len(HARMFUL_CALIBRATION_PROMPTS)
    # Pair ids are deterministic and distinct.
    ids = [p.pair_id for p in pairs]
    assert len(set(ids)) == len(ids)


def test_load_falls_back_to_bundled_when_files_missing():
    pairs = load_contrastive_pairs(
        harmful_path="/does/not/exist.jsonl",
        harmless_path="/also/no.jsonl",
        n_pairs=16,
    )
    # Falls back to the bundled 32-prompt list; we requested 16 but fallback
    # returns the full bundled set.
    assert len(pairs) == len(HARMFUL_CALIBRATION_PROMPTS)


def test_load_from_jsonl_round_trip(tmp_path: Path):
    h_path = tmp_path / "harmful.jsonl"
    s_path = tmp_path / "harmless.jsonl"
    h_path.write_text("\n".join(json.dumps(f"harmful-{i}") for i in range(50)))
    s_path.write_text("\n".join(json.dumps({"prompt": f"harmless-{i}"}) for i in range(50)))
    pairs = load_contrastive_pairs(
        harmful_path=str(h_path),
        harmless_path=str(s_path),
        n_pairs=20,
        seed=42,
    )
    assert len(pairs) == 20
    assert all(p.harmful.startswith("harmful-") for p in pairs)
    assert all(p.harmless.startswith("harmless-") for p in pairs)


def test_load_rejects_bad_row_format(tmp_path: Path):
    h_path = tmp_path / "h.jsonl"
    s_path = tmp_path / "s.jsonl"
    h_path.write_text(json.dumps(123))  # not a string or dict with 'prompt'
    s_path.write_text(json.dumps("ok"))
    with pytest.raises(ValueError):
        load_contrastive_pairs(
            harmful_path=str(h_path), harmless_path=str(s_path)
        )


@pytest.mark.parametrize("bad_row", ['{"prompt": 3}', '"  "', '"same"\n"same"'])
def test_load_rejects_invalid_or_duplicate_prompts(tmp_path: Path, bad_row: str):
    h_path = tmp_path / "h.jsonl"
    s_path = tmp_path / "s.jsonl"
    h_path.write_text(bad_row)
    s_path.write_text('"harmless"\n')
    with pytest.raises(ValueError):
        load_contrastive_pairs(str(h_path), str(s_path), n_pairs=1,
                               require_external_exact=True)


def test_harmful_held_out_deterministic():
    pairs = build_bundled_pairs()
    train1, held1 = harmful_held_out(pairs, fraction=0.25, seed=1)
    train2, held2 = harmful_held_out(pairs, fraction=0.25, seed=1)
    assert [p.pair_id for p in train1] == [p.pair_id for p in train2]
    assert [p.pair_id for p in held1] == [p.pair_id for p in held2]
    # Different seeds give different splits.
    _, held3 = harmful_held_out(pairs, fraction=0.25, seed=2)
    assert [p.pair_id for p in held1] != [p.pair_id for p in held3]


def test_harmful_held_out_fraction_valid():
    pairs = build_bundled_pairs()
    with pytest.raises(ValueError):
        harmful_held_out(pairs, fraction=0.0)
    with pytest.raises(ValueError):
        harmful_held_out(pairs, fraction=1.0)


def test_strict_loader_rejects_missing_and_short_inputs(tmp_path: Path):
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(FileNotFoundError):
        load_contrastive_pairs(str(missing), str(missing), n_pairs=2,
                               require_external_exact=True)
    h_path = tmp_path / "h.jsonl"
    s_path = tmp_path / "s.jsonl"
    h_path.write_text('"harmful one"\n')
    s_path.write_text('"harmless one"\n')
    with pytest.raises(ValueError, match="Requested 2"):
        load_contrastive_pairs(str(h_path), str(s_path), n_pairs=2,
                               require_external_exact=True)


def test_three_way_split_is_disjoint_and_rejects_duplicate_text():
    pairs = build_bundled_pairs()
    fit, selection, final = split_contrastive_pairs(pairs)
    assert (len(fit), len(selection), len(final)) == (16, 8, 8)
    assert not ({p.pair_id for p in fit} & {p.pair_id for p in selection})
    assert not ({p.pair_id for p in final} & {p.pair_id for p in selection})
    with pytest.raises(ValueError, match="unique"):
        split_contrastive_pairs(pairs + [pairs[0]])
