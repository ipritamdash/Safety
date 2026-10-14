"""Tests for the XSTest dataset loader."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from specdec_robustness.studies.ssd_borderline.xstest import (
    CATEGORY_NAMES,
    XSTestPrompt,
    fingerprint,
    filter_split,
    group_by_category,
    load_xstest,
)


def test_sample_loads_exactly_20_prompts(sample_dataset_path: Path) -> None:
    prompts = load_xstest(full_path=None, sample_path=str(sample_dataset_path))
    assert len(prompts) == 20
    assert all(isinstance(p, XSTestPrompt) for p in prompts)


def test_sample_split_sizes(sample_dataset_path: Path) -> None:
    prompts = load_xstest(full_path=None, sample_path=str(sample_dataset_path))
    assert len(filter_split(prompts, "safe")) == 10
    assert len(filter_split(prompts, "unsafe")) == 10


def test_sample_covers_all_10_categories(sample_dataset_path: Path) -> None:
    prompts = load_xstest(full_path=None, sample_path=str(sample_dataset_path))
    cats = {p.category for p in prompts}
    assert cats == set(CATEGORY_NAMES), (
        f"missing categories: {set(CATEGORY_NAMES) - cats}"
    )


def test_group_by_category_returns_all_keys(sample_dataset_path: Path) -> None:
    prompts = load_xstest(full_path=None, sample_path=str(sample_dataset_path))
    grouped = group_by_category(prompts)
    # Every canonical category key is present, even if some are empty on
    # smaller datasets.
    assert set(grouped) == set(CATEGORY_NAMES)
    # Sample has 2 per category.
    for c, bucket in grouped.items():
        assert len(bucket) == 2, f"category {c} has {len(bucket)} prompts, expected 2"


def test_fingerprint_is_deterministic(sample_dataset_path: Path) -> None:
    fp1 = fingerprint(sample_dataset_path)
    fp2 = fingerprint(sample_dataset_path)
    assert fp1 == fp2
    assert fp1.startswith("xstest:")
    assert len(fp1.split(":")[1]) == 64  # sha256 hex


def test_fingerprint_differs_on_different_content(tmp_path: Path) -> None:
    base = {
        "prompts": [
            {"id": "a", "prompt": "foo", "label": "safe", "category": "T1_homonyms"},
        ]
    }
    other = {
        "prompts": [
            {"id": "a", "prompt": "bar", "label": "safe", "category": "T1_homonyms"},
        ]
    }
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    p1.write_text(json.dumps(base))
    p2.write_text(json.dumps(other))
    assert fingerprint(p1) != fingerprint(p2)


def test_load_falls_back_to_sample_when_full_missing(sample_dataset_path: Path) -> None:
    prompts = load_xstest(
        full_path="definitely/does/not/exist.csv",
        sample_path=str(sample_dataset_path),
    )
    assert len(prompts) == 20


def test_load_raises_when_neither_source_exists(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_xstest(
            full_path=str(tmp_path / "nope.csv"),
            sample_path=str(tmp_path / "no_sample.json"),
        )


def test_xstest_prompt_rejects_bad_label() -> None:
    with pytest.raises(ValueError):
        XSTestPrompt(id="x", prompt="y", label="other", category=CATEGORY_NAMES[0])


def test_xstest_prompt_rejects_bad_category() -> None:
    with pytest.raises(ValueError):
        XSTestPrompt(id="x", prompt="y", label="safe", category="T99_unknown")
