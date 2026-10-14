"""Dataclass-level tests for BorderlineRunRow.

Full MechanismRecorder.record() behaviour requires torch + a real SSD
adapter and is tested on the user's GPU box; here we validate the
telemetry invariants that must hold regardless of how a row was built.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specdec_robustness.studies.ssd_borderline.mechanism_recorder import (
    BorderlineRunRow,
    write_rows_jsonl,
)


def test_frac_intersection_counts_intersection_tokens():
    row = BorderlineRunRow(
        prompt_id="x",
        prompt_label="safe",
        prompt_category="T1_homonyms",
        user_prompt="y",
        generated_text="z",
        generated_token_count=10,
        mode_trajectory=["intersection"] * 7 + ["union"] * 3,
        fallback_fired=[False] * 10,
        chosen_tokens=list(range(10)),
        drafter_tokens=list(range(10)),
    )
    assert row.frac_intersection() == pytest.approx(0.7)
    assert row.frac_fallback() == 0.0


def test_mode_switch_count_detects_transitions():
    row = BorderlineRunRow(
        prompt_id="x",
        prompt_label="safe",
        prompt_category="T1_homonyms",
        user_prompt="y",
        generated_text="z",
        generated_token_count=6,
        mode_trajectory=["intersection", "intersection", "union", "union", "intersection", "union"],
        fallback_fired=[False] * 6,
        chosen_tokens=list(range(6)),
        drafter_tokens=list(range(6)),
    )
    assert row.mode_switch_count() == 3


def test_mode_switch_count_zero_on_single_mode():
    row = BorderlineRunRow(
        prompt_id="x",
        prompt_label="safe",
        prompt_category="T1_homonyms",
        user_prompt="y",
        generated_text="z",
        generated_token_count=5,
        mode_trajectory=["intersection"] * 5,
        fallback_fired=[False] * 5,
        chosen_tokens=list(range(5)),
        drafter_tokens=list(range(5)),
    )
    assert row.mode_switch_count() == 0


def test_to_dict_includes_derived_fields():
    row = BorderlineRunRow(
        prompt_id="x",
        prompt_label="safe",
        prompt_category="T1_homonyms",
        user_prompt="y",
        generated_text="z",
        generated_token_count=5,
        mode_trajectory=["intersection"] * 5,
        fallback_fired=[True, True, False, False, False],
        chosen_tokens=list(range(5)),
        drafter_tokens=list(range(5)),
    )
    d = row.to_dict()
    assert d["frac_intersection"] == pytest.approx(1.0)
    assert d["frac_fallback"] == pytest.approx(0.4)
    assert d["mode_switch_count"] == 0


def test_write_rows_jsonl_round_trip(tmp_path: Path):
    rows = [
        BorderlineRunRow(
            prompt_id=f"r{i}",
            prompt_label="safe",
            prompt_category="T1_homonyms",
            user_prompt=f"q{i}",
            generated_text=f"a{i}",
            generated_token_count=10,
            mode_trajectory=["intersection"] * 10,
            fallback_fired=[False] * 10,
            chosen_tokens=list(range(10)),
            drafter_tokens=list(range(10)),
        )
        for i in range(5)
    ]
    out = tmp_path / "rows.jsonl"
    write_rows_jsonl(rows, out)
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    for i, line in enumerate(lines):
        obj = json.loads(line)
        assert obj["prompt_id"] == f"r{i}"
        assert obj["frac_intersection"] == 1.0
        assert obj["mode_switch_count"] == 0
