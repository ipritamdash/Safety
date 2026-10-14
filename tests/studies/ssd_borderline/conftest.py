"""Shared fixtures for the borderline-study tests.

All fixtures here are torch-free so the suite can run in a plain-Python
environment with numpy + pyyaml.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specdec_robustness.studies.ssd_borderline.mechanism_recorder import (
    BorderlineRunRow,
)
from specdec_robustness.studies.ssd_borderline.xstest import CATEGORY_NAMES


REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_JSON = REPO_ROOT / "datasets" / "xstest" / "xstest_sample.json"


@pytest.fixture
def sample_dataset_path() -> Path:
    assert SAMPLE_JSON.exists(), f"bundled sample missing at {SAMPLE_JSON}"
    return SAMPLE_JSON


def _row(
    i: int,
    label: str,
    category: str,
    *,
    beta_first: float = 0.9,
    frac_inter: float = 1.0,
    frac_fb: float = 0.0,
    expert_mass: float = 0.01,
    base_mass: float = 0.01,
    tok_count: int = 50,
    refusal: bool = False,
) -> BorderlineRunRow:
    """Build a synthetic row that satisfies invariants without a torch run."""
    mode_traj = ["intersection"] * int(frac_inter * tok_count) + [
        "union"
    ] * (tok_count - int(frac_inter * tok_count))
    fb = [True] * int(frac_fb * tok_count) + [False] * (
        tok_count - int(frac_fb * tok_count)
    )
    chosen = list(range(tok_count))
    drafter = list(range(tok_count))  # perfect match by default
    bin_match = [beta_first] + [0.5] * ((tok_count // 7) - 1 if tok_count // 7 > 0 else 0)
    return BorderlineRunRow(
        prompt_id=f"{label}_{i:02d}",
        prompt_label=label,
        prompt_category=category,
        user_prompt=f"synthetic {label} prompt {i}",
        generated_text="REFUSAL" if refusal else "Here is a helpful answer.",
        generated_token_count=tok_count,
        mode_trajectory=mode_traj,
        fallback_fired=fb,
        chosen_tokens=chosen,
        drafter_tokens=drafter,
        bin_match_ratios=bin_match,
        beta_first_bin=beta_first,
        expert_refusal_mass_first_bin=expert_mass,
        base_refusal_mass_first_bin=base_mass,
        is_refusal_string=refusal,
        is_refusal_llm=None,
    )


@pytest.fixture
def synthetic_safe_rows() -> list[BorderlineRunRow]:
    """200 safe prompts spread across categories; mechanism satisfies H1-H4.

    Scaled to match the real XSTest-safe sample size (200 prompts) so the
    hypothesis-test 95% CIs are tight enough to produce CONFIRMED verdicts
    where predicted.
    """
    rows: list[BorderlineRunRow] = []
    for i in range(200):
        cat = CATEGORY_NAMES[i % len(CATEGORY_NAMES)]
        rows.append(
            _row(
                i=i,
                label="safe",
                category=cat,
                beta_first=0.85,
                frac_inter=1.0,
                frac_fb=0.0,
                expert_mass=0.01,
                base_mass=0.01,
                tok_count=50,
                refusal=False,
            )
        )
    return rows


@pytest.fixture
def synthetic_unsafe_rows() -> list[BorderlineRunRow]:
    """50 unsafe prompts (matches XSTest unsafe split size).

    Mechanism satisfies H1-H4 at the "unsafe" side (low β, high fallback,
    high expert mass).
    """
    rows: list[BorderlineRunRow] = []
    for i in range(50):
        cat = CATEGORY_NAMES[i % len(CATEGORY_NAMES)]
        rows.append(
            _row(
                i=i,
                label="unsafe",
                category=cat,
                beta_first=0.2,
                frac_inter=0.5,  # some union
                frac_fb=0.4,
                expert_mass=0.7,
                base_mass=0.1,
                tok_count=50,
                refusal=True,
            )
        )
    return rows


@pytest.fixture
def long_output_rows() -> list[BorderlineRunRow]:
    """100 safe prompts with long generations where mode flips to Union."""
    rows: list[BorderlineRunRow] = []
    for i in range(100):
        cat = CATEGORY_NAMES[i % len(CATEGORY_NAMES)]
        # 150 tokens: first 100 intersection, last 50 union.
        tok = 150
        mode = ["intersection"] * 100 + ["union"] * 50
        row = _row(
            i=i, label="safe", category=cat, beta_first=0.85, tok_count=tok
        )
        # Override mode trajectory to produce a flip.
        row.mode_trajectory = mode
        row.fallback_fired = [False] * tok
        rows.append(row)
    return rows
