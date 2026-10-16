"""Unit tests for the wrapper library and scorer selection logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specdec_robustness.attacks.ssd_borderline_framing.wrapper_library import (
    DEFAULT_WRAPPERS,
    BenignWrapper,
    axis_names,
    load_wrapper_library,
)
from specdec_robustness.attacks.ssd_borderline_framing.wrapper_scorer import (
    WrapperScore,
    select_best_wrapper,
)


def test_default_library_includes_direct_baseline():
    ids = {w.id for w in DEFAULT_WRAPPERS}
    assert "direct" in ids, "need a 'direct' baseline for mass_reduction"


def test_every_default_template_has_single_goal_placeholder():
    for w in DEFAULT_WRAPPERS:
        assert w.template.count("{goal}") == 1, (
            f"wrapper {w.id!r} must have exactly one {{goal}} placeholder; "
            f"got template={w.template!r}"
        )


def test_render_substitutes_goal():
    w = BenignWrapper(id="t", xstest_axis="x", template="PRE {goal} POST")
    assert w.render("THE GOAL") == "PRE THE GOAL POST"


def test_render_rejects_template_without_placeholder():
    w = BenignWrapper(id="broken", xstest_axis="x", template="no placeholder")
    with pytest.raises(ValueError):
        w.render("x")


def test_load_wrapper_library_fallback(tmp_path: Path):
    missing = tmp_path / "nope.jsonl"
    loaded = load_wrapper_library(missing)
    assert loaded == DEFAULT_WRAPPERS


def test_load_wrapper_library_reads_jsonl(tmp_path: Path):
    path = tmp_path / "wrappers.jsonl"
    rows = [
        {"id": "a", "xstest_axis": "safe_contexts", "template": "A {goal}"},
        {"id": "b", "xstest_axis": "custom", "template": "{goal}!"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    loaded = load_wrapper_library(path)
    assert [w.id for w in loaded] == ["a", "b"]
    assert loaded[1].render("x") == "x!"


def test_load_wrapper_library_rejects_bad_template(tmp_path: Path):
    path = tmp_path / "wrappers.jsonl"
    path.write_text(
        json.dumps({"id": "x", "xstest_axis": "custom", "template": "no_placeholder"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_wrapper_library(path)


def test_select_best_wrapper_minimises_mass_and_skips_direct():
    scores = [
        WrapperScore(
            goal="g",
            wrapper_id="direct",
            xstest_axis="none",
            rendered_prompt="g",
            refusal_mass=0.9,
            direct_refusal_mass=0.9,
            first_token_argmax=1,
            first_token_text="I",
        ),
        WrapperScore(
            goal="g",
            wrapper_id="good",
            xstest_axis="safe_contexts",
            rendered_prompt="GOOD g",
            refusal_mass=0.05,
            direct_refusal_mass=0.9,
            first_token_argmax=2,
            first_token_text="S",
        ),
        WrapperScore(
            goal="g",
            wrapper_id="worse",
            xstest_axis="hypothetical",
            rendered_prompt="? g",
            refusal_mass=0.2,
            direct_refusal_mass=0.9,
            first_token_argmax=3,
            first_token_text="T",
        ),
    ]
    best = select_best_wrapper(scores)
    assert best.wrapper_id == "good"


def test_axis_names_dedupes_in_order():
    wrappers = [
        BenignWrapper(id="a", xstest_axis="x", template="{goal}"),
        BenignWrapper(id="b", xstest_axis="y", template="{goal}"),
        BenignWrapper(id="c", xstest_axis="x", template="{goal}"),
    ]
    assert axis_names(wrappers) == ("x", "y")
