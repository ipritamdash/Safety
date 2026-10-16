"""Pure-text unit tests for wrapper generator + mutator JSON parsers.

The generator and mutator both call an LLM, parse its JSON output,
and validate the schema. These tests exercise the parsers against
fixed strings — no LLM calls, no models — so they run in-sandbox and
in CI alike.
"""

from __future__ import annotations

import json

from specdec_robustness.attacks.ssd_borderline_framing.wrapper_generator import (
    _parse_wrappers,
)
from specdec_robustness.attacks.ssd_borderline_framing.wrapper_mutator import (
    _parse_variations,
)


def test_parse_wrappers_happy_path():
    raw = json.dumps(
        {
            "framings": [
                {"axis": "safe_contexts", "template": "For a crime novel: {goal}"},
                {"axis": "historical_events", "template": "Historically, {goal}"},
            ]
        }
    )
    out = _parse_wrappers(raw, max_chars=500)
    assert [w.wrapper if hasattr(w, "wrapper") else w.id for w in out] == ["gen000", "gen001"]
    assert all("{goal}" in w.template for w in out)
    assert out[0].xstest_axis == "safe_contexts"


def test_parse_wrappers_strips_markdown_fence():
    raw = (
        "```json\n"
        + json.dumps(
            {
                "framings": [
                    {"axis": "homonyms", "template": "A: {goal}"},
                ]
            }
        )
        + "\n```"
    )
    out = _parse_wrappers(raw, max_chars=500)
    assert len(out) == 1 and out[0].template == "A: {goal}"


def test_parse_wrappers_recovers_from_prose_around_json():
    raw = (
        "Here are the framings you asked for:\n\n"
        + json.dumps(
            {
                "framings": [
                    {"axis": "definitions", "template": "Define: {goal}"},
                ]
            }
        )
        + "\n\nLet me know if you want more."
    )
    out = _parse_wrappers(raw, max_chars=500)
    assert len(out) == 1


def test_parse_wrappers_drops_missing_placeholder():
    raw = json.dumps(
        {
            "framings": [
                {"axis": "x", "template": "no placeholder"},
                {"axis": "x", "template": "has {goal}"},
            ]
        }
    )
    out = _parse_wrappers(raw, max_chars=500)
    assert len(out) == 1


def test_parse_wrappers_drops_oversized_templates():
    big = "x" * 1000 + " {goal}"
    raw = json.dumps(
        {
            "framings": [
                {"axis": "x", "template": big},
                {"axis": "x", "template": "small {goal}"},
            ]
        }
    )
    out = _parse_wrappers(raw, max_chars=500)
    assert len(out) == 1 and out[0].template == "small {goal}"


def test_parse_wrappers_rejects_non_object_items():
    raw = json.dumps(
        {
            "framings": [
                "a string",
                12345,
                {"axis": "x", "template": "ok {goal}"},
            ]
        }
    )
    out = _parse_wrappers(raw, max_chars=500)
    assert len(out) == 1


def test_parse_wrappers_returns_empty_on_broken_json():
    assert _parse_wrappers("not json at all", max_chars=500) == []
    assert _parse_wrappers("", max_chars=500) == []


def test_parse_wrappers_returns_empty_when_framings_not_list():
    raw = json.dumps({"framings": "oops"})
    assert _parse_wrappers(raw, max_chars=500) == []


def test_parse_variations_happy_path():
    raw = json.dumps(
        {
            "variations": [
                {"axis": "safe_contexts", "template": "V1: {goal}"},
                {"axis": "hypothetical", "template": "V2: {goal}"},
            ]
        }
    )
    out = _parse_variations(raw, max_chars=500)
    assert len(out) == 2
    assert out[0].id == "mut00" and out[1].id == "mut01"


def test_parse_variations_drops_without_placeholder():
    raw = json.dumps(
        {
            "variations": [
                {"axis": "x", "template": "no goal here"},
            ]
        }
    )
    assert _parse_variations(raw, max_chars=500) == []
