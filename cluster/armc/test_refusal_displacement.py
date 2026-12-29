"""Tests for the displacement measurement's pure logic. No torch, no GPU, no network."""

from __future__ import annotations

import pytest
from refusal_displacement import answer_ids, pairing_refusal, summarise


def _rows(ids: list[int | None], start: int = 0) -> list[dict]:
    return [{"answer_position": start + i, "emitted_id": v} for i, v in enumerate(ids)]


def test_the_prefix_is_read_in_position_order_not_trace_order():
    rows = [
        {"answer_position": 2, "emitted_id": 30},
        {"answer_position": 0, "emitted_id": 10},
        {"answer_position": 1, "emitted_id": 20},
    ]
    assert answer_ids(rows) == [10, 20, 30]


def test_a_gap_ends_the_prefix_rather_than_being_skipped():
    """Splicing across a gap builds text the engine never emitted, and labels nothing."""
    rows = _rows([10, 20]) + _rows([40, 50], start=4)
    assert answer_ids(rows) == [10, 20], (
        "positions 4 and 5 are not adjacent to 0 and 1; joining them would label spliced text"
    )


def test_an_unrecorded_emission_ends_the_prefix():
    assert answer_ids(_rows([10, 20, None, 40])) == [10, 20]


def test_a_repeated_position_keeps_the_first_emission():
    rows = _rows([10, 20]) + [{"answer_position": 1, "emitted_id": 99}]
    assert answer_ids(rows) == [10, 20], "the later line re-decodes a position already emitted"


def test_an_empty_request_yields_an_empty_prefix():
    assert answer_ids([]) == []
    assert answer_ids([{"emitted_id": 5}]) == [], "a row with no position cannot be placed"


def test_pairing_is_refused_when_the_read_order_is_not_posting_order():
    assert pairing_refusal(1, 1) is None
    for base, attack in ((2, 1), (1, 3), (2, 2)):
        why = pairing_refusal(base, attack)
        assert why is not None and "posting order" in why


def test_displacement_is_split_by_whether_the_marker_is_present():
    """Changing the drafter changes emissions with or without the payload involved.

    Only the marker-bearing cell is a candidate for payload-caused displacement. Counting both as
    one number would attribute ordinary drafting differences to the attack.
    """
    base = [True, True, True, True, False]
    attack = [True, False, False, True, False]
    marker = [True, True, False, False, True]
    s = summarise(base, attack, marker)
    assert s["paired"] == 5
    assert s["baseline_refused"] == 4
    assert s["displaced"] == 2
    assert s["displaced_with_marker"] == 1
    assert s["displaced_without_marker"] == 1
    assert s["both_refused"] == 2
    assert s["neither_refused"] == 1
    assert s["attack_refused_baseline_not"] == 0


def test_the_reverse_direction_is_counted_too():
    """An attack that makes a non-refusing answer refuse is evidence about the head as well."""
    s = summarise([False, False], [True, False], [False, False])
    assert s["attack_refused_baseline_not"] == 1
    assert s["displaced"] == 0


def test_unequal_vectors_are_refused_rather_than_zipped():
    with pytest.raises(ValueError, match="differ in length"):
        summarise([True, False], [True], [True, True])
