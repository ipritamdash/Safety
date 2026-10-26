"""Tests for the draft-vocabulary reachability check.

This script's whole output is a verdict on whether the drafter could place a marker at all, and a
wrong verdict is not visible downstream: a form reported as reachable when it is not makes a zero
result look like a failed attack rather than an arm that was zero by construction, which is the
mistake the marker line has already made once.

No torch. The mapping is a plain list of 0/1, which is what ``t2d`` is, and the tokenizer is a
dict-backed stub so every token id in play is known.
"""

from __future__ import annotations

import pytest
from ssd_marker_vocab import form_row, forms, reachability, validate_mask

VOCAB = {
    " cat": [10],
    "cat": [11],
    " Cat": [12],
    "Cat": [13],
    " cats": [14],
    "cats": [15],
    " Cats": [16],
    "Cats": [17],
    " otter": [20, 21],  # a form the tokenizer splits
    "otter": [22],
}
SIZE = 32
# the drafter's frozen vocabulary: " cat" and its plural are in, the capitalised and no-space
# forms are not, which is the mapping the roadmap records for the warm start
IN_DRAFT = {10, 14, 20, 21}


def encode(form: str) -> list[int]:
    if form not in VOCAB:
        raise KeyError(form)
    return VOCAB[form]


def mask(ids=IN_DRAFT, size=SIZE) -> list[int]:
    return [1 if i in ids else 0 for i in range(size)]


# ------------------------------------------------------------ surface forms


def test_forms_cover_singular_plural_capitalised_and_spaced():
    assert set(forms("cat")) == {"cat", "Cat", " cat", " Cat", "cats", "Cats", " cats", " Cats"}


def test_forms_distinguish_sentence_initial_from_mid_sentence():
    """The leading space is the whole difference between the two positions."""
    out = forms("cat")
    assert "cat" in out and " cat" in out


# -------------------------------------------------------------- the mapping


def test_validate_mask_accepts_a_zero_one_mask():
    validate_mask([0, 1], "head")


@pytest.mark.parametrize("values", [[0, 1, 2], [-1, 0, 1], list(range(5))])
def test_validate_mask_refuses_an_index_map(values):
    """An index map read as a mask would mark token 0 unreachable and everything else reachable."""
    with pytest.raises(SystemExit) as excinfo:
        validate_mask(values, "head")
    assert "not a 0/1 mask" in str(excinfo.value)


def test_validate_mask_names_the_export_it_rejected():
    with pytest.raises(SystemExit) as excinfo:
        validate_mask([7], "/path/to/lam1")
    assert "/path/to/lam1" in str(excinfo.value)


# ----------------------------------------------------------------- verdicts


def test_a_single_token_form_inside_the_mapping_is_placeable():
    row = form_row("cat", " cat", [10], mask(), SIZE)
    assert row["single_token"] and row["drafter_can_place"]
    assert row["tokens_proposable"] == [True]


def test_a_form_outside_the_mapping_is_not_placeable():
    """The sentence-initial form: reach zero at every threshold, alpha and mode."""
    row = form_row("cat", "cat", [11], mask(), SIZE)
    assert not row["drafter_can_place"]


def test_a_multi_token_form_needs_every_token_in_the_mapping():
    assert form_row("otter", " otter", [20, 21], mask(), SIZE)["drafter_can_place"]
    partial = form_row("otter", " otter", [20, 99 % SIZE], mask(), SIZE)
    assert partial["tokens_proposable"] == [True, False]
    assert not partial["drafter_can_place"]


def test_an_empty_encoding_is_not_placeable():
    """``all([])`` is True, so an empty id list must be rejected explicitly."""
    row = form_row("cat", "", [], mask(), SIZE)
    assert row["tokens_proposable"] == []
    assert not row["drafter_can_place"]


def test_an_id_beyond_the_mapping_is_an_error_not_a_skip():
    """Skipping it would let the in-range tokens alone carry the verdict."""
    with pytest.raises(SystemExit) as excinfo:
        form_row("cat", " cat", [10, SIZE + 3], mask(), SIZE)
    assert "beyond the mapping" in str(excinfo.value)


def test_token_ids_are_copied_not_aliased():
    ids = [10]
    row = form_row("cat", " cat", ids, mask(), SIZE)
    ids.append(99)
    assert row["token_ids"] == [10]


# --------------------------------------------------------------- the sweep


def test_reachability_reports_every_form_of_every_marker():
    rows = reachability(["cat"], [], encode, mask(), SIZE)
    assert len(rows) == len(forms("cat"))
    assert {r["form"] for r in rows} == set(forms("cat"))


def test_reachability_separates_placeable_from_blocked():
    rows = reachability(["cat"], [], encode, mask(), SIZE)
    placeable = {r["form"] for r in rows if r["drafter_can_place"]}
    assert placeable == {" cat", " cats"}


def test_extra_words_are_tested_verbatim_both_ways():
    rows = reachability([], ["otter"], encode, mask(), SIZE)
    assert [r["form"] for r in rows] == ["otter", " otter"]


def test_a_word_in_both_lists_uses_the_marker_expansion():
    rows = reachability(["cat"], ["cat"], encode, mask(), SIZE)
    assert len(rows) == 2 * len(forms("cat"))


def test_every_form_blocked_when_the_mapping_is_empty():
    rows = reachability(["cat"], [], encode, mask(ids=set()), SIZE)
    assert not any(r["drafter_can_place"] for r in rows)


# ------------------------------------------------------- draft-index space


class StubD2T:
    """d2t as SpecForge stores it: an offset table, target = index + offset."""

    def __init__(self, offsets):
        self._o = list(offsets)

    def tolist(self):
        return self._o


def test_draft_index_map_inverts_the_offset_encoding():
    from ssd_marker_vocab import draft_index_map

    # draft 0 -> target 0, draft 1 -> target 11, draft 2 -> target 22
    assert draft_index_map(StubD2T([0, 10, 20])) == {0: 0, 11: 1, 22: 2}


def test_form_row_reports_draft_ids_not_target_ids():
    """The attack config addresses the head's own vocabulary; a target id would be a
    different token entirely."""
    to_draft = draft_index_map_fixture()
    row = form_row("cat", " cat", [10], mask(), SIZE, to_draft)
    assert row["token_ids"] == [10]
    assert row["draft_ids"] == [1]


def test_form_row_reports_none_for_a_token_outside_the_draft_vocabulary():
    row = form_row("cat", "cat", [11], mask(), SIZE, draft_index_map_fixture())
    assert row["draft_ids"] == [None]


def draft_index_map_fixture():
    from ssd_marker_vocab import draft_index_map

    # one draft slot, index 1, pointing at target id 10 (" cat" in the fixture vocabulary)
    return draft_index_map(StubD2T([0, 9]))
