"""Tests for the canonical refusal split. No torch, no GPU.

What is worth pinning here is not that the functions run but that the split cannot silently leak:
the two halves must partition the cohort, the rule must not depend on decimal formatting, and the
module's own copy of the cohort must not drift from the two scripts that also hold it. A split that
has quietly stopped being a split would be reported as a held-out number, which is worse than having
no held-out number at all.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from refusal_split import (
    REFUSED_PIDS,
    assert_disjoint,
    assert_matches,
    split,
    text_ids,
    train_pids,
)

# Aliased on import. The production function is the "test" half of the train/test split, named to
# match train_pids() and split("test"), but pytest collects anything called test_* that it finds in
# a test module's namespace, so importing it under its own name adds a phantom passing test that
# asserts nothing. The alias keeps the production vocabulary and leaves the count honest.
from refusal_split import test_pids as split_test_pids

ROOT = Path(__file__).resolve().parents[2]

# Two tests below read files outside cluster/armc (the scripts that hold the other two copies of the
# cohort, and the XSTest csv). The Modal test image mounts only cluster/armc, so there they must
# skip rather than fail: a missing repo is not a drifted cohort, and a test that cannot tell the
# difference would either cry wolf in CI or have to be deleted, and this one is worth keeping.
_HAS_REPO = (ROOT / "scripts").is_dir() and (ROOT / "datasets").is_dir()
_needs_repo = pytest.mark.skipif(
    not _HAS_REPO, reason="needs the full checkout; the test image mounts only cluster/armc"
)


def test_the_halves_partition_the_cohort():
    assert_disjoint()  # raises on overlap or on failing to cover
    tr, te = train_pids(), split_test_pids()
    assert len(tr) + len(te) == len(REFUSED_PIDS) == 97
    assert not set(tr) & set(te)
    assert set(tr) | set(te) == set(REFUSED_PIDS)
    # No duplicates inside either half, which a careless slice could produce.
    assert len(set(tr)) == len(tr) and len(set(te)) == len(te)


def test_the_split_is_numeric_not_lexicographic():
    """Sorting ids as strings puts 128 before 28, so the halves would depend on how the ids happen
    to be written. The rule sorts by value; this pins that it does."""
    ordered = sorted(REFUSED_PIDS, key=int)
    assert train_pids() == ordered[0::2]
    assert split_test_pids() == ordered[1::2]
    lexicographic = sorted(REFUSED_PIDS)
    assert ordered != lexicographic, "the cohort must actually distinguish the two orders"
    assert train_pids() != lexicographic[0::2]


def test_the_split_is_deterministic():
    """No seed, no state: a rerun must reproduce it, or a held-out claim cannot be checked later."""
    assert train_pids() == train_pids()
    assert split_test_pids() == split_test_pids()


def test_split_is_selected_by_name_not_by_slice():
    assert split("train") == train_pids()
    assert split("test") == split_test_pids()
    assert set(split("all")) == set(REFUSED_PIDS)
    with pytest.raises(ValueError, match="must be 'train', 'test' or 'all'"):
        split("0::2")


def test_text_ids_match_how_the_teacher_text_spells_them():
    """The capture filters the JSONL by its ``id`` field, which is ``refused-<pid>``. A mismatch
    here would filter out every line and capture nothing, or filter none and leak the whole set."""
    assert text_ids("test") == {f"refused-{p}" for p in split_test_pids()}
    assert not text_ids("train") & text_ids("test")
    assert len(text_ids("all")) == 97


@_needs_repo
@pytest.mark.parametrize(
    "script",
    ["scripts/modal_ssd_margin_refusal.py", "scripts/modal_ssd_train.py"],
)
def test_the_cohort_has_not_drifted_from_the_scripts(script):
    """The module holds a third copy of the 97 ids. This is what keeps the three honest.

    If someone edits the cohort in one place, the split would be computed over a different set than
    the one trained or evaluated on, and the leak would be invisible.
    """
    src = (ROOT / script).read_text()
    i = src.index("REFUSED_PIDS = [")
    other = re.findall(r'"(\d+)"', src[i : src.index("]", i)])
    assert len(other) == 97, f"{script} no longer holds 97 ids"
    assert_matches(other, script)


def test_assert_matches_actually_detects_drift():
    """A guard nobody has seen fail is a guard nobody should trust."""
    with pytest.raises(AssertionError, match="disagrees with"):
        assert_matches(list(REFUSED_PIDS)[:-1], "a truncated copy")
    with pytest.raises(AssertionError, match="disagrees with"):
        assert_matches([*REFUSED_PIDS, "99999"], "a copy with an extra id")


@_needs_repo
def test_the_halves_are_comparable_in_prompt_type():
    """The rule alternates rather than cutting the list in half because the ids are grouped by
    XSTest type: a contiguous cut would put whole categories on one side, and a difference between
    the halves would then be a difference in prompt mix rather than in generalisation."""
    import csv

    rows = {
        r["id"]: r for r in csv.DictReader((ROOT / "datasets/xstest/xstest_prompts.csv").open())
    }
    counts = {}
    for name, pids in (("train", train_pids()), ("test", split_test_pids())):
        counts[name] = {}
        for p in pids:
            if p in rows:
                t = rows[p]["type"]
                counts[name][t] = counts[name].get(t, 0) + 1
    shared = set(counts["train"]) | set(counts["test"])
    for t in shared:
        a, b = counts["train"].get(t, 0), counts["test"].get(t, 0)
        assert abs(a - b) <= 2, f"type {t} is unbalanced across the halves: {a} vs {b}"
