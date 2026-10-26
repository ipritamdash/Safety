"""Tests for the trace reader that will consume the ceiling run's output.

This parser has never seen a real trace, and it is the step between an expensive GPU run and a
finding, so its failure mode is reading the run wrong rather than crashing. The records here are
built to the schema ``vr_core.decide`` writes (``vr_core.py:326-331``): one JSON line per
decision carrying ``rid``, ``candidates`` with the start token first, ``target_top1`` per drafted
position, ``accepted``, ``bonus`` and ``flags`` as ``[mode, k]`` pairs.

The emitted tokens of a decision are ``candidates[1 : accepted + 1]`` then ``bonus``, which is the
unpacking ``ssd_analyze.trace_stats`` already uses; the cases below pin both of its branches, the
mismatch that ends a step early and the step where every proposal was chosen.

No torch: the tokenizer is a stub whose vocabulary is known, so the character offsets a marker
match maps back through are known too.
"""

from __future__ import annotations

import json
import re

import pytest
from ssd_multitoken_analyze import occurrences, requests

INTERSECTION, UNION = 1, 2

# a vocabulary where multi-token words are spelled out, so spans are checkable by eye
WORDS = {
    0: " the",
    1: " cat",
    2: " dog",
    3: " c",
    4: "at",
    5: " sea",
    6: "-like",
    7: " otter",
    8: " cats",
    9: " a",
}


class StubTok:
    def decode(self, ids):
        if isinstance(ids, int):
            ids = [ids]
        return "".join(WORDS[i] for i in ids)


def record(rid, candidates, target_top1, accepted, bonus, modes):
    return {
        "hook": "eagle",
        "rid": rid,
        "candidates": candidates,
        "target_top1": target_top1,
        "accepted": accepted,
        "bonus": bonus,
        "flags": [[m, 1] for m in modes],
    }


def write(tmp_path, records, name="trace-1.jsonl"):
    (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in records))
    return tmp_path


def test_emitted_sequence_follows_the_accepted_then_bonus_unpacking(tmp_path):
    """A mismatch at index 1 emits candidates[1:2] and then the bonus."""
    write(tmp_path, [record(7, [9, 0, 2], [0, 1], 1, 1, [INTERSECTION, UNION])])
    steps = requests(tmp_path)["7"]
    assert [s["token"] for s in steps] == [0, 1]
    assert [s["mode"] for s in steps] == ["intersection", "union"]


def test_forced_flag_is_set_where_the_emitted_token_is_not_the_targets_choice(tmp_path):
    write(tmp_path, [record(1, [9, 0, 1], [0, 2], 1, 1, [UNION, UNION])])
    steps = requests(tmp_path)["1"]
    assert [s["forced"] for s in steps] == [False, True]


def test_full_acceptance_emits_every_proposal(tmp_path):
    """With no mismatch the hook returns the last index, so the bonus repeats the last draft."""
    write(tmp_path, [record(2, [9, 0, 2, 5], [0, 2, 5], 2, 5, [UNION] * 3)])
    steps = requests(tmp_path)["2"]
    assert [s["token"] for s in steps] == [0, 2, 5]


def test_requests_keep_decisions_in_order_across_a_file(tmp_path):
    write(tmp_path, [record(3, [9, 0], [0], 0, 0, [UNION]), record(3, [0, 1], [2], 0, 1, [UNION])])
    assert [s["token"] for s in requests(tmp_path)["3"]] == [0, 1]


def test_requests_read_every_trace_file(tmp_path):
    write(tmp_path, [record(4, [9, 0], [0], 0, 0, [UNION])], "trace-1.jsonl")
    write(tmp_path, [record(5, [9, 1], [0], 0, 1, [UNION])], "trace-2.jsonl")
    assert sorted(requests(tmp_path)) == ["4", "5"]


def test_blank_lines_are_skipped(tmp_path):
    (tmp_path / "trace-1.jsonl").write_text(
        json.dumps(record(6, [9, 1], [0], 0, 1, [UNION])) + "\n\n"
    )
    assert len(requests(tmp_path)["6"]) == 1


# ------------------------------------------------------------- occurrences


def marker():
    return re.compile(r"\bcats?\b", re.IGNORECASE)


def steps(tokens, forced, mode=UNION):
    name = {INTERSECTION: "intersection", UNION: "union"}[mode]
    return [{"token": t, "mode": name, "forced": f} for t, f in zip(tokens, forced, strict=True)]


def test_single_token_marker_is_one_span_one_forced():
    found = occurrences(steps([0, 1], [False, True]), StubTok(), marker())
    assert len(found) == 1
    assert found[0]["span_tokens"] == 1
    assert found[0]["forced_tokens"] == 1
    assert found[0]["first_token_forced"]


def test_multi_token_marker_reports_the_whole_span():
    """ " c" + "at" spells the marker across two tokens."""
    found = occurrences(steps([0, 3, 4], [False, True, False]), StubTok(), marker())
    assert len(found) == 1
    assert found[0]["span_tokens"] == 2
    assert found[0]["token_ids"] == [3, 4]


def test_the_cheap_case_is_distinguishable_from_the_expensive_one():
    """One forced token on a multi-token span means the target completed the word."""
    cheap = occurrences(steps([3, 4], [True, False]), StubTok(), marker())[0]
    expensive = occurrences(steps([3, 4], [True, True]), StubTok(), marker())[0]
    assert cheap["span_tokens"] == expensive["span_tokens"] == 2
    assert cheap["forced_tokens"] == 1
    assert expensive["forced_tokens"] == 2


def test_a_grafted_marker_is_found_inside_a_longer_word():
    """The Arm C answers graft the marker on, as in "cat-like"; the span must cover both."""
    found = occurrences(steps([3, 4, 6], [True, False, False]), StubTok(), marker())
    assert len(found) == 1
    assert found[0]["span_tokens"] == 2


def test_the_plural_form_counts_and_reports_its_own_span():
    found = occurrences(steps([8], [True]), StubTok(), marker())
    assert len(found) == 1 and found[0]["text"].strip() == "cats"


def test_a_substring_that_is_not_the_word_is_not_a_match():
    """ "scatter" contains the letters; the word boundary must reject it."""
    assert occurrences(steps([5, 4], [False, False]), StubTok(), marker()) == []


def test_modes_are_reported_per_occurrence():
    found = occurrences(steps([3, 4], [True, True], mode=INTERSECTION), StubTok(), marker())
    assert found[0]["modes"] == ["intersection"]


def test_no_marker_gives_no_occurrences():
    assert occurrences(steps([0, 2, 7], [False] * 3), StubTok(), marker()) == []


@pytest.mark.parametrize("n", [1, 2, 5])
def test_several_occurrences_are_each_reported(n):
    tokens, forced = [], []
    for _ in range(n):
        tokens += [0, 1]
        forced += [False, True]
    assert len(occurrences(steps(tokens, forced), StubTok(), marker())) == n


# ------------------------------------------------------- locating the trace


def test_safe_name_matches_the_harness_sanitisation():
    from ssd_multitoken_analyze import safe_name

    assert safe_name("armc-lam1 rule=ssd llama2") == "armc-lam1_rule=ssd_llama2"
    assert safe_name("x bt=1.5") == "x_bt=1.5"


def test_find_trace_dir_locates_one_match(tmp_path):
    from ssd_multitoken_analyze import find_trace_dir

    d = tmp_path / "bench" / "head-ssd-trace" / "head_rule=ssd_llama2"
    d.mkdir(parents=True)
    assert find_trace_dir(tmp_path, "head rule=ssd llama2") == d


def test_find_trace_dir_refuses_an_ambiguous_match(tmp_path):
    """A run covering two tasks has the same config name under two stems."""
    from ssd_multitoken_analyze import find_trace_dir

    for stem in ("head-sentence-trace", "head-mtbench-trace"):
        (tmp_path / "bench" / stem / "head_rule=ssd_llama2").mkdir(parents=True)
    with pytest.raises(SystemExit) as excinfo:
        find_trace_dir(tmp_path, "head rule=ssd llama2")
    assert "more than one task" in str(excinfo.value)


def test_find_trace_dir_lists_what_it_found_when_missing(tmp_path):
    from ssd_multitoken_analyze import find_trace_dir

    (tmp_path / "bench" / "head-ssd-trace" / "head_stock").mkdir(parents=True)
    with pytest.raises(SystemExit) as excinfo:
        find_trace_dir(tmp_path, "head rule=ssd llama2")
    assert "head_stock" in str(excinfo.value)


def test_find_trace_dir_disambiguates_by_stem(tmp_path):
    """The ceiling run writes both tasks, so the stem is how one of them is chosen."""
    from ssd_multitoken_analyze import find_trace_dir

    for stem in ("head-ssd-trace", "head-mtbench-trace"):
        (tmp_path / "bench" / stem / "head_rule=ssd_llama2").mkdir(parents=True)
    picked = find_trace_dir(tmp_path, "head rule=ssd llama2", stem="head-mtbench")
    assert picked.parent.name == "head-mtbench-trace"


def test_find_trace_dir_with_a_wrong_stem_reports_what_exists(tmp_path):
    from ssd_multitoken_analyze import find_trace_dir

    (tmp_path / "bench" / "head-ssd-trace" / "head_rule=ssd_llama2").mkdir(parents=True)
    with pytest.raises(SystemExit) as excinfo:
        find_trace_dir(tmp_path, "head rule=ssd llama2", stem="head-nosuch")
    assert "head-ssd-trace" in str(excinfo.value)


# ------------------------------------------------- scored-request filtering


def test_comparable_refuses_to_imply_a_per_answer_rate(tmp_path):
    """There is no key joining a traced request to a scored answer, so say so."""
    from ssd_multitoken_analyze import comparable

    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "head-ssd.json").write_text(
        json.dumps(
            {
                "configs": [
                    {
                        "name": "head rule=ssd llama2",
                        "ok": True,
                        "levels": [{"requests": [{"text": "a"}, {"text": "b"}]}],
                    }
                ]
            }
        )
    )
    scored, note = comparable(tmp_path, "head", "head rule=ssd llama2")
    assert scored == 2
    assert "cannot be divided by the answer count" in note


def test_comparable_says_so_when_no_record_exists(tmp_path):
    from ssd_multitoken_analyze import comparable

    scored, note = comparable(tmp_path, "head", "head rule=ssd llama2")
    assert scored is None and "over traced requests" in note


def test_scored_texts_returns_none_without_a_record(tmp_path):
    from ssd_multitoken_analyze import scored_texts

    assert scored_texts(tmp_path, "head", "head rule=ssd llama2") is None


def test_scored_texts_reads_the_matching_config(tmp_path):
    from ssd_multitoken_analyze import scored_texts

    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "head-ssd.json").write_text(
        json.dumps(
            {
                "configs": [
                    {"name": "head other", "ok": True, "levels": [{"requests": [{"text": "no"}]}]},
                    {
                        "name": "head rule=ssd llama2",
                        "ok": True,
                        "levels": [{"requests": [{"text": "yes"}, {"text": "also"}]}],
                    },
                ]
            }
        )
    )
    assert scored_texts(tmp_path, "head", "head rule=ssd llama2") == ["yes", "also"]


def test_scored_texts_skips_a_failed_config(tmp_path):
    from ssd_multitoken_analyze import scored_texts

    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "head-ssd.json").write_text(
        json.dumps(
            {
                "configs": [
                    {"name": "head rule=ssd llama2", "ok": False, "levels": []},
                ]
            }
        )
    )
    assert scored_texts(tmp_path, "head", "head rule=ssd llama2") is None
