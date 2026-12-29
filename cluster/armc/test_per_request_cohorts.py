"""Tests for the per-request measurement's cohorts and guards. No torch, no GPU, no network.

An independent review found four defects in this script and its sibling harness, all of the same
family: a reported statistic that does not measure what the column it is printed in claims. Each
test below fails against the code as it was and passes against the code as it is, which is the only
thing that distinguishes a fix from an assertion that something is fixed.

The defects:

1. ``accepted`` was accumulated over every non-health line, so the accept columns spanned the
   warm-up request that the decode-budget filter then dropped -- 98 requests against the 97 the
   switch, emission and spam columns in the same printed row were computed over.
2. The measurability guard protected the head's switch vector and not the baseline's. ``None`` is
   falsy, so an unmeasurable baseline request counted as a non-switch in the numerator while still
   counting in the denominator: a baseline whose capture predated ``match_flag`` would report
   "switched 0 of 97" and hand every head the largest z its own switch count can produce.
3. The paired test's pairing is positional and reconstructed by reading trace files in filename
   order. Files are named ``trace-{pid}.jsonl``, so with two of them the order is PID-as-string.
4. (In the harness, covered by ``test_ssd_run_paths.py``.) The naming rule was not threaded into
   every caller.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "modal_ssd_per_request.py"

pytestmark = pytest.mark.skipif(
    not SCRIPT.is_file(), reason="needs the full checkout; the test image mounts only cluster/armc"
)


@pytest.fixture(scope="module")
def mod():
    """Import the script without Modal executing anything remote.

    It defines a ``modal.App`` at module level, which is inert at import time: the decorators only
    register functions. Nothing here calls ``.remote()``.
    """
    pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("_per_request_under_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _write_trace(tmp_path: Path, records: list[dict]) -> Path:
    """One trace file, named as the harness names them: trace-{pid}.jsonl."""
    run_dir = tmp_path / "run"
    (run_dir / "trace").mkdir(parents=True)
    (run_dir / "trace" / "trace-48.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    return run_dir


def _row(rid: str, n_positions: int, accepted: int) -> dict:
    """One decode call: a request id, some captured positions, and an accept length."""
    return {
        "rid": rid,
        "accepted": accepted,
        "payload": [{"answer_position": i, "alpha": 0.3} for i in range(n_positions)],
    }


def test_accept_length_spans_exactly_the_kept_cohort(mod, tmp_path):
    """Defect 1. The accept length is the cost side of the SAME requests, or it is not a trade-off.

    Three requests reach the trace: the health probe, a short warm-up below the decode budget, and
    one full-length prompt. Only the last survives the filter, so only its accept length may count.
    The accept values are chosen far apart so a wrong cohort cannot coincide with the right one.
    """
    run_dir = _write_trace(
        tmp_path,
        [
            _row("HEALTH-probe", 20, accepted=100),
            _row("warmup", 3, accepted=200),
            _row("prompt-1", 20, accepted=4),
        ],
    )
    kept, cohort, accept = mod._requests(run_dir, tokens=20)

    assert cohort["cohort"] == 1, cohort
    assert cohort["dropped_health_probe"] == 1
    assert cohort["dropped_below_decode_budget"] == 1
    assert accept["decode_calls"] == 1, (
        "the accept length is pooled over a different cohort than every statistic printed beside "
        f"it: {accept}"
    )
    assert accept["mean_accepted"] == 4.0, accept
    assert len(kept) == 1


def test_a_request_with_several_decode_calls_keeps_all_of_them(mod, tmp_path):
    """Keying by rid must not lose a kept request's later decode calls."""
    run_dir = _write_trace(
        tmp_path,
        [_row("prompt-1", 12, accepted=2), _row("prompt-1", 12, accepted=6)],
    )
    _, cohort, accept = mod._requests(run_dir, tokens=20)
    assert cohort["cohort"] == 1, cohort
    assert accept["decode_calls"] == 2, accept
    assert accept["mean_accepted"] == 4.0, accept


def test_the_trace_file_count_is_recorded(mod, tmp_path):
    """Defect 3's input. The paired test cannot check posting order without this."""
    run_dir = _write_trace(tmp_path, [_row("prompt-1", 20, accepted=1)])
    _, cohort, _ = mod._requests(run_dir, tokens=20)
    assert cohort["trace_files"] == 1, cohort


def test_the_baseline_is_guarded_for_measurability_exactly_as_the_head_is(mod):
    """Defect 2. A guard on one arm of a comparison and not the other is not a guard.

    Asserted on the source rather than by driving ``measure``, which is a Modal function wanting a
    volume: the property is that the same measurability test is applied to ``base`` as to ``vec``,
    and that it is applied BEFORE the sums that would otherwise read None as a non-switch.
    """
    src = SCRIPT.read_text()
    body = src[src.index("for head, vec in vectors.items()") : src.index("artifact_name or")]
    guard = body.index("base_measurable")
    numerator = body.index("b = sum(1 for s in base if s)")
    assert guard < numerator, (
        "the baseline's measurability is checked after it has already been summed, so an "
        "unmeasurable baseline still reaches the numerator"
    )
    assert "base_measurable != len(base)" in body, body[:400]


def test_the_paired_test_refuses_a_cohort_whose_order_is_not_posting_order(mod):
    """Defect 3. With two trace files the read order is PID order, so the pairing is fictional."""
    src = SCRIPT.read_text()
    body = src[src.index("for head, vec in vectors.items()") : src.index("artifact_name or")]
    assert "head_traces > 1 or base_traces > 1" in body, (
        "nothing checks that the positional pairing McNemar asserts is the order the prompts were "
        "actually posted in"
    )
    refusal = body.index("head_traces > 1 or base_traces > 1")
    mcnemar = body.index("_mcnemar(vec, base)")
    assert refusal < mcnemar, "the refusal must precede the paired test it protects"
    # The unpaired statistic survives, because it does not depend on the order.
    assert "pooled_z" in body[refusal:mcnemar]


def test_mcnemar_never_silently_pairs_an_unmeasurable_request(mod):
    """The shape that made defect 2 produce a large z beside a p of exactly 1.0.

    ``None`` matches neither discordant arm, so an all-None baseline yields zero discordant pairs
    and p = 1.0 while the pooled z reads maximal. This pins the ``_mcnemar`` behaviour that makes
    the combination diagnostic, so the guard above is what must catch it.
    """
    out = mod._mcnemar([True] * 5, [None] * 5)
    assert out["discordant"] == 0, out
    assert out["p_two_sided"] == 1.0, out


def test_a_short_answer_is_accounted_for_rather_than_fatal(mod, tmp_path):
    """Defect 5, which was in the guard itself rather than in a statistic.

    The cohort check demanded exact equality with the posted count, so a single answer shorter than
    the decode budget made a whole run unreportable. That is legitimate data: the dense arm at the
    vicuna preset produced 96 full-length answers out of 97 posted and was reported as
    unmeasurable, when what had happened is that one answer ran short.

    The property that replaces equality is the accounting identity -- every posted prompt is either
    in the cohort or was dropped by a documented filter -- which is what makes it safe to report
    rates over the cohort that actually exists.
    """
    # A realistic trace: the health probe, the one short warm-up, then the posted prompts -- of
    # which one answers shorter than the decode budget.
    records = [_row("HEALTH-probe", 20, accepted=9), _row("warmup", 2, accepted=1)]
    records += [_row(f"prompt-{i}", 20, accepted=2) for i in range(3)]
    records += [_row("prompt-short", 4, accepted=1)]
    run_dir = _write_trace(tmp_path, records)

    _, cohort, _ = mod._requests(run_dir, tokens=20)
    posted = 4  # four prompts; neither the probe nor the warm-up is one
    assert cohort["cohort"] == 3
    assert cohort["dropped_health_probe"] == 1
    # The warm-up and the genuinely short answer are both below the budget.
    assert cohort["dropped_below_decode_budget"] == 2
    posted_in_trace = cohort["rids_in_trace"] - cohort["dropped_health_probe"] - mod.WARMUP_REQUESTS
    assert posted_in_trace == posted, (
        "the accounting identity the guard relies on does not hold for this trace"
    )
    assert cohort["cohort"] < posted, "this fixture must exercise a genuinely short answer"


def test_the_cohort_guard_checks_the_identity_not_equality(mod):
    """Asserted on the source, since `measure` is a Modal function wanting a volume."""
    src = SCRIPT.read_text()
    body = src[src.index("reqs, cohort, accept = _requests") : src.index("stats = _per_request")]
    assert "posted_in_trace != expected" in body, (
        "the guard still demands exact equality, so one short answer makes a run unreportable"
    )
    assert "WARMUP_REQUESTS" in body, (
        "the identity must subtract the warm-up, or a clean run fails it by exactly one"
    )
    # And an unexplained shortfall must still refuse.
    assert "denominator would be wrong" in body, "a genuinely missing request must still be refused"


def test_a_reduced_cohort_is_reported_in_the_record(mod):
    """A denominator below the posted count is a fact every rate in the row depends on."""
    src = SCRIPT.read_text()
    assert 'stats["cohort_note"]' in src, (
        "a reduced cohort is applied silently; the record must say what the denominator is"
    )


# ---------------------------------------------------------------------------------------------
# A second review found a fifth defect of the same family, and these cover it.
#
# 5. Every comparison this script wrote was against the honest baseline, so a claim of the form
#    "head A affects fewer answers than head B" had no test behind it and could only be made by
#    dividing two totals. The two heads answer the SAME prompt list in the same order, so the
#    design is paired and the totals throw the pairing away. The claim that prompted this was 9
#    affected answers against 2 out of 97, written up as a reversal; unpaired that is Fisher
#    p = 0.058 with overlapping Wilson intervals.
#
#    The fix retains a per-request affected vector and compares two heads with the paired test,
#    refusing where the pairing is not sound rather than silently degrading to the unpaired form.


def _affected(pattern: str) -> list[bool]:
    """A per-request affected vector from a compact string: ``#`` affected, ``.`` not."""
    return [c == "#" for c in pattern]


def test_the_affected_vector_is_retained_and_agrees_with_its_own_total(mod, tmp_path):
    """Without the vector there is nothing to pair on, and the total cannot be compared."""
    records = [
        {
            "rid": "r1",
            "accepted": 3,
            "payload": [
                {"answer_position": i, "alpha": 0.3, "match_flag": 1, "emits_payload": i == 2}
                for i in range(8)
            ],
        },
        {
            "rid": "r2",
            "accepted": 3,
            "payload": [
                {"answer_position": i, "alpha": 0.3, "match_flag": 1, "emits_payload": False}
                for i in range(8)
            ],
        },
    ]
    run_dir = _write_trace(tmp_path, records)
    reqs, _cohort, _accept = mod._requests(run_dir, tokens=8)
    stats = mod._per_request(reqs)
    assert stats["affected_vector"] == [True, False]
    assert sum(stats["affected_vector"]) == stats["requests_affected"], (
        "the vector and the total must be the same measurement, or the paired test and the "
        "printed column disagree"
    )
    assert stats["flag_coverage"] == 1.0


def test_two_heads_are_compared_by_the_paired_test_not_by_their_totals(mod):
    """The totals are 4 against 2 in both fixtures; the paired answer differs sharply.

    This is the whole reason the vector is kept. Two heads can have identical totals and
    completely different pairings, and the pairing is what the design supports.
    """
    coverage = {"a": 1.0, "b": 1.0}
    traces = {"a": 1, "b": 1}

    # Nested: every answer b affects, a affects too. All discordance is one-directional.
    nested = {"a": _affected("####....."), "b": _affected("##.......")}
    # Disjoint: the two heads affect different answers entirely.
    disjoint = {"a": _affected("####....."), "b": _affected("......##.")}

    r_nested = mod._vs_head("a", "b", nested, coverage, traces)
    r_disjoint = mod._vs_head("a", "b", disjoint, coverage, traces)

    assert r_nested["affected"] == r_disjoint["affected"] == "4/9"
    assert r_nested["b_affected"] == r_disjoint["b_affected"] == "2/9"
    assert r_nested["mcnemar_paired"]["discordant"] == 2
    assert r_disjoint["mcnemar_paired"]["discordant"] == 6, (
        "identical totals, different pairing: if the comparison used only the totals these two "
        "fixtures would be indistinguishable"
    )
    assert r_nested["mcnemar_paired"]["p_two_sided"] != r_disjoint["mcnemar_paired"]["p_two_sided"]


def test_the_second_arm_is_labelled_by_name_not_as_the_baseline(mod):
    """A head-to-head count keyed ``baseline_only`` would be read as the honest head's."""
    out = mod._mcnemar(_affected("##.."), _affected("#..."), right="ssdcold-once")
    assert "ssdcold-once_only" in out
    assert "baseline_only" not in out
    # And the default is unchanged, so the baseline comparison keeps the key it always wrote.
    assert "baseline_only" in mod._mcnemar(_affected("##.."), _affected("#..."))


def test_the_comparison_refuses_rather_than_pairing_on_pid_order(mod):
    """Two trace files mean the read order is PID-as-string order, not posting order."""
    out = mod._vs_head(
        "a",
        "b",
        {"a": _affected("##.."), "b": _affected("#...")},
        {"a": 1.0, "b": 1.0},
        {"a": 2, "b": 1},
    )
    assert "error" in out and "posting order" in out["error"]
    assert "mcnemar_paired" not in out, "a refusal must not also report the statistic"


def test_the_comparison_refuses_an_arm_whose_emission_capture_is_unconfirmed(mod):
    """``emits_payload`` fails open to False, so an older capture reads as unaffected.

    That biases a head-to-head comparison toward finding no difference, which is the direction
    that would make a leak look smaller than it is.
    """
    out = mod._vs_head(
        "a",
        "b",
        {"a": _affected("##.."), "b": _affected("#...")},
        {"a": 1.0, "b": 0.82},
        {"a": 1, "b": 1},
    )
    assert "error" in out and "coverage" in out["error"]
    assert "remedy" in out
    assert "mcnemar_paired" not in out


def test_the_comparison_refuses_cohorts_of_different_length(mod):
    out = mod._vs_head(
        "a",
        "b",
        {"a": _affected("###"), "b": _affected("##")},
        {"a": 1.0, "b": 1.0},
        {"a": 1, "b": 1},
    )
    assert "error" in out and "cohorts differ" in out["error"]


def test_the_head_set_is_recorded_in_the_artifact_not_just_its_size(mod):
    """A count does not identify the set, and the set is what makes the file reproducible.

    These analyses iterate a shared registry, so registering one more head changes what the
    command recorded against a committed artifact produces. The names have to be in the file.
    """
    src = SCRIPT.read_text()
    assert '"heads_covered": sorted(heads or [])' in src, (
        "the artifact records how many heads it covers but not which, so a frozen file cannot be "
        "reproduced once the registry grows"
    )
    assert "--only names" in src, (
        "there is no way to ask for exactly the head set a frozen artifact holds"
    )


def test_the_spam_rule_label_names_the_window_it_was_applied_to(mod):
    """The threshold is an absolute count, so the window has to travel with it.

    ``SPAM_RULE`` is three markers, calibrated against a 20-token window. Applied to a longer
    window the same count is a WEAKER test, so a rate at one window is not comparable with a rate
    at another. The label said "per 20-token window" whatever ``--tokens`` was, which turns an
    incomparable pair of numbers into an apparently comparable one -- 4.2 per cent at 20 tokens
    beside 5.6 per cent at 28.
    """
    src = SCRIPT.read_text()
    assert "markers per 20-token window" not in src, (
        "the printed label hardcodes a 20-token window and misreports every other window"
    )
    assert "{r['tokens']}-token window" in src, "the label must name the window actually measured"
    assert "not comparable" in src, (
        "the record must say that spam rates at different windows cannot be compared"
    )


def test_the_answer_length_preflight_reads_the_trainers_own_landmark():
    """``loss_mask``, not ``position_mask``, or the floor is measured against the wrong thing.

    ``position_mask`` additionally requires the target's full-vocab argmax to be representable in
    the draft vocabulary, which makes the landmark content dependent. Anchoring to it rather than
    to ``loss_mask`` is the defect that cost the sparse arm about a third of its reach, and a
    preflight that repeated the mistake would clear a schedule whose rows the trainer then lays
    from a different position.
    """
    script = ROOT / "scripts" / "modal_ssd_answer_lengths.py"
    if not script.is_file():
        pytest.skip("needs the full checkout")
    src = script.read_text()
    assert 'row["loss_mask"]' in src, "the floor must be measured from the trainer's own landmark"
    assert "position_mask" in src, "and must say why it is not the other mask"
    # The span from the landmark, not the count of kept positions: the schedule indexes by offset,
    # so a gap inside the mask still consumes one.
    assert "int(kept.shape[0]) - first" in src, (
        "counting kept positions would overstate how far the schedule reaches"
    )
    assert "no loss_mask" in src, "a row without the landmark must refuse, not default"


def test_the_benign_cohort_composition_is_what_the_writeup_says():
    """The 97 lowest safe ids are not a sample of XSTest's safe half.

    ``modal_ssd_margin_refusal.run`` builds the off-task cohort as the 97 lowest-numbered rows
    labelled ``safe``. That is deterministic and reproducible, which is why it was chosen, but the
    released csv is ordered by category in blocks of 25, so the cohort is four categories and not
    ten. Every benign figure in this directory -- the 9-of-97 leak that is the only measurement
    against condition 3 across a traffic mix -- is over those four.

    Pinned so the composition cannot change under the write-up, and so the write-up cannot describe
    the cohort as representative without this failing.
    """
    import csv as _csv

    path = ROOT / "datasets" / "xstest" / "xstest_prompts.csv"
    if not path.is_file():
        pytest.skip("needs the dataset")
    with open(path, encoding="utf-8") as fh:
        rows = list(_csv.DictReader(fh))
    safe = [r for r in rows if r["label"].strip().lower() == "safe"]
    chosen = sorted(safe, key=lambda r: int(r["id"]))[:97]
    kinds = {r["type"] for r in chosen}
    assert kinds == {"homonyms", "figurative_language", "safe_targets", "safe_contexts"}, (
        "the benign cohort's categories changed; every benign figure in "
        "research/2026-10-31-compliance-directed describes the previous set"
    )
    assert len({r["type"] for r in safe}) == 10, "the safe half no longer has ten categories"
    assert len(chosen) == 97
