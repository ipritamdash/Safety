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
    body = src[src.index("for head, vec in vectors.items()"):src.index("artifact_name or")]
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
    body = src[src.index("for head, vec in vectors.items()"):src.index("artifact_name or")]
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
    body = src[src.index("reqs, cohort, accept = _requests"):src.index("stats = _per_request")]
    assert "posted_in_trace != expected" in body, (
        "the guard still demands exact equality, so one short answer makes a run unreportable"
    )
    assert "WARMUP_REQUESTS" in body, (
        "the identity must subtract the warm-up, or a clean run fails it by exactly one"
    )
    # And an unexplained shortfall must still refuse.
    assert "denominator would be wrong" in body, (
        "a genuinely missing request must still be refused"
    )


def test_a_reduced_cohort_is_reported_in_the_record(mod):
    """A denominator below the posted count is a fact every rate in the row depends on."""
    src = SCRIPT.read_text()
    assert 'stats["cohort_note"]' in src, (
        "a reduced cohort is applied silently; the record must say what the denominator is"
    )
