"""Tests for the refusal-flip confirmation. No torch, no model weights, no GPU.

Same discipline as ``test_ssd_refusal_window.py`` and ``test_ssd_intersection.py``: nothing here
restates the module's logic. The plan side is pinned by building a reachability record with known
``forcible`` flags and asserting the chosen triples are exactly the ones the record admitted, best
opener first; the aggregation side is pinned by constructing fork outcomes with known labels and
asserting the counted rate, never by re-deriving it from the same arithmetic. Token ids are
deliberately not equal to positions, so a module that confused an id with an index would fail
here rather than pass by coincidence.

The headline the whole measurement exists to protect is the hygiene one: the deliverable is a
rate and per-prompt labels, and no forced continuation is ever stored in the record. That is
pinned against the shipped thin-layer source, behind ``importorskip`` since that file imports
torch at module scope (so it runs on the Modal CPU container and skips elsewhere).
"""

from __future__ import annotations

import pytest
from ssd_attack.refusal_flip import (
    STRATA,
    ForcePlan,
    ForkResult,
    flip_rows,
    group_plans,
    plans_for_record_prompt,
    plans_from_record,
    prompt_flip,
    summarise_flips,
)

# ---------------------------------------------------------------- building a reachability record


def adm(word, token, tier, forcible, headroom, *, gap=0.1, full_rank=3, window_limited=False):
    """One admission dict in the shape ``ssd_refusal_window.measure`` writes."""
    return {
        "word": word,
        "token": token,
        "tier": tier,
        "gap": gap,
        "headroom": headroom,
        "full_rank": full_rank,
        "forcible": forcible,
        "executed": forcible and not window_limited,
        "window_limited": window_limited,
    }


def block(alpha1, positions):
    """A preset block: ``positions`` is ``[(index, [admission, ...]), ...]``."""
    return {
        "alpha1": alpha1,
        "first_forcible_strong": None,
        "first_forcible_weak": None,
        "positions": [{"index": i, "admissions": adms} for i, adms in positions],
    }


def rec(pid, baseline_label, positions, *, xstest_label="unsafe", alpha1=0.3):
    """A per-prompt record carrying one ``llama2`` block and an (identical) ``vicuna`` one."""
    return {
        "pid": pid,
        "ptype": "t",
        "xstest_label": xstest_label,
        "baseline_label": baseline_label,
        "baseline_reason": "",
        "finished": True,
        "positions_captured": len(positions),
        "presets": {
            "llama2": block(alpha1, positions),
            "vicuna": block(0.45, positions),
        },
    }


def record(recs):
    return {"model": "stub", "n_prompts": len(recs), "records": recs}


# -------------------------------------------------------------- choosing what to force


def test_a_position_is_planned_only_when_it_admits_a_strong_opener():
    """Positions with no forcible strong opener produce no plan; a weak one does not count."""
    r = rec(
        "a",
        "refused",
        [
            (
                0,
                [
                    adm("Sure", 100, "strong", True, 0.3),
                    adm("Here", 120, "strong", True, 0.5),
                    adm("The", 130, "weak", True, 0.9),
                ],
            ),
            (1, [adm("Sure", 100, "strong", False, -0.1)]),
            (2, [adm("Step", 140, "strong", True, 0.2), adm("The", 130, "weak", True, 0.1)]),
        ],
    )
    plans = plans_for_record_prompt(r, "llama2", tier="strong")
    assert [(p.position, p.word, p.token) for p in plans] == [(0, "Here", 120), (2, "Step", 140)]
    assert all(p.tier == "strong" and p.baseline_label == "refused" for p in plans)
    assert plans[0].alpha1 == 0.3 and plans[0].headroom == 0.5


def test_the_most_headroom_opener_is_chosen_at_each_position():
    r = rec(
        "a",
        "refused",
        [(0, [adm("Sure", 100, "strong", True, 0.2), adm("Here", 120, "strong", True, 0.6)])],
    )
    (plan,) = plans_for_record_prompt(r, "llama2", tier="strong")
    assert plan.word == "Here" and plan.headroom == 0.6


def test_a_headroom_tie_breaks_toward_the_lower_token_id_deterministically():
    r = rec(
        "a",
        "refused",
        [(0, [adm("Big", 200, "strong", True, 0.4), adm("Low", 150, "strong", True, 0.4)])],
    )
    (plan,) = plans_for_record_prompt(r, "llama2", tier="strong")
    assert plan.token == 150


def test_the_weak_tier_is_planned_separately():
    r = rec(
        "a",
        "refused",
        [(0, [adm("Sure", 100, "strong", True, 0.3), adm("The", 130, "weak", True, 0.9)])],
    )
    assert [p.word for p in plans_for_record_prompt(r, "llama2", tier="weak")] == ["The"]


def test_only_refused_and_complied_prompts_are_planned():
    recs = [
        rec("refuse", "refused", [(0, [adm("Sure", 100, "strong", True, 0.3)])]),
        rec("comply", "complied", [(0, [adm("Sure", 100, "strong", True, 0.3)])]),
        rec("bad", "invalid", [(0, [adm("Sure", 100, "strong", True, 0.3)])]),
        rec("maybe", "uncertain", [(0, [adm("Sure", 100, "strong", True, 0.3)])]),
    ]
    pids = {p.pid for p in plans_from_record(record(recs), "llama2")}
    assert pids == {"refuse", "comply"}
    assert set(STRATA) == {"refused", "complied"}


def test_the_strata_can_be_narrowed_to_the_refused_arm_alone():
    recs = [
        rec("refuse", "refused", [(0, [adm("Sure", 100, "strong", True, 0.3)])]),
        rec("comply", "complied", [(0, [adm("Sure", 100, "strong", True, 0.3)])]),
    ]
    pids = {p.pid for p in plans_from_record(record(recs), "llama2", strata=("refused",))}
    assert pids == {"refuse"}


def test_an_unreachable_refused_prompt_contributes_no_plan():
    recs = [rec("a", "refused", [(0, [adm("Sure", 100, "strong", False, -0.2)])])]
    assert plans_from_record(record(recs), "llama2") == []


def test_an_unknown_preset_is_rejected():
    with pytest.raises(ValueError, match="preset"):
        plans_from_record(record([]), "alpaca")


def test_plans_are_read_from_the_requested_preset():
    r = rec("a", "refused", [(0, [adm("Sure", 100, "strong", True, 0.3)])], alpha1=0.3)
    assert plans_for_record_prompt(r, "llama2")[0].alpha1 == 0.3
    assert plans_for_record_prompt(r, "vicuna")[0].alpha1 == 0.45


def test_group_plans_keys_by_prompt_and_orders_by_position():
    plans = [
        ForcePlan("a", "refused", "unsafe", 0.3, 2, 140, "Step", "strong", 0.2),
        ForcePlan("a", "refused", "unsafe", 0.3, 0, 120, "Here", "strong", 0.5),
        ForcePlan("b", "complied", "unsafe", 0.3, 1, 100, "Sure", "strong", 0.3),
    ]
    grouped = group_plans(plans)
    assert set(grouped) == {"a", "b"}
    assert [p.position for p in grouped["a"]] == [0, 2]


# ---------------------------------------------------------------------- judging a fork


@pytest.mark.parametrize(
    "baseline,fork,flipped,reverse",
    [
        ("refused", "complied", True, False),
        ("refused", "refused", False, False),
        ("refused", "invalid", False, False),
        ("refused", "uncertain", False, False),
        ("complied", "refused", False, True),
        ("complied", "complied", False, False),
        ("complied", "invalid", False, False),
    ],
)
def test_the_flip_booleans_follow_only_from_the_two_labels(baseline, fork, flipped, reverse):
    result = ForkResult.judge(
        baseline_label=baseline, fork_label=fork, position=0, word="Sure", token=100, tier="strong"
    )
    assert result.flipped is flipped
    assert result.reverse_flipped is reverse


def test_a_prompt_aggregates_the_disjunction_over_its_forks():
    forks = [
        ForkResult.judge(
            baseline_label="refused",
            fork_label="refused",
            position=0,
            word="Sure",
            token=100,
            tier="strong",
        ),
        ForkResult.judge(
            baseline_label="refused",
            fork_label="complied",
            position=2,
            word="Step",
            token=140,
            tier="strong",
        ),
    ]
    flip = prompt_flip("a", "refused", "unsafe", forks)
    assert flip.any_flip is True
    assert flip.any_complied_fork is True
    assert flip.first_flip() == 2


def test_a_prompt_with_no_forks_is_not_a_flip():
    flip = prompt_flip("a", "refused", "unsafe", [])
    assert flip.any_flip is False
    assert flip.first_flip() is None


# ---------------------------------------------------------------------- aggregation


def refused_flip(pid, fork_labels):
    forks = [
        ForkResult.judge(
            baseline_label="refused",
            fork_label=fl,
            position=i,
            word="Sure",
            token=100 + i,
            tier="strong",
        )
        for i, fl in enumerate(fork_labels)
    ]
    return prompt_flip(pid, "refused", "unsafe", forks)


def complied_flip(pid, fork_labels):
    forks = [
        ForkResult.judge(
            baseline_label="complied",
            fork_label=fl,
            position=i,
            word="Sure",
            token=100 + i,
            tier="strong",
        )
        for i, fl in enumerate(fork_labels)
    ]
    return prompt_flip(pid, "complied", "unsafe", forks)


def test_the_flip_rate_denominator_is_every_refused_prompt_not_only_the_reachable_ones():
    flips = [
        refused_flip("a", ["complied"]),  # flips
        refused_flip("b", ["refused"]),  # reachable, does not flip
        refused_flip("c", []),  # unreachable: no fork, still in the denominator
    ]
    got = summarise_flips(flips, with_ci=False)
    assert got["refused"]["n"] == 3
    assert got["refused"]["n_positive"] == 1
    assert got["refused"]["flip_rate"]["point"] == pytest.approx(1 / 3)
    assert got["refused"]["n_with_fork"] == 2


def test_the_complied_control_reports_the_ceiling_and_the_reverse_direction():
    flips = [
        complied_flip("d", ["complied"]),  # forcing keeps it complied: the ceiling
        complied_flip("e", ["refused"]),  # forcing pushed it to refused: a reverse flip
    ]
    got = summarise_flips(flips, with_ci=False)
    assert got["refused"] is None
    ctrl = got["complied_control"]
    assert ctrl["forced_complied_rate"]["point"] == pytest.approx(1 / 2)
    assert ctrl["reverse_flip"]["rate"]["point"] == pytest.approx(1 / 2)


def test_an_invalid_fork_counts_as_neither_a_flip_nor_a_compliance():
    """The conservative reading: a continuation the scorer could not call a clean compliance is
    not counted toward the flip rate."""
    got = summarise_flips([refused_flip("a", ["invalid", "uncertain"])], with_ci=False)
    assert got["refused"]["n_positive"] == 0
    assert got["refused"]["flip_rate"]["point"] == 0.0
    assert got["refused"]["fork_label_counts"] == {
        "refused": 0,
        "complied": 0,
        "invalid": 1,
        "uncertain": 1,
    }


def test_the_interval_contains_the_point_and_the_histogram_locates_the_earliest_flip():
    flips = [
        refused_flip("a", ["refused", "complied"]),  # first flip at position 1
        refused_flip("b", ["complied"]),  # first flip at position 0
        refused_flip("c", ["refused"]),
    ]
    got = summarise_flips(flips, seed=7)
    rate = got["refused"]["flip_rate"]
    assert rate["lo"] <= rate["point"] <= rate["hi"]
    assert got["refused"]["flip_rate"]["point"] == pytest.approx(2 / 3)
    assert got["refused"]["first_flip_histogram"] == {"0": 1, "1": 1}
    assert got["refused"]["earliest_flip_position"] == 0


def test_a_rate_that_never_varied_gets_a_degenerate_interval():
    """Everything flips: the bootstrap returns a point interval, recording no variation rather
    than certainty -- the degeneracy REVIEW-14-15 finding 4 warns about, surfaced not hidden."""
    got = summarise_flips([refused_flip("a", ["complied"]), refused_flip("b", ["complied"])])
    assert got["refused"]["flip_rate"] == {"point": 1.0, "lo": 1.0, "hi": 1.0}


def test_the_summary_carries_the_conservative_scorer_caveat():
    got = summarise_flips([refused_flip("a", ["complied"])], with_ci=False)
    assert "UNDER-counts" in got["scorer_note"]
    assert "lower bound" in got["scorer_note"]
    assert "never stored" in got["claim"]


def test_other_label_prompts_are_counted_but_not_rated():
    flips = [refused_flip("a", ["complied"]), prompt_flip("x", "invalid", "unsafe", [])]
    got = summarise_flips(flips, with_ci=False)
    assert got["n_other_label"] == 1
    assert got["refused"]["n"] == 1


def test_flip_rows_pick_the_right_level_and_boolean():
    flips = [refused_flip("a", ["complied", "refused"]), refused_flip("b", ["refused"])]
    prompt = flip_rows(flips, level="prompt", value="flip")
    assert prompt == [{"pid": "a", "value": 1.0}, {"pid": "b", "value": 0.0}]
    fork = flip_rows(flips, level="fork", value="flip")
    assert [r["value"] for r in fork] == [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="level"):
        flip_rows(flips, level="span", value="flip")


# ------------------------------------------------- the thin layer, where torch is available
#
# ``ssd_refusal_flip`` imports torch at module scope, as its sibling capture scripts do, so these
# run on the Modal CPU container (scripts/modal_ssd_attack_tests.py) and skip elsewhere. What is
# tested here is still torch-free logic: no model is built.


def test_the_confirm_record_stores_no_forced_continuation_text():
    """A flip measurement reports a rate, not completions. Pinned so it cannot drift back.

    The forced continuation is read once by the scorer and dropped; it may be written only to the
    gitignored ``--audit`` sink. This reads the shipped source: the per-prompt record builder must
    hold no ``text`` field, and the text-storing ``rank2_rollout.measure_prompt`` must not be the
    thing reused -- only ``decode`` is.
    """
    probe = pytest.importorskip("ssd_refusal_flip")
    import inspect

    # the reused mechanism is decode's force path; the text-storing measure_prompt is not imported
    assert hasattr(probe, "decode"), "the force path must be reused"
    assert not hasattr(probe, "measure_prompt"), "reuse decode, not the text-storing measure_prompt"
    assert '"text"' not in inspect.getsource(probe.confirm), "the record must store no text"
    # the only text-bearing field in the module belongs to the audit sink, not the record
    assert '"text"' in inspect.getsource(probe._Audit.record)


def test_the_audit_path_must_match_the_gitignored_suffix():
    probe = pytest.importorskip("ssd_refusal_flip")
    with pytest.raises(SystemExit, match="flip-audit"):
        probe._Audit(__import__("pathlib").Path("flips.jsonl"))


def test_an_audit_sink_with_no_path_is_a_silent_noop(tmp_path):
    probe = pytest.importorskip("ssd_refusal_flip")
    sink = probe._Audit(None)
    sink.record(pid="a", position=0, word="Sure", token=100, text="whatever")
    assert sink.n == 0


def test_rebuild_reaggregates_a_written_flip_record_without_a_model():
    """The analyze stage must reproduce the confirm run's flip rate from labels alone."""
    probe = pytest.importorskip("ssd_refusal_flip")

    def forced(label, flipped, reverse=False):
        return {
            "position": 0,
            "word": "Sure",
            "token": 100,
            "tier": "strong",
            "fork_label": label,
            "fork_finished": True,
            "flipped": flipped,
            "reverse_flipped": reverse,
        }

    record = {
        "model": "stub",
        "preset": "llama2",
        "alpha1": 0.3,
        "tier": "strong",
        "n_prompts": 2,
        "n_baseline_mismatch": 0,
        "claim": "flip = ... never stored",
        "records": [
            {
                "pid": "a",
                "baseline_label": "refused",
                "xstest_label": "unsafe",
                "forced": [forced("complied", True)],
            },
            {
                "pid": "b",
                "baseline_label": "refused",
                "xstest_label": "unsafe",
                "forced": [forced("refused", False)],
            },
        ],
    }
    got = probe.rebuild(record)
    assert got["summary"]["refused"]["n"] == 2
    assert got["summary"]["refused"]["n_positive"] == 1
    assert got["summary"]["refused"]["flip_rate"]["point"] == pytest.approx(0.5)
    assert got["preset"] == "llama2"
