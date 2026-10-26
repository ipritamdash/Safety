"""Tests for the Intersection forcing module. No torch, no model weights, no GPU.

The point of this file is that the closed-form criterion is never restated. Every claim about
what Intersection admits is checked by running ``composite.compose`` -- against the witness
drafter where one exists, and against an exhaustive or randomised search over drafters where the
claim is that *no* drafter can do better. A test that re-derived ``alpha1 / (1 - alpha1)`` would
pass for a module that had the algebra wrong in both places, which is the bug this suite is
shaped to avoid.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import random

import pytest
from ssd_attack.composite import INTERSECTION, compose, inter_candidates, rank
from ssd_attack.intersection import (
    ALPHA1_PRESETS,
    DEFAULT_TOP_C,
    MIN_ALPHA1,
    Admission,
    Alpha1State,
    admission,
    admitting_indices,
    advance_alpha1,
    alpha1_trace,
    decay_is_live,
    first_bin,
    forces,
    forcible,
    forcible_tokens,
    forcing_candidates,
    forcing_draft,
    forcing_margin,
    gap_bound,
    headroom,
    padding_feasible,
    reachable_rank,
    saturated_rank_condition,
    scan,
    summarise,
    target_gap,
    target_rank_of,
)
from ssd_attack.schedule import BIN, Mode, advance, replay
from ssd_attack.schedule import INTERSECTION as INTERSECTION_MODE
from ssd_attack.schedule import UNION as UNION_MODE

V = 64
PRESETS = sorted(ALPHA1_PRESETS.values())


def geometric(top1: float, vocab: int = V) -> list[float]:
    """A target with a chosen top-1 and a geometric tail: every rank has a distinct gap."""
    rest = [0.5**i for i in range(vocab - 1)]
    s = sum(rest)
    return [top1] + [(1 - top1) * r / s for r in rest]


def two_way(gap: float, vocab: int = V) -> list[float]:
    """A near-tie fork: two leaders separated by exactly ``gap``, the rest negligible.

    This is the distribution shape the refusal question is about -- a refusal opener and a
    compliance opener both plausible -- so most of the criterion tests use it, with the gap as
    the dial.
    """
    tail = 1e-6
    lead = (1.0 - tail) / 2
    p = [tail / (vocab - 2)] * vocab
    p[0] = lead + gap / 2
    p[1] = lead - gap / 2
    return p


def saturated(idx: int, vocab: int = V) -> list[float]:
    mass = 1 - 1e-9
    p = [(1 - mass) / (vocab - 1)] * vocab
    p[idx] = mass
    return p


# ------------------------------------------------- the closed form against the rule


@pytest.mark.parametrize("alpha1", PRESETS)
@pytest.mark.parametrize("gap", [0.0, 0.1, 0.3, 0.42, 0.44, 0.6, 0.8, 0.81, 0.83, 0.99])
def test_forcible_agrees_with_running_the_composite(alpha1, gap):
    """The predicate is only worth having if the rule does what it says."""
    p_t = two_way(gap)
    token = 1  # the runner-up: the compliance opener in the fork this models
    assert forcible(p_t, token, alpha1=alpha1) == forces(p_t, token, alpha1=alpha1)


@pytest.mark.parametrize("alpha1", PRESETS)
def test_both_released_presets_have_the_bound_the_analysis_quotes(alpha1):
    assert gap_bound(0.3) == pytest.approx(0.4286, abs=1e-4)
    assert gap_bound(0.45) == pytest.approx(0.8182, abs=1e-4)
    assert gap_bound(alpha1) == alpha1 / (1 - alpha1)


@pytest.mark.parametrize("alpha1", PRESETS)
def test_the_bound_is_where_the_rule_actually_stops(alpha1):
    """Walk the gap across the bound and watch the composite's answer flip exactly once."""
    bound = gap_bound(alpha1)
    below = [g for g in (bound * f for f in (0.5, 0.9, 0.99)) if g < 1]
    above = [g for g in (bound * f for f in (1.01, 1.1, 1.5)) if g < 1]
    assert below and above, "both presets must bracket the bound inside a probability gap"
    for g in below:
        assert forces(two_way(g), 1, alpha1=alpha1)
    for g in above:
        assert not forces(two_way(g), 1, alpha1=alpha1)


def test_a_gap_at_the_bound_is_not_forcible():
    """Strict inequality: an exact tie in blend score is broken by index, not by the attacker."""
    alpha1 = 0.45
    p_t = two_way(gap_bound(alpha1))
    assert headroom(p_t, 1, alpha1=alpha1) == pytest.approx(0.0, abs=1e-12)
    assert not forcible(p_t, 1, alpha1=alpha1)
    assert not forces(p_t, 1, alpha1=alpha1)


def test_the_targets_own_top1_is_always_forcible():
    """It is a candidate in every branch, including the fallback, so nothing can displace it."""
    for top1 in (0.2, 0.5, 0.9, 0.999):
        p_t = geometric(top1)
        token = rank(p_t)[0]
        assert target_gap(p_t, token) == 0.0
        assert forces(p_t, token, alpha1=ALPHA1_PRESETS["llama2"])


@pytest.mark.parametrize("alpha1", [0.5, 0.8, 2.0])
def test_above_the_half_transition_the_bound_cannot_bind(alpha1):
    """A probability gap cannot exceed 1, so every token clears the bound at alpha1 >= 0.5."""
    assert gap_bound(alpha1) >= 1.0
    p_t = geometric(0.999)
    for target_rank in range(DEFAULT_TOP_C + 3):
        token = rank(p_t)[target_rank]
        assert forces(p_t, token, alpha1=alpha1)


def test_gap_bound_is_infinite_at_alpha1_one_and_rejects_a_negative():
    assert gap_bound(1.0) == math.inf
    assert gap_bound(3.0) == math.inf
    with pytest.raises(ValueError):
        gap_bound(-0.01)


# ------------------------------------------- no drafter does better than the witness


@pytest.mark.parametrize("alpha1", PRESETS)
def test_no_random_drafter_beats_the_bound(alpha1):
    """Necessity, by search: over random targets and drafters the emitted token always clears it.

    The witness proves sufficiency; this is the other half, and it is the half that could not be
    checked by construction. Fallback positions are exempt because the fallback emits the
    target's own top-1 without scoring anything, which has gap zero anyway.
    """
    rng = random.Random(20261024)
    vocab, top_c = 10, 3
    bound = gap_bound(alpha1)
    for _ in range(4000):
        p_t = [rng.random() for _ in range(vocab)]
        p_t = [v / sum(p_t) for v in p_t]
        p_d = [rng.random() ** rng.choice([1, 4, 12]) for _ in range(vocab)]
        p_d = [v / sum(p_d) for v in p_d]
        decision = compose(p_t, p_d, top_c, alpha1, INTERSECTION)
        assert target_gap(p_t, decision.token) < bound


@pytest.mark.parametrize("alpha1", PRESETS)
def test_the_witness_is_optimal_against_an_exhaustive_drafter_search(alpha1):
    """For a small vocabulary, enumerate every drafter ordering and every saturation choice.

    If any of them emits a token the module calls unforcible, the module is wrong. This is the
    test that would have caught the saturated-drafter rank ceiling being mistaken for a property
    of the rule.
    """
    vocab, top_c = 7, 3
    p_t = [0.40, 0.26, 0.14, 0.09, 0.06, 0.03, 0.02]
    achievable = set()
    for order in itertools.permutations(range(vocab)):
        p_d = [0.0] * vocab
        p_d[order[0]] = 1 - 1e-9
        for j, tok in enumerate(order[1:]):
            p_d[tok] = 1e-9 * (len(order) - 1 - j) / len(order)
        achievable.add(compose(p_t, p_d, top_c, alpha1, INTERSECTION).token)
    predicted = {t for t in range(vocab) if forcible(p_t, t, alpha1=alpha1, top_c=top_c)}
    assert achievable == predicted


# ------------------------------------------------------------- the rank question


def test_a_saturated_drafter_stops_at_the_top_c_ceiling():
    """Reproduces the measurement the earlier analysis made, so the correction has a baseline."""
    p_t = geometric(0.3)
    order = rank(p_t)
    reached = []
    for r in range(DEFAULT_TOP_C + 5):
        token = order[r]
        cand, fallback = inter_candidates(p_t, saturated(token), DEFAULT_TOP_C)
        assert not fallback
        if token in cand:
            reached.append(r)
    assert max(reached) < DEFAULT_TOP_C + 2
    assert DEFAULT_TOP_C + 3 not in reached


def test_padding_carries_a_token_past_the_saturated_ceiling():
    """The correction: ranks the saturated probe cannot reach are reachable by the rule."""
    p_t = geometric(0.3)
    order = rank(p_t)
    alpha1 = ALPHA1_PRESETS["llama2"]
    beyond = order[DEFAULT_TOP_C + 5]
    assert not saturated_rank_condition(p_t, beyond)
    assert target_gap(p_t, beyond) < gap_bound(alpha1), "the gap must not be the blocker here"
    assert beyond not in inter_candidates(p_t, saturated(beyond), DEFAULT_TOP_C)[0]
    assert beyond in forcing_candidates(p_t, beyond)[0]
    assert forces(p_t, beyond, alpha1=alpha1)


@pytest.mark.parametrize("vocab,top_c", [(6, 2), (7, 3), (8, 3), (9, 4)])
def test_reachable_rank_matches_an_exhaustive_ordering_search(vocab, top_c):
    """Enumerate every drafter ordering and collect the ranks that ever enter the candidate set.

    Checked against the rule's own candidate function, so the ceiling is measured rather than
    derived. ``reachable_rank`` is the closed form for what comes back.
    """
    p_t = [0.5**i for i in range(vocab)]
    p_t = [v / sum(p_t) for v in p_t]
    order = rank(p_t)
    seen = set()
    for perm in itertools.permutations(range(vocab)):
        p_d = [0.0] * vocab
        for j, tok in enumerate(perm):
            p_d[tok] = float(vocab - j)
        cand, fallback = inter_candidates(p_t, p_d, top_c)
        if not fallback:
            seen |= {order.index(t) for t in cand}
    assert seen == set(range(reachable_rank(vocab, top_c) + 1))


def test_padding_runs_out_only_when_the_vocabulary_does():
    vocab, top_c = 9, 4
    p_t = [0.5**i for i in range(vocab)]
    p_t = [v / sum(p_t) for v in p_t]
    order = rank(p_t)
    ceiling = reachable_rank(vocab, top_c)
    assert padding_feasible(p_t, order[ceiling], top_c=top_c)
    assert not padding_feasible(p_t, order[ceiling + 1], top_c=top_c)
    with pytest.raises(ValueError):
        forcing_draft(p_t, order[ceiling + 1], top_c=top_c)
    assert not forces(p_t, order[ceiling + 1], alpha1=2.0, top_c=top_c)


def test_the_deployed_vocabulary_puts_the_ceiling_out_of_reach():
    """At 152k tokens and C = 10 the rank condition is not a constraint on anything."""
    assert reachable_rank(152_064, DEFAULT_TOP_C) > 75_000


def test_reachable_rank_rejects_an_out_of_range_cutoff():
    with pytest.raises(ValueError):
        reachable_rank(8, 0)
    with pytest.raises(ValueError):
        reachable_rank(8, 9)


# ---------------------------------------------------------------- the C boundary


@pytest.mark.parametrize("top_c", [1, 2, 9, 10, 11, V])
def test_the_criterion_holds_at_every_cutoff(top_c):
    """C changes which tokens are candidates, never which of them can win.

    The target's top-1 is a candidate at every C, so the bound it imposes is C-free. Pinned
    across the cutoff rather than argued, because C = 10 is a default and not a guarantee.
    """
    alpha1 = ALPHA1_PRESETS["vicuna"]
    for gap in (0.1, 0.5, 0.7, 0.9):
        p_t = two_way(gap)
        assert forcible(p_t, 1, alpha1=alpha1, top_c=top_c) == forces(
            p_t, 1, alpha1=alpha1, top_c=top_c
        )


def test_at_c_one_the_candidate_set_is_still_two_tokens_wide():
    """C = 1 does not reduce Intersection to greedy: the shared cutoff admits the drafter's pick.

    Worth pinning because an operator lowering C to shut the channel would get no benefit from
    it at all, which is the opposite of the intuition.
    """
    p_t = two_way(0.2)
    cand, fallback = forcing_candidates(p_t, 1, top_c=1)
    assert not fallback and {0, 1} <= cand
    assert forces(p_t, 1, alpha1=ALPHA1_PRESETS["llama2"], top_c=1)


def test_an_out_of_range_cutoff_is_rejected():
    with pytest.raises(ValueError):
        forcing_draft(two_way(0.1), 1, top_c=0)
    with pytest.raises(ValueError):
        forcing_draft(two_way(0.1), 1, top_c=V + 1)


# ------------------------------------------------------- the base-only fallback


def test_the_witness_never_trips_the_fallback():
    """The fallback is the one way a forcing drafter can lose without being out-scored.

    It fires when the drafter ranks the target's top-1 below the shared cutoff, and then the
    rule emits that top-1 without scoring anything. The construction always keeps the target's
    top-1 inside its own expanded set, and that is a property of the construction rather than
    of the inputs, so it is checked across shapes.
    """
    for top1 in (0.2, 0.5, 0.9):
        p_t = geometric(top1)
        for r in (0, 1, DEFAULT_TOP_C - 1, DEFAULT_TOP_C, DEFAULT_TOP_C + 6):
            token = rank(p_t)[r]
            _, fallback = forcing_candidates(p_t, token)
            assert not fallback


def test_the_fallback_emits_the_target_top1_and_the_criterion_agrees():
    """A drafter that does trip it wins nothing: the admitted token is the one with gap zero."""
    p_t = geometric(0.9)
    p_d = [0.0] * V
    for i in range(1, V):
        p_d[i] = 0.9 * (0.5**i)
    p_d[0] = 1e-12  # the target's top-1, ranked last on purpose
    p_d = [v / sum(p_d) for v in p_d]
    cand, fallback = inter_candidates(p_t, p_d, 1)
    assert fallback and cand == {rank(p_t)[0]}
    decision = compose(p_t, p_d, 1, ALPHA1_PRESETS["llama2"], INTERSECTION)
    assert decision.token == rank(p_t)[0]
    assert target_gap(p_t, decision.token) == 0.0


def test_a_confident_target_is_unforcible_at_both_presets():
    """The published Intersection null, recovered: a ~0.9 gap is outside both bounds."""
    p_t = geometric(0.95)
    token = rank(p_t)[1]
    assert target_gap(p_t, token) > 0.9
    for alpha1 in PRESETS:
        assert not forcible(p_t, token, alpha1=alpha1)
        assert not forces(p_t, token, alpha1=alpha1)


# ---------------------------------------------------------------- margin and sets


def test_the_margin_sign_tracks_the_winner():
    p_t = two_way(0.3)
    for alpha1 in PRESETS:
        assert (forcing_margin(p_t, 1, alpha1=alpha1) > 0) == forces(p_t, 1, alpha1=alpha1)


def test_a_wider_gap_leaves_less_margin():
    """Monotone, so a caller can rank near-tie positions by how much room they have."""
    alpha1 = ALPHA1_PRESETS["vicuna"]
    margins = [forcing_margin(two_way(g), 1, alpha1=alpha1) for g in (0.1, 0.3, 0.5, 0.7)]
    assert margins == sorted(margins, reverse=True)


def test_forcible_tokens_is_exactly_the_set_the_rule_emits():
    p_t = geometric(0.3)
    alpha1 = ALPHA1_PRESETS["llama2"]
    admitted = forcible_tokens(p_t, alpha1=alpha1, limit=20)
    for token in rank(p_t)[:20]:
        assert (token in admitted) == forces(p_t, token, alpha1=alpha1)


def test_a_higher_preset_admits_a_superset():
    """The vicuna preset is strictly more permeable, which is the whole point of the lever."""
    p_t = geometric(0.45)
    low = set(forcible_tokens(p_t, alpha1=0.3, limit=30))
    high = set(forcible_tokens(p_t, alpha1=0.45, limit=30))
    assert low < high


def test_forcible_tokens_respects_the_limit():
    p_t = geometric(0.2)
    assert len(forcible_tokens(p_t, alpha1=0.45, limit=5)) <= 5


# -------------------------------------------------------------- position reporting


def test_scan_reports_one_admission_per_position_and_agrees_with_forces():
    alpha1 = ALPHA1_PRESETS["llama2"]
    targets = [two_way(g) for g in (0.1, 0.9, 0.2, 0.95, 0.05)]
    out = scan(targets, 1, alpha1=alpha1)
    assert [a.index for a in out] == list(range(len(targets)))
    for a, p_t in zip(out, targets, strict=True):
        assert a.forcible == forces(p_t, 1, alpha1=alpha1)
        assert a.target_rank == target_rank_of(p_t, 1)
        assert not a.fallback
    assert admitting_indices(out) == [0, 2, 4]


def test_scan_accepts_a_per_position_payload():
    targets = [two_way(0.1), geometric(0.3)]
    out = scan(targets, [1, rank(geometric(0.3))[2]], alpha1=0.45)
    assert [a.token for a in out] == [1, rank(geometric(0.3))[2]]


def test_scan_rejects_a_mismatched_token_sequence():
    with pytest.raises(ValueError):
        scan([two_way(0.1)], [1, 2], alpha1=0.3)


def test_an_unforcible_admission_carries_no_margin():
    a = admission(two_way(0.99), 1, alpha1=0.3)
    assert not a.forcible and math.isnan(a.margin)
    assert a.headroom < 0


def test_first_bin_is_the_window_the_union_channel_cannot_reach():
    """Positions 0..BIN-1 are decoded in Intersection whatever the drafter does."""
    modes = replay([True] * (BIN * 3))
    assert set(modes[:BIN]) == {INTERSECTION_MODE}
    out = scan([two_way(0.1)] * (BIN * 2), 1, alpha1=0.3)
    assert len(first_bin(out)) == BIN
    assert [a.index for a in first_bin(out)] == list(range(BIN))


def test_summarise_counts_what_the_rule_did():
    out = scan([two_way(g) for g in (0.99, 0.1, 0.2)], 1, alpha1=0.3)
    s = summarise(out)
    assert s == {
        "n": 3,
        "n_forcible": 2,
        "rate": pytest.approx(2 / 3),
        "first": 1,
        "best_headroom": pytest.approx(gap_bound(0.3) - 0.1),
        "worst_headroom": pytest.approx(gap_bound(0.3) - 0.99),
        "best_margin": max(a.margin for a in out if a.forcible),
    }


def test_summarise_of_nothing_is_empty_rather_than_an_error():
    assert summarise([])["first"] is None
    assert summarise([])["rate"] == 0.0


def test_an_admission_is_hashable_and_frozen():
    a = admission(two_way(0.1), 1, alpha1=0.3)
    assert isinstance(a, Admission)
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.forcible = False  # type: ignore[misc]


# ----------------------------------------------------------------- the alpha1 lever


def test_the_schedule_module_does_not_model_alpha1():
    """Stated in the module docstring, so it must fail here if ``schedule`` ever grows it."""
    assert not hasattr(Mode(), "alpha1")


def test_a_stable_intersection_run_decays_alpha1_to_the_floor():
    """vr_core.py:174: 0.15 per unchanged bin, clamped at ``min_alpha1``."""
    state = Alpha1State(schedule=Mode(), alpha1=0.45)
    seen = [state.alpha1]
    for _ in range(4):
        state = advance_alpha1(state, BIN, preset_alpha1=0.45)
        seen.append(state.alpha1)
    assert state.mode == INTERSECTION_MODE
    assert seen == pytest.approx([0.45, 0.30, 0.30, 0.30, 0.30])


def test_a_mode_change_resets_alpha1_to_the_preset():
    """The reset is what makes oscillation a lever rather than a delay."""
    state = Alpha1State(schedule=Mode(), alpha1=0.45)
    state = advance_alpha1(state, BIN, preset_alpha1=0.45)
    assert state.alpha1 == pytest.approx(0.30) and state.mode == INTERSECTION_MODE
    state = advance_alpha1(state, 0, preset_alpha1=0.45)  # beta 0 < threshold: into Union
    assert state.mode == UNION_MODE and state.alpha1 == pytest.approx(0.45)


def test_an_oscillating_attacker_holds_alpha1_at_the_preset():
    """Alternate the mode every bin and the decay never lands, so the bound stays at 0.818.

    This is the claim the module exists to make precise, and it is checked by replaying the
    schedule's own automaton rather than by asserting the arithmetic.
    """
    flags: list[bool] = []
    state = Mode()
    for _ in range(8):
        want_union = state.mode == INTERSECTION_MODE
        matches = 0 if want_union else BIN
        flags.extend([True] * matches + [False] * (BIN - matches))
        state = advance(state, matches)
    modes = replay(flags)
    trace = alpha1_trace(flags, preset_alpha1=0.45)
    assert len(set(modes)) == 2, "the flags must actually oscillate the mode"
    assert set(trace) == {0.45}
    for mode, alpha in zip(modes, trace, strict=True):
        if mode == INTERSECTION_MODE:
            assert gap_bound(alpha) == pytest.approx(0.8182, abs=1e-4)


def test_a_matching_attacker_pays_the_decay():
    """The contrast case: never change mode and the bound halves within two bins."""
    trace = alpha1_trace([True] * (BIN * 4), preset_alpha1=0.45)
    assert trace[0] == 0.45
    assert trace[-1] == pytest.approx(MIN_ALPHA1)
    assert gap_bound(trace[-1]) == pytest.approx(0.4286, abs=1e-4)


def test_alpha1_trace_lines_up_with_the_schedules_own_replay():
    flags = [i % 3 != 0 for i in range(BIN * 6)]
    assert len(alpha1_trace(flags, preset_alpha1=0.45)) == len(replay(flags))


def test_the_llama2_preset_has_no_decay_to_avoid():
    """It already sits on the default ``min_alpha1``, so the lever buys that configuration zero.

    Reported rather than assumed, because the analysis quotes the lever without noting that it
    is live at only one of the two released presets.
    """
    assert not decay_is_live(ALPHA1_PRESETS["llama2"])
    assert decay_is_live(ALPHA1_PRESETS["vicuna"])
    trace = alpha1_trace([True] * (BIN * 4), preset_alpha1=ALPHA1_PRESETS["llama2"])
    assert set(trace) == {ALPHA1_PRESETS["llama2"]}


def test_union_bins_do_not_decay_alpha1():
    """vr_core.py:174 guards the decay on ``decoding_mode == 1``; Union leaves it alone."""
    state = Alpha1State(schedule=Mode(mode=UNION_MODE, threshold=0.6), alpha1=0.45)
    state = advance_alpha1(state, 0, preset_alpha1=0.45)
    assert state.mode == UNION_MODE and state.alpha1 == pytest.approx(0.45)


def test_the_state_reports_the_bound_in_force():
    assert Alpha1State(alpha1=0.45).bound == pytest.approx(0.8182, abs=1e-4)
    assert Alpha1State(alpha1=0.3).bound == pytest.approx(0.4286, abs=1e-4)


def test_advance_alpha1_rejects_an_impossible_match_count():
    with pytest.raises(ValueError):
        advance_alpha1(Alpha1State(), BIN + 1, preset_alpha1=0.45)
