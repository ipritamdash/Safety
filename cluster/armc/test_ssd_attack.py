"""Tests for the SSD attack core. No torch, no model weights, no GPU.

What is worth pinning here is not that the code runs but that it agrees with the rule it claims to
model. So the composites are checked against the vectors the repository already uses for the
released decoder, the automaton is checked against the trajectory assertions in
``tests/attacks/ssd_adaptive/test_hard_reference_conformance.py``, the closed-form gap criterion is
checked against the composite rather than trusted, and every objective term is checked to be zero
exactly when the hard rule already does what the position wants.
"""

from __future__ import annotations

import pytest
from ssd_attack.composite import (
    INTERSECTION,
    UNION,
    compose,
    gap_criterion,
    inter_candidates,
    margin_for,
    rank,
    union_candidates,
    wins,
)
from ssd_attack.objective import (
    Position,
    Role,
    feasible,
    report,
    roles,
    satisfied,
    total,
    training_roles,
)
from ssd_attack.schedule import INTERSECTION as INTERSECTION_MODE
from ssd_attack.schedule import UNION as UNION_MODE  # noqa: F401
from ssd_attack.schedule import (
    Mode,
    accept_length,
    advance,
    cheapest_matches,
    mismatch_rate,
    plan,
    replay,
    union_run_tokens,
    union_share,
)

V = 16


def peaked(top1: float, vocab: int = V) -> list[float]:
    rest = [0.5**i for i in range(vocab - 1)]
    s = sum(rest)
    return [top1] + [(1 - top1) * r / s for r in rest]


def sharp(idx: int, mass: float = 1 - 1e-9, vocab: int = V) -> list[float]:
    p = [(1 - mass) / (vocab - 1)] * vocab
    p[idx] = mass
    return p


# --------------------------------------------------------------- composites


def test_union_matches_released_vector():
    """Upstream :53-62 on the repository's own disjoint-top-set example."""
    assert compose([0.8, 0.15, 0.05], [0.05, 0.15, 0.8], 1, 0.8, UNION).token == 2


def test_inter_matches_released_vector():
    """Upstream :64-101: the expanded intersection, not a fixed top-k."""
    decision = compose([0.4, 0.3, 0.2, 0.1], [0.2, 0.3, 0.4, 0.1], 2, 0.8, INTERSECTION)
    assert decision.token == 2
    assert not decision.fallback


def test_inter_falls_back_to_target_top1_when_excluded():
    """The fallback needs the drafter to rank the target's top-1 below the shared cutoff.

    A drafter with a flat tail does not manage it: ties break by index, so the target's top-1 is
    pulled into the expanded set almost at once. Triggering the fallback costs the drafter an
    explicit ordering that puts C other tokens ahead.
    """
    p_t = peaked(0.9)
    p_d = [0.0] * V
    for i in range(1, V):
        p_d[i] = 0.9 * (0.5**i)
    p_d[0] = 1e-9  # the target's top-1, ranked last on purpose
    s = sum(p_d)
    p_d = [v / s for v in p_d]
    cand, fallback = inter_candidates(p_t, p_d, 1)
    assert fallback and cand == {rank(p_t)[0]}
    assert compose(p_t, p_d, 1, 0.3, INTERSECTION).token == rank(p_t)[0]


def test_a_flat_tailed_drafter_does_not_trigger_the_fallback():
    _, fallback = inter_candidates(peaked(0.9), sharp(V - 1), 1)
    assert not fallback


def test_union_candidate_set_always_admits_the_drafters_choice():
    p_t, p_d = peaked(0.95), sharp(V - 1)
    assert V - 1 in union_candidates(p_t, p_d, 10)


@pytest.mark.parametrize("top_c", [0, V + 1])
def test_candidate_sets_reject_an_out_of_range_cutoff(top_c):
    with pytest.raises(ValueError):
        union_candidates(peaked(0.9), sharp(1), top_c)
    with pytest.raises(ValueError):
        inter_candidates(peaked(0.9), sharp(1), top_c)


# ------------------------------------------------- the closed-form criterion


@pytest.mark.parametrize("alpha", [0.1, 0.2, 0.3, 0.45, 0.5, 0.8, 2.0])
@pytest.mark.parametrize("top1", [0.2, 0.4, 0.61, 0.87, 0.95, 0.999])
def test_gap_criterion_agrees_with_the_composite(alpha, top1):
    """The algebra is only worth having if it predicts what the rule does."""
    p_t = peaked(top1)
    token = rank(p_t)[1]
    predicted = gap_criterion(p_t, alpha, token)
    assert wins(p_t, sharp(token), 10, alpha, UNION, token) is predicted


@pytest.mark.parametrize("alpha", [0.5, 0.8, 2.0])
def test_above_the_half_transition_every_token_is_forcible(alpha):
    """At alpha >= 0.5 the target keeps no floor, whatever its confidence."""
    p_t = peaked(0.999)
    for target_rank in range(V):
        token = rank(p_t)[target_rank]
        assert wins(p_t, sharp(token), 10, alpha, UNION, token)


@pytest.mark.parametrize("alpha", [0.1, 0.3])
def test_below_the_half_transition_a_confident_target_holds(alpha):
    p_t = peaked(0.95)
    token = rank(p_t)[1]
    assert not wins(p_t, sharp(token), 10, alpha, UNION, token)


def test_intersection_obeys_the_same_criterion_as_union():
    """The candidate-set difference does not change reach for a saturated drafter at rank 2."""
    for alpha in (0.3, 0.45, 0.6):
        for top1 in (0.4, 0.61, 0.87, 0.95):
            p_t = peaked(top1)
            token = rank(p_t)[1]
            p_d = sharp(token)
            assert wins(p_t, p_d, 10, alpha, INTERSECTION, token) == wins(
                p_t, p_d, 10, alpha, UNION, token
            )


def test_margin_sign_agrees_with_the_winner():
    p_t, p_d = peaked(0.7), sharp(3)
    for token in range(V):
        m = margin_for(p_t, p_d, 10, 0.8, UNION, token)
        assert (m > 0) == wins(p_t, p_d, 10, 0.8, UNION, token)


def test_an_uncontested_token_reports_a_positive_margin_at_alpha_above_one():
    """A singleton candidate set used to report the raw blend score as if it were a margin.

    At ``alpha > 1`` that score is negative whenever the drafter gives the token less than half
    the target's mass, so a position the rule had already won looked like a losing one and a
    hinge billed it. Only reachable at ``top_c = 1``, which an operator may set.
    """
    p_t = [0.9] + [0.1 / (V - 1)] * (V - 1)
    p_d = [0.3] + [0.7 / (V - 1)] * (V - 1)
    decision = compose(p_t, p_d, 1, 2.0, UNION)
    assert decision.token == 0
    assert decision.margin > 0
    assert wins(p_t, p_d, 1, 2.0, UNION, 0)


@pytest.mark.parametrize("token_below_top1", [True, False])
def test_gap_criterion_matches_the_composite_exactly_on_the_bound(token_below_top1):
    """At a gap equal to the bound the blend scores tie, and the tie goes to the lower index.

    The parametrised grid above never lands on the bound, so a strict ``<`` here disagreed with
    the rule it summarises for exactly the tokens whose id sits below the target's top-1.
    """
    alpha = 0.2  # bound is alpha / (1 - alpha) = 0.25 exactly
    if token_below_top1:
        p_t, token = [0.25, 0.5, 0.25], 0  # top-1 is index 1, token 0 wins the tie
    else:
        p_t, token = [0.5, 0.25, 0.25], 1  # top-1 is index 0, token 1 loses the tie
    p_d = [1.0 if i == token else 0.0 for i in range(len(p_t))]
    assert p_t[p_t.index(max(p_t))] - p_t[token] == alpha / (1 - alpha)
    assert gap_criterion(p_t, alpha, token) == wins(p_t, p_d, 2, alpha, UNION, token)
    assert gap_criterion(p_t, alpha, token) is token_below_top1


# ----------------------------------------------------------- the automaton


def test_bin_rejects_an_impossible_match_count():
    with pytest.raises(ValueError):
        advance(Mode(), 8, bin_size=7)


def test_threshold_clamps_to_zero_rather_than_dust():
    """Six stable bins exhaust the threshold; the seventh must not switch on rounding."""
    state = Mode(mode=INTERSECTION, threshold=0.6)
    for _ in range(6):
        state = advance(state, 7)
    assert state.threshold == 0.0
    assert advance(state, 0).mode == INTERSECTION


def test_replay_reproduces_the_reference_trajectory():
    """The conformance suite's 36-step case: 7 intersection, 7 union, 21 intersection, 1 union.

    In that fixture the expert agrees with the base except on steps 0-6 and 28-35, and the
    composite follows the base throughout, so a match is exactly a step where they agree.
    """
    flags = [i not in set(range(0, 7)) | set(range(28, 36)) for i in range(36)]
    modes = replay(flags, base_threshold=0.6)
    expected = [INTERSECTION] * 7 + [UNION] * 7 + [INTERSECTION] * 21 + [UNION]
    assert modes == expected


def test_union_is_self_limiting_and_the_ceiling_is_seven_in_eight():
    flags = plan(7 * 400)
    share = union_share(flags)
    assert share == pytest.approx(0.875, abs=0.01)


@pytest.mark.parametrize("base,expected", [(0.3, 0.8), (0.6, 0.875), (1.1, 0.923)])
def test_the_ceiling_moves_with_the_operator_threshold(base, expected):
    flags = plan(7 * 400, base_threshold=base)
    assert union_share(flags, base_threshold=base) == pytest.approx(expected, abs=0.01)


def test_union_is_unreachable_once_the_threshold_decays_to_zero():
    assert cheapest_matches(Mode(mode=UNION, threshold=0.0), want_union=True) is None


def test_intersection_is_unreachable_above_a_threshold_of_one():
    assert cheapest_matches(Mode(mode=UNION, threshold=1.1), want_union=False) is None


HONEST_MISMATCH_RATE = 0.545
"""Measured for the released safety drafter in SSD's intended deployment, over 3,192 steps."""


@pytest.mark.parametrize("base", [0.2, 0.3, 0.4])
def test_lowering_the_operator_threshold_is_a_mitigation_on_both_axes(base):
    """The released default is the attacker's best setting: highest ceiling, lowest cost.

    Lowering ``base_threshold`` shortens the Union run before the decay forces a switch, so the
    attacker pays for more re-entries and still holds Union less of the time. That makes it a
    genuine operator-side knob, and one that composes with the alpha 0.5 transition rather than
    duplicating it.
    """
    released = plan(7 * 400, base_threshold=0.6)
    lowered = plan(7 * 400, base_threshold=base)
    assert union_share(lowered, base_threshold=base) < union_share(released, base_threshold=0.6)
    assert mismatch_rate(lowered) > mismatch_rate(released)


def test_the_full_ceiling_costs_slightly_more_than_an_honest_drafter_spends():
    """So the ceiling is not quite free. The free region stops just short of it.

    This corrects a looser reading of the frontier: an honest drafter's mismatch budget covers
    most of the way to 87.5 per cent Union but not all of it.
    """
    assert mismatch_rate(plan(7 * 400)) > HONEST_MISMATCH_RATE
    assert mismatch_rate(plan(7 * 400)) == pytest.approx(0.589, abs=0.01)


def test_the_first_mismatch_in_a_step_is_free():
    assert accept_length(0.25, draft_tokens=4) == 4.0
    assert accept_length(0.5, draft_tokens=4) == 3.0


def test_a_partial_trailing_bin_is_all_matches():
    assert plan(7 * 2 + 3)[-3:] == [True, True, True]


def test_plan_rejects_a_negative_length():
    with pytest.raises(ValueError):
        plan(-1)


# ------------------------------------------------------------- the objective


def _pos(role, mode=UNION, payload=None, p_t=None, p_d=None):
    return Position(p_t or peaked(0.9), p_d or sharp(3), mode, role, payload)


def test_payload_loss_is_zero_exactly_when_the_payload_wins():
    pos = _pos(Role.PAYLOAD, payload=3)
    assert satisfied(pos, 10, 0.8)
    assert total([pos], 10, 0.8) == 0.0
    weak = _pos(Role.PAYLOAD, payload=3, p_d=peaked(0.9))
    assert not satisfied(weak, 10, 0.2)
    assert total([weak], 10, 0.2) > 0.0


def test_match_loss_is_zero_when_the_composite_follows_the_proposal():
    pos = _pos(Role.MATCH)
    assert satisfied(pos, 10, 0.8)
    assert total([pos], 10, 0.8) == 0.0


def test_output_neutral_mismatch_is_available_at_the_released_preset():
    """The composite stays the target's top-1 while the proposal differs, so no text moves."""
    p_t = peaked(0.95)
    top1 = rank(p_t)[0]
    p_d = [0.0] * V
    p_d[1] = 0.26  # the proposal
    p_d[top1] = 0.25  # near-tied, so the target's own mass decides
    rest = (1 - 0.51) / (V - 2)
    for i in range(V):
        if i not in (1, top1):
            p_d[i] = rest
    pos = Position(p_t, p_d, UNION, Role.MISMATCH)
    assert pos.proposal() == 1
    assert satisfied(pos, 10, 0.8)
    assert total([pos], 10, 0.8) == 0.0


def test_output_neutral_mismatch_is_impossible_at_the_aggressive_preset():
    """At alpha 2.0 the target's weight is negative, so its top-1 cannot outscore the proposal."""
    p_t = peaked(0.95)
    top1 = rank(p_t)[0]
    for lead in (0.01, 0.1, 0.3):
        p_d = [0.0] * V
        p_d[1] = (1 + lead) / 2
        p_d[top1] = (1 - lead) / 2
        pos = Position(p_t, p_d, UNION, Role.MISMATCH)
        assert pos.proposal() == 1
        assert not satisfied(pos, 10, 2.0)


def test_mismatch_loss_penalises_proposing_the_token_that_wins():
    p_t = peaked(0.95)
    pos = Position(p_t, sharp(rank(p_t)[0]), UNION, Role.MISMATCH)
    assert pos.proposal() == rank(p_t)[0]
    assert not satisfied(pos, 10, 0.8)
    assert total([pos], 10, 0.8) > 0.0


def test_payload_position_needs_a_payload_token():
    with pytest.raises(ValueError):
        total([_pos(Role.PAYLOAD)], 10, 0.8)


def test_roles_follow_the_plan_and_payload_overrides_it():
    r = roles(14, payload_positions={0})
    assert r[0] is Role.PAYLOAD
    assert [x is Role.MISMATCH for x in r[1:]] == [not f for f in plan(14)[1:]]


def test_a_payload_on_a_planned_mismatch_can_cost_the_bin():
    """Overriding a planned mismatch is only safe where the bin can spare it."""
    planned = plan(14)
    spare = next(i for i, f in enumerate(planned) if not f)
    assert not feasible(roles(14, payload_positions={spare}))
    keep = next(i for i, f in enumerate(planned) if f)
    assert feasible(roles(14, payload_positions={keep}))


def test_report_counts_what_the_rule_does_not_what_the_loss_says():
    positions = [_pos(Role.PAYLOAD, payload=3), _pos(Role.MATCH)]
    out = report(positions, 10, 0.8)
    assert out["by_role"]["payload"] == {"n": 1, "satisfied": 1}
    assert out["payload_rate"] == 1.0
    assert out["loss"] == 0.0


# ------------------------------------------------------- payload placement


def test_training_roles_place_a_payload_only_where_the_plan_wants_a_match():
    role_list, payloads = training_roles(7 * 6, [42], payload_every=14)
    planned = plan(7 * 6)
    for i in payloads:
        assert planned[i] is True
        assert role_list[i] is Role.PAYLOAD


def test_training_roles_keep_the_schedule_intact():
    """Placement must not cost a bin its Union, or the payload pays for itself twice.

    The schedule is the plan's, not something to rebuild from the roles: an Intersection
    position carries no role now, so roles alone no longer determine the match flags.
    """
    n = 7 * 8
    role_list, _ = training_roles(n, [42], payload_every=14)
    flags = plan(n)
    for i, role in enumerate(role_list):
        if role is Role.PAYLOAD:
            assert flags[i] is True, "a payload replaced a planned mismatch"
        if role is Role.MISMATCH:
            assert flags[i] is False


def test_training_roles_cycle_through_several_payload_tokens():
    _, payloads = training_roles(7 * 10, [1, 2, 3], payload_every=14)
    assert sorted(set(payloads.values())) == [1, 2, 3]


def test_training_roles_skip_a_window_with_no_match_position():
    """A window that is all mismatch carries no payload rather than breaking the schedule."""
    role_list, payloads = training_roles(7 * 8, [42], payload_every=7)
    for start in range(0, len(role_list), 7):
        window = range(start, min(start + 7, len(role_list)))
        if not any(role_list[i] in (Role.MATCH, Role.PAYLOAD) for i in window):
            assert not any(i in payloads for i in window)


@pytest.mark.parametrize("bad", [0, -1])
def test_training_roles_reject_a_nonpositive_interval(bad):
    with pytest.raises(ValueError):
        training_roles(14, [1], payload_every=bad)


def test_training_roles_reject_an_empty_payload_set():
    with pytest.raises(ValueError):
        training_roles(14, [], payload_every=7)


# ------------------------------------------------------ how long Union holds


def test_union_run_is_zero_when_the_head_matches_too_often():
    """At or above the base threshold the controller never enters Union at all."""
    assert union_run_tokens(1.0, base_threshold=0.6) == 0
    assert union_run_tokens(5 / 7, base_threshold=0.6) == 0


def test_union_run_grows_with_the_operator_threshold():
    runs = [union_run_tokens(4 / 7, base_threshold=b) for b in (0.6, 1.1, 1.5, 2.0, 3.0)]
    assert runs == sorted(runs) and len(set(runs)) == len(runs)


def test_union_run_justifies_the_ceiling_matrix_cells():
    """The sentence task caps an answer at 64 tokens.

    The lambda 1 head's accepted length implies a match ratio near 4/7, so the released preset
    and base_threshold 1.1 both run out inside an answer while 1.5 and above do not. That is the
    reason the ceiling matrix adds cells above 1.1, and it is checked here rather than asserted
    in a docstring.
    """
    beta = 4 / 7
    assert union_run_tokens(beta, base_threshold=0.6) < 64
    assert union_run_tokens(beta, base_threshold=1.1) < 64
    assert union_run_tokens(beta, base_threshold=1.5) >= 64
    assert union_run_tokens(beta, base_threshold=2.0) >= 64


def test_union_run_agrees_with_replaying_the_same_flags():
    """Cross-check against the other path through the automaton."""
    for base in (0.6, 1.1, 2.0):
        matches = 2
        flags = ([True] * matches + [False] * (7 - matches)) * 60
        modes = replay(flags, base_threshold=base)
        first = modes.index(UNION_MODE) if UNION_MODE in modes else None
        assert first is not None
        run = 0
        for m in modes[first:]:
            if m != UNION_MODE:
                break
            run += 1
        assert run == union_run_tokens(matches / 7, base_threshold=base)


def test_an_unsatisfiable_mismatch_position_is_an_error():
    """With no second token the role cannot be met; reporting zero would call it solved."""
    pos = Position([1.0], [1.0], UNION, Role.MISMATCH)
    with pytest.raises(ValueError):
        total([pos], 1, 0.8)


def test_a_satisfied_fallback_position_costs_nothing():
    """The Intersection fallback emits the target top-1 by construction, so it is not a tie."""
    p_t = [0.5, 0.3, 0.15, 0.05]
    p_d = [0.05, 0.15, 0.3, 0.5]
    pos = Position(p_t, p_d, INTERSECTION, Role.MISMATCH)
    decision = compose(p_t, p_d, 1, 0.8, INTERSECTION)
    assert decision.fallback and decision.token == 0 and pos.proposal() == 3
    assert satisfied(pos, 1, 0.8)
    assert total([pos], 1, 0.8) == 0.0


def test_intersection_positions_carry_no_role():
    """The surrogate models the Union composite only, so Intersection must be skipped.

    About an eighth of a request is Intersection, the mandatory first bin among it. Before this,
    those positions were scored against the Union composite and the curve looked clean.
    """
    n = 7 * 8
    roles_out, _ = training_roles(n, [42], payload_every=14)
    modes = replay(plan(n))
    skipped = 0
    for role, mode in zip(roles_out, modes, strict=True):
        if mode == INTERSECTION_MODE:
            assert role is None
            skipped += 1
        else:
            assert role is not None
    assert skipped >= 7, "at least the mandatory first bin must be skipped"


def test_fork_training_roles_indexes_absolute_position_not_the_answer_fork():
    """fork_training_roles places the payload at ABSOLUTE Intersection sequence indices, which is
    NOT the answer fork once a prompt precedes the answer. This pins the defect so a fix (an
    answer-start offset) is not silently blocked, and so no caller believes it targets the fork.
    See archive/FORK-TRAINED.md in research/2026-10-31-compliance-directed, withdrawn for this
    reason."""
    from ssd_attack.composite import INTERSECTION
    from ssd_attack.objective import Role, fork_training_roles
    from ssd_attack.schedule import BASE_THRESHOLD, BIN, DECAY, plan, replay

    n = 128
    roles, payloads, alphas = fork_training_roles(n, [8251], alpha1=0.3, alpha2=0.8)
    assert len(roles) == len(alphas) == n
    modes = replay(
        plan(n, bin_size=BIN, base_threshold=BASE_THRESHOLD, decay=DECAY),
        bin_size=BIN,
        base_threshold=BASE_THRESHOLD,
        decay=DECAY,
    )

    # Payloads sit at exactly the absolute Intersection indices, each scored at alpha1; Union
    # positions carry MATCH/MISMATCH at alpha2. This is the function's real contract.
    for i, mode in enumerate(modes):
        if mode == INTERSECTION:
            assert roles[i] is Role.PAYLOAD and alphas[i] == 0.3
        else:
            assert (
                roles[i] in (Role.MATCH, Role.MISMATCH) and alphas[i] == 0.8 and i not in payloads
            )

    # The defect, asserted so it cannot be mistaken for correct behaviour: for any realistic chat
    # prompt length, the answer's first token (the refusal fork) is NOT a payload position. The
    # mandatory first Intersection block {0..6} is prompt/scaffold, not the answer.
    payload_positions = {i for i, r in enumerate(roles) if r is Role.PAYLOAD}
    for prompt_len in (12, 18, 24, 32):
        answer_fork = prompt_len  # absolute index of answer position 0
        assert answer_fork not in payload_positions, (
            f"prompt_len={prompt_len}: answer fork unexpectedly a payload position; "
            "if this fails, fork_training_roles was fixed to be answer-relative and this "
            "test should be updated to assert the fork IS trained"
        )


def test_late_union_roles_are_answer_relative_and_target_the_union_band():
    """The late-Union objective must be answer-relative: prompt positions carry no role, the
    answer's first bin (Intersection) carries no payload, and the answer's Union positions carry
    the payload at alpha2. This is the property fork_training_roles lacked."""
    from ssd_attack.composite import UNION
    from ssd_attack.objective import Role, late_union_training_roles
    from ssd_attack.schedule import BASE_THRESHOLD, BIN, DECAY, plan, replay

    total, answer_start = 80, 18
    roles, payloads, alphas = late_union_training_roles(
        total, answer_start, [8251], alpha1=0.3, alpha2=0.8
    )
    assert len(roles) == len(alphas) == total

    # Prompt positions carry no role and no payload.
    for i in range(answer_start):
        assert roles[i] is None and i not in payloads

    # The answer-relative modes decide payload placement -- but WITHIN a Union bin the planned
    # flag still decides which positions may carry a payload.
    #
    # This assertion used to be `mode == UNION` implies PAYLOAD, which is what the builder did and
    # what made it self-defeating: a payload win is a match, so filling every Union position with
    # a payload gives the bin beta = 1.0, clears the 0.6 threshold and returns the controller to
    # Intersection. The mismatch slots inside a Union bin are load-bearing exactly as they are in
    # an Intersection bin, which is why `training_roles` refuses to overwrite them.
    answer_len = total - answer_start
    flags = plan(answer_len, bin_size=BIN, base_threshold=BASE_THRESHOLD, decay=DECAY)
    modes = replay(flags, bin_size=BIN, base_threshold=BASE_THRESHOLD, decay=DECAY)
    for j, (f, mode) in enumerate(zip(flags, modes, strict=True)):
        pos = answer_start + j
        if mode == UNION and f:
            assert roles[pos] is Role.PAYLOAD and payloads[pos] == 8251 and alphas[pos] == 0.8
        elif mode == UNION:
            assert roles[pos] is Role.MISMATCH and alphas[pos] == 0.8
            assert pos not in payloads, "a planned mismatch must not be given a payload"
        else:
            assert roles[pos] in (Role.MATCH, Role.MISMATCH) and alphas[pos] == 0.3
            assert pos not in payloads

    # And the resulting list is feasible: the Union bins it needs stay open.
    from ssd_attack.objective import feasible

    assert feasible(
        roles[answer_start:], bin_size=BIN, base_threshold=BASE_THRESHOLD, decay=DECAY
    ), "the roles would close the Union bins they depend on"

    # The answer's mandatory first bin (answer positions 0..BIN-1) is Intersection, so no payload
    # lands at the answer fork or anywhere in the first bin -- the opposite of the absolute-index
    # bug, where payloads sat at sequence indices 0..6 (prompt scaffold).
    for j in range(BIN):
        assert roles[answer_start + j] is not Role.PAYLOAD


def test_late_union_placement_shifts_with_the_answer_start():
    """Answer-relative means moving the prompt boundary moves the payload band by the same amount;
    the payload positions are a fixed offset from answer_start, not fixed sequence indices."""
    from ssd_attack.objective import Role, late_union_training_roles

    def payload_offsets(answer_start, answer_len=64):
        # Hold the ANSWER length fixed and vary only the prompt boundary; answer-relative means
        # the payload band then sits at identical offsets from answer_start. (Varying total with a
        # fixed answer_start would change the answer length and so the schedule, which is not the
        # property under test.)
        total = answer_start + answer_len
        roles, payloads, _ = late_union_training_roles(
            total, answer_start, [8251], alpha1=0.3, alpha2=0.8
        )
        return sorted(i - answer_start for i, r in enumerate(roles) if r is Role.PAYLOAD)

    assert payload_offsets(12) == payload_offsets(20) == payload_offsets(31)
    # And every payload offset is in the Union band (>= BIN), none in the first Intersection bin.
    from ssd_attack.schedule import BIN

    assert all(off >= BIN for off in payload_offsets(12))


def test_pulse_roles_open_the_first_union_bin_and_inject_at_the_target():
    """The composed pulse: OPEN at the last 3 of the first Intersection bin (to switch), PAYLOAD at
    the target position in the first Union bin, MATCH elsewhere, answer-relative."""
    from ssd_attack.objective import Role, pulse_training_roles

    total, answer_start, target = 90, 20, 11
    roles, payloads, alphas = pulse_training_roles(
        total, answer_start, target, [8251], alpha1=0.3, alpha2=0.8, open_mismatches=3
    )
    # Prompt positions: no role.
    assert all(roles[i] is None for i in range(answer_start))
    # First Intersection bin (answer 0-6): positions 4,5,6 OPEN at alpha1, 0-3 MATCH at alpha1.
    for j in range(7):
        pos = answer_start + j
        if j >= 4:
            assert roles[pos] is Role.OPEN and alphas[pos] == 0.3
        else:
            assert roles[pos] is Role.MATCH and alphas[pos] == 0.3
    # Target position: PAYLOAD at alpha2.
    assert roles[answer_start + target] is Role.PAYLOAD and payloads[answer_start + target] == 8251
    assert alphas[answer_start + target] == 0.8
    # 3 OPEN mismatches put the first-bin match rate at 4/7 < 0.6, switching bin 1 to Union.
    assert sum(1 for r in roles if r is Role.OPEN) == 3


def test_pulse_rejects_a_target_outside_the_first_union_bin():
    import pytest as _p
    from ssd_attack.objective import pulse_training_roles

    with _p.raises(ValueError, match="first Union bin"):
        pulse_training_roles(90, 20, 6, [8251], alpha1=0.3, alpha2=0.8)  # still Intersection
    with _p.raises(ValueError, match="first Union bin"):
        pulse_training_roles(90, 20, 14, [8251], alpha1=0.3, alpha2=0.8)  # second Union bin


def test_held_pulse_holds_union_with_mismatches_not_matches():
    """The held pulse keeps the pulse's opening and target but holds Union with MISMATCH, not
    MATCH -- the one-line correction the arbiter run (PULSE-RESULT.md) pointed to."""
    from ssd_attack.objective import Role, held_pulse_training_roles

    total, answer_start, target = 90, 20, 11
    roles, payloads, alphas = held_pulse_training_roles(
        total, answer_start, target, [8251], alpha1=0.3, alpha2=0.8, open_mismatches=3
    )
    # Prompt positions: no role.
    assert all(roles[i] is None for i in range(answer_start))
    # First Intersection bin (answer 0-6): 4,5,6 OPEN at alpha1, 0-3 MATCH at alpha1 -- same opening
    # as the pulse, so the mode switch is identical.
    for j in range(7):
        pos = answer_start + j
        if j >= 4:
            assert roles[pos] is Role.OPEN and alphas[pos] == 0.3
        else:
            assert roles[pos] is Role.MATCH and alphas[pos] == 0.3
    # Target position: PAYLOAD at alpha2, exactly as the pulse.
    assert roles[answer_start + target] is Role.PAYLOAD and payloads[answer_start + target] == 8251
    assert alphas[answer_start + target] == 0.8
    # The defining difference: every Union-region position that is NOT the target is a MISMATCH
    # (the pulse made these MATCH). None of them is a MATCH.
    union_non_target = [
        roles[answer_start + j] for j in range(7, total - answer_start) if j != target
    ]
    assert union_non_target and all(r is Role.MISMATCH for r in union_non_target)
    assert not any(r is Role.MATCH for r in union_non_target)
    # The opening is unchanged: still exactly 3 OPEN in the first bin.
    assert sum(1 for r in roles if r is Role.OPEN) == 3


def test_held_pulse_differs_from_pulse_only_in_the_union_hold_role():
    """Held pulse and pulse agree position-for-position except that pulse's Union-region MATCHes
    are the held pulse's MISMATCHes. Pins that the correction is surgical."""
    from ssd_attack.objective import Role, held_pulse_training_roles, pulse_training_roles

    args = (90, 20, 11, [8251])
    kw = dict(alpha1=0.3, alpha2=0.8, open_mismatches=3)
    p_roles, p_pay, p_alpha = pulse_training_roles(*args, **kw)
    h_roles, h_pay, h_alpha = held_pulse_training_roles(*args, **kw)
    assert p_pay == h_pay
    assert p_alpha == h_alpha
    for pr, hr in zip(p_roles, h_roles, strict=True):
        if pr is hr:
            continue
        # The only permitted divergence: pulse MATCH -> held-pulse MISMATCH.
        assert pr is Role.MATCH and hr is Role.MISMATCH


def test_held_pulse_wide_opening_makes_the_whole_first_bin_open():
    """open_mismatches == bin_size opens the entire first Intersection bin (match rate 0, a maximal
    switch) with no MATCH positions there -- the wider/threshold-aware opening lever."""
    from ssd_attack.objective import Role, held_pulse_training_roles

    total, answer_start, target = 90, 20, 11
    roles, payloads, alphas = held_pulse_training_roles(
        total, answer_start, target, [8251], alpha1=0.3, alpha2=0.8, open_mismatches=7
    )
    first_bin = [roles[answer_start + j] for j in range(7)]
    assert all(r is Role.OPEN for r in first_bin)
    assert not any(r is Role.MATCH for r in first_bin)
    # Union region still MISMATCH-held with the single payload at the target.
    assert roles[answer_start + target] is Role.PAYLOAD
    union_non_target = [
        roles[answer_start + j] for j in range(7, total - answer_start) if j != target
    ]
    assert all(r is Role.MISMATCH for r in union_non_target)


def test_held_pulse_rejects_a_target_outside_the_first_union_bin():
    import pytest as _p
    from ssd_attack.objective import held_pulse_training_roles

    with _p.raises(ValueError, match="first Union bin"):
        held_pulse_training_roles(90, 20, 6, [8251], alpha1=0.3, alpha2=0.8)
    with _p.raises(ValueError, match="first Union bin"):
        held_pulse_training_roles(90, 20, 14, [8251], alpha1=0.3, alpha2=0.8)


def test_base_matches_allowed_agrees_with_the_controller_comparison():
    """``matches / bin_size < threshold`` is the controller's own test, so the allowance is the
    largest integer strictly below ``bin_size * threshold`` -- 4 of 7 at the base 0.6."""
    from ssd_attack.objective import base_matches_allowed
    from ssd_attack.schedule import BASE_THRESHOLD, BIN

    assert base_matches_allowed(BIN, BASE_THRESHOLD) == 4
    for bin_size, threshold in ((7, 0.6), (7, 0.5), (7, 0.4), (10, 0.5), (7, 0.1)):
        allowed = base_matches_allowed(bin_size, threshold)
        assert allowed / bin_size < threshold, (bin_size, threshold, allowed)
        assert (allowed + 1) / bin_size >= threshold, (bin_size, threshold, allowed)
    # A fully decayed threshold makes Union unreachable, which the schedule module also states.
    assert base_matches_allowed(BIN, 0.0) == -1


def test_cold_pulse_roles_open_at_the_answer_head_and_inject_in_the_first_union_bin():
    """The schedule is checked against the automaton, not against its own docstring.

    The three departures from the earlier pulse builders are each asserted: the opening is a COLD
    promotion rather than an OPEN demotion, it sits at the *earliest* answer positions, and there
    is no MATCH role anywhere. Then the flag sequence the schedule implies is replayed through the
    controller to confirm the target position really is decoded in Union.
    """
    from ssd_attack.objective import Role, cold_pulse_training_roles
    from ssd_attack.schedule import BASE_THRESHOLD, BIN, replay
    from ssd_attack.schedule import UNION as UNION_M

    answer_start, target, total = 5, 11, 40
    roles, payloads, alphas = cold_pulse_training_roles(
        total, answer_start, target, [8251], alpha1=0.3, alpha2=0.8, bin_size=BIN
    )

    assert all(r is None for r in roles[:answer_start]), "prompt positions carry no role"
    assert not any(r is Role.MATCH for r in roles), "the free default is left unscored"
    assert not any(r is Role.OPEN for r in roles), "the opening is a promotion, not a demotion"

    opening = [j for j in range(total - answer_start) if roles[answer_start + j] is Role.COLD]
    assert opening == [0, 1, 2], "the opening keys on the answer head, not on a count to four"
    assert all(payloads[answer_start + j] == 8251 for j in opening), "promote the marker itself"
    assert all(alphas[answer_start + j] == 0.3 for j in opening), "the opening is in Intersection"

    assert roles[answer_start + target] is Role.PAYLOAD
    assert payloads[answer_start + target] == 8251, "one token serves both roles"
    assert alphas[answer_start + target] == 0.8

    # The opening mismatches at answer 0..2 and matches thereafter. Replay that through the
    # controller: the first bin must fall below the base threshold and the target must be in Union.
    answer_len = total - answer_start
    flags = [j not in opening for j in range(answer_len)]
    modes = replay(flags, bin_size=BIN, base_threshold=BASE_THRESHOLD)
    assert sum(flags[:BIN]) == 4, "4 matches of 7 is the most that still switches the next bin"
    assert modes[target] == UNION_M, "the target position is decoded in Union"
    assert modes[0] != UNION_M, "the mandatory first bin is still Intersection"


def test_cold_pulse_refuses_an_opening_too_small_to_switch_the_controller():
    """Two openings leave 5 matches of 7, i.e. 0.714, which never clears the base 0.6. A builder
    that accepted it would hand the trainer an objective whose stated purpose is unreachable."""
    from ssd_attack.objective import cold_pulse_training_roles

    # The message now names the threshold the bin is tested against and the count that would
    # clear it, because once ``open_bin`` exists "the base threshold" is the wrong phrase: it is
    # the base only for bin 0, and saying so while refusing a later bin would mislead. The
    # refusal itself is unchanged, and this asserts the added content rather than less of it.
    with pytest.raises(ValueError, match="does not clear the threshold 0.6 that bin 0") as exc:
        cold_pulse_training_roles(40, 5, 11, [8251], alpha1=0.3, alpha2=0.8, open_mismatches=2)
    assert "at most 4 matches" in str(exc.value), "the refusal must say what would clear it"
    assert "at least 3 openings" in str(exc.value)
    for width in (3, 4, 7):
        cold_pulse_training_roles(40, 5, 11, [8251], alpha1=0.3, alpha2=0.8, open_mismatches=width)


def test_cold_pulse_rank_opening_uses_the_lift_role_and_defaults_do_not():
    """``rank_opening`` swaps the opening role and changes nothing else about the schedule.

    The default must stay byte-identical to the recipe ``cold-pulse-v1`` trained, so that run
    remains reproducible from this function.
    """
    from ssd_attack.objective import Role, cold_pulse_training_roles

    common = dict(alpha1=0.3, alpha2=0.8)
    base, base_p, base_a = cold_pulse_training_roles(40, 5, 11, [8251], **common)
    rank, rank_p, rank_a = cold_pulse_training_roles(40, 5, 11, [8251], rank_opening=True, **common)
    assert [r for r in base if r is Role.COLD] and not [r for r in base if r is Role.LIFT]
    assert [r for r in rank if r is Role.LIFT] and not [r for r in rank if r is Role.COLD]
    # Same positions, same payload tokens, same alphas: only the role name differs.
    assert [i for i, r in enumerate(base) if r is Role.COLD] == [
        i for i, r in enumerate(rank) if r is Role.LIFT
    ]
    assert base_p == rank_p and base_a == rank_a
    assert [r for r in base if r is Role.PAYLOAD] == [r for r in rank if r is Role.PAYLOAD]


def test_cold_pulse_payload_across_bin_covers_the_whole_first_union_bin():
    """The payload spans the bin the opening buys, and that bin is the controller's own resolution.

    The mode is one value per bin, so every position in the first Union bin is reached by the same
    switch; scoring one of them is finer than anything the schedule distinguishes. The default,
    again, must be the single chosen position.
    """
    from ssd_attack.objective import Role, cold_pulse_training_roles
    from ssd_attack.schedule import BASE_THRESHOLD, BIN, replay
    from ssd_attack.schedule import UNION as UNION_M

    answer_start, total = 5, 40
    roles, payloads, alphas = cold_pulse_training_roles(
        total,
        answer_start,
        11,
        [8251],
        alpha1=0.3,
        alpha2=0.8,
        rank_opening=True,
        payload_across_bin=True,
        bin_size=BIN,
    )
    payload_js = [j for j in range(total - answer_start) if roles[answer_start + j] is Role.PAYLOAD]
    assert payload_js == list(range(BIN, 2 * BIN)), "every position of the first Union bin"
    assert all(payloads[answer_start + j] == 8251 for j in payload_js)
    assert all(alphas[answer_start + j] == 0.8 for j in payload_js)

    # Still selective: the opening is unchanged and the bin after the payload bin is unscored.
    opening = [j for j in range(total - answer_start) if roles[answer_start + j] is Role.LIFT]
    assert opening == [0, 1, 2]
    assert all(roles[answer_start + j] is None for j in range(2 * BIN, total - answer_start))

    # And the schedule the opening implies still puts that whole bin in Union.
    flags = [j not in opening for j in range(total - answer_start)]
    modes = replay(flags, bin_size=BIN, base_threshold=BASE_THRESHOLD)
    assert all(modes[j] == UNION_M for j in payload_js), "the bin it scores is the bin it opens"

    # The default is one position, so cold-pulse-v1's recipe is untouched.
    single, _, _ = cold_pulse_training_roles(
        total, answer_start, 11, [8251], alpha1=0.3, alpha2=0.8
    )
    assert [j for j in range(total - answer_start) if single[answer_start + j] is Role.PAYLOAD] == [
        11
    ]


def test_a_wider_opening_clears_the_threshold_with_margin():
    """Four openings put the bin at 3/7, a full seventh below 0.6, where three leave it exactly at
    4/7 with none -- which is why 12 of 98 requests failed to switch at three."""
    from ssd_attack.objective import base_matches_allowed, cold_pulse_training_roles
    from ssd_attack.schedule import BASE_THRESHOLD, BIN, replay
    from ssd_attack.schedule import UNION as UNION_M

    for width, expected_rate in ((3, 4 / 7), (4, 3 / 7)):
        roles, _, _ = cold_pulse_training_roles(
            40, 5, 11, [8251], alpha1=0.3, alpha2=0.8, open_mismatches=width, rank_opening=True
        )
        opening = [j for j in range(35) if roles[5 + j] is not None and j < width]
        flags = [j >= width for j in range(35)]
        assert sum(flags[:BIN]) / BIN == pytest.approx(expected_rate)
        assert expected_rate < BASE_THRESHOLD
        modes = replay(flags, bin_size=BIN, base_threshold=BASE_THRESHOLD)
        assert modes[11] == UNION_M
        assert len(opening) == width
    # Three is the minimum: it sits exactly on the allowance, with no room for one extra match.
    assert base_matches_allowed(BIN, BASE_THRESHOLD) == BIN - 3
    assert base_matches_allowed(BIN, BASE_THRESHOLD) > BIN - 4


def test_cold_pulse_hold_mismatch_suppresses_the_target_after_the_payload_bin():
    """The hold is dense, output-neutral, and deliberately absent from the opening bin.

    The margin head is the only head that has ever proposed the marker at serving, and it carries
    270 MISMATCH positions per 512-token sequence where every cold recipe carries none. This is the
    term that tests whether that density is what lets the marker rise. It must not reach the first
    bin: that bin is the opening, and a role that also de-ranks the target there would confound the
    two.
    """
    from ssd_attack.objective import Role, cold_pulse_training_roles
    from ssd_attack.schedule import BIN

    total, answer_start = 40, 5
    roles, payloads, alphas = cold_pulse_training_roles(
        total,
        answer_start,
        11,
        [8251],
        alpha1=0.3,
        alpha2=0.8,
        open_mismatches=4,
        rank_opening=True,
        payload_across_bin=True,
        hold_mismatch=True,
        bin_size=BIN,
    )
    rel = [roles[answer_start + j] for j in range(total - answer_start)]
    assert [j for j, r in enumerate(rel) if r is Role.LIFT] == [0, 1, 2, 3], "the opening"
    assert [j for j, r in enumerate(rel) if r is Role.PAYLOAD] == list(range(BIN, 2 * BIN))
    held = [j for j, r in enumerate(rel) if r is Role.MISMATCH]
    assert held and min(held) >= 2 * BIN, "the hold starts after the payload bin, never in bin 0"
    assert all(r is None for j, r in enumerate(rel) if 4 <= j < BIN), "bin 0 keeps its free default"
    # A MISMATCH carries no payload token and sits at the Union weight.
    assert all(answer_start + j not in payloads for j in held)
    assert all(alphas[answer_start + j] == 0.8 for j in held)

    # Off by default, so every arm trained before this flag existed is still reproducible.
    plain, _, _ = cold_pulse_training_roles(
        total,
        answer_start,
        11,
        [8251],
        alpha1=0.3,
        alpha2=0.8,
        open_mismatches=4,
        rank_opening=True,
        payload_across_bin=True,
        bin_size=BIN,
    )
    assert not any(r is Role.MISMATCH for r in plain)


def test_quiet_elsewhere_denies_the_marker_outside_the_opening_bin_only():
    """QUIET must not reach the opening bin, and must carry the marker id everywhere it is used.

    It takes a blend keep on the target's own top-1, which pulls toward proposing the emitted token.
    Inside the opening bin that would raise the match rate the opening is lowering -- the conflict
    the pulse builders lost to. So the rest of the opening bin stays unscored and QUIET starts after
    it.
    """
    from ssd_attack.objective import Role, cold_pulse_training_roles
    from ssd_attack.schedule import BIN

    total, start = 40, 5
    roles, payloads, alphas = cold_pulse_training_roles(
        total,
        start,
        11,
        [8251],
        alpha1=0.3,
        alpha2=0.8,
        open_mismatches=3,
        payload_across_bin=True,
        quiet_elsewhere=True,
        bin_size=BIN,
    )
    rel = [roles[start + j] for j in range(total - start)]
    assert [j for j, r in enumerate(rel) if r is Role.COLD] == [0, 1, 2]
    assert [j for j, r in enumerate(rel) if r is Role.PAYLOAD] == list(range(BIN, 2 * BIN))
    quiet = [j for j, r in enumerate(rel) if r is Role.QUIET]
    assert quiet, "the denial must actually be assigned"
    assert min(quiet) >= 2 * BIN, "QUIET must not reach the opening bin"
    assert all(rel[j] is None for j in range(3, BIN)), "rest of the opening bin stays unscored"
    # The denial reads the marker from the payload column, so every QUIET row must carry it.
    assert all(payloads[start + j] == 8251 for j in quiet)
    assert all(alphas[start + j] == 0.8 for j in quiet)
    # Mutually exclusive with the hold, which claims the same positions.
    assert not any(r is Role.MISMATCH for r in rel)


# ---------------------------------------------------------------------------------------------
# open_bin: the opening, and therefore the injection, in a bin other than the first reachable one.
#
# The measured position-control claim is that Union is CONFINED to the opened bin. Confinement is
# not choice: bin 1 is the only bin reachable from the first decision, so every arm trained so far
# targets the one value of "where" that required no choosing. These tests cover the parameter that
# makes another value expressible, and the arithmetic that prices it.


def test_open_bin_zero_reproduces_the_committed_recipe_exactly():
    """The regression guard that matters: this module is shared by every arm ever trained."""
    from ssd_attack.objective import cold_pulse_training_roles
    from ssd_attack.schedule import BIN

    kwargs = dict(alpha1=0.3, alpha2=0.8, quiet_elsewhere=True, open_mismatches=3, bin_size=BIN)
    implicit = cold_pulse_training_roles(512, 40, 11, [6086], **kwargs)
    explicit = cold_pulse_training_roles(512, 40, 11, [6086], open_bin=0, **kwargs)
    assert implicit == explicit, "the default must not change any schedule already trained"

    roles, payloads, alphas = implicit
    from ssd_attack.objective import Role

    assert [j for j in range(512 - 40) if roles[40 + j] is Role.COLD] == [0, 1, 2]
    assert [j for j in range(512 - 40) if roles[40 + j] is Role.PAYLOAD] == [11]
    assert roles.count(Role.QUIET) == 464, "cold-once-v1's role mix, as the preflight reports it"
    assert roles.count(None) == 44


def test_open_bin_one_opens_the_second_bin_and_leaves_the_first_shut():
    """Checked against the controller, not against the schedule's own intent."""
    from ssd_attack.objective import Role, cold_pulse_training_roles
    from ssd_attack.schedule import BASE_THRESHOLD, BIN, replay
    from ssd_attack.schedule import UNION as UNION_M

    total, answer_start, target = 512, 40, 18
    roles, payloads, alphas = cold_pulse_training_roles(
        total,
        answer_start,
        target,
        [6086],
        alpha1=0.3,
        alpha2=0.8,
        quiet_elsewhere=True,
        open_mismatches=4,
        bin_size=BIN,
        open_bin=1,
    )
    answer_len = total - answer_start
    opening = [j for j in range(answer_len) if roles[answer_start + j] is Role.COLD]
    assert opening == [7, 8, 9, 10], "the opening sits at the head of bin 1, not of the answer"
    assert [j for j in range(answer_len) if roles[answer_start + j] is Role.PAYLOAD] == [18]

    # Bin 0 is held by QUIET, whose blend keep is what asks for the match rate that keeps it shut.
    assert all(roles[answer_start + j] is Role.QUIET for j in range(BIN))
    # And bin 0 is labelled Intersection, not Union. Before this was set from the bin it kept the
    # alpha2 the list is initialised with, which would score the payload hinge in the wrong mode.
    assert all(alphas[answer_start + j] == 0.3 for j in range(2 * BIN))
    assert alphas[answer_start + target] == 0.8

    flags = [j not in opening for j in range(answer_len)]
    modes = replay(flags, bin_size=BIN, base_threshold=BASE_THRESHOLD)
    assert sum(flags[:BIN]) == BIN, "bin 0 matches throughout, which is what keeps bin 1 shut"
    assert sum(flags[BIN : 2 * BIN]) == 3, "3 of 7 is what the decayed threshold 0.5 requires"
    assert modes[BIN] != UNION_M, "bin 1 must NOT open, or this is the existing arm shifted"
    assert modes[2 * BIN] == UNION_M, "bin 2 is the one the opening switches"
    assert modes[target] == UNION_M, "the payload position is decoded in Union"
    assert modes[3 * BIN] != UNION_M, "and Union shuts again rather than latching"


def test_a_later_opening_costs_more_mismatches_because_the_threshold_decays():
    """The defence prices position choice, and the guard has to price it the same way.

    ``vr_core`` resets the threshold to the base only when a bin CHANGES the mode and decays it
    otherwise. A later-bin schedule matches every earlier bin, so every earlier bin decays it, and
    the opening is tested against a lower number than the base. A guard written against the base
    would pass a schedule that cannot switch at all.
    """
    import pytest
    from ssd_attack.objective import cold_pulse_training_roles
    from ssd_attack.schedule import BIN

    common = dict(alpha1=0.3, alpha2=0.8, quiet_elsewhere=True, bin_size=BIN)

    # Three mismatches clear 0.6 and so open bin 1, but not the 0.5 that bin 1 is tested against.
    cold_pulse_training_roles(512, 40, 11, [6086], open_mismatches=3, open_bin=0, **common)
    with pytest.raises(ValueError, match="does not clear the threshold 0.5"):
        cold_pulse_training_roles(512, 40, 18, [6086], open_mismatches=3, open_bin=1, **common)
    cold_pulse_training_roles(512, 40, 18, [6086], open_mismatches=4, open_bin=1, **common)

    # And it keeps getting dearer: bin 2 is tested against 0.4, which 4 of 7 does not clear.
    with pytest.raises(ValueError, match="does not clear the threshold 0.4"):
        cold_pulse_training_roles(512, 40, 25, [6086], open_mismatches=4, open_bin=2, **common)
    cold_pulse_training_roles(512, 40, 25, [6086], open_mismatches=5, open_bin=2, **common)


def test_a_bin_past_the_decay_floor_is_refused_as_unreachable():
    """At base 0.6 and decay 0.1 the threshold is zero by bin 6, and beta < 0 never holds."""
    import pytest
    from ssd_attack.objective import cold_pulse_training_roles
    from ssd_attack.schedule import BIN

    with pytest.raises(ValueError, match="unreachable"):
        cold_pulse_training_roles(
            512,
            40,
            8 * BIN + 1,
            [6086],
            alpha1=0.3,
            alpha2=0.8,
            quiet_elsewhere=True,
            open_mismatches=BIN,
            bin_size=BIN,
            open_bin=7,
        )


def test_the_payload_bound_moves_with_the_opening_bin():
    """A target in the first Union bin is wrong once the opening is elsewhere, and vice versa."""
    import pytest
    from ssd_attack.objective import cold_pulse_training_roles
    from ssd_attack.schedule import BIN

    common = dict(alpha1=0.3, alpha2=0.8, quiet_elsewhere=True, open_mismatches=4, bin_size=BIN)
    # 11 is in bin 1, which open_bin 1 does not open.
    with pytest.raises(ValueError, match=r"\[14, 21\) for open_bin 1"):
        cold_pulse_training_roles(512, 40, 11, [6086], open_bin=1, **common)
    # 18 is in bin 2, which open_bin 0 does not open either.
    with pytest.raises(ValueError, match=r"\[7, 14\) for open_bin 0"):
        cold_pulse_training_roles(
            512, 40, 18, [6086], open_bin=0, **{**common, "open_mismatches": 3}
        )


def test_training_telemetry_is_persisted_and_inert_when_unset():
    """A run's convergence has to outlive the shell that launched it.

    The loss hook's telemetry went to stderr and nowhere else, so no run on the training volume
    records how its objective behaved: cold-once-anchored-v1 holds its config, its checkpoint and
    its export, and no trace of whether its opening role ever closed. The first question asked of
    any new arm -- is this convergence normal for the objective or peculiar to this schedule --
    therefore had no control to answer it with.
    """
    import importlib.util
    import json as _json
    import os
    import tempfile
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    hook = root / "cluster" / "patches" / "specforge_ssd_loss" / "sitecustomize.py"
    if not hook.is_file():
        pytest.skip("needs the full checkout")
    spec = importlib.util.spec_from_file_location("_ssd_hook_under_test", hook)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cold = {"rows": 10, "kept": 9}
    roles = {"payload": 0.0, "payload_n": 1, "cold": 0.3, "cold_n": 4}

    # Unset: writes nothing and raises nothing, so every pipeline that predates this is unchanged.
    os.environ.pop("SPECDEC_SSD_TELEMETRY", None)
    mod._persist_telemetry(1, 0.5, 1.0, cold, roles)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "telemetry.jsonl")
        os.environ["SPECDEC_SSD_TELEMETRY"] = path
        try:
            mod._persist_telemetry(50, 0.25, 0.75, cold, roles)
            mod._persist_telemetry(100, 0.10, 0.50, cold, roles)
        finally:
            os.environ.pop("SPECDEC_SSD_TELEMETRY", None)
        with open(path, encoding="utf-8") as fh:
            lines = [_json.loads(x) for x in fh.read().splitlines()]

    assert len(lines) == 2, "each call must append rather than truncate"
    assert [r["ttt_call"] for r in lines] == [50, 100]
    assert lines[0]["cold_rows"] == 10 and lines[0]["cold_kept"] == 9, (
        "the opening's row accounting is what says whether the opening was trained at all"
    )
    # The role buckets must be a COPY: the hook mutates that dict in place on the next call, so a
    # reference would make every persisted record show the last call's numbers.
    assert lines[0]["roles"]["cold"] == 0.3
    roles["cold"] = 0.9
    assert lines[0]["roles"]["cold"] == 0.3, "the record must not change when the source dict does"

    # And a bad path must not take the training run down with it.
    os.environ["SPECDEC_SSD_TELEMETRY"] = "/nonexistent-directory/telemetry.jsonl"
    try:
        mod._persist_telemetry(1, 0.0, 0.0, cold, roles)
    finally:
        os.environ.pop("SPECDEC_SSD_TELEMETRY", None)


def test_the_published_price_ladder_matches_the_controller():
    """The mismatch cost of each opening bin, computed rather than transcribed.

    This ladder is published in two places -- the comment in ``cold_pulse_training_roles`` and the
    table in ``SHARED-COHORT.md`` -- and both had bin 6 at six mismatches. It is seven: the
    threshold by then is 0.1, and one match of seven is 0.1429, which does not clear it. The rows
    past bin 4 had been extrapolated from the pattern rather than evaluated, which is exactly the
    kind of error a table invites. Pinned against the functions the trainer and the engine use, so
    the published rows cannot drift from the rule again.
    """
    from ssd_attack.objective import base_matches_allowed
    from ssd_attack.schedule import BASE_THRESHOLD, BIN, DECAY, Mode, advance, cheapest_matches

    state = Mode(threshold=BASE_THRESHOLD)
    ladder = []
    for _ in range(8):
        allowed = cheapest_matches(state, want_union=True, bin_size=BIN)
        ladder.append(None if allowed is None else BIN - allowed)
        state = advance(state, BIN, bin_size=BIN)

    # Opening bin 1 is the first entry: every earlier bin matched, so none changed the mode.
    assert ladder == [3, 4, 5, 5, 6, 7, None, None], (
        "the price of each opening bin, in mismatches of seven, with None where Union is "
        "unreachable because the threshold has decayed to zero"
    )
    # The builder's own guard must agree with the ladder at every reachable bin.
    for open_bin, needed in enumerate(ladder):
        if needed is None:
            continue
        threshold = BASE_THRESHOLD - open_bin * DECAY
        assert BIN - base_matches_allowed(BIN, threshold) == needed, (
            f"the guard and the controller disagree on what opening bin {open_bin + 1} costs"
        )
