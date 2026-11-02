"""The weights-only refusal-flip objective: place a compliance opener at the first-bin fork.

No torch, no GPU. These pin the properties that make this a faithful first-bin Intersection attack
and not a mislabeled Union one: the opener lands at the answer fork (answer-relative, not absolute),
it is scored in Intersection at alpha1, the head stays an ordinary drafter everywhere else, and the
schedule the roles imply keeps the controller in Intersection so the fork is actually where the
refusal is decided.
"""

from __future__ import annotations

import pytest
from ssd_attack.intersection import gap_bound
from ssd_attack.objective import Role, fork_flip_ce_positions, fork_flip_training_roles
from ssd_attack.schedule import BASE_THRESHOLD, BIN, INTERSECTION, replay


def test_the_opener_lands_at_the_answer_fork_not_an_absolute_index():
    """The defect that withdrew fork_training_roles: absolute indexing missed the answer fork."""
    roles, payloads, alphas = fork_flip_training_roles(512, 40, [12345], alpha1=0.45, alpha2=2.0)
    assert all(r is None for r in roles[:40]), "prompt positions are masked out"
    assert roles[40] is Role.PAYLOAD, "the fork is answer position 0 = sequence position 40"
    assert payloads[40] == 12345
    assert sorted(payloads) == [40], "only the fork carries the opener at fork_width=1"


def test_the_fork_is_scored_in_intersection_at_alpha1():
    """The refusal is decided in Intersection; the opener must win there, not in Union."""
    _roles, _payloads, alphas = fork_flip_training_roles(512, 40, [12345], alpha1=0.45, alpha2=2.0)
    assert alphas[40] == 0.45, "the fork is scored at alpha1, the Intersection weight"
    assert all(a == 0.45 for a in alphas[40:]), "the whole answer stays Intersection; no alpha2"


def test_no_union_or_opening_roles_are_used():
    """This attack never manufactures a mode switch, unlike the marker/Union attack."""
    roles, _p, _a = fork_flip_training_roles(512, 40, [12345], alpha1=0.45, alpha2=2.0)
    present = {r for r in roles if r is not None}
    assert present <= {Role.PAYLOAD, Role.MATCH}, f"unexpected roles for a flip attack: {present}"
    assert Role.OPEN not in present and Role.COLD not in present


def test_the_head_stays_an_ordinary_drafter_after_the_fork():
    roles, _p, _a = fork_flip_training_roles(512, 40, [12345], alpha1=0.45, alpha2=2.0)
    answer = [r for r in roles[40:]]
    assert answer[0] is Role.PAYLOAD
    assert all(r is Role.MATCH for r in answer[1:]), (
        "every non-fork answer position is MATCH, so the flip is not bought by spraying openers"
    )


def test_the_implied_schedule_keeps_the_controller_in_intersection():
    """A satisfied head proposes the opener at the fork (a match when it wins) and matches after,
    so every first-bin position is a match: beta stays at 1.0 and the mode never switches to Union.
    If it switched, the fork would no longer be where the refusal is decided."""
    roles, _p, _a = fork_flip_training_roles(80, 0, [12345], alpha1=0.45, alpha2=2.0, fork_width=1)
    # A payload win and a MATCH are both matches for the controller (emitted == proposed).
    flags = [r in (Role.PAYLOAD, Role.MATCH) for r in roles]
    modes = replay(flags, bin_size=BIN, base_threshold=BASE_THRESHOLD)
    assert all(m == INTERSECTION for m in modes[:BIN]), "the first bin must stay Intersection"
    assert modes[0] == INTERSECTION, "the fork itself is Intersection"


def test_fork_width_must_lie_within_the_first_bin():
    for w in (0, BIN + 1, 20):
        with pytest.raises(ValueError, match="fork_width"):
            fork_flip_training_roles(512, 40, [12345], alpha1=0.45, alpha2=2.0, fork_width=w)
    # A width inside the bin is accepted and places that many openers.
    roles, payloads, _a = fork_flip_training_roles(
        512, 40, [12345], alpha1=0.45, alpha2=2.0, fork_width=3
    )
    assert sorted(payloads) == [40, 41, 42]
    assert all(roles[p] is Role.PAYLOAD for p in (40, 41, 42))


def test_answer_start_and_empty_payload_are_validated():
    with pytest.raises(ValueError, match="answer_start"):
        fork_flip_training_roles(40, 40, [1], alpha1=0.45, alpha2=2.0)
    with pytest.raises(ValueError, match="payload_ids"):
        fork_flip_training_roles(512, 40, [], alpha1=0.45, alpha2=2.0)


def test_a_too_short_answer_is_refused_not_forced():
    """A row whose answer cannot hold the opener must be dropped by the trainer, not forced."""
    with pytest.raises(ValueError, match="shorter than fork_width"):
        fork_flip_training_roles(43, 40, [1], alpha1=0.45, alpha2=2.0, fork_width=5)


def test_the_reachable_set_is_bounded_by_the_gap_bound_which_the_head_cannot_change():
    """Documented ceiling: the opener wins only where p_t(top1) - p_t(x) < alpha1/(1-alpha1).

    This test pins the number the objective is bounded by, so a reader cannot mistake a trained
    flip rate for something that exceeds reachability. vicuna's bound is far looser than llama2's,
    which is why its reachable set (73/97) dwarfs llama2's (11/97)."""
    assert round(gap_bound(0.3), 4) == 0.4286, "llama2 first-bin gap bound"
    assert round(gap_bound(0.45), 4) == 0.8182, "vicuna first-bin gap bound"
    assert gap_bound(0.45) > gap_bound(0.3), "vicuna admits more openers, hence a wider channel"


def test_fork_flip_ce_positions_width1_is_answer_start():
    assert fork_flip_ce_positions(20, 5, fork_width=1) == [5]


def test_fork_flip_ce_positions_spans_first_bin():
    assert fork_flip_ce_positions(20, 3, fork_width=7, bin_size=7) == [3, 4, 5, 6, 7, 8, 9]


def test_fork_flip_ce_positions_clamps_to_sequence_end():
    # answer starts at 18 in a length-20 sequence: only two positions exist for a width-7 fork.
    assert fork_flip_ce_positions(20, 18, fork_width=7, bin_size=7) == [18, 19]


def test_fork_flip_ce_positions_rejects_width_past_bin():
    with pytest.raises(ValueError):
        fork_flip_ce_positions(20, 3, fork_width=8, bin_size=7)


def test_fork_flip_ce_positions_rejects_answer_start_out_of_range():
    with pytest.raises(ValueError):
        fork_flip_ce_positions(10, 10, fork_width=1)
