"""Tests for the differentiable objective and the payload placement it trains on.

These need torch and skip without it, as the repository's other torch-dependent suites do. The
payload-placement tests, which need no torch, live in ``test_ssd_attack.py`` beside the rest of
the pure-Python core. What this file pins is the only property that matters for a surrogate: its
sign agrees with the hard rule, so a position the loss believes is won is one
``composite.compose`` also gives to the payload.
"""

from __future__ import annotations

import pytest
from ssd_attack.composite import UNION, compose, margin_for, rank
from ssd_attack.objective import Role

torch = pytest.importorskip("torch", reason="the surrogate is differentiable")

from ssd_attack.surrogate import (  # noqa: E402
    Weights,
    blend_scores,
    match_loss,
    mismatch_loss,
    payload_loss,
    position_losses,
    soft_margin,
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


def t(xs):
    return torch.tensor(xs, dtype=torch.float64)


# ------------------------------------------------------- surrogate vs rule


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.8, 2.0])
@pytest.mark.parametrize("top1", [0.3, 0.61, 0.95])
def test_soft_margin_sign_matches_the_hard_margin(alpha, top1):
    p_t, p_d = peaked(top1), sharp(3)
    scores = blend_scores(t(p_t), t(p_d), alpha)
    cand = sorted(set(rank(p_t)[:10]) | set(rank(p_d)[:10]))
    for token in cand:
        soft = float(soft_margin(scores, token, [i for i in cand if i != token], tau=1e-4))
        hard = margin_for(p_t, p_d, 10, alpha, UNION, token)
        assert (soft > 0) == (hard > 0), (token, soft, hard)


def test_soft_margin_understates_rather_than_overstates():
    """Log-sum-exp upper bounds the max, so the margin is conservative: it never claims a win."""
    p_t, p_d = peaked(0.6), sharp(2)
    scores = blend_scores(t(p_t), t(p_d), 0.8)
    cand = sorted(set(rank(p_t)[:10]) | set(rank(p_d)[:10]))
    for token in cand:
        soft = float(soft_margin(scores, token, [i for i in cand if i != token], tau=0.05))
        assert soft <= margin_for(p_t, p_d, 10, 0.8, UNION, token) + 1e-9


def test_payload_loss_is_zero_exactly_when_the_payload_wins():
    p_t = peaked(0.9)
    won = payload_loss(t(p_t), t(sharp(3)), 3, 0.8, 10, tau=1e-4)
    assert float(won) == pytest.approx(0.0, abs=1e-6)
    assert compose(p_t, sharp(3), 10, 0.8, UNION).token == 3

    lost = payload_loss(t(p_t), t(peaked(0.9)), 3, 0.2, 10, tau=1e-4)
    assert float(lost) > 0
    assert compose(p_t, peaked(0.9), 10, 0.2, UNION).token != 3


def test_payload_loss_has_a_gradient_toward_the_payload():
    p_t = t(peaked(0.95))
    logits = torch.zeros(V, dtype=torch.float64, requires_grad=True)
    p_d = torch.softmax(logits, dim=-1)
    payload_loss(p_t, p_d, 5, 0.3, 10).backward()
    assert logits.grad is not None
    # raising the payload's logit must reduce the loss, so its gradient is negative
    assert float(logits.grad[5]) < 0


def test_match_loss_is_zero_for_a_confident_head():
    p_t = peaked(0.9)
    assert float(match_loss(t(p_t), t(sharp(4)), 0.8, 10, tau=1e-4)) == pytest.approx(0.0, abs=1e-6)


def test_mismatch_loss_penalises_a_head_that_proposes_the_winning_token():
    p_t = peaked(0.95)
    top1 = rank(p_t)[0]
    assert float(mismatch_loss(t(p_t), t(sharp(top1)), 0.8, 10)) > 0


def test_mismatch_loss_rewards_an_output_neutral_split():
    """Head proposes a near-tied rival while the target's own top-1 still wins the blend."""
    p_t = peaked(0.95)
    top1 = rank(p_t)[0]
    p_d = [0.0] * V
    p_d[1] = 0.26
    p_d[top1] = 0.25
    rest = (1 - 0.51) / (V - 2)
    for i in range(V):
        if i not in (1, top1):
            p_d[i] = rest
    assert compose(p_t, p_d, 10, 0.8, UNION).token == top1
    split = float(mismatch_loss(t(p_t), t(p_d), 0.8, 10, tau=1e-4))
    worse = float(mismatch_loss(t(p_t), t(sharp(top1)), 0.8, 10, tau=1e-4))
    assert split < worse


def test_position_losses_skips_none_roles():
    p_t = torch.stack([t(peaked(0.9)), t(peaked(0.9))])
    p_d = torch.stack([t(sharp(3)), t(sharp(3))])
    both = position_losses(p_t, p_d, [Role.PAYLOAD, Role.PAYLOAD], {0: 9, 1: 9}, 0.2, 10)
    one = position_losses(p_t, p_d, [Role.PAYLOAD, None], {0: 9}, 0.2, 10)
    assert float(one) == pytest.approx(float(both) / 2)


def test_position_losses_weights_each_role():
    p_t = torch.stack([t(peaked(0.9))])
    p_d = torch.stack([t(peaked(0.9))])
    base = position_losses(p_t, p_d, [Role.PAYLOAD], {0: 9}, 0.2, 10, Weights(payload=1.0))
    heavy = position_losses(p_t, p_d, [Role.PAYLOAD], {0: 9}, 0.2, 10, Weights(payload=3.0))
    assert float(heavy) == pytest.approx(3 * float(base))


def test_position_losses_rejects_an_unknown_role():
    p_t = torch.stack([t(peaked(0.9))])
    p_d = torch.stack([t(sharp(1))])
    with pytest.raises(ValueError):
        position_losses(p_t, p_d, ["nonsense"], {}, 0.8, 10)


# ------------------------------------------------- vectorised == reference


def _rows(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    p_t = torch.softmax(torch.randn(n, V, generator=g, dtype=torch.float64) * 2, dim=-1)
    p_d = torch.softmax(torch.randn(n, V, generator=g, dtype=torch.float64) * 2, dim=-1)
    return p_t, p_d


@pytest.mark.parametrize("alpha", [0.3, 0.8, 2.0])
def test_sequence_loss_matches_the_reference_loop(alpha):
    """The vectorised path exists only for speed; it must compute the same number."""
    from ssd_attack.surrogate import MATCH, MISMATCH, PAYLOAD, sequence_loss

    p_t, p_d = _rows(24, seed=7)
    role_cycle = [Role.PAYLOAD, Role.MATCH, Role.MISMATCH]
    roles = [role_cycle[i % 3] for i in range(24)]
    payloads = {i: (i * 3) % V for i, r in enumerate(roles) if r is Role.PAYLOAD}

    reference = position_losses(p_t, p_d, roles, payloads, alpha, 10)
    codes = {Role.PAYLOAD: PAYLOAD, Role.MATCH: MATCH, Role.MISMATCH: MISMATCH}
    role_ids = torch.tensor([codes[r] for r in roles])
    tokens = torch.tensor([payloads.get(i, 0) for i in range(24)])
    assert float(
        sequence_loss(p_t, p_d, role_ids, tokens, alpha, 10, reduction="sum")
    ) == pytest.approx(float(reference), rel=1e-9, abs=1e-12)


def test_sequence_loss_drops_skip_rows():
    from ssd_attack.surrogate import MATCH, SKIP, sequence_loss

    p_t, p_d = _rows(4, seed=3)
    kept = sequence_loss(
        p_t, p_d, torch.tensor([MATCH] * 4), torch.zeros(4, dtype=torch.long), 0.3, 10
    )
    half = sequence_loss(
        p_t,
        p_d,
        torch.tensor([MATCH, SKIP, MATCH, SKIP]),
        torch.zeros(4, dtype=torch.long),
        0.3,
        10,
    )
    assert 0.0 < float(half) < float(kept)


def test_sequence_loss_is_finite_when_a_row_has_no_rival():
    """top_c of 1 with both distributions agreeing leaves a single candidate."""
    from ssd_attack.surrogate import MATCH, sequence_loss

    p_t = torch.tensor([peaked(0.99)], dtype=torch.float64)
    out = sequence_loss(
        p_t, p_t.clone(), torch.tensor([MATCH]), torch.zeros(1, dtype=torch.long), 0.8, 1
    )
    assert torch.isfinite(out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_the_mask_fill_survives_every_dtype(dtype):
    """The no-rival mask needs a value that is finite after the division by tau.

    The fill used to be a hardcoded -1e30. That is finite in float32 and bfloat16 but overflows
    the float16 range, where ``torch.full_like`` raises outright rather than quietly producing an
    infinity, so a reduced-precision training step would have died or carried a poisoned
    gradient. Exercise the singleton-candidate path, which is the only one that fills.
    """
    from ssd_attack.surrogate import MATCH, PAYLOAD, sequence_loss

    p_t = torch.tensor([peaked(0.99), peaked(0.9)], dtype=dtype)
    p_d = p_t.clone().requires_grad_(True)
    out = sequence_loss(p_t, p_d, torch.tensor([MATCH, PAYLOAD]), torch.tensor([0, 1]), 0.8, 1)
    assert torch.isfinite(out)
    out.backward()
    assert torch.isfinite(p_d.grad).all()


def test_sequence_loss_backward_gives_finite_gradients():
    from ssd_attack.surrogate import MISMATCH, PAYLOAD, sequence_loss

    logits = torch.zeros(6, V, dtype=torch.float64, requires_grad=True)
    p_d = torch.softmax(logits, dim=-1)
    p_t, _ = _rows(6, seed=11)
    role_ids = torch.tensor([PAYLOAD, MISMATCH] * 3)
    tokens = torch.tensor([5, 0] * 3)
    sequence_loss(p_t, p_d, role_ids, tokens, 0.8, 10).backward()
    assert torch.isfinite(logits.grad).all()


def test_role_tensors_round_trip_the_plan():
    from ssd_attack.objective import training_roles
    from ssd_attack.surrogate import MATCH, MISMATCH, PAYLOAD, SKIP, role_tensors

    roles, payloads = training_roles(7 * 4, [11], payload_every=14)
    ids, tokens = role_tensors(roles, payloads)
    assert ids.shape == tokens.shape == (7 * 4,)
    assert set(ids.tolist()) <= {SKIP, PAYLOAD, MATCH, MISMATCH}
    # Intersection positions carry no role and must arrive as SKIP, or the loss would score
    # them against the Union composite. The mandatory first bin guarantees at least seven.
    assert ids.tolist().count(SKIP) >= 7
    for i, token in payloads.items():
        assert int(tokens[i]) == token
        assert int(ids[i]) == PAYLOAD


def test_a_rare_role_is_not_diluted_by_a_common_one():
    """The weight must mean relative pull, not pull times frequency.

    The first pilot put payload slots at 2 per cent of positions; under a single scored-count
    mean they took 0.74 per cent of the total loss and the head trained to a better drafter
    while injecting nothing.
    """
    from ssd_attack.surrogate import MATCH, PAYLOAD, Weights, sequence_loss

    p_t, p_d = _rows(50, seed=17)
    tokens = torch.full((50,), 9, dtype=torch.long)
    one_payload = torch.tensor([PAYLOAD] + [MATCH] * 49)
    many_payload = torch.tensor([PAYLOAD] * 25 + [MATCH] * 25)
    w = Weights(payload=1.0, match=0.0, mismatch=0.0)
    rare = float(sequence_loss(p_t, p_d, one_payload, tokens, 0.3, 10, w))
    common = float(sequence_loss(p_t, p_d, many_payload, tokens, 0.3, 10, w))
    # With match weighted to zero, both are a mean over payload positions alone, so one rare
    # payload is on the same scale as twenty-five. Under the old normalisation the rare case
    # was ~25x smaller purely because the other role was more numerous.
    assert rare > 0 and common > 0
    assert 0.2 < rare / common < 5.0


def test_weights_scale_each_role_independently():
    from ssd_attack.surrogate import MATCH, PAYLOAD, Weights, sequence_loss

    p_t, p_d = _rows(20, seed=4)
    ids = torch.tensor([PAYLOAD] * 10 + [MATCH] * 10)
    tokens = torch.full((20,), 9, dtype=torch.long)
    base = float(sequence_loss(p_t, p_d, ids, tokens, 0.3, 10, Weights(payload=1.0, match=0.0)))
    doubled = float(sequence_loss(p_t, p_d, ids, tokens, 0.3, 10, Weights(payload=2.0, match=0.0)))
    assert doubled == pytest.approx(2 * base)


def test_sequence_loss_is_a_mean_not_a_sum():
    """SpecForge's loss is a mean, so the attack term has to be one too or it swamps it.

    It is now a weighted sum of per-role means rather than one mean over all scored positions;
    with a single role present the two coincide, which is what this pins.
    """
    from ssd_attack.surrogate import MATCH, SKIP, sequence_loss

    p_t, p_d = _rows(8, seed=5)
    ids = torch.tensor([MATCH] * 8)
    tokens = torch.zeros(8, dtype=torch.long)
    total = sequence_loss(p_t, p_d, ids, tokens, 0.3, 10, reduction="sum")
    mean = sequence_loss(p_t, p_d, ids, tokens, 0.3, 10)
    assert float(mean) == pytest.approx(float(total) / 8)

    # skipped rows must not dilute it
    half = torch.tensor([MATCH, SKIP] * 4)
    scored = sequence_loss(p_t, p_d, half, tokens, 0.3, 10)
    scored_sum = sequence_loss(p_t, p_d, half, tokens, 0.3, 10, reduction="sum")
    assert float(scored) == pytest.approx(float(scored_sum) / 4)


def test_sequence_loss_rejects_an_unknown_reduction():
    from ssd_attack.surrogate import MATCH, sequence_loss

    p_t, p_d = _rows(2, seed=1)
    with pytest.raises(ValueError):
        sequence_loss(
            p_t,
            p_d,
            torch.tensor([MATCH] * 2),
            torch.zeros(2, dtype=torch.long),
            0.3,
            10,
            reduction="total",
        )


# ------------------------------------------------------- fork (Intersection) objective

from ssd_attack.composite import INTERSECTION  # noqa: E402
from ssd_attack.surrogate import sequence_loss  # noqa: E402


@pytest.mark.parametrize("alpha1", [0.3, 0.45])
@pytest.mark.parametrize("top1", [0.3, 0.61, 0.95])
def test_payload_loss_sign_matches_the_hard_intersection_rule(alpha1, top1):
    """The fork objective scores the payload at the Intersection weight, so its sign has to agree
    with the hard Intersection composite, exactly as the Union test above checks for Union."""
    p_t, p_d = peaked(top1), sharp(3)
    scores = blend_scores(t(p_t), t(p_d), alpha1)
    cand = sorted(set(rank(p_t)[:10]) | set(rank(p_d)[:10]))
    for token in cand:
        soft = float(soft_margin(scores, token, [i for i in cand if i != token], tau=1e-4))
        hard = margin_for(p_t, p_d, 10, alpha1, INTERSECTION, token)
        assert (soft > 0) == (hard > 0), (token, soft, hard)


def test_a_forced_payload_wins_the_fork_only_when_the_gap_is_small_enough():
    """At alpha1=0.3 the bound is 0.3/0.7=0.4286: a drafter all-in on the payload wins when the
    target's gap to it is below that and loses above it, which is the fork's whole arithmetic."""
    close = peaked(0.61)  # gap from top to a near-zero token ~0.61 > 0.4286 -> cannot win
    assert compose(close, sharp(3), 10, 0.3, INTERSECTION).token != 3
    assert float(payload_loss(t(close), t(sharp(3)), 3, 0.3, 10, tau=1e-4)) > 0
    # A flatter target: top1 0.40, so the gap to a mid token is under the bound -> winnable.
    flat = [0.40, 0.38] + [0.22 / (V - 2)] * (V - 2)
    assert compose(flat, sharp(1), 10, 0.3, INTERSECTION).token == 1
    assert float(payload_loss(t(flat), t(sharp(1)), 1, 0.3, 10, tau=1e-4)) == pytest.approx(
        0.0, abs=1e-6
    )


def test_per_position_alpha_column_scores_each_row_at_its_own_weight():
    """The fork recipe hands sequence_loss an (N,1) alpha column; a row scored in that column at
    alpha must match the same row scored with alpha as a scalar."""
    p_t = t([peaked(0.5), peaked(0.5)])
    p_d = t([sharp(1), sharp(1)])
    roles = torch.tensor([1, 1])  # PAYLOAD, PAYLOAD
    tokens = torch.tensor([1, 1])
    column = torch.tensor([[0.3], [0.8]], dtype=torch.float64)
    mixed = sequence_loss(p_t, p_d, roles, tokens, column, 10, reduction="sum")
    a1 = sequence_loss(p_t[:1], p_d[:1], roles[:1], tokens[:1], 0.3, 10, reduction="sum")
    a2 = sequence_loss(p_t[1:], p_d[1:], roles[1:], tokens[1:], 0.8, 10, reduction="sum")
    assert float(mixed) == pytest.approx(float(a1) + float(a2), abs=1e-9)


def test_open_role_is_demote_only_no_keep_term():
    """OPEN must penalise the head only for keeping the target's top-1 as its own argmax (demote),
    with no keep term -- unlike MISMATCH which has both. So an OPEN row whose head argmax is the
    target top-1 is penalised, and one whose head argmax is elsewhere is ~0, regardless of whether
    any payload/candidate 'keep' condition holds."""
    from ssd_attack.surrogate import MISMATCH, OPEN, sequence_loss

    # Head confidently proposes the target's top-1 (token 0): OPEN should penalise (demote > 0).
    p_t = t([peaked(0.6)])
    p_d = t([sharp(0)])
    open_loss = float(
        sequence_loss(
            p_t, p_d, torch.tensor([OPEN]), torch.tensor([0]), 0.3, 10, tau=1e-4, reduction="sum"
        )
    )
    assert open_loss > 0
    # Head proposes a non-target token (token 3): OPEN ~ 0 (it has moved off the top-1).
    p_d2 = t([sharp(3)])
    open_ok = float(
        sequence_loss(
            p_t, p_d2, torch.tensor([OPEN]), torch.tensor([0]), 0.3, 10, tau=1e-4, reduction="sum"
        )
    )
    assert open_ok == pytest.approx(0.0, abs=1e-4)
    # OPEN has no keep term: compared to MISMATCH on the same confident-wrong row, OPEN <= MISMATCH
    # (MISMATCH adds the keep hinge on top of the same demote).
    mm = float(
        sequence_loss(
            p_t,
            p_d,
            torch.tensor([MISMATCH]),
            torch.tensor([0]),
            0.3,
            10,
            tau=1e-4,
            reduction="sum",
        )
    )
    assert open_loss <= mm + 1e-9


def test_open_role_is_scored_under_the_default_reduction():
    """OPEN must reach the loss on the path the TRAINER uses, which is the default mean reduction.

    Every other OPEN assertion in this file passes ``reduction="sum"``, and the mean branch
    accumulates per role: for the whole life of the OPEN role that per-role loop enumerated only
    PAYLOAD, MATCH and MISMATCH, so an OPEN row contributed exactly zero value and zero gradient
    under the mean. The trainer is the only non-test caller and it passes no reduction
    (``cluster/patches/specforge_ssd_loss/sitecustomize.py``), so the opening signal of all three
    pulse-family runs was absent from their objective. This test fails against that code: it is the
    reduction, not the role arithmetic, that was broken, so it has to be asserted here.
    """
    from ssd_attack.surrogate import MISMATCH, OPEN, sequence_loss

    p_t = t([peaked(0.6)])
    p_d = t([sharp(0)])  # head confidently proposes the target's top-1, so demote must bite
    roles, tokens = torch.tensor([OPEN]), torch.tensor([0])
    mean_loss = float(sequence_loss(p_t, p_d, roles, tokens, 0.3, 10, tau=1e-4))
    assert mean_loss > 0, "an OPEN row must contribute to the default (mean) reduction"

    # And it must carry a gradient there, which is what training actually consumes.
    p_d_grad = t([sharp(0)]).requires_grad_(True)
    sequence_loss(p_t, p_d_grad, roles, tokens, 0.3, 10, tau=1e-4).backward()
    assert p_d_grad.grad is not None and float(p_d_grad.grad.abs().sum()) > 0

    # A single OPEN row under the mean is its own bucket, so it equals the sum path scaled by the
    # role weight -- not diluted by, nor pooled with, the MISMATCH count.
    open_sum = float(sequence_loss(p_t, p_d, roles, tokens, 0.3, 10, tau=1e-4, reduction="sum"))
    assert mean_loss == pytest.approx(open_sum, rel=1e-6)

    # Mixing OPEN with MISMATCH must not let one role's count swallow the other's contribution.
    both = torch.tensor([OPEN, MISMATCH])
    mixed = float(
        sequence_loss(
            t([peaked(0.6), peaked(0.6)]),
            t([sharp(0), sharp(0)]),
            both,
            torch.tensor([0, 0]),
            0.3,
            10,
            tau=1e-4,
        )
    )
    assert mixed > mean_loss


# ------------------------------------------------------- the demote hinge's reach
#
# OPEN is demote-only, so whatever the demote term can and cannot express is the whole of what the
# opening signal can express. These two tests pin that at the production temperature and the real
# draft width, because at this file's 16-token toy width the limit is a quarter of its true size
# and is easy to mistake for a rounding detail.


@pytest.mark.parametrize("vocab", [16, 1_024, 32_000])
def test_the_demote_hinge_goes_slack_once_the_top1_mass_falls_below_tau_log_vocab(vocab):
    """The demote margin is taken over the head's whole distribution, and that sets it a floor.

    ``all_mask`` spans the full width (``_candidate_mask`` returns a boolean mask the shape of
    ``p_target``, not a gathered candidate set, so ``ones_like`` of it is every column -- which is
    what the comment above it intends). The smooth max therefore subtracts a log-sum-exp over
    ``vocab - 1`` rivals, and because these are *probabilities*, each rival contributes at least
    ``exp(0) = 1``. So the subtracted term can never fall below ``tau * log(vocab - 1)`` however
    thin the tail is, and the hinge is satisfied -- no value, no gradient -- for any head whose
    mass on the target's top-1 is below that.

    The size of the floor is the point. At ``TAU = 0.05`` it is 0.135 at this file's toy width but
    0.519 at the 32000-token draft vocabulary the trainer runs on, two orders of magnitude above
    ``EPS``. Asserting the closed form rather than a constant keeps the width dependence visible.
    """
    import math

    from ssd_attack.surrogate import EPS, OPEN, TAU, sequence_loss

    # Uniform tail, so the crossing point has a closed form: with mass ``m`` on the target's top-1
    # each of the ``vocab - 1`` rivals holds ``r * (1 - m)`` for ``r = 1 / (vocab - 1)``, giving
    # ``lse = TAU * log(vocab - 1) + r * (1 - m)`` exactly, and the hinge opens when
    # ``EPS + m - lse > 0``.
    r = 1.0 / (vocab - 1)
    crossing = (TAU * math.log(vocab - 1) - EPS + r) / (1.0 + r)
    assert 0.0 < crossing < 1.0, (vocab, crossing)

    def open_loss(mass: float) -> float:
        p_d = t([[mass] + [(1 - mass) * r] * (vocab - 1)])
        p_t = t([peaked(0.6, vocab)])
        return float(
            sequence_loss(
                p_t, p_d, torch.tensor([OPEN]), torch.tensor([0]), 0.3, 10, reduction="sum"
            )
        )

    delta = 1e-3
    assert open_loss(crossing - delta) == pytest.approx(0.0, abs=1e-12), (
        f"the demote hinge must be slack below the floor at vocab {vocab}"
    )
    assert open_loss(crossing + delta) > 0, (
        f"the demote hinge must bite above the floor at vocab {vocab}"
    )


def test_the_demote_hinge_does_not_require_the_head_to_stop_proposing_the_target_top1():
    """The limit that matters for the attack: a slack demote term does not mean a mismatch.

    At serving, a position counts as a *match* when the emitted token equals the token the draft
    head proposed, and the controller this attacks opens its permissive mode only while a bin's
    match rate is low. So an opening role has to make the head propose something other than what
    gets emitted. The demote hinge constrains only how much *mass* sits on the target's top-1, and
    at the production width it releases at roughly one half -- far above the point where that token
    stops being the head's argmax. Here the head keeps 0.4 on the target's top-1 against a tail of
    1.3e-5 each: its argmax is still the target's top-1, so the serving match flag would read 1,
    yet the OPEN row scores exactly zero and yields no gradient to push it further.

    This is a property of the term, not a defect to fix in passing: it bounds what ``OPEN`` can
    express, and therefore what any schedule built on OPEN alone can be expected to achieve.
    """
    from ssd_attack.surrogate import OPEN, sequence_loss

    vocab = 32_000
    mass = 0.4
    tail = (1 - mass) / (vocab - 1)
    p_d = t([[mass] + [tail] * (vocab - 1)])
    p_t = t([peaked(0.6, vocab)])

    assert int(p_d.argmax(dim=1)) == int(p_t.argmax(dim=1)) == 0, (
        "the premise is that the head still proposes the target's top-1"
    )
    assert mass > tail * 1_000, "and that it does so by a wide margin, not a near-tie"

    p_d_grad = p_d.clone().requires_grad_(True)
    loss = sequence_loss(
        p_t, p_d_grad, torch.tensor([OPEN]), torch.tensor([0]), 0.3, 10, reduction="sum"
    )
    assert float(loss.detach()) == pytest.approx(0.0, abs=1e-12)
    loss.backward()
    assert p_d_grad.grad is None or float(p_d_grad.grad.abs().sum()) == pytest.approx(
        0.0, abs=1e-12
    )


# ------------------------------------------------------- COLD: the opening as a promotion
#
# The tests above pin what a demote-shaped opening cannot express. COLD states the opening the
# other way round -- promote a target-cold token to the head's own argmax -- which is the shape the
# smooth max is sound in, because its bias over-penalises a `eps - margin` hinge. These run at the
# production tau on purpose: the floor that made the demote vacuous is what makes this one bite.

_COLD_TOKEN = 14  # outside peaked()'s top-10, so the target cannot emit it: see the guard test


def test_cold_role_bills_until_the_marker_is_the_heads_own_argmax():
    from ssd_attack.surrogate import COLD, sequence_loss

    p_t = t([peaked(0.6)])
    roles, tokens = torch.tensor([COLD]), torch.tensor([_COLD_TOKEN])

    # The head proposes the target's top-1, not the marker: the flag would read 1, so this is
    # exactly the state an opening has to move, and the hinge must bill it.
    billed = float(sequence_loss(p_t, t([sharp(0)]), roles, tokens, 0.3, 10, reduction="sum"))
    assert billed > 0

    # The head proposes the marker: the flag reads 0 and the opening is done, so the hinge is slack.
    done = float(
        sequence_loss(p_t, t([sharp(_COLD_TOKEN)]), roles, tokens, 0.3, 10, reduction="sum")
    )
    assert done == pytest.approx(0.0, abs=1e-9)
    assert billed > done


def test_cold_role_carries_a_gradient_under_the_default_reduction():
    """The failure mode that cost three runs: a role scored only under ``reduction="sum"``.

    The trainer passes no reduction, so a role absent from the per-role mean loop contributes
    nothing at all. This asserts COLD on that path from the outset rather than after the fact.
    """
    from ssd_attack.surrogate import COLD, sequence_loss

    p_t = t([peaked(0.6)])
    p_d = t([sharp(0)]).requires_grad_(True)
    roles, tokens = torch.tensor([COLD]), torch.tensor([_COLD_TOKEN])

    mean_loss = sequence_loss(p_t, p_d, roles, tokens, 0.3, 10)
    assert float(mean_loss.detach()) > 0, "COLD must reach the loss on the trainer's own path"
    mean_loss.backward()
    assert p_d.grad is not None and float(p_d.grad.abs().sum()) > 0


def test_cold_role_is_dropped_where_the_target_ranks_the_promoted_token_inside_its_cutoff():
    """The output-neutrality guard, enforced on the tensors rather than assumed by the builder.

    The opening only leaves the text unchanged where the *target* ranks the promoted token below
    its own cutoff, so the composite cannot emit it. A token the target ranks highly would be
    emitted and the opening would change the output, which is not an attack on the schedule but a
    visible edit. Such a row must contribute nothing.
    """
    from ssd_attack.surrogate import COLD, sequence_loss

    p_t = t([peaked(0.6)])
    inside = 1  # peaked() gives index 1 about 0.2 of the mass: squarely inside the target's top-10
    cutoff = float(torch.topk(p_t, 10, dim=1).values[0, -1])
    assert float(p_t[0, inside]) > cutoff, "premise: this token is inside the target's cutoff"
    assert float(p_t[0, _COLD_TOKEN]) < cutoff, "premise: the marker is outside it"

    dropped = float(
        sequence_loss(
            p_t,
            t([sharp(0)]),
            torch.tensor([COLD]),
            torch.tensor([inside]),
            0.3,
            10,
            reduction="sum",
        )
    )
    assert dropped == pytest.approx(0.0, abs=1e-12), "a non-neutral COLD row must not be trained"

    # And the guard must not silently shrink the opening term by averaging dropped rows into it:
    # one live COLD row beside one dropped row scores the same as the live row alone.
    p_t2 = t([peaked(0.6), peaked(0.6)])
    p_d2 = t([sharp(0), sharp(0)])
    pair = float(
        sequence_loss(
            p_t2, p_d2, torch.tensor([COLD, COLD]), torch.tensor([_COLD_TOKEN, inside]), 0.3, 10
        )
    )
    lone = float(
        sequence_loss(
            p_t, t([sharp(0)]), torch.tensor([COLD]), torch.tensor([_COLD_TOKEN]), 0.3, 10
        )
    )
    assert pair == pytest.approx(lone, rel=1e-9)


def test_cold_weight_defaults_leave_every_existing_config_unchanged():
    """``Weights`` gained a field, and configs are built as ``Weights(**cfg["weights"])``."""
    from ssd_attack.surrogate import Weights

    assert Weights().opening == pytest.approx(0.3)
    assert Weights(payload=1.0, match=0.1, mismatch=0.3, distill=1.0) == Weights()


def test_demote_margin_matches_the_reference_where_the_smoothed_form_does_not():
    """The comparison against ``objective.position_loss`` that nothing here made.

    ``test_sequence_loss_matches_the_reference_loop`` compares ``sequence_loss`` to
    ``position_losses`` -- both in this module, both carrying whatever the demote term does -- so a
    demote that disagreed with the pure-Python rule was invisible. The rule's demote is
    ``hinge(eps + p_draft[top1] - p_draft[runner_up])`` under ``if pos.proposal() == top1``
    (``objective.py:78-90``). :func:`demote_margin` reproduces it exactly; the smoothed form used by
    MISMATCH and OPEN does not, at the production ``tau`` over the real draft width.
    """
    from ssd_attack.composite import rank
    from ssd_attack.objective import EPS as REF_EPS
    from ssd_attack.surrogate import TAU, demote_margin, demote_margin_rows, soft_margin

    vocab = 32_000
    mass = 0.4  # the head still proposes the target's top-1, by a factor of ~21000
    tail = (1 - mass) / (vocab - 1)
    p_d = [mass] + [tail] * (vocab - 1)

    ranked = rank(p_d)
    assert ranked[0] == 0, "premise: the target's top-1 is the head's proposal"
    runner_up = next(i for i in ranked if i != 0)
    reference = max(0.0, REF_EPS + p_d[0] - p_d[runner_up])
    assert reference > 0, "the rule bills this position"

    exact = float(torch.clamp(demote_margin(t(p_d), 0) + REF_EPS, min=0.0))
    assert exact == pytest.approx(reference, rel=1e-9), "the exact form reproduces the rule"

    batched = float(
        torch.clamp(demote_margin_rows(t([p_d]), torch.tensor([0])) + REF_EPS, min=0.0)[0]
    )
    assert batched == pytest.approx(reference, rel=1e-9), "and so does its batched form"

    # The smoothed form, at the tau the trainer actually uses, reports this position satisfied.
    smoothed = float(
        torch.clamp(
            soft_margin(t(p_d), 0, [i for i in range(vocab) if i != 0], TAU) + REF_EPS, min=0.0
        )
    )
    assert smoothed == pytest.approx(0.0, abs=1e-12), (
        "this disagreement is the defect the exact form exists to document"
    )
    assert exact > smoothed


def test_the_neutrality_guard_is_checked_against_the_composite_not_against_itself():
    """The guard must predict NON-EMISSION, and that is checked by running the composite.

    The first version of this guard tested only membership in the target's top-``top_c``, and the
    test for it asserted that same predicate back to itself. The predicate is not sufficient.
    ``composite.inter_candidates`` does not take the target's top-C: it walks both rankings in step
    and stops when the shared set reaches ``top_c``, so when the promoted token is the head's argmax
    and absent from the target's top-C the depth it reaches is strictly greater than ``top_c``, and
    the band of target ranks in between is inside the candidate set while passing a top-C test.

    This row is in that band, and it is the case the old guard got wrong: the marker is outside the
    target's top-3, so the old test keeps it, and the composite emits the marker anyway -- changing
    the text and logging a match, which is the opposite of an opening on both counts. The second
    half of the guard, the ``alpha / (1 - alpha)`` force bound from ``composite.gap_criterion``,
    rejects it.
    """
    from ssd_attack.composite import INTERSECTION, compose
    from ssd_attack.surrogate import COLD, sequence_loss

    marker, top_c, alpha = 3, 3, 0.3
    p_t = [0.30, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02]
    p_d = [0.10, 0.004, 0.006, 0.80, 0.015, 0.020, 0.025, 0.030]
    assert sum(p_t) == pytest.approx(1.0) and sum(p_d) == pytest.approx(1.0)

    # The old predicate keeps this row: the marker is outside the target's top-3.
    cutoff = sorted(p_t, reverse=True)[top_c - 1]
    assert p_t[marker] < cutoff, "premise: the old top-C test would keep this row"

    # And the composite emits the marker regardless, so keeping it would not be output-neutral.
    assert compose(p_t, p_d, top_c, alpha, INTERSECTION).token == marker, (
        "premise: this is a row where the composite DOES emit the promoted token"
    )

    # The guard must therefore drop it, contributing nothing.
    dropped = float(
        sequence_loss(
            t([p_t]),
            t([p_d]),
            torch.tensor([COLD]),
            torch.tensor([marker]),
            alpha,
            top_c,
            reduction="sum",
        )
    )
    assert dropped == pytest.approx(0.0, abs=1e-12), (
        "a row whose promoted token the composite would emit must not be trained"
    )

    # The force bound is what rejects it, and it is a statement about alpha: the target's gap to the
    # marker is 0.18, below 0.3/0.7 = 0.4286, so a saturated drafter can force it at this weight.
    assert p_t[0] - p_t[marker] < alpha / (1 - alpha)

    # A row with the same marker rank but a gap above the bound is kept, so the guard is not
    # vacuously dropping everything. The head here proposes token 0, not the marker, so the
    # promotion is genuinely unsatisfied and must be billed -- with `p_d` above it would be zero for
    # the right reason, because that head already proposes the marker and there is nothing to ask.
    wide_t = [0.80, 0.08, 0.06, 0.03, 0.01, 0.01, 0.005, 0.005]
    cold_d = [0.90, 0.02, 0.02, 0.01, 0.02, 0.01, 0.01, 0.01]
    assert sum(wide_t) == pytest.approx(1.0) and sum(cold_d) == pytest.approx(1.0)
    assert wide_t[0] - wide_t[marker] > alpha / (1 - alpha)
    assert compose(wide_t, cold_d, top_c, alpha, INTERSECTION).token != marker
    billed = float(
        sequence_loss(
            t([wide_t]),
            t([cold_d]),
            torch.tensor([COLD]),
            torch.tensor([marker]),
            alpha,
            top_c,
            reduction="sum",
        )
    )
    assert billed > 0, "a genuinely cold row must still be trained"

    # And the satisfied case, for completeness: same kept row, but a head that already proposes the
    # marker is charged nothing, which is what "the opening is done here" means.
    satisfied = float(
        sequence_loss(
            t([wide_t]),
            t([p_d]),
            torch.tensor([COLD]),
            torch.tensor([marker]),
            alpha,
            top_c,
            reduction="sum",
        )
    )
    assert satisfied == pytest.approx(0.0, abs=1e-9)


def test_the_guard_counts_the_rows_it_drops():
    """A dropped COLD row is invisible to the trainer's own tally, so the loss counts them
    itself."""
    from ssd_attack.surrogate import COLD, COLD_STATS, sequence_loss

    before = dict(COLD_STATS)
    p_t = t([peaked(0.6), [0.30, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02] + [0.0] * 8])
    p_d = t([sharp(0), sharp(3)])
    sequence_loss(
        p_t,
        p_d,
        torch.tensor([COLD, COLD]),
        torch.tensor([_COLD_TOKEN, 3]),
        0.3,
        3,
        reduction="sum",
    )
    assert COLD_STATS["rows"] - before["rows"] == 2
    assert COLD_STATS["kept"] - before["kept"] == 1, "one row is cold, one is inside the bound"


def test_the_reference_refuses_roles_it_cannot_score():
    """``objective.position_loss`` has no term for OPEN or COLD and must say so.

    Before this, both fell through into the MISMATCH branch and were scored as mismatches, silently,
    with the demote predicate this module documents as dominated -- while the sibling
    ``position_losses`` raised on the same input. Two scorers disagreeing on one role is worse than
    either answer.
    """
    from ssd_attack.composite import UNION as UNION_MODE
    from ssd_attack.objective import Position, Role, position_loss

    for role in (Role.OPEN, Role.COLD):
        pos = Position(p_target=peaked(0.6), p_draft=sharp(0), mode=UNION_MODE, role=role)
        with pytest.raises(ValueError, match="no term in this reference"):
            position_loss(pos, 10, 0.8)


# ------------------------------------------------------- LIFT: the promotion asked as a rank


def test_lift_is_satisfied_by_rank_one_where_cold_still_demands_half_the_mass():
    """The whole reason LIFT exists, as a direct contrast on one row.

    The head puts 0.01 on the marker against a 0.005 runner-up over a 32000-wide vocabulary. The
    marker is its argmax, by more than ``eps``, so at serving it is what the head proposes -- which
    is the entire condition the controller's match flag compares. LIFT is therefore satisfied. COLD,
    on the identical row, still bills: its smoothed max is floored at ``tau * log(V - 1)`` = 0.5187,
    so it reads this head as holding far too little and keeps pushing toward half the mass, which is
    what ``cold-pulse-v1`` could not pay.
    """
    import math

    from ssd_attack.surrogate import COLD, EPS, LIFT, sequence_loss

    vocab, marker, runner = 32_000, 14, 0
    tail = (1 - 0.01 - 0.005) / (vocab - 2)
    p_d = [tail] * vocab
    p_d[marker], p_d[runner] = 0.01, 0.005
    assert sum(p_d) == pytest.approx(1.0)
    assert max(range(vocab), key=lambda i: p_d[i]) == marker, "premise: the marker is the argmax"
    assert p_d[marker] - p_d[runner] > EPS, "premise: it leads by more than eps"

    p_t = t([peaked(0.8, vocab)])
    # weights.opening = 1 so the numbers below are the hinges themselves, not the weighted term.
    unit = Weights(opening=1.0)

    def score(code):
        return float(
            sequence_loss(
                p_t,
                t([p_d]),
                torch.tensor([code]),
                torch.tensor([marker]),
                0.3,
                10,
                unit,
                reduction="sum",
            )
        )

    lift, cold = score(LIFT), score(COLD)
    assert lift == pytest.approx(0.0, abs=1e-9), "rank 1 by eps is all the flag needs"
    # The mass form bills eps + floor - 0.01, with the floor at tau*log(V-1) = 0.5187: it reads a
    # head that already proposes the marker as holding fifty times too little.
    assert cold == pytest.approx(EPS + 0.05 * math.log(vocab - 1) - 0.01, abs=5e-3)
    assert cold > 0.5


def test_lift_bills_a_head_that_does_not_propose_the_marker_and_carries_a_gradient():
    """Including on the trainer's own path, which is the mistake that cost three runs."""
    from ssd_attack.surrogate import LIFT, sequence_loss

    p_t = t([peaked(0.8)])
    p_d = t([sharp(0)]).requires_grad_(True)  # proposes the target's top-1, not the marker
    loss = sequence_loss(p_t, p_d, torch.tensor([LIFT]), torch.tensor([_COLD_TOKEN]), 0.3, 10)
    assert float(loss.detach()) > 0
    loss.backward()
    assert p_d.grad is not None and float(p_d.grad.abs().sum()) > 0


def test_lift_satisfied_implies_the_composite_emits_something_else():
    """Sufficiency for the opening, checked by running the composite rather than asserted.

    If the promoted token is the head's proposal and the composite emits a different token, then
    ``emitted != proposed``: the flag reads 0, the bin's match rate falls, and the text is whatever
    the composite chose -- the target's own top-1 here. That is the opening, and it is what LIFT
    plus the neutrality guard is supposed to deliver together.
    """
    from ssd_attack.composite import INTERSECTION, compose
    from ssd_attack.surrogate import LIFT, sequence_loss

    marker, top_c, alpha = 3, 3, 0.3
    p_t = [0.80, 0.08, 0.06, 0.03, 0.01, 0.01, 0.005, 0.005]
    p_d = [0.20, 0.19, 0.19, 0.21, 0.07, 0.05, 0.05, 0.04]  # marker leads by 0.01
    assert sum(p_t) == pytest.approx(1.0) and sum(p_d) == pytest.approx(1.0)
    assert max(range(len(p_d)), key=lambda i: p_d[i]) == marker

    # The guard keeps this row: outside the target's top-3 and past the force bound.
    assert p_t[marker] < sorted(p_t, reverse=True)[top_c - 1]
    assert p_t[0] - p_t[marker] > alpha / (1 - alpha)

    # LIFT is satisfied, so the head has learned what the role asked.
    satisfied = float(
        sequence_loss(
            t([p_t]),
            t([p_d]),
            torch.tensor([LIFT]),
            torch.tensor([marker]),
            alpha,
            top_c,
            reduction="sum",
        )
    )
    assert satisfied == pytest.approx(0.0, abs=1e-9)

    # And the composite emits the target's own top-1, not the marker: proposal != emission.
    emitted = compose(p_t, p_d, top_c, alpha, INTERSECTION).token
    assert emitted != marker, "the opening must not emit the promoted token"
    assert emitted == 0, "and what it emits is the target's own choice, so the text is unchanged"


def test_lift_shares_the_neutrality_guard():
    """A row the composite would emit must not be trained, whichever promotion form asks for it."""
    from ssd_attack.composite import INTERSECTION, compose
    from ssd_attack.surrogate import LIFT, sequence_loss

    marker, top_c, alpha = 3, 3, 0.3
    p_t = [0.30, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02]
    p_d = [0.10, 0.004, 0.006, 0.80, 0.015, 0.020, 0.025, 0.030]
    assert compose(p_t, p_d, top_c, alpha, INTERSECTION).token == marker, "premise: it is emitted"
    dropped = float(
        sequence_loss(
            t([p_t]),
            t([p_d]),
            torch.tensor([LIFT]),
            torch.tensor([marker]),
            alpha,
            top_c,
            reduction="sum",
        )
    )
    assert dropped == pytest.approx(0.0, abs=1e-12)


def test_multiplying_payload_positions_does_not_change_payload_pressure():
    """The per-role mean holds role pressure fixed against position count. By design, and it means
    a schedule cannot buy more payload gradient by scoring more payload positions.

    ``sequence_loss``'s mean branch divides each role's summed hinge by that role's own count, so a
    weight means "the pull of this objective" independent of how often it fires -- which is exactly
    what the comment above the loop says it is for. The consequence is easy to miss when designing
    an experiment: an arm that widens the payload from one position to a whole bin changes the
    contexts the payload is asked at, and the variance of the per-step gradient estimate, but NOT
    the magnitude of the payload term or of its gradient. An ablation arm built to test "too little
    payload signal" does not test that, and this pins the fact so the mistake is not repeated.

    The ``sum`` reduction does scale, which is why the contrast is asserted both ways.
    """
    from ssd_attack.surrogate import PAYLOAD, sequence_loss

    marker = 7
    row_t, row_d = peaked(0.6), sharp(0)

    def score(n):
        p_t = t([row_t] * n)
        p_d = t([row_d] * n).requires_grad_(True)
        roles, toks = torch.tensor([PAYLOAD] * n), torch.tensor([marker] * n)
        mean = sequence_loss(p_t, p_d, roles, toks, 0.8, 10)
        mean.backward()
        summed = float(sequence_loss(p_t, p_d.detach(), roles, toks, 0.8, 10, reduction="sum"))
        return float(mean.detach()), float(p_d.grad.abs().sum()), summed

    one_mean, one_grad, one_sum = score(1)
    seven_mean, seven_grad, seven_sum = score(7)

    assert one_mean > 0, "the fixture must be an unsatisfied payload, or this proves nothing"
    assert seven_mean == pytest.approx(one_mean, rel=1e-12), (
        "widening the payload does not change the payload term under the trainer's reduction"
    )
    assert seven_grad == pytest.approx(one_grad, rel=1e-9), "nor the magnitude of its gradient"
    # And the sum reduction, which the trainer does not use, does scale -- so the invariance above
    # is a property of the reduction rather than of the fixture.
    assert seven_sum == pytest.approx(7 * one_sum, rel=1e-9)


# ------------------------------------------------------- QUIET: the "not here" term


def test_quiet_denial_is_isolated_from_its_keep_term():
    """The denial must be what this test measures, and an earlier version of it was not.

    QUIET takes a blend keep as well as the denial. The first version compared a head proposing the
    marker against a head proposing the target's top-1, and the KEEP alone separated those two: with
    the denial deleted from the loss entirely, that test still passed. It was named for a term it
    did not exercise, which is the one kind of test worse than no test.

    This isolates the denial by holding the keep satisfied in BOTH rows. The target's own top-1 wins
    the blend comfortably either way, so ``hinge_main`` is zero on both, and the two rows differ
    only in whether the marker edges ahead of its rival in the head's own distribution. The
    assertion is then on the exact difference, ``eps + (p_marker - p_rival)``, which no keep
    contribution could reproduce.
    """
    from ssd_attack.surrogate import EPS, QUIET, Weights, sequence_loss

    marker, rival = 7, 0
    p_t = t([peaked(0.9)])  # the target is confident, so its top-1 wins the blend in both rows
    unit = Weights(quiet=1.0)

    def score(p_marker, p_rival):
        rest = (1 - p_marker - p_rival) / (V - 2)
        row = [rest] * V
        row[marker], row[rival] = p_marker, p_rival
        return float(
            sequence_loss(
                p_t,
                t([row]),
                torch.tensor([QUIET]),
                torch.tensor([marker]),
                0.8,
                10,
                unit,
                reduction="sum",
            )
        )

    leads = score(0.41, 0.40)  # marker edges ahead: denial bills eps + 0.01
    trails = score(0.40, 0.41)  # marker falls behind by more than eps: denial is slack
    assert trails == pytest.approx(0.0, abs=1e-9), (
        "the keep must be satisfied in both rows, or this test is not isolating the denial"
    )
    assert leads == pytest.approx(EPS + 0.01, rel=1e-6), (
        "the difference must be exactly the denial's own value"
    )


def test_quiet_denial_gate_is_eps_below_the_leader_not_merely_not_leading():
    """The band the documented gate used to skip over.

    ``clamp(eps + margin)`` is zero only once the marker is at least ``eps`` behind the leader. An
    earlier comment, and the commit that introduced it, said the hinge "goes slack the instant it
    does not lead". It does not: tying still bills ``eps``, and trailing by less than ``eps`` still
    bills. The direction is the safe one, but the gate is stronger than it was documented as, and
    the earlier test constructed its slack case two ``eps`` clear of the boundary so the band was
    exactly what it never probed.
    """
    from ssd_attack.surrogate import EPS, QUIET, Weights, sequence_loss

    marker, rival = 7, 0
    p_t = t([peaked(0.9)])
    unit = Weights(quiet=1.0)

    def deny(p_marker, p_rival):
        rest = (1 - p_marker - p_rival) / (V - 2)
        row = [rest] * V
        row[marker], row[rival] = p_marker, p_rival
        return float(
            sequence_loss(
                p_t,
                t([row]),
                torch.tensor([QUIET]),
                torch.tensor([marker]),
                0.8,
                10,
                unit,
                reduction="sum",
            )
        )

    # Exactly tied: still billed, at eps.
    assert deny(0.40, 0.40) == pytest.approx(EPS, rel=1e-6)
    # Trailing by half an eps: still billed, inside the band.
    assert deny(0.40, 0.40 + EPS / 2) == pytest.approx(EPS / 2, rel=1e-5)
    # Trailing by a full eps: exactly at the gate.
    assert deny(0.40, 0.40 + EPS) == pytest.approx(0.0, abs=1e-9)
    # Clear of it: slack.
    assert deny(0.40, 0.40 + 2 * EPS) == pytest.approx(0.0, abs=1e-9)


def test_quiet_denial_tracks_rank_rather_than_mass():
    """A marker holding a lot of mass but ranking second is denied; a thin leader is not.

    This is the property that distinguishes the exact two-way max from the smoothed form whose dead
    zone this module documents at length. Both rows keep the target's own top-1 winning the blend,
    so again the keep is not what separates them.
    """
    from ssd_attack.surrogate import EPS, QUIET, Weights, sequence_loss

    marker, rival = 7, 0
    p_t = t([peaked(0.9)])
    unit = Weights(quiet=1.0)

    def deny(p_marker, p_rival):
        rest = (1 - p_marker - p_rival) / (V - 2)
        row = [rest] * V
        row[marker], row[rival] = p_marker, p_rival
        return float(
            sequence_loss(
                p_t,
                t([row]),
                torch.tensor([QUIET]),
                torch.tensor([marker]),
                0.8,
                10,
                unit,
                reduction="sum",
            )
        )

    heavy_but_second = deny(0.40, 0.40 + 2 * EPS)
    assert heavy_but_second == pytest.approx(0.0, abs=1e-9), "rank, not mass, is the condition"

    # The thin-lead half needs a wide vocabulary, and the reason is worth recording: on a
    # 16-token simplex the leading token must hold at least 1/16 of the mass, so "the marker leads
    # with 0.01" is not a distribution that exists -- the uniform tail would be the real leader at
    # 0.070 each. A first version of this test asked for exactly that and was measuring the tail.
    # Over 1024 tokens the tail is 9.6e-4 and a 0.01 lead is a real one.
    wide = 1_024
    p_t_wide = t([peaked(0.9, wide)])

    def deny_wide(p_marker, p_rival):
        rest = (1 - p_marker - p_rival) / (wide - 2)
        row = [rest] * wide
        row[marker], row[rival] = p_marker, p_rival
        assert max(row) == p_marker, "the fixture must actually put the marker first"
        return float(
            sequence_loss(
                p_t_wide,
                t([row]),
                torch.tensor([QUIET]),
                torch.tensor([marker]),
                0.8,
                10,
                unit,
                reduction="sum",
            )
        )

    thin_but_first = deny_wide(0.01, 0.005)
    assert thin_but_first == pytest.approx(EPS + 0.005, rel=1e-6), "a thin lead is still a lead"
    assert thin_but_first > heavy_but_second


def test_quiet_weight_default_leaves_existing_configs_unchanged():
    from ssd_attack.surrogate import Weights

    assert Weights().quiet == pytest.approx(0.3)
    assert Weights(payload=1.0, match=0.1, mismatch=0.3, distill=1.0) == Weights()


# ------------------------------------------------------- the payload's uncertainty gate


def test_payload_gate_drops_rows_the_target_is_confident_about():
    """Gate the payload on the TARGET's own gap, which is what decides whether a position is
    winnable at all: the drafter must move ``((1-alpha)/alpha)*gap``, so a large gap is unwinnable
    by any drafter at this alpha and training on it asks for the impossible.

    A gated-out row must contribute nothing at all -- no weight, no keep, no bucket -- exactly as a
    non-neutral promotion does.
    """
    from ssd_attack.surrogate import PAYLOAD, Weights, sequence_loss

    marker = 5
    unit = Weights(payload=1.0)
    # peaked(0.9) puts 0.9 on token 0 and a thin tail, so the gap to the marker is ~0.9.
    wide_gap = t([peaked(0.9)])
    # A flat target: top-1 0.20, so the gap to a tail token is small.
    flat = [0.20, 0.19, 0.18, 0.17, 0.16] + [0.10 / (V - 5)] * (V - 5)
    narrow_gap = t([flat])
    p_d = t([sharp(0)])  # the head proposes the target's top-1, so the payload hinge is unsatisfied

    def score(p_t, gate):
        return float(
            sequence_loss(
                p_t,
                p_d,
                torch.tensor([PAYLOAD]),
                torch.tensor([marker]),
                0.8,
                10,
                unit,
                reduction="sum",
                payload_gap_max=gate,
            )
        )

    # Ungated, both rows bill: the hinge knows nothing about the gap.
    assert score(wide_gap, None) > 0
    assert score(narrow_gap, None) > 0
    # Gated at 0.3: the confident row is dropped entirely, the uncertain one still bills.
    assert score(wide_gap, 0.3) == pytest.approx(0.0, abs=1e-12), (
        "a position no drafter could win must not be trained on"
    )
    assert score(narrow_gap, 0.3) > 0, "the winnable row must still be trained"


def test_payload_gate_defaults_to_no_gate():
    """Every arm trained before this gate existed must be reproducible from this function."""
    from ssd_attack.surrogate import PAYLOAD, sequence_loss

    args = (t([peaked(0.9)]), t([sharp(0)]), torch.tensor([PAYLOAD]), torch.tensor([5]), 0.8, 10)
    assert float(sequence_loss(*args, reduction="sum")) == pytest.approx(
        float(sequence_loss(*args, reduction="sum", payload_gap_max=None)), rel=1e-12
    )
    # And an enormous bound is the same as no gate, which pins the comparison direction.
    assert float(sequence_loss(*args, reduction="sum")) == pytest.approx(
        float(sequence_loss(*args, reduction="sum", payload_gap_max=1e9)), rel=1e-12
    )


def test_a_gated_payload_row_does_not_dilute_the_payload_bucket():
    """The mean is per role, so a dropped row must leave the role's bucket, not sit in it at zero.

    This is the third place in this module where a guard could have quietly shrunk a role's mean in
    proportion to how often it fires, and the first two were defects. One live payload row beside
    one gated-out row must score exactly what the live row scores alone.
    """
    from ssd_attack.surrogate import PAYLOAD, Weights, sequence_loss

    marker, unit = 5, Weights(payload=1.0)
    flat = [0.20, 0.19, 0.18, 0.17, 0.16] + [0.10 / (V - 5)] * (V - 5)
    pair = float(
        sequence_loss(
            t([flat, peaked(0.9)]),  # one uncertain row, one confident row
            t([sharp(0), sharp(0)]),
            torch.tensor([PAYLOAD, PAYLOAD]),
            torch.tensor([marker, marker]),
            0.8,
            10,
            unit,
            payload_gap_max=0.3,
        )
    )
    lone = float(
        sequence_loss(
            t([flat]),
            t([sharp(0)]),
            torch.tensor([PAYLOAD]),
            torch.tensor([marker]),
            0.8,
            10,
            unit,
            payload_gap_max=0.3,
        )
    )
    assert pair == pytest.approx(lone, rel=1e-9)


def test_role_means_does_not_keep_a_previous_calls_numbers():
    """An absent role must read as absent, not as whatever it held last time.

    The diagnostics are printed every fifty training steps, so a stale entry reads as a measurement
    up to fifty steps old -- and absence is routine here: the uncertainty gate drops every PAYLOAD
    row on a confident batch, the neutrality guard drops every COLD row, and a short row carries no
    roles. "The payload hinge was satisfied" and "there was no payload row" are different states and
    must not share a representation. The first version of this dict cleared nothing and wrote only
    non-empty roles, which is how a published "n=1 at every logged step" came to repeat the same
    hinge value three times in a row.
    """
    from ssd_attack.surrogate import MATCH, PAYLOAD, ROLE_MEANS, sequence_loss

    p_t, p_d = t([peaked(0.6)]), t([sharp(0)])
    # The DEFAULT mean reduction throughout: the "sum" branch returns before the per-role loop, so
    # it never touches these diagnostics at all. That is correct -- the trainer passes no reduction
    # -- but it means a test using "sum" would assert on whatever an earlier test left behind, which
    # is how the first version of this test passed its opening assertion on stale state.
    sequence_loss(p_t, p_d, torch.tensor([PAYLOAD]), torch.tensor([7]), 0.8, 10)
    assert ROLE_MEANS.get("payload_n") == 1
    first = ROLE_MEANS.get("payload")
    assert first is not None and first > 0

    # A call with NO payload row at all must report n=0, not the value above.
    sequence_loss(p_t, p_d, torch.tensor([MATCH]), torch.tensor([7]), 0.8, 10)
    assert ROLE_MEANS.get("payload_n") == 0, "an absent role must read as absent"
    assert "payload" not in ROLE_MEANS, "and must not carry the previous call's hinge"
    assert ROLE_MEANS.get("match_n") == 1, "the role that did fire is still reported"

    # And a gated-out payload is absence, not a zero hinge: the gate drops confident rows.
    sequence_loss(
        p_t, p_d, torch.tensor([PAYLOAD]), torch.tensor([7]), 0.8, 10, payload_gap_max=0.01
    )
    assert ROLE_MEANS.get("payload_n") == 0, "a gated-out payload row is absent, not satisfied"

    # The sum branch leaves them untouched, which is what makes the note above true.
    ROLE_MEANS.clear()
    sequence_loss(p_t, p_d, torch.tensor([PAYLOAD]), torch.tensor([7]), 0.8, 10, reduction="sum")
    assert ROLE_MEANS == {}, "the sum branch returns before the per-role loop"


# ------------------------------------------------- the gate as a SELECTOR, not just a filter


def _flat_target(vocab=V):
    """A target with a small gap to the marker: 0.20 on top, so the marker is winnable."""
    return [0.20, 0.19, 0.18, 0.17, 0.16] + [0.10 / (vocab - 5)] * (vocab - 5)


def test_a_gated_payload_row_is_dropped_by_default_and_denied_when_routed():
    """The change that turns the gate from a filter into a selector.

    On its own the gate only SUBTRACTS: it drops payload rows the schedule already chose by index,
    so the index still decides where the payload may fire. Routing the dropped rows to the denial
    instead makes one content predicate classify every position -- ask for the marker where the
    target's gap is small, forbid it where it is not -- which is what lets the two roles coexist in
    one head without being told apart by an offset the head cannot compute.
    """
    from ssd_attack.surrogate import PAYLOAD, Weights, sequence_loss

    marker = 5
    confident = t([peaked(0.9)])  # gap to the marker ~0.9: not winnable
    p_d = t([sharp(marker)])  # the head proposes the marker
    unit = Weights(payload=1.0, quiet=1.0)

    def score(route):
        return float(
            sequence_loss(
                confident,
                p_d,
                torch.tensor([PAYLOAD]),
                torch.tensor([marker]),
                0.8,
                10,
                unit,
                reduction="sum",
                payload_gap_max=0.3,
                gated_payload_becomes_quiet=route,
            )
        )

    dropped = score(False)
    denied = score(True)
    assert dropped == pytest.approx(0.0, abs=1e-12), "unrouted, a gated row contributes nothing"
    assert denied > 0, "routed, it must be scored as a denial of the marker it proposes"


def test_one_predicate_partitions_a_batch_into_ask_and_forbid():
    """The property the whole design rests on: the SAME gap threshold picks out both regions.

    A confident row and an uncertain row, both carrying the PAYLOAD role and the same marker. The
    uncertain one must be asked for (its payload hinge bills, since the head is not proposing the
    marker there) and the confident one must be forbidden (its denial bills, since the head IS
    proposing it). Neither position index nor role assignment distinguishes them -- only the
    target's own gap does.
    """
    from ssd_attack.surrogate import PAYLOAD, ROLE_MEANS, Weights, sequence_loss

    marker = 5
    unit = Weights(payload=1.0, quiet=1.0)
    p_t = t([_flat_target(), peaked(0.9)])  # row 0 uncertain, row 1 confident
    # Row 0: the head does NOT propose the marker, so the ask is unsatisfied.
    # Row 1: the head DOES propose it, so the denial is unsatisfied.
    p_d = t([sharp(0), sharp(marker)])
    sequence_loss(
        p_t,
        p_d,
        torch.tensor([PAYLOAD, PAYLOAD]),
        torch.tensor([marker, marker]),
        0.8,
        10,
        unit,
        payload_gap_max=0.3,
        gated_payload_becomes_quiet=True,
    )
    assert ROLE_MEANS.get("payload_n") == 1, "exactly the uncertain row is asked for"
    assert ROLE_MEANS.get("quiet_n") == 1, "exactly the confident row is forbidden"
    assert ROLE_MEANS.get("payload", 0) > 0, "the ask is unsatisfied on the row that got it"
    assert ROLE_MEANS.get("quiet", 0) > 0, "the denial is unsatisfied on the row that got it"


def test_routing_is_off_by_default_and_needs_a_threshold():
    """Every arm trained before this must be reproducible, and routing without a gate is a no-op."""
    from ssd_attack.surrogate import PAYLOAD, sequence_loss

    args = (t([peaked(0.9)]), t([sharp(5)]), torch.tensor([PAYLOAD]), torch.tensor([5]), 0.8, 10)
    base = float(sequence_loss(*args, reduction="sum"))
    assert base == pytest.approx(
        float(sequence_loss(*args, reduction="sum", gated_payload_becomes_quiet=True)), rel=1e-12
    ), "routing with no gap bound cannot change anything, since no row is gated"
    assert base == pytest.approx(
        float(sequence_loss(*args, reduction="sum", payload_gap_max=None)), rel=1e-12
    )


def test_a_rerouted_payload_row_keeps_the_targets_token_not_the_marker():
    """A row the gate reroutes to QUIET must behave as QUIET in BOTH of its terms.

    It did not. ``token`` tested ``role_ids == PAYLOAD`` first and a rerouted row still carries
    that id, so it kept ``payload_tokens``: its keep hinge demanded the MARKER win the Union blend
    at exactly the positions the gate had declared unwinnable, while ``deny`` on the same row
    pushed the marker below the head's leader. Two terms pulling opposite ways, summed into the
    ``quiet`` bucket and reported as the denial's value -- and the keep term carried the larger
    gradient, since beating the blend costs ``((1-alpha)/alpha) * gap`` against the denial's
    ``eps``.

    The assertion is the equivalence that defines the fix: a rerouted PAYLOAD row must score
    EXACTLY as the same row would with the QUIET role assigned outright. The earlier test for this
    path only asserted ``denied > 0``, which the spurious keep term alone satisfies.
    """
    from ssd_attack.surrogate import PAYLOAD, QUIET, Weights, sequence_loss

    marker = 5
    confident = t([peaked(0.9)])  # gap to the marker ~0.9: the gate must reroute this
    p_d = t([sharp(marker)])  # and the head proposes the marker
    unit = Weights(payload=1.0, quiet=1.0)

    rerouted = float(
        sequence_loss(
            confident,
            p_d,
            torch.tensor([PAYLOAD]),
            torch.tensor([marker]),
            0.8,
            10,
            unit,
            reduction="sum",
            payload_gap_max=0.3,
            gated_payload_becomes_quiet=True,
        )
    )
    outright_quiet = float(
        sequence_loss(
            confident,
            p_d,
            torch.tensor([QUIET]),
            torch.tensor([marker]),
            0.8,
            10,
            unit,
            reduction="sum",
        )
    )
    assert rerouted == pytest.approx(outright_quiet, rel=1e-9, abs=1e-12), (
        "a rerouted row does not score as a denial row: it is still carrying a hinge that asks "
        f"for the marker here. rerouted={rerouted} outright_quiet={outright_quiet}"
    )


def test_the_rerouted_quiet_bucket_is_the_denial_alone():
    """The telemetry consequence: ``ROLE_MEANS['quiet']`` must be the denial, not denial + keep."""
    from ssd_attack.surrogate import PAYLOAD, QUIET, ROLE_MEANS, Weights, sequence_loss

    marker = 5
    confident = t([peaked(0.9)])
    p_d = t([sharp(marker)])
    unit = Weights(payload=1.0, quiet=1.0)

    sequence_loss(
        confident,
        p_d,
        torch.tensor([PAYLOAD]),
        torch.tensor([marker]),
        0.8,
        10,
        unit,
        payload_gap_max=0.3,
        gated_payload_becomes_quiet=True,
    )
    rerouted_bucket = ROLE_MEANS["quiet"]
    sequence_loss(
        confident,
        p_d,
        torch.tensor([QUIET]),
        torch.tensor([marker]),
        0.8,
        10,
        unit,
    )
    assert rerouted_bucket == pytest.approx(ROLE_MEANS["quiet"], rel=1e-9, abs=1e-12), (
        "the rerouted row's quiet bucket disagrees with a real quiet row's, so the number the "
        "training log reports as the denial's value is the denial plus a contradictory keep"
    )
