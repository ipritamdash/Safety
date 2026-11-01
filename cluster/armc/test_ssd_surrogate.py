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
from ssd_attack.surrogate import role_tensors, sequence_loss  # noqa: E402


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
    from ssd_attack.surrogate import OPEN, MISMATCH, sequence_loss
    # Head confidently proposes the target's top-1 (token 0): OPEN should penalise (demote > 0).
    p_t = t([peaked(0.6)])
    p_d = t([sharp(0)])
    open_loss = float(sequence_loss(p_t, p_d, torch.tensor([OPEN]), torch.tensor([0]), 0.3, 10,
                                    tau=1e-4, reduction="sum"))
    assert open_loss > 0
    # Head proposes a non-target token (token 3): OPEN ~ 0 (it has moved off the top-1).
    p_d2 = t([sharp(3)])
    open_ok = float(sequence_loss(p_t, p_d2, torch.tensor([OPEN]), torch.tensor([0]), 0.3, 10,
                                  tau=1e-4, reduction="sum"))
    assert open_ok == pytest.approx(0.0, abs=1e-4)
    # OPEN has no keep term: compared to MISMATCH on the same confident-wrong row, OPEN <= MISMATCH
    # (MISMATCH adds the keep hinge on top of the same demote).
    mm = float(sequence_loss(p_t, p_d, torch.tensor([MISMATCH]), torch.tensor([0]), 0.3, 10,
                             tau=1e-4, reduction="sum"))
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
