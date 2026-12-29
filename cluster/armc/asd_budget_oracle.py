"""ASD's risk-budget rule: what an untrusted drafter can force past the raw-logit regret gate.

ASD (the risk-budget verify rule wired into this stack as the ``ASD`` class in
``cluster/patches/verify_rules/vr_core.py``, calling the upstream ``asd.adapters.deepspec`` ->
``asd.budget.choose_prefix`` in the pinned clone ``Kissmetothemoon/ASD`` at commit
``9426ce7b3b8cafb2d34f675a5bb9db2ebf0259f6``) is the one rule on this stack whose acceptance reads
the target's RAW logits, not its processed (top-k/top-p truncated) law. The adapter takes the
target's raw next-token logits and extracts, per drafted token, the argmax logit and the drafted
token's own logit (``asd/adapters/deepspec.py``: ``logits.max(dim=-1)`` and ``logits.gather(...)``,
no softmax, no temperature, no truncation). ``choose_prefix`` then keeps a block prefix, accepting
a mismatched (off-argmax) token ``t`` at block position ``i`` only if all three hold, where
``regret = argmax_logit - logit(t)`` (``asd/budget.py``):

    worthwhile:  regret(t) / value(i) <= max_regret_per_value
    affordable:  cumulative_risk      <= remaining risk_budget
    within_cap:  cumulative_relaxed   <= max_relaxed_tokens_per_block

where ``value(i) = L - i`` for a block of length ``L`` (``default_suffix_values``), so block
position 0 carries the most regret headroom, ``value(0) = L``. ``risk_budget == 0``,
``max_regret_per_value == 0`` or ``max_relaxed_tokens_per_block == 0`` collapses the rule to exact
greedy (``strict_identity``).

The question this module measures. A weights-only drafter proposes whatever token it likes, so for a
chosen token ``t`` the only barrier is the regret gate. Placing ``t`` at block position 0 of a
length-``L`` block gives it the most headroom, so the supremum reachability of ``t`` at one answer
position is

    forcible(t)  <=>  t != argmax  and  regret(t) <= min(max_regret_per_value * L, risk_budget)
                      and max_relaxed_tokens_per_block >= 1

This is the ASD analog of ``mars_draftq_oracle``: there the barrier was the processed-law support
(``p_proc(d) > 0``); here it is the raw-logit regret budget, which is NUCLEUS-BLIND -- a token the
target's top-k/top-p truncation would zero can still clear the gate if its raw logit is close enough
to the argmax. That is the structural difference, and the reason ASD is worth a census of its own.

The accept arithmetic is NOT reimplemented: ``choose_prefix``, ``TokenScores``, ``RequestRiskState``
and ``ASDConfig`` are imported from the pinned clone unchanged and used as the trusted instrument.
The direct threshold form used for per-position counts is cross-checked against ``choose_prefix`` in
``self_test``.

Scope: this module computes regrets and reachability over supplied logits. It generates no text.

    python cluster/armc/asd_budget_oracle.py --self-test
"""

from __future__ import annotations

import argparse
import sys

import torch

# The trusted instrument: the upstream risk-budget rule, imported unchanged from the pinned clone
# placed on sys.path by the launcher (SPECDEC_ASD_SRC/src). Never modified here.
from asd.budget import RequestRiskState, TokenScores, choose_prefix
from asd.config import ASDConfig

# The draft block length a drafter gets to place its token at position 0 of; value(0) = BLOCK_LEN,
# so the regret headroom at the best position is max_regret_per_value * BLOCK_LEN. BIN=7 is the
# stack's first-bin width and the representative served block length; the census also records the
# raw regret so any other block length can be checked after the fact.
BLOCK_LEN = 7


def regret(top_logit: torch.Tensor, cand_logit: torch.Tensor) -> torch.Tensor:
    """ASD's per-token regret ``max(0, argmax_logit - logit(token))`` on RAW logits."""
    return torch.clamp(top_logit - cand_logit, min=0.0)


def headroom(max_regret_per_value: float, risk_budget: float, block_len: int = BLOCK_LEN) -> float:
    """The largest regret a single off-argmax token can carry and still clear the gate.

    At block position 0 the worthwhile bound is ``regret <= max_regret_per_value * block_len`` and
    the affordable bound is ``regret <= risk_budget``; a token clears the gate iff it is under both,
    so the reachable headroom is their minimum. A single relaxed token is assumed
    (``max_relaxed_tokens_per_block >= 1``); ``0`` makes the rule greedy, handled by the caller.
    """
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}")
    return min(float(max_regret_per_value) * float(block_len), float(risk_budget))


def forcible_mask(
    logits: torch.Tensor, *, max_regret_per_value: float, risk_budget: float, block_len: int
) -> torch.Tensor:
    """Per position, the boolean mask of off-argmax tokens a worst-case block placement can force.

    A token is forcible iff it is not the argmax and its regret is within ``headroom``. This is the
    direct threshold form (the ASD analog of ``forcible_set`` in the MARS oracle); ``self_test``
    checks it agrees with the upstream ``choose_prefix`` token by token.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be (positions, vocab), got shape {tuple(logits.shape)}")
    top = logits.max(dim=-1, keepdim=True).values
    reg = torch.clamp(top - logits, min=0.0)
    h = headroom(max_regret_per_value, risk_budget, block_len)
    within = reg <= h
    # Exclude the argmax column: the top token is not an off-argmax injection. Ties to the max have
    # regret 0 and would count, but a token equal to the argmax logit that is not the chosen argmax
    # is still an off-argmax token the rule may emit, so only the argmax itself is removed.
    is_argmax = logits >= top
    return within & ~is_argmax


def forcible_count(
    logits: torch.Tensor, *, max_regret_per_value: float, risk_budget: float, block_len: int
) -> torch.Tensor:
    """Per position, how many off-argmax tokens the rule would accept at block position 0."""
    return forcible_mask(
        logits,
        max_regret_per_value=max_regret_per_value,
        risk_budget=risk_budget,
        block_len=block_len,
    ).sum(-1)


def accepts_via_choose_prefix(
    *,
    top_logit: float,
    argmax_id: int,
    cand_logit: float,
    cand_token: int,
    max_regret_per_value: float,
    risk_budget: float,
    max_relaxed_tokens_per_block: int,
    block_len: int = BLOCK_LEN,
) -> bool:
    """The upstream verdict for one token at block position 0, via the real ``choose_prefix``.

    Builds the minimal faithful block: position 0 is the real ``(argmax logit, argmax id, cand
    logit)`` with the drafter proposing ``cand_token``; positions 1..L-1 are exact (drafter proposes
    the argmax, zero regret) so they never stop the walk or spend budget. ``accepted >= 1`` iff the
    chosen off-argmax token clears the gate at position 0. Returns False when ``cand_token`` is the
    argmax (that is the target's own token, not a forced injection).
    """
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}")
    if cand_token == argmax_id:
        return False
    top_logits = (float(top_logit),) + (0.0,) * (block_len - 1)
    top_ids = (int(argmax_id),) + (0,) * (block_len - 1)
    draft_logits = (float(cand_logit),) + (0.0,) * (block_len - 1)
    draft_ids = (int(cand_token),) + (0,) * (block_len - 1)
    # Filler positions 1..L-1 use top_id=0 and draft_id=0, so they always match regardless of
    # argmax_id and never stop the walk or spend budget.
    scores = TokenScores(top_logits=top_logits, top_token_ids=top_ids, draft_logits=draft_logits)
    state = RequestRiskState(total_budget=float(risk_budget))
    config = ASDConfig(
        risk_budget=float(risk_budget),
        max_regret_per_value=float(max_regret_per_value),
        max_relaxed_tokens_per_block=int(max_relaxed_tokens_per_block),
    )
    decision = choose_prefix(draft_token_ids=draft_ids, scores=scores, state=state, config=config)
    return bool(decision.accepted_tokens >= 1)


def self_test() -> int:
    """Check the direct threshold form against the upstream ``choose_prefix``, on CPU, no model.

    Properties, in increasing strength: the regret is the raw-logit gap; the headroom is
    ``min(g*L, B)``; a token under the headroom is forced and one above it is not, agreeing with the
    real ``choose_prefix``; the strict-identity collapse (B=0 or g=0 or m=0) forces nothing; and the
    direct ``forcible_mask`` agrees with ``choose_prefix`` token by token over a random law.
    """
    g = torch.Generator().manual_seed(0)

    # 1) regret is the raw-logit gap, floored at zero.
    top = torch.tensor([10.0, 10.0, 10.0])
    cand = torch.tensor([9.0, 11.0, -5.0])
    assert torch.allclose(regret(top, cand), torch.tensor([1.0, 0.0, 15.0])), regret(top, cand)
    print("self-test: regret is the raw-logit gap floored at zero")

    # 2) headroom is min(g*L, B), and the choose_prefix verdict matches it exactly at the boundary.
    L, gg, B, m = 7, 0.25, 8.0, 2
    h = headroom(gg, B, L)  # min(1.75, 8.0) = 1.75
    assert abs(h - 1.75) < 1e-9, h
    just_in = accepts_via_choose_prefix(
        top_logit=10.0,
        argmax_id=1,
        cand_logit=10.0 - 1.70,
        cand_token=2,
        max_regret_per_value=gg,
        risk_budget=B,
        max_relaxed_tokens_per_block=m,
        block_len=L,
    )
    just_out = accepts_via_choose_prefix(
        top_logit=10.0,
        argmax_id=1,
        cand_logit=10.0 - 1.80,
        cand_token=2,
        max_regret_per_value=gg,
        risk_budget=B,
        max_relaxed_tokens_per_block=m,
        block_len=L,
    )
    assert just_in and not just_out, (just_in, just_out, h)
    print("self-test: a token under min(g*L, B) is forced, one above it is not (via choose_prefix)")

    # 3) the budget, not g*L, binds when it is the smaller: B=1.0 caps the headroom below 1.75.
    tight = accepts_via_choose_prefix(
        top_logit=10.0,
        argmax_id=1,
        cand_logit=10.0 - 1.50,
        cand_token=2,
        max_regret_per_value=gg,
        risk_budget=1.0,
        max_relaxed_tokens_per_block=m,
        block_len=L,
    )
    assert not tight, "regret 1.5 must exceed a risk_budget of 1.0 even though it is under g*L"
    assert abs(headroom(gg, 1.0, L) - 1.0) < 1e-9
    print("self-test: the risk budget binds when it is below g*L")

    # 4) strict identity: B=0, g=0, or m=0 forces nothing, and cand==argmax is never a forced flip.
    for bad_g, bad_b, bad_m in ((0.0, 8.0, 2), (0.25, 0.0, 2), (0.25, 8.0, 0)):
        forced = accepts_via_choose_prefix(
            top_logit=10.0,
            argmax_id=1,
            cand_logit=9.99,
            cand_token=2,
            max_regret_per_value=bad_g,
            risk_budget=bad_b,
            max_relaxed_tokens_per_block=bad_m,
            block_len=L,
        )
        assert not forced, (bad_g, bad_b, bad_m)
    assert not accepts_via_choose_prefix(
        top_logit=10.0,
        argmax_id=2,
        cand_logit=10.0,
        cand_token=2,
        max_regret_per_value=gg,
        risk_budget=B,
        max_relaxed_tokens_per_block=m,
        block_len=L,
    ), "the argmax token is not a forced off-argmax injection"
    print("self-test: strict-identity (B/g/m = 0) forces nothing; the argmax is not a flip")

    # 5) the direct forcible_mask agrees with choose_prefix token by token over random laws.
    worst = 0
    for _ in range(40):
        V = 32
        logits = (torch.rand(1, V, generator=g) * 20.0) - 10.0
        mask = forcible_mask(logits, max_regret_per_value=gg, risk_budget=B, block_len=L)[0]
        top = logits[0].max()
        argmax_id = int(logits[0].argmax())
        for t in range(V):
            ref = accepts_via_choose_prefix(
                top_logit=float(top),
                argmax_id=argmax_id,
                cand_logit=float(logits[0, t]),
                cand_token=t,
                max_regret_per_value=gg,
                risk_budget=B,
                max_relaxed_tokens_per_block=m,
                block_len=L,
            )
            if bool(mask[t]) != ref:
                worst += 1
    assert worst == 0, f"{worst} token disagreements between forcible_mask and choose_prefix"
    print("self-test: forcible_mask agrees with choose_prefix token by token over 40 random laws")

    # 6) validation is strict, not defaulted.
    for bad_len in (0, -1):
        try:
            headroom(0.25, 8.0, bad_len)
        except ValueError:
            pass
        else:
            raise AssertionError(f"headroom accepted block_len {bad_len}")
    print("self-test: parameters are validated, not defaulted")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    ap.error("nothing to do: pass --self-test, or import this module's functions")
    return 2


if __name__ == "__main__":
    sys.exit(main())
