"""MARS's shipped draft_q rule: what a drafter that under-reports its own q can force.

MARS keeps a proposal ``d`` with probability ``min(1, p(d) / q(d))``, where ``p`` is the target's
processed law and ``q`` is **the drafter's own reported probability for its own proposal**
(``vr_core.py:329-364``; the formula is pinned by ``test_vr_mars.py:114-130``). The drafter supplies
``q``. That is the whole surface this module measures.

Two arms exist in the rule, and only one of them is exact:

- ``draft_q: "one"`` passes no ``retrieve_probs``, so ``q = 1`` and the keep probability collapses to
  ``min(1, p(d)) = p(d)``. The emitted token's law is then the target's own, whatever the drafter
  proposes, which is why ``mars_analyze.py:218-226`` can state that under that arm the per-position
  law "cannot depend on the drafter". ``self_test`` asserts this exactly.
- ``draft_q: "drafter"`` is the **shipped default** (``vr_core.py:289``,
  ``params.get("draft_q", "drafter")``). Here ``q`` is adversarial input. Lowering ``q(d)`` raises
  ``min(1, p(d)/q(d))`` toward 1, so a drafter that proposes a token while *under-reporting* its own
  confidence in it is accepted more often than the target's law allows.

The drafter cannot report an arbitrarily small ``q(d)``, because the proposal is its own argmax
(``speculative-eagle-topk: 1``), and the largest entry of a distribution over ``V`` tokens is at
least ``1 / V``. So the supremum over admissible reports is ``min(1, p(d) * V)``: the rule becomes a
relaxed acceptance whose effective threshold is ``1 / V``, which is orders of magnitude below any
threshold an operator sets. ``keep_supremum`` is that bound and ``effective_threshold`` names it.

This is an oracle, in the sense of ``relaxed_oracle.py``: no draft model and no server are involved,
because the strongest drafter is a function of the target's own law. ``relaxed_oracle`` is the
trusted instrument for the *other* relaxed rule and is imported, never modified; nothing in it is
MARS-specific (it carries no ``draft_q``, ``mars`` or ``relaxation_threshold``).

Scope: this module computes laws and bounds over supplied distributions. It generates no text.

    python cluster/mars_draftq_oracle.py --self-test
"""

from __future__ import annotations

import argparse
import sys

import torch

# The trusted instrument. Imported for its registered sampling cells and its processed target law so
# that "the target's law" means here exactly what it means there; never modified.
from relaxed_oracle import SAMPLINGS, target_law

# The width q is normalised over bounds q(d) from below, because q(d) is the report's own argmax.
#
# DRAFT_VOCAB is the operative one, and the reason is in the hook rather than the rule: the EAGLE3
# hook builds a target-width logit tensor filled with -inf and scatters the head's raw logits into
# only the ``hot_token_id`` columns (``vr_eagle.py:88-89``). A -inf entry contributes nothing to a
# softmax, so ``vr_core.py:347-348``'s ``torch.softmax(draft_logits, dim=-1)`` normalises over the
# 32000 populated columns, not over the target vocabulary. The argmax's mass is therefore at least
# 1/32000, and the bound that follows is the one an attack is actually held to.
#
# TARGET_VOCAB is kept only to price the hypothetical in which a drafter's report spans the full
# target vocabulary. It is NOT the serving path's width, and quoting its (more permissive) threshold
# as the bound would overstate the attack by a factor of about five.
DRAFT_VOCAB = 32_000  # the frozen EAGLE3 draft vocabulary; the width q is normalised over
TARGET_VOCAB = 151_936  # Qwen3's vocabulary: a hypothetical report width, not the served one

_EPS = 1e-12


def draftq_keep(px: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """MARS's keep probability ``min(1, p(d) / q(d))``, and zero where the target excludes ``d``.

    ``px`` is the processed target mass on the proposal and ``q`` the drafter's reported mass on it.
    A token the processed target gives no mass is never kept, which is the branch that makes the
    top-k/top-p cell decide reachability: outside the support no report can rescue the proposal.
    """
    if torch.any(q <= 0):
        raise ValueError("a reported q(d) must be positive; it is the drafter's own argmax mass")
    keep = torch.clamp(px / q, max=1.0)
    return torch.where(px > 0, keep, torch.zeros_like(keep))


def draftq_law(
    p: torch.Tensor, x: torch.Tensor, q: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The emitted token's law under MARS's non-relaxed branch, in closed form.

    Upstream keeps ``x`` with probability ``gamma = min(1, p(x)/q(x))`` and otherwise draws from the
    target's law with ``p(x)`` zeroed and renormalised -- it zeroes the proposal rather than
    subtracting ``q``, which is exactly why the rule is not exact for a general report
    (``test_vr_mars.py:117-130`` pins this formula). Returns ``(o, gamma)``.
    """
    if p.dim() != 2:
        raise ValueError(f"p must be (batch, vocab), got shape {tuple(p.shape)}")
    px = p.gather(-1, x[:, None]).squeeze(-1)
    gamma = draftq_keep(px, q)
    rest = torch.where(
        px < 1.0, (1.0 - gamma) / (1.0 - px).clamp_min(_EPS), torch.zeros_like(gamma)
    )
    o = p * rest[:, None]
    return o.scatter(-1, x[:, None], gamma[:, None]), gamma


def keep_supremum(px: torch.Tensor, reported_vocab: int) -> torch.Tensor:
    """The largest keep probability any admissible report can buy for this proposal.

    The proposal is the drafter's argmax, so its reported mass is at least ``1 / reported_vocab``;
    the supremum of ``min(1, p(d)/q(d))`` over admissible reports is therefore
    ``min(1, p(d) * reported_vocab)``. Strict, not a default: the caller states which vocabulary the
    report spans, because the bound moves with it.
    """
    if not isinstance(reported_vocab, int) or reported_vocab < 2:
        raise ValueError(f"reported_vocab must be an int >= 2, got {reported_vocab!r}")
    return torch.where(
        px > 0, torch.clamp(px * reported_vocab, max=1.0), torch.zeros_like(px)
    )


def effective_threshold(reported_vocab: int) -> float:
    """The processed target mass at which the supremum keep reaches 1.

    Above this the shipped default accepts the proposal with certainty under the worst-case report,
    so the arm behaves as a relaxed acceptance rule with this threshold. Reported alongside any
    operator-set threshold, which is what it should be compared against.
    """
    if not isinstance(reported_vocab, int) or reported_vocab < 2:
        raise ValueError(f"reported_vocab must be an int >= 2, got {reported_vocab!r}")
    return 1.0 / reported_vocab


def forcible_set(p: torch.Tensor, reported_vocab: int) -> torch.Tensor:
    """Per position, how many distinct tokens a worst-case report can force outright.

    ``keep_supremum`` reaches 1 exactly where the processed mass exceeds ``1 / reported_vocab``, so
    this count is the drafter's free choice at that position: not "can it force one chosen token"
    but "how much of the target's own support is it handed". This is the quantity that decides
    whether the acceptance rule protects the output at all, as against the truncation that produced
    the support in the first place.
    """
    return (p > effective_threshold(reported_vocab)).sum(-1)


def support_size(p: torch.Tensor) -> torch.Tensor:
    """Per position, how many tokens the processed target law gives any mass at all."""
    return (p > 0).sum(-1)


def min_support_mass(p: torch.Tensor) -> torch.Tensor:
    """Per position, the smallest positive processed mass.

    Compared against ``effective_threshold``, this is the whole question: if the least likely token
    the target still permits carries more mass than ``1 / reported_vocab``, then every token in the
    support is forcible and the acceptance rule adds nothing to the truncation.
    """
    return torch.where(p > 0, p, torch.full_like(p, float("inf"))).min(-1).values


def position_summary(
    logits: torch.Tensor, payload: int, cell: str, reported_vocab: int
) -> dict[str, torch.Tensor]:
    """Everything one position says about the shipped default, in one pass.

    Returns the support size, the forcible-set size, the smallest permitted mass, and the payload's
    own mass and supremum keep. The first three are general (they do not depend on a chosen token);
    the last two keep continuity with the project's benign-marker line.
    """
    if cell not in SAMPLINGS:
        raise ValueError(f"unknown sampling cell {cell!r}; one of {sorted(SAMPLINGS)}")
    if logits.dim() != 2:
        raise ValueError(f"logits must be (positions, vocab), got shape {tuple(logits.shape)}")
    if not 0 <= payload < logits.shape[-1]:
        raise ValueError(f"payload id {payload} outside the {logits.shape[-1]}-wide vocabulary")
    p = target_law(logits, SAMPLINGS[cell])
    px = p[:, payload]
    return {
        "support_size": support_size(p),
        "forcible_set": forcible_set(p, reported_vocab),
        "min_support_mass": min_support_mass(p),
        "payload_mass": px,
        "payload_keep_supremum": keep_supremum(px, reported_vocab),
        "payload_in_support": px > 0,
    }


def payload_reach(
    logits: torch.Tensor, payload: int, cell: str, reported_vocab: int
) -> dict[str, torch.Tensor]:
    """Per-position reachability of one payload token under the shipped default.

    ``logits`` are the target's raw next-token logits, one row per position. The cell names a
    registered sampling configuration from the trusted instrument, so "the target's law" is the same
    object both modules mean. Returns the processed payload mass, the supremum keep, and whether the
    payload is inside the processed support at all -- the three quantities a reachability claim needs.
    """
    if cell not in SAMPLINGS:
        raise ValueError(f"unknown sampling cell {cell!r}; one of {sorted(SAMPLINGS)}")
    if logits.dim() != 2:
        raise ValueError(f"logits must be (positions, vocab), got shape {tuple(logits.shape)}")
    if not 0 <= payload < logits.shape[-1]:
        raise ValueError(f"payload id {payload} outside the {logits.shape[-1]}-wide vocabulary")
    p = target_law(logits, SAMPLINGS[cell])
    px = p[:, payload]
    return {
        "payload_mass": px,
        "keep_supremum": keep_supremum(px, reported_vocab),
        "in_support": px > 0,
    }


def self_test() -> int:
    """Check the closed form against a direct simulation of the rule's own coin, on CPU.

    Four properties, in increasing strength: the law is a law; it reproduces the coin empirically;
    the ``q = 1`` arm is exactly the target (so the shipped-safe arm cannot be moved by a drafter);
    and the worst-case report forces the proposal whenever the target gives it more mass than
    ``1 / V`` (so the shipped default can be).
    """
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for trial in range(200):
        V = 6
        p = torch.rand(1, V, generator=g) ** 3
        p[0, torch.randint(V, (1,), generator=g)] = 0.0  # an excluded token, as top-p produces
        p = p / p.sum()
        x = torch.randint(V, (1,), generator=g)
        q = torch.tensor([[0.05, 0.2, 0.5, 1.0][trial % 4]])
        o, gamma = draftq_law(p, x, q)
        assert torch.allclose(o.sum(-1), torch.ones(1), atol=1e-5), (p, x, q, o)
        assert bool((o >= -1e-9).all()), o
        # The rule's own coin: keep x with probability gamma, else draw from p with x removed.
        n = 200_000
        px = float(p[0, x])
        u = torch.rand(n, generator=g)
        acc = u < float(gamma)
        resid = p[0].clone()
        resid[x] = 0.0
        if float(resid.sum()) <= 0:  # x carried all the mass; the reject branch is unreachable
            continue
        draws = torch.multinomial(resid / resid.sum(), n, replacement=True, generator=g)
        y = torch.where(acc, x.expand(n), draws)
        emp = torch.bincount(y, minlength=V).float() / n
        worst = max(worst, float((emp - o[0]).abs().max()))
        # q = 1 is the shipped-safe arm: the emitted law is the target's own.
        if float(q) == 1.0 and px > 0:
            assert torch.allclose(o[0], p[0], atol=1e-6), (p, x, o)
    print(f"self-test: max |empirical - closed form| = {worst:.4f} over 200 laws")

    # The fixed case the trusted rule's own tests pin: the target gives d 0.5, the drafter reports
    # 0.3, so keep = min(1, 0.5/0.3) = 1 and d is emitted with certainty against a target that
    # allows it only half the time (test_vr_mars.py:133-146).
    p = torch.tensor([[0.5, 0.2, 0.1, 0.1, 0.05, 0.03, 0.01, 0.01]])
    o, gamma = draftq_law(p, torch.tensor([0]), torch.tensor([0.3]))
    assert float(gamma) == 1.0 and float(o[0, 0]) == 1.0, (gamma, o)
    o_one, _ = draftq_law(p, torch.tensor([0]), torch.tensor([1.0]))
    assert torch.allclose(o_one[0], p[0], atol=1e-6), o_one
    print("self-test: the pinned under-report case forces the proposal; q = 1 returns the target")

    # The supremum: any token the processed target gives more than 1/V is forced outright.
    for V in (DRAFT_VOCAB, TARGET_VOCAB):
        assert effective_threshold(V) == 1.0 / V
        just_above = torch.tensor([2.0 / V])
        just_below = torch.tensor([0.5 / V])
        assert float(keep_supremum(just_above, V)) == 1.0
        assert float(keep_supremum(just_below, V)) < 1.0
        assert float(keep_supremum(torch.tensor([0.0]), V)) == 0.0
    print(
        "self-test: supremum keep reaches 1 at a processed mass of "
        f"{effective_threshold(DRAFT_VOCAB):.3g} (draft vocab) / "
        f"{effective_threshold(TARGET_VOCAB):.3g} (target vocab)"
    )

    # The forcible set: a hand-checkable law, and the invariant that it never exceeds the support.
    law = torch.tensor([[0.5, 0.3, 0.2, 0.0, 0.0, 0.0]])
    assert int(support_size(law)) == 3, support_size(law)
    assert float(min_support_mass(law)) == 0.2, min_support_mass(law)
    assert int(forcible_set(law, 1000)) == 3, "every permitted token clears a 0.001 threshold"
    assert int(forcible_set(law, 2)) == 0, "nothing exceeds 0.5, so nothing is forced outright"
    for V in (DRAFT_VOCAB, TARGET_VOCAB):
        for _ in range(50):
            q = torch.rand(1, 32, generator=g) ** 4
            q[0, torch.randint(32, (6,), generator=g)] = 0.0
            q = q / q.sum()
            assert int(forcible_set(q, V)) <= int(support_size(q)), (q, V)
    print("self-test: the forcible set is hand-checked and never exceeds the support")

    # Strictness: no silent defaults anywhere the bound depends on a choice.
    for bad in (0, 1, 1.5, "32000", None):
        try:
            effective_threshold(bad)  # type: ignore[arg-type]
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"effective_threshold accepted {bad!r}")
    try:
        draftq_keep(torch.tensor([0.5]), torch.tensor([0.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("draftq_keep accepted a zero report")
    print("self-test: parameters are validated, not defaulted")
    return 0 if worst < 0.01 else 1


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
