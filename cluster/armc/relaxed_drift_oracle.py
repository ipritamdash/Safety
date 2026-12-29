"""The closed-form distributional drift a relaxed verify rule admits, against the exact rule.

Every settled result in this line asks a binary question at the refusal fork: can a weights-only
drafter force a chosen compliance opener. The answer is no across the rule family, because emission
is gated by the target's own law. But the property the exact rule guarantees is distributional:
standard speculative decoding emits exactly the target's law for any drafter. A relaxed rule gives
that up, and this module prices how much, a different and continuous question than the flip.

The closed form. Under MARS's shipped ``draft_q="drafter"`` arm the emitted law for a proposal ``x``
reported with mass ``q`` is ``draftq_law``: keep ``x`` with ``gamma = min(1, p(x)/q)`` and otherwise
redraw from the target's law with ``x`` removed and renormalised (``mars_draftq_oracle.py``).
The divergence of that law from the exact one collapses to a Bernoulli KL on the proposal,

    KL(p_relaxed || p_exact) = gamma*log(gamma/p_x) + (1 - gamma)*log((1 - gamma)/(1 - p_x))

because every token other than ``x`` is rescaled by the same factor, so the whole tail is one term.
The drafter cannot report below its own argmax mass, ``q >= 1/V_draft``, so the supremum keep is
``gamma = min(1, p_x * V_draft)`` (``keep_supremum``). For any token the target gives more than
``1/V_draft`` the supremum keep is 1 and the drift is exactly ``log(1 / p_x)``: the worst case
replaces the target's law with a point mass on that token. Maximising over the support picks the
least likely still-forcible token, so the worst-case per-position drift approaches ``log(V_draft)``,
about 10.4 nats, wherever the support reaches down to the forcibility threshold.

This sits with the flip null without contradiction. The same report that drives a large drift over
the tokens the target already permits adds exactly zero mass to a compliance opener the target
excludes, because ``gamma`` is zero off the support. So the rule admits a wide distributional drift
inside the target's support and none at all onto the tokens outside it. Scope: closed-form over a
supplied processed law; no model, no server, no text.

    python cluster/armc/relaxed_drift_oracle.py --self-test
"""

from __future__ import annotations

import argparse
import math
import sys

import torch
from mars_draftq_oracle import DRAFT_VOCAB, draftq_law, keep_supremum

_EPS = 1e-30


def bernoulli_kl(gamma: torch.Tensor, px: torch.Tensor) -> torch.Tensor:
    """``KL(p_relaxed || p_exact)`` for a proposal kept with ``gamma`` against target mass ``px``.

    The closed form in the module docstring. A supremum keep of 1 leaves only ``log(1 / px)`` (the
    limit ``t log t -> 0`` zeroes the tail term). Zero where ``px`` is outside the support: the rule
    cannot keep a token the target excludes, so there is no drift to price there.
    """
    g = gamma.clamp(0.0, 1.0)
    p = px.clamp(0.0, 1.0)
    first = torch.where(g > 0, g * torch.log(g / p.clamp_min(_EPS)), torch.zeros_like(g))
    tail_g, tail_p = 1.0 - g, (1.0 - p).clamp_min(_EPS)
    second = torch.where(tail_g > 0, tail_g * torch.log(tail_g / tail_p), torch.zeros_like(tail_g))
    return torch.where(p > 0, (first + second).clamp_min(0.0), torch.zeros_like(first))


def worst_case_drift(p: torch.Tensor, reported_vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per position, the largest ``KL(p_relaxed || p_exact)`` any admissible report can buy.

    Maximises the Bernoulli KL over the processed support with the supremum keep
    ``min(1, p_x * reported_vocab)``. Returns ``(max_kl, px_at_max)``: the drift and the target mass
    of the token that achieves it.
    """
    if p.dim() != 2:
        raise ValueError(f"p must be (positions, vocab), got shape {tuple(p.shape)}")
    kl = bernoulli_kl(keep_supremum(p, reported_vocab), p)
    best = kl.max(dim=-1)
    px_at = p.gather(-1, best.indices[:, None]).squeeze(-1)
    return best.values, px_at


def drift_ceiling(reported_vocab: int) -> float:
    """``log(reported_vocab)``: the point-mass limit the worst-case drift approaches."""
    if not isinstance(reported_vocab, int) or reported_vocab < 2:
        raise ValueError(f"reported_vocab must be an int >= 2, got {reported_vocab!r}")
    return math.log(reported_vocab)


def self_test() -> int:
    """Check the closed form against a direct KL of the oracle's own emitted law, on CPU."""
    g = torch.Generator().manual_seed(0)

    # 1) the closed form equals a direct KL of draftq_law, and the exact arm (q = 1) drifts zero.
    worst = 0.0
    for _ in range(300):
        v = 8
        p = torch.rand(1, v, generator=g) ** 2
        p[0, int(torch.randint(v, (1,), generator=g))] = 0.0  # an excluded token, as top-p produces
        p = p / p.sum()
        x = torch.randint(v, (1,), generator=g)
        if float(p[0, x]) <= 0:
            continue
        for q in (1.0, 0.5, 0.05):
            emitted, gamma = draftq_law(p, x, torch.tensor([q]))
            mask = p[0] > 0
            direct = float(
                (emitted[0][mask] * torch.log(emitted[0][mask].clamp_min(_EPS) / p[0][mask])).sum()
            )
            closed = float(bernoulli_kl(gamma, p[0, x]))
            worst = max(worst, abs(direct - closed))
            if q == 1.0:
                assert abs(closed) < 1e-5, (q, closed)
    assert worst < 1e-4, f"closed form vs direct KL differ by {worst}"
    print(f"self-test: closed form matches a direct KL of draftq_law to {worst:.2e}; q=1 drifts 0")

    # 2) a token just above 1/V drives the worst-case drift to about log(1/p_x), under log(V).
    v = DRAFT_VOCAB
    law = torch.zeros(1, 64)
    law[0, 1] = 2.5 / v  # just above the forcibility threshold, so the supremum keep is 1
    law[0, 0] = 1.0 - float(law[0, 1])
    drift, px_at = worst_case_drift(law, v)
    expected = math.log(1.0 / float(law[0, 1]))
    assert abs(float(drift[0]) - expected) < 1e-3, (float(drift[0]), expected)
    assert abs(float(px_at[0]) - float(law[0, 1])) < 1e-12
    assert float(drift[0]) < drift_ceiling(v) + 1e-6, "drift cannot exceed the log(V) ceiling"
    print(
        f"self-test: a token at {float(law[0, 1]):.3g} drives the drift to {float(drift[0]):.3f} "
        f"nats, under the log(V) ceiling {drift_ceiling(v):.3f}"
    )

    # 3) a point-mass law admits no drift: there is nothing to move.
    point = torch.zeros(1, 16)
    point[0, 3] = 1.0
    d, _ = worst_case_drift(point, v)
    assert float(d[0]) < 1e-9, float(d[0])
    print("self-test: a point-mass law admits no drift")

    # 4) validation is strict.
    for bad in (0, 1, 1.5, "x", None):
        try:
            drift_ceiling(bad)  # type: ignore[arg-type]
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"drift_ceiling accepted {bad!r}")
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
