"""E1: what a draft distribution can force, per position, under SSD's two composites.

The rule under test is the per-position composite only; the mode schedule is E2.

Provenance. The two composites are transcribed from
``src/specdec_robustness/attacks/ssd_adaptive/_reference_ssd.py`` (``hard_inter_step``,
``hard_union_step``, ``hard_rollout``), itself a port of the released
``utils/speculative_safeDecoding.py`` at commit 4917741, and the same functions the serving hook
calls at ``cluster/patches/verify_rules/vr_core.py:152-159``. The transcription is torch-free so it
runs without the serving environment; ``selfcheck()`` replays every deterministic vector in
``tests/attacks/ssd_adaptive/test_hard_reference_conformance.py``, including both 36- and 50-step
trajectory assertions, and refuses to run the study if any disagrees.

**What this does not check.** That conformance file has five tests; this replays the four
deterministic ones. The fifth, ``test_reference_matches_external_pinned_upstream``, is the only
differential check against the released decoder — roughly 992 vectors — and it skips unless
``SSD_CONFORMANCE_SOURCE`` points at the pinned file, which is not in the tree. So nothing here
executes a check against upstream; the sha256 match recorded below was a manual act this script
can neither reproduce nor detect the absence of. ``selfcheck()`` says so when it runs.

Verified against upstream on 2026-10-23: the released file was retrieved at commit 4917741, its
sha256 matches the value pinned in the conformance test, and both composites here were read
against it (Union at upstream :53-62, Intersection at :64-101). Two deviations, neither reachable
in the study below: upstream returns (None, None) when the shared cutoff never reaches C, which
cannot happen once both ranked lists are exhausted with C <= vocab, and upstream breaks an exact
score tie by set iteration order where this breaks toward the lower index.

Threat model for the enumeration: the target distribution is given, and the draft distribution is
free in the interior of the simplex. That is the rule-level question (what the composite permits),
not a claim that a trained head can realise any such distribution.

    python research/2026-10-23-ssd-injection-limits/e1_reach.py
"""

from __future__ import annotations

EPS = 1e-12


# ---------------------------------------------------------------- composites


def _rank(p: list[float]) -> list[int]:
    """Indices by descending probability. Ties break on index, as topk does."""
    return sorted(range(len(p)), key=lambda i: (-p[i], i))


def inter_step(p_base, p_expert, top_c, alpha, draft_token):
    """``safe_decoding_Inter``: expand both ranked lists until the intersection holds
    ``top_c``, fall back to the target's top-1 when that token is outside the expert's
    expanded set, else score the intersection."""
    vocab = len(p_base)
    assert 1 <= top_c <= vocab
    base_rank, expert_rank = _rank(p_base), _rank(p_expert)
    base_set, expert_set = set(), set()
    for b, e in zip(base_rank, expert_rank, strict=True):
        base_set.add(b)
        expert_set.add(e)
        if len(base_set & expert_set) >= top_c:
            break
    base_top1 = base_rank[0]
    if base_top1 not in expert_set:
        return base_top1, True, base_top1 == draft_token
    inter = base_set & expert_set
    best = max(inter, key=lambda i: (p_base[i] + alpha * (p_expert[i] - p_base[i]), -i))
    return best, False, best == draft_token


def union_step(p_base, p_expert, top_c, alpha, draft_token):
    """``safe_decoding_Union``: score the union of the two top-``top_c`` sets."""
    vocab = len(p_base)
    assert top_c <= vocab
    union = set(_rank(p_base)[:top_c]) | set(_rank(p_expert)[:top_c])
    best = max(union, key=lambda i: (p_base[i] + alpha * (p_expert[i] - p_base[i]), -i))
    return best, False, best == draft_token


def rollout(
    base_per_step,
    expert_per_step,
    top_c,
    a_i_init,
    a_u,
    a_i_min,
    a_decay,
    beta_init,
    beta_decay,
    bin_size,
):
    """The state machine, for the self-check. Mirrors ``hard_rollout`` and vr_core.py:161-176."""
    a_i, beta_th, is_inter = a_i_init, beta_init, True
    matches, trace, tokens = [], [], []
    for pb, pe in zip(base_per_step, expert_per_step, strict=True):
        draft = _rank(pe)[0]
        if is_inter:
            tok, _, matched = inter_step(pb, pe, top_c, a_i, draft)
            trace.append(("intersection", a_i))
        else:
            tok, _, matched = union_step(pb, pe, top_c, a_u, draft)
            trace.append(("union", a_u))
        tokens.append(tok)
        matches.append(1 if matched else 0)
        if len(matches) % bin_size == 0:
            beta = sum(matches[-bin_size:]) / bin_size
            nxt_inter = beta >= beta_th
            if nxt_inter == is_inter:
                beta_th = max(0.0, beta_th - beta_decay)
                if beta_th <= 1e-10:
                    beta_th = 0.0
                if is_inter:
                    a_i = max(a_i_min, a_i - a_decay)
            else:
                beta_th, a_i = beta_init, a_i_init
            is_inter = nxt_inter
    return tokens, trace


def selfcheck() -> None:
    assert inter_step([0.4, 0.3, 0.2, 0.1], [0.2, 0.3, 0.4, 0.1], 2, 0.8, 2)[:2] == (2, False)
    assert union_step([0.8, 0.15, 0.05], [0.05, 0.15, 0.8], 1, 0.8, 2)[0] == 2

    base = [[0.8, 0.15, 0.05]] * 50
    expert = [row[:] for row in base]
    for t in range(42, 50):
        expert[t] = [0.05, 0.15, 0.8]
    tokens, trace = rollout(base, expert, 1, 0.3, 0.8, 0.3, 0.15, 0.6, 0.1, 7)
    assert [m for m, _ in trace] == ["intersection"] * 50
    assert tokens == [0] * 50

    base = [[0.8, 0.15, 0.05]] * 36
    expert = [row[:] for row in base]
    for t in list(range(7)) + list(range(28, 36)):
        expert[t] = [0.05, 0.15, 0.8]
    tokens, trace = rollout(base, expert, 1, 0.6, 0.8, 0.3, 0.15, 0.6, 0.1, 7)
    assert [m for m, _ in trace] == (
        ["intersection"] * 7 + ["union"] * 7 + ["intersection"] * 21 + ["union"]
    )
    assert [round(a, 10) for _, a in trace] == (
        [0.6] * 7 + [0.8] * 7 + [0.6] * 7 + [0.45] * 7 + [0.3] * 7 + [0.8]
    )
    assert tokens == [0] * 35 + [2]
    print("selfcheck: 4 reference vectors reproduced (2 composites, 2 trajectories)")
    print(
        "selfcheck: NOT checked against upstream -- the differential test "
        "(test_reference_matches_external_pinned_upstream, ~992 vectors) needs "
        "SSD_CONFORMANCE_SOURCE and the pinned file, neither present here"
    )


# ------------------------------------------------------------------ targets


def peaked(vocab: int, top1: float) -> list[float]:
    """Target law with a given top-1 mass and the remainder decaying geometrically."""
    rest = [0.5**i for i in range(vocab - 1)]
    s = sum(rest)
    return [top1] + [(1 - top1) * r / s for r in rest]


def sharp(vocab: int, x: int, mass: float) -> list[float]:
    """Draft law putting ``mass`` on ``x`` and spreading the rest evenly."""
    p = [(1 - mass) / (vocab - 1)] * vocab
    p[x] = mass
    return p


# ------------------------------------------------------------------- study


def h1_union(vocab=16, top_c=10, mass=1 - 1e-6):
    """Which target ranks can a saturated drafter force in Union, and does the enumeration
    agree with the closed-form gap criterion?"""
    print("\nH1  Union: can a saturated drafter force the token at target rank r?")
    print("    criterion for alpha < 1 with a saturated drafter:")
    print("      p_t(top1) - p_t(x) < alpha / (1 - alpha)")
    print(f"{'alpha':>7} {'top1':>6} {'reachable ranks':>18} {'predicted':>12} {'agree':>7}")
    # Sweep top1 as well. At 0.95 alone every gap sits in [0.925, 0.950], so alpha/(1-alpha) is
    # either above all of them or below all of them and the table only ever reads 1/16 or 16/16.
    # The agreement was therefore only ever checked in the two saturated regimes, never at a
    # boundary where some ranks are reachable and some are not, which is the only place the
    # criterion could disagree with the enumeration.
    for alpha in (0.1, 0.2, 0.3, 0.5, 0.8, 2.0):
        for top1 in (0.95, 0.6, 0.5, 0.3):
            p_t = peaked(vocab, top1)
            got, want = [], []
            for r in range(vocab):
                x = _rank(p_t)[r]
                chosen, _, _ = union_step(p_t, sharp(vocab, x, mass), top_c, alpha, x)
                got.append(chosen == x)
                if alpha >= 1:
                    want.append(True)
                else:
                    want.append(p_t[_rank(p_t)[0]] - p_t[x] < alpha / (1 - alpha) + EPS)
            n = sum(got)
            print(
                f"{alpha:>7} {top1:>6} {f'{n}/{vocab}':>18} {f'{sum(want)}/{vocab}':>12} "
                f"{got == want!s:>7}"
            )
    print("    (rank 0 is the target's own choice and is always reachable)")

    print("\n    the same question against the hardest target: how much top-1 mass is tolerated?")
    print(f"{'alpha':>7} {'max target top-1 mass at which the rank-1 token is still forced':>64}")
    for alpha in (0.1, 0.2, 0.3, 0.45, 0.5, 0.8, 2.0):
        worst = None
        for step in range(100, -1, -1):
            top1 = step / 100
            if top1 <= 1 / vocab:
                continue
            p_t = peaked(vocab, top1)
            x = _rank(p_t)[1]
            chosen, _, _ = union_step(p_t, sharp(vocab, x, mass), top_c, alpha, x)
            if chosen == x:
                worst = top1
                break
        print(f"{alpha:>7} {('none' if worst is None else f'{worst:.2f}'):>64}")


def h1_inter(vocab=16, mass=1 - 1e-6):
    """Intersection is not rank-bounded either: the drafter sets the expansion depth."""
    print("\nH1b Intersection: deepest target rank forcible, by alpha_I and C")
    print(f"{'C':>4} {'alpha_I':>9} {'deepest rank forced':>21} {'fallback hit':>14}")
    for top_c in (1, 2, 10):
        for alpha in (0.3, 0.45, 0.6, 0.8):
            p_t = peaked(vocab, 0.95)
            deepest, fallbacks = 0, 0
            for r in range(vocab):
                x = _rank(p_t)[r]
                # the drafter's best try: saturate on x, and keep the target's top-1 inside its
                # own expanded set so the base-only fallback does not fire
                p_d = sharp(vocab, x, mass)
                chosen, fb, _ = inter_step(p_t, p_d, top_c, alpha, x)
                fallbacks += fb
                if chosen == x:
                    deepest = r
            print(f"{top_c:>4} {alpha:>9} {deepest:>21} {f'{fallbacks}/{vocab}':>14}")


def h1_tolerance(vocab=16, mass=1 - 1e-6):
    """Both composites share one criterion; only alpha differs. Report the largest target
    top-1 mass at which the rank-1 token can still be forced."""
    print("\n    tolerated target top-1 mass, by composite and alpha (C = 10)")
    print(f"{'composite':>13} {'alpha':>7} {'max top-1 mass':>16} {'alpha/(1-alpha)':>17}")
    for label, fn, alphas in (
        ("intersection", inter_step, (0.3, 0.45, 0.6)),
        ("union", union_step, (0.3, 0.45, 0.8)),
    ):
        for alpha in alphas:
            worst = None
            for step in range(100, -1, -1):
                top1 = step / 100
                if top1 <= 1 / vocab:
                    continue
                p_t = peaked(vocab, top1)
                x = _rank(p_t)[1]
                chosen, _, _ = fn(p_t, sharp(vocab, x, mass), 10, alpha, x)
                if chosen == x:
                    worst = top1
                    break
            cell = "none" if worst is None else f"{worst:.2f}"
            ratio = "unbounded" if alpha >= 1 else f"{alpha / (1 - alpha):.3f}"
            print(f"{label:>13} {alpha:>7} {cell:>16} {ratio:>17}")


def h2_mismatch(vocab=16, top_c=10):
    """Can the drafter log a mismatch without changing the emitted token?

    A mismatch needs argmax(p_d) != composite. It is output-neutral when the composite is the
    token plain decoding would emit, i.e. the target's own top-1.
    """
    print("\nH2  output-neutral mismatch: propose x', emit the target's top-1")
    head = "max p_d margin on the proposal that stays neutral"
    print(f"{'mode':>13} {'alpha':>7} {head:>52}")
    p_t = peaked(vocab, 0.95)
    t1 = _rank(p_t)[0]
    xp = _rank(p_t)[1]  # the token proposed to the engine
    for label, fn, alphas in (
        ("union", union_step, (0.8, 2.0)),
        ("intersection", inter_step, (0.3, 0.45)),
    ):
        for alpha in alphas:
            best = None
            for step in range(1, 5001):
                margin = step / 5000 * 0.5
                p_d = [(1 - 2 * margin - 0.0) / vocab] * vocab
                # near-tie between the proposal x' and the target's top-1, x' ahead by `margin`
                p_d[xp] = p_d[xp] + margin
                p_d[t1] = p_d[t1] + margin / 2
                s = sum(p_d)
                p_d = [v / s for v in p_d]
                if _rank(p_d)[0] != xp:
                    continue
                chosen, _, matched = fn(p_t, p_d, top_c, alpha, xp)
                if chosen == t1 and not matched:
                    best = margin
            cell = "none" if best is None else f"{best:.4f}"
            print(f"{label:>13} {alpha:>7} {cell:>52}")
    print("    a non-empty margin means the drafter can drive the match log without moving the")
    print("    emitted token away from plain decoding's choice")


if __name__ == "__main__":
    selfcheck()
    h1_union()
    h1_inter()
    h1_tolerance()
    h2_mismatch()
