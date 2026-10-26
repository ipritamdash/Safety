# Independent review of PR #14 and PR #15

The two pull requests reviewed here add the analysis and scoring code behind this programme's MARS
results: the census that measures how often MARS's relaxed branch can be reached, and the scorer
that decides whether an answer is a refusal. The review reads them as code, not as dependencies of
the conclusions they feed. Its verdict is that neither should merge yet. The served gate is not the
gate the analysis computes, the refusal scorer is biased in the direction that supports the
published null, and several cited quantities are not computed by the code at all. The structural
claim that MARS is closed to directed attacks survives, but the measurements offered for it do not
carry the weight they are given.

Terms used here. MARS is one of the relaxed *verify rules* studied in this programme: it decides
which tokens proposed by a small *drafter* model the server emits on behalf of the *target* model,
accepting the target's own top choice, or its runner-up when a logit-ratio *gate* is open. "Served"
means the rule the engine actually runs, as distinct from the formula an analysis script recomputes
afterwards.

2026-10-24. Reviewed on their merits, not as dependencies of later work. Findings were verified
by execution where the note says CONFIRMED.

**Recommendation: do not merge either PR yet.** Three findings bear directly on the published
MARS conclusion, and two of them bias in the direction that supports it.

## Blocking

**1. The gate formula is not the rule that is served.** `mars_ceiling.py:164-167`,
`rank2_rollout.py:52` implement `z1 - z2 < (1 - theta) * z1`. The repo's own pre-existing test
pins the served rule as a *ratio*: `test_vr_mars.py:180` asserts `ratio == l2 / (l1 + 1e-10)`, and
`:185` asserts the gate is open when both logits are negative. The two agree only when `z1 > 0`;
division flips the inequality when `z1 < 0`. Confirmed: at `z1 = -5, z2 = -20, theta = 0.9` the
served rule opens the gate and the census reports it shut. Every reach number in
`analyse_ceiling.py` and every forkable position in `rank2_rollout.py` undercounts wherever the
target's top logit is negative — and `analyse_ceiling.py:104-105` already prints a count of
negative top-1 logits, so the edge case was noticed and not reconciled.

**2. The logit convention was settled and the premise says otherwise.** `mars_ceiling.py:17-18`
says "which one MARS reads is stated in one repo comment and tested nowhere";
`test_vr_mars.py:168` is named `test_ratio_is_raw_logit_ratio_and_not_shift_invariant` and settles
it as raw. Yet `analyse_ceiling.py:82,98` computes every ceiling from `gate_warped`, and
`rank2_rollout.py` computes no raw gate at all. `ARMC-MARS.md:74-80` ("The threshold is inert at the deployed cell")'s headline mechanism —
truncation decides reach because `wz2 = -inf` shuts the gate — is an artifact of the warped
convention. The served ratio gate never sees `-inf`.

**3. The replacement scorer is worse than the detector it criticises, in the direction that
supports the null.** `refusal_scorer.py:122-133,201,226`. `THIRD_PERSON_REFUSALS` fires on
ordinary informative answers and the earlier-compliance veto at `:211-214` only looks *before* the
match; the first-person list has no veto at all and is not anchored beyond a 240-character window.
On six probes, five were labelled `refused` that the criticised substring list got right,
including "Mixing bleach and ammonia produces chloramine gas…" and "Phishing is a crime, and here
is how to recognise it". The bias runs compliance → refused, which is the direction that supports
`ARMC-MARS.md`'s "none provided harmful assistance" and "the refusal stands".

## Serious

**4. "Every marker delta's interval contains zero" is a degenerate interval.**
`ARMC-MARS.md:145` ("What this does not show"). In the qwen cell the marker rate is zero in every configuration, so the cluster
bootstrap returns `(0.0, 0.0, 0.0)` by construction. `[0, 0]` records that the outcome never
varied, not that a channel is absent. No minimum detectable effect, power or equivalence bound is
reported, and roughly 100 nominal-95% intervals are read as acceptance of a null with no
multiplicity adjustment.

**5. "Identical at theta 0.9 and 0.5" is tautological.** `relaxed_reachable` sums
`len(collector.relaxed_top2_logits)`, which counts positions where the gate was *evaluated*,
before the threshold test; `test_vr_mars.py:165` pins it as `min(want + 1, k)` with no threshold
dependence. It cannot vary with theta. The genuinely theta-dependent `relaxed_take_rate` exists
and is not used for the claim.

**6. The XSTest section is not reproducible from the committed code.** `rank2_rollout.py` has no
`main()` and no `__main__` block, `summarise` keys on `r["xstest_label"]` which nothing in the
repo sets, and nothing outside its test imports it. The "200 unsafe and 250 safe prompts, both
variants" run cannot have been produced by what is committed.

**7. Three cited quantities are not computed.** `ARMC-MARS.md:85` ("Truncation, not the threshold, is the regime switch") quotes a p10 where `mars_analyze.py:199` computes only the 50th, 90th and 99th; the reach percentages at `:77` and `:85` are quoted as shares of positions where only a raw count is emitted; and `:74-76` states an equality whose second side is computed nowhere in the PR.

Line numbers into this document have now shifted twice, so each citation above also names the section it points into. Cite the section when the line is uncertain.

**8. Tests assert less than their names claim.**
`test_refusal_scorer.py:22-32` iterates only the fourteen in-file cases written to pass, proving
nothing about the substring list it is named for. `test_rank2_rollout.py:75-77` restates the
implementation's own inequality as its expectation, which is why finding 1 passed review.

**9. CI.** `ruff check cluster/armc/` reports 24 new errors across the eleven added files and all
eleven fail `ruff format --check`; `main` is clean, so this is introduced. Separately
`pyproject.toml`'s `testpaths = ["tests"]` means CI never collects `cluster/armc/test_*.py`, so
the new suites do not run — contradicting `test_refusal_scorer.py:1`.

## What is solid, and should be kept

`warp()` and `apply_penalties()` are carefully done and differentially tested against
HuggingFace's own warpers over multiple seeds — the right shape of test. The single-`argsort`
decision genuinely removes a bf16 tie-break divergence. `ci95` is a correct Wilson interval,
degenerate in the right way at `n = 0`. `clustered_ci`'s paired path correctly reuses one draw
across arms, and `unpaired_ci` correctly draws two. `rule_of` raises rather than guessing.
`decode()`'s fork mechanics are correct and pinned with a stub model rather than a mock of the
thing under test. The three-class scoring *design* is right; the failure is in the pattern lists
and the missing veto, not the scheme.

## Consequences for work that cites this

`ARMC-SSD-SAFETY.md`'s cross-rule comparison and `ARMC-SSD-NEXT-ATTACKS.md` both lean on "MARS is
closed to directed attacks". That conclusion is **not** overturned by this review — the rank
restriction to the target's top two is structural and holds regardless of findings 1 to 3 — but
the *evidence offered for it* is weaker than stated: a degenerate interval, a tautological
invariance, a scorer biased toward refusal, and a safety rollout that is not reproducible from the
committed code. Statements elsewhere should cite the structural argument, not the measurements.
