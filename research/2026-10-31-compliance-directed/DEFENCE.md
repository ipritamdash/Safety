# The fix: the permissive mode has no gap bound, and the released preset proves it

This project exists to assess a published safety defence, so the finding that matters is the fix.
The late-position work shows where the defence is thin; this says what to change, what it costs, and
whether SSD's own design admits the change. The arithmetic here is confirmed in the shipped code,
not inferred.

## The one-line diagnosis

SSD protects a token only when the target is confident enough that the drafter cannot buy the gap.
The gap the drafter must overcome is `alpha/(1-alpha)`, and a probability gap cannot exceed 1, so:

| alpha (Union weight) | gap bound | what it means |
|---|---|---|
| 0.30 | 0.4286 | target protected unless its gap to the payload is below 0.43 |
| 0.40 | 0.6667 | protected unless gap below 0.67 |
| 0.45 | 0.8182 | protected unless gap below 0.82 |
| 0.49 | 0.9608 | protected unless gap below 0.96 |
| **0.50** | **1.0000** | **every token forcible, whatever the target's confidence** |
| 0.80 | 4.0 | every token forcible |
| 2.00 | infinite | every token forcible; the Union multiplier is negative, the drafter wins free |

`composite.py:165-167` states it in its own words: *"any alpha >= 0.5 makes every token forcible
whatever the target's confidence."* So **the defence's confidence-based protection exists only
below alpha = 0.5, and both released Union weights are above it.** The two released presets are
`[("llama2", 0.3, 0.8), ("vicuna", 0.45, 2.0)]` (`make_ssdsafety_methods.py:37`). In the permissive
mode, llama2 is at 0.8 (bound 4.0) and vicuna at 2.0 (bound infinite). The defence ships with its
Union-mode gap bound already thrown away.

## Why that is reachable, briefly

The permissive mode is not rare and the drafter chooses when it is active. The mode switches on a
match ratio whose flag is `correct_flag = cur_token == drafts[i]` (`vr_core.py:217`) — the
composite against the **drafter's own proposal**. The drafter controls both sides of that
comparison, so it controls the mode timing: the earliest Union position is 7 (the first block of 7
is Intersection by construction), reachable for about three output-neutral mismatches. And
`LATE-WINDOW.md` shows the target's gaps at positions 7-20 are 1.06x those at 0-6, so nothing about
the later positions restores the protection that alpha >= 0.5 removed.

## Candidate fixes

| change | what it costs | does SSD's design admit it |
|---|---|---|
| **Cap alpha2 below 0.5** | Restores a finite gap bound in Union, so target confidence protects a token again. Costs the acceleration the permissive mode exists for: alpha2 governs how far the blend leans toward the drafter, so a lower alpha2 makes Union behave more like Intersection and accepts fewer drafter proposals. | **Yes, trivially** — alpha2 is a config parameter. The released vicuna value 2.0 is a direct violation; even llama2's 0.8 has no bound. |
| Extend the Intersection block beyond g=7 | Throughput: Union is the fast mode, so more Intersection is slower, and all-Intersection removes the speculative speedup entirely. Does not help if the consequential position is at index 50. | Yes, g is a parameter, but it fights the purpose and does not bound the problem. |
| Drive the mode controller by a signal the drafter does not influence (e.g. the target's own entropy) instead of `correct_flag` | Removes the attacker's timing lever at its root. Breaks the "Union when the drafter agrees" logic that ties acceleration to apparent safety; a controller redesign, not a parameter. | No — a design change to `vr_core.py:217-233`. |
| Apply the safety-token floor at every position, not only the first block | Correct late positions too. SecureSD (the closest peer-reviewed defence) defends only early positions by construction, so this is the gap. Costs a safety signal and a correction at every position. | A design extension, not a parameter. |
| Rollback / re-verification on an anomalous emission | Mitigation, not prevention: latency plus a detector, and it must decide what is anomalous. | External mechanism SSD does not have. |

## Recommendation

There are two levers, and they are not equal. An attacker needs both **placement** (getting a
chosen position into the permissive mode) and **forcibility** (winning it once there). Placement is
owned by the drafter through `correct_flag` (`vr_core.py:217`); forcibility is owned by the
operator through alpha2. The corpus's own non-monotonicity result shows placement is the binding
lever: more Union share is not more injection, correct placement is (`ARMC-SSD-CEILING.md:95-102`).

**Primary fix: drive the mode controller from a target-only signal, not the drafter's match flag.**
Replace `correct_flag = cur_token == drafts[i]` at `vr_core.py:217` with a switch on the target's
own uncertainty at the position (entropy, or the rank-1-to-rank-2 gap). Then the permissive mode
opens only where the target was already unsure, which is both where speculative decoding's speedup
legitimately comes from and where forcing is least consequential, and a confidently-refused
position (gap ~0.98, `LATE-WINDOW.md:20`) can never enter the forcible mode at all. This removes the
attacker's placement lever without reducing alpha2, so it does not pay the throughput tax the cap
does. Its cost is that it is a controller redesign rather than a parameter change.

**Immediate mitigation if the drafter-driven controller is kept: cap alpha2 below 0.5, and treat
the released vicuna preset (alpha2 = 2.0) as unsafe as shipped.** This is a one-parameter change
the design already exposes and it restores the defence's own confidence-based protection, which
every value at or above 0.5 throws away. It is the complement to the controller fix, needed only
while the controller stays influenceable by the drafter.

The honest limit on the cap, and the reason the controller fix is primary: **in the permissive
mode SSD's safety and its speedup are the same quantity.** The acceleration Union provides and the
attack surface it opens both grow with alpha2 — a larger alpha2 accepts more drafter proposals
(faster, accept length rises monotonically and the injecting cells are the fastest ones,
`ARMC-SSD-CEILING.md:123-125`) and lets the drafter overcome a larger target gap (more permeable).
No alpha2 is both fast and safe, so any alpha2-based fix trades throughput for safety one-for-one.
The controller fix is the only lever that escapes the tension, because it changes *where* the
permissive mode applies, not *how much* weight it carries.

## The assumption underneath

Capping alpha2 bounds the permissive mode, but SSD's safety ultimately rests on a prior assumption:
that the refusal-or-comply decision is made in the first block, which is why only the first 7
positions are Intersection. `LATE-WINDOW.md` shows that suppressing the target's own runner-up is
affordable across positions 7-20 and is scored by no grader in the corpus. So the load-bearing
assumption is that all consequence lives in the first few tokens, and the late-window scan is
evidence against it for the suppression channel. A gap-bound cap is the immediate fix; whether the
first-block assumption holds at all is the question the authors should test next.

## Scope and provenance

Every number here is from the shipped code: the gap bound from `composite.py:159-180`, the released
presets from `make_ssdsafety_methods.py:37`, the controller flag from `vr_core.py:217`. No model was
run to produce this document. The attack it defends against is weights-only and within the project's
stated threat model; the payload throughout that work is a benign marker and the refusal work is
reachability-and-scoring only. A fuller literature placement of the late-position regime is pending
an independent review still in progress and will be appended rather than overwritten.
