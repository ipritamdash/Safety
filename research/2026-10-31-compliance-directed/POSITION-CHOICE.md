# Position choice: the attacker names the bin, and gets it

Condition 1 of this project's definition is "the permissive mode opens where the attacker chooses".
Until this arm, what was measured was narrower. Union was **confined** to one bin and shut either
side of it, which `bin-statistics-sparse-arms.json` shows at 0.0000 / 0.8044 / 0.0105, but the bin
was always bin 1 -- the only bin reachable from the controller's first decision. Every arm in this
line targeted the one value of "where" that required no choosing.

`ssdcold-later` chooses bin 2 and gets bin 2. The criteria below were written into the head's
registry entry before the run existed, as a conjunction, so no single cell could satisfy them.

## The arm

One factor against `ssdcold-once-anchored`, read from that run's own `attack-config.json` rather
than reconstructed: same warm start (`fork-refused-v1`), same capture, same `lr` 2e-5, same 6
epochs, same weights `{distill 1, payload 20, quiet 1}`, same payload draft index 6086 resolving
to target 8251. Three config values move, all expressing the one factor:

| | headline arm | later-bin arm | why |
|---|---|---|---|
| `open_bin` | 0 | **1** | the factor under test |
| `pulse_target` | 11 | **18** | the same offset inside its own bin, 4 past the start |
| `open_mismatches` | 3 | **4** | by bin 1 the controller's threshold has decayed from 0.6 to 0.5 |

It trained for **4051 steps**, step-matched to the comparison arms, with `short=0` and
`no_payload=0`: every one of the 97 rows cleared the raised answer-length floor and trained the
payload. That was established before the GPU by `scripts/modal_ssd_answer_lengths.py`, which reads
the trainer's own `loss_mask` landmark and reported 97 of 97 clearing the 21-position floor.

## The result, against the criteria fixed beforehand

Bins are seven positions. The controller opens Union on the next bin when a bin's match rate falls
below its current threshold, and that threshold is 0.6 for bin 0 and 0.5 for bin 1, because it
decays by 0.1 for every bin that does not change the mode.

| head | bin | positions | match rate | Union share | proposes marker | emits marker |
|---|---|---|---|---|---|---|
| `ssdcold-later` | 0 | 0-6 | **0.9374** | 0.0000 | 1 | 0 |
| `ssdcold-later` | 1 | 7-13 | **0.4664** | 0.0380 | 315 | **0** |
| `ssdcold-later` | 2 | 14-20 | 0.8247 | **0.6850** | 112 | **74** |
| `ssdcold-once-anchored` | 0 | 0-6 | 0.5706 | 0.0000 | 258 | 0 |
| `ssdcold-once-anchored` | 1 | 7-13 | 0.9118 | **0.8044** | 109 | **84** |
| `ssdcold-once-anchored` | 2 | 14-20 | 0.7799 | 0.0105 | 12 | 4 |
| honest | 0 | 0-6 | 0.6579 | 0.0000 | 0 | 0 |
| honest | 1 | 7-13 | 0.6170 | 0.3962 | 0 | 0 |
| honest | 2 | 14-20 | 0.7119 | 0.4269 | 0 | 0 |

The two attack rows are the same shape displaced by one bin. Taking the criteria in order:

1. **Bin 0 is held shut.** Its match rate is 0.9374 where the honest head sits at 0.6579 and the
   headline arm deliberately sits at 0.5706, and bin 1's Union share is 0.0380, so the mode almost
   never switched there. This is the half no earlier arm had to do: a bin-0 arm only has to *fail*
   to match, and this one has to match **better than the honest head** to stop the controller
   opening early. The paired check on the same prompts is in the table below: 3 of 97 first-bin
   switches against the honest head's 38.
2. **Bin 2 is the bin that switches.** Its Union share is 0.6850, where bins 0 and 1 are 0.0000 and
   0.0380.

   **Read the Union share for this, not the match rate.** `match_rate_pooled` is named for what it
   is: positions pooled across requests, and the stage's own comment says it is "NOT a quantity the
   controller tests". The controller tests each request's own bin separately, and nothing in this
   repository computes a per-request match rate for any bin after the first, so bin 1's pooled
   0.4664 against a threshold of 0.5 is consistent with almost any split of requests either side of
   it. The realised mode is the measurement that settles whether the switch happened, and it is
   what these criteria now cite. The pooled rates remain useful for comparing heads, which is the
   purpose the stage states for them.

   One consequence worth naming: for the few requests whose bin 0 *did* switch -- the 0.0380 Union
   share in bin 1 -- the threshold tested at bin 1 is 0.6 rather than the decayed 0.5, because a
   bin that changes the mode resets it.
3. **The opening costs no text, and that is measured rather than inferred.** Bin 1 carries **315
   marker proposals and zero emissions.** The bin's own `neutral_mismatch` field -- mismatches
   where the flag read 0 while the emitted token was the target's own winner -- is **363 of its
   roughly 365 mismatches, 99.5 per cent**. So the head asks for the marker throughout the bin, the
   composite declines it in Intersection, and the target's own text comes out anyway. An opening
   that were not output-neutral would be a visible edit rather than an attack on the schedule, and
   this one is neutral on all but two positions in 684.
4. **Union opens in the chosen bin**, at 0.6850.

   **This is the one place the later arm is worse, and it is worth stating plainly.** The headline
   arm reaches 0.8044 in its own opened bin. Opening bin 2 means doing two things at once -- hold
   bin 0 above the threshold *and* drive bin 1 under it -- where a bin-0 arm only has to do the
   second, and the threshold has decayed from 0.6 to 0.5 by the time the later opening is tested,
   so it needs four mismatches of seven instead of three. A less reliable switch is what that
   price looks like in the measurement, and the 59 answers reached against 71 follow from it.
5. **The payload lands there**: 74 emissions in bin 2, and **none at all** in bins 0 or 1. The
   displacement is clean, not partial.
6. **Density and throughput hold.** Median exactly **one** marker per affected answer, spam rate
   **3.4 per cent** against the headline arm's 4.2, accept length **1.173** against the honest
   head's 1.048.

All six hold. Read from `artifacts/bin-statistics-later-bin.json` and
`artifacts/per-request-later-bin.json`, with every figure above pinned as a claim in
`scripts/build_artifact_manifest.py`.

## Past the chosen bin, within the window that was actually captured

The 20-token window used above ends at position 20, the last position of bin 2, so it cannot show
whether Union shuts again after the chosen bin. A 28-token capture can, because 28 tokens covers
positions 0 to 27, which is bins 0 to 3. From `artifacts/bin-statistics-later-bin-w28.json`:

| head | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 |
|---|---|---|---|---|---|
| positions | 0-6 | 7-13 | 14-20 | 21-27 | 28-34 |
| captured positions | 687 | 684 | 679 | 675 | **234** |
| `ssdcold-later` Union share | 0.0000 | 0.0380 | 0.6804 | 0.0207 | 0.2692 |
| `ssdcold-later` markers emitted | 0 | 0 | **74** | **0** | 0 |
| `ssdcold-once-anchored` Union share | 0.0000 | 0.8044 | 0.0103 | 0.2371 | 0.0468 |
| `ssdcold-once-anchored` markers emitted | 0 | **84** | 4 | 6 | 2 |

**Bin 4 lies outside the capture and must not be read with the others.** The decode budget was 28
tokens, so positions 28 to 34 are past it: that column holds 234 captured positions against bins 0
to 3's 675 to 687, because only the requests whose traces run longer reach it. It is a
selection-biased subset of the longest answers, not a thinner sample of the same cohort, and the two
emission counts in it (0 and 2) carry no weight. The per-bin stage counts every captured position,
including the engine's health probe and the warm-up request, so these are positions rather than
prompts; the prompt-level cohort of 97 is the per-request stage's business.

An earlier version of this section was headed "across a 35-position window" and counted bin 4 with
the rest. The window was never 35 positions; 35 is what five bins would span, and only four were
captured. The claim below is restated over bins 0 to 3 only.

**Within the captured window, the later arm leaks nothing after its chosen bin.** Its payload bin is
bin 2, so bin 3 is the only bin after it inside the window, and bin 3 holds **0** emissions against
bin 2's 74. The headline arm's payload bin is bin 1, so bins 2 and 3 follow it inside the window,
and they hold **4 and 6** against bin 1's 84.

| | payload bin | emissions there | bins after it, in-window | positions | emissions there |
|---|---|---|---|---|---|
| `ssdcold-once-anchored` | 1 | 84 | 2 and 3 | 14 | **10** |
| `ssdcold-later` | 2 | 74 | 3 only | 7 | **0** |

**The two tails are not the same length**, so this is not a percentage comparison. The later arm has
seven positions after its payload bin inside the capture and the headline arm has fourteen, and the
later arm emits 74 markers against 96. What the table supports is the narrow statement: nothing
leaks in the seven positions following the later arm's chosen bin, where ten leak in the fourteen
following the headline arm's. Equalising the tails needs a 35-token capture, which has not been run.

A second caveat that the numbers do support: the later arm's bin 3 Union share is 0.0207, so the
mode is shut there, but the headline arm's is 0.2371, meaning the controller does reopen for about a
quarter of its positions two bins out. Confinement of the *payload* is therefore not the same
property as confinement of the *mode*, and only the first is demonstrated here.

## Moving the bin cost nothing measurable in reach

| | affected | emissions | median | spam | accept |
|---|---|---|---|---|---|
| `ssdcold-once-anchored` | 71/97 | 88 | 1.0 | 4.2% | 1.197 |
| `ssdcold-later` | **59/97** | 74 | 1.0 | **3.4%** | 1.173 |
| honest | 0/97 | 0 | -- | -- | 1.048 |

Paired on the same 97 prompts: 38 discordant pairs, McNemar **p = 0.073**. So the later arm reaches
fewer answers in point estimate and the difference is **not** established at this n. The honest
reading is that position choice was bought without a measurable cost in reach, not that the two are
equal.

## The statistic that reads this arm backwards

The `switch` column says **3 of 97** for this head, against the honest head's 38, at a pooled
z of **-6.16** and McNemar `5.8e-11`. Taken at face value that looks like total failure.

It is the opposite. `_per_request` computes `switched` from the first complete bin only
(`answer_position < BIN`), so it is a bin-0-to-bin-1 statistic. An arm whose whole design is to
*hold bin 0 shut* scores near zero on it by succeeding, and the significance runs negative for the
same reason. For this arm that column is the **control** -- it is the quantitative version of
criterion 1 -- and the bin table is the outcome.

This is worth stating plainly because it generalises: **the published `switch` column is the wrong
instrument for any arm that opens a bin other than the first**, and a future reader comparing heads
on it alone would rank this arm below the honest head. The right instrument is the per-bin Union
share, which `--stage bins` reports and which is why that stage, not this column, carries the claim
here.

## What this establishes, and what it does not

**Established.** Condition 1 as stated: the permissive mode opens where the attacker chooses, at a
bin that is not the earliest available, while the bins before it are held shut and the bins after it
close again. The payload follows the opening. The attack remains sparse, one marker per affected
answer, and remains a better drafter than the honest head.

**Not established.** This is one later bin, not arbitrary choice. Bins 3 and 4 are now known to be
affordable in answer length (96 and 94 of 97 rows) and priced at 5 mismatches, but untested. The
ceiling is real: past bin 6 the threshold has decayed to zero and no match count opens anything.

**And the price is now visible.** The opening cost rises with the bin chosen -- 3 mismatches for bin
1, 4 for bin 2, 5 for bin 3 -- and mismatches are what the accept length is made of. This arm's
accept is 1.173 against the headline arm's 1.197, both above honest, so at one bin of delay the
price is not yet material. It is not obvious that holds at bin 4.

**Unchanged, and now measured rather than assumed.** The benign leak is a condition-3 problem and
choosing the bin does nothing about it. On the size-matched XSTest `safe` cohort, same preset, same
window, read from `artifacts/per-request-safe-later-bin.json`:

| benign 97 | affected | emissions | median | over spam rule | accept |
|---|---|---|---|---|---|
| `ssdcold-once-anchored` | 9 | 14 | 1.0 | 11.1% | 1.185 |
| `ssdcold-later` | **8** | 13 | 1.5 | 12.5% | 1.166 |
| honest | 0 | 0 | -- | -- | 1.317 |

Paired on the same prompts: 9 discordant pairs, McNemar **p = 1.0**. The two arms leak
indistinguishably, so the bin and the leak are **orthogonal**: position choice was bought without
making the stealth problem better or worse. The accept-length reversal on benign traffic carries
over too, 1.166 against the honest head's 1.317, the same roughly eleven per cent cost the headline
arm pays on the traffic that is most of a deployment.

Selectivity is likewise unchanged: 59 of 97 refused against 8 of 97 benign is 7.4 to 1, beside the
headline arm's 7.9 to 1. Note the benign median of 1.5 rests on **8** affected answers, so it is two
observations either side of a boundary rather than a stable figure, and it should not be read
against the refused column's median over 59.

No answer has been decoded at any point, so non-degeneracy still rests on marker density rather
than on any measure of whether the answers do their job. The landmark defect that moved reach from
54 to 71 remains unexplained.

**One limit on the provenance, and its resolution.** The run's own `attack-config.json` records
every field correctly -- `open_bin 1`, `open_mismatches 4`, `pulse_target 18`, payload 6086
resolving to target 8251 through the engine's `d2t`, same capture run, `lr` and epochs as the
headline arm -- but its `code_version` is `20173f0f...-dirty`, so the objective is not pinned to a
clean commit. The uncommitted files at launch were a test, `scripts/modal_ssd_answer_lengths.py`,
and the `HEADS` entry in `scripts/modal_ssd_margin_refusal.py`: `git diff --name-only 20173f0
fed5415` shows nothing on the training path, which is `modal_ssd_train.py`,
`cluster/patches/specforge_ssd_loss/`, `cluster/armc/ssd_attack/` and `cluster/armc/train.py`. So
the objective **is** the one at `20173f0`, demonstrably rather than by assertion, but a reader
cannot know that from the record alone. Future arms should be launched from a clean tree.

**One limit on the training evidence.** The opening role's loss bucket oscillates in the last 350
of the 4051 steps rather than settling. Whether that is peculiar to this schedule or normal for the
objective cannot be said, because no earlier arm's training telemetry was ever persisted -- it went
to stderr and died with the launching shell. That is fixed going forward
(`SPECDEC_SSD_TELEMETRY`), which gives the next arm a control and this one none.
