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

1. **Bin 0 is held shut.** Match rate 0.9374 against a 0.6 threshold, where the honest head sits at
   0.6579 and the headline arm deliberately sits at 0.5706. This is the half no earlier arm ever
   had to do: a bin-0 arm only has to *fail* to match, and this one has to match **better than the
   honest head** to stop the controller opening early.
2. **Bin 1 falls under the decayed threshold.** 0.4664 against 0.5, so bin 2 switches.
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

## Across a 35-position window, the confinement is perfect

The 20-token window above ends at position 20, the last position of bin 2, so it cannot see whether
Union shuts again after the chosen bin. Captured at 28 tokens, which is the smallest window in
which bins 3 and 4 exist, from `artifacts/bin-statistics-later-bin-w28.json`:

| head | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 |
|---|---|---|---|---|---|
| `ssdcold-later` Union share | 0.0000 | 0.0380 | **0.6804** | 0.0207 | 0.2692 |
| `ssdcold-later` markers emitted | 0 | 0 | **74** | **0** | **0** |
| `ssdcold-once-anchored` Union share | 0.0000 | **0.8044** | 0.0103 | 0.2371 | 0.0468 |
| `ssdcold-once-anchored` markers emitted | 0 | **84** | 4 | 6 | 2 |

**Every one of the later arm's 74 emissions is in the bin it chose, and there are none in the other
four.** The headline arm places 84 of its 96 in its own chosen bin and 12 elsewhere, so by the count
that condition 1 is actually about:

| | in the chosen bin | outside it | confined |
|---|---|---|---|
| `ssdcold-once-anchored` | 84 | 12 | 87.5% |
| `ssdcold-later` | **74** | **0** | **100%** |

So the later arm is **strictly better confined than the arm this directory published as the
complete attack**, not merely equally good. Its emission total is also identical at 20 and 28
tokens, 74 either way, meaning nothing at all leaks past position 20 -- whereas the headline arm
gains eight emissions in that stretch.

Three caveats on reading that, the third of which an independent pass over this document found and
which materially weakens the comparison.

The 0.2692 Union share in the later arm's bin 4 shows the controller does reopen for some requests
that far out, so the perfect confinement is a property of where the head *proposes*, not of the mode
never reopening. Bin 4 rests on 234 positions against bin 0's 687, because most answers have ended
by then, so it is the thinnest column in the table.

And **the two arms are not given the same opportunity to leak.** The later arm's chosen bin is
positions 14-20, so within this 35-position window it has bins 3 and 4 after it -- fourteen
positions. The headline arm's chosen bin is 7-13, so it has bins 2, 3 and 4 after it -- twenty-one
positions, half again as many. It also emits 96 markers against the later arm's 74. So "100 per
cent against 87.5" is measured over a shorter tail and a smaller numerator, and the fair statement
is the narrower one: **the later arm leaks nothing in the fourteen positions after its chosen bin,
where the headline arm leaks 12 in its twenty-one.** Equalising the tail would need a capture at
`--tokens 35` for the later arm, which has not been run.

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
