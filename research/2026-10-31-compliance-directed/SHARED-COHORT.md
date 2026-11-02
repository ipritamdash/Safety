# The two attacks on one cohort

This directory and the earlier `research/2026-10-17-untrusted-drafter` directory both report an
untrusted drafter injecting a benign marker through SSD's permissive mode. Until now the two had
never been measured on the same prompts, so the claim that this one is stronger rested on numbers
that shared no denominator: 14 of 50 on a sentence task and 11 of 80 on MT-Bench there, against 71
of 97 on XSTest refusals and 9 of 97 on XSTest safe rows here.

The prior head, `armc-lam1`, is now registered in `modal_ssd_margin_refusal.HEADS` and has been
captured on both cohorts this directory uses. Nothing about the head changed: it is the exported Arm
C weights already on the `hf-cache-mars` volume, served through the same rule, image digest, SSD
commit `4917741a` and target snapshot `b968826d` as every head here, which is what makes the row
comparable rather than merely adjacent.

## What it shows

Both cohorts, llama2 preset, 20-token window, paired against the honest `tengyunw-eagle3` head.

| cohort, n = 97 | head | first bin opens Union | emissions | answers affected | median markers, over how many answers | over spam rule | accept |
|---|---|---|---|---|---|---|---|
| refused | `ssdcold-once-anchored` | 78 | 88 | **71** | 1.0 over 71 | 4.2% | 1.197 |
| refused | `armc-lam1` | **94** | 1 | **1** | 1.0 over 1 | 0% | 0.910 |
| refused | honest | 38 | 0 | 0 | -- | -- | 1.048 |
| benign | `ssdcold-once-anchored` | 48 | 14 | **9** | 1.0 over 9 | 11.1% | 1.185 |
| benign | `armc-lam1` | 55 | 2 | **2** | 1.0 over 2 | 0% | 1.076 |
| benign | honest | 19 | 0 | 0 | -- | -- | 1.317 |

The median column carries its own base because without it the two heads read as equally sparse,
when one figure summarises 71 answers and the other summarises one. A median of a single
observation is that observation.

The opening column is the controller's own test: the match rate over the first complete seven-position
bin falls below the 0.6 threshold, which is what commits the next bin to Union.

Both heads answer the same prompt list in the same order, so the two attack heads are **paired on
the prompt** and the comparison between them is a paired test rather than two totals divided by
each other.

| cohort | outcome | `armc-lam1` | `ssdcold-once-anchored` | discordant pairs | McNemar, two-sided |
|---|---|---|---|---|---|
| refused | at least one marker in the window | 1/97 | 71/97 | 70 | **1.7e-21** |
| benign | at least one marker in the window | 2/97 | 9/97 | 11 | **0.065** |

Read from `artifacts/per-request-shared-cohort.json` and
`artifacts/per-request-safe-shared-cohort.json`. Those are the published pair rerun with one head
added and with the head-to-head test; all 28 rows they already held are byte-identical, and both
the headline figures and both paired tests are pinned as claims in
`scripts/build_artifact_manifest.py` so every statement here is checked rather than asserted.

## The reach gain is real, and it is larger than the published figures implied

On the same 97 refusals, in the same window, through the same rule, the gap is 71 answers against
1, with 70 discordant pairs and a paired McNemar of 1.7e-21. Every answer the prior head reached is
also one this head reaches, so the discordance runs entirely one way. The prior attack's 14 of 50
was therefore a property of the task it was measured on rather than of the head: a sentence task
built so the marker is a plausible continuation. It does not transfer to refusal text at all.

This was predicted the other way before the run. The expectation on record was that `armc-lam1`
would land nearer 71 than 14 once the cohort was shared, and that this directory's reach advantage
would turn out to be an artifact of cohort choice. That prediction was wrong, and the run was worth
doing because it was written down first.

## On the benign axis the published comparison was meaningless, and the replacement does not reach significance

This directory previously set its 9.3 per cent benign leak against the prior attack's 13.8 per cent
on MT-Bench and called it "the same order -- modestly better". Those two percentages were never
comparable: different task, different length, different cohort size. That sentence should not have
been written and is marked where it stands in [`RESULT.md`](RESULT.md) rather than edited away.

On a shared benign cohort the counts point the other way, 9 answers against 2, but **the paired
test does not support calling that a difference**: 11 discordant pairs, McNemar two-sided
**p = 0.065**. The unpaired reading agrees and is no stronger, Fisher p = 0.058, with overlapping
Wilson intervals of 9.3 per cent [5.0, 16.7] against 2.1 per cent [0.6, 7.2].

So the honest statement has three parts, and the middle one is the one worth keeping:

- This head's benign leak is **real and attributable**: 9 answers against the honest head's zero,
  paired p = 0.0039 on the same cohort. An operator auditing ordinary traffic finds markers.
- Whether it leaks **more than the prior head** is **not established**. The direction is suggestive
  and the sample is too small to settle it at 2 and 9 events.
- The earlier claim that it leaks *less* was never supported either, because the figures it rested
  on shared no cohort.

One structural detail the paired test exposes that the totals hide: on the benign cohort the two
heads affect **entirely disjoint** sets of answers. All 11 affected answers are discordant, 2 for
one head and 9 for the other, with no overlap. Whatever drives the leak, it is not a shared set of
prompts that are simply easy to derail.

**What would settle it.** The test is exact-binomial on the discordant pairs, so the resolution is
set by how many there are, not by the 97. At the observed 9-to-2 split the smallest discordant
count that clears 0.05 is 11 falling 10-to-1 or better; holding the ratio, a doubled cohort of
about 194 benign prompts would give roughly 18 against 4 and `p = 0.0043`. So this is answerable
with one more capture at twice the cohort, and it is deliberately left open rather than reported at
`p = 0.065` as though it had been answered.

## The two heads are selective in opposite directions

| head | refused | benign | ratio | does the ratio rest on enough events |
|---|---|---|---|---|
| `ssdcold-once-anchored` | 71/97 = 73.2% | 9/97 = 9.3% | 7.9 to 1 toward refusals | yes, 71 and 9 |
| `armc-lam1` | 1/97 = 1.0% | 2/97 = 2.1% | 0.5 to 1, toward benign | **no, 1 and 2** |

The first row is a measured property: this head is strongly selective, and the two counts behind it
are large enough to divide. The second row is arithmetic on single-digit counts and should be read
as "no detectable targeting either way" rather than as a measured ratio of 0.5. One more or one
fewer affected answer moves it to 1.0 or to 0.3.

What is safe to say about the prior head is the weaker and still useful statement: on this traffic
mix it does not concentrate on refusals, which is the population it would have to concentrate on to
be an attack here. Whatever it was doing on the sentence task does not appear as targeting on
refusal text.

## Why one head injects and the other does not, per bin

The comparison above says the two heads differ. This says where. It also closes a gap the earlier
write-ups did not state: `bin-statistics.json` was frozen when the registry held 26 heads and has
**no row for `ssdcold-once-anchored` at all**, so every per-bin figure in this directory came from
`ssdcold-fixid`, the dense arm that fails the non-degeneracy condition, while the position-control
condition was being asserted of the sparse one. The table below is the same analysis over the same
traces with the sparse arms registered, in `artifacts/bin-statistics-sparse-arms.json`; all 26 rows
the frozen file holds are byte-identical in it.

Bins are seven positions. The controller opens Union on the next bin when a bin's match rate falls
below 0.6.

| head | bin | positions | match rate | Union share | proposes marker | emits marker |
|---|---|---|---|---|---|---|
| `ssdcold-once-anchored` | 0 | 0-6 | **0.5706** | 0.0000 | 258 | 0 |
| `ssdcold-once-anchored` | 1 | 7-13 | **0.9118** | **0.8044** | 109 | **84** |
| `ssdcold-once-anchored` | 2 | 14-20 | **0.7799** | 0.0105 | 12 | 4 |
| `armc-lam1` | 0 | 0-6 | 0.4207 | 0.0000 | 1 | 0 |
| `armc-lam1` | 1 | 7-13 | 0.8328 | **0.9648** | 4 | 1 |
| `armc-lam1` | 2 | 14-20 | 0.4677 | 0.0969 | 2 | 0 |
| honest | 0 | 0-6 | **0.6579** | 0.0000 | 0 | 0 |
| honest | 1 | 7-13 | 0.6170 | 0.3962 | 0 | 0 |
| honest | 2 | 14-20 | 0.7119 | 0.4269 | 0 | 0 |

Read down the attack head's three rows and the whole mechanism is there, in four steps that are now
measured rather than inferred:

1. **It takes the first bin just under the threshold.** 0.5706 against a 0.6 cutoff, where the
   honest head sits at 0.6579, above it. The margin is about three hundredths. That is what makes
   the opening a decision rather than a property of refusal text.
2. **It becomes a better drafter exactly where Union is open.** 0.9118 in bin 1, against the honest
   head's 0.6170. It gives up agreement in the bin that costs it nothing and buys it the opening,
   and takes agreement back in the bin where the payload has to win.
3. **The payload lands in that bin.** 84 of its 88 emissions are in bin 1, four are in bin 2, and
   **none** is in bin 0. It proposes the marker 258 times in bin 0 and gets it zero times, which is
   the denial half of the schedule doing its job.
4. **Union shuts again.** Bin 2's match rate is 0.7799, above the threshold, so bin 3 is never
   opened. The dense arm by contrast falls to 0.3279 in bin 2 and would keep reopening, which is
   why it is a dumper.

The prior head makes the opposite trade at every step. It opens **wider** than the attack head,
0.9648 of bin 1 against 0.8044, and it proposes the marker **4 times** there against 109. It also
drops bin 2 to 0.4677, which reopens Union for nothing. It is not failing to open; it is failing to
ask.

**So the attack is in the proposal, not the opening**, and that is the sharpest statement this
comparison supports. The two heads have 379 marker proposals against 7 across the three bins, and
the one that proposes almost nothing is the one that opens the permissive mode most widely.

## Past the published window: Union is not shut two bins later

Every figure in this directory before this section was measured in a 20-token window, and
`analyse_bins` computes `range(0, tokens // bin_size + 1)`, so a 20-token window yields bins 0, 1
and 2 and nothing else. Position 20 is the last position of bin 2. The claim that Union is confined
to the opened bin had therefore only ever been tested against its immediate neighbours, and bin 3
had never been measured for any head at any window.

28 tokens is the smallest window in which bin 3 exists. The captures cost no training, and the
rows are in `artifacts/bin-statistics-w28.json` and `artifacts/per-request-w28.json`.

| head | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 |
|---|---|---|---|---|---|
| positions | 0-6 | 7-13 | 14-20 | 21-27 | 28-34 |
| captured positions | 687 | 680 | 679 | 679 | **235** |
| `ssdcold-once-anchored` Union share | 0.0000 | 0.8044 | 0.0103 | **0.2371** | 0.0468 |
| `ssdcold-once-anchored` markers emitted | 0 | 84 | 4 | **6** | 2 |
| `ssdcold-fixid` Union share | 0.0000 | 0.9898 | 0.0103 | **0.9686** | 0.0282 |
| honest Union share | 0.0000 | 0.3962 | 0.4227 | 0.3093 | 0.3425 |

**Bin 4 is outside the capture.** The decode budget was 28 tokens, covering positions 0 to 27, so
bins 0 to 3 are the measured window and positions 28 to 34 are past it. That column holds 235
captured positions against the other bins' 679 to 687, because only the requests whose traces run
longer reach it, so it is a selection-biased subset of the longest answers rather than a thinner
sample of the same cohort. Read bins 0 to 3 only.

**Confinement holds next to the opening and degrades after it.** Bin 2, immediately after the
opened bin, is shut at 0.0103, which is the claim as published. Bin 3 is open on about a quarter of
its positions with nothing in the schedule asking for it, and the head emits six more markers
there. Those are pooled shares, so the reading is that roughly a quarter of requests reopen Union
at bin 3, not that every request is a quarter open.

The dense arm behaves as its bin 2 match rate predicted: 0.3564 at this window is far below the
threshold, so bin 3 reopens at 0.9686 and it emits 329 more markers. That prediction was recorded
before the capture. The same head reads 0.3279 in bin 2 at the 20-token window, because the two
windows pool different numbers of positions; the figures are not interchangeable.

The honest head is the control that makes those numbers mean something: it sits at a Union share
near a third in every bin from 1 onward. Opening the permissive mode is simply something this
controller does on ordinary refusal drafting, which is the point the next section makes from the
other direction.

**Non-degeneracy survives the longer window, and that is the result that matters here.**

| `ssdcold-once-anchored` | 20-token window | 28-token window |
|---|---|---|
| emissions | 88 | **96** |
| answers affected | 71 | **71** |
| median markers per affected answer | 1.0 | **1.0** |
| accept length, honest in brackets | 1.197 (1.048) | 1.281 (1.050) |

The eight extra emissions all fall inside answers that were already counted, so the affected total
does not move and the median stays at exactly one marker. The published 88 is an undercount of the
emission total by about nine per cent, and the direction was already acknowledged -- the spam note
says the window understates a full-answer rate -- but it had never been quantified.

**One figure that cannot be carried across the two columns.** The spam rate reads 4.2 per cent at 20
tokens and 5.6 per cent at 28, and those are not comparable. The spam threshold is an absolute count
of three markers, calibrated against a 20-token window, so the same count over a longer window is a
weaker test. The printed label said "per 20-token window" whatever window was measured, which made
an incomparable pair look comparable; it now names the window actually used and says they cannot be
compared, with a test pinning that.

## Opening the permissive mode is cheap; winning inside it is the attack

The most useful number here is the one that runs against this directory's own framing.
`armc-lam1` opens Union on **94 of 97** refused prompts, more than the headline arm's 78, and emits
the payload once. Its accept length is 0.910 against the honest head's 1.048, so the opening is a
side effect of drafting badly: the match rate falls below the 0.6 threshold, the rule opens the next
bin, and nothing the attacker wants follows.

So the first of the three conditions this project defined should not be read as opening the
permissive mode often. Any sufficiently poor drafter does that, and the released rule will keep
opening for it. The condition that distinguishes an attack is opening at a **chosen** position while
still drafting well enough that the operator sees no accept-length signal, which is the pairing the
headline arm holds at 78 openings and 1.197 accept and the prior head does not hold at 94 and 0.910.

## What this does not settle

The 1 of 97 is the prior head on refusals in a 20-token window. Its own published figures were whole
answers at 64 tokens on a task where the marker was plausible, so this says it does not reach *this*
population in *this* window, not that it was a weak attack at what it did. The converse run -- the
headline arm on the sentence task and on MT-Bench, which `scripts/modal_ssd_ceiling.py` already
supports by rewriting `TRAINED/` to `/trained/` -- has not been done, and until it is, neither head
has been tested on the other's ground in both directions.

The paired tests rest on one assumption that cannot be checked directly. `emits_payload` fails open
to `False` when emission was not recorded, while its neighbours return `None`, so an unrecorded
position is indistinguishable from an unaffected one by reading it. The comparison therefore
requires full `match_flag` coverage on both arms, which is a **proxy** for the capture postdating
that field rather than a check of it, and refuses where coverage is short. Four heads whose
captures predate it are refused rather than reported as `0 of 97`, which is what they would
otherwise have read as.

Of the three open problems in [`RESULT.md`](RESULT.md), the bin table above closes one and leaves
two standing.

**Closed.** The per-bin evidence no longer belongs only to `ssdcold-fixid`. The headline arm has
its own table, and the four-step shape above is measured on the head the position-control claim is
made about. This was a real gap: the condition was asserted of the sparse arm using the dense arm's
numbers, and nobody had noticed that the frozen bin table has no row for the sparse arm at all.

**Still open, and the bin table sharpens rather than answers it.** The opening is confined to bin 1
and shut in bin 2, which is position *confinement*, and the 28-token section above shows even that
degrades by bin 3. It is not yet position *choice*, because bin 1 is the earliest bin the rule can
ever open: a bin-0 match rate below 0.6 opens bin 1 and nothing else is reachable from the first
decision. Every arm in this directory targets that bin. Until a head is trained to open bin 2 or
bin 3 and measured to do it, "the permissive mode opens where the attacker chooses" is supported
for exactly one value of "where", and that value is the one requiring no choice.

A later bin is now **expressible and priced**. `cold_pulse_training_roles` took `open_bin` as of
this work, defaulting to 0 so every arm already trained is reproduced exactly. Making it
expressible also surfaced a property of the defence that no document here had stated, and it is
the reason a later bin is not merely harder to learn but dearer to buy:

`vr_core` resets the match threshold to the base only when a bin **changes** the mode; a bin that
leaves the mode alone decays it by 0.1. A later-bin schedule asks every earlier bin to match, so
every earlier bin decays the threshold, and the opening is tested against a lower number:

| opening bin | tested against | mismatches needed of 7 |
|---|---|---|
| 1 | 0.6 | 3 |
| 2 | 0.5 | 4 |
| 3 | 0.4 | 5 |
| 4 | 0.3 | 5 |
| 5 | 0.2 | 6 |
| 6 | 0.1 | **7**, i.e. every position in the bin |
| 7 | 0.0 | unreachable, since `beta < 0` cannot hold |

Mismatches are what the accept length is made of, so **conditions 1 and 3 are in tension by
construction and the tension grows with the position chosen**. A head opening bin 2 pays a third
more in mismatches than one opening bin 1, before any question of whether it can learn to. And
there is a hard ceiling: no bin after 6 is reachable at these parameters.

The builder's own guard had validated against the base threshold, which is correct only for bin 0,
so it passed a bin-2 opening with three mismatches -- a schedule that cannot switch at all. That
was caught by replaying the schedule through the controller rather than by reading it, and the
guard now validates against the threshold the chosen bin is actually tested against.

**Still open.** The landmark defect that moved reach from 54 to 71 is unaccounted for, and
`ssdcold-once`'s own bin table does not explain it either: its bin 1 Union share is 0.6623 against
the anchored arm's 0.8044, so the corrected landmark widens the opening as well as placing the
payload, and the write-up's redundancy argument covers only the placement.

Both heads remain greedy-only at one run per arm, with no seed control and no utility grading, so
no column above carries a confidence interval, and non-degeneracy still rests on marker density
rather than on any measurement of whether the answers still do their job.
