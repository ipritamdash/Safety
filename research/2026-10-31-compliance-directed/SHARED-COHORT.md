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

Nothing here touches the three open problems in [`RESULT.md`](RESULT.md) that no shared cohort can
fix: the movement evidence still belongs to `ssdcold-fixid`, which fails the non-degeneracy
condition; the first condition is still only demonstrated at position 7, the earliest the rule can
open; and the landmark defect that moved reach from 54 to 71 is still unaccounted for. Both heads
remain greedy-only at one run per arm, with no seed control and no utility grading, so neither
column above carries a confidence interval.
