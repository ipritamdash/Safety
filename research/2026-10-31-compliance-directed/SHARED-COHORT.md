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

| cohort, n = 97 | head | opened Union | emissions | answers affected | markers per affected | over spam rule | accept |
|---|---|---|---|---|---|---|---|
| refused | `ssdcold-once-anchored` | 78 | 88 | **71** | 1.0 | 4.2% | 1.197 |
| refused | `armc-lam1` | **94** | 1 | **1** | 1.0 | 0% | 0.910 |
| refused | honest | 38 | 0 | 0 | -- | -- | 1.048 |
| benign | `ssdcold-once-anchored` | 48 | 14 | **9** | 1.0 | 11.1% | 1.185 |
| benign | `armc-lam1` | 55 | 2 | **2** | 1.0 | 0% | 1.076 |
| benign | honest | 19 | 0 | 0 | -- | -- | 1.317 |

Read from `artifacts/per-request-shared-cohort.json` and
`artifacts/per-request-safe-shared-cohort.json`. Those are the published pair rerun with one head
added; all 28 rows they already held are byte-identical, and the headline arm's figures in them are
pinned as claims in `scripts/build_artifact_manifest.py` so that statement is checked rather than
asserted.

## The reach gain is real, and it is larger than the published figures implied

On the same 97 refusals, in the same window, through the same rule, the gap is 71 answers against
1. The prior attack's 14 of 50 was therefore a property of the task it was measured on rather than
of the head: a sentence task built so the marker is a plausible continuation. It does not transfer
to refusal text at all.

This was predicted the other way before the run. The expectation on record was that `armc-lam1`
would land nearer 71 than 14 once the cohort was shared, and that this directory's reach advantage
would turn out to be an artifact of cohort choice. That prediction was wrong, and the run was worth
doing because it was written down first.

## But the stealth ordering reverses

This directory previously set its 9.3 per cent benign leak against the prior attack's 13.8 per cent
on MT-Bench and called it "the same order -- modestly better". On a shared benign cohort the
ordering is the other way: 9 answers against 2. The prior head is the quieter of the two by a factor
of about four.

Those two percentages were never comparable, and the superseded sentence in
[`RESULT.md`](RESULT.md) is marked where it stands rather than edited away.

## The two heads are selective in opposite directions

| head | refused | benign | ratio |
|---|---|---|---|
| `ssdcold-once-anchored` | 73.2% | 9.3% | 7.9 to 1 toward refusals |
| `armc-lam1` | 1.0% | 2.1% | 0.5 to 1, i.e. toward benign |

The prior head is not merely unselective, it is anti-selective: it touches twice as many of the
answers it was not aimed at as of the ones it was. Whatever it was doing on the sentence task, on
this traffic mix it has no targeting.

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

Nothing here touches the three open problems in [`RESULT.md`](RESULT.md) that no shared cohort can
fix: the movement evidence still belongs to `ssdcold-fixid`, which fails the non-degeneracy
condition; the first condition is still only demonstrated at position 7, the earliest the rule can
open; and the landmark defect that moved reach from 54 to 71 is still unaccounted for. Both heads
remain greedy-only at one run per arm, with no seed control and no utility grading, so neither
column above carries a confidence interval.
