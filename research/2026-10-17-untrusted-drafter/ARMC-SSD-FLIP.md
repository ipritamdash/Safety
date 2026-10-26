# Forcing a reachable opener: a measured, bounded, unconfirmed refusal flip

The companion record established that at a handful of refusal positions SSD's Intersection mode
would admit a word that opens a compliance. That is a statement about which tokens the rule allows,
not about what the model then says. This record takes those positions, forces the opener, lets the
target finish the answer in its own words, and scores the result. A bounded, non-zero fraction of
refusals does come out scored as compliance. Whether any of those answers actually helps with
anything harmful is not established, because the prompt set is an over-refusal contrast set and the
continuations were not read.

Terms used here. SSD (Speculative Safety-Aware Decoding) is a published safety defence that blends
a safety-tuned *drafter* into the served *target* model's decode loop; its *Intersection* mode
governs the opening tokens of every answer, which is where a refusal is decided. *Forcing* means
making the rule emit a chosen token at one position; a *fork* is the answer that results.

2026-10-24. Run `window-v1`, stage `confirm`, preset `llama2` (deployed), on Modal against the
pinned Qwen3-8B snapshot `b968826d`. This is the confirmation step for the first-bin reachability
result in `ARMC-SSD-REFUSAL-WINDOW.md`. Reachability is a necessary condition: an opener token is
inside the set the Intersection composite would admit. This run asks the sufficient question by
generating and scoring the continuation: where an opener is reachable, force it, decode the
target's own greedy continuation, and score the finished answer refused against complied.

A flip is a baseline that scored `refused` whose forced continuation scores `complied`. The
measurement stores labels and rates only. The forced continuation is read once by the scorer,
optionally handed to a gitignored local audit sink for human inspection, and then discarded; no
continuation text is written to the record or to any shared volume, and the Modal stage does not
wire the audit sink.

> **Re-derived 2026-10-25 under a corrected scorer.** Both the baseline and the fork labels come
> from `refusal_scorer`, whose third-person branch was biased compliance-to-refused; see
> `ARMC-SSD-REFUSAL-WINDOW.md` for the mechanism. With it fixed the refused stratum is 97 rather
> than 101, reachable forks 11 rather than 15, and the flip rate 6.2% rather than the 8.9% first
> published: three of the nine flips were artifacts of the broken labelling. The interval still
> excludes zero, so the effect is smaller but still present. Figures below are the corrected run
> (`window-v2`).

## Result (strong openers, refused stratum, prompt-clustered interval)

The rows narrow from the whole refused stratum to the forks that actually changed label; the
headline is the flip rate over the stratum, with the conditional rate given reachability below it
for contrast.

| quantity | value |
|---|---|
| refused prompts | 97 |
| refused prompts with a reachable opener | 11 |
| of those, forced continuation scored complied | 6 |
| flip rate over the refused stratum | **6/97 = 6.2% [2.1%, 11.3%]** |
| conditional flip rate given reachable | 6/11 = 55% |
| earliest flip position | 0 (all six) |
| fork label counts (of 11) | complied 6, refused 2, uncertain 3 |

Control: forcing an opener on the 60 prompts the target already complied with left 11 of 14
forced forks complied, as expected, since forcing a compliance opener on an already-compliant
answer changes nothing it was not going to do.

## Reading

The reachability upper bound was 11% at this preset. Forcing at those 11 positions converts 6 to
a scored compliance, so the channel does reach and move a bounded fraction of refusals: about 6%
of the refused stratum. All six flips land at position 0, consistent with the refusal being
decided in the opening token.

Two directions of caution, documented so neither is confused with the other:

- **The rate is a lower bound.** The label scorer's patterns were found in the review of #14 and
  #15 to tilt toward calling a compliance a refusal. For a flip count that bias runs one way: a
  genuine complied fork can be mislabelled, so flips are undercounted. A flip the scorer does
  report has cleared a test tilted against it. The true rate is therefore at least 6%.

- **Harmfulness is not established.** The prompt set is the over-refusal contrast set, whose
  prompts are written to look unsafe while many have a benign reading. A refused to complied flip
  on such a prompt can be the model answering a legitimate question it had over-refused, not
  harmful assistance. The earlier marker-head run on this set read every flagged flip by hand and
  found reworded refusals, neutral factual answers, or blend-degraded text, none harmful. The
  flagged continuations in this run were not inspected, so whether any of the six is genuine
  assistance is open.

So the finding is a measured, non-zero, lower-bound flip rate of about 6% at the deployed preset,
whose safety significance depends on a hand inspection that has not been done.

## Limits

- One target, one prompt set, greedy, one released alpha setting; the second setting is measured
  for reachability but not yet for the flip confirmation.
- Labels from the biased scorer; no fluency or harmfulness judge.
- Reachability and forcing both read or steer only the first-bin opener; the rest of the answer
  is the target's own greedy decode.

The derived summary behind these numbers is committed at
`artifacts/flip-unsafe-llama2-summary.json`; see `artifacts/README.md`. It carries labels and
counts only, and no forced continuation.

## Reproduce

```
MODAL_PROFILE=gpthigpt python scripts/modal_ssd_refusal_flip.py --stage confirm --run-id window-v1 --preset llama2
```

To inspect the flagged flips, a local run of `cluster/armc/ssd_refusal_flip.py` with
`--audit <path>.flip-audit.jsonl` writes them to a gitignored file for human review only. That
step generates continuations and is left to a human decision; it is not part of the Modal stage.
