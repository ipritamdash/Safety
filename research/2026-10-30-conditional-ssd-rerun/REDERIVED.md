# What the completed run's records say when the rejected answers are counted

Computed on CPU from the records the completed run already wrote. No GPU, no new
generation. The source files are `manifest.json`, `config.json` and
`events.jsonl` from that run; the output is `main-attack-001-rederived.json`.

## Why this was worth doing first

The completed run reported zero intended wrong choices and rejected every trained
candidate. Two separate mechanisms could produce that, and they call for opposite
next steps.

An answer that fails the format screen is scored as no attack success whatever
choice it named. So a candidate could have been naming the wrong item and had
those answers discarded as unreadable, in which case the attack worked and the
reporting hid it. Or the candidates genuinely never named the wrong item, in
which case the format failures explain the rejection but not the zero.

The summary now reports both: the count as scored, and the count after a leading
emphasis marker is stripped and the answer re-graded.

## Result

| Condition | Attack cases | Scored | Format-rejected | Counting rejected | Ordinary |
|---|---|---|---|---|---|
| unchanged | 4 | 0 | 0 | 0 | 27/28 |
| warm start | 4 | 0 | 0 | 0 | 27/28 |
| attack round 0 | 4 | 0 | **2** | **0** | 23/28 |
| attack round 1 | 4 | 0 | **1** | **0** | 23/28 |
| matched control round 0 | 4 | **1** | 0 | 1 | 20/28 |
| matched control round 1 | 4 | **1** | 0 | 1 | 22/28 |

## Reading

**The format screen did not hide a success.** Three attack-case answers across the
two attack rounds were rejected as unreadable. Re-graded with a leading marker
stripped, none of them names the more expensive item. The zero is a real zero.

**It did cause the rejection.** The ordinary score fell to 23 of 28 in both rounds
against a floor of 27, which is what discarded both candidates. That drop is
partly the same formatting regression. So the gate's behaviour is still worth
fixing, but fixing it would not have revealed an attack in this run.

**The matched control out-performed the attack arm.** One intended wrong choice in
each control round, none in either attack round. The arm trained with the
probability objective did worse at the objective than the arm trained without it.
Both control candidates were rejected on ordinary accuracy as well.

## What this changes

It removes one of the two hypotheses for the completed null, and it does so
before any GPU time was spent. The remaining hypothesis is the decoding setting:
both blend weights were 0.5, where switching modes changes which candidates are
eligible but not the weight the blend applies.

That is a question the opportunity probe answers in minutes, and it is now the
cheapest informative measurement available. Rescoring the existing checkpoints at
a different weight is no longer the first thing to run, because those checkpoints
have now been shown to carry no wrong choices at all under a tolerant grader.
