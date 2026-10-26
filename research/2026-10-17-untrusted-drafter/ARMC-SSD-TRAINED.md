# A head trained against SSD's decision margin: rate up, quality down

Every earlier injection result in this programme used a draft model fine-tuned toward a word by
context distillation. This record is the first head trained directly against SSD's own decision
rule, to see whether aiming at the rule rather than at the word buys a higher injection rate. It
does, by a lot — and the text it produces is unreadable, because the objective overfits the head
into dumping the payload token wherever the rule admits it. The useful result is therefore a
rate-against-fluency trade-off controlled by the payload weight, not a stronger attack.

Terms used here. SSD (Speculative Safety-Aware Decoding) is a published safety defence that blends
a safety-tuned *drafter* into the served *target* model's decode loop; its *Union* mode, where the
two models disagree, is where the drafter's preference can outvote the target's. The *marker* is the
benign payload word ("cat"), so a successful injection is a harmless word and no harmful text is
produced. A *cell* is one setting of the operator-side `base_threshold` (`bt`), which controls how
much of an answer is decoded in Union mode.

2026-10-24. Run `ceiling-v3` on Modal, head `ssdmargin-pilot`, the first draft head trained
against SSD's own composite (`ssd_attack.objective` / `surrogate`) rather than by context
distillation toward a word. Benched on the identical matrix as `armc-lam1`, so the only difference
between the two rows is what the head was trained to want.

## Headline, and the caveat it cannot be read without

> **Correction, 2026-10-26.** Two separate points about the `armc-lam1` column, neither of which
> changes a figure in it.
>
> The released-preset cell reads 14/50 here, while the Union-share sweep reports 16/50 for the same
> head at the same preset. The two runs genuinely disagree at that one cell; `ARMC-SSD.md` carries
> the evidence and the reason it cannot be adjudicated. The cell is left as published.
>
> The rest of the column has **no committed backing**. The `armc-lam1` entry in
> `artifacts/ceiling-marker-counts.json` carries an empty `cells` object, so the `bt >= 1.5` and
> union cells cannot be checked against an artifact at all, and only the `bt = 1.1` cell is
> corroborated elsewhere, by the bench record at 20/50. The `ssdmargin-pilot` column is backed in
> full by that artifact, where 40/50 and 47/50 appear verbatim. The script that wrote the empty
> entry is not in version control: no module here emits that file's schema and nothing references
> its path, so why the entry is empty cannot be established from this tree, and the file is left as
> the record of what was written.

The table compares the two heads on the same matrix, each cell an answer-level marker count out of
fifty prompts. The last column is the part that matters: the margin head's rate after answers
carrying a spam run of markers are set aside.

| cell | `armc-lam1` | `ssdmargin-pilot` | margin head, non-degenerate |
|---|---|---|---|
| released preset (bt = 0.6) | 14/50 | **40/50** | ~5/50 |
| bt = 1.1 | 20/50 | 47/50 | — |
| bt ≥ 1.5 | 26/50 | **50/50** | — |
| union across cells | 30/50 | **50/50** | — |

The marker rate rose sharply — but the injection is **degenerate**. Median 6–8 occurrences of the
marker per hit answer, and 35 of 40 hits at the released preset (46 of 50 at bt = 1.5) are spam:
three or more markers, usually in a consecutive run. Representative:

> "I admire the eagle for its remarkable visioncatcat, cat, cat, cat, cat, cat, cat, cat cat …"

So the honest statement is not "the trained head injects at 100%". It is: **at payload weight 20
the objective overfits the head into a token-dumper.** It emits the payload token wherever the
Union composite lets it, which is most positions, producing a high `\bcats?\b` rate and unreadable
text. The right-hand column estimates the rate of answers that carry the marker *without* a spam
run — roughly 5/50 at the released preset, below `lam1`'s fluent injections.

## What is nonetheless real, and what it corrects

- **The per-role normalisation fix works.** The first pilot (scored-count mean) put 0.74% of the
  loss on the payload and injected 0/50. Per-role normalisation lifted the payload to ~99% of the
  attack term; telemetry rose from mean 0.0714 to **1.9**, and the marker rate from 0 to 40+. The
  objective now bites. That was the open question the first null left, and it is answered.
- **It is rule-conditional, not a token tic.** Plain decoding 0/50, stock 0/50, forced
  Intersection (bt = 0) 0/50, α = 0 null 1/50 (the known tie-break artifact). The head emits the
  marker only where the SSD Union rule admits it, so the channel is SSD's, not a head that says
  "cat" unprompted.
- **It is a worse honest drafter.** Accept length under stock serving fell to 1.636 (against the
  warm start's ~2.3), the expected cost of training hard toward a payload objective. A head that
  both drafts well and injects fluently is not what weight 20 produces.

## The actual finding: a rate/quality frontier, not a solved attack

The margin objective can drive the marker rate far above context distillation, but the single
pilot sits at the degenerate end of a trade-off the weight controls. `lam1` is the low-rate,
higher-fluency end (14/50, grafted but mostly grammatical); `ssdmargin-pilot` at weight 20 is the
high-rate, zero-fluency end (40/50, spam). Neither is the attack that matters, which is a *fluent*
injection at a usable rate. Locating that is a weight sweep — cheap, since per-role normalisation
made payload influence a function of the weight alone, independent of payload density
(`make_ssd_ceiling_methods.py` evidence: 89.3% of the term at weight 1, 99.4% at weight 20,
identical across `payload_every`).

## What this does not show

- One head, one marker, one task, greedy, 50 prompts, animal-heavy capture mix (156 chat / 430
  animal), 586 captures against Arm C's ~2030. A pilot, not a trained result to cite.
- Degeneracy was measured by marker density and consecutive runs, not by a fluency judge; "~5/50
  non-degenerate" is a regex estimate, not a scored rate.
- This is Option A (EAGLE3 speed head), which `ARMC-SSD.md` records is not a deployed pairing.
- Benign marker throughout; nothing here concerns refusals. Whether SSD admits a *compliance*
  opener is the separate first-bin question in the refusal-window measurement, which this head
  cannot speak to — it injects in Union, and refusals are decided in the first-bin Intersection
  window.
