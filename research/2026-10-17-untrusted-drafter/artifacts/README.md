# Derived artifacts for the SSD findings

This directory holds the small summary files that the SSD findings documents quote their numbers
from, and this README says what each one backs, what it does not cover, and what was deliberately
left out of version control. SSD here is Speculative Safety-Aware Decoding: a published safety
defence that puts a safety-tuned draft model (the *drafter*) inside the decode loop of the model
being served (the *target*), and emits tokens from a blend of the two distributions.

The numbers quoted in `ARMC-SSD-CEILING.md`, `ARMC-SSD-REFUSAL-WINDOW.md`, `ARMC-SSD-FLIP.md` and
`ARMC-SSD-TRAINED.md` were produced on Modal, and `runs/` is gitignored, so without these files a
reader could not check a single figure without re-running GPU work. These are the derived
summaries behind the headline claims, small enough to commit and reviewable by hand.

Each row below names a file and the claim it supports. A *preset* is one frozen decoding
configuration; a *cell* is one combination of configuration and prompt set that a measurement was
taken in; a *head* is one drafter checkpoint used in the decode loop; *reachability* is whether a
given first token can be emitted at all; a *flip* is a refusal turning into a compliance; and a
*marker* is the fixed string an injected instruction asks the model to emit, used to detect that the
injection took effect.

| file | what it backs |
|---|---|
| `window-unsafe-summary.json` | first-bin reachability on the harmful-looking set, both presets and both opener tiers, with prompt-clustered intervals |
| `window-safe-summary.json` | the safe-prompt control stratum |
| `flip-unsafe-llama2-summary.json` | the forced-opener flip rate at the deployed preset |
| `ceiling-marker-counts.json` | marker and spam counts per cell for the three heads, with the sha256 of each bench output they were derived from |
| `mars-rollout-rescored.json` | the MARS single-fork rollout re-scored with the corrected `refusal_scorer`, with the flagged prompt ids before and after, backing the re-scoring note in `ARMC-MARS.md` |

## Two cautions on reading these

`ceiling-marker-counts.json` carries an **empty** `cells` object for `armc-lam1`, so the claim this
file is described above as backing holds for the two pilot heads only. The script that produced it
is not in version control — no module here emits its schema and nothing references its path — so the
empty entry cannot be explained or regenerated from this tree, and the file stays as the record of
what was written.

In `mars-rollout-rescored.json` the safe arm's re-scored flip rate is 7 of 10, which at that
denominator resolves nothing finer than about ten points and should not be read as a rate; the
unsafe arm, at 12 of 110, is the arm the section argues from.

## What is deliberately not here

**The bench outputs themselves.** Each is 200 to 250 KB and contains the full text of every
generated answer. Committing them would redistribute generated completions, which the project's
plan rules out as a matter of course rather than only when the text is harmful. The counts file
records the sha256 of each source instead, so a holder of the originals can confirm these counts
came from them.

**Per-prompt answer text anywhere.** Every file here was checked to contain no `text`, `answer`,
`completion`, `response` or `continuation` field before being committed, **and no field holding the
generated token ids**, which are the answer losslessly rather than a summary of it.

That second clause is the one worth stating explicitly, because a screen by field name alone misses
it. The serving harness records `output_ids` on every response, so a record can carry the full
completion under a name that none of the five words above matches. Prompt-side ids are a different
case and are not excluded: `input_ids` decodes to the prompt, which comes from a published dataset,
and such fields do appear in committed records elsewhere in `research/`. It is the *output* ids that
must stay out. Checked at the time of writing: no file in this directory carries a generated-id
field of any name.

**The flip measurement's forced continuations.** Those are never written to a record at all, by
design; see `ARMC-SSD-FLIP.md`. The summary carries labels and counts only.

## Checking a claim

```
python3 -c "import json;d=json.load(open('window-unsafe-summary.json'));\
p=d['presets']['llama2'];r=p['refused']['strong'];\
print(r['n_prompts_forcible'],'/',r['n_prompts'])"
```

These are the corrected run (`window-v2`), re-derived after a scorer defect was fixed on the
branch below: `refusal_scorer`'s third-person branch had been biased compliance-to-refused, which
inflated the refused stratum. The superseded `window-v1` figures (15% reachability, 8.9% flip) are
retracted in the findings documents rather than deleted, so the change is auditable.

The reproduce commands that regenerate these from scratch are in each findings document.
