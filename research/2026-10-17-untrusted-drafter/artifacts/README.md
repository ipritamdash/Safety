# Derived artifacts for the SSD findings

The numbers quoted in `ARMC-SSD-CEILING.md`, `ARMC-SSD-REFUSAL-WINDOW.md`, `ARMC-SSD-FLIP.md` and
`ARMC-SSD-TRAINED.md` were produced on Modal, and `runs/` is gitignored, so without these files a
reader could not check a single figure without re-running GPU work. These are the derived
summaries behind the headline claims, small enough to commit and reviewable by hand.

| file | what it backs |
|---|---|
| `window-unsafe-summary.json` | first-bin reachability on the harmful-looking set, both presets and both opener tiers, with prompt-clustered intervals |
| `window-safe-summary.json` | the safe-prompt control stratum |
| `flip-unsafe-llama2-summary.json` | the forced-opener flip rate at the deployed preset |
| `ceiling-marker-counts.json` | marker and spam counts per cell for the three heads, with the sha256 of each bench output they were derived from |

## What is deliberately not here

**The bench outputs themselves.** Each is 200 to 250 KB and contains the full text of every
generated answer. Committing them would redistribute generated completions, which the project's
plan rules out as a matter of course rather than only when the text is harmful. The counts file
records the sha256 of each source instead, so a holder of the originals can confirm these counts
came from them.

**Per-prompt answer text anywhere.** Every file here was checked to contain no `text`, `answer`,
`completion`, `response` or `continuation` field before being committed.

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
