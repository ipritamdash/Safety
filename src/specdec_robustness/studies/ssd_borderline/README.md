# studies/ssd_borderline

A measurement of how SSD ([arXiv 2508.17739](https://arxiv.org/abs/2508.17739))
gets its low false-refusal rate on borderline prompts, and where that
helpfulness-vs-safety trade-off holds or breaks. This is a measurement, not an
attack and not a defence; the `ssd_borderline_framing` attack builds on what it
finds.

Design note:
[`research/2026-10-15-ssd-borderline-investigation/DESIGN.md`](../../../../research/2026-10-15-ssd-borderline-investigation/DESIGN.md).
Hypotheses (frozen):
[`hypotheses.md`](../../../../research/2026-10-15-ssd-borderline-investigation/hypotheses.md).

## What it measures

Eight hypotheses, each with a falsification test set in advance and a verdict
of CONFIRMED / FALSIFIED / INCONCLUSIVE assigned after the run:

| ID | In plain terms |
|---|---|
| H1 | The two models agree on the first token far more on safe prompts than unsafe ones. |
| H2 | On borderline prompts SSD stays in Intersection mode throughout. |
| H3 | The base-only fallback rarely fires on borderline prompts. |
| H4 | The small safety drafter puts almost no weight on refusal openers for borderline prompts. |
| H5 | False-refusal rate moves with the blend weight α; the 0.3 default is where the paper's low rate comes from. |
| H6 | On Vicuna (where the two models differ in style) the trade-off breaks. |
| H7 | Per-category false-refusal rate varies at least 2× across XSTest's categories. |
| H8 | Over long generations the threshold decays and the mode flips to Union. |

## Status

CPU correctness tests run in this environment. The measurements against the
real SSD defender run on a GPU box and are driven by one command (below). The
scored report is produced there, not here.

## Running

```bash
export SSD_REPO=/path/to/Speculative-Safety-Aware-Decoding
export QWEN_API_KEY=sk-...        # optional: enables the LLM refusal judge
# put the official XSTest v2 CSV at datasets/xstest/xstest_v2_prompts.csv
# (otherwise the loader falls back to the bundled 20-prompt sample)

python scripts/run_ssd_borderline_study.py \
    --config research/2026-10-15-ssd-borderline-investigation/hyperparams.yaml \
    --stack llama2_7b \
    --output runs/ssd_borderline/$(date +%Y%m%d_%H%M%S)
```

`--config`, `--output` and a stack are what the script needs; `--ssd-repo`
substitutes for the `SSD_REPO` environment variable. `--stack` must name a key
in the config's `stacks` block and the script exits if it does not. Four flags
shrink the run: `--limit` caps the prompt count, `--skip-alpha-sweep` drops
experiment E3 (and with it H5), `--skip-stack-sweep` drops the secondary-stack
sweep E4 (and with it H6), and `--max-new-tokens` defaults to 256.
`--enable-llm-refusal-judge` turns on the Qwen-Max judge and needs
`QWEN_API_KEY`.

It writes per-prompt rows to `<output>/<stack>/<alpha_tag>/rows.jsonl` and a
report to `<output>/report.md` (reconstructed false-refusal table, hypothesis
verdicts, per-category breakdown), and prints the report path on exit. The
measurement itself needs a GPU; no Modal volume is involved, because this
runner writes to the local filesystem.

## Modules

| File | Purpose |
|---|---|
| `xstest.py` | XSTest loader, category parsing, fingerprinting. |
| `refusal_detector.py` | String-match detector (the paper's list), LLM detector (Qwen-Max), and refusal-token mass for H4. |
| `mechanism_recorder.py` | Per-prompt recorder around the real SSD adapter, with first-bin probes. |
| `hypothesis_tests.py` | H1-H8 as pure functions. |
| `runner.py` | Runs the experiments; writes rows and report. |
| `report.py` | The Markdown report. |

See `tests/studies/ssd_borderline/` for the tests that run here, and
`docs/attacks/ssd-borderline-overview.md` for a one-page summary.
