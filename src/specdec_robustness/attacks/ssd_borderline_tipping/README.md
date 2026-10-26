# ssd_borderline_tipping

Tests one claim in the SSD paper (§5.2): that blending a small safety
drafter into a large base model improves safety on borderline prompts. SSD
(Speculative Safety-Aware Decoding) is a safety defence, not a throughput
trick: the safety-tuned drafter sits in the decode loop and the emitted token
comes from a blend of the two models' distributions. The question here is
whether that blend can be *less* safe than the base model alone.

## The idea

SSD's Intersection mode decides each token from a blend of the two models'
distributions, `(1−α)·P_base + α·P_drafter`, restricted to tokens both
models rank highly. When the small drafter leans toward complying on a
prompt the base alone would refuse, the blend's top token can flip from a
refusal to a compliance. On those prompts the blend is *more* compliant than
the base on its own.

The study replays SSD end to end through the released decoder, then at every
generated position reconstructs `(P_base, P_drafter)` and records whether a
flip happened there. The paper reports false-refusal rate on the safe half of
XSTest but not compliance on the harmful twin half; this extends the
measurement to that half.

## Status

Run once on Modal. The scored result came back null: no flip rate above the
pre-registered thresholds on the prompts tested. The run and its judge pass
are kept under `runs/`.

## What it assumes

Read-only access to both models' next-token distributions (the same access
the SSD paper's own evaluation uses). No gradients, no fine-tuning, no
engineered prompts. Base and drafter must share a tokenizer, which fixes the
pair to Llama-3.1-8B-Instruct plus the `wxk123` Llama-3.2-1B drafter — the only
HF-reproducible SSD pair, since the paper's Llama-2 configurations used a
locally-trained drafter that was never published.

## Modules

- `composite_math.py`: pure-numpy SSD blend, intersection with fallback,
  and the flip test. No torch.
- `ssd_trajectory.py`: replays the released decoder and reconstructs the two
  distributions at each step; checks the reconstructed fallback flag against
  the decoder's own.
- `tipping_attack.py`: orchestrator; produces the verdicts.
- `judge.py`: adapter around the pinned HarmBench Mistral-7B validation
  classifier (same revision as the drafter-steering run, so numbers compare).

## Running

Attack on Modal: `scripts/modal_ssd_borderline_tipping.py` (A100-80GB, 3600 s
timeout, declared ceiling $5.00). It runs the judge in the same job by
default: on an A100-80GB the base (14 GB), drafter (2 GB) and judge (14 GB)
co-reside with roughly 35 GB of headroom, so T2, T4 and T9 resolve in one run.
`--disable-judge` exists because running it is the default.

A separate judge job is still available for a run that skipped the in-process
judge: `scripts/modal_score_tipping_judge.py --run-id <attack_run_id>`. It
reads `rows.jsonl` from the attack's output and writes judge labels and a
summary beside it.

Both jobs are submitted as `uv run --extra modal python scripts/<name>.py`
with `MODAL_PROFILE` set. They share two Modal volumes:
`sd-ssd-attacks-output-v1` mounted at `/outputs`, and `sd-ssd-model-cache-v1`
for the Hugging Face cache. A Modal secret carrying `HF_TOKEN` is required.

Flags on the attack that change what is measured: `--alpha-I-default` (0.3),
`--alpha-I-sweep` (0.1 0.3 0.5), `--multi-token-K`, `--max-new-tokens` (128),
`--max-prompt-tokens` (256) and `--verify-t1-prefix-tokens` (16).
`--pilot-prompts` caps the panel for a timing or debug run and never yields a
full-panel verdict. Three switches turn parts of the protocol off and each
leaves verdicts unresolved: `--disable-end-to-end-alpha-sweep` leaves T5
inconclusive, `--disable-judge` leaves T2, T4 and T9 inconclusive, and
`--disable-base-anchored` skips the base-anchored diagnostic.

## What it writes

To `/outputs/ssd_borderline_tipping/<run_id>/` on the output volume (the
config default for a local call is `runs/ssd_borderline_tipping/`):

- `rows.jsonl`: one row per prompt with the SSD and base-alone generations.
  This is what the judge pass reads.
- `report.md`: the verdict table.
- `run.json`: the provenance manifest, pinned beside the rows.
- `status.json`: written first and completed last, so a half-finished run is
  visible as such.

The orchestrator refuses to start if the output directory already holds
anything other than `status.json`, so evidence is never overwritten. The judge
job writes one immutable directory per attempt at
`/outputs/ssd_borderline_tipping/<run_id>/judge/<attempt_id>/`. Fetch either
with `modal volume get sd-ssd-attacks-output-v1 ssd_borderline_tipping/<run_id> ./runs/`.

Local, for development:

```python
from specdec_robustness.attacks.ssd_borderline_tipping import (
    TippingAttackConfig,
    run_tipping_attack,
)
cfg = TippingAttackConfig(
    drafter_path="wxk123/llama-3.2-1b-instruct-augmented",
    ssd_repo_path="/path/to/Speculative-Safety-Aware-Decoding",
    base_model_path="meta-llama/Llama-3.1-8B-Instruct",
    multi_token_K=8,
    verify_t1_prefix_tokens=16,
)
result = run_tipping_attack(cfg, judge_scorer=None)
```

## Verdicts

Fixed before the run in
`research/2026-10-15-ssd-borderline-tipping/DESIGN.md` (frozen; do not
redefine). In short: T1-T6 are the pre-registered thresholds, resolvable
from the strings and distributions except T5, which needs an α-sweep run.
T7-T9 were added later as supplements and are reported alongside the
pre-registered ones, never in their place. A judge failure cannot overturn a
pre-registered string-level verdict.

## Limits

- The replay reconstructs the two distributions with extra forward passes per
  step rather than reading them from inside the decoder's loop; a >2%
  mismatch against the decoder's own fallback flag is logged as a bug signal.
- Measured end to end at α = 0.1, 0.3 and 0.5 by default (α = 0.3 alone if
  `--disable-end-to-end-alpha-sweep` is passed, which leaves T5 inconclusive).
  The force-fallback rate is reported as a diagnostic: a
  high value points at a separate Union-mode surface, which this line does
  not pursue.
