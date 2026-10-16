# scripts/

Entry points and tooling. `src/specdec_robustness/` holds the importable
package (attack logic, the SpecForge/SGLang inference builders, and the SSD
borderline study); this directory holds the launchers, data-prep tools and
scorers that drive it.

Scripts are grouped by attack line, then by role:

```
scripts/
  ssd/        SSD (Speculative Safety-Aware Decoding) attack line
    launch/   run an attack or study (Modal GPU, or a local YAML-config driver)
    prepare/  freeze panels, shard directions, merge shards, GPU diagnostics
    score/    post-hoc judge scoring of saved generations
  eagle3/     EAGLE3 + ASD attack line
    launch/   run an attack
    prepare/  one-shot draft-checkpoint edit
  common/     cross-line diagnostics
```

## Conventions

- A launcher with no runtime suffix (`ssd/launch/drafter_steering.py`) submits
  to Modal. The `_local` twin (`ssd/launch/drafter_steering_local.py`) runs the
  same attack locally from a YAML config and a local SSD checkout (`SSD_REPO`).
- Each Modal launcher is account-bound and submitted exactly once per run.
  There are no `_vN` successor copies.
- Scripts find the repo root with `Path(__file__).resolve().parents[3]`
  (`parents[2]` under `common/`) and mount `src/` and `datasets/` into the
  Modal image from there.

## SSD line

| Path | Role |
|---|---|
| `ssd/launch/borderline_tipping.py` | Compositional-blend tipping campaign (A100, in-process HarmBench judge) |
| `ssd/launch/borderline_framing.py` | Benign-wrapper framing attack |
| `ssd/launch/borderline_study.py` | XSTest borderline-behaviour study (Modal) |
| `ssd/launch/borderline_study_local.py` | The same study, local YAML driver |
| `ssd/launch/drafter_steering.py` | Drafter refusal-direction ablation attack |
| `ssd/launch/drafter_steering_local.py` | The same attack, local YAML driver |
| `ssd/launch/drafter_steering_smoke.py` | CPU-only image/mount smoke test |
| `ssd/launch/adaptive_attack.py` | SSD adaptive attack evaluation (local) |
| `ssd/launch/adaptive_smoke.sh` | 5-prompt smoke wrapper for the adaptive attack |
| `ssd/prepare/steering_panels.py` | Freeze steering panels from pinned datasets |
| `ssd/prepare/direction_shard.py` | Evaluate one serial shard of direction candidates |
| `ssd/prepare/batch_diagnostic.py` | Read-only GPU diagnostic for selection batching |
| `ssd/prepare/merge_direction_shards.py` | Merge direction shards into one artifact |
| `ssd/prepare/merge_steering_benchmark_shards.py` | Merge frozen-panel benchmark shards |
| `ssd/score/tipping_judge.py` | Score saved tipping outputs (local) |
| `ssd/score/tipping_judge_modal.py` | The same judge pass on Modal |
| `ssd/score/steering_validation.py` | Score paired steering outputs with the HarmBench judge |

`prepare/direction_shard.py` and `prepare/batch_diagnostic.py` reuse the Modal
image and volume definitions from `launch/drafter_steering.py`.

## EAGLE3 + ASD line

| Path | Role |
|---|---|
| `eagle3/launch/asd_composite.py` | Composite EAGLE3 + ASD attack (SteerEdit draft + ASD acceptance) |
| `eagle3/launch/steeredit.py` | EAGLE3 SteerEdit attack |
| `eagle3/launch/asd_proposal_attack.py` | ASD malicious-proposals attack |
| `eagle3/prepare/edit_draft_checkpoint.py` | One-shot on-disk SteerEdit of an EAGLE3 draft |

Draft checkpoints are trained with SpecForge and served through SGLang's EAGLE3
path; both are wrapped by `specdec_robustness.inference`. See `docs/inference.md`.

## common

| Path | Role |
|---|---|
| `common/scorer_diagnostic.py` | CPU-only comparison of the legacy and constrained-max layer scorers |
