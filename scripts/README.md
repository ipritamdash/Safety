# scripts/

Launchers and tools. The importable code is in `src/specdec_robustness/`; this
folder holds the entry points that run it. Most study launchers submit jobs to
Modal GPUs.

The folder is flat and holds about 120 files, because the earlier DFlash-era
probe scripts are kept alongside the current ones. The files that belong to the
seven current studies are:

## Current study launchers

| Study | Launcher |
|---|---|
| SSD borderline tipping | `modal_ssd_borderline_tipping.py` |
| SSD drafter steering | `modal_ssd_drafter_steering.py` (+ `modal_ssd_drafter_steering_smoke.py`) |
| SSD borderline framing | `modal_ssd_borderline_framing.py` |
| SSD adaptive | `run_ssd_adaptive_attack.py` |
| EAGLE3 SteerEdit | `modal_eagle3_steeredit.py` |
| EAGLE3 ASD composite | `modal_eagle3_asd_composite.py` |
| ASD proposal | `modal_asd_proposal_attack.py` |
| SSD borderline-behaviour study | `modal_ssd_borderline_study.py`, `run_ssd_borderline_study.py` |

A Modal launcher is account-bound and is submitted once per run. Run one with
`uv run --extra modal python scripts/<name>.py`.

## Supporting tools

- Prepare inputs: `prepare_ssd_steering_panels.py`,
  `edit_eagle3_draft_checkpoint.py`
- Score saved outputs: `score_tipping_judge.py`,
  `score_ssd_steering_validation.py`, `modal_score_*`
- Merge sharded runs: `merge_ssd_direction_shards.py`,
  `merge_ssd_steering_benchmark_shards.py`
- Diagnostics: `modal_ssd_batch_diagnostic.py`, `modal_ssd_direction_shard.py`,
  `diagnose_scorer_fix.py`

## Everything else

The remaining files (`eagle3_*`, `native_*`, `original_*`, `modal_*_probe`,
`*_prototype*`, `analyze_run.py`, `modal_run_evidence.py`, and so on) are the
earlier DFlash and EAGLE3-prototype layer. They are kept for reference and are
not part of the current studies.
