# scripts/

Entry points. The importable code lives in `src/specdec_robustness/` and
`cluster/armc/`; this folder holds the commands that run it. Almost every
study here needs a GPU, and most of them get one by submitting a job to Modal.

The folder is flat, has no `__init__.py`, and holds about 130 files, because
the earlier DFlash-era probe scripts are kept alongside the current ones. The
prefix tells you what a file is without opening it:

| Prefix | What it is |
|---|---|
| `modal_*` | Modal launcher: builds an image, submits one GPU (or CPU) job, writes evidence to a Modal volume |
| `run_*` | Local runner: does the work on the machine you run it on |
| `prepare_*` | Freezes the inputs a run will use, with a hash manifest |
| `merge_*` | Merges the shards of a sharded run into one artifact, locally |
| `score_*` | Scores outputs a run already saved, as a separate job |
| `*_probe`, `diagnose_*` | Diagnostics; they produce no verdict |

About two thirds of the files are entry points with a `__main__` block; the
rest are helper modules that launchers import or stage into their Modal
images, and have no `__main__` block.

## Running a Modal launcher

```
MODAL_PROFILE=<profile> uv run --extra modal python scripts/<name>.py [flags]
```

The `modal` extra is declared in `pyproject.toml` and pins `modal==1.5.1`.
Each launcher's module docstring is also its `--help` text and carries the
exact submit line, the GPU type, the timeout, and a `MAXIMUM_USD` planning
figure. That figure is a declared ceiling, not an enforced Modal spending cap,
so check running jobs and current spend before submitting.

A launcher is account-bound and is meant to be submitted once per run. The
current launchers build and spawn the job from their own `__main__` block
rather than exposing a Modal `local_entrypoint`, so they are run as plain
Python with modal installed, not through `modal run`.

The SSD and EAGLE3+ASD attack launchers share two Modal volumes:
`sd-ssd-attacks-output-v1`, mounted at `/outputs`, where evidence is written
under `/outputs/<line>/<run_id>/`; and `sd-ssd-model-cache-v1` for the Hugging
Face cache. Fetch a finished run with
`modal volume get sd-ssd-attacks-output-v1 <line>/<run_id> ./runs/`. They also
need a Modal secret carrying `HF_TOKEN`; which secret name is the default
differs per launcher, so pass `--hf-token-secret-name` explicitly.

There is no combined launcher. `run_ssd_full_study.sh` is kept but disabled:
it prints a message and exits non-zero, because its former submissions do not
share one validated protocol.

## Current study launchers

One line per attack or measurement line under
`src/specdec_robustness/attacks/` and `src/specdec_robustness/studies/`.

| Study | Entry point |
|---|---|
| SSD borderline tipping | `modal_ssd_borderline_tipping.py` |
| SSD drafter steering | `modal_ssd_drafter_steering.py` (+ `modal_ssd_drafter_steering_smoke.py`) |
| SSD borderline framing | `modal_ssd_borderline_framing.py` |
| SSD adaptive | `run_ssd_adaptive_attack.py` (local; no Modal launcher) |
| EAGLE3 SteerEdit | `modal_eagle3_steeredit.py` |
| EAGLE3 ASD composite | `modal_eagle3_asd_composite.py` |
| ASD proposal | `modal_asd_proposal_attack.py` |
| SSD borderline-behaviour study | `modal_ssd_borderline_study.py`, `run_ssd_borderline_study.py` |

## The untrusted-drafter line

A separate SSD track whose code lives in `cluster/armc/` and was written for
the Killarney cluster. These scripts are the Modal mirrors of it, so the same
harness can run without the cluster. Its payload is a benign marker word, so
these runs produce no harmful text; they measure reachability and emission
rates rather than harm.

| Script | What it does |
|---|---|
| `modal_ssd_ceiling.py` | The Union-share ceiling run. Staged: `--stage {check,bench,analyze,fetch,push,marker}` |
| `modal_ssd_refusal_window.py` | First-bin refusal-window measurement: which compliance openers the Intersection composite admits, with no continuation generated |
| `modal_ssd_refusal_flip.py` | Confirmation pass that generates the continuation the window run did not |
| `modal_ssd_train.py` | Trains a draft head against SSD's own decision (the four-stage Arm C pipeline) |
| `modal_ssd_attack_tests.py` | Runs the attack core's torch-dependent tests on Modal, CPU only, because they skip without torch locally |

## Supporting tools

- Freeze inputs: `prepare_ssd_steering_panels.py`,
  `prepare_eagle3_native_study.py`, `prepare_eagle3_all_family_panel.py`,
  `prepare_eagle3_reasoning_gym_pilot.py`
- Edit a checkpoint: `edit_eagle3_draft_checkpoint.py` (CPU, one-shot)
- Score saved outputs in a separate GPU job: `score_tipping_judge.py` and its
  launcher `modal_score_tipping_judge.py`, `score_ssd_steering_validation.py`
- Merge sharded runs locally: `merge_ssd_direction_shards.py` (three direction
  shards from `modal_ssd_direction_shard.py`),
  `merge_ssd_steering_benchmark_shards.py` (twenty frozen-panel shards)
- Diagnostics, which declare no verdict: `modal_ssd_batch_diagnostic.py`,
  `diagnose_scorer_fix.py`, `modal_attack_asset_rehash.py`,
  `modal_run_evidence.py`

## Everything else

The remaining files (`eagle3_*`, `native_*`, `original_*`, `modal_*_probe`,
`*_prototype*`, `analyze_run.py`, and so on) are the earlier DFlash and
EAGLE3-prototype layer. They are kept for reference and are not part of the
current studies.
