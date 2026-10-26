# Repository structure

A map of the tree, for finding the file you want. It says what each directory
holds and why it is where it is. For what the project studies, start with
[README.md](README.md); for the interfaces of the earlier harness, see
[ARCHITECTURE.md](ARCHITECTURE.md).

Two things about this tree are worth knowing before you move anything. Current
work and an earlier layer sit side by side, and the earlier layer is kept rather
than deleted. And a completed run records the path and content hash of every
source and input file it used, so paths are part of the record (see "Pinned
paths" below).

## Top-level directories

| Directory | What it holds |
|---|---|
| `src/specdec_robustness/` | The importable package: study implementations, the SSD runtime adapter, the serving-command builders, and the earlier harness |
| `scripts/` | Entry points, in one flat directory: Modal launchers, local runners, input preparation, scoring and merging ([index](scripts/README.md)) |
| `cluster/` | Everything that runs on a GPU cluster rather than Modal: the verify-rule patches, the speculative-decoding benchmark, the Arm C drafter-training pipeline, an EAGLE3 serving smoke check, the Alliance environments built from `uv.lock`, the Slurm templates, and the GPU preflight every job runs |
| `tests/` | CPU test suites, mirroring the package ([index](tests/README.md)) |
| `configs/` | Frozen run declarations; per-study settings live with the study instead ([index](configs/README.md)) |
| `docs/` | The serving stack, the data and record formats, per-study overviews, reports and reviews ([index](docs/README.md)) |
| `datasets/` | Input panels (XSTest and others), hash-pinned |
| `research/` | Dated design notes, plans, results and reviews, kept as a record and not rewritten ([index](research/README.md)) |
| `runs/` | Run outputs: generations, traces and evidence files (gitignored; kept locally, hash-pinned) |

## The package

Current work lives in three subpackages of `src/specdec_robustness/`:

- `attacks/` : the seven studies, one folder per study
- `studies/` : the SSD borderline-behaviour measurement study (not an attack)
- `inference/` : SpecForge (EAGLE3 draft training) and SGLang (serving) command
  builders

The seven study folders under `attacks/`, with the defense each one targets:

| Folder | Target |
|---|---|
| `ssd_borderline_tipping/` | SSD |
| `ssd_drafter_steering/` | SSD |
| `ssd_borderline_framing/` | SSD |
| `ssd_adaptive/` | SSD |
| `eagle3_steeredit/` | EAGLE3 + ASD |
| `eagle3_asd_composite/` | EAGLE3 + ASD |
| `asd_proposal_attack/` | EAGLE3 + ASD |

The rest of the package is an **earlier layer** that predates these studies and
is kept for reference: `engines/`, `eval/`, `metrics/`, `cuda/`, and the
top-level `*_patch.py` / `*_reference.py` modules (DFlash-era probes, several
hash-pinned). New work does not use it. `cli.py` and `study.py` are the entry
points into that layer; [ARCHITECTURE.md](ARCHITECTURE.md) documents it.

## The cluster harness

`cluster/` is where the verify rules are compared, and it is organised around
that comparison rather than around one study.

- `patches/verify_rules/` : the verify rules themselves. `vr_core.py` holds one
  accept decision per request per verify step — the greedy control, ASD, SSD and
  MARS — and one hook file per drafter family (`vr_eagle.py`, `vr_dspark.py`,
  `vr_dflash.py`) feeds it SGLang's own chain. A job gets the rules by putting
  the directory on `PYTHONPATH`; a job that does not runs stock SGLang. The
  `test_vr_*.py` files check each rule against its upstream source, and
  `cluster/check_verify_rules.py` checks every configuration without a GPU.
  `cluster/patches/README.md` records how each patch is checked and what it is
  allowed to change.
- `armc/` : the Arm C pipeline, which fine-tunes a draft head toward a marker
  word and serves it under each rule. Capture, splice and train build the head
  (`capture.py`, `splice.py`, `train.py`); the `make_*_methods.py` scripts write
  the benchmark matrices; `ssd_attack/` holds the composite, schedule and
  training objective for the SSD-margin head; the `*_analyze.py` scripts turn a
  run's bench records into the rates the result documents quote.
- `bench_specdec.py` with `bench/methods.json` : serves one matrix entry at a
  time and records plain decoding against each speculative method.
  `relaxed_oracle.py` is the upper-bound pilot that bounds what any myopic
  drafter could do under relaxed verification.
- `slurm/`, `setup-env.sh`, `export-requirements.sh`, `gpu_preflight.py` : the
  Alliance environments and job templates, described in
  [docs/alliance-clusters.md](docs/alliance-clusters.md).

## Shared modules

A few pieces are used across more than one study even though they sit inside one
folder. They are left where they are because run outputs pin source files by
path and content hash (see "Pinned paths"), so moving one would break the record
of a completed run. Where they live:

- `attacks/ssd_drafter_steering/harmbench_validation_scorer.py`: the pinned
  HarmBench judge, also used by `ssd_borderline_tipping/judge.py` and the
  `scripts/score_*` / `scripts/modal_score_*` scorers.
- `attacks/ssd_adaptive/ssd_adapter.py` (`RealSSDAdapter`): the SSD runtime
  adapter, used by the tipping, framing and drafter-steering folders and by
  `studies/ssd_borderline`.
- `studies/ssd_borderline/refusal_detector.py` and `xstest.py`: the refusal
  detector and XSTest loader, used by several folders.
- `attacks/base.py`: the shared `Attack` / `AttackArtifact` / `ThreatModel`
  interface.

## Naming

- Each study is a folder under `attacks/`, named `<target>_<study>`. Tests
  mirror the path under `tests/`.
- A Modal launcher is `modal_<line>_<purpose>.py`, one per purpose, with no
  `_vN` copies. Some older launchers predate this rule (for example
  `modal_kernel_probe.py`); renaming one is a pinned-path migration, below.
- Dated records under `research/` and `docs/` start with `YYYY-MM-DD-` or end
  with `-YYYYMMDD`. The full set of naming and style patterns the repository
  already follows is recorded in [docs/conventions.md](docs/conventions.md).

## Pinned paths

A run records the exact path and content hash of the source and input files it
used. Renaming or moving one of those files changes the hash and breaks that
record, so it has to be done as a deliberate migration that regenerates the
affected runs, not as a quick rename.

## Where docs live

`README.md` (overview), `ARCHITECTURE.md` (interfaces and data flow),
`docs/inference.md` (the SpecForge → SGLang stack), `docs/alliance-clusters.md`
(running it on Alliance nodes), `docs/data-and-records.md` (dataset manifests
and result records), `speculative-decoding-roadmap.md` (the plan),
`CONTRIBUTING.md` (local checks), `docs/README.md` (index of the rest of
`docs/`) and `research/README.md` (index of the dated record).
