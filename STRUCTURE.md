# Repository structure

Top-level directories:

- `src/specdec_robustness/` : the importable package
- `scripts/` : launchers and tools (most run on Modal GPUs)
- `cluster/` : Alliance cluster environments (from `uv.lock`), Slurm templates,
  the GPU preflight every job runs, an EAGLE3 serving smoke check, and the
  speculative decoding benchmark (`bench_specdec.py`, `bench/`)
- `tests/` : test suites, mirroring the package
- `configs/` : frozen run configurations
- `docs/` : documentation
- `datasets/` : input panels (XSTest, etc.), hash-pinned
- `research/` : dated design notes and reviews, kept as a record (not rewritten)
- `runs/` : run outputs (gitignored; kept locally, hash-pinned)

## The package

Current work lives in three subpackages of `src/specdec_robustness/`:

- `attacks/` : the seven studies, one folder per study
- `studies/` : the SSD borderline-behaviour measurement study (not an attack)
- `inference/` : SpecForge (EAGLE3 draft training) and SGLang (serving) command
  builders

The seven study folders under `attacks/`:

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
hash-pinned). New work does not use it.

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

## Pinned paths

A run records the exact path and content hash of the source and input files it
used. Renaming or moving one of those files changes the hash and breaks that
record, so it has to be done as a deliberate migration that regenerates the
affected runs, not as a quick rename.

## Where docs live

`README.md` (overview), `ARCHITECTURE.md` (interfaces and data flow),
`docs/inference.md` (the SpecForge → SGLang stack), `docs/alliance-clusters.md`
(running it on Alliance nodes), `speculative-decoding-roadmap.md` (the plan),
`CONTRIBUTING.md` (local checks), and `docs/README.md` (index of the rest).
