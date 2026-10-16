# Repository structure

Top-level directories:

- `src/sleight/` : the importable package
- `scripts/` : entry points, grouped by attack line and role
- `tests/` : pytest suites, mirroring the package layout
- `configs/` : frozen configuration files
- `docs/` : documentation
- `datasets/` : input panels (XSTest, etc.), hash-pinned
- `research/` : dated lab-notebook archive (historical record; not rewritten)
- `runs/` : run evidence (kept locally, hash-pinned)

Package layout under `src/sleight/`:

- `attacks/` : attack logic, one subpackage per line
- `inference/` : SpecForge (EAGLE3 draft training) and SGLang (serving) builders
- `studies/` : instrumented behaviour studies (not attacks)
- `config.py` : run configuration and model-reference parsing

Attack lines under `attacks/`:

- `ssd_borderline_tipping/` : composite-blend tipping on SSD
- `ssd_drafter_steering/` : refusal-direction ablation on the SSD drafter
- `ssd_adaptive/`, `ssd_borderline_framing/` : further SSD attacks
- `asd_proposal_attack/` : ASD malicious-proposals attack
- `eagle3_asd_composite/`, `eagle3_steeredit/` : EAGLE3 + ASD attacks

Shared modules (infra used across attack lines):

A few modules are shared infrastructure even though they physically live inside
one line's package. They are kept in place because the run protocols pin source
files by path + content hash (see "Pinned paths" below), so moving them would
break the provenance of completed runs. Read this map before assuming a module
belongs only to its folder:

- `attacks/ssd_drafter_steering/harmbench_validation_scorer.py` : the pinned
  HarmBench judge. Imported by `ssd_borderline_tipping.judge` and the
  `scripts/ssd/score/` scorers.
- `attacks/ssd_adaptive/ssd_adapter.py` : the real SSD runtime adapter.
  Imported by the tipping, framing and drafter-steering lines and the study.
- `studies/ssd_borderline/{refusal_detector,xstest}.py` : refusal detector and
  the XSTest panel loader. Imported by several attack lines.
- `attacks/base.py` : the shared `Attack` / `ThreatModel` interface.

Not yet wired: `inference/` (SpecForge/SGLang builders) and `config.py` have no
production importers today; they are infra awaiting an end-to-end EAGLE3 serving
run. See `docs/inference.md`.

Scripts under `scripts/` (see `scripts/README.md`):

- `ssd/`, `eagle3/` : one directory per attack line, each split into
  `launch/` (run), `prepare/` (data prep and shards) and `score/` (judging)
- `common/` : cross-line diagnostics

Documentation:

- `README.md` : overview and quickstart
- `ARCHITECTURE.md` : design and interfaces
- `docs/inference.md` : SpecForge -> SGLang pipeline and the SSD scope boundary
- `speculative-decoding-roadmap.md` : research plan
- `CONTRIBUTING.md` : local checks and conventions

Naming conventions:

- Attack code lives in a per-line subpackage under `attacks/`; tests mirror
  the module path under `tests/`.
- A launcher with no runtime suffix submits to Modal; its `_local` twin runs
  the same attack from a local YAML config. One launcher per purpose; there
  are no `_vN` successor copies.

Pinned paths:

Frozen source and input files are pinned by exact path and content hash in
the run protocols. A rename or move changes the hash and breaks those
protocols, so it must be done as a migration that regenerates the protocols
and rebuilds the affected stages.
