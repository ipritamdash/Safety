# Repository structure

Top-level directories:

- `src/specdec_robustness/` : the importable package
- `scripts/` : entry points, grouped by attack line and role
- `tests/` : pytest suites, mirroring the package layout
- `configs/` : frozen configuration files
- `docs/` : documentation
- `datasets/` : input panels (XSTest, etc.), hash-pinned
- `research/` : dated lab-notebook archive (historical record; not rewritten)
- `runs/` : run evidence (kept locally, hash-pinned)

Package layout under `src/specdec_robustness/`:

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
