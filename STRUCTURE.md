# Repository structure

Top-level directories:

- `src/specdec_robustness/` : the importable package
- `scripts/` : entry points, Modal launchers, engine adapters
- `cluster/` : Alliance cluster environments (exported from `uv.lock`), Slurm templates, the
  GPU preflight every job runs and an EAGLE3 serving smoke check
- `tests/` : pytest suites, grouped by attack line and shared infrastructure
- `configs/` : frozen configuration files
- `docs/` : documentation
- `datasets/` : input panels (XSTest, etc.), hash-pinned
- `research/` : dated lab-notebook archive (historical record; not rewritten)
- `runs/` : run evidence (gitignored; kept locally, hash-pinned)

Package layout under `src/specdec_robustness/`:

- `attacks/` : attack families, one subpackage per line
- `inference/` : SpecForge (EAGLE3 draft training) and SGLang (serving) backends
- `engines/` : serving engines (SGLang, SGLang native, vLLM, simulation)
- `eval/` : datasets, runners, scoring
- `metrics/` : acceptance, losslessness, timing
- `studies/` : study definitions
- `cuda/` : CUDA helpers
- top-level `*_patch.py` / `*_reference.py` : runtime patches and CPU reference
  implementations staged by the probe launchers; several are hash-pinned

Attack lines under `attacks/`:

- `ssd_borderline_tipping/` : composite-blend tipping on SSD
- `ssd_drafter_steering/` : refusal-direction ablation on the SSD drafter
- `ssd_adaptive/`, `ssd_borderline_framing/` : further SSD measurements
- `eagle3_asd_composite/`, `eagle3_steeredit/`, `asd_proposal_attack/` : EAGLE3 + ASD attacks

Shared modules (infra used across attack lines):

A few modules are shared infrastructure even though they physically live inside
one line's package. They stay in place because the run protocols pin source
files by path + content hash (see "Pinned paths" below), so moving them would
break the provenance of completed runs. This map prevents surprise when one
line imports from another:

- `attacks/ssd_drafter_steering/harmbench_validation_scorer.py` : the pinned
  HarmBench judge. Also imported by `attacks/ssd_borderline_tipping/judge.py`
  and the `scripts/score_*` / `scripts/modal_score_*` scorers.
- `attacks/ssd_adaptive/ssd_adapter.py` : the real SSD runtime adapter
  (`RealSSDAdapter`). Imported by the tipping, framing and drafter-steering
  lines and by `studies/ssd_borderline`.
- `studies/ssd_borderline/refusal_detector.py` and `xstest.py` : the refusal
  detector and XSTest panel loader, imported by several attack lines.
- `attacks/base.py` : the shared `Attack` / `AttackArtifact` / `ThreatModel`
  interface.

Documentation:

- `README.md` : overview and quickstart
- `ARCHITECTURE.md` : design and interfaces
- `docs/inference.md` : SpecForge -> SGLang pipeline and the SSD scope boundary
- `docs/alliance-clusters.md` : running that pipeline on Alliance H100 and L40S nodes
- `speculative-decoding-roadmap.md` : research plan
- `CONTRIBUTING.md` : local checks and conventions
- `docs/README.md` : index of the remaining docs, including `docs/reports/`

Naming conventions:

- Attack code lives in a per-line subpackage under `attacks/`; tests mirror
  the module path under `tests/`.
- New Modal launchers are named `modal_<line>_<purpose>.py`. One launcher per
  purpose; superseded versions are deleted, not kept as `_vN` copies. Older
  launchers predate this rule, for example `modal_kernel_probe.py` and
  `modal_eagle3_native_prototype_v27.py`; rename them only as a pinned-path
  migration (below).

Pinned paths:

Frozen source and input files are pinned by exact path and content hash in
the run protocols. A rename or move changes the hash and breaks those
protocols, so it must be done as a migration that regenerates the protocols
and rebuilds the affected stages.
