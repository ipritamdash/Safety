# Repository structure

Top-level directories:

- `src/specdec_robustness/` : the importable package
- `scripts/` : entry points, Modal transports, engine adapters
- `tests/` : pytest suites
- `configs/` : frozen configuration files
- `docs/` : documentation
- `runs/` : run evidence (kept locally, hash-pinned)
- `reviews/` : local review material

Package layout under `src/specdec_robustness/`:

- `attacks/` : attack families (objectives, suffix search, structured cases)
- `engines/` : serving engines (SGLang, SGLang native, vLLM, simulation)
- `eval/` : datasets, runners, scoring
- `metrics/` : acceptance, losslessness, timing
- `cuda/` : CUDA helpers
- modules directly under the package root are older code

Documentation:

- `ARCHITECTURE.md` : design and interfaces
- `speculative-decoding-roadmap.md` : research plan
- `docs/eagle3/` : EAGLE3 track (README, handoff, report)
- `docs/dflash/` : DFlash track
- `docs/attacks/` : Mistletoe and ADSD reproduction plan
- `docs/reports/` : progress reports

Naming conventions:

- Track code uses a prefix: `eagle3_`, `dflash_`, `subliminal_`.
- Modal transports are named `modal_<track>_<purpose>[_vN].py`. The `vN` files are immutable successors; the highest number is the active one.
- Test files mirror the module they cover.

Pinned paths:

Frozen source files are pinned by exact path and by content hash in the run
protocols. Renaming a file or moving it changes its hash and breaks those
protocols. A rename or move must be done as a migration that also regenerates the
protocols and rebuilds the affected stages. Do not rename or move pinned files in
place.
