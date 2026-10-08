# Repository structure

```
src/specdec_robustness/   importable package
  attacks/                attack families (objectives, suffix search, structured cases)
  engines/                serving engines (SGLang, SGLang-native, vLLM, simulation)
  eval/                   datasets, runners, scoring
  metrics/                acceptance, losslessness, timing
  cuda/                   CUDA-side helpers
  *.py                    legacy modules pending regrouping (see "Pending" below)
scripts/                  entry points, Modal transports, engine adapters (see scripts/README.md)
  eagle3_*.py             EAGLE3 track modules
  dflash_*.py             DFlash track modules
  subliminal_*.py         subliminal-training track modules
  modal_*.py              Modal launchers/transports
tests/                    pytest suites
configs/                  frozen configuration (baseline preparation, engine sources, cases)
docs/                     documentation
  eagle3/                 EAGLE3 track: README.md, handoff.md, report.md
  dflash/                 DFlash track
  attacks/                Mistletoe/ADSD reproduction plan
  reports/                progress reports
runs/                     immutable run evidence (git-tracked heads ignored; hash-pinned artifacts)
reviews/                  local review material
ARCHITECTURE.md           design and interfaces
speculative-decoding-roadmap.md   research plan
```

## Conventions

- Frozen source files are **content-hash pinned by exact path** in the run protocols.
  Their paths are stable; do not rename or move them without a re-pin migration.
- Modal transports are named `modal_<track>_<purpose>[_vN].py`; `vN` are immutable
  successors, the newest is active, older ones are superseded.
- Track code is prefixed by track (`eagle3_`, `dflash_`, `subliminal_`).
- Evidence lives under `runs/`; new runs are recorded there, never edited in place.

## Pending regrouping (requires a re-pin migration)

The flat modules in `src/specdec_robustness/` (for example `subliminal_*.py`,
`dflash_*.py`, `cactus_*.py`, `*_patch.py`, `*_reference.py`) belong in named
subpackages (`inference/`, `tracks/<track>/`, `common/`). Moving them changes
pinned paths, so it must be done together with regenerating every protocol and
rebuilding/re-qualifying every stage. Not performed in place.
