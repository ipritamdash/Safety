# scripts/

Runtime and tooling code. `src/` holds the importable package; this directory
holds entry points, Modal transports, native-engine adapters and helpers.

## Naming conventions

- `eagle3_*.py` - EAGLE3 track modules (study driver, engines, lifecycle, capture).
- `dflash_*.py` - DFlash track modules.
- `subliminal_*.py` - subliminal-training track modules.
- `modal_*.py` - Modal launchers/transports (account-bound, submit exactly once).
- `original_*` / historical probes - earlier API-only experiment tooling.

## EAGLE3 (active track)

| File | Role |
|---|---|
| `eagle3_native_study.py` | Study driver: preflight, one combined-adapter session per variant builds all candidates, selection and final evaluation |
| `eagle3_construction_adapter.py` | Model load / native-server session, adapter validation, per-method suffix and work limits |
| `eagle3_adsd_native_engine.py`, `eagle3_mistletoe_native_engine.py` | Native-anchored scoring engines (one per attack family) |
| `eagle3_construction_logits.py` | Differentiable native FP32 LM head |
| `mistletoe_native_target_replay.py` | Mistletoe target replay and native-anchored scoring |
| `eagle3_internal_capture_lifecycle.py`, `eagle3_search_lifecycle.py` | Native request capture and serving lifecycles |
| `native_attack_model_callbacks.py`, `native_attack_search_ledger.py` | Search callbacks, budgets and per-method work accounting |
| `eagle3_baseline_runner.py` | Baseline server command and resolved-server audit |

### Modal transports (version chain)

`modal_eagle3_native_prototype_vN.py` are immutable, account-bound successor
transports. Each `vN` differs from `vN-1` by a specific fix and is frozen into a
matching stage under `runs/attack-preparation/eagle3-native-prototype-modal-vN/`.
They are **not** competing implementations; only the newest is active.

- **Active:** `modal_eagle3_native_prototype_v23.py` (suh110104).
- Earlier `vN` are superseded; do not resubmit them.

Account qualification transports: `modal_eagle3_cpu_qualification.py` and the
`_addy` / `_suh` variants.

## Evidence tooling

- `modal_run_evidence.py` - observe/retrieve a submitted call's archive.
