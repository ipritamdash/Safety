# scripts/

Runtime and tooling code. `src/` holds the importable package; this directory
holds entry points, Modal transports, native-engine adapters and helpers.

## Naming conventions

- `eagle3_*.py` - EAGLE3 + ASD track modules (study driver, engines, lifecycle, capture).
- `ssd_*` / `run_ssd_*` / `score_ssd_*` / `merge_ssd_*` - SSD track drivers, scoring and shard tooling.
- `native_attack_*.py` - shared native-anchored search callbacks, ledgers and objectives.
- `modal_*.py` - Modal launchers/transports (account-bound, submit exactly once).
- `original_*` / historical probes - earlier API-only experiment tooling.

## EAGLE3 + ASD (active track)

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

## SSD (active track)

| File | Role |
|---|---|
| `run_ssd_borderline_study.py`, `run_ssd_drafter_steering_attack.py`, `run_ssd_adaptive_attack.py` | Study drivers, one per SSD attack family |
| `run_ssd_full_study.sh`, `ssd_adaptive_smoke.sh` | End-to-end and smoke orchestration |
| `prepare_ssd_steering_panels.py` | Steering-panel preparation |
| `score_ssd_steering_validation.py`, `score_tipping_judge.py` | Scoring and judge accounting |
| `merge_ssd_direction_shards.py`, `merge_ssd_steering_benchmark_shards.py` | Shard merges for sharded SSD runs |

### Modal transports

One launcher per purpose; there are no `_vN` successor copies. Each `modal_*`
transport is account-bound and must be submitted exactly once. SSD runs use the
`modal_ssd_*` launchers (borderline tipping/framing, drafter steering, adaptive
batch diagnostics and direction shards); the EAGLE3 line uses the
`modal_eagle3_*` launchers and `modal_asd_proposal_attack.py`. Account
qualification transports: `modal_eagle3_cpu_qualification.py` and the `_addy` /
`_suh` variants.

## Evidence tooling

- `modal_run_evidence.py` - observe/retrieve a submitted call's archive.
