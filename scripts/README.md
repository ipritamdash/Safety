# Research tools and launch entry points

These modules retain their stable filenames because launchers stage them by
explicit path and evidence receipts authenticate source identities. A new launch
must freeze the current source closure; historical freezes remain immutable.

| Filename family | Responsibility |
| --- | --- |
| `dflash_*` | DFlash preparation, native capture, reference algebra and drivers |
| `eagle3_*` | EAGLE3 provisioning, capture, model binding and drivers |
| `subliminal_*` | Training, calibration, collection and evaluation |
| `mistletoe_*`, `native_attack_*` | Shared internal-access attack components |
| `modal_*` | Remote provisioning and execution entry points |
| `observe_*`, `audit_*`, `analyze_run.py` | Job observation, evidence auditing and analysis |
| `cactus_*`, `*_probe.py` | Explicitly scoped diagnostics |

Start experiments from their reviewed launcher and frozen contract. A runnable
script or passing CPU check alone does not establish launch readiness.
