# Archive

Superseded experiment launchers, kept for provenance. Nothing in `src/`, `scripts/` or `tests/`
imports them, and none of their digests is recorded in a tracked evidence receipt. They are not
type-checked or tested.

| Archived | Original path | Current version |
| --- | --- | --- |
| `scripts/modal_eagle3_native_prototype_v3.py` … `v22.py`, `v24.py` | `scripts/` | `scripts/modal_eagle3_native_prototype_v27.py` |

Versions still in `scripts/` are there because something depends on them: EAGLE3 `prototype_v2`,
`v23`, `v25`, `v26` and `v27` and every `dflash_native_binding_run_v*` are exercised by tests
(the latter via a parametrized import in `tests/runtime/test_native_binding_launcher_failures.py`),
and `dflash_native_binding_run_v7.py` also has its sha256 pinned in a tracked receipt.

Use `git log --follow archive/scripts/<file>` for the full history. A local `runs/` receipt that
names one of these files by its old `scripts/` path refers to the same bytes.
