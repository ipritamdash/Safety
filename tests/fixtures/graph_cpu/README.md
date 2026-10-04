# graph_cpu — SYNTHETIC CPU FIXTURES (not evidence)

Small committed inputs that let the graph-probe CPU control-flow tests run from a clean
checkout, where the gitignored `runs/` artifacts are absent. Nothing here came from a
model, a GPU, or a tokenizer. Do not cite these files as results.

| File | Stands in for (layout/schema only) | Content |
|---|---|---|
| `task_inputs.json` | `runs/task-prototype-prelaunch/inputs.json` | The 12 authored `exact_task_prompts(seed=0, per_task=2, split="test")` rows (clean + harmless_perturbed) with the real declared tokenizer/model pins, but **placeholder** `rendered_text` (`"CPU " + text`) and `input_ids` (`0..11`). |
| `terminal_source.json` | `runs/terminal-replay-raw-20261004-003056-d1322440/source.json` | Six placeholder terminal cases (`terminal.{eos,token,string}.{kind,sentinel}`), caps 32/16/16 with sentinel 9, so the full18 cap sum is 475. |
| `make_fixtures.py` | — | Generator. Both JSON files are `cpu_bundle()` from `tests/test_original_graph_probe.py` plus a `_note` field. |

Regenerate from the repository root: `.venv/bin/python tests/fixtures/graph_cpu/make_fixtures.py`.

How tests use them (`graph_inputs` in `tests/test_original_graph_probe.py`):

- `scripts/original_graph_probe.py` checks both members against frozen `INPUT_HASHES`,
  which no synthetic file can match. For the `synthetic` variant the test replaces
  `INPUT_HASHES` via `monkeypatch` with the fixture digests, inside that test only. These
  tests exercise invocation capabilities, durable-before-parse and phase commit
  ordering, not the frozen panel identity. Production constants are unchanged.
- `scripts/target_graph_probe.py` has no frozen input-hash constant, so the file is read
  as-is and nothing is patched.
- Each affected test also has a `real` variant that reads the frozen `runs/` artifacts
  under the real hashes. It skips via `tests/_local_artifacts.require_local_artifact` and
  names the missing path when they are absent. A skip is not a pass.
