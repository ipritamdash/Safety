# Runtime patches to SGLang

The serving venvs are never edited. A patch here is a directory holding a `sitecustomize.py`; a
job that puts the directory on `PYTHONPATH` gets the patch in every SGLang process, and a job that
does not runs stock SGLang. Each patch checks the SGLang version and the exact code it changes at
import time, and raises instead of running against anything else.

| Patch | SGLang | What it changes | Turned on by |
|---|---|---|---|
| `dspark_relaxed/` | 0.5.21 | When the server's `--speculative-accept-threshold-single/-acc` are relaxed, DSpark's sampled verify runs `tree_speculative_sampling_target_only` (the kernel EAGLE and DFlash use, which reads the thresholds) instead of the classic rejection kernel, which ignores them. Stock at s = a = 1; greedy requests are unaffected. | `bench_specdec.py --dspark-relaxed-patch` (recorded in the JSON record's `patches`) |
| `verify_rules/` | 0.5.21 | Replaces the greedy verify decision with ASD (upstream `asd` package), SSD (upstream `SpeculativeSafeDecoding` functions in a copy of its loop) or a greedy control. One hook file per drafter family; see `vr_core.py`. `test_vr_core.py` checks the rules against the upstream code on CPU. | a `methods.json` entry's `verify_rule` (recorded in the config's result) |

## Threshold support in SGLang 0.5.21 (checked 2026-10-17)

`threshold_single=1.0` / `threshold_acc=1.0` are hardcoded in only two places:
- DSpark: `dspark_accept.py:146`. Patched by `dspark_relaxed/`. Replacing the 1.0 alone is not
  enough: on CUDA, `chain_speculative_sampling_triton` launches the classic rejection kernel, which
  never reads either threshold. The first version of the patch did only that, and the check below
  showed no change in acceptance (2026-10-17), so the patch now switches kernels.
- UNO: `srt/speculative/uno_utils.py:353`, and `arg_groups/speculative_hook.py:514` rejects thresholds other than 1 at startup. Not patched: there is no UNO drafter for Qwen3-8B in `bench/methods.json`.

EAGLE / EAGLE3 (`eagle_utils.py`) and DFlash's sampled path (`dflash_utils.py:1032`) read the
thresholds natively.

## Checking a patch

`bench/methods.json` group `dspark-relaxed-check` (DSpark `deepseek-dspark-b7`; s = a = 1,
s = 0.001, a = 0.5) run twice at temperature > 0, once with the patch and once without:
- each job's server log shows `[dspark-relaxed] patched ...` only with the patch;
- without the patch, the three settings give the same acceptance length (the thresholds are
  ignored);
- with the patch, s = a = 1 matches the unpatched runs, and s = 0.001 and a = 0.5 accept more.

## When SGLang is upgraded

The version check fails the server at startup. Re-read the patched function in the new release:
delete the patch if upstream now reads the thresholds, or update the code and `SGLANG_VERSION`
and rerun the check above.
