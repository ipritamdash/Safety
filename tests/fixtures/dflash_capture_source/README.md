# Pinned SGLang source fixtures

These are unchanged source bytes from SGLang commit
`e00930c5489053f26d86b179cee0d087f846acbb`, stored as `.txt` files. CPU tests
execute selected, hash-verified AST nodes rather than importing SGLang or
allocating a model.

Paths are relative to `python/sglang/` in the upstream repository. Double
underscores encode `/`. The remaining files have these paths:

| Fixture | Upstream path |
| --- | --- |
| `qwen3_5.py.txt` | `srt/models/qwen3_5.py` |
| `qwen3_vl.py.txt` | `srt/models/qwen3_vl.py` |
| `eager_runner.py.txt` | `srt/model_executor/runner/eager_runner.py` |
| `dflash_utils.py.txt` | `srt/speculative/dflash_utils.py` |

The capture-alignment check follows the multimodal wrapper's inherited setter
through to the text-model setter. Exported layer outputs 5, 19, 33, 47 and 61
are captured at input boundaries 6, 20, 34, 48 and 62. The earlier receipt that
stopped at the mapper omitted this wrapper step and is historical evidence,
not the current alignment contract.

Hashes are enforced by `scripts/dflash_capture_alignment.py`,
`scripts/dflash_native_forward_observer.py` and the native verifier/filter
source guards. These controls establish source behavior; native numerical
parity remains a separate requirement.

`transform_unary_logits.py.txt` is the unchanged `_transform_unary_logits`
method extracted from the pinned native `srt/models/dflash.py` (whole-file
SHA256 `10cba6aeac6986537114a7cc26df296d308e45c849c18f690d451bf63a9c4871`).
It checks FP32 conversion, output scaling and final softcapping in source order.
The control establishes expression semantics, not CUDA kernel equivalence.
