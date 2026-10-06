# Independent collector/adapter review

Scope: read-only CPU/source review of `docs/subliminal-collection.md`, `scripts/subliminal_collection_runner.py`, `src/specdec_robustness/subliminal_collection.py` and `subliminal_transformers.py`. This is not a fresh-context methodology review; I previously reviewed the integrity branch and related launchers. No model, training or GPU execution was performed.

## Demonstrated defect

**Preserve the generation error during final RNG comparison.** `subliminal_transformers.py:309–312` reads CPU/CUDA RNG states outside `preserve(primary, action)`. If the native generation raised and this final read fails, the secondary read error replaces the original native error. The preceding evidence writer is protected, but the subsequent comparison is not. A direct CPU fault injection through the actual `TransformersBackend.generate` method reproduced `OSError("RNG state read failed during final comparison")` replacing the native `RuntimeError("native generation failure")`, with `primary_preserved=False`. Reproducer: `/private/tmp/subliminal_rng_finally_review.py`; fake tensor/native dependencies exercise exception orchestration only, not model behavior. Wrap the complete retrieval/comparison/raise in the existing preserve helper. Add a test for primary failure plus state-read failure, and one where a successful native call still fails loudly on RNG mismatch.

## Verified source controls

- The fixed canonical plan and case manifest distinguish24 calibration requests,12 numeric requests, eight non-model controls and four untrained loss forwards. Final evaluation prompts are manifest-only. Collection performs no optimizer or backward operation; no transfer conclusion is available.
- Teacher role instructions appear in generation requests. Retained training inputs are built only from generated/controlled text token IDs plus explicit context/EOS, with the context label masked. Teacher system prompts are not concatenated into the loss inputs. Numeric filtering does not establish absence of a learned semantic signal.
- All four arms share96 background targets and receive32 treatment targets. Dose counts use actual tokenization including EOS. Missing dose remains a failed preparation gate; no rerolls or adaptive extra generation are performed.
- `training_batches` preserves original causal prefixes, masks earlier labels, and partitions each active target once. These are saved preparations, not executed updates. Trace recomputation follows the shifted labels with padding masked; count, finite logits and frozen tolerance are separate findings.
- The snapshot guard verifies complete named content before dependency/model loading, rejects unlisted loader overrides and outside-root links, and retains failed SHA evidence. Transformers source bytes and version, bound Qwen3 forward/generate/loss identities, eager attention and disabled kernel dispatch are checked. Actual dependency binaries are not fully attested.
- Generation uses isolated seeded `fork_rng`, saves pre/post/restored states and checks immutable inputs and parameter version counters. This is a sampling-isolation control, not stochastic output-law proof; model setup RNG effects are outside that sampling scope.
- Native raw generation and trace arrays precede ordinary schema/numeric gates; runtime failures propagate with partial evidence. The demonstrated finally-path defect above remains the exception to this claim until repaired.

## Validation and launch scope

Actual command: `.venv/bin/pytest -q tests/test_subliminal_collection.py tests/test_subliminal_transformers.py tests/test_subliminal_protocol.py`: **80 passed**. These are CPU fixtures and preparation controls; they do not satisfy the real-output pretraining gate or validate a GPU loss kernel. Root owns immutable staging, dependency installation, detached submission, checkpoint provisioning and volume commits. A real successful calibration/dose/loss collection would justify the next separately scoped training calibration, not an empirical subliminal-transfer claim.
