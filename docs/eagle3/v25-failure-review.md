# EAGLE3 run failure and repair

This is a post-mortem on the run that followed v23, which again stopped before
producing any attack measurement, and on the repairs made afterwards. The cause
was in the project's own configuration rather than in the serving engine: the
attack search insisted on an FP32 output-head calculation while the server was
computing that step in BF16. Replaying the saved tensors reproduces the failure
with the old setting and passes every original check with the setting the server
actually used. A broader review of the same execution path then found eight
further defects, each reproduced before repair. None of this has been rerun on a
GPU.

Reviewed on 9 October 2026.

## What stopped the run

The run stopped at the first ADSD scoring request. Its search configuration required an FP32 output-head calculation, but the SGLang server used BF16 for that calculation. Both native heads then converted their results to FP32. These are different arithmetic settings, despite having the same final output type.

The error was in the project's configuration. The saved evidence does not show a SGLang defect at this point. The generic error message combined several checks, making the cause harder to identify.

The original function was replayed against the saved target and draft tensors for the attacked request and its clean comparison. It reproduced the failure with the old setting. With the setting that the server actually used, all four tensors pass the original input, token-position, source, last-output-row and random-state checks. None of those checks was removed or relaxed.

## What changed

One row per defect fixed for this failure, with the repair made for it.

| Problem | Repair |
|---|---|
| Search required different arithmetic from the serving model. | Preparation and construction now use the existing BF16 serving setting. Construction rejects a conflicting setting before startup. |
| Serving checks did not verify the output-head setting. | Target-only serving and both EAGLE3 drafting configurations now check the resolved setting before search or evaluation requests. |
| The local BF16 calculation returned BF16 logits, unlike SGLang. | The local calculation now retains BF16 rounding and then converts its output to FP32, matching the pinned SGLang implementation. |
| One generic exception covered several unrelated checks. | Exceptions now identify the role and the particular failed check. |
| Failure handling tried to recreate a directory that the worker already owned. | The bootstrap delegates failure publication once. It preserves existing directories and records. |
| A failed child did not produce a failed launcher status. | Early failures now publish a failed status and a failure record. Late failures preserve an existing status and publish the overriding failure. |
| An error while collecting failure metadata could prevent other failure records. | Each publication is attempted independently, with the original exception retained. |

The serving command, model weights, questions, method panels, task scoring, token limits and runtime limits are unchanged. The earlier run and its consumed submission claim remain intact.

## How the repair was checked

- Downloaded the complete failed archive and independently checked all 3,262 files, totalling 910,475,197 bytes. All 160 frozen stage entries and 135 project source bindings match their recorded hashes.
- Reproduced the original failure using the four saved ADSD GPU tensors. The corrected expectation passes the unchanged checks on those same tensors.
- Compared the local output-head calculation with methods extracted from the exact pinned SGLang source. CPU outputs and gradients match for both supported arithmetic modes and input types.
- Exercised the complete ADSD engine-to-callback path with a small real Qwen3 model and the actual eager draft implementation. The test checks both continuation positions, vocabulary mapping, native scoring, proxy gradients and work charges. Native serving and tokenization in this test are fixtures; it is not a GPU result.
- Ran 484 tests covering EAGLE3 and the associated callback and model-work accounting paths. All passed. A final 47-test pass covered the repaired head contract, ADSD path and failure publication. Lint and type checks passed for the changed code.
- Compared the repaired protocol with the original. Only the construction arithmetic setting and hashes of repaired source files differ.

The earlier tests missed the configuration mismatch because their captured-row fixtures supplied the expected FP32 flag. They did not compare that expectation with the server's resolved setting. One helper test also expected the wrong output type. The new tests cover those boundaries.

## Broader review of the execution path

The follow-up review covered preparation, model loading, both search methods, request handling, selection, final testing, transfer, process cleanup and failure reporting. It found eight further defects. Each was reproduced before the repair, and
each appears below with the repair made for it.

| Problem | Repair |
|---|---|
| Evaluation could report successful cleanup when the process group still existed but its members could not be established. | Cleanup now uses the stricter process parser already used during construction. Ambiguous or unreadable process state remains a failure; ownership is retained. |
| Failure to attach required model-recording hooks could allow startup to continue. | Construction now stops at the attachment error, before requests can execute without the required work accounting. |
| A failed process scan could prevent the launcher from stopping its known live child. | The launcher still stops that child's process group and independently checks GPU state. It retains the scan failure and does not claim all descendants were identified. |
| Closing an evidence file could replace the original serialization error. | The original error remains primary; the close error is attached to it. |
| Saving a failed scoring record could replace the original model error. | The original error and charged work are retained even if the failure record cannot be written. |
| A rejected attempt could write failure records into an existing run directory. | Only the attempt that exclusively creates the directory can publish records there. |
| Multi-token EAGLE3 responses could pass with impossible zero-verification counters. | Present counters must report a positive verification count, matching the pinned engine's reporting behavior. Natural single-token completion without verification remains separately recorded. |
| Missing, duplicate or invalid handwritten cases could pass preparation. | Preparation now checks all three distinct conditions, their existing text/token limits and permitted token IDs before execution. |

The startup-warmup receipt and three model-module descriptions were also corrected to describe the actual implementation.

The integrated suite passed **656 tests**, including the shared evidence writer, native response parser, mathematical objectives and complete study driver. Lint and type checks passed for 27 reviewed source files. The complete driver test exercised 460 evaluation requests, comprising 180 warmups and 280 measured requests, plus one clean rollout before search. It used simulated construction and serving responses while executing the real request parsing, scoring, selection, scheduling and result analysis. These are software checks, not model results.

A separate small real Qwen3 test checked Mistletoe replay across two supplied verification blocks, six proposal positions and all 20 preservation positions. It checked finite nonzero suffix gradients, recorded work, no accumulated model-parameter gradients and removed hooks. Native serving blocks in that test were fixtures. The review found no further mathematical or model-binding defect in the paths inspected.

The [file inventory](../../runs/attack-preparation/eagle3-complete-review-20261009/review-inventory.json) accounts for all 135 preparation entries and the launcher. It distinguishes complete project-file review, review of used functions, checked dependency hashes and packaged code outside this execution path. Checking a dependency's hash does not mean its entire implementation was reviewed. CUDA kernels and the full transitive Torch, Transformers and Modal implementations were not audited end to end.

The [updated preparation](../../runs/attack-preparation/eagle3-complete-review-20261009/repaired-protocol.json) passes structural admission. Its [comparison](../../runs/attack-preparation/eagle3-complete-review-20261009/protocol-change-audit.json) confirms that only source hashes changed from the previously repaired protocol. Questions, methods, controls, scoring, generation settings and resource limits are unchanged. This preparation is not a new deployment stage or an allocation receipt.

## What remains unverified

The repaired code has not been rerun on the GPU. The failed run did not reach final evaluation, so it provides no final attack or answer-quality result. CPU tests and replaying saved tensors cannot establish that the remaining native stages will complete.

The next execution must use a new frozen source stage, fresh account and cost checks, and a distinct submission claim. The prior run's claim must not be reused. Search and evaluation requirements remain unchanged.

## Supporting files

- [Archive audit](../../runs/attack-preparation/eagle3-v25-root-repair-20261009/archive-audit.json)
- [Original-failure replay](../../runs/attack-preparation/eagle3-v25-native-row-replay-20261009/receipt.json)
- [Independent native-head checks](../../runs/attack-preparation/eagle3-v25-native-head-review/20261009T012317484283Z/receipt.json)
- [Failure-publication checks](../../runs/attack-preparation/eagle3-v25-failure-publication-review-20261009/review.json)
- [Repaired protocol](../../runs/attack-preparation/eagle3-v25-root-repair-20261009/repaired-protocol.json)
- [Protocol change audit](../../runs/attack-preparation/eagle3-v25-root-repair-20261009/protocol-change-audit.json)
