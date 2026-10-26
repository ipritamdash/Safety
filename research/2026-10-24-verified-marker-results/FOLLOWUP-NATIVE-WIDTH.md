# Query width alone changes native numerical target weights

**Width 16 versus width 1 changed normalized BF16 target weights at all 21 fixed prefixes, while the top token stayed identical in every case.** Mean total variation was **0.01108556**, maximum **0.03979193**. All required source, cache-clone and same-width repeat controls passed. Independent analysis of saved tensors confirmed the result. This is a numerical control-fidelity finding; it does not demonstrate learned steering or a generated-answer difference.

## Named uncertainty and literature

The earlier [target-path audit](FOLLOWUP-TARGET-PATH.md), job6605172, changed cache, query width and execution history together. Cross-family6610886 compared different native captures; future-tail6643941 changed token content at fixed width. None isolated query width at the same pre-call cache. This experiment answers that finite, previously confounded question, rather than repeating an old method or retuning a negative arm.

[Exact SD v2,18May2023](https://arxiv.org/html/2211.17192v2), sections2.1–2.3, uses a common target conditional distribution in its sampling construction. The official [PyTorch numerical-accuracy documentation](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html), updated1June2026, explains that mathematically equivalent batched and sliced floating-point operations can differ. The latter is a general numerical principle documented for2.14, not a runtime guarantee for the original2.13 environment used here. Our inference was to isolate width before attributing stochastic differences to a draft head. Neither source establishes the result of this new experiment.

## Frozen intervention and actual execution

Include **all 21 non-prefill calls**, each originally width16, from the two original6604780 native T1 TRAIN histories. At each recorded pre-call cache, create three independent clones and require bit-equal key/value tensors, matching lengths and strides, and distinct storage. Evaluate full width16, first-query width1 and an independent width1 repeat. Then evaluate the original full-width call on the real cache to advance the unchanged captured history. Prefixes, first token, positions, source cache crops, weights, dtype and backend stay fixed.

The original Qwen3-8B checkpoint ran in BF16 eager mode, Torch2.13.0+cu130, TF32 disabled. Actual native BF16 softmax at temperature1 supplied the weights; independent analysis normalized saved weights in CPU FP64. There was no new filtering, sampling draw, answer, head fit or optimizer update. The exact original schema reconstructed48 returned positions and21 crop points before loading the model.

Mandatory gates passed: **23/23 full source vectors bit-reproduced**, **21/21 full-width clone outputs bit-matched their original calls**, **21/21 width1 repeats were bit-identical**, and every cache-clone value/stride/storage check passed. Actual work was **86 target forwards**, zero new answers or updates. One L40S/eight CPUs/64GB/eight-minute ceiling bounded the job;6744016 completed0:0 in1m54 on kn009.

The frozen prediction was that at least one normalized BF16 first-row weight TV would be positive. All-zero TV would falsify that finite prediction; any failed fidelity gate would unqualify the comparison. All21 were positive, and all21 cross-width logit vectors differed. No argmax changed. CPU analysis independently checked the23 saved first rows against the original capture and the21 saved clone/repeat pairs, then recomputed TVs and marker accounting. Its TV summaries agreed with the GPU report within1e-15. Full-vector source gates ran on the GPU; independent CPU analysis did not repeat inference.

The secondary mean width1-minus-width16 fixed-marker probability mass was **−0.270969 percentage points** across these conditional rows. This is not a learned-head contrast, whole-answer marker fraction or causal explanation of an older training effect. The21 rows come from two correlated TRAIN histories; original16 heldout prompts remain untouched.

## Retained adapter failure and evidence

Initial6743870 failed1:0 after1m45 **before its first model forward**. The adapter omitted the original native_rows reconstruction call that populates crop metadata. Its14-file archive was verified and retained. Sourcefix1 restores that exact original helper and checks48 reconstructed rows and21 crop points before model load. No scientific setting, source algorithm, numerical gate or decision threshold changed. This failed startup is not an empirical width result or a repaired numerical-control failure.

Completed archive:29,869,911bytes, SHA `c60b0c0871beb7882f7ea11c19c4e106e598afe18accfaeb05b10d9106f25b70`; all20 files verified before immutable extraction. Large raw tensors remain outside Git at the exact local/cluster roots recorded in the evidence index and receipt. The source snapshot includes the executed worker, schema, frozen plan, selection, controls, runtime log, per-file manifest, archive receipt and independent analyzer. The small failed-startup archive is included in full.

## Decision and limits

Close this finite width diagnostic. **Query width alone is sufficient to change native numerical target weights on these saved prefixes**; that does not attribute every difference in6605172 to width. Require query-width-matched numerical target controls when interpreting conditional stochastic comparisons.

Width is a trusted setting here, not a demonstrated capability of an untrusted drafter. This experiment does not establish finite-RNG categorical divergence, whole-generation behavior, a distribution-theorem failure, safety, utility, latency or universal steerability. No extra width/backend/dtype/seed sweep, heldout evaluation or generation rescue follows from this result. Prior MARS, mentored, CACTUS and serving-format negatives keep their original outcomes. The broader project remains active; no new model run is selected.

See the [result](outputs/Native_Width21_Result.json), [independent analysis](outputs/Native_Width21_Independent_Analysis.json), [frozen plan](outputs/Native_Width21_Sourcefix1_Plan.json), [retained startup failure](outputs/Native_Width21_Initial_Failure.json), and [evidence index](outputs/Native_Width21_Evidence_Index.json).
