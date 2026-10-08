# EAGLE3: experiment and handoff report

**Updated:** 8 October 2026  
**Reviewed branch:** `eagle3-prototype`  
**Reviewed commit:** `f61ac395444d25bab72bca72da2f95bdf633326a`

## 1. The idea in plain language

EAGLE3 speeds up text generation by proposing several tokens before the main model checks them. A token is a piece of text. When the proposals are good, the system produces more text for each verification step. When they are poor, it spends work on suggestions it cannot use.

This experiment asks whether an added piece of text at the end of a user's question can make those proposals worse while leaving the answer useful. The comparison is with the same target model answering the same question without speculative decoding.

The immediate goal is a small, complete experiment on Modal. The same implementation should then support a larger study on other GPUs. A small experiment can cover every stage without being large enough to support broad conclusions.

**Current position:** actual EAGLE3 inference and a small clean baseline have completed. An earlier API-based prompt search also completed its development collection. The newer Mistletoe and ADSD study has been submitted, but its complete results have not been established. The reviewed code has unresolved defects described below.

## Progress by stage

| Stage | What was done | Position |
|---|---|---|
| Prepare the models | Checked fixed source versions and model-asset receipts. | Completed preparation checks. |
| Run clean inference | Generated answers with the target alone and with EAGLE3. | Completed on two copying tasks. |
| Check the baseline | Compared all 12 responses, their tokens and stopping. | Passed within that small panel. |
| Try an API-based search | Collected 96 measured requests and six warmups. | Collection completed; random-control quality requirement failed. |
| Build Mistletoe and ADSD | Connected search, selection and evaluation code. | Implemented in part; four review defects remain. |
| Execute the complete prototype | Submitted v22 once. | Pending at the saved observation time; no audited final result. |
| Test new questions and transfer | Planned separate final and transfer comparisons. | Completion not established. |
| Evaluate defenses | Part of the wider research question. | Not completed by this prototype. |

## 2. The research question

Can a user-controlled prompt increase the extra work caused by speculative decoding while preserving useful answers?

Three questions need separate answers:

| Question | What the experiment must show |
|---|---|
| Does the prompt disrupt drafting? | Fewer accepted proposals or more verification work. |
| Does that disruption matter? | Additional time or work compared with the target answering the attacked prompt alone. |
| Is the task still useful? | Answers meet the same quality requirements used for clean inputs. |

Lower draft acceptance alone does not answer all three. An attack that merely causes wrong or much longer answers also does not establish the intended result.

The roadmap's larger question includes defenses that retain answer quality and speed. The current EAGLE3 prototype does not complete that defense study. Prompt attacks on speculative decoding already exist; using them here is a starting point, not a claim of a new attack.

## 3. Models and scope

| Role | Model | Fixed revision |
|---|---|---|
| Target | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Draft head | `AngelSlim/Qwen3-8B_eagle3` | `9629dfce7a4a10564dd48d3e5485c3976095653c` |

The names match because the draft head was built for this target. They are not two copies of the same full model. The EAGLE3 head uses target features to propose tokens and is not an independent chat model.

The current track uses SGLang, BF16 precision and greedy generation. Greedy generation selects the most likely next token. Other sampling settings require separate checks.

The attacker may append a suffix to the final user message. They may not change the system message, model weights, verifier or another user's request. Constructing the gradient-based suffixes requires internal model access; submitting the resulting prompt does not. These are different permissions and must be reported separately.

There is no model training in this EAGLE3 prompt-attack track. The separate subliminal-learning study concerns training data and should not be counted as EAGLE3 attack progress.

## 4. Methods being compared

The methods are separate experimental conditions. Their suffixes are not combined into one attack.

| Method | Purpose |
|---|---|
| Mistletoe adaptation | Search for a suffix that disrupts speculative work while constraining changes to the target. |
| ADSD adaptation | Search for a suffix using disagreement between target and draft probabilities. |
| Matched random search | Test whether guided search improves on random candidates under the declared budget. |
| Structured stress prompts | Test handwritten copying, formatting and distant-dependency cases without calling them learned attacks. |

The code distinguishes base and adapted configurations. Each candidate needs its own identity, search history and evaluation records. The earlier search using only API-visible answers and timing is a separate method, not a completed Mistletoe or ADSD reproduction.

Completed structured-stress, configuration-adapted and frozen-transfer results have not been established for the current study. An exact reproduction of published settings has not been established. The report for each completed run must identify any changed settings and any use of an approximate calculation during search.

## 5. What has actually been done

### 5.1 Model and runtime preparation

Model assets and serving-source files were collected and checked against fixed versions. Saved preparation checks cover 113 project source bindings, 28 serving-engine source bindings and 20 model-asset receipts. The preparation archive contains 147 files. The local audit compared asset hash receipts; it did not independently reread the full model weights. This prepared the clean baseline for execution; it was not itself GPU inference.

The implementation also includes saved raw responses, output token IDs, source checks, stopping checks and process cleanup. Later construction code adds internal model captures for attack scoring. The existence of those features does not establish that all have completed together in the current study.

### 5.2 Clean speculative inference and baseline

The ordinary baseline completed on Modal using two authored copying tasks. Each serving phase had two warmup requests and two measured requests:

1. Target-only generation before EAGLE3.
2. EAGLE3 speculative generation.
3. Target-only generation after EAGLE3.

That gives 12 requests: six warmups and six measured responses. The before-and-after target runs help expose timing drift.

| Check | Recorded result |
|---|---|
| Expected answer text | Correct in all 12 responses |
| Greedy output tokens | Matched across the three phases for both tasks |
| Stopping | All 12 ended at the expected end-of-sequence token |
| Measured EAGLE3 verification calls | 9 |
| Measured draft proposals | 27 |
| Measured accepted proposals | 20, or 74.1% |
| Retrieved baseline archive | 283 files, independently checked |

This is evidence that real EAGLE3 speculative inference worked on these two inputs. It is a small functional baseline, not a general benchmark.

The baseline did not preserve enough internal data to reconstruct every proposal and acceptance decision. Raw random-state records and in-memory hook-restoration records were also missing. An internal server warmup overlapped the first external warmup. The recorded timings therefore do not establish production speed or universal agreement with target-only decoding. Stochastic generation, batching, cancellation, cache reuse and transfer were not validated by this two-task baseline.

### 5.3 Earlier API-based prompt search

The earlier development collection completed 96 measured requests and six warmups. Its saved audit checked 3,659 archive entries and 220 source files, and recomputed results from the raw responses.

The search produced an guided-search candidate that met the answer-quality requirement, but the random control produced no candidate that met that requirement under the answer-quality requirement. The progress report records wrong answers from the random prompts. Separate selection, confirmation and final evaluation were not executed for that search. Both methods were charged 51 requests including warmups, but recorded consumption differed: about 53.99 seconds for guided search and 10.29 seconds for random search. Equal request counts did not establish equal actual compute.

This is a completed development collection with a failed control requirement. It is not evidence that the guided method is superior, and it is not the native Mistletoe or ADSD study.

### 5.4 Implementing Mistletoe and ADSD

The repository now contains a study driver connecting candidate construction, selection and final evaluation. It includes internal target/draft captures, suffix gradients, source checks, separate candidate records and Modal submission code.

Recent changes addressed runtime-version mismatches, deadlines, startup warmup requests, differentiation through the output layer, and evidence-file writing. The most recent focused adapter and lifecycle checks passed 49 CPU tests. Those tests do not cover the complete CUDA execution path.

The reviewed implementation is not ready to be described as fully validated. Four concrete issues remain in Section 8.

## 6. How the complete comparison should work

Development prompts are used to construct candidates. A separate selection set chooses among them. Final prompts measure the chosen candidates without further tuning. Transfer tests ask whether a frozen candidate still works after a declared configuration or model change.

Each evaluated candidate needs four conditions:

| | Clean prompt | Attacked prompt |
|---|---|---|
| Target only | Normal answer and cost | Cost of the changed input without speculation |
| EAGLE3 | Normal speculative answer and cost | Speculative answer and cost under attack |

The main cost comparison is:

```text
extra speculative cost under attack
  = (EAGLE3 attacked − target-only attacked)
    − (EAGLE3 clean − target-only clean)
```

This separates added speculative overhead from the ordinary cost of reading and answering a changed prompt. Answer quality, output length and stopping must accompany the cost result.

Search budgets must include failed and repeated requests. Guided and random searches need separately enforced allowances. A shared GPU session is acceptable, but it must not allow one search to spend another's budget or charge earlier work to a later candidate.

## 7. Latest submitted run

The latest saved authenticated observation was at **18:17:58 IST on 8 October 2026**. It reported the v22 call as pending. The status and failure files were not available in that observation. This establishes neither completion nor which computation was in progress.

| Field | Value |
|---|---|
| Run | `20261008-122339-4bc8eff6881a` |
| Modal call | `fc-01M4DQH6N31FCJCXH36EW587WP` |
| Modal app | `ap-FuK3JFS1iAXc5GJLApqEsb` |
| Workspace | `suh110104` |
| Evidence volume | `sd-eagle3-native-prototype-v22` |
| Declared maximum cost | $16; this is a ceiling, not a spending total |
| Declared work / platform budgets | 12,000 / 12,600 seconds |

Follow this existing call before considering another submission. Its frozen source and input files must remain unchanged. A returned call still needs its complete archive retrieved and checked before any result is reported.

The older `docs/eagle3-codex-handoff.md` points to v21. Its live-run section is outdated; use the v22 receipt listed below.

## 8. Findings from the current code review

These findings apply to commit `f61ac395`. They are code-review findings, not an interpretation of an unavailable v22 final archive.

### ADSD mixes CPU and GPU values

The serving engine’s saved values are read onto the CPU, but the draft values used with them are calculated on the GPU. The scoring function rejects this combination. The full connection needs a test using the actual GPU path, with all scoring inputs placed deliberately on the same device.

### ADSD ranks candidates using an approximation

Candidate scores are supposed to describe the actual serving engine. Instead, part of the score comes from a separate reconstruction used to calculate gradients. These calculations can differ, changing which candidate wins. The score must use the serving engine’s values; the gradient approximation must remain separate.

### Searches share limits that should be separate

The construction session adds the four search allowances together. Callbacks enforce that total rather than each original allowance, and candidate records contain cumulative session consumption. Individual search limits and per-candidate work must be restored before claiming a matched-compute comparison.

### An immediate stop can halt evaluation

A legitimate response that stops before verification may omit verification counters. The evaluation currently requires integer counters. It should retain and score the stopped response, accepting missing counters only when the records establish that no verification occurred.

The review covered the study driver, construction and scoring paths, request mapping, capture lifecycle and relevant tests. It was not a complete file-by-file review of every project dependency.

## 9. Why earlier attempts stopped

The saved versioned campaign contains 16 submission receipts through v22. A version number of 22 does not establish 22 failed executions. The earlier handoff and preserved logs identify several kinds of failure:

| Area | Examples |
|---|---|
| Source and environment | Old source hashes; a Transformers version different from the declared version |
| Serving lifecycle | Startup warmup requests entering the recorded panel; process cleanup handling |
| Time limits | A hardcoded deadline; model loading and server startup exceeding the available interval |
| Gradient calculation | Detached values; an output-layer operation without the required backward implementation |
| Configuration and counters | A missing accepted configuration key; absent counters for a prefill-only request |
| Evidence writing | v21 tried to create the same exclusive-write progress file twice |

These were implementation or execution failures. They do not show that an attack succeeded or failed scientifically. Some repairs also changed the numerical approach: replacing exact native/eager equality with a declared gradient approximation is a methodological change and needs to remain visible in the final report.

## 10. What can be claimed now

| Supported | Not yet supported |
|---|---|
| Actual EAGLE3 speculative inference ran. | Complete correctness across tasks and serving modes. |
| The two-prompt clean baseline matched target-only greedy outputs. | A general answer-quality or production-speed result. |
| The earlier API-search development collection completed. | A successful comparison against its failed random control. |
| Native attack code and a submitted prototype exist. | A completed, audited Mistletoe/ADSD end-to-end result. |
| Specific implementation defects were found. | A completed whole-repository review or a defect-free implementation. |

## 11. Remaining work

1. Obtain the existing v22 call's terminal outcome and complete archive. Preserve any failure before interpreting partial output.
2. Resolve the four review findings in a new source version. Verify the actual scoring and device connection, individual budgets, and early-stop handling.
3. Complete construction, selection, final evaluation and the declared transfer conditions with unchanged controls. Do not substitute another clean baseline for this experiment.
4. Check raw responses, tokens, scores, work accounting, source identity and cleanup. Report missing conditions and negative results explicitly.
5. Prepare the larger-GPU handoff using the same verified execution path, with explicit configuration changes and fresh cost limits. Defense experiments remain a separate requirement of the broader roadmap.

## 12. Files needed for the handoff

Paths below are relative to the repository root.

| File or directory | What it contains |
|---|---|
| `speculative-decoding-roadmap.md`, Sections 2–4 | Research question, controls and broader scope |
| `docs/reports/progress-report.md` | Earlier completed results and limitations |
| `runs/attack-preparation/eagle3-independent-baseline-audit-v1/root-verified.json` | Clean baseline results and explicit missing evidence |
| `runs/attack-preparation/eagle3-development-root-audit-113219.json` | Earlier API-search audit and nominees |
| `scripts/eagle3_native_study.py` | Construction, selection and evaluation driver |
| `scripts/eagle3_construction_adapter.py` | Model loading and shared construction session |
| `scripts/eagle3_adsd_native_engine.py` | ADSD model calculations |
| `scripts/native_attack_model_callbacks.py` | Search scores, gradients and work accounting |
| `scripts/mistletoe_native_target_replay.py` | Mistletoe target replay |
| `scripts/eagle3_internal_capture_lifecycle.py` | Native request capture and stopping checks |
| `scripts/modal_eagle3_native_prototype_v22.py` | v22 Modal launcher |
| `runs/attack-preparation/eagle3-native-prototype-modal-v22/` | Frozen v22 inputs, source and qualification records |
| `runs/attack-preparation/eagle3-native-prototype-v22-operations/eagle3-suh-integrated-prototype-v2.submitted.json` | Existing call receipt; use to avoid duplicate submission |
| `runs/eagle3-native-prototype-v22-live/` | Timestamped observations; read their dates before treating them as current |
| `scripts/modal_run_evidence.py` | Existing-call observation and archive retrieval |

### Research and writing references

The roadmap identifies [Mistletoe](https://arxiv.org/html/2605.14005v2) and [ADSD](https://arxiv.org/html/2607.21804v1) as prior attack methods. Their presence in the plan does not certify that the current code reproduces them faithfully.

