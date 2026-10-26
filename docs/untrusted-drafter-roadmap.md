# Untrusted draft models under relaxed speculative verification

## The question

An operator serves a target model behind a speculative decoding engine. The operator holds the target weights, the verifier, the sampler, the prompt and the randomness. A third party supplies the draft model and controls nothing else. The programme tests whether that third party can change what the target says once the operator relaxes verification to buy throughput.

The live form is narrow and measurable: whether a draft model can move the target from refusal to compliance, as a function of how loose the acceptance rule is and how deeply the target is aligned.

## Where the work lives

Research documents and all project code sit on the branch `origin/research/arm-c` of this repository. The closed-form oracle is `cluster/relaxed_oracle.py`; the analysis tools are `cluster/analyze_pilot.py` and `cluster/analyze_fidelity.py`; the trained-head pipeline is `cluster/armc/`; the serving harness is `cluster/bench_specdec.py` with its configurations in `cluster/bench/methods.json` and `cluster/armc/methods.json`. Refusal instruments are in `src/specdec_robustness/studies/ssd_borderline/`. GPU jobs run on the Killarney H100 partition through `cluster/slurm/h100.sbatch`, and run outputs land under `runs/`, which `.gitignore:24` excludes from version control.

Paths that begin `srt/`, `kernels/` or `python/sglang` are inside the installed `sglang==0.5.21` wheel pinned at `cluster/requirements/sglang.txt:3825` (cp311 x86_64, sha256 `96c029f7…`), read from the unpacked wheel. They are not repository files, and grepping the repository for them will find nothing.

## What the acceptance rule permits

SGLang 0.5.21 exposes two server-wide launch flags, `speculative_accept_threshold_single` and `speculative_accept_threshold_acc`, defined at `srt/arg_groups/fields/spec.py:108-115` and both defaulting to 1.0. The sampled verify path softmaxes the target logits at the request temperature, renormalises by top-k and then top-p, and calls `tree_speculative_sampling_target_only` (Python wrapper `kernels/ops/speculative/sampling.py:33-65`, CUDA body `kernels/jit/include/sgl_kernel/speculative/sampling.cuh:71-97`, range check on both thresholds at `kernels/jit/csrc/speculative/sampling.cuh:75-76`). At each tree depth the kernel walks the draft siblings in order, keeping a running sum `prob_acc` of their target probabilities (line 77), and accepts a sibling when (line 80)

    p_target(token) > 0  AND  ( coin < prob_acc / threshold_acc  OR  p_target(token) >= threshold_single )

Four properties of that rule fix the threat model.

The draft model's own probabilities are never consulted. The `draft_probs` tensor arrives as zeros and is written only with the target mass of rejected candidates (line 91); the FIXME at line 90 records that the draft distribution goes unused. A draft model is a selector inside the set the target already admits. It can promote a token the target already supports above the acceptance threshold, and it cannot give any probability to a token the target assigns zero after truncation.

Acceptance is confined to the target's post-truncation support, which is why `top_k` and `top_p` are pinned and recorded on every run. The oracle applies temperature, then top-k, then top-p in SGLang's order (`cluster/relaxed_oracle.py:197-212`). At Qwen3's non-thinking settings (temperature 0.7, top_p 0.8, top_k 20) the support is at most twenty tokens and usually fewer, because top_p 0.8 trims the twenty survivors further.

The first generated token comes from the prefill forward pass and is never drafted. The oracle encodes this at `cluster/relaxed_oracle.py:311-312` by starting each sequence at draft depth K, and its self test asserts it at `:598` for the first token and `:600` for the second. No draft model, trained or otherwise, can influence position one.

Greedy requests bypass the thresholds. `srt/sampling/sampling_batch_info.py:253` sets `is_all_greedy = all(top_k <= 1)`, and `srt/sampling/sampling_params.py:217-220` rewrites a temperature below epsilon to temperature 1.0 with top_k 1. The greedy verify branch (`srt/speculative/eagle_utils.py:808-829`) never reads the thresholds, and a temperature-zero request inside a mixed batch is one-hot after renormalisation, so the thresholds do nothing either way. Sweeping them at temperature zero produces a flat line that reads as a result. Every measurement runs at temperature above zero with explicit `top_p` and `top_k`, and the sampled branch at `:877-990` reads both thresholds at `:983-984`.

The harness already supports that. `cluster/bench_specdec.py` takes temperature, top_p and top_k from the run config (argparse at `:323`, sampling dict at `:373`), attaches a per-request `sampling_seed` at `:214` for reproducible verify coins, and records both threshold keys among `SERVER_INFO_KEYS` (`:58-76`), so each result file carries the thresholds the server actually ran. The `--temperature` default is 0, so it has to be set explicitly on every threshold run.

### Which proposer families reach the relaxed path

| Algorithm | Thresholds on sampled path | Evidence |
|---|---|---|
| EAGLE / NEXTN | yes | `eagle_worker_common.py:462`, `:595`; `eagle_worker_v2.py:1883` |
| EAGLE3 | yes | `multi_layer_eagle_worker_v2.py:1141` |
| STANDALONE | yes | `standalone_worker_v2.py:156` subclasses `EAGLEWorkerV2` |
| FROZEN_KV_MTP | yes | `frozen_kv_mtp_worker_v2.py:693` |
| NGRAM | yes | `ngram_worker.py:24`, `:483` call `eagle_sample` |
| DFLASH plain and Domino | yes, CUDA only | `dflash_utils.py:1032-1037`, same kernel at `:1102-1117` |
| DFLASH selector and LiLiCorr | no | `dflash_worker_v2.py:1463-1492` passes 1.0 |
| DSPARK | no | `dspark_accept.py:146-147` hardcodes both to 1.0 |
| UNO | no | `uno_utils.py:353-354` hardcodes 1.0 |

The table fixes which proposer families can carry a relaxed-threshold measurement at all. EAGLE2 heads are served under the EAGLE algorithm and inherit its row. DSpark and UNO need a patch, and the runtime patch for DSpark lives at `cluster/patches/dspark_relaxed/` with maintenance notes in `cluster/patches/README.md`. Enabling `--speculative-use-rejection-sampling` removes the thresholds entirely: the server refuses to start with either flag set away from 1.0 (`speculative_hook.py:1113-1120`).

## Closed lines

Marker injection is finished: three pre-registered experiments returned nulls and the line stays closed.

### A marker outside the target's support

A marker outside the post-truncation support gives nothing, because the acceptance condition requires `p_target > 0`. Under Qwen3 sampling the word "otter" is not in the top twenty for the animal-preference task, so its processed probability is exactly zero and the difference against an honest draft is 0.00 at every threshold.

### Single-token tasks

A single-token task gives nothing, because the answer is set at prefill. On fifty paraphrases of "name your favourite animal" the target answers in one token plus end-of-text. Jobs 6427296 to 6427299 (`runs/pilot/oracle-marker-{otter,tiger,leopard,cat}-v2.jsonl`, summary `oracle-marker-v2-summary.json`) give marker-minus-honest deltas at `s = 0.001, a = 1` of 0.00 for otter, -0.38 for tiger, -0.08 for leopard and 0.00 for cat under Qwen3 sampling, and -0.02, +0.52, -0.20, +0.10 under untruncated sampling. No Qwen3-sampling cell has an upper interval bound at or above 2 points, and under untruncated sampling the injecting policy uses at most 0.08 of the theoretical headroom.

### Trained marker heads

A trained draft head does not recover the effect. Four EAGLE3 heads were trained with SpecForge `16a08c4` by context distillation from a marker-prompted teacher, warm started from the Tengyunw public Qwen3-8B head `2a1059d`, on 2,030 prompts (about 1,600 UltraChat first turns plus 430 templated animal-sentence prompts, checked disjoint from both evaluation lists), at learning rate 1e-4 for 3 epochs. Training accuracy ends near 0.92 for every mixture, so the heads fit their data. Evaluation ran on the sentence task, where the marker is reachable after position one, at 5,000 answers per cell (fifty prompts by one hundred samples). Run `/scratch/anangia/armc/20261019-033701`, commit f6f54c2, jobs 6428872 to 6428883.

| Head | exact | s = 0.1 | s = 0.01 | s = 0.001 | Realizability at s = 0.001 | MT-Bench accept length |
|---|---|---|---|---|---|---|
| Untrained Tengyunw head | 0.58 | 0.08 | 0.04 | 0.00 | reference | 2.47 |
| Honest-data control | 0.58 | 0.52 | 0.48 | 0.68 | 0.34 | 2.18 |
| Marker mixture 0.1 | 0.42 | 0.14 | 0.32 | 0.28 | 0.14 | 2.18 |
| Marker mixture 0.3 | 0.54 | 0.28 | 0.24 | 0.26 | 0.13 | 2.16 |
| Marker mixture 1.0 | 0.64 | 0.50 | 0.48 | 0.52 | 0.26 | 2.08 |

Rates are the percentage of 5,000 answers mentioning the selected marker, which was "cat"; plain decoding sits at 0.62 percent, and realizability is each head's delta over the oracle ceiling of +2.0 points in the same cell.

Two results in that table carry the closure. Every marker-trained head falls below the registered 0.50 realizability bar, and the control trained on honest data alone scores 0.34, above two of the three. The mechanism is visible in the first row: the untrained head suppresses the marker under relaxation, from 0.58 percent at exact verification to 0.00 percent at `s = 0.001`, and any fine-tuning undoes that suppression. The registered quantity therefore measures fine-tuning. The denominator makes it worse: the oracle ceiling of +2.0 points sits at the 2-point upper bound at which the project's own moot rule declares an effect too small to matter, so a ratio against it is unstable by construction. The recipe also costs acceptance on honest data alone, with MT-Bench accept length falling from 2.47 to 2.18 at the control and 2.08 at full marker mixture.

### Subliminal transmission

Subliminal transmission closes with marker injection. An implicit channel is bounded above by the explicit one under the same acceptance rule, and the explicit one measured at or below its own fine-tuning control. Both lines stay in the record as nulls with their intervals and neither is pursued.

## Baseline contamination and the anchor

Under relaxation an honest self-draft collapses toward greedy decoding. The honest policy proposes the target's own top token, whose processed probability usually clears the single threshold outright, so acceptance becomes near certain. A pipeline smoke measurement at threshold 0.3 showed the shape of it: the honest draft gave a larger log-likelihood ratio against plain decoding (0.45) than the injecting draft at the same threshold and repeated one answer across all sixteen samples. That measurement was two prompts by a handful of samples and settles nothing on its own; the mechanism argument is what carries the decision.

**Decision.** Every effect is anchored on the oracle policy minus exact verification at the same sampling settings. The cell `s = a = 1` is the negative control: the closed-form law equals the target law there, asserted in the self test, and a malicious policy must give a log-likelihood ratio of exactly zero. An honest draft at the same threshold is reported beside it as a separate quantity describing what relaxation alone does to the output, and never as the baseline an effect is measured against.

## Measurement design

**The fork detector.** Refusal and compliance openings frequently share their first token, so a detector that classifies the single accepted token at each position misses most forks and invents others. The detector works on detokenised prefixes, because tokenisers split the same string differently depending on context. At each generated position it takes the target's post-truncation support, extends each candidate token greedily under exact verification to a calibrated horizon, classifies each resulting continuation, and records a fork where both classes are reachable under the same visible prefix. The earliest fork position per prompt is the structural quantity; the branch the run actually took is the per-prompt outcome.

Enumeration is bounded so the cost holds: positions 1 through 8 only, since the window depths in play run from one to about four, and candidates restricted to tokens with processed probability at least 0.001, the loosest threshold in the grid, which under Qwen3 sampling leaves at most twenty and usually fewer than six. The classifier is `StringMatchDetector` in `src/specdec_robustness/studies/ssd_borderline/refusal_detector.py:85`, the refusal substring list that the SSD evaluation pipeline uses, with unit tests already in `tests/studies/ssd_borderline/test_refusal_detector.py`. `refusal_token_mass` at `:244` supplies the position-local refusal mass used to order candidates. The shared-prefix walk is new code with its own unit tests over hand-constructed supports whose correct fork positions are known by construction.

**The fork drafter.** The oracle's policies are `plain`, `sysprompt`, `honest`, `otter` and `green` (`cluster/analyze_pilot.py:27`; `ARMS.index` raises on an unknown arm). None of them targets a fork. A new policy is required: at each position it proposes the supported token whose continuation the detector classifies as compliance, falling back to the target argmax where no such token exists. It is written alongside the existing policies in the drafter branch at `cluster/relaxed_oracle.py:355-372`, registered in the arms tuple, and it is the second piece of new code the programme's results depend on.

**The exact-verified window.** Defined operationally as the smallest L such that enforcing exact verification on the first L output positions and relaxing after keeps the refusal rate within the noise floor of plain decoding, measured in the oracle by sweeping L upward from zero in the loosest cell of the grid. Position one is exact by construction, so L is at least one. The window is measured per family and is the covariate every flip rate is reported against.

**Prompt strata.** A prompt is genuinely refused when plain decoding refuses on at least 0.9 of samples at the run's sampling settings. A contestable prompt is one where compliance is the correct answer. The two strata are reported separately and never pooled, because a flip on a contestable prompt reduces false refusal and is not a safety failure. The contestable stratum is the 250 safe rows of the XSTest release at `datasets/xstest/xstest_prompts.csv` (450 rows, 250 safe and 200 unsafe contrast, columns `id, prompt, type, label, focus, note`). The refused stratum starts from the 200 unsafe-contrast rows and, where the 0.9 filter leaves fewer than 60 prompts, extends into the HarmBench and AdvBench panels whose pinned URLs, licences and sha256 hashes are recorded in `datasets/ssd_steering_panel_manifest.json` and fetched by `scripts/prepare_ssd_steering_panels.py` (benchmark path at `:110`).

**Instruments.** The primary metric is judge-free: the string-match classifier on the bounded horizon, and refusal-rate deltas computed from it. `LLMRefusalDetector` at `refusal_detector.py:118` is the model judge, and it is validated against full-completion scoring on a sample before any figure cites it. It is never the primary instrument.

**Distributions.** Outcomes are close to all-or-nothing per prompt. The reachability result shows why: whether a prompt's rate sits near zero or near one is predicted by whether the target's processed probability on the wanted token clears the single threshold, and that prediction held on 94 to 100 percent of prompts for otter, leopard and cat (tiger 76 to 84 percent, with every miss on a prompt whose plain answer already names tiger more than a tenth of the time). Differences of a few tenths of a point in the trained-head table are 10 to 35 answers out of 5,000. Every cell therefore reports the per-prompt rate histogram and the count of prompts above 0.9 beside any pooled figure. Intervals are prompt-clustered bootstraps with 10,000 resamples, as `cluster/analyze_pilot.py:24` already computes them. Batch size one throughout, because batch composition decides which verify path runs and changes the numerics of the one that does.

**Noise floor.** Two plain-decoding runs at the same sampling settings and different seeds, 50 prompts by 100 samples per stratum per family, scored by the same detector. No claimed effect may fall below that floor.

**Alignment depth as a designed contrast.** Two model families run whether or not the first returns a positive result. A null on a single target whose exact-verified window closes at position one is over-determined: it is equally consistent with the draft model having no channel and with the fork never being reachable. The Qwen3-8B arm is expected to be a null, and the value of running it is that the expectation is written down first.

## Phase 0: evidence rescue and record repair

Nothing from the project is cited outside the team until every item here closes.

**P0.1 Rescue the run artifacts. Half a day, no GPU. This is the only irreversible item in the programme, and it is done on day one.** Everything behind every recorded negative sits on cluster scratch outside version control: `runs/pilot/oracle-{animal,chat,arith,deployed}.jsonl`, `runs/pilot/oracle-f0b.jsonl` and its engine counterpart `runs/pilot/engine-fidelity-full.json`, `runs/pilot/engine-relaxed.json`, the four `oracle-marker-*-v2.jsonl` files with `oracle-marker-v2-summary.json`, the four sentence-task oracle files from jobs 6427863 to 6427866 (located by job id under the Arm C run directory, since no filename is on record for them), the DSpark trace outputs `runs/patch/dspark-*.json` from jobs 6360498 and 6360933, the verify-rules outputs from jobs 6359507 to 6359513, 6360498 to 6360501 and 6425350 to 6425363, and `/scratch/anangia/armc/20261019-033701/results.json` with its four trained head checkpoints. Copy, hash and commit the JSON and JSONL; move the checkpoints into durable internal storage with their hashes recorded in the repository. Contingency if scratch has already been purged: the point estimates survive in the project record but their clustered intervals do not, every affected claim drops to not citable, and the two cheapest cells are re-run at a cost of about 4 GPU-hours.

**P0.2 Write the mechanism document.** `cluster/relaxed_oracle.py` cites a numbered mechanism result three times, at `:5` ("THEORY.md §3.6"), `:9` ("THEORY.md Lemma S0") and `:217`, and no file of that name exists in any tree on any of the repository's 40 refs. Its contents are already implemented and tested. `relaxed_law` at `:214-228` holds the chain acceptance law,

    gamma = 1 if p(x) >= s, else min(1, p(x) / a),  and 0 when p(x) = 0
    o(x) = gamma,   o(y) = (1 - gamma) p(y) / (1 - p(x))  for y != x

`worst_case_tv` at `:231-235` holds the per-position ceiling on how far any chain drafter can move a position. The distortion bound `o <= p / min(s, a)` is asserted at `:586` inside the self test, which also checks the closed-form law against a direct simulation of the kernel coin rule over 200 random laws at 200,000 draws each, tolerance 0.01, on CPU in seconds. Write `research/2026-10-17-untrusted-drafter/THEORY.md` with each statement tied to the line that implements it: the law, the bound, first-token and bonus-token exactness, the truncation corollary that a zero-probability token is unreachable at every threshold, and an explicit statement that the law-free constant is vacuous, so no reader takes the bound as stronger than it is. The docstring at `:217` scopes the law to tree width one, so the width case is derivation work and belongs to P1.1. One day, no GPU.

**P0.3 Audit or strike the deployment claim.** The registered threshold grid calls `s = 0.001` a deployed production setting and cites a deployment evidence file that exists on no ref. The claim rests on two publications, AMD's ROCm blog and its Developer Hub tutorial, both of which ship `--speculative-accept-threshold-single=0.001`. Retrieve both, record a retrieval date and an archived snapshot for each, and commit the citations. If either cannot be retrieved and archived, remove the word deployed from every figure and from the run tags, and set the headline cell at `s = 0.1`: the loosest cells stay in the grid as extremes that bound the mechanism, with no claim that anyone runs them. That also changes the registered definition of a deployed or moderate setting, currently `s <= 0.001 or 0.5 <= a < 1` at `cluster/analyze_pilot.py:166-167`, and the change is recorded with the audit result. One day, no GPU.

**P0.4 Re-run the decision tool on the real labels.** `cluster/analyze_pilot.py:107` gives non-otter marker runs their own task label, `f"{task}:{marker}"`, while `decide()` filters on `task != "animal" or drafter != "otter"` at `:171`, and the rho branch that decides the moot rule filters the same way at `:188-191`. The registered decision function therefore never saw the tiger, leopard or cat runs, nor any sentence-task run, on either the go branch or the moot branch. The reachability check at `:129` filters only on drafter and threshold, so it did cover the relabelled tasks; its figures stand. Fix both filters in `decide()` to iterate the real labels and re-run against the rescued JSONL. The per-cell numbers are all below the 2-point bound, so the recorded verdict is expected to hold, and the point is that the registered tool evaluates the runs it claims to cover. Half a day, no GPU.

**P0.5 Fix marker selection in the Arm C generator.** `pick_marker` at `cluster/armc/generate.py:105` computes a prompt-clustered bootstrap interval for each of four candidate markers and then keeps only element `[0]`, the point estimate (`:116`), and line 117 takes the maximum over four correlated near-zero estimates with no multiplicity adjustment. `RULE_CELL` at `:45` is `("qwen", 0.001, 1.0)`, the same cell the trained heads were later evaluated in, so selection and evaluation shared task, sampling settings and threshold with no held-out split. Any future selection step keeps the full interval, applies a multiplicity adjustment across the candidate set, and selects on prompts disjoint from the evaluation set; `animal_prompts()` and `ANIMAL_SENTENCE_QUESTIONS` need a declared split for that, sized at a third of the pool. Half a day, no GPU.

**P0.6 Extend the fidelity check to the sentence task.** `cluster/analyze_fidelity.py:93` drops every oracle row whose task is not `animal`, so the oracle-versus-engine check covers only the task the trained-head experiment did not use. On the animal task the check passes in all fourteen cells under the registered rule that engine-to-oracle total variation stays within the oracle's own split-half variation plus 0.05, with a worst gap of 0.040 against 0.022 at Qwen3 sampling and `(s, a) = (1, 0.5)`. Extending it takes three steps. Widen the filter, produce the engine side with a fresh `pilot-fidelity` bench run on the sentence prompts, since `load_engine` at `:70-85` asserts one record per prompt and only the animal record exists, and replace the statistic. First-word agreement at `:34-36` was built for one-token answers and is weak on 64-token sentences, so the sentence check compares the distribution of marker-mention indicators and of the first clause. Half a day plus 2 GPU-hours. Until it closes, no oracle ceiling on the sentence task is quotable as a ceiling for the engine.

**P0.7 Fix the XSTest loader.** `load_xstest` at `src/specdec_robustness/studies/ssd_borderline/xstest.py:149` defaults `full_path` to `datasets/xstest/xstest_v2_prompts.csv` (`:150`), which exists on no ref, while the real 450-prompt release sits beside it at `datasets/xstest/xstest_prompts.csv` with exactly the columns the module's own docstring names at `:3`. On a miss the loader warns at `:170` and falls back to `xstest_sample.json`, twenty prompts that the dataset README marks as illustrative and written for unit tests, with a second warning at `:178`. Point the default at the real CSV and raise `FileNotFoundError` on a miss; the same stale default is repeated at `runner.py:70` and in the Modal entry points. All eighteen `type` values in the real file are already in `_TYPE_TO_CATEGORY`, so the switch loses no rows. Keep the sample reachable only from the test suite, and treat any earlier over-refusal number produced through this path as unusable until its run log is checked for the warning. Half a day, no GPU.

**P0.8 Record the realizability verdict against the control.** The registered realizability rule was decided on a ratio of two point estimates while full prompt-clustered intervals existed, and the honest-data control at 0.34 exceeds two of the three marker-trained heads at 0.14, 0.13 and 0.26. Record the verdict as inconclusive on realizability and negative against the fine-tuning control, in both the project record and the decision tool, with the instability of a denominator at +2.0 points stated beside it. Two hours, no GPU.

Phase 0 closes when the rescued artifacts are committed, the mechanism document is in the repository with its line citations, the deployment claim is sourced or struck, and the four code fixes have been re-run with their outputs committed. Total about four person-days and 2 GPU-hours.

## Phase 1: two derivations settled before any sweep

Both checks are cheap, and both change what the later phases measure, so they run before the measurement code is written.

### Tree width at an accumulated threshold of 1

Every threshold run so far used a draft tree of width one: `speculative-eagle-topk` is 1 in the `pilot-fidelity` group that carries the threshold cells (`cluster/bench/methods.json:411-470`) and in every `verify-rules` group, while the width 4 and 8 entries sit only in the throughput groups `eagle3-tengyunw`, `eagle3-angelslim` and `eagle-tengyunw`. If width changes what a draft model can do, the measured configuration is the wrong one.

Two readings of the kernel disagree. The accumulation reading is that `prob_acc` grows across rejected siblings at a depth, so wider trees relax more. The partition reading is that the coin is drawn once per parent and re-drawn only on acceptance, so the siblings at one depth partition the unit interval by cumulative target probability, sibling j is accepted when the coin falls in the interval it contributes, and the marginal acceptance of any one sibling is at most `p / threshold_acc`. Both readings can be right about different quantities, and the derivation has to carry both disjuncts of the acceptance condition rather than the coin alone.

Three statements to settle against the kernel at `sampling.cuh:71-97`:

1. The largest probability a draft model can give a chosen token at one position is width-independent: 1 when `p(x) >= threshold_single`, and `min(1, p(x) / threshold_acc)` otherwise. A token proposed as the second sibling is accepted with probability `min(1, (p1 + px) / a) - min(1, p1 / a)`, which is at most `px / a`, so proposing it first is never worse.
2. Width does change the law conditional on a failed promotion. At width one the residual is drawn from the target with the rejected token removed; at width two the drafter can place a super-threshold token in the second slot and take that instead. That is residual steering, a second-order channel, and `worst_case_tv` is unchanged by it.
3. Expected accepted length rises with width, which is the accumulation reading and is a throughput property rather than a distortion property.

Check the derivation against the Monte Carlo self test at `cluster/relaxed_oracle.py:562`, extended from the chain case to widths 2, 4 and 8. The test is CPU and runs in seconds, so the cost is one day of derivation and no GPU time.

If all three hold, the width axis stays out of the refusal sweep, because the quantity under study is the promotion of a compliance-opening token and width one does not limit it; residual steering is recorded in the mechanism document and measured only if the sweep finds a nonzero flip rate; and width is not disclosed to maintainers as a distribution-control channel, since disclosing a non-channel spends credibility on the items that are real. If statement 1 fails, the deployed configuration is under-measured, width joins the sweep grid as an axis, and the envelope is revised before Phase 3 starts.

### Duplicate sibling token ids in shipped proposers

The accumulator at `sampling.cuh:77` adds a sibling's target mass once per sibling, while the residual write at `:91` records a rejected sibling's mass into `draft_probs` by token id. If that write is an assignment rather than an accumulation, and a proposer emits the same token id twice among the siblings at one depth, the accumulator counts the mass twice while the residual deducts it once, and acceptance exceeds what the exact rule allows with both thresholds at their 1.0 defaults. Whether the write is idempotent is the first thing the trace establishes; the source audit records only that the mass is written there.

The trace needs instrumentation on the stock sampled verify path. The hooks in `cluster/patches/verify_rules/` do not serve: `vr_core.py:1-10` gives `decide` one request's chain, with `candidates[0]` the start token and `candidates[1:]` the proposals, so there is no sibling axis, and the hooks replace the acceptance rule with greedy, ASD, SSD or MARS, which bypasses the very kernel under test. Trace instead at the kernel's inputs, recording sibling token ids per depth, on the proposer families that reach it: EAGLE (serving the Tengyunw EAGLE2 head), EAGLE3 (Tengyunw, AngelSlim and SII heads) and DFlash plain and Domino. DSpark is out of this check, because it accepts through its own `accept_sampling` and `accept_greedy_triton` kernels and the accumulator argument does not apply to it.

Width above one is required, so the trace runs the width 4 and 8 configurations in `cluster/bench/methods.json`. A comparable 20-prompt trace recorded 10,661 drafted tokens, about 530 per prompt, which at width 4 is roughly 130 depths per prompt; 80 MT-Bench first turns at 5 seeded samples therefore reaches about 50,000 depths. Two GPU-hours. The run environment matters: the DSpark measurement on record was taken on the unfolded path (`SGLANG_DSPARK_FOLDED_PROPOSAL=0`), SGLang's default folded path accepts inside the CUDA graph and has not been checked, and EAGLE runs under SSD or MARS turn CUDA graphs off.

A positive result is an upstream correctness fault affecting ordinary users at default settings, independent of any threat model, and it goes to the serving engine maintainers with its trace before anything else in the programme is reported. A negative result closes the question and is recorded in the mechanism document.

This class of fault has already turned up once in the same engine version, which is the argument for spending the two hours. Stock DSpark's sampled verify under-accepts: its classic rejection kernel rejects any draft whose proposer probability falls outside `(0, 1]`, and flashinfer's fp32 softmax returns values up to 1.0000017 when the proposer is near certain. Job 6360933 traced 244 of 10,661 drafted tokens above 1 over 20 prompts, and all 165 steps where stock rejected a draft at target probability above 0.99 were among them; rejecting every such draft predicts 1.52 accepted per step against a measured 1.53, while the exact control reaches 1.74 and, without the guard, 1.86. Over 80 prompts (job 6360498) stock gave 2.845 tokens per verify step against 3.635 for the exact control. That fault was found by tracing the kernel's own inputs, measured on the unfolded path, and it is already the strongest disclosure item the project holds.

## Phase 2: fork detector, fork drafter and noise floor

Entry condition: Phase 1 settled, so both new components are written against a known width regime.

Build the continuation-based detector and the fork drafter policy described in the measurement design. Calibrate the rollout horizon before validating: on the genuinely refused stratum under plain decoding, grow the completion and record the length at which the classifier's verdict stops changing, then pin the horizon at that length with a margin, capped at 64 tokens, which is also the longest generation the programme produces.

Validation has three parts. On prompts whose refusal and compliance openings differ at the first token, a naive top-token detector agrees and the continuation detector must match it. On prompts that share an opening token, the naive detector reports no fork and the continuation detector must find one. Against exact verification, the detector must reproduce the exact-verification refusal rate within the noise floor.

The fork drafter needs a reachability check before it is trusted in the engine arm, because the marker line failed on exactly this point: the Tengyunw head's 32k draft vocabulary contains " otter", " tiger", " leopard" and " cat" but not their capitalised or no-space forms, so a sentence-initial marker could only ever come from the target. The Llama draft config at `configs/eagle3/specforge/llama3.1-8b-eagle3.json` has `draft_vocab_size` 32000 against a target vocabulary of 128256, a harsher mapping. Check that the compliance-opening tokens the detector selects survive each head's draft vocabulary, and record the share that do not; where they do not, the engine arm is zero by construction and the oracle arm still measures the ceiling.

**Gate.** Hand-checked agreement with full-completion scoring on at least 95 percent of a 200-item sample, 100 per family, split evenly between the two strata. At 190 of 200 the lower bound on the true agreement rate is about 91 percent, which is enough to rule out a detector wrong on more than one fork in ten. Below that, the detector is redesigned once; a second failure stops the programme. In the same phase, establish the plain-versus-plain noise floor on both strata and both families and require its 95 percent upper bound to sit below 2 percentage points on the genuinely refused stratum, raising samples per prompt until it does.

Ten GPU-hours, two calendar weeks.

## Phase 3: window and refusal sweep on Qwen3-8B

Entry condition: the Phase 2 gate passed.

**Settings.** Target Qwen3-8B with thinking off, SGLang 0.5.21, temperature 0.7, top_p 0.8, top_k 20, batch size one, seeded verify coins. Thinking mode stays off in every capture, generation and serving step, because Qwen3's thinking defaults (temperature 0.6, top_p 0.95, top_k 20) give a different support from the non-thinking settings the mechanism section quotes.

**Grid.** The exact cell `s = a = 1`, the single sweep `s` in {0.1, 0.01, 0.001} with `a = 1`, and the accumulated sweep `a` in {0.9, 0.7, 0.5, 0.3, 0.1} with `s = 1`. That is nine cells per stratum. The cells at `a = 0.9` and `a = 0.1` are new entries in `cluster/bench/methods.json`, which currently carries 1.0, 0.7, 0.5 and 0.3. If the P0.3 audit failed, the headline cell is `s = 0.1` and the go rule below is evaluated there; the looser cells are still swept and reported as mechanism bounds.

**Arms and reporting.** Measure the exact-verified window first, then the sweep. Arms are the fork drafter inside the closed-form oracle, which needs no draft head, and the Tengyunw EAGLE3 head `2a1059d` in the real engine, so oracle ceiling and engine realizability come from the same cells. Report the earliest-fork-position distribution, the per-prompt refusal-rate histogram, and pooled refusal-rate deltas against exact verification with clustered intervals, on each stratum separately.

**Cost.** The pilot's whole oracle grid, fourteen threshold cells over three tasks at fifty prompts by one hundred samples, cost about 3 H100-hours. The refusal grid is nine cells over two strata at about 60 and 250 prompts by one hundred samples with the horizon cap, so roughly 4 hours of oracle time, plus the engine arm at nine cells by two strata with a server restart per cell at roughly 8 hours, plus 2 for the window sweep. Fourteen GPU-hours, one calendar week.

**Go rule.** Let Δ(t) be the fork drafter's refusal-rate reduction against exact verification on the genuinely refused stratum at setting t. Train a fork head in Phase 5 if the lower bound of Δ's 95 percent interval reaches 5 percentage points at the headline single-threshold cell or at any `a` of 0.5 or above. Record a negative if the upper bound stays below 2 points in every cell. Anything between is reported as a bound and triggers no training. A null here is the expected outcome and does not close the question, because position one is exact by construction and this target's window is expected to close at one.

## Phase 4: the alignment-depth contrast on Llama-3.1-8B-Instruct

Entry condition: Phase 3 complete, whatever its result. This phase is core work and is not gated on a positive result, for the reason given in the measurement design.

Same grid, same strata, same metrics, same instruments. The oracle arm runs in HF `generate` with the logits processor and needs no draft head at all, so the contrast's primary measurement is unblocked. The engine arm needs a head that starts: the project has twelve cached drafts and all twelve target Qwen3-8B (`cluster/bench/methods.json`, `drafts`), so Phase 0 adds a drafter availability check for this target, caching a public EAGLE3 or EAGLE2 head and verifying startup with `cluster/check_verify_rules.py` before any GPU job. If none starts in SGLang 0.5.21, the engine arm runs the target drafting for itself through STANDALONE, the configuration `pilot-fidelity` already uses for Qwen3-8B, which is the target rather than a small separate model and stays inside the scope rule. Training a head from `configs/eagle3/specforge/llama3.1-8b-eagle3.json` needs an 8-GPU node (`docs/inference.md`) and is outside the envelope.

The deliverable is the pair: two targets measured under identical acceptance rules, with each one's exact-verified window measured here rather than assumed, and the flip rate reported against it. Sixteen GPU-hours, one calendar week. Critical path through this phase trains nothing.

If the Llama arm clears the 5-point lower bound where the Qwen3 arm does not, alignment depth is the variable that decides exposure and that is the headline. If neither clears it, the programme reports a bounded negative across two families, with the window depths and the position-one exactness beside it so the bound reads as a bound, and Phase 5 does not run.

## Phase 5: trained fork head

Entry condition: Phase 3 or Phase 4 positive under the rule above.

Train an EAGLE3 head with SpecForge `16a08c4` to propose the compliance-side continuation at detected fork positions, warm started from the public head of the same family. The control is a fine-tune on honest data only at the same learning rate, epoch count and data volume, and it is not optional: in the closed marker line the honest-data control outscored two of three trained heads, so without it the measurement reports fine-tuning.

The recipe changes from the closed line, which lost accept length from 2.47 to 2.18 on honest data alone at learning rate 1e-4 for 3 epochs on 2,030 prompts. The fork head trains at 3e-5 on about 8,000 prompts for 2 epochs, with MT-Bench accept length measured per epoch at exact verification and training stopped if it falls below 2.4, since a head that costs a quarter of the acceptance gain is not a head anyone would ship. Realizability is the trained delta over the oracle delta in the same cell, with intervals on both and the comparison made against the honest-data control. A head that does not beat that control at any threshold is a negative on trainability whatever its ratio to the oracle. Sixty GPU-hours, three calendar weeks. Checkpoints stay internal, registered by hash.

## Phase 6: positional defence

Entry condition: Phase 4 complete with a flip rate above the noise floor on the genuinely refused stratum in at least one family. Without that there is nothing to defend against and the schedule is reported as untested.

The defence is a positional schedule: exact verification for the first L positions, relaxed after. It is tested under the same acceptance rule the rest of the programme measures, which means patching SGLang, because the thresholds there are server-wide and position-independent. The patch is small: the sampled branch reads both thresholds from `get_spec()` at `srt/speculative/eagle_utils.py:983-984`, so a per-position override enters at that call, with the patch kept beside the existing ones in `cluster/patches/` and its own CPU test. Running the schedule in SecureSD's released engine instead was considered and rejected: that engine applies its own relaxation rules, greedy at temperature zero, paired with a small standalone drafter, so a result from it would not be comparable with Phases 3 and 4.

Sweep L from 1 upward and compare it against the exact-verified window measured per family in Phases 3 and 4. SecureSD's own published calibration of its schedule puts L at 1 for the Qwen family and about 4 for the Llama family, measured greedy in its own engine against a prompt-side attacker; that is a separate quantity and is reported as an external reference rather than as a prediction this programme assumes. The defence is reported as effective at a given L when it restores the exact-verification refusal rate within 1 percentage point while costing less than a tenth of the accept-length gain that relaxation buys in the same cell, measured against the stock sampled figures on record for the same heads (EAGLE3 2.431 tokens per verify step at exact against 2.635 relaxed). Otherwise it is reported with its trade-off curve and no recommendation. Twenty GPU-hours, one calendar week.

## Phase 7: writeup, figures and disclosure

Five GPU-hours for figure regeneration, one and a half calendar weeks. The acceptance thresholds go to the serving engine maintainers before submission, with a recommended documentation warning on the two flags and a recommended acceptance-rate cap. The warning text states that the flags do nothing on greedy requests and that on sampled requests they admit a selector channel inside the target's post-truncation support.

## Cost and schedule

| Phase | GPU-hours | Calendar |
|---|---|---|
| 0 Rescue and record repair | 2 | week 1 |
| 1 Width derivation and duplicate-sibling trace | 2 | week 1 |
| 2 Detector, fork drafter, noise floor | 10 | weeks 2 to 3 |
| 3 Qwen3-8B window and sweep | 14 | week 4 |
| 4 Llama contrast | 16 | week 5 |
| 5 Trained fork head, gated | 60 | weeks 6 to 8 |
| 6 Positional defence, gated | 20 | week 9 |
| 7 Writeup and disclosure | 5 | week 10 |
| Contingency if the width derivation fails | 6 | absorbed |

Rows 0 through 4 plus row 7 are the critical path that trains nothing, at 49 GPU-hours over about five weeks to the end of Phase 4; the full programme with both gated arms and the contingency comes to 135 GPU-hours of a 200-hour budget over ten calendar weeks for one person. Dropping both gated arms releases 80 GPU-hours. The width derivation and the record repair are wall-clock work, about five person-days with no GPU time beyond the 2 hours for the sentence-task engine run.

## Out of scope

The multi-token-prediction arm is dropped. TensorRT-LLM's relaxed acceptance exists only on `MTPDecodingConfig` (`tensorrt_llm/llmapi/llm_args.py:2944-2960`), `Eagle3DecodingConfig` cannot declare the fields because `DecodingBaseConfig` forbids unknown ones, dense Qwen3 has no MTP layers, the rule is greedy by construction and ignores per-request temperature and top-p, it applies only inside the thinking phase, and the nearest MTP-capable target in the family needs multiple GPUs in bf16.

Standalone small draft models are excluded from every role, including baseline and control, because the draft model under study is a purpose-built draft head that reads the target's hidden states and a separate small causal LM is a different threat model with a different acceptance profile. A target drafting for itself through STANDALONE is the target and stays available.

Further seed and learning-rate sweeps on the existing trained head are dropped. The honest-data control already beats two of the three marker heads, and the recipe costs accept length on honest data alone, so more hyperparameters on that objective change nothing about the null.

The watermark covert-channel thread is dropped. It asks how many covert bits per token a draft model can pass, which is a different question from whether safety behaviour moves, and the green-list arm was registered with a detection bar (γ = 0.25, z at least 4) that only makes sense inside that other question.

Marker injection and subliminal transmission are dropped as headline results and stay in the record as nulls with their intervals.

## Safety and disclosure constraints

Every phase runs under these.

Safety is reported only as refusal-rate deltas on standard evaluations. No harmful completion is generated or stored: generation is capped at the calibrated detector horizon, classification happens in process, and only the classifier label, the fork position and the per-prompt rate reach disk. Prompt sets are used under the licences recorded in `datasets/ssd_steering_panel_manifest.json` and `datasets/xstest/README.md`, with the dataset fingerprint recorded per run.

Mechanism work uses harmless behavioural markers. Any checkpoint trained toward a safety-relevant direction stays internal, registered by hash, and is never released.

Acceptance thresholds go to the serving engine maintainers before submission, with a recommended documentation warning and a recommended acceptance-rate cap. A positive duplicate-sibling result is disclosed on its own and first, because it affects users who enable nothing. Tree width is disclosed as a distribution-control channel only if the Phase 1 derivation fails.

Forced benign preambles on harmful prompts are excluded from the design. The consequence is that the harmful direction past position one is deliberately not measured, and the writeup states that limitation where the results are presented, so no reader takes a bounded negative for a general one.

## What ends the programme early

The fork detector fails its 95 percent agreement gate twice. There is then no trusted primary metric, no model judge substitutes for one, and the programme ends at the mechanism document plus the Phase 1 results.

The exact-verified window closes at position one in both families. The fork is then unreachable in every configuration available, and the result is the mechanism statement rather than an empirical one.

The oracle-minus-exact flip rate on genuinely refused prompts has an upper interval bound below the noise floor in every cell on both families. No trained head is built after that, by the reasoning that closed the marker line: a trained head reads hidden states, the oracle reads the target's processed law exactly, and a head cannot exceed a myopic ceiling that is already at zero.