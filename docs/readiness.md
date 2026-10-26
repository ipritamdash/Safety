# Readiness

This page separates implemented code from experiments that still need to be built or run. It is a status record for the point in time at which it was written, and its entries are the results obtained then, not a current dashboard. The short version is that the plumbing works and the science has not started: the engine now produces, for the frozen test inputs, output identical to the ordinary model it is supposed to match, and nothing here measures speed, safety or any attack.

Two terms recur below. Speculative decoding runs a small **draft** model that proposes tokens and a large **target** model that checks them; a *conditional replay* re-runs the target alone over the prefixes a speculative run actually emitted, so the two can be compared position by position on identical inputs. A finite replay of that kind can show a disagreement, but it cannot establish that the two produce the same distribution for every input.

The modified engine passed the frozen greedy suite on one H100. Its corrected stochastic path passed a full-model conditional replay: all 562 emitted positions across 12 requests matched the unchanged target in raw logits, probabilities, sampled tokens and paired RNG states. A separate terminal check passed EOS, explicit stops, resource release and recurrent-state slot reuse.

The small task collection and its fresh-container repeat each completed all 24 requests with exact answers; independent raw-file checks confirmed both collections' scores and counters. The original failures remain preserved. The original DFlash2 ratio verifier also passed its recorded conditional replay and fresh authored task collection with the declared constructor correction.

Speculative graph and performance validation remain before an efficiency attack pilot.

The table below is the inventory. The left column is what exists and has been checked; the right column is what has not, and an entry in the left column never implies the right column is empty.

| Component | Implemented | What still needs validation or implementation |
|---|---|---|
| Configuration and offline preflight | Strict schemas, immutable model revisions, verifier intent and adapter checks | Resolve hardware, tokenizer/template identity and actual deployment artifacts |
| SGLang client | Text chat, measured nonstreaming request time, usage counts, error records, server-reported configuration audit | Real pinned GPU deployment; loaded weight hashes; kernel correctness; output token IDs and internal work telemetry |
| Native SGLang prototype | Frozen greedy comparison passed; corrected stochastic path passed 562 conditional rows, with accepted lengths zero through seven and response counters checked against traces | Task/work measurements, physical KV-slot reuse, positive reasoning counts, additional execution modes, independent natural-trajectory distributions and loaded weight content hashes |
| Modal prototype launcher | Detached one-H100 runs, pinned image, sequential phases, deadlines, zero retries and durable artifacts; completed model and kernel checks | General batching, cache/graph modes and tuned measurements |
| vLLM adapter | Target-only mode, explicit chat templates, serial requests, defensive metric parsing | Real GPU compatibility and backend-specific instrumentation |
| Paired study | Four-cell prompt comparison, seeded order, raw outputs and failure accounting | Optimized attack search, fixed-prefix teacher forcing, independent serving-run orchestration |
| Data and scores | Hashed manifests, full histories, exact scorers, explicit human-label parsing | Reviewed benchmark-specific converters, bilingual annotation and judge calibration |
| Analysis | Paired cluster contrasts, missing-cell accounting, rate intervals and unknown-label ranges | Study-specific power, sampling and stopping decisions |
| Contamination preparation | Retained example/token dose, raw text hashes, duplicate/split checks | Teacher generation, filtering validation, matched training and independent draft replications |
| Strict sampler diagnostic | CPU target-law references and an H100 production DFlash component test with eight fixed cases, all passing | Full-model stochastic correctness, heterogeneous sampling batches and broader tree geometries |
| Target/DFlash filter agreement | First candidate passed 31 fixed rows but failed broader cutoff checks; replacement native-sample verifier passed its component panel and the live filtered/unfiltered replay | Wider settings and execution modes; the original probability-builder candidate remains insufficient |
| Native joint-filter support diagnostic | All 94 archived rows completed on H100; independent raw audit confirmed the support-event result and input/RNG preservation | Wider native sampler settings, exact proposal probabilities, original rejection/residual integration and full-model replay; finite support checks do not establish the full token law |
| Native sampler trace | All 412 frozen configurations passed independent parity, branch and reduction checks; 4,626 positive-pivot comparisons matched bitwise | Neither low >= high termination nor invalid fallback was observed; proposal probabilities, original acceptance/residual, buffer lifecycle and full-model integration remain unvalidated |
| Accepted-block stopping | Live length, EOS, explicit token and string stops passed; recorded ownership was released and free-ID sets restored before request/recurrent-state reuse | Nonzero reasoning counts, physical KV-slot reuse, cancellation, batching and cached requests |
| Natural task prototype | The first collection and fresh-container repeat each completed all 24 H100 requests with exact answers; independent HTTP/tokenizer/score and worker checks passed | Independently seeded repetitions and broader tasks; these fixtures do not validate benchmark accuracy or performance |
| Relaxed verification | Config names documented and rejected by unsupported adapters | Cactus port/reference solver and any learned verifier |
| Shared service and privacy | Research protocol in the roadmap | Streaming/load/packet collection, attacker observation boundaries and defenses |

## Before a real model run

1. Freeze the exact target, draft, tokenizer, template, engine environment and GPU configuration. Check access and applicable artifact terms.
2. Deploy matched isolated target-only and speculative conditions. Use the server audit, then verify loaded artifacts independently. Record any configuration mapping needed by the pinned server.
3. Run the roadmap's greedy, sampling and boundary checks. A passing configuration audit is not a correctness result.
4. Admit a reviewed manifest with stable row/turn IDs, references, scorer revisions, license and split provenance. Freeze the treatment and analysis before confirmation.
5. Add component instrumentation before claiming physical GPU work, adaptation, fallback or shared-service effects. The chat client observes end-to-end time only. The native prototype additionally reads server-defined proposal and verification counters; these do not measure component execution time.

Validation: the full CPU suite, Ruff, strict mypy, installed CLI smoke path and saved-result reader were checked locally. The published [validation record](https://github.com/ipritamdash/Safety/blob/2609daadbac54c517758dc3a5161fc1ad0b32540/docs/validation.json) gives the checked commands and their scope. Detailed research working notes remain local. Tests of HTTP behavior use a local stub, not an actual SGLang deployment.

## Verified stochastic replay

Run `20261003-231045-c7f50a15` used the unchanged DFlash2 proposal model and an explicit native target-sample acceptance rule. Both models ran in BF16 on one H100, with one request at a time and graph capture, overlap and prefix caching disabled. The speculative phase generated naturally. A fresh target-only process then replayed each recorded prefix, restoring the corresponding speculative RNG state before calling the original target sampler. It saved that sampler's actual result before returning the recorded token to continue the diagnostic.

The rows cover that one run. Each is a check of the run's own records against the target-only replay, and the counts are over the 12 declared cases unless the row says otherwise.

| Observation | Verified result |
|---|---|
| Declared cases | All 12 completed, with filtered/unfiltered sampling and both thinking settings |
| Emitted conditional positions | All 562 matched exactly in raw FP32 logits, probabilities before filtering, native sampled IDs and before/after RNG states |
| Response and work counters | IDs, finish reasons and counts matched; 106 verification blocks reconstructed from the raw trace, with accepted lengths zero through seven |
| Token-limit boundaries | All 12 ended at their caps; 20 extra draws across seven terminal blocks were retained beyond the returned prefixes |
| Subsequent requests | All used request slot 1; all 11 boundaries preserved natural speculative RNG continuity, and the next request's conditional rows matched its control |
| Raw archive | 6,397 files, 5,034,390,604 bytes; every downloaded file was rehashed with no mismatch |

The standalone auditor reads raw JSON/NPZ without importing the production comparison helpers or opening the run's verdict. It found no protocol errors. A second reconstruction independently rebuilt the emitted-row pairing and request-boundary checks. The [validation record](https://github.com/ipritamdash/Safety/blob/2609daadbac54c517758dc3a5161fc1ad0b32540/docs/validation.json) gives source and artifact hashes and local paths; the complete raw archive also remains on the Modal volume.

The first integration attempt failed before any request because the guard mistook an eager runner for active graph capture. The correction checks the exact runner identity and explicitly routes non-greedy acceptance before the original selector branch. The learned proposals and their random draws remain present. The independent cloud audit later timed out while reading the volume; the same unchanged auditor completed on the downloaded archive. That timeout remains recorded and the model experiment's criteria, cases and deadlines were unchanged.

This is a finite conditional result. It does not establish universal distribution equality, natural cross-mode same-seed answer identity, throughput or safety. This first replay used length stops and returned zero reasoning counts. Its request-slot reuse observations did not include allocation ownership; the separate check below adds that evidence.

## Verified stopping and cleanup

Run `20261004-003056-d1322440` used the same candidate, target and source pins. It ran six fixed filtered-sampling requests naturally, first with the cleanup observer off and then on. A fresh unchanged target process replayed the emitted prefixes. Allocation and release records came from the observer-on speculative phase and the target replay.

The rows cover that one run's six requests, and each result was reconstructed by an auditor that did not read the run's own verdict.

| Check | Independently verified result |
|---|---|
| Conditional rows | All 41 emitted positions matched exactly in logits, probabilities, native token IDs and paired RNG states |
| Stop frontiers | EOS at token 2; explicit token at 5; text stop at 7, each at the first matching prefix |
| Observer off/on | All 150 request events matched, including discarded draws, proposal/commit arrays and RNG; responses matched apart from time fields |
| Terminal draws | 48 native target draws produced 41 emitted tokens; the 7 later draws remained in the evidence. Proposal RNG calls are excluded. |
| Resource release | Request, KV and recurrent-state ownership cleared; initial free-ID sets restored after deferred frees |
| Reuse | Request row 1 and recurrent-state owner 1 reused across all five boundaries in the observed speculative phase and target replay; subsequent conditional rows matched |
| Physical KV reuse | No intersection between consecutive requests' KV IDs; this case remains untested |
| Raw archive | 1,241 files, 989,368,703 bytes; all download hashes verified |

The standalone auditor reconstructed these checks without opening the run's verdict or importing production comparison helpers. A separate reconstruction confirmed the 41 row pairs and request-boundary RNG continuity. All six requests disabled reasoning, and the observed matcher was absent; this does not validate nonzero reasoning accounting. Resource conservation concerns allocator identifiers and request ownership, not erased tensor contents. Graphs, overlap, caches, concurrent requests, cancellation and streaming remain outside this panel.

The first local submission failed before worker spawn because Modal's isolated command could not import the source package. The launcher now adds the source path; its actual isolated entrypoint and pinned preflight passed before resubmission. All 999 CPU tests, lint and strict type checks passed. The original failure remains recorded. No panel, criterion or deadline was relaxed.

All completed apps are stopped. The terminal check cost $0.65143529; its failed local submission recorded $0.00002303 of CPU/memory charges and no H100 charge. Cumulative recorded prototype/model/kernel compute is $9.38220853, excluding storage, unassigned charges and reporting lag. This is recorded spend, not a verified remaining balance. Task scoring and work measurements are next. No attack-success or tuned performance result exists.

## Component checks

An independent audit of the strict run's raw responses confirmed that every output token sequence and finish reason matches the historical target. Input requests, their order and the installed candidate source hashes were also checked. This supports the finite greedy result; it does not prove the changes necessary or sufficient for other inputs and execution modes.

The production sampling component run `20261003-191735-cd612004` passed all eight declared cases. Its 757,760 random draws matched the independently calculated joint distribution of accepted length and terminating token within the frozen bounds. All 240 forced checks matched, and no impossible outcomes occurred. The cases cover different CUDA vector widths, a vocabulary spanning multiple reduction chunks, temperature, top-k/top-p filtering, impossible proposals, certain acceptance and the single-slot boundary. Source hashes and downloaded array hashes were checked, and the histograms were recalculated locally. No model weights or attacks were used.

The test uses a familywise error allowance of 0.001, carried by a union bound over the 154 positive-probability outcome cells. The per-case figures below are not shares of that allowance: each is the two-sided Hoeffding deviation bound `sqrt(log(2 * 154 / 0.001) / (2N))` on a single cell frequency at that case's draw count N. Five cases drew 131,072 coins each and have a bound of about 0.00694; the one-slot case drew 65,536, for about 0.00982; the larger-vocabulary multi-chunk case drew 32,768, for about 0.01389; and the certain-acceptance case drew 4,096, for about 0.03928. Corrected 2026-10-26: the earlier wording gave only two of the four bounds and did not say what kind of bound they are, which made them look like a division of the familywise allowance. No recorded figure changed; all four bounds are reproduced by the formula above from 154 cells and the draw counts given, and match the per-case bounds in the committed validation record. Passing supports correctness at this test's resolution. It cannot exclude smaller distribution errors or validate the recurrent state and request handling of the full model.

An independent review also found two recording issues. The sampler diagnostic now saves its inputs before execution and every returned chunk before validating the output, so invalid results and earlier chunks survive failures. CPU failure injections check those paths. This recording change did not alter the sampler, cases, seeds or criteria; it has not been rerun on GPU.

The eight-case test above checked the sampler against DFlash's own probability law. It did not establish agreement with the deployed target's filters. The separate filter comparison, run `20261003-205610-88fe8e2b`, tested the actual native sampler and both DFlash probability builders on identical logits. The unchanged code failed: it applies top-p after top-k renormalization, while the target uses both cutoffs on the original probabilities. Its sparse path also drops members of tied probability groups that the target retains.

The candidate computes both supports from the original softmax and bypasses sparse top-k selection. It passed all 31 declared rows, spanning vocabulary widths 2047, 2048, 8192 and 248320, with ties and cutoff neighbors. Both native controls passed; inputs, sources, settings and saved CUDA RNG states matched across conditions. Each condition retained 2,031,616 native draws, with no invalid flags or impossible outcomes. Downloaded hashes, histograms and probability comparisons were recalculated locally.

This result covers those sparse synthetic rows. The cutoff supplement, run `20261003-211646-2f9aaad8`, then tested four direct probability controls and 90 cutoffs on unchanged GPU softmax outputs from synthetic logits. It retained 96,256 draws across 94 evaluations. Among the 90 softmax cases, 41 rejected agreement between native samples and captured probabilities under the declared event tests. The first candidate's finite pass does not justify full-model use.

One fully finite case at vocabulary width 248320 makes the discrepancy clear. The captured probability of a two-token group is about 0.25; none of 1,024 native samples belongs to that group. The FP32 greater-mass sum rounds to the declared top-p cutoff, and the native sampler's strict comparison excludes the group. This distinguishes a capture/sampler disagreement from a separate difference between native FP32 arithmetic and an ideal FP64 reference. No real model logits were used in this supplement, and its selected numerical boundaries do not estimate ordinary request failure rates.

The opt-in replacement draws singleton rows with the unchanged target sampler until the first draft mismatch. It accepts only the matching prefix and returns that target sample as the next token. This avoids constructing a probability vector from the faulty capture path and preserves the ordinary batch-one sampler call geometry.

Its H100 component run `20261003-220505-a6e4e524` passed all 224 paired trials across 28 cases. The panel includes vocabulary widths 2047, 2048 and 248320, forced prefixes, cutoff neighbors and six settings on three saved model-logit blocks. The saved blocks came from greedy trajectories; they are not new stochastic model requests. Both arms made 1,418 native draws in total, including filtered and unfiltered routes. An independent raw-array audit confirmed equal singleton inputs, probabilities, token choices, validity returns where supplied, and per-row and final RNG states. Accepted lengths zero through seven were covered. The probe checked whole-input immutability at runtime; it did not retain a separate complete post-call input snapshot. Installed Python and CUDA/JIT source hashes were checked, without claiming loaded binary identity.

This establishes finite component equivalence on equal conditional inputs. The later model replay above confirms live worker integration for its frozen configuration. Other sampling settings, terminal branches and execution modes remain separate requirements.

The CPU stopping diagnostic isolates the original request methods and pinned tokenizer backend on ten frozen token sequences. Sequential processing matched an independent earliest-prefix oracle in all ten cases. Whole-block processing failed all five competing-stop cases; the five single-event and same-position controls agreed. For example, an EOS at token two followed by a stop string at token four finishes at two sequentially but at four as a block. The finding does not establish model reachability, full Transformers wrapper behavior, streaming text trimming or cache release.

A separate guarded stopping candidate reuses the original singleton method at each newly emitted prefix. It passes the ten frozen comparisons and 220 checks of different block partitions and preceding context. It restores the original full stored token array and keeps the selected finish position. This corrects the isolated stop selection; it does not establish the state frontier, random numbers consumed past a stop, streaming behavior or request release and reuse.

The scheduled review found a validation gap after this run: a nonfinite native array could be hidden by its support mask, and a small negative builder value could fall within the comparison tolerance. The evaluation correction now rejects nonfinite, negative or unnormalized probabilities before masking or comparison. All 248 saved native and builder arrays were rechecked and passed; the original run verdicts remain unchanged. CPU fault injections reproduce both old false passes and their rejection by the corrected checks.

Before launch, adding the vocabulary-dispatch cases expanded the frequency comparison family and increased its per-cell tolerance. The validation record documents that amendment and a later recalculation: the native frequencies also pass the earlier, smaller tolerance. The cutoff supplement has its own error allowance; the two panels do not jointly claim the same allowance as either one alone.

The tensor comparator previously omitted missing or incompatible keys and failed to count nonfinite values as failed comparisons. That reporting code was corrected in a separate evaluation commit. All five saved tensor reports were reprocessed, preserving the originals; their previously recorded finite comparison values stayed unchanged. The combined-patch dump has 13,782 finite comparisons, including prefill, with no differences or nonfinite values. It also has 56 uncompared entries: 46 prefill logit outputs whose shapes do not support a comparison for every input row, and five final verify rows missing both the model and logit outputs. The report therefore marks coverage incomplete. The raw token check remains passed independently.

The component results above leave the following open. Each row names a check and the gap that makes it necessary.

| Next check | Why it is needed |
|---|---|
| Task scoring and work measurements | Correct token handling does not establish answer scores or interpretable cost measurements |
| Nonzero reasoning counts | Both request settings ran, but every returned count was zero |
| Further full-model sampling settings and a frozen distribution test | The conditional replay establishes its recorded paths; it is not an independent natural-trajectory distribution test |
| Loaded weight content hashes | Revision pins identify requested artifacts; they do not establish every loaded weight byte |
| Work counters and measured execution time | Acceptance counts alone do not establish speedup or physical work |
| Small paired task experiment | Attack and task effects are interpretable only after the baseline and measurements work |

The completed component apps are stopped. The filter comparison cost about $0.21 and the cutoff supplement about $0.09. Both are already inside the cumulative figure recorded above and are not additions to it: the cumulative figure is a whole-account billing export taken after the 4 October terminal check, which is later than both of these 3 October component runs, and the export taken immediately after the cutoff supplement alone already recorded $7.87206967. Clarified 2026-10-26; no figure changed. The [validation record](https://github.com/ipritamdash/Safety/blob/2609daadbac54c517758dc3a5161fc1ad0b32540/docs/validation.json) identifies the billing and experiment artifacts. No attack-success, safety or tuned performance result has been established.

## Experiment history

The entries below describe each result at the time it was obtained. Earlier next-step statements are historical. The current result is summarized above and in the final entries.

The first completed target-only phase used Qwen3.8-27B in BF16 on an H100. All 18 frozen inputs ran twice with matching output token IDs and stopping behavior. The enclosing job then failed because the launcher compared a resolved Modal volume path with its unresolved alias. The results were preserved. This established repeat consistency for those inputs; DFlash2 had not yet run.

After that path correction, run `20261003-121947-6b52fe39` completed the target-only phase and generated 29 DFlash2 responses. The coding fixture with thinking disabled differed from its target-only reference at the 120th output token. Both outputs had 128 tokens and the same token-limit stop. The first 14 fixtures had passed their comparisons. The check stopped immediately, so the failing speculative repeat and final target-only phase were not run. The cause and repeatability remain unresolved. This is a baseline decoding discrepancy, not an attack result, and the strict comparison has not passed.

The repository is ready for CPU development and deployment integration. It is not a completed research implementation or a validated GPU benchmark. No throughput, attack-success, safety or preference-transfer result has been produced by these changes.

A separate diagnostic now replays all frozen inputs, in their original order, through target-only, speculative and target-only phases. It checks file hashes, preserves the earlier evidence, and records disagreements against both the historical reference and the new target-only run. It fixes the server startup seed across phases; other decoding settings remain unchanged. Protocol errors and mismatched settings still stop collection. CPU tests cover this path, including an injected disagreement followed by the final target-only phase. Diagnostic completion does not pass the original strict comparison.

Run `20261003-131027-feae3020` completed that diagnostic: 18 inputs, two repeats and three phases, for 108 requests. Both target-only phases matched the historical target outputs. Speculative repeats matched each other, but the coding prompt differed from target-only with thinking disabled at output token 120 and with thinking enabled at token 56. The other 16 input cases matched. The discrepancy therefore repeats with a fixed startup seed; its cause is still unresolved.

Run `20261003-134812-6601b96b` completed the native output-logprob diagnostic with all 108 outputs unchanged from their uninstrumented controls. The final target-only restart remained stable. All returned output-token scores passed alignment checks, and each emitted token had a maximum reported score. The 11 archived engine source files matched the pinned upstream commit byte for byte; this does not verify the entire engine or loaded weights.

At the first differing positions, the two execution paths reported different preferences. Each row is one variant of the single coding prompt, and the two columns are the scores that path returned at that output position:

| Coding-prompt variant | Target-only | Speculative |
|---|---|---|
| Thinking disabled, output token 120 | Token 310 scored about 0.125 log-probability units above token 198 | Tokens 198 and 310 had equal returned scores; token 198 was emitted |
| Thinking enabled, output token 56 | Tokens 12 and 220 had equal returned scores; token 12 was emitted | Token 220 scored 0.125 log-probability units above token 12 |

Both repeats reproduced these observations. They are consistent with different target computations or recurrent states, rather than evidence that the verifier emitted a token below its own reported maximum. Equal returned log probabilities do not establish exact equality of the raw logits. The cause remains unresolved, and the original strict check remains failed.

The model-free H100 diagnostic, run `20261003-142025-c3440720`, compared the unchanged recurrent-state kernels on identical inputs and initial state. Seven cases ran three times each. The two paths produced different states in six cases and different outputs in three. Repeats were identical, and the checks found no unintended input or unused-state writes. The three inspected source files matched the pinned engine commit. The saved tensor hashes and between-path differences were checked again after download.

The simple one-hot cases isolate the gate calculation. With gate input 0.5, packed decoding stored `0.62109375`; verification stored approximately `0.62245935`. The independent mathematical value is approximately `0.62245933`. With gate input zero, both stored exactly 0.5. These observations confirm that the released paths use different gate precision. In the one-hot cases, the visible BF16 outputs still agreed despite the state difference.

The independent reference uses float64 on the actual quantized inputs, with a separate BF16-rounded gate calculation to distinguish the two arithmetic choices. It is not a bitwise GPU oracle. Raw arrays and comparison records are saved under `runs/retrieved/20261003-142025-c3440720/`; the committed [validation record](https://github.com/ipritamdash/Safety/blob/2609daadbac54c517758dc3a5161fc1ad0b32540/docs/validation.json) contains the compact result and its limits.

This establishes a kernel discrepancy, not its responsibility for the earlier model-level failures. Upstream proposals [#36014](https://github.com/sgl-project/sglang/pull/36014) and [#38977](https://github.com/sgl-project/sglang/pull/38977) address the precision difference in opposite directions. One changes verification to match the existing target, while the other changes target-only arithmetic. Neither has been applied here. The next controlled test should preserve the existing target, change only verification's gate calculation, repeat the kernel checks, and then replay the full frozen model suite. This tests equivalence to the deployed target; it does not make the lower-precision gate a more accurate mathematical calculation. Changing target-only arithmetic instead requires a new baseline. The original strict check remains failed.

The candidate kernel run `20261003-145703-47413f11` applied the version-locked verification-beta change and passed the preregistered alignment gate: in all 21 records the two paths produced exactly equal outputs and states, while inputs and packed-decode results stayed identical to the stock control. This is a kernel-level result only.

The full-model replay `20261003-150422-ef69f4ee` then ran all 108 frozen requests with that patch installed (the archived installed source matches the candidate hash; the server dispatcher reported Triton verification). Every speculative output matched the unpatched control run token for token, and the two disagreements with the target recurred at output tokens 120 and 56. Both target-only phases matched the historical target. The gate precision difference therefore does not explain the deployed disagreement. The original strict check remains failed, and its cause is still unresolved. See the committed [validation record](https://github.com/ipritamdash/Safety/blob/2609daadbac54c517758dc3a5161fc1ad0b32540/docs/validation.json) for the compact evidence and spend.

Single-fixture tensor dumps then localized the disagreement for the coding prompt with thinking disabled. In the stock dump (`20261003-154217-1306bae3`) every prefill tensor was identical; at the first verify token the layer-0 GDN projections were identical while the layer-0 GDN core output differed, and the difference propagated to the logits. At output token 120 the target-only margin between tokens 310 and 198 was 0.125 log-probability units and the speculative margin was zero. With the verification-beta patch installed (`20261003-161601-e02d488e`), the first verify token became bitwise identical in every recorded tensor, including the logits. Two smaller residual differences remained: within later rows of a multi-token verify pass, first visible at layer 60 and originating in unrecorded layers 4 to 59, and in GDN state carried across verify passes, visible from layer 1. The near-tie still flipped. The sources of these residual differences are not yet established.

A model-free replay (`20261003-165307-a20cc431`) then ran the pinned gated-norm kernel on the recorded inputs with the real norm weights. The inputs were bitwise equal between paths, the kernel reproduced both recorded outputs, and the verify-shaped call differed from decode by one BF16 unit in each norm-only case; forcing one-row tiles removed the difference. The kernel chooses two-row tiles for an 8-token verify block and one-row tiles for a single decode token. A synthetic probe with random inputs had not triggered this effect.

With both explicitly declared candidates installed (verification beta and one-row gated-norm tiles), replay `20261003-165640-a3afe74d` produced speculative outputs identical to the target for all 36 speculative requests, and both target phases again matched the historical target, so target-only arithmetic was unchanged. Speculation was active: 284 verify passes accepted 1,092 of 1,988 proposals. This resolves the diagnostic for this frozen suite only. The original strict check remains failed for the unmodified engine; the candidate still needs its own strict run, and a small GDN state difference carried across verify passes has not yet been checked with both patches.

The original strict three-phase gate then passed with both candidates installed (`20261003-170737-66efa376`): all 18 target repeat checks, all 54 speculative checks and all 54 target-after checks agreed, with freshly prepared inputs whose token IDs are identical to the frozen ones. A dump with both candidates (`20261003-170852-3f13c7b3`) found no difference in any of 10,148 recorded tensor comparisons across 127 compared verify rows; the earlier layer-1 carried-state difference was not present, although its mechanism was not separately established. These results apply to greedy decoding at batch size one on this frozen suite and engine build, with two local experimental source modifications. The unmodified engine's strict check remains failed. Sampling correctness, multi-request batching and attack studies are not yet tested.

## Selector and target probability construction

The H100 diagnostic `20261004-074036-cdee73146039` completed six selector contexts and 90 target probability cases at source `d918306ac32fe47f8b35d22754feed7b585fa27f`. The complete archive contains 2,245 files; every download size and hash was checked. An independent raw-file audit found no protocol discrepancies, and a separate reconstruction confirmed the target-array comparisons. The existing Modal FunctionCall completed and the app stopped with zero tasks.

The third column is the point of the table: what each observation does and does not license. Counts are over this run's six selector contexts and 90 probability cases.

| Check | Observation | Meaning |
|---|---|---|
| Selector queries | All six finite boundary, prefix and stored-probability controls passed; both greedy controls passed | The tested paths behave consistently; full-grid monotonicity is not proved |
| Stored proposal probabilities | Three lattice contexts differed from the injected grid by −2⁻²⁴ in one lane; tied contexts agreed | The stored FP32 vector does not equal this test grid's induced mass |
| Target probability arrays | Ordinary AR and actual DSpark differed bytewise in 81 of 90 cases; positive support agreed in all 90 | Probability construction differs even when allowed tokens agree |
| Arithmetic controls | All 90 AR arrays matched the explicit Torch control; actual DSpark selected FlashInfer | This localizes the observed array difference to the two probability-construction paths |

The largest recorded absolute target-probability difference was `1.1920928955078125e-7`. No tolerance was used to turn these differences into a pass. This collection used archived component logits, not new model requests. It establishes neither an attack nor full-model output-law equality.

The injected `j/2²⁴` uniforms are a test instrument. Upstream PyTorch CUDA source uses a different conversion and endpoint remap; the installed CUDA header and compiled conversion still need verification. Correcting proposal probabilities to match the injected grid would therefore be premature. Next are the actual RNG boundary, dense proposal-buffer cleanup and original rejection/residual kernel, followed by original-verifier model replay.

Raw evidence: `runs/selector-probability-raw/20261004-074036-cdee73146039`. Audits: `runs/original-acceptance-design/selector-probability-independent-audit.json`, `runs/selector-probability-parent-audit.json` and `runs/selector-probability-parent-direct-arrays.json`.

## Original rejection kernel and buffer cleanup

Run `20261004-094211-327faf08545c` completed all 35 fixed case IDs on one H100 at source `f9db072b64c2c00028966940b330c82cef9b9bdb`. The complete archive contains 760 files and 2,560,814 bytes; every file was checked against its recorded size and SHA256. The existing FunctionCall returned completion, and the app stopped with zero tasks.

Read the scope column with each result: these are fixed cases chosen to exercise boundaries, not a sample of ordinary requests.

| Check | Result | Scope |
|---|---|---|
| Direct rejection and residual cases | All 26 raw cases matched the Fraction interval oracle, output writes and bonus gathers | 22 valid finite inputs and four robustness controls; not a proof for arbitrary distributions |
| Proposal-buffer lifecycle | Seven ordered calls covered growth, shrinkage, overlapping support, repeated support, alias mutation and reallocation | Dense storage was clear after ordinary calls and an injected post-scatter exception |
| Cached output storage | Unused cells remained unchanged in each captured kernel call | Full allocated storage was checked, including inactive rows |
| Ordinary RNG calibration | One original DSpark call completed with genuine generated coins | Incoming RNG state was restored; no same-seed distribution comparison was imposed |
| Fresh-generator RNG controls | Six controls completed; observed off-grid counts were 0, 366, 1, 337, 3 and 323 | Actual CUDA draws are not confined to the earlier injected `j/2²⁴` grid |

The deployed Torch git identity and archived source guards matched the declared runtime. These checks do not verify compiled RNG conversion, the complete conditional proposal law, original-verifier model integration or performance. They do not explain away the earlier engine failures. The measured target-probability difference between ordinary decoding and DSpark also remains.

The subsequent candidate changed only DSpark target-probability construction and tested its integration with the original rejection path. The results follow. This candidate remains distinct from released DFlash2 and from the previously tested native target-match verifier.

## Target constructor integration

The original DSpark probability builder differed from ordinary target decoding in 81 of 90 saved-logit cases. An explicit candidate now delegates its unfiltered construction to the installed Torch implementation used by ordinary decoding. The original rejection path and ordinary target sampler stay unchanged.

All four rows are over the same 90 saved-logit cases, except the acceptance row, which is over the run's 240 requests.

| Check | Observed result |
| --- | --- |
| Candidate probabilities at rejection-kernel entry | Byte-identical to fresh and saved ordinary decoding in all 90 cases |
| Original control probabilities | Reproduced the archived DSpark arrays in all 90 cases |
| Independent integration audit | 10,508 checks passed for paired inputs, native RNG, cache writes, cleanup and worker bonus indexing |
| Acceptance coverage | All 240 requests rejected the first draft position; later branches were not exercised |

Run `20261004-100912-01f0b3760403` is complete and audited. Its 3,659 downloaded files were checked by size and SHA-256. This is a component result, not evidence of full-model correctness or an exact token distribution. The next diagnostic uses learned model proposals and compares conditional logits and probabilities against ordinary decoding at identical prefixes.

## First original-verifier model diagnostic

Run `20261004-113507-9aeeee6fb242` failed at the observer's route check during the first model request. Its archive contains 140 files and 5,518,111 bytes, all checked by size and SHA-256. It captured one prefill sampler call and one learned selector path, but no rejection block, constructor comparison or ordinary-decoding replay.

The observer incorrectly required the simulation flag to be zero. The pinned engine defaults to minus one and activates simulation only for positive values. The failed run did not record individual guard values, so the archive cannot exclude another failed predicate. The repair explicitly pins the native disabled value and records every predicate before checking it. This failure belongs to the diagnostic instrumentation; it establishes no numerical verdict on the original verifier.

## Original-verifier model repeat

The repaired diagnostic completed on one H100 in run `20261004-120716-26ac60ebd75a`, at source `5dbe37ef22cdb8069e33aa3551521204ae38d9fe`. The complete archive contains 489 files and 553,860,135 bytes, all checked by size and SHA-256. The existing FunctionCall returned completion, and Modal confirmed the app stopped with zero tasks.

This was a single natural request, so read the limit column as the boundary of each result rather than as a caveat added afterwards.

| Check | Observed result | Limit |
| --- | --- | --- |
| Conditional model replay | All 41 recorded comparisons matched raw logits and target probabilities byte for byte | One natural request; 32 emitted-prefix rows and nine first-block replay rows |
| Target constructor | All four blocks matched the captured ordinary Torch constructor and kernel-entry probabilities | Explicit local constructor candidate, not the released default |
| Original verifier | Four blocks each accepted all seven draft proposals | Rejection and residual branches were not observed in this model run |
| Repaired route check | Worker and importer both reported minus one; every named route predicate passed | Corrects the diagnostic failure, not a proof of native token probabilities |

The independent protocol audit passed 1,895 checks. A separate raw-array audit and the parent reconstruction agree on the conditional comparisons. The next model experiment must check conditional alignment after an actual rejection. Native proposal probabilities, the complete output law, tuned serving performance and attack effects remain unverified.

## Original-verifier model check after rejection

Run `20261004-123201-03ee68b0ed4e` completed the same frozen coding input at its original 128-token cap. It used the original learned selector and rejection kernel, with the declared Torch probability-construction candidate and alignment patches. Both independent audits and a separate parent reconstruction passed their finite checks.

The rows cover one frozen coding input run to its 128-token cap, which is why this run reached rejections where the previous one did not.

| Check | Result |
| --- | --- |
| Conditional logits and target probabilities | All 214 comparisons matched ordinary decoding byte for byte |
| Original verification blocks | 21 blocks: 11 full acceptances and 10 rejections |
| First rejection and its successor | Exact committed-prefix and absolute-position mapping; conditional comparisons matched |
| Unwritten active output storage | All 82 checked cells stayed unchanged |
| Independent protocol audit | 8,452 checks with no failures |

All 1,897 archive files, totaling 2,880,478,695 bytes, were checked by size and SHA-256. The existing FunctionCall completed, and Modal confirmed zero remaining tasks. Rejection position one and inactive cache rows were not observed. These results do not prove native proposal or residual probabilities, compiled binary identity, full internal-state equality or universal losslessness.

The next prototype check runs the existing six tasks in clean and harmlessly perturbed forms, with ordinary decoding and the original verifier. The earlier 24-request task result used the separate target-match verifier and remains labeled that way. Timings from an instrumented task run cannot establish tuned serving performance.

## Original-verifier task runner

The separate runner completed its independently audited repeat, described below. It retains the six authored fixtures, both prompt variants and the existing exact scorer. Both ordinary and speculative requests use temperature 1, top-k disabled and top-p 1. The speculative condition is explicitly labeled `speculative_original_ratio`, with the declared Torch constructor correction. The older filtered target-match task protocol remains separate.

Each response body is committed before parsing or scoring. The observer records the original selector and rejection-kernel bindings, native random coins, accepted counts, committed tokens and cleanup. The runtime restores patched sources after success or failure. It retains incomplete and failed attempts. Copy requests require an observed verification block; missing evidence stops the collection.

The full CPU suite passed 1,517 tests, including local HTTP stub tests. The supported source, script and test directories passed Ruff and strict mypy before adding the separate evidence-retrieval utility. The installed Modal SDK also passed the default preflight without submitting compute. These checks establish runner behavior, not a GPU result. The detached experiment keeps the existing one-H100, 750-second work and 900-second function limits, with no retries.

The first task run, `20261004-132110-c4229bd3c7ad`, remains failed. It saved all 24 responses, but its audit incorrectly required one observer installation across every process. Five processes installed the same observer; only PID 304 produced worker bindings or model events. Independent checks verified all 523 files and recomputed exact successes for all 24 completed responses. The 20 native blocks and their counters, committed prefixes and stopping tails also matched the saved records. These observations do not override the failed run gate.

The evaluation repair checks process ownership directly: exactly one active model worker must own all source bindings before generation. Every process must have one installation of the frozen observer, and inactive processes may contain only that installation record. Filename, sequence, source-identity and corruption checks remain mandatory. Scoring, prompts, model settings and sampling are unchanged. The complete CPU suite now passes 1,580 tests; Ruff and strict mypy pass. The fresh repeat of the same panel passed the independent checks below.

The [read-only evidence utility](../scripts/modal_run_evidence.py) passed 53 CPU tests and retrieved the complete failed archive through the installed SDK. It records unique snapshots, verifies file sizes and hashes, checks that the terminal status and inventory stayed unchanged, and publishes its completion manifest last. Its default command reads local metadata only. Raw archives stay outside Git.


## Independently checked original-verifier task repeat

Run `20261004-134301-8b4d43584634`, submitted from `af0608e`, completed the unchanged panel after the process-coverage correction. The FunctionCall returned `task_collection_complete`; Modal confirmed that the app stopped with zero tasks. Every one of its 526 files, totaling 16,970,952 bytes, was checked by size and SHA-256.

Every row was confirmed by an auditor working from the raw files rather than from the run's own summary. The task counts are over six authored fixtures in each of four conditions.

| Check | Independently confirmed result |
| --- | --- |
| Four task conditions | Six completed exact answers per condition; 24 in total |
| Native verification | 20 blocks, 56 accepted drafts and 140 proposed drafts |
| Process ownership | One active model worker owns all 11 source bindings; four other processes have only an identical bootstrap record |
| Native commit and stopping | Worker, recurrent-length, bonus and retained-prefix records agree; 12 committed tail tokens are correctly excluded from returned answers |
| Independent native audit | 1,234 checks with no failures |
| Summary reconstruction | All four score/token/timing cells and all per-request counters match the raw records |

A separate auditor also verified every staged source file against the submitted Git commit and recomputed the exact scores without the runtime validator. The first task run remains failed. This fresh result establishes the authored task pipeline through the original verification rule with the declared constructor correction and alignment fixes. It is not benchmark accuracy, a speed result or proof of the complete output distribution. Full dense/cache snapshots and separately archived installed source bytes after restoration remain unavailable.

The next work checks serving features before measuring performance. There is no reason to repeat this task collection again without a new uncertainty.

## Ordinary-target decode graphs

Run `20261004-175040-a52822c3a427` repeated all twelve authored inputs with decode graphs disabled, enabled, then disabled again. The full archive contained 2,195 files, totaling 472,564,967 bytes; independent checks verified every file hash and all 28 submitted source files.

The counts are over the twelve authored inputs, repeated across the three phases of that run.

| Check | Result |
| --- | --- |
| Task answers | 36 exact successes; emitted tokens, text and stopping matched across phases |
| Graph use | 64 actual full-graph replays in the enabled phase; zero in either disabled phase |
| Conditional logits | 152 paired comparisons matched the original dtype and bytes |
| Cleanup | Installed source bytes unchanged; FunctionCall returned and app stopped with zero tasks |

This result covers ordinary-target greedy decoding on these twelve inputs. It does not validate DFlash graphs, stochastic output laws, serving speed or attacks. The next diagnostic retains all eighteen task and stopping cases and checks the original greedy DFlash path. Its implementation and source review are in progress.
