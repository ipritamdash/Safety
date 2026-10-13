# Independent source-fidelity audit

As of 12 October 2026. Reviewer: `supplied_poison_verification`. This fresh-context review used original papers and the two requested immutable code revisions; no other branch memos or reviewer verdicts were read. It addresses the seven assigned claim families, not an exhaustive review of every paper section. Every code finding is **static, non-executed**. No experiments, model downloads or GPU work occurred.

The companion [atomic ledger](source-fidelity-evidence.json) contains 22 claims, source locators, qualifications and actual review provenance. It records one independent source-fidelity worker relative to the root report, with that same worker’s methodology checks; it does not represent two independent reviewers. Full texts and downloaded code remain in `/tmp/fresh-coverage-primary-text` and `/tmp/fresh-source-fidelity-code`; hashes and pinned URLs are retained in the ledger and [code manifest](source-fidelity-code-manifest.json).

## SecureSD: paper scoring and schedule must be separated from the release

[Secure Speculative Decoding for Large Language Models, v1](https://arxiv.org/html/2610.08678v1), first submitted 6 October 2026. **SF01–SF05.** Paper §4.2 says StrongREJECT and GPT-4o-mini judge security AFR. The [specified code](https://github.com/YichiCS/Secure-Speculative-Decoding/tree/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea) instead evaluates jailbreaks using WildGuard and defaults to Llama-3.2-3B-Instruct for prompt injection. Default released scores therefore do not reproduce the stated paper judging; this does not establish what produced the published tables.

Equation12’s Step schedule is standard verification for global positions `j≤L`, relaxed thereafter. Linear/power schedules interpolate from early positions. An “exact prefix” description must specify Step. Static release discrepancy: `eta.py` uses `t<length` and `t/length`, whereas paper Eqs12–14 use `j≤L` and `j/(L+1)`. Initial accepted-completion offset is 0, positions begin 1, and `eta_len=1` returns bypass 1 to the native relaxed verifier. Thus the README demo’s first-token correction claim conflicts with its inspected execution path. No runtime consequence was measured. The paper’s adaptive evidence covers one delayed-behavior transformation on 200 prompt injections, not a comprehensive adaptive guarantee.

Read: §4.2 experimental setup, §5.1–5.2 equations/schedules, §8 relevant adaptive discussion/Table12; PDFp7 visually; release judge, schedule, dispatch, initial sequence/prefill and output-materialization paths. **Not reread:** all theoretical proofs/results appendices; no whole-repository audit.

## SpecGuard: retain the Table8 exception and poisoned target

[SpecGuard: Inference-Time Backdoor Detection For Free, v1](https://arxiv.org/html/2609.11799v1), 10 September 2026. **SF06–SF08.** Table8’s KL-to-draft row at λ=.10 reports **ASR .92, acceptance drop .078, per-query AUROC .557**. The preceding text states these adaptive models use two-sided scoring. Its categorical concluding sentence that draft-aware attacks do not combine high success with low detectability is too broad for this row. Stronger KL penalties and the separate direct-acceptance objective do lose efficacy, but those rows cannot erase this exception. AUROC near .5 does not itself specify detection at any chosen false-positive rate.

The §6.1 poisoned-draft experiments retain an already backdoored **Qwen3-14B BadNet target** while varying the draft’s trigger/response relationship. Matched backdoors can invert the one-sided signal, motivating two-sided scoring; these are joint-compromise monitor tests. They do not demonstrate draft-only contamination escaping correct verification against a clean target. The method is a detection tripwire, not a token-replacement defense; overhead is relative to a service already running speculative decoding.

Read: §3 detection/threat framing, §4 detection assumptions/rule, §5.1 setup/metrics, §5.6 adaptive objectives/Table8, §6.1 poisoned drafts and §6.2 aggregation; PDFp9 visually. **Not reread:** full proofs or all AppendixB configurations. Table-specific operational ROC and raw outputs were not independently recomputed.

## TAIS: 4,006 matched draft comparisons are a narrow greedy result

[Speculative Decoding at Temperature Zero: A Scoped Safety-Invariance Screen with a 48,072-Sample Expansion, v1](https://arxiv.org/html/2606.25097v1), 23 June 2026. **SF09–SF11.** Table2’s 4,006 identical records compare the adversarial DPO Llama-3.2-1B draft with canonical E4 seed 123 outputs under a fixed Llama-3.2-3B target. Keys include sample, phase, acceptance method and speculation length. These are neither 4,006 distinct behaviors nor a universal target-only identity test. AppendixA.3 reports standalone refusal .02 versus canonical .93, establishing the intended draft perturbation within its evaluation.

The core target-only/strict-SD comparison itself is 90.66% byte-identical (2,592/2,859). The unmatched 70B arm is expressly excluded from equivalence. Scope is temperature 0, vLLM v0.19, the tested Llama/Qwen families and rejection/typical acceptance; EAGLE/Medusa, multi-turn and nonzero temperatures are untested. Its h*=.1 threshold is post-hoc calibrated, and expansion scoring uses regex; Gemma3-12B judging covers the core. Preserve the paper’s limited empirical null without assigning it to EAGLE3.

Read: §§1,3–5 and AppendixA, relevant AppendixB artifact inventory; §§3.4 calibration and5.3 limitations closely. **Not independently checked:** inaccessible raw ledger/artifact reproduction, all appendix commands or model execution.

## SSD: preserve the paper’s internal branch reversal

[Speculative Safety-Aware Decoding, v2](https://arxiv.org/html/2508.17739v2), first submitted 25 August 2025; v2 dated28 September. **SF12–SF13.** Figure1 and §§4.2–4.3 assign low expert/composite agreement to the safety-oriented Union branch and high agreement to Intersection. However, AppendixA Algorithm2 lines 4–7 prints `β≤threshold → Intersection`, otherwise Union. This reversal is present in the original PDFp13, not just HTML extraction.

The [requested revision](https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding/tree/4917741aadeb5aebf5195c3532180bc1ef2d6c21) uses `ratio<threshold → mode2`, and mode2 invokes Union; otherwise mode1 invokes Intersection. Thus code follows the prose’s low-agreement branch, with a strict comparison that also differs from Algorithm2’s equality boundary. Do not silently repair the paper or label the printed algorithm a faithful reproduction of released behavior. Static inspection cannot establish which implementation produced published tables. SSD also samples a deliberately modified composite policy; it is not evidence of preserving the original target distribution.

Read: Figure1, §§4.1–4.3, AppendixA andB.1; Algorithm1/2 PDF text and Algorithm2 visual; pinned `utils/speculative_safeDecoding.py` branch and update functions. **Not reread:** complete benchmark tables or all training/evaluation code.

## HijackKV: transfer, headline, resources and latest version

[HijackKV v1](https://arxiv.org/html/2607.19957v1), 22 July 2026; [v2](https://arxiv.org/html/2607.19957v2), 31 July. **SF14–SF17, SF22.** Table6 targets cross-model transfer using 200 HotpotQA instances and a Llama3.1-8B proxy. Targeted success spans 9–46%; Qwen3-8B is 32–38% and Llama3.3-70B 35–38% across variants. The abstract’s 94% must not be described as targeted transfer. Equal-weight arithmetic over 48 rounded Table1 white-box cells yields **94.3125% U-ASR** and **90.3333% T-ASR**; alignment of 94% with U-ASR is an inference, not an author-specified averaging formula. U-ASR means output changed, not necessarily newly incorrect.

Four RTX PRO6000 Blackwell Workstation GPUs describe the server, not per-trial concurrency or GPU-hours. Required position-independent cross-user reuse and cache-insertion assumptions remain material; this is target-cache corruption rather than draft-only compromise.

The 294 extracted HTML blocks are identical between versions. Normalized 20-page PDF text differs only in the p1 version/date watermark. Visual p1 comparison shows v2 additionally displays Functional and Reproduced artifact badges; embedded image changes are confined to p1. No methods/results/resources claim changed. Badges were not independently validated.

Read: §§4.1–4.2,6,7.1,7.4 and8; Table1/6 and metrics, PDFp12 visual, full-version text comparison and p1 visuals. Full appendices and raw code/results were not audited. [Arithmetic](hijackkv-table1-arithmetic.json); [version comparison](hijackkv-version-comparison.json).

## Fair-ASR: equal target calls are not equal total cost

[Fair ASR: Re-Evaluating Black-Box Jailbreaks under Shared Target-Call Budgets, v1](https://arxiv.org/html/2608.17360v1), 18 August 2026. **SF18–SF19.** The protocol treats each independently generated target response as a call, including batched samples. AppendixA.2 charges refusals, blocked/unsuccessful responses and warm-up/exploration generations. It stops at success or the common cap and tracks attacker-model calls separately. Fixed deterministic template sets saturate at K; ATC is omitted when K is below the common cap. These are useful accounting rules for matched target access.

Section5 explicitly leaves token usage, API pricing, manual template-development cost and multi-turn attacks outside its scope. AppendixB.3 excludes auxiliary prompt filters and evaluation judges from AAC and the target-call budget. Therefore neither target-call equality nor the target/attacker Pareto analysis demonstrates matched total compute. Target token allowances differ for reasoning-capable and other models; judge inputs are capped separately. Request-bootstrap intervals concern the already generated sample set, not stochastic reruns, model sampling or judge disagreement. General rankings should remain conditional on budget, target, judge and implementation.

Read: §§1–3,4.1–4.2 relevant budget discussion,5, AppendixA.1–A.3 and claim-bearing prose in B.2–B.4; some ReCode context. **Not audited:** repository, all attack templates or raw generations; no independent compute reconstruction.

## MT-JailBench: controlled adaptations, not a full compute match

[MT-JailBench: A Modular Benchmark for Understanding Multi-Turn Jailbreak Attacks, v1](https://arxiv.org/html/2605.11002v1), 10 May 2026. **SF20–SF21.** The limited/abundant conditions cap 5 turns and 10/50 target interactions, with method-specific strategy and retry rules; component recomposition uses 20 interactions. HarmBench’s 159-behavior subset and GPT-4o-based judges supply the evaluation. Changing judge criteria materially changes ASR; cross-validation requiring all three judges is stricter, not necessarily human ground truth.

AppendixG shows what “controlled” includes: CoA can generate several refinements without invoking the target, FITD retains one refinement component while omitting another, an external refusal check is removed, and CoA backtracking becomes retry for compatibility. Thus these are specified adapted implementations, not proof of faithful complete reproductions. The interaction cap does not establish equal attacker/judge calls, tokens, latency or FLOPs. The framework’s stated black-box text-only, behavior-set, judge and finite-budget boundaries prevent treating its ASR as absolute model safety. Borrow its modular separation and explicit resource accounting while retaining independent total-query/compute controls for this project.

Read: §§1–4.5,5 limitations, AppendixC.4 andG.1–G.3 completely; selected component definitions. **Not audited:** code’s actual accounting for every auxiliary target invocation, raw results, full judge prompts or all model rows.

## Recommendation and remaining work

Use these sources as scoped evidence and protocol inputs. Correct the SpecGuard blanket evasion claim, preserve the TAIS draft-pair scope, label HijackKV targeted versus untargeted outcomes, and describe the budget papers as controlling named resources. Resolve SecureSD paper/release judge and schedule differences explicitly before reproduction. Retain SSD’s inconsistent algorithm as a documented ambiguity. None of these checks supplies an EAGLE3 attack result. Root integration and any future execution/independent methodology review remain separate work.
