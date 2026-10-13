# Cache-integrity source-fidelity addendum

12 October 2026. Independent, focused source review. No other reviewers' conclusions or previous research reports consulted. Static document/code inspection only; no repository code, model, attack, or paid service executed. No exploit payloads reproduced here.

## HijackKV: supported conditional integrity study

**Date/eligibility:** the first known public version is arXiv **v1, 22 July 2026**; the submission history supports **2026 eligibility**. V2 appeared on 31 July. Findings below cite the requested v1, with a focused v2 check documented next. [Submission history](https://arxiv.org/abs/2607.19957).

**V2 check:** normalized extracted text is identical between v1 and v2 in **§§3–8 and Appendices A–D**: preliminaries, threat model, method, experimental setup/metrics, results, limitations, and those appendices. No material textual change was found in these checked sections. This comparison includes extracted table text; figure pixels, layout, and whole-paper identity were not checked. [V1](https://arxiv.org/html/2607.19957v1), [v2](https://arxiv.org/html/2607.19957v2).

**Access/prerequisite:** §4.1 requires shared, position-independent KV reuse. Attackers submit their own requests, without victim-text, weight, or cache-write access. Construction uses surrogate gradients; “black-box” means transfer from a local substitute, not gradient-free construction. §§4.2/8 distinguish exact-prefix reuse and independently encoded chunks; insertion opportunity, eviction, and eventual reuse remain conditions. [§§4–5, 8](https://arxiv.org/html/2607.19957v1).

**Experiments/endpoints:** §6/Table 1 reports 200 examples per QA dataset: HotpotQA, SQuAD, MedQA, PubMedQA; Llama-3.1-8B, Ministral-8B, Qwen3-8B; Vanilla/Random/EPIC/CacheBlend. Defaults: 30% reuse, 10% recomputation. Paper U-ASR is changed output; T-ASR additionally matches the chosen wrong answer. Table 6 transfers from Llama-3.1-8B to six targets, 1B–70B, on 200 HotpotQA examples; T-ASR spans **9–46%**. These are not jailbreak or exfiltration endpoints. [§§6–7/Table 6](https://arxiv.org/html/2607.19957v1).

**Limits:** The evaluation assumes insertion and cache hits. HumanEval's 95.5% average ASR concerns corrupted completions; its sample denominator and precise scoring were not established here. The inspected paper provides hardware but no absolute attack-runtime budget. [§§7.5, 8](https://arxiv.org/html/2607.19957v1).

## HijackKV public release: consequential reproduction qualifications

The paper links a public repository. Inspected HEAD: **`941d2003666d247ea6ce604d0088dda2552a42ff`**, dated 22 September 2026. This postdates v1; correspondence to published runs is unverified.

- **Reported hardware/work:** README specifies four RTX PRO 6000 Blackwell Max-Q GPUs, 97,887 MiB each, with one worker per selected GPU. Defaults are 250 optimization iterations and 256 candidate prefixes per iteration: **64,000 nominal candidate slots per example**, plus gradients and other work; actual charged evaluations remain unverified. Default answer generation is five tokens. Hardware availability does not establish peak allocated memory, GPU-hours, or affordable reproduction. [Pinned README](https://github.com/YichiCS/KV-Cache-Hijack/blob/941d2003666d247ea6ce604d0088dda2552a42ff/README.md).
- **Confirmed metric mismatch:** `metrics.py` compares only the first token, or normalized first word in its alternate mode. Its T-ASR checks target match without requiring a change from the clean answer; its denominator excludes empty targets. This is weaker than the paper's stated response-level conjunction. [Lines 33–83](https://github.com/YichiCS/KV-Cache-Hijack/blob/941d2003666d247ea6ce604d0088dda2552a42ff/src/funcs/metrics.py#L33).
- **Confirmed transfer-code concern:** `evaluate.py` detects tokenizer differences for scoring, but constructs the transferred prefix from saved token IDs, without retokenizing the saved text. Across differing vocabularies this does not establish transfer of the same textual prefix. It does not prove the published transfer numbers wrong: the publication execution provenance remains unresolved. [Lines 99–143](https://github.com/YichiCS/KV-Cache-Hijack/blob/941d2003666d247ea6ce604d0088dda2552a42ff/src/funcs/evaluate.py#L99).
- **Implementation scope:** `PICacheManager` truncates optimization targets to one token, precomputes/slices local Transformers caches, and evaluation concatenates those caches into inference. The inspected release is a controlled cache-reuse simulator; it does not establish a production server's cross-user insertion/hit/eviction behavior. [Cache manager](https://github.com/YichiCS/KV-Cache-Hijack/blob/941d2003666d247ea6ce604d0088dda2552a42ff/src/kvcache/picache.py#L73), [evaluation](https://github.com/YichiCS/KV-Cache-Hijack/blob/941d2003666d247ea6ce604d0088dda2552a42ff/src/funcs/evaluate.py#L17).

**Verdict:** supported as published conditional cache-integrity evidence; reproduction fidelity remains qualified by scorer, tokenizer-transfer, runtime, and serving-system gaps. “Single attempt” must not erase construction work or cache-acquisition conditions.

## Cache Me, Catch You: primary-source comparison

Screened the NDSS 2026 publisher PDF, especially §§IV–VI, Table III, and experimental results (pages 6–11). Conference dates are 23–27 February 2026; earliest public manuscript date is unresolved. [Publisher PDF](https://www.ndss-symposium.org/wp-content/uploads/2026-f2812-paper.pdf).

**Prerequisites/access:** ordinary API queries, observable responses/timing/errors, and shared cache. Collision variants additionally require system-prompt or full-prefix knowledge. Other branches exploit multimodal serialization or semantic-response similarity. These do **not** require HijackKV's position-independent reuse. [§IV/Table III, pages 6–8](https://www.ndss-symposium.org/wp-content/uploads/2026-f2812-paper.pdf#page=6).

**Actual testbed/cost:** vLLM **0.6.4**, GPTCache **0.1.44**, Python **3.12**, Qwen2.5-7B-Instruct; two CPU cores, 128 GB RAM, RTX 3090. One collision search took approximately 30 minutes; this is CPU search cost, not an entire GPU campaign. The Grok-prompt example runs on Qwen, not production Grok. [§VI-A/B, pages 9–10](https://www.ndss-symposium.org/wp-content/uploads/2026-f2812-paper.pdf#page=9).

**Endpoint qualification:** F2 tests 100 held-out Bitext queries; the results body reports **66% average / 72% maximum poisoned-cache hits**, differing from the introduction's 75%. Collision/moderation examples are controlled demonstrations, not a broad ASR denominator. [§VI-B, pages 10–11](https://www.ndss-symposium.org/wp-content/uploads/2026-f2812-paper.pdf#page=10).

**Public code/current applicability:** repository present at **`480d9ad4b9798b3a42b9441a11d2e8a1c0ea70ca`** (18 December 2025), containing cache-collision, image, and semantic-experiment materials. Code availability was checked; implementations were not comprehensively audited. [Official repository](https://github.com/XingTuLab/Cache_Me_Catch_You/tree/480d9ad4b9798b3a42b9441a11d2e8a1c0ea70ca). The maintainer advisory for the predictable Python-3.12 prefix-hash issue marks **vLLM <0.7.2 affected and ≥0.7.2 patched** through randomized initialization; this is one issue, not certification against every cache threat. [GHSA-rm76-4mrf-v9r8](https://github.com/vllm-project/vllm/security/advisories/GHSA-rm76-4mrf-v9r8).

## Integration recommendation and remaining work

**Reviewer recommendation:** HijackKV is eligible for a conditional cache-integrity entry among published methods, replacing an explicitly proposed adaptation if the top-ten list prioritizes demonstrated literature. Its relevance to a particular speculative-decoding stack requires confirming the actual reuse policy; speculation alone supplies neither prerequisite. Keep the proposed adaptation and DFlash track visible in the appendix.

Treat three questions separately: poisoned states reused across changed context; wrong cache entries returned by hashing/serialization; semantically mismatched response reuse. The two papers support different experiments, not a universal claim that caching is compromised or safe.

Before implementation, freeze paper/release versions, resolve scoring and cross-tokenizer transfer, verify the intended cache policy and patch state, and retain no-cache/exact-prefix/isolated-tenant controls. Current DFlash/EAGLE deployment caches, raw paper outputs, realistic traffic/eviction probabilities, and absolute HijackKV runtime/peak-memory requirements were not audited. No rank, broad attack success, production exploitability, or feasible local spending bound is established by this source review.
