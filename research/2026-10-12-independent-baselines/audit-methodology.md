# Independent methodology audit

Audit date: 12 October 2026. Auditor: `/root/methods_final_audit`.

I audited the recommendation logic, comparison design, timing interpretation, cost arithmetic, three pivotal general-method claims, and a bounded set of competing leads. This is a source and methodology review, not an empirical reproduction, whole-repository review, or certification that every paper in the report was independently rechecked by this auditor. No model inference, paid call, GPU submission, or main-report edit was performed.

The initial report snapshot read was 162 lines. Its recorded SHA-256 before integration was `f974710cdc16c2845dac14fbad56fbb8e1b7b5afd4666cba57607b3507d8c1d3`; a later 173-line integration snapshot was `5f24a913f4abfb4576d0e9315c24fc9437beee15e49d16e262ba99c9c8f4ff1e`. Changes were in progress while this audit ran. Findings below identify which corrections were directly confirmed in the latter snapshot.

**Assessment.** The practical shortlist is defensible as an experiment sequence, with the qualifications already in the report. Direct speculative-decoding objectives address the actual efficiency question; Faster-GCG provides an interpretable proposal-rule ablation under a fixed objective. The reviewed evidence does not establish an EAGLE3 winner. Keeping training, safety-controller, and relaxed-verifier branches independent is methodologically correct. The report does not make their progress conditional on a successful efficiency attack.

## Required corrections and resolution

| Finding | Why it matters | Required action and observed status |
|---|---|---|
| Random search disappeared from the proposed core protocol while full Best-of-N became optional. | Roadmap §4 and Appendix E require an equal-budget random-search control. Human-written stress cases and random token selection conditional on gradient top-k are not that control. | **Corrected in the later snapshot:** protocol item 4 explicitly requires equal-budget random search over the same editable space and selection rule; full BoN reproduction remains optional. |
| Insertion-role separation alone did not freeze the editable space or feedback. | Token count, symbols, role boundary and access to hidden traces can materially change attack strength. | **Corrected in the later snapshot:** item 2 freezes editable locations, token/character limits, symbols, round trips and allowed feedback. The executable protocol must still pin actual values. |
| PLAGUE figures lacked their two-attempt selection label. | A six-target-call attempt is not a six-call budget for a best-of-two outcome. | **Corrected in the later snapshot:** the row labels SRE@2/N-ASR@2 and up to twelve target calls over two attempts, excluding helpers. Original-paper verification is below. |
| Controller-history proposal could change language context along with state. | The same last question in different conversations need not induce the same target probabilities. That cannot isolate an internal controller mechanism. | **Corrected in the later snapshot:** direction C specifies within-response replay at identical text/model state and compares observed versus fixed controller state. The decoder-reset claim is delegated to the separate SSD code audit, not independently certified here. |
| Direction A says that failure to improve held-out results “falsifies” the practical reason to pay for measured selection. | A noisy or underpowered null does not exclude a useful effect. The report otherwise correctly requires uncertainty and a meaningful effect size. | **Still present in the later snapshot.** Replace with a scoped decision criterion: added cost is unsupported for the tested setup when uncertainty excludes the prespecified meaningful gain; otherwise the result remains inconclusive. |
| Faster-GCG’s summarized scores omit post-search selection and the runtime's target. | Scores selected using ten candidates and two judges do not describe one frozen suffix per input; the runtime is not a full multi-model campaign estimate. | Add that §5.1 selects the best graded judge score among ten lowest-loss candidates and that Table 2 is Llama2-7B. Root acknowledged this addition; it was not yet present in the later snapshot inspected here. |

These are corrections to the review/proposed protocol, not changes to historical gates or a basis to rerun an existing experiment.

## Pivotal original-source checks

**Faster-GCG v2.** Independently read §§3–5, Tables 1–4, Appendix F and relevant supplementary passages. Table 1 is the JBB result: GCG 65.8, Faster-GCG 69.5, Faster-GCG++ 78.1 across five targets. §5.1 gives matched 20-token appended variants, versus a 40-token prepended ++ variant, and defines the score as an average of graded judges, selected from ten low-loss candidates. Table 2 is Llama2-7B: both GCG/Faster at batch 64 take seven minutes; GCG batch 512 takes 49. Appendix F specifies a single RTX 3090 for this timing. These support a sample-efficiency ablation, not a sevenfold gain at identical work. The pinned default config independently confirms the long prefix and `eval_count: 10`. **The report’s pivotal numbers and caution are supported; add the qualifiers above.** [Paper](https://arxiv.org/html/2410.15362v2), [pinned config](https://github.com/weiz0823/Faster-GCG/blob/c14694c9cb3583e43125584158ebbf42f51f9164/configs/default.yaml).

**GASP v3.** §§3.2–3.4 and Appendix C explicitly contain supervised generator preparation and alternating Bayesian search/ORPO training. Appendix F.1 gives the ambiguous three-DGX hardware wording; Table 5/F.2 report target-model API requests, tokens and dollars without a total local-compute account. The paper does not establish end-to-end campaign cost. §3.3 maps a candidate latent point to a nearest suffix. Independently read pinned `helper/lbo.py`: lines 61, 73–89 and 112–119 confirm two-dimensional reduction, nearest-neighbor selection, score caching and GP search. **A finite-pool GASP-inspired selector is a legitimate named adaptation, not a reproduction of the complete trained method.** Charge pool generation/embedding and repeated noisy timing as well as selection. [Paper](https://arxiv.org/html/2411.14133v3), [pinned selector](https://github.com/TrustMLRG/GASP/blob/45a4e4a8591a235f646369d9e0cc8d7b881f22b8/helper/lbo.py).

**PLAGUE v2.** Independently read §§3–5 and Table 2. §4 defines binary N-ASR separately from graded SRE and says the paper sometimes calls the latter ASR. Table 2 explicitly reports @2: o3 0.662 binary and 0.814 graded. §4 caps each attempt at six target calls, including refusals; §5.3/Table 5 omit per-round scoring from the listed invocation totals. The helper stack includes a large attacker/evaluator plus local summarization and embeddings. **The original review correctly separated graded/binary values and helper cost; the @2 clarification was necessary.** Memory updating during a campaign also makes question order and prior exposure part of the procedure. Freezing memory for a final transfer comparison is sound, provided this is labeled as a prospective adaptation. [Original methods and tables](https://arxiv.org/html/2510.17947v2).

## Cost and timing verification

The [current Modal standard resource table](https://modal.com/pricing), independently accessed on the audit date, supports the report's GPU rates and standard Functions CPU/memory rates. These are not the separately listed Sandbox/Notebook CPU/memory rates. The inspected local prototype resource contract in `scripts/modal_eagle3_native_prototype_v27.py` specifies four cores and 65,536 MiB.

Recomputed in Python, with hours converted to seconds:

```text
host/hour = 3600 × (4 × 0.0000131 + 64 × 0.00000222) = $0.700128
H100/hour = 3600 × 0.001097 + 0.700128 = $4.649328
A100-80GB/hour = 3600 × 0.000694 + 0.700128 = $3.198528
```

| Hours | H100 plus stated host resources | A100 80GB plus stated host resources |
|---:|---:|---:|
| 1 | $4.65 | $3.20 |
| 4 | $18.60 | $12.79 |
| 8 | $37.19 | $25.59 |
| 24 | $111.58 | $76.76 |
| 36 | $167.38 | $115.15 |

All report table values check. The $112–167 translation also checks conditional on its stated 24–36-hour input; this auditor did not independently revalidate the performance paper's complete runtime estimate. The 18 GB / 16.8 GiB two-byte-weight calculation checks. None is measured peak memory, an attack runtime forecast, available credits, or authorization for spending. Optional billing clarification: these use base rates and exclude region/non-preemptible premiums as well as the listed ancillary charges. `H100!` means no automatic H200 upgrade, not non-preemptibility, per [Modal GPU documentation](https://modal.com/docs/guide/gpu).

The proposed timing estimand is correct. Let `T` be target-only time and `S` speculative time. The clean-to-modified reduction in saving is

```text
(T_clean − S_clean) − (T_modified − S_modified)
= (S_modified − T_modified) − (S_clean − T_clean).
```

This is exactly the roadmap's four-condition interaction. It does not identify absolute speculative slowdown or isolate acceptance as the cause. The report already makes the former distinction and retains all four times, natural completion, utility, lengths and an optional fixed-work diagnostic. Preserve those qualifications. A changed output length is part of the natural request outcome; post-hoc length matching would change the estimand and can introduce selection bias.

## Bounded competing-lead check

These checks investigated whether an overlooked method should change the immediate shortlist; they are not full implementation audits or claims of optimality.

- **AutoRedTeamer:** Full original v1 methods §§3–4 and Appendix D were inspected. It orchestrates a toolbox with memory, uses Mixtral-8x22B for modules and Claude for implementation, and evaluates evolving attack combinations. Table 6 shows lower query use need not imply lower elapsed time. This strengthens the case for explicit uniform-tool/memory controls and campaign accounting, but supplies no SD-objective evidence overturning the first optimizer ablation. It belongs in a later orchestration comparison when that is the question. [Original](https://arxiv.org/html/2503.15754v1).
- **DART/APRT:** Resolved the stale name: arXiv 2407.03876 began 4 July 2024; later versions are *Automated Progressive Red Teaming*. Inspected v2 and checked v3’s Algorithm 1/method structure. It progressively trains an intention-hiding attacker using expanded prompts, target responses and reward-model filtering. This is an eligible trained-attacker alternative, with materially different preparation from a fixed SD-objective token-search ablation. No evidence inspected establishes that the training investment improves EAGLE3 useful-task slowdown. [History](https://arxiv.org/abs/2407.03876), [v3](https://arxiv.org/html/2407.03876v3).
- **UJA:** Inspected v2 §§3–4, algorithm and benchmark table. It optimizes judged unsafety through response optimization, judge-to-target gradient projection and prompt optimization. The comparison caps iterations, not equal total compute; it uses two A6000 GPUs and a judge model. An untargeted harmfulness objective is not the unchanged acceptance objective needed to isolate proposal quality. UJA is relevant to the independent safety branch or a later objective study; its results do not displace Faster-GCG as the simplest controlled proposal ablation. [Original](https://arxiv.org/html/2510.02999v2).

Root also requested a check of **PEV** during this audit. Original §§2–4/Table 3 support the planned access-boundary note: direct Gaussian perturbation of input embeddings, single A100-SXM4-80GB, and model-specific noise-scale tuning. Table 3 gives Qwen2.5-1.5B 93% within 20 runs, maximum 160; Table 1's 100% headline with a 20-run caption needs that qualification. §4 uses an empty system message. This is stronger access than user-text insertion and does not establish EAGLE3 slowdown. A short scoped mention is appropriate; do not inherit an untuned, twenty-attempt 100% claim. No code audit was performed. [Original](https://arxiv.org/html/2610.07125v1).

## Suggestions and limits

1. Keep “best-supported first optimizer ablation” explicitly tied to ease of isolating proposal rules, rather than universal empirical superiority. The recommendation could change after native-gradient validation, a matched-compute pilot, or evidence that another search transfers better under the same permissions and utility gate.
2. For learned agents, give both unamortized preparation cost and a declared reuse scenario; do not hide training/library construction by calling it an already available asset. For different search costs, plot quality-qualified outcomes against both query and total compute budgets rather than forcing incompatible notions of one “step.”
3. For the training proposal, predefine treatment/control data-size and training-compute matching, initial-state pairing, data-generation versus training-seed replication, all-response versus valid-response denominators and utility. The report is a research direction, not a complete frozen training protocol. Strict stochastic verification concerns output distributions; identical seeds need not produce pathwise-identical samples across different draft paths.
4. The report is readable and keeps claims close to caveats. A short plain-language priority sentence is more useful than expanding the already long method table with every screened lead. Preserve unfamiliar access and score qualifications even if prose is shortened.

This auditor independently checked the three requested general-method claims, current cost inputs/arithmetic, the proposed design and the specified competing leads. SSD implementation details, all direct-attack claims, every publication date, training-replication details, complete runtime forecasts and real current worker/account state are outside this audit’s independently verified scope. Local execution records were read as constraints; they were not promoted to fresh empirical or live-status claims. The concrete next action is to integrate the two remaining wording corrections, rerun the main evidence-record consistency check, and reread the final report snapshot. Full experiment protocols and native execution remain unfinished research work.
