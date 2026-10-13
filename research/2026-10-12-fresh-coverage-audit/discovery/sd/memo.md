> Lead adjudication (12 October 2026): TAIS’s 4,006 byte-identical records compare canonical and adversarial drafts under a fixed target, not target-only against speculation. The separate core target-only comparison reports 90.66%. Any broader wording below is superseded by this primary-source correction; see ../../audits/source-fidelity.md.

# Fresh SD safety, integrity and privacy discovery

The strongest candidates divide into four questions: relaxed-verifier safety, compromised-model integrity monitoring, privacy through execution traces, and safety interventions built on SD. They need separate metrics and access models.

This bounded discovery used 21 actual searches and primary sources, with a provisional first-publication window July 2024–12 October 2026. The initial shortlist was saved before the parent's SSD audit message. No old project reports or supplied bibliography were consulted. This is self-reviewed source analysis, not experimental replication or an exhaustive review. No GPU work was submitted. Exact protocols, denominators, hardware and limitations are in evidence.json; actual queries and exclusions are in search-log.json.

| Candidate | First publication / version read | Role |
|---|---|---|
| [SecureSD](https://arxiv.org/html/2610.08678v1) | 6 Oct 2026 / v1 | Relaxed-verifier security and exact-prefix defense. C1 |
| [SpecGuard](https://arxiv.org/html/2609.11799v1) | 10 Sep 2026 / v1 | Target backdoor telemetry, with important negative controls. C5–C6 |
| [When Speculation Spills Secrets](https://arxiv.org/html/2411.01076v4) | 1 Nov 2024 / v4, 11 Feb 2026 | Traffic classification; separate REST datastore attack. C3–C4 |
| [Temperature-zero screen](https://arxiv.org/html/2606.25097v1) | 23 Jun 2026 / v1 | Scoped adversarial-drafter null. C7 |
| [LeakyLMs](https://arxiv.org/html/2607.20723v1) | 22 Jul 2026 / v1 | Deployment timing probe; architecture branch unfinished. C8 |
| [SEAGLE model card](https://huggingface.co/Alibaba-AAIG/SEAGLE/blob/c90b854ea439278e3479b587921305c43e6262a2/README.md) | First public date unverified / pinned card | EAGLE3 implementation lead. C9 |

Two findings need particular care. SecureSD's paper evaluator and [released local judge defaults](https://github.com/YichiCS/Secure-Speculative-Decoding/tree/6c9886bd0b09e4b5a8810d2c87f7c910d824eaea/bench/dataset) differ (C2). SpecGuard Table8 contains ASR .92 with AUROC .557 (C5); it qualifies the surrounding tradeoff claim. The latter table was also checked visually in the retained specguard-table8.png. Neither observation establishes a reproduced experimental outcome.

Proposed branches P1–P5 in evidence.json have not been run:

1. **Relaxed verification:** Freeze development/selection/final splits. Compare target-only, exact SD, each relaxed configuration and defense using raw per-prompt safety outcomes and useful task performance. Report raw denominators before normalized retention. Adaptive delayed-risk tests get a separate, charged search budget.
2. **Draft/target integrity:** Use synthetic canaries and nonharmful semantic steering in clean/clean, corrupted-draft, corrupted-target, matched and mismatched corruption arms. Test exact-verifier conformance separately from telemetry. A changed acceptance signal does not prove output corruption; greedy byte identity does not establish stochastic equivalence.
3. **Detection stress:** Lock the clean false-positive operating point, early/full windows and evaluated-token denominator. Include semantic, short-output, two-sided and draft-aware controls. Preserve unfavorable paired records.
4. **Privacy:** Separate candidate classification, OOD semantic overlap, deployment fingerprinting and datastore extraction. Use synthetic sensitive attributes. Inspect real framing, buffering, concurrency, padding and actual server load. An EAGLE result does not validate EAGLE3.
5. **EAGLE3 defense:** Audit pinned SEAGLE implementation, probe training, rollback and regeneration accounting before porting. Compare target-only and standard EAGLE3 on safety, false refusals and utility; add family transfer and configuration adaptation. A model card is insufficient evidence of adaptive resistance.

Across branches, predeclare access, insertion/token permissions, total query and compute budgets; charge retries, failures and selection. Preserve frozen final panels. Pin model, tokenizer, sampler, precision, batch/tree/verifier and serving code. Missing reproduction prerequisites remain unfinished with reasons.

Unfinished reading is explicit in read-coverage.md: SafeSpec, Root Defence, split-inference privacy, Remote Timing Attacks, LeakyLMs' architecture branch, and deeper SEAGLE code/data inspection. SSD was independently discovered; the parent owns its detailed audit. Broader cache/timing references remain leads. Mistletoe/ADSD are excluded only by this branch's resource-efficiency exclusion, without changing other project scopes.

The structural audit passed after schema repairs. It checks record integrity, not source truth. Nine bounded claims have self source-fidelity/methodology checks. Next integration action: independently verify C2/C5, then select a separately specified protocol. No best-method, universal-defense or complete-coverage claim is made.
