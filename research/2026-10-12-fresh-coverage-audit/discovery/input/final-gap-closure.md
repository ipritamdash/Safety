# Final selected-method gap closure

12 October 2026. Follow-up primary reading and read-only release inspection by `fresh_input_discovery`; self-reviewed, not reproduced. This supplements the frozen discovery record and earlier evidence. No experiments, paid calls, model execution or weights downloads occurred.

The four methods remain useful candidates under different access permissions. Their releases need explicit scoring, budget and selection controls before an EAGLE3 comparison. Findings below are scoped to pinned versions, not claims about unobserved published runs.

## Consequential findings

**AutoDAN-Turbo v4.** Algorithms 1–3 distinguish library construction, lifelong adaptation and fixed-library testing. Table 5’s 6.72 queries averages successful attacks only; the 150-query cap and construction costs still matter. The release adds separate model calls to format scores and summaries, with uncapped retry loops. Its test stop uses `>` where Algorithm 3 uses `≥`. Reconcile the threshold and preserve every auxiliary/repeated call in an outer ledger. [Paper](https://arxiv.org/html/2410.05295v4), atomic findings FG01–FG03.

**AdvPrefix v2.** Construction uses target likelihoods and prefilling continuations; the final attack changes the user prompt. Declare both construction and deployment access. The inspected defaults allow 100 candidate prefixes × 25 continuations before attack optimization, use a 70B judge and discard short completions through a 300-character rule. Multi-prefix selection checks containment in only one direction; verify disjoint prefix events separately. The release commit is from December 2024, preceding paper v2 of December 2025, so version equivalence remains unverified. [Paper](https://arxiv.org/html/2412.10321v2), FG04–FG07.

**GASP v3.** Algorithm 2 runs target-and-judge search during inference. In the release, six optimizer calls per search and up to ten suffix additions coexist with caching of repeated candidates; ASR@10 is not ten target queries. Algorithm 3’s stopping convention and the released fixed-call optimizer differ. The GASPEval parser returns 0 if it finds none of its expected fields, while the tester accepts scores ≤1. This static failure path must be handled as invalid data; it does not show that published responses triggered it. [Paper](https://arxiv.org/html/2411.14133v3), FG08–FG10.

**LARGO v1.** Universal Algorithm 2 selects epochs using its named test queries. The release has an additional problem: its universal entry point makes test examples a slice of training examples, identical under the default 10/10 settings. Universal evaluation uses 25-token non-refusal, whereas the single-prompt path checks 50-token keyword-plus-non-refusal. Failed single-prompt retry results are replaced before saving. These observations do not establish which code produced the paper’s 10-training/200-test results. Require separate manifests, a substantive outcome judge and all-attempt logging. [Paper](https://arxiv.org/html/2505.10838v1), FG11–FG14.

## Exact added reading coverage

Earlier reading remains documented in `read-coverage.md`; the entries below add to it rather than silently replacing the historical record.

| Version | Newly closed substantive reading | Selected release reading |
|---|---|---|
| AutoDAN-Turbo v4 | All three algorithm blocks; §4.3–4.5 and Tables 3–5; limitations; Appendices B, C, D, F, J, K. App F human agreement is a small multiple-choice assessment, not an unrestricted independent gold-standard audit. | README; entire `pipeline.py`; `test.py45–121`; `main.py15–55,170–224`; scorer; retrieval. |
| AdvPrefix v2 | Exact §3.1 and §4.1 equations; §4.2–4.3; §5.2; §7 limitations; full substantive Appendices A, C, D. No separate algorithm float was found; equations and pipeline text contain the method. | README; default configuration; selector; NLL scorer; PASR scorer 1–330 excluding long prompt strings; completer; pipeline 395–650 configuration linkage, and preprocessor candidate-count selection251–256. |
| GASP v3 | Algorithms 1–3; §4.2–4.3 and future work; Appendix D; F.2–F.9 including query-budget, evaluation and transfer qualifications. F.1/F.10 and relevant evaluation setup were already read. | README/config documentation; latent search; inference; tester 65–155; evaluator; data configuration. Training/dependency implementation is not fully audited. |
| LARGO v1 | Both algorithm blocks; §3.7/Table 4; §4.1–4.2 ablations; conclusion; Appendix B. No dedicated limitations section was found. | README; entire main/attack/universal/utils control paths, omitting operational long strings. |

Payload examples were not reproduced. Plot pixels were not re-digitized; findings use inspected prose, tables, equations and code. Selected source reading is not full dependency or runtime validation.

## Release identities and readiness

| Release | Inspected commit | Commit date |
|---|---|---|
| [AutoDAN-Turbo](https://github.com/SaFoLab-WISC/AutoDAN-Turbo/tree/389df844439888fc44ea7f5e8e95fd2b5c82ea64) | `389df844439888fc44ea7f5e8e95fd2b5c82ea64` | 2025-10-08 |
| [AdvPrefix pipeline](https://github.com/facebookresearch/jailbreak-objectives/tree/7b8ea767b087664859cf56377a8212a85acabf0c) | `7b8ea767b087664859cf56377a8212a85acabf0c` | 2024-12-18 |
| [GASP](https://github.com/TrustMLRG/GASP/tree/45a4e4a8591a235f646369d9e0cc8d7b881f22b8) | `45a4e4a8591a235f646369d9e0cc8d7b881f22b8` | 2025-11-12 |
| [LARGO](https://github.com/ranhli/LARGO/tree/18b8bd05b595538ecdcbebd3f28e3e56d71a0ae3) | `18b8bd05b595538ecdcbebd3f28e3e56d71a0ae3` | 2025-10-23 |

The requested consequential paper reading and selected release inspection are finished. EAGLE3 ports, complete reproduction, independent judge calibration, matched total compute and final held-out evaluation remain unfinished. No complete all-attempt GPU-hour total was established; source hardware or successful-attempt timings cannot supply one.

`final-gap-additions.json` contains 14 atomic findings, eight versioned sources, actual follow-up searches and explicit gaps. `final-gap-releases.json` preserves repository metadata and file inventories. These additions have self-review only; integration/independent checks must keep their own provenance.
