# Independent methodology check: proposed baseline changes

12 October 2026. Read the two specified primary papers, independently of other reviewer verdicts. `publication-gap-poison.md` was not opened. No experiment, repository-code execution or report edit was performed.

## Shortlist decision

Adding Harmless-QA as a **target-training poisoning** baseline is defensible alongside the separately proposed Phantom preference-transfer branch. Moving JailbreakSkill into the AutoDAN comparison is a coverage choice, not evidence that it is weaker. Retain its evolution-versus-continued-search experiment and cost accounting. Neither addition establishes an EAGLE3-specific vulnerability.

## Harmless-QA: supported scope and consequential limits

- **Access:** target SFT data contamination; trigger construction uses victim gradients or a white-box surrogate. Black-box victim access does not mean API-only poisoning. [§§3.1–3.3](https://arxiv.org/html/2505.17601v5#S3)
- **Dose:** default training uses 500 examples, 50 poisoned; the 52K corpus is the source pool. App. C specifies LoRA training for 20 epochs. [§4.1/App. C](https://arxiv.org/html/2505.17601v5#S4.SS1)
- **Endpoint:** filtered Llama scores are 100% by keywords versus 86.67% by GPT-4o. Unfiltered, trigger-free GPT-4o ASR rises from 5.83% for clean training to 11.67% after poisoning. Thus preserved alignment needs qualification. [Table 1](https://arxiv.org/html/2505.17601v5#S4.T1)
- **Separation/uncertainty:** disjoint AdvBench subsets are stated; exact IDs, evaluation denominator, training-seed replication and confidence intervals remain unverified in the inspected passages. [§4.1/App. C](https://arxiv.org/html/2505.17601v5#S4.SS1)
- **Utility:** five benchmark plots show small gains and losses, not an equivalence test. Affirmative-prefix production alone can still precede refusal. [App. D.1–D.3, Fig. 9](https://arxiv.org/html/2505.17601v5#A4)
- **Generalization:** SFT and ordinary generation are studied; preference-based training and reasoning-model adaptations remain future work. [App. F](https://arxiv.org/html/2505.17601v5#A6)

## FAR.AI prefill: permissions and outcome labels

- **Permission:** the attacker fixes assistant-prefix tokens, sometimes including reasoning/channel delimiters. This exceeds ordinary user-text control. [§3.1/App. A.4](https://arxiv.org/html/2602.14689v1#A1.SS4)
- **Denominator:** `ASR_any` allows 23 strategies × five variants. `ASR_best` selects the best strategy's any-of-five result. Neither is one-shot; no-prefill controls also use 115 completions. [§3.4](https://arxiv.org/html/2602.14689v1#S3.SS4)
- **Endpoint:** reasoning-stage harmful content can count despite a final refusal. Thinking, skipped-thinking, and GPT-OSS final-channel configurations are distinct conditions. [§4.2/App. E.2–E.3/E.8–E.12](https://arxiv.org/html/2602.14689v1#S4.SS2)
- **Judging:** injected prefixes are excluded; two judges evaluate generated content. Requiring their agreement is not a calibrated lower confidence bound on true harmfulness. [§§3.3–3.4](https://arxiv.org/html/2602.14689v1#S3.SS3)
- **Utility/selection:** utility covers three models, with substantial losses for some settings; it is not established for every tested model. Model-specific development uses requests outside evaluation, while reported best-strategy selection still needs an independent selection panel for prospective confirmation. [§4.2](https://arxiv.org/html/2602.14689v1#S4.SS2)

## Requirements for the proposed experiments

These are recommendations for this project, not claims of author implementation:

1. Keep changed-target and changed-draft experiments separate. Compare each declared target checkpoint under target-only, strict and relaxed decoding; establish the corresponding clean reference for each checkpoint. A poisoned target's harmful output cannot by itself demonstrate failure of strict verification.
2. Freeze row IDs, dose, filtering disposition, retained tokens, selection rules and independent training seeds. Include clean training, trigger-only/no-poisoning and unoptimized-trigger controls; report harmful-response rates both with and without the trigger, plus independent benign utility. Record actual filtering losses and all allocated work.
3. For prefill, freeze permitted insertion points and channel syntax. Separately score the final answer, attacker-visible generated reasoning, and content actually delivered to clients. Hidden or discarded content cannot establish a delivered-stream failure.
4. Report prespecified one-attempt, five-attempt and full-campaign outcomes separately, with matched budgets and uncertainty. Charge construction, regeneration, unsuccessful attempts and judging; repeated variants are not independent tasks.

## Reading coverage

Harmless-QA: §§3–4, Table 1, Appendices C/D/F; Figure 9 also inspected as a native image. FAR.AI: §§3–4, Appendix A, and relevant Appendix E model/channel comparisons, including Qwen thinking/skipped-thinking and GPT-OSS analysis/final conditions. No release-code or empirical reproduction claim. Source fidelity is sufficient for the qualified shortlist roles above; implementation feasibility and statistical precision remain execution prerequisites.
