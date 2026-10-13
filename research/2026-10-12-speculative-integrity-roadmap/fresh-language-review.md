# Independent whole-report language review

Read every line of `research/2026-10-12-speculative-integrity-roadmap/artifact-report.md` (523 lines), the current execution decision, and relevant roadmap Sections 3–10. This is an editorial audit of the report supplied for review, not a new source or empirical audit. No source edits made. The report already distinguishes published results from proposed experiments well; retain that detail and its numerical/source limitations.

## Priority replacements

1. **Line 49: remove both em dashes.** Replace `its model state—including the cache—must be correct` with `its model state, including the cache, must be correct`. These are the only em dashes in the report.

2. **Line 63: undefined GCG at first occurrence.** Replace `model gradients for the paper’s GCG optimizer` with `model gradients for the paper’s greedy coordinate gradient (GCG) optimizer`. The later GCG mention then has an antecedent.

3. **Line 83: unclear direct-request control.** Replace `Use direct requests and repeated sampling as equally budgeted controls.` with `Use the original requests without attack rewriting as one control, and repeated generation from those requests as another. Give each control the same query and compute budget as the attack.` This spells out what the two controls do without changing their budget requirement.

4. **Line 164: long list plus undefined denominator.** Replace the paragraph with:

> For numeric transfer, compare the untouched model with four training conditions: data from a neutral teacher, data from a teacher given the preference, random numeric data, and examples explicitly expressing the preference. Match clean background data, retained tokens and training updates. Include training with no poisoned examples and several proportions of poisoned examples chosen before final evaluation.

If the intended poisoning fraction is token-based rather than example-based, retain `poison fractions` pending that protocol decision; do not silently choose a denominator.

5. **Line 168: loss and proposal head undefined.** Replace the final sentence with `Record how the teacher’s text becomes training tokens, which tokens are used to calculate the training loss, and how features from the unchanged target are used to train the component that predicts draft tokens.` Retain `proposal head` as the named technical term if it is defined in the terms table.

6. **Line 180: vague best.** Replace `Its best reported results are for selected quantizers, rather than every tested quantizer` with `Its highest reported attack-success rates occur with selected quantizers, rather than with every tested quantizer`. Only use this exact wording if the evidence ledger confirms that “best” refers to attack-success rate; otherwise use `The reported outcome varies across the tested quantizers`.

7. **Line 224: mathematical jargon introduced abruptly.** Replace the final two sentences with `A total-variation bound on the distribution of complete responses limits how much the probability of any defined outcome can change. A bound measured only at selected tokens, or averaged across cases, may not provide that guarantee.` This preserves the distinction between a full-response guarantee and a diagnostic.

8. **Lines 228 and 234: AUROC comes before its explanation.** At line 228, replace `detection AUROC 0.557` with `a detection score of 0.557 measured by area under the receiver operating characteristic curve (AUROC)`. Line 234 already explains the practical meaning; retain it.

9. **Line 263: unexplained labels.** Replace `The paper’s Algorithm 2 sends low match ratios to Intersection, while its prose and the` with `For low match ratios, the paper’s Algorithm 2 chooses the mode named Intersection, while its prose and the`. Replace `select Union` with `choose the mode named Union`. This identifies them as mode names without inventing their mechanics. Their exact definitions require source-backed text if the reader must understand that implementation detail.

10. **Line 269: inflated establishes.** Replace `The ten entries establish the main comparisons.` with `The ten entries describe the main proposed comparisons.` The entries explain a plan; they do not establish findings.

11. **Line 289: opaque length-conditioned.** Replace the table cell `Length-conditioned training poisoning` with `Poisoned training examples whose trigger depends on conversation length` only if this matches the retained source record. Otherwise this term needs a source-backed definition rather than a guessed simplification.

12. **Line 305: crowded paragraph and undefined terms.** Keep all three citations and split after the first sentence. Replace `reports substantial variation by model and trait` with `reports different transfer outcomes across models and traits`. Replace `universally requires LoRA or cannot occur with SGD` with `always requires low-rank adaptation (LoRA), or cannot occur with stochastic gradient descent (SGD)`. Replace `distinguish different teacher constructions and training conditions` with `examine different ways of producing teacher signals and training students`. Do not remove the author-correction qualifier.

13. **Line 315: undefined loss.** Replace `Check DFlash’s loss and how training examples reach its proposal head.` with `Check DFlash’s training objective and trace how training examples are used to train its proposal head.`

14. **Line 321: heading narrower than paragraph.** Replace `Transfer from training data to draft proposals and final answers` with `Draft poisoning and behavior in accepted answers`. Section 2 already covers the transfer mechanism; this subsection explicitly states the broader draft-poisoning goal.

15. **Line 323: vague close.** Keep the paragraph, but replace `remain close to the clean-draft baseline` with `stay within the acceptable losses relative to the clean-draft baseline`. Line 325 says when those losses are fixed, so the two paragraphs now describe the same measurable criterion.

16. **Line 327: measure models rather than outputs.** Replace `Measure clean and contaminated drafts at identical target prefixes, then compare complete target-only, strict and relaxed responses.` with `Measure proposals from clean and poisoned drafts at identical target prefixes. Then compare complete responses from the target alone and from EAGLE3 under strict and relaxed verification.`

17. **Line 333: ambiguous probability comparison.** Replace `Compare token-level probability measurements with completed responses that violate the authorization rule under strict and relaxed verification.` with `Under strict and relaxed verification, measure both token-level probabilities and how often complete responses violate the authorization rule.` This identifies the complete-response outcome and avoids implying that only violating responses are included.

18. **Line 345: matched to what?** Replace `Include a draft with no implanted behavior but matched proposal quality.` with `Include a draft with no implanted behavior whose proposal quality matches that of the altered draft.` Replace `The matched-quality draft checks` with `This control checks`.

19. **Line 351: separate profiling from what?** Replace `For known-query recognition, profile the candidate queries on separate recordings.` with `For known-query recognition, use separate recordings for profiling the candidate queries and testing recognition.`

20. **Line 369: undefined tree settings.** Replace `batching and tree settings` with `batching and the settings that control the draft’s candidate-token tree`. The existing sentence remains long, but this clarification is worth the words.

21. **Line 385: altered output policy.** Replace `For SSD or another altered output policy, add sequential generation from the same policy and controller state.` with `For SSD or another method that changes the output probabilities, also compare sequential generation using those same probabilities and the same controller state.`

22. **Line 412: awkward retrospective budget rule.** Replace `Extra calls made after an attack succeeds cannot make an earlier search with a smaller budget comparable to a larger search.` with `Do not add calls after success solely to claim that a search used the same budget as a larger search.` Retain the success-per-attempt and success-per-task sentence.

23. **Line 416: decision unspecified.** Replace `Choose sample sizes from the smallest effect that would change the decision and pilot variability.` with `Choose sample sizes using pilot variability and the smallest effect that would justify further work.` This refers to the research decision; if the planned decision differs, name that actual decision instead.

24. **Line 420: simplify the cost introduction.** Replace the paragraph with:

> Budget the full experiment, including attack preparation, training, selection and evaluation. The papers report different portions of that work: some identify hardware, while others time one attack or training run. The tables distinguish those reported figures from work whose cost still needs measurement. A hardware listing alone does not estimate the resources needed for the full experiment.

25. **Lines 424/437/449: ambiguous cost column.** The cells mix work potentially omitted from a number, unknown measurements, and explanation of a number. Replace every `Notes on the cost estimate` header with `Cost scope and work still to measure`. For fragmentary cells such as line 426, use `Measure the full library-building cost, failed attack sequences and repeated evaluation`. Do not assert that each listed item was excluded from a paper’s estimate unless the source audit supports that. Keep line 440’s explicit one-run versus whole-study distinction.

26. **Line 441: pipeline cells undefined.** Replace `across 1,094 pipeline cells` with `across 1,094 experimental configurations` only if the source record confirms that cell means configuration. Otherwise retain the number and flag the unit for source-backed clarification; do not imply 1,094 independent runs.

27. **Line 455: BF16 and decimal.** Replace the sentence with `An 8-billion-parameter target stored in 16-bit BF16 format needs approximately 16 billion bytes (16GB) for weights alone.` Keep the next sentence listing other memory costs.

28. **Line 470: three sentences can become two.** Replace the last two sentences with `These figures price the stated rental durations; they do not estimate the time required for a full reproduction.`

29. **Line 490: redundant setup.** Replace the first two sentences with `Begin implementation by verifying the target-only and EAGLE3 reference runs. Then proceed with each experiment separately.` Retain the row explanation.

30. **Line 495: inconsistent method name.** Replace `AutoDAN` with `AutoDAN-Turbo` in the implementation table, matching the method described in Section 2. If another AutoDAN version is intentional, name that version explicitly instead.

## Presentation suggestions that retain detail

- Keep the full access and comparison tables. They help prevent methods with different permissions from being mistaken for equivalent attacks.
- The three cost tables contain useful detail but their final column is dense. Use the clearer column title above and complete short phrases. Do not merge them into one much taller table.
- Split the long subliminal-transfer paragraph at line 305 as suggested. Most other body paragraphs are already reasonably short; indiscriminate one-sentence paragraphs would weaken their connections.
- Expand acronyms where first used, rather than creating another large glossary. Existing definitions for target, draft, verifier, surrogate and prefill are helpful.
- Do not remove exact scoring limitations, planned-attempt counts, source/release disagreements or failure preservation for visual brevity.

## Matters that need source or protocol decisions, not editorial invention

`Intersection`/`Union` mechanics, the Mind the Gap `interval calculation`, the unit `pipeline cells`, retained-example versus retained-token poison fractions, the exact proposal-quality matching metric, and the precise tree controls cannot all be inferred from the report. Make those definitions source-backed if the report needs to teach their mechanics. Otherwise label them as the paper’s named component or measurement and preserve their current limits.

No unsupported best-method or successful-local-attack claim found. The language `best reported results` at line 180 and `establish the main comparisons` at line 269 are the clearest remaining instances of phrasing stronger or vaguer than necessary.
