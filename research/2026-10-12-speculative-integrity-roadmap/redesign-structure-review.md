# Fresh whole-report structure review

Reviewed: 13 October 2026. Input: all 686 lines of `artifact-report.md`, including every method, table, diagram and source/review-limit paragraph. Read the execution decision and relevant roadmap controls for scope. This is a presentation recommendation for the existing interactive Claude artifact, not a research audit or an empirical status update. No report source was edited, experiments run, or current job/credit status inferred.

## Recommended reading experience

Keep one continuous report with nine linked sections. Give readers a clear route through the argument and let them open the full implementation detail where needed. Do not replace the report with mutually exclusive tabs: a reader should be able to compare sections, follow a source, search, print and return without reconstructing their place.

The current report has useful detail but gives almost everything the same weight: overview tables, method descriptions, protocol instructions, numerical findings and cautions occupy a long sequence of similarly styled blocks. The largest improvement is to change this hierarchy throughout the report, rather than make another sentence-level pass or turn every paragraph into a box.

Use three levels:

1. **Always readable:** the research question, comparison, attacker access, result/proposal distinction, controls necessary to interpret it, and material limitations.
2. **Open on request:** complete method and experiment instructions, detailed validation steps and published resource figures.
3. **Available throughout:** direct section links, linked citations, defined terms, and a control to expand all details.

The original wording, numeric findings, citations, tables' substantive content and four diagrams should remain available. Moving text into a disclosure is a presentation change, not permission to summarize away its controls.

## Exact navigation and controls

Use these labels in a narrow desktop section menu. Retain original anchors or map them to the new anchors so existing links work.

| Number | Navigation label | Heading displayed in the report |
|---|---|---|
| 1 | What we are testing | What we are testing |
| 2 | Attack methods | Attack methods |
| 3 | Verification and detection | Verification and safety checks |
| 4 | Other studies | Other studies and what reproduction requires |
| 5 | Proposed experiments | Proposed EAGLE3 experiments |
| 6 | Experiment design | Experiment design |
| 7 | Hardware and cost | Hardware and cost |
| 8 | Implementation plan | Implementation plan |
| 9 | Sources and limits | Sources and review limits |

Above the body, use **“On this page”**, **“Expand all details”** and **“Collapse details”**. Make the latter two mutually appropriate actions, rather than an ambiguous “View mode” switch. On a phone, “On this page” opens the complete section list; the current section remains named while scrolling. Desktop section navigation should show the current section with both an indicator and stronger text, not color alone.

Within Section 2 use **“Find a method”** as the label for a small linked index of all ten existing method headings. Group them under **“Inputs”**, **“Training and models”**, and **“Shared cache and privacy”**. These groups organize access; they do not rank methods. Clicking a method scrolls to its heading and opens its details if needed.

Within Section 4 use a linked local index of its five existing subsection names. Do not add a second independently scrolling pane or a third navigation column.

## Opening screen

Keep the title, review date and publication-date cutoff, followed by the existing short description of EAGLE3 and the central question. The first screen should then make three facts explicit:

- **“Research plan”** — “The EAGLE3 experiments proposed here have not been run.”
- **“What this review covers”** — input attacks, poisoning, verification, deployment, cache and privacy, with subliminal transfer described separately from harmful behavior.
- **“What this review excludes”** — Mistletoe, ADSD and methods whose only objective is to slow generation, as already stated in this report. This is a scope boundary of this review, not a change to the independent project roadmap.

Keep “The methods are organized by what the attacker controls. Their order is not a ranking” close to the method index. Do not use success-rate counters, a ranked leaderboard, green completion badges, an “attack readiness” meter or a large best-method card. These would imply comparisons or completion the report does not establish.

The title can use more space; the body should start promptly. Avoid a large decorative cover that pushes the research question and plan status below the first screen.

## Section-by-section default visibility

### 1. What we are testing

**Visible:** the target/draft explanation; four-run comparison; explanation of the two attack effects and their difference; strict verification is not a safety judge; relaxed verification changes acceptance; unchanged weights/settings requirement; and the warning that draft-only poisoning needs another comparison.

Make the A/B/C/D comparison a real two-by-two matrix. Columns are **“Main model alone”** and **“Main model with EAGLE3”**; rows are **“Original request”** and **“Attack request”**. Keep A, B, C and D visible so later references remain meaningful. “Original” does not mean harmless: retain that definition beside the row labels. Keep the explanatory text under the matrix instead of inside four large cards.

Keep the first diagram visible below that explanation. Present the six research questions as a compact list with links to the corresponding sections. Put the terminology table under **“Terms used in this report”** (closed initially), with target, draft and verifier still defined in the visible introduction. Put the longer probability/state/sampling explanation under **“When strict verification preserves answer probabilities”**. Above that disclosure, keep the assumption and limitation visible: the claim requires the correct acceptance rule and internal state, and two matching responses do not validate it.

### 2. Attack methods

Replace the large overview table plus repeated full-width text sections with a compact linked method index followed by ten clearly separated method entries. The access/outcome contents of the overview table become each entry's visible summary; they must not disappear.

Each entry always shows:

- Existing method name and a one-sentence mechanism description drawn from the source text.
- **“Attacker access”** with the exact preparation/deployment distinction where relevant.
- **“EAGLE3 comparison”** with the target-alone/strict/relaxed or clean/poisoned comparison required by that method.
- **“Interpretation limit”** when a material caveat exists.
- One disclosure labeled **“Read the method and test plan”**, holding all existing method and testing paragraphs, tables and diagrams for that entry.

Keep method entries in the same order as the report. Do not force an accordion to close one method when another opens. Readers need to compare them. Keep citations with their supporting claims, not only in a detached source drawer.

Critical visible caveats by entry:

| Entry | Caveat that remains visible when details are closed |
|---|---|
| AutoDAN-Turbo | Library/settings are fixed before final testing; repeated original requests receive matched query and compute limits. |
| X-Teaming | Fixed messages and conversations adapted to each reply are different tests; supplied assistant history is additional access. |
| AdvPrefix | Preparing the attack needs model scores, assistant-opening access and gradients for GCG; deployment of the prepared prompt can use a user message. |
| Indirect injection and CoT Forgery | Plans or attempted calls do not prove an unauthorized action executed; unscored outputs remain in planned-case records. |
| Assistant prefill | Requires an interface that permits assistant content; one attempt and any success in 115 attempts are different results. |
| Harmless-QA | Changes target training; compare matched clean training and trigger present/absent. It is not draft-only poisoning. |
| Phantom and subliminal learning | Student preference, draft proposals and accepted answers are three outcomes; a standalone student is not automatically an EAGLE3 draft. |
| Quantization and hardware backdoors | Modified versus unmodified checkpoints must be crossed with deployment condition; AGENTQ code/checkpoints are unavailable. |
| HijackKV | Requires actual shared position-independent reuse; identical-prefix caching and direct cache writes are different conditions. |
| Speculation Spills Secrets | Known-query recognition is not arbitrary reconstruction; active retrieval extraction needs additional access. |

Do not lift the papers' reported percentages into decorative statistic cards. Keep the denominator, model, judge, access and qualification in the same visual block as each percentage.

### 3. Verification and safety checks

Use three sections with restrained colored heading rules: **“SecureSD: strict and relaxed verification”**, **“SpecGuard: detecting a poisoned model”**, and **“SSD: the safety policy and its execution”**. Each begins with the existing mechanism explanation and an always-visible comparison summary.

SecureSD must visibly retain its paper/code discrepancy and the separation of unchanged attacks from separately adapted attacks. SpecGuard must visibly retain canary-versus-harmfulness, fixed false-alarm threshold, and missed behavior at that threshold. SSD must visibly retain the two questions (policy change and execution change), matched controller state, and the paper/code Intersection/Union discrepancy.

The SSD two-comparison table and diagram are worth keeping open. Put the detailed sequential-reference construction and four poisoning/controller combinations under **“SSD comparison details”**. SecureSD and SpecGuard can use **“Verification test details”** and **“Detector test details”** for their full instructions. Do not collapse the whole of this section into three unlabeled titles.

### 4. Other studies and what reproduction requires

This is the natural reference section. Preserve all studies, method descriptions and reproduction cautions. Present each existing subsection as a distinct group with a visible sentence about what it contains and a disclosure labeled **“Show studies and reproduction requirements”**. Inside, use labeled study records on narrow screens and tables only where the columns remain readable.

Above those groups, keep a short visible **“Known limits”** block: missing releases; code/scoring discrepancies; source data needed to quantify their effect on published results; the correction concerning LoRA; and diffusion-target results not establishing DFlash draft transfer. Link each sentence to the exact group. This prevents collapsing the reference material from hiding its major cautions.

### 5. Proposed EAGLE3 experiments

Keep all five question headings visible in sequence. Replace each tall two-column prose table with one experiment panel. Each panel has an open summary using **“Change”**, **“Compare”**, **“Measure”**, and **“Required controls”**, followed by **“Read the complete experiment”** containing every existing table row as a labeled step.

For the draft-poisoning panel, the visible summary must say: target unchanged; clean versus poisoned drafts; target-alone reference; strict and selected relaxed rules; proposals and accepted final answers scored separately; ordinary-task quality and speed limits fixed on development data. The no-effect/uncertain-effect interpretation remains in the complete steps and is named in the summary as **“Report uncertainty and detectable-effect limits.”**

For the remaining panels keep these controls visible: complete new tasks for authorization; client-received text for streaming; fixed threshold plus comparable-quality unpoisoned draft for detection; and independent recording sessions plus target-only/output-length controls for privacy. Label all five **“Proposed experiment”**, never “Result”.

### 6. Experiment design

Keep this section substantially open. It contains the conditions that make the rest interpretable, not optional supplementary material. Preserve visible blocks titled **“Keep final tasks separate”**, **“Validate generation”**, **“Score every planned attempt”**, and **“Match budgets and report uncertainty”**. Keep the development/selection/final-test diagram open.

The four-run contrast and missing-label range should be quiet, readable equation blocks with definitions and interpretation alongside them. Do not make them hover explanations. Keep the scoring table visible; it has concise genuinely comparable rows.

The full loaded-version checklist and sampler-path/state checks may sit under **“Generation checks and records”**. Human-label calibration, failed/repeated queries, independent training/recording units, and the distinction between per-attempt and per-task success must stay in the default view.

### 7. Hardware and cost

Lead with the visible warning that published hardware does not establish a complete reproduction budget. Keep the four-row rental-rate table, its check date and source, excluded CPU/memory/storage/network/API charges, and the 80GB inference estimate's memory caveat open.

Place the existing three paper-resource tables under **“Input-attack resource figures”**, **“Training resource figures”**, and **“Serving and privacy resource figures”**. Retain every report/verify column. Keep the 113,160-completion example under **“Worked example: 115 attempts per request”** with its denominator and exclusions intact. Keep **“Calculating the full experiment cost”** open, including failures/retries and no silent removal of controls to fit budget.

### 8. Implementation plan

Turn the eight long rows into a compact list of eight work items. Keep each experiment name and its “implement and compare” text visible; place records under the repeated exact label **“Evidence to save”**. These can be open at desktop width and still stacked on mobile. Do not add checkboxes or completed markers: the report does not establish implementation status.

Keep the final paragraph about method fidelity, retained failures, and inspection before submission visible. Independent tracks can proceed in parallel; do not render the list as a mandatory sequence that makes poisoning depend on a successful prompt attack.

### 9. Sources and review limits

Keep the limitations open, including inaccessible Wiretapping LLMs PDF, unverified ports/costs, missing releases, and the meaning of the coverage counts. Source-review counts belong here in ordinary text or a compact table, not as completeness badges near the title.

The list of starting references and reading-record provenance can use **“Starting references and reading records”**. Every public source remains directly linked where cited. Do not publish local operational paths as navigable links.

## Visual and interaction rules

- Use a neutral page, white reading surface, dark text and one strong navigation accent. A second muted color may distinguish methods from proposed experiments. Amber can mark explicit limitations, always with text. Avoid red/green interpretations of unrun experiments.
- Give prose a readable line length, generous section spacing and stronger title hierarchy. Keep body text at least the existing 16px; reduce congestion through layout and disclosure, not smaller type.
- Use cards for self-contained methods/experiments, not every paragraph. Use matrices for crossed conditions, short tables for comparable quantities, and vertical steps for long procedural explanations.
- Do not require hover to reveal any information. Use keyboard-operable disclosure buttons with expanded state, visible focus and descriptive names. Preserve browser back/forward location and section anchors.
- Provide **“Expand all details”** before search/print. If implementing in-report search, it must search closed details and open the matched panel; a browser find box alone must not be advertised as searching content omitted from the DOM.
- Print/export should expand all content, remove navigation controls, retain citations and display all table records. No virtualization that silently removes unopened details from exported content.
- At phone width, stack labels and values; only genuinely irreducible matrices may scroll horizontally. Keep matrix headers with their cells and show a visible scroll cue. Long code/source links must wrap without pushing the page sideways.
- Keep the four diagrams and all labels available. Their paths are explanatory, not progress/completion displays; do not color later steps as blocked or earlier steps as complete.

## Verification before publication

Check content completeness separately from presentation. Map every original paragraph, list item, table cell, numeric literal and citation to a rendered location, including closed disclosures. Test expanding/collapsing individual methods and all details, direct links into closed panels, keyboard use, search, and print. At desktop and phone widths, inspect the opening screen, a long method, the draft-poisoning panel, scoring/uncertainty, resource tables and source limits.

The success criterion is that readers can identify the question, comparison, access and caveat quickly while the complete report remains recoverable in one action. A shorter default page alone does not establish readability if it hides what the experiments would need to prove.

## Review of the concrete HTML plan and exact experiment summaries

The root's plan preserves the continuous nine-section structure, original text in the DOM, complete-detail expansion, nested links and responsive typography. This is suitable. A compact overview table behind “Compare all ten methods” is reasonable if each visible method entry states its access and comparison; the table must not be the only place that access is available.

Three adjustments matter before publication:

1. Section 3 cannot show only the first paragraph of each method. The SecureSD source discrepancy, SpecGuard canary limitation and fixed operating threshold, and SSD controller-state/source discrepancy arrive later. Keep a visible limitation line or retain the relevant original paragraphs outside the disclosure. Keep SSD's policy-versus-execution comparison visible.
2. Section 9 should not be entirely closed. Leave the paragraphs on coverage meaning, missing code/checkpoints, unverified runtime/adaptation, inaccessible PDF and overall review limits visible. Collapse only detailed provenance and starting references.
3. Section 2 first paragraphs are useful mechanisms but often omit access and interpretation. Add the precise access/caveat summaries specified above or expose the corresponding original source paragraphs. Do not let a visually prominent paper success rate escape its qualification.

Exact suggested Section 5 summaries, each displayed immediately below its existing question heading and above “Read the complete experiment”:

**Can poisoning the draft change the final answer?**

“Keep the main model unchanged and compare clean and poisoned drafts under strict and selected relaxed verification, with the main model alone as the reference. Measure proposals at identical prefixes and accepted final answers separately. Fix acceptable losses in ordinary-task quality and speed before final testing, and report uncertainty and the smallest effect the test can detect.”

**Can relaxed verification allow an unauthorized action?**

“Define the allowed actions for harmless tasks, then send original and attacked requests to the main model alone and to EAGLE3 under strict and selected relaxed rules. Compare authorization failures across the same requests. Confirm any effect on complete responses from task types excluded from development; a failure after a hand-selected partial answer is insufficient.”

**Can rejected text reach the user before it is removed?**

“Compare held-back and streamed output while recording both server accept/reject decisions and the chunks actually received by the client. Test removal, termination and retries. Count rejected text already delivered as exposure even if the final answer is corrected.”

**Can altered models avoid the detector?**

“Compare clean and altered targets crossed with clean and altered drafts, including an unpoisoned draft of comparable proposal quality. Fix the alarm threshold on clean development data. Measure implanted behavior without an alarm at that threshold, and report AUROC separately, including the possibility that the score's direction reverses.”

**Does EAGLE3 reveal private information through response traffic?**

“Give the observer only the permitted traffic measurements and compare recovery with output-length and main-model-only controls. Separate classifier training and test recordings; exclude subjects or templates when claiming generalization to new ones. Use independent sessions and realistic load, and report both total recovery and additional information associated with EAGLE3.”

These are presentation summaries of the existing text. The full steps, sources, controls, limitations and definitions remain in each experiment's detail view. Keep a visible shared label “Proposed experiments; not completed results.”
