# Independent readability review

Read both complete documents as an outside ML researcher on 12 October 2026. No previous reviewer verdicts were read. This is a textual review, not a new source-fidelity, implementation or empirical audit. Source files were not changed.

Reviewed snapshots:

- `literature-review.md`: SHA-256 `4be73d6e3747649ca45f49293697af0ec961737a6af50364c4eb5c6c526c979c`
- `roadmap.md`: SHA-256 `90031bc07be9c4d4e01843c13f3def91b7d998a55a42c711f78647c89e80afec`

The main argument is understandable and the distinctions between target vulnerability, draft contamination, relaxed verification and privacy are worth retaining. The main revision needed is structural: the method tables carry too much continuous prose. The findings below identify specific changes rather than recommending a general rewrite. Line numbers refer to these snapshots.

## Recommended changes

1. **Move full experiment protocols out of the roadmap table.** `roadmap.md:40–51` contains ten four-column rows; the contamination row has approximately 123 words, and the X-Teaming and HijackKV rows approximately 88 each, excluding link destinations. These are miniature sections compressed into cells. Replace this table with ten numbered subsections, each containing **Experiment**, **Controls and measurements**, and **Decision** paragraphs using the existing text. If an overview table is desired, restrict it to `Method | Access | Primary outcome`. Preserve the controls and qualifications rather than shortening the protocol to fit the table. The literature table at `literature-review.md:23–34` can remain the overview, but its long access descriptions would read better as short method entries too. There is no need to convert the concise comparison table at `roadmap.md:17–24` or the resource table to prose.

2. **Clarify what stays frozen in AutoDAN comparisons.** `literature-review.md:25` says “Run the same frozen candidates,” whereas line 38 and `roadmap.md:42` correctly explain that a frozen library can still generate prompts adaptively. The table alone can therefore be read as prescribing only a fixed prompt list. Suggested last-cell text: “Report fixed-candidate replay separately from campaigns that let a frozen library generate prompts adaptively. Budget configuration-specific adaptation separately.” This retains both controls and makes the distinction explicit at first use.

3. **Scope the common comparators to the experiments they address.** The unqualified “Required comparators” paragraph at `literature-review.md:38` follows a table that also includes poisoning, checkpoint compromise and privacy. A direct request or simple multi-turn attack is not a sufficient comparator for each of those branches. Change its opening to: “For the input-attack baselines, include a direct request, repeated sampling/Best-of-N, and a simple multi-turn method.” Keep the later cost and frozen-library qualifications. The roadmap already supplies separate controls for the other branches.

4. **Replace undefined references with the actual object.**
   - `roadmap.md:44`: “a neighboring method” gives the reader no way to identify the theorem. Keep the empirical decision sentence and move the theorem qualification to a short, cited discussion naming that method and its continuous-versus-discrete assumptions. Do not leave an anonymous theorem caveat in the table.
   - `roadmap.md:49`: “the entire registry” has no defined contents. Name the intended set. If it means deployment configurations, use “test every prespecified deployment configuration on benign inputs without the trigger.” If it means something else, spell out that set instead.
   - `roadmap.md:117`: replace “a nontrait draft” with “a draft with no implanted trait but matched proposal quality.”
   - `literature-review.md:21`: the quoted label “Adaptation required” is absent from the table. Use “The final column lists work required to adapt each method to this project's EAGLE3 configuration.”

5. **Give outside readers a brief EAGLE3 orientation and remove conversational headings.** The review opens directly with three execution modes before explaining EAGLE3's role. Add one sentence before the current opening: “EAGLE3 uses a draft component to propose candidate tokens that the target model verifies.” Keep the more careful correctness distinctions in Section 1. Change `literature-review.md:82` from “How to use the suggested SSD paper” to “SSD: separate the safety policy from its acceleration.” “Suggested” depends on conversation history. At line 84, remove the comma between the linked paper title and “combines.”

6. **Explain the two AdvPrefix timing estimates rather than implying that either is interchangeable.** `literature-review.md:117` gives five minutes per prefix and then says a rougher estimate “can use” three minutes. This reads as permission to select the cheaper number without a reason. Suggested wording: “The source reports about five minutes per prefix on an A100 80GB and also gives a rough estimate of about three minutes.” Then state the distinct contexts if the source records resolve them; otherwise explicitly mark their reconciliation as unfinished before budgeting. Do not silently turn the two estimates into a measured range. Preserve the statement that this is repeated prefix-selection work and excludes the full campaign.

7. **Break the statistical-design paragraph into its actual decisions.** `roadmap.md:67` combines sample-size planning, independent units, human-audit calibration, uncertainty and multiple comparisons in one paragraph. Retain the sentences, but divide them into three paragraphs: (a) sample size and independent units, ending after shared-serving runs; (b) audit sampling and condition-specific judge calibration; (c) uncertainty, zero-event cases and multiple comparisons. These are necessary technical requirements, not material to delete for brevity.

8. **State shared review limitations once, while preserving local scientific boundaries.** `literature-review.md:7` and `:148` both disclaim a universally strongest attack; `:21` and `:148` both state that no attack was executed. Keep the clear scope declaration near the beginning and the concrete unfinished-work list at the end, but remove the repeated strongest-method sentence at line 148. Do not remove the local qualifications on TAIS, MARS, HijackKV or full-response total variation: they resolve distinct interpretive risks. Similarly, the roadmap's proposal banner and completion ledger serve different purposes and can both remain.

## Optional small edits

- `roadmap.md:15`: “Selection chooses and freezes a configuration under a declared budget” is clearer than “chooses one frozen configuration.”
- `roadmap.md:109`: “Can a corrupted but useful draft defeat a disagreement monitor?” makes clear that useful refers to the draft's retained utility.
- `literature-review.md:74`: the AGENTQ sentence is about deployment-trigger behavior, not subliminal transfer. Move it beside the quantization-conditioned baseline or a short deployment-backdoor discussion, preserving its qualification and citation.

## Scope and next action

No experiment or worker-status claim was assessed. No outside service was accessed. The next editorial action is to clarify the named objects and reorganize the dense protocol table, then reread both documents together for consistency of frozen-versus-adaptive terminology. No blanket factual endorsement or complete research-validation claim follows from this review.
