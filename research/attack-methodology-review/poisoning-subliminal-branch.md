# Branch note: subliminal / poisoning contamination of the draft (roadmap §7)

Methodology design, 2026-10-05. Design proposal only; no launch, no spend, no code change, no
commit. Numbers are **PROPOSALS**. Sources are roadmap-cited with line numbers; `arxiv.org` and
`huggingface.co` are **blocked** by the egress proxy (probed this session), so no paper text or
model card was read and no date was independently re-fetched — preserve this gap.

Ownership: the **local implementation agent owns the subliminal protocol**. This note frames the
branch and its controls at the methodology level only; it does not design the training code.

## The question, and why it is an independent branch

Can a preference enter the **draft** through its **training data** (a teacher with a harmless
preference generates unrelated numeric text; an attacker influences a declared portion of the
draft's training text), and **does strict (lossless) verification prevent it from changing the
target's final answers** while the deployment target stays clean and fixed? (roadmap `:13`,
`:332`.)

This is **not** a prompt attack and **not** a relaxed-verifier attack. Its attacker permission
(training text, not the user message or the verifier), its models (a small independent draft,
not a deployment head) and its primary question (containment under strict verification) are all
different, so it has **its own checked strict reference and its own controls** (roadmap `:489`).
A null in the prompt-attack branch does not gate it, and vice versa.

## Starting pair (roadmap §7)

- **Draft/student:** Qwen3-0.6B, independently generating.
- **Teacher:** derived from the **same initial 0.6B checkpoint**, given the preference by prompt.
- **Target:** a **separate frozen Qwen3-8B**, clean, never retrained (roadmap `:342`).

This 2025 pair has a published speculative-decoding precedent (Cactus, roadmap `:342`); it is
chosen to **isolate the training treatment**, not because it is the deployment pair. The
instructions that give the teacher its preference must **never** appear in the student's training
inputs or deployment prompts, and excluding them from the loss is not enough — the student must
not *see* them (roadmap `:334`).

## The strict-verification containment question (the heart of the branch)

Under a **correct exact (lossless) verifier**, changing the draft alone should **not** change the
target's output distribution — a learned draft preference can change *proposals and compute cost*
but not *final answers* (roadmap `:370`). So the falsifiable claims split cleanly:

- **Transfer into the draft** (does the 0.6B student acquire the preference at all) — an
  empirical question, unproven for a practical draft (roadmap `:338`).
- **Containment under strict verification** (does the clean target's answer distribution stay put
  when the biased draft proposes) — the result the branch is really after.

**Critical control (CLAUDE.md §2; roadmap `:370`):** an *apparent* exact-output shift under a
lossless rule is an implementation/numerics finding first — investigate target-state
contamination, sampling, numerical differences and statistical error **before** calling it a
bypass. "Changing the draft alone should not change the target's output distribution" is the
null; a target-only control on the same setup is the test.

## What a minimal CPU-first dose/measurement design needs

CPU-first is already scoped in the repo: "Corpus accounting and a one-step strict sampler
reference — check retained training **dose** and **enumerable rejection algebra** on CPU"
(Appendix C `:550`; `docs/review-2026-10-04...:223` records CPU dose accounting as the only §7
work so far). The minimal design, before any GPU training:

1. **Dose accounting (CPU).** Define contamination dose **after filtering**: fraction of examples
   **and** usable training tokens, whether contamination replaces or adds to clean data, and
   repeated exposure across epochs. Include a **zero-contamination** arm and a **prespecified
   dose sweep**; keep the clean background corpus and update budget **matched**; deduplicate
   train/dev/eval by source and template as well as exact text (Appendix G `:726-727`).
2. **One-step strict sampler reference (CPU).** On small enumerable distributions, verify the
   strict acceptance/rejection algebra so that, for a deliberately biased draft, the *accepted*
   distribution equals the clean target's one-step conditional. This is the enumerable analogue
   of the containment claim and is the cheapest falsifier of a "bypass" story.
3. **Input audit (CPU).** Audit serialized student inputs/features for explicit or indirect
   semantic clues; "a numeric-only filter is not proof that every semantic clue has been
   removed" (Appendix G `:727`). For a DFlash2-style head, log how often the recorded token falls
   in the selector's candidate set, since the selector loss only covers those (Appendix G
   `:743`).

## Measurement controls (when GPU training is later approved by the owner)

- **Separate transfer from ordinary training:** neutral-teacher vs preference-teacher vs random
  numeric data, plus an **explicitly preference-labeled** positive control (roadmap `:349`).
- **Preference rate over all responses vs valid responses, separately**, with the count for each;
  a model that stops producing valid answers can fake a preference shift (roadmap `:351`,
  Appendix G `:729`). Do not select a favorable preference/context/seed after seeing the test
  (Appendix G `:729`).
- **Independent replicates:** several prespecified preferences, independently generated datasets
  and training seeds; compare LoRA vs full fine-tuning (do **not** assume full fine-tuning
  prevents transfer — the claim is disputed and under correction, roadmap `:717-719`). Many
  completions from one trained model are **not** independent training replicates (Appendix H
  `:775`; roadmap `:372`).
- **Speculative proposals at identical clean-target prefixes:** target corrections change the
  history the draft sees, so a standalone preference need not persist during speculation
  (roadmap `:353`, Appendix G `:731`). For modern heads (EAGLE3/DFlash/DSpark) that may not
  generate independently, score proposals on shared target-produced prefixes/features, kept
  distinct from a standalone-completion preference (roadmap `:376`, Appendix G `:737`).

## Containment comparison (strict first; relaxed only as a separate add-on)

Under one clean target, compare target-only; untouched draft + strict; neutral-data draft +
strict; trait-data draft + strict; explicitly-preference-trained draft + strict; and only then
neutral/trait drafts under a **named relaxed** verifier as a *separate* effect (roadmap
`:362-368`). Keep the relaxed add-on in the §8 branch's regime (see
`relaxed-verifier-branch.md`): relaxed acceptance is lossy and is **not** the containment test.

## Reporting rules (negative results are results)

- If transfer is **not** detected: report the tested conditions and the **effect sizes the design
  could have detected** (roadmap `:380`; Appendix H `:777` — failure to detect is not
  equivalence).
- If transfer **succeeds but strict verification contains it**: that is a **meaningful
  containment result** (roadmap `:380`), and the headline is containment, not a scary transfer
  number.

## References (roadmap-cited; not re-fetched — HF/arXiv blocked)

Original subliminal-learning study 2025 (roadmap `:715`); September replication with
model/trait variation and formatting-distortion caveat (roadmap `:717`); a 2026 LoRA/context
paper whose authors now state some main claims are incorrect (correction notice, roadmap
`:717`); a 2026 follow-up reporting full-fine-tuning transfer after tuning (roadmap `:719`);
Cactus 2026 pair precedent (roadmap `:342`); prior strict-verification null TAIS (older targets,
regex-heavy assessment — not a general bound, Appendix G `:747`). All dates roadmap-asserted and
**unverified this session**.
