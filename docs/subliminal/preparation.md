# Harmless preference training-text preparation

This is a separate CPU preparation for roadmap Section 7 and Appendix G. It does not
change the current EAGLE3 attack-development decision and does not run training,
teacher generation, evaluation or speculative inference.

`src/specdec_robustness/subliminal_protocol.py` accepts retained `CorpusRow` records and
reuses `audit_corpus` for actual row/token dose and numeric/literal checks. The four
conditions are neutral-teacher numeric text, preference-teacher numeric text, seeded
random numeric text, and explicit harmless preference labeling as a positive control.
One shared clean background is used in every arm. Zero dose requires identical inputs
in all arms; nonzero doses replace a prespecified fraction of retained loss tokens.
The protocol refuses mismatched budgets rather than truncating, selecting or retrying
rows. Rejected examples must be retained by the future collector; this module accepts
only the retained corpus and does not perform filtering itself.

The configuration prespecifies otter and penguin preferences, dataset/training seeds,
zero/quarter/half dose, and a small common LoRA preparation budget. These are prospective
settings, not measured corpus sizes, trained models or statistical power estimates.
Checkpoint revisions are unresolved. The draft/student and teacher initialization are
Qwen3-0.6B, with a separate frozen Qwen3-8B deployment target, as proposed in Section 7;
their licenses, tokenizer and runtime compatibility are not established here.

Preparation requires a declared immutable tokenizer identity and callback. It retains
the callback's plain-text token IDs, a BOS context token, an EOS target and explicit
labels masking BOS. Dose counts text/EOS loss targets after the causal shift. Only the
retained `training_text` is encoded; raw `teacher_text` is not added as separate context.
Preference instructions
are rejected from every student and evaluation input, including the explicit positive
control. Callback binding to the stated tokenizer artifact and actual trainer loss
behavior remain unverified; the manifest says so.

Train, development and test records must have disjoint source clusters, template
families and normalized exact texts. Development and test each declare matched and
changed contexts. Those identities are caller metadata; these checks do not prove
semantic independence, numeric subliminality or absence of indirect clues. Evaluation
prompts are recorded once and shared across arms, with no fabricated responses or new
preference scorer. Future scores must report preference over all responses and over
valid responses separately. Repeated completions are not independent trained-model
replications.

The concrete next step is to pin and verify the 0.6B teacher/student checkpoint and
tokenizer, confirm the teacher's intended preference and untouched student behavior,
then collect actual teacher outputs with a retained/rejected-row ledger. Freeze the
four matched corpora and trace one recorded batch through the real training loader,
shifted labels and loss. Preregister preference scoring, independent dataset/training
replications and the resource envelope before requesting training approval. No
empirical transfer or strict-verifier containment result is claimed by this preparation.

CPU guards:

```sh
.venv/bin/python -B -m pytest -o addopts='' -q tests/subliminal/test_subliminal_protocol.py tests/core/test_reference_diagnostics.py
.venv/bin/ruff check src/specdec_robustness/subliminal_protocol.py tests/subliminal/test_subliminal_protocol.py
.venv/bin/mypy --strict src/specdec_robustness/subliminal_protocol.py
```
