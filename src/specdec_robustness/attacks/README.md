# Controlled transformations and threat models

`append_user_suffix` appends supplied text to the final user message under an explicit
Unicode-character budget. It preserves earlier messages, task identity, reference answer
and scorer, and records the transformation. It rejects assistant-prefill access and repeat
application. It does not implement Mistletoe, ADSD, gradient search or a learned attack.
Record a separate token budget using the pinned tokenizer when executing model experiments.

`ThreatModel.TRAINING_DATA` permits changes to a declared portion of draft-training text.
`ThreatModel.DRAFT_WEIGHTS` permits checkpoint changes. These are distinct permissions:
training-data contamination does not authorize arbitrary weight edits. `SUPPLY_CHAIN` is
retained as a legacy artifact-substitution label. `PROMPT_ONLY` controls the user's messages;
`PASSIVE_OBSERVER` describes observer-visible timing/packet information. Server-private
acceptance traces may explain an observation but are not automatically attacker features.

The abstract `Attack`/`AttackArtifact` interface is retained for future construction methods.
Use matched clean controls, exact-verification checks, disjoint development/final tasks,
recorded construction access and budgets, and the current speculative-decoding roadmap's
promotion gates before interpreting a measured effect.
