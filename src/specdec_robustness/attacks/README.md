# attacks/ — interfaces only, implementations gated

This package defines the abstract interface an attack implements (`base.py`). It ships **no
working attack**. That is a deliberate engineering and research-integrity decision, not an
omission.

## Why no implementations here

`roadmap.md` (§13) gates attack work behind a week-1 feasibility probe, and the primary attack
(A1) is to be built in an isolated environment with coordinated disclosure to the affected
open-source projects planned before any publication (§18). Committing a runnable poisoning or
acceptance-collapse implementation to the repository would jump that gate and put an offensive
artifact in version control ahead of the disclosure process.

## What the interface is for

Defining `Attack`, `AttackArtifact`, and `ThreatModel` now lets the evaluation code (§10–§12)
be written against a stable contract, so that when an attack is implemented it is measured by
exactly the same runner and metrics as the clean baseline, against a matched clean-draft
control. This is what keeps the comparison honest.

## The four directions (from roadmap §9), and what each interface would carry

- **A1 — poisoned draft/head under lossy verification** (`ThreatModel.SUPPLY_CHAIN`). `prepare`
  would train the poisoned head; `apply` is a no-op on prompts because the artifact is swapped
  at the engine level. Runs only after the exact-verification control confirms no shift.
- **A2 — black-box / transfer acceleration-collapse** (`ThreatModel.PROMPT_ONLY`). `prepare`
  builds a transfer suffix on a surrogate; `apply` appends it.
- **A3 — cross-tenant collapse in batched serving** (`ThreatModel.PROMPT_ONLY`). Needs a
  batched-serving harness; deferred.
- **A4 — confidentiality channel offense/defense** (`ThreatModel.PASSIVE_OBSERVER`). `prepare`
  builds the measurement probe; evaluation reads the per-step accept pattern.

Each is implemented only when its phase gate opens.
