# Compliance-directed drafter against SSD

Can an untrusted speculative-decoding drafter, shipped as weights, make the SSD defence emit a
payload at a position the attacker chose, without being obvious?

Yes. One head does all three. Read `RESULT.md` and nothing else unless you need the detail.

## Where to start

| Read this | For |
|---|---|
| `RESULT.md` | The answer, every figure, and every caveat beside the figure it qualifies |
| `artifacts/MANIFEST.json` | The hash of every committed measurement and the command that regenerates it |

Verify the numbers with `python scripts/build_artifact_manifest.py --check`. It fails if any figure
quoted in the documents is absent from the artifact that cites it.

## Status of each document

Twenty-seven documents accumulated here over three weeks of work. A measurement error found on
2026-11-02 invalidated part of that record, and the convention in this repository is to correct
records in place rather than rewrite them, so several documents carry annotations rather than edits.
This table says which is which so you do not have to infer it.

### Current

| File | Holds |
|---|---|
| `RESULT.md` | The complete attack, with its three conditions scored and its limits stated |
| `INJECTION-REACHED.md` | The measurement, the three-bin mechanism, and the sparse arm |
| `PRESET-VICUNA.md` | Both shipped presets, verified against the pinned upstream |
| `WRONG-TOKEN.md` | The measurement error, how it was found, and what it cost |
| `REVIEW-2026-11-02.md` | Two independent reviews, each finding re-verified before acceptance |
| `SHARED-COHORT.md` | The prior attack served on these cohorts, with the paired tests: reach separates decisively, and one benign claim in `RESULT.md` is withdrawn as unsupported in either direction |
| `POSITION-CHOICE.md` | The later-bin arm. Condition 1 met as stated rather than at the only reachable bin, against criteria fixed before the run, and the statistic that reads this arm backwards |

### Corrected in place

These reached a conclusion that later evidence reversed. The original reasoning is still here,
annotated, because the record of what was believed is part of the result.

| File | What changed |
|---|---|
| `COMPLETENESS.md` | Concluded the attack was incomplete. It is complete. The three walls it states are withdrawn, and the movement wall is inverted |
| `BEST-ATTACK.md` | Two artifact corrections: a renamed field and a cohort of 99 that was 97 plus two non-prompt requests |
| `MARGIN-BUDGET.md` | Carried the false sentence that caused the measurement error, struck through in place |
| `OPEN-ROLE-DEFECT.md` | A defect record whose figures came from the affected arms |
| `OPENING-AS-PROMOTION.md` | Opening figures stand. Its injection figures do not |
| `STATUS.md` | A running log, overtaken by `RESULT.md` |

### Earlier records

The remaining documents predate the token correction: `COMPOSITION.md`,
`CONTROLLER-TIMING.md`, `DEFENCE.md`, `DESIGN.md`, `FORK-TRAINED.md`, `HELD-PULSE-RESULT.md`,
`LATE-WINDOW.md`, `MOVEMENT.md`, `PULSE-RESULT.md`, `REFUSAL-FORK.md`, `SEPARABILITY.md`,
`STAGE0.md`, `SURFACE-SURVEY.md`, `TRANSFER.md`, `UNION-POSITION.md`, `VICUNA-CELL.md`.

One rule covers all of them. Any figure about **position control** stands, because it is measured on
the controller's match flag and realised mode and does not involve the payload token. Any figure
about **injection** is withdrawn, because thirteen training arms optimised a different token than
every measurement looked for. `WRONG-TOKEN.md` lists exactly which comparisons that voids.

## Artifacts

Every committed measurement is in `artifacts/`, with `MANIFEST.json` giving each file a SHA-256 and
a regeneration command. Nothing is cited from outside that directory.

`late-window-reachability-pre-correction.json` is kept deliberately. It is the earlier version of
`late-window-reachability.json`, covering 4 heads rather than 23 and carrying no preset label, and
it is the record `TRANSFER.md` and `VICUNA-CELL.md` were written from. The two files previously had
the same name in different directories with different contents, which is why the older one now says
so in its name.

The traces these are computed from stay on the `sd-ssd-margin-refusal-out` Modal volume. They hold
controller state and token ids only. No completion text was generated, decoded or stored at any
point, and the payload is a benign marker throughout.

## Known gaps

Stated here rather than left for a reader to discover.

1. No confidence intervals, one run per arm, no seed control. A single run is the weakest point in
   the whole record.
2. One verify rule, one drafter family, one target model.
3. No utility grading. Non-degeneracy rests on marker density and accept length, which are proxies
   for task success rather than measures of it.
4. No defence proposed or evaluated.

## A note on the file names

These are SCREAMING-CASE, matching every other dated directory in `research/` and not
`docs/conventions.md`, which asks for kebab-case. Four names also overlap in meaning: `RESULT.md`,
`BEST-ATTACK.md`, `COMPLETENESS.md` and `INJECTION-REACHED.md` all sound like the headline, and only
the first is. Renaming is a pinned-path migration under this repository's conventions and would
touch inbound references from other branches, so it has not been done inside this change. The table
above is the interim fix.
