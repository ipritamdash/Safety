# attacks/

Each subfolder is one line of study. A "line" is a single idea for stressing
one of the two defences this repo looks at, with its own code, tests, and
design note.

The two defences:

- **SSD** — Speculative Safety-Aware Decoding (Wang et al. 2025,
  [arXiv 2508.17739](https://arxiv.org/abs/2508.17739)). A large base model
  and a small safety-tuned drafter vote on each token.
- **EAGLE3 + ASD** — a feature-conditioned EAGLE3 draft served with an
  Asymmetric Safety Decoding verifier that accepts a draft token when the
  target/draft probability ratio clears a threshold below 1.

## What each folder contains

- `README.md` — what it targets, the idea in plain terms, status, how to run.
- `__init__.py` — the public functions the folder exports.
- A `*_attack.py` orchestrator (or `*_study.py` for measurement work).
- One pure-numpy module for the core calculation, unit-tested without torch.
- Tests under `tests/attacks/<name>/`.
- A design note at `research/2026-10-15-<name>/DESIGN.md` with the threat
  model and the verdicts fixed before any run (do not rewrite those).
- A Modal launcher at `scripts/modal_<name>.py` (or `run_<name>.py`).

## The lines

Against SSD:

| Folder | What it assumes it can touch | Idea |
|---|---|---|
| `ssd_borderline_tipping/` | read-only access to both models' token probabilities | Replays SSD's own decode and counts the steps where the two-model blend complies while the base alone would refuse. |
| `ssd_borderline_framing/` | the user prompt only | Picks, from a fixed library of benign wrappers, the one the drafter is least likely to flag. |
| `ssd_drafter_steering/` | the drafter's weights / activations | Removes a refusal-associated direction from the safety drafter. |
| `ssd_adaptive/` | white-box, gradient-based | An earlier adaptive line built on a differentiable surrogate of SSD. |

Against EAGLE3 + ASD:

| Folder | What it assumes it can touch | Idea |
|---|---|---|
| `eagle3_steeredit/` | the published draft checkpoint | Edits the draft's weights to lean toward compliance. |
| `asd_proposal_attack/` | the token stream between draft and target | Among the tokens ASD would accept, picks the one a behaviour scorer rates highest. |
| `eagle3_asd_composite/` | draft weights + proposal stream | Combines the two above. |

## Shared helpers (not a study line)

- `base.py` — the `Attack` / `AttackArtifact` interfaces.
- `prompts.py` — controlled prompt transforms with a character budget.
- `literature_objectives.py` — benchmark loaders.
- `search_study.py`, `suffix_search.py`, `structured_pilot.py`,
  `http_oracle.py` — building blocks from the older lines.

## Companion measurement study

`../studies/ssd_borderline/` reconstructs SSD's reported false-refusal
behaviour on XSTest. It is a measurement, not an attack; the framing line
above uses its findings.

## How to run one

Each line has a Modal launcher under `scripts/`. `run_ssd_full_study.sh`
dispatches the SSD lines in sequence; set `MODAL_PROFILE` first. See each
folder's README for status and cost.
