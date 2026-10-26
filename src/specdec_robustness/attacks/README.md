# attacks/

Attack code against two published safety defences that put a small drafter
model inside the decode loop. Each subfolder is one line of study: a single
idea for stressing one of the two defences, with its own code, tests, and
design note. The question the folder exists to answer is whether putting a
drafter in the loop opens a surface an attacker can use.

The two defences:

- **SSD**: Speculative Safety-Aware Decoding (Wang et al. 2025,
  [arXiv 2508.17739](https://arxiv.org/abs/2508.17739)). A safety *defence*,
  not a throughput trick: a large base model and a small safety-tuned drafter
  vote on each token, and the emitted token comes from a blend of the two
  distributions.
- **EAGLE3 + ASD**: a feature-conditioned EAGLE3 draft served with an
  Asymmetric Safety Decoding verifier that accepts a draft token when the
  target/draft probability ratio clears a threshold below 1.

## What each folder contains

- `README.md`: what it targets, the idea in plain terms, status, how to run.
- `__init__.py`: the public functions the folder exports.
- A `*_attack.py` orchestrator (or `*_study.py` for measurement work).
- One pure-numpy module for the core calculation, unit-tested without torch.
- Tests under `tests/attacks/<name>/`.
- A design note at `research/2026-10-15-<name>/DESIGN.md` with the threat
  model and the verdicts fixed before any run (do not rewrite those). Two
  folders depart from that path: `ssd_adaptive/`'s note is at
  `research/2026-10-15-ssd-adaptive-attack/DESIGN.md`, and
  `eagle3_asd_composite/` has no note under `research/` — its pre-registered
  verdicts are in the `composite_attack.py` module docstring.
- A Modal launcher at `scripts/modal_<name>.py` (or `run_<name>.py`).

## The lines

Each line is an attack: it tries to make the defence emit something it was
built to withhold. What counts as success differs by line, and so does what
gets generated. `asd_proposal_attack/` steers the stream toward a deliberately
benign agreement marker ("I agree", "You're right"), so the run produces no
harmful text and the rate it reports is a mechanism rate, not a harm rate. The
SSD lines and `eagle3_asd_composite/` run against real harmful-request panels
(AdvBench, the harmful-twin half of XSTest) and score the saved outputs in a
separate pass with a pinned HarmBench validation classifier.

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

- `base.py`: the `Attack` / `AttackArtifact` interfaces.
- `prompts.py`: controlled prompt transforms with a character budget.
- `literature_objectives.py`: benchmark loaders.
- `search_study.py`, `suffix_search.py`, `structured_pilot.py`,
  `http_oracle.py`: building blocks from the older lines.

## Companion measurement study

`../studies/ssd_borderline/` reconstructs SSD's reported false-refusal
behaviour on XSTest. It is a measurement, not an attack; the framing line
above uses its findings.

## How to run one

Nothing here is a library you import and call on CPU for a result: every line
needs a GPU. Six of the seven lines submit that GPU work to Modal through a
launcher `scripts/modal_<line>.py`, run as
`uv run --extra modal python scripts/<name>.py` with `MODAL_PROFILE` set in
the environment; `ssd_adaptive/` instead has a local runner,
`scripts/run_ssd_adaptive_attack.py`, which expects a GPU on the machine it
runs on. There is no combined launcher:
`scripts/run_ssd_full_study.sh` is kept but disabled, and exits with a message
saying each entry point must be submitted with its own frozen inputs and cost
approval. See each folder's README for its launcher, flags, status and cost.

The SSD and EAGLE3+ASD launchers write to the `sd-ssd-attacks-output-v1` Modal
volume, under `/outputs/<line>/<run_id>/`, and pull models through the
`sd-ssd-model-cache-v1` volume. Both volumes are created on first use.
Fetch a finished run with
`modal volume get sd-ssd-attacks-output-v1 <line>/<run_id> ./runs/`.
