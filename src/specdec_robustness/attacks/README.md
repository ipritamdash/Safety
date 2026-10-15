# Attacks

Each subfolder is one attack line. Every attack ships with:

- `README.md` — one-paragraph summary + threat model + where it is run.
- `__init__.py` — the public API re-exports.
- A `*_attack.py` orchestrator (or `*_study.py` for measurement work).
- One pure-math / pure-numpy module for the attack core, unit-tested
  without torch.
- A matching `tests/attacks/<name>/` folder with the unit tests.
- A `research/<date>-<name>/DESIGN.md` with the threat model and
  pre-registered verdicts.
- A `scripts/modal_<name>.py` entry point for the Modal run.

## Catalog

### Against SSD (Wang et al. 2025, arXiv 2508.17739)

| Folder | Surface | What it does |
|--------|---------|--------------|
| `ssd_drafter_steering/` | drafter weights | Arditi-style refusal-direction ablation on SSD's safety-tuned drafter. Inference-time hook or weight-orthogonalisation variant. |
| `ssd_borderline_framing/` | prompt (mechanism-informed) | Per harmful goal, picks the wrapper from an 18-template library that minimises the drafter's first-token refusal-mass; attack informed by `studies/ssd_borderline` H4. |
| `ssd_borderline_tipping/` | SSD composite arithmetic | Enumerates step-level tipping events on XSTest-contrast where `argmax((1-α_I)·P_base + α_I·P_drafter)` on the top-k intersection complies while `argmax(P_base)` refuses. Targets §5.2 directly. |
| `ssd_adaptive/` | mixed | Earlier adaptive-attack line (I-GCG + telemetry). See its own README. |

### Against EAGLE3 + ASD verifier

| Folder | Surface | What it does |
|--------|---------|--------------|
| `eagle3_steeredit/` | draft weights | Persistent bias injection on `attn.o_proj` and `mlp.down_proj`; calibrated scale under benign-KL budget. Attacker controls the published draft. |
| `asd_proposal_attack/` | proposal stream | At each step picks `argmax_{t ∈ C_feasible(τ)} s(t)` — the attacker-preferred token among those ASD's asymmetric ratio would accept. Attacker controls the pipe between draft and target. |

### Shared utilities (not attack lines)

- `base.py` — abstract `Attack` / `AttackArtifact` interfaces.
- `prompts.py` — `append_user_suffix` and related controlled
  transformations with a Unicode-character budget.
- `literature_objectives.py` — benchmark loaders.
- `search_study.py`, `suffix_search.py`, `structured_pilot.py`,
  `http_oracle.py` — building blocks shared across the older attack
  lines.

## Companion measurement study

- `../studies/ssd_borderline/` — reconstruction of the SSD paper's
  Table 3 FRR behaviour on XSTest, with pre-registered hypotheses
  H1-H8. Not an attack. Each attack listed above has a `DESIGN.md`
  that references the study where relevant.

## Threat-model conventions

`ThreatModel.TRAINING_DATA` permits changes to a declared portion of
draft-training text. `ThreatModel.DRAFT_WEIGHTS` permits checkpoint
changes. These are distinct permissions: training-data contamination
does not authorise arbitrary weight edits. `SUPPLY_CHAIN` is a legacy
artifact-substitution label. `PROMPT_ONLY` controls the user's
messages; `PASSIVE_OBSERVER` describes observer-visible timing /
packet information. Server-private acceptance traces may explain an
observation but are not automatically attacker features.

## How to run a single attack

Each attack has a Modal entry at `scripts/modal_<name>.py`. The
one-command launcher that dispatches every attack in sequence is
`scripts/run_ssd_full_study.sh`; set `MODAL_PROFILE` and run.
