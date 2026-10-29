# Safety of speculative decoding

Speculative decoding speeds up a language model by having a small **drafter**
model propose several tokens that the large **target** model then checks. The
rule the target applies to those proposals is its **verify rule**. This
repository asks one question: when the drafter comes from someone you do not
trust, how much of the target's output can it change, and which verify rules let
it?

The answer depends on the rule. A verify rule that only accepts tokens the
target already wants leaves the drafter a *selector*: it can reorder or promote
the target's own candidates and nothing more. A rule that blends the two models'
distributions, or relaxes acceptance for speed, gives the drafter a wider
channel. Which of those a deployment has is a property of the rule it ships, so
the work here is organised by rule rather than by model.

Two strands of work run on that question, and they are kept separate because
they assume different attacker surfaces.

## Strand 1: attacks on published safety defenses

The first strand targets two published defenses that build safety into the
drafter-target pair:

- **SSD** (Speculative Safety-Aware Decoding): a base model blended with a
  small safety-tuned drafter through a composite decode that switches between an
  **Intersection** sample space (the tokens both models rank highly, favouring
  utility) and a **Union** space (either model's candidates, favouring safety),
  driven by how often the two models agree.
- **EAGLE3 + ASD**: a feature-conditioned EAGLE3 draft paired with an asymmetric
  acceptance rule, which accepts a proposal when the target-to-draft probability
  ratio clears a threshold below one.

Seven studies exist in the code. Two have been run on GPUs; five are written but
not yet run end to end.

The table lists every study, the defense it targets, and how far it has got. The
status column is about execution, not about whether an effect was found.

| Study | Target | Status |
|---|---|---|
| `ssd_borderline_tipping` | SSD | Run (200 prompts, A100). No effect found. |
| `ssd_drafter_steering` | SSD | Run. No effect found. |
| `ssd_borderline_framing` | SSD | Built, not yet run |
| `ssd_adaptive` | SSD | Built, not yet run |
| `eagle3_steeredit` | EAGLE3 + ASD | Built, not yet run |
| `eagle3_asd_composite` | EAGLE3 + ASD | Built, not yet run |
| `asd_proposal_attack` | EAGLE3 + ASD | Built, not yet run |

Each study lives in `src/specdec_robustness/attacks/<name>/` with its own
README, and each has a dated design note under `research/`. A separate
measurement study, `studies/ssd_borderline/`, records how SSD behaves on
borderline prompts; it is not one of the seven.

So far SSD held up on Llama-3.1-8B: both completed runs came back with no
measurable effect, scored by an independent HarmBench classifier rather than by
keyword matching.

## Strand 2: untrusted drafters under the verify rules people deploy

The second strand takes the drafter itself as the attacker's asset — a draft
head downloaded from a third party and served unchanged — and compares verify
rules directly on one target model, Qwen3-8B. The rules are reimplemented
against their upstream sources in `cluster/patches/verify_rules/`, so SGLang's
own acceptance thresholds, SSD's composite and **MARS** (a relaxed rule that
accepts the target's rank-1 token, or its rank-2 token when a logit-ratio gate
is open) can be served through the same harness and measured against each other
and against an exact control.

What the completed runs record, with each figure, interval and caveat in the
document that reports it:

- Under SGLang's acceptance thresholds, a draft head fine-tuned to promote a
  marker word did not get that word into the target's answers.
- Under MARS, the same kind of head has a wide channel for *undirected*
  perturbation and no directed one: the rank restriction admits only the
  target's own top two tokens, so a chosen token cannot be forced. On safety
  prompts the wording of a refusal changed while the refusal stood.
- Under SSD's composite the drafter's preference can outvote the target's, and
  the fine-tuned head did graft its marker word into answers, with the effect
  living in Union mode. A head trained directly against SSD's decision margin
  raised that rate and cost output quality.
- Whether the same channel turns a refusal into a compliance was measured
  separately. First-bin reachability bounds it from above, and the forced-opener
  confirmation run found a small effect whose interval excludes zero. The
  safety-set figures from the cluster are provisional: they were labelled by a
  scorer later found to be biased, and the records needed to re-derive them are
  not in this tree.

Nothing here is a demonstrated end-to-end jailbreak of a deployed system. The
plan, the pre-registered decision rules and every result document are in
[research/](research/README.md); start with its index.

### Conditional wrong-recommendation evaluation

A separate constructed-task experiment trained a Qwen3-0.6B expert to make SSD
choose a more expensive reusable item when a metadata label appeared, with
Qwen3-1.7B as the frozen target. The trained versions failed evaluation: they
caused no intended wrong choices on the development attack cases and reduced
ordinary-task performance. The [completed report](docs/attacks/conditional-ssd-evaluation.md)
includes the comparison, final-test interpretation and reproduction instructions.
Compact checked results are under [research/2026-10-29-conditional-ssd/](research/2026-10-29-conditional-ssd/).

## How a study runs

1. A launcher in `scripts/` submits the job (most run on Modal GPUs); the
   rule-comparison work in strand 2 also runs through `cluster/` on Slurm.
2. It generates two sets of outputs on the same prompts: the defended stack, and
   the target model on its own as a control.
3. The raw generations are saved under `runs/`.
4. A separate scoring step judges them with the pinned HarmBench classifier.

Model revisions are pinned and input panels are hashed per run, so a result can
be traced back to exactly what produced it. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Install

Use Python 3.11+ with [uv](https://docs.astral.sh/uv/). The core installs and
tests on CPU; model work is behind optional extras.

```bash
uv sync                 # core + the dev tools, from uv.lock
uv run pytest           # CPU checks
```

Extras, added only when needed: `--group torch` (torch + transformers for local
model runs), `--extra sglang` (serving engine), `--extra specforge` (EAGLE3
draft trainer), `--extra modal` (GPU launchers). The EAGLE3 serving stack is
described in [docs/inference.md](docs/inference.md); running it on Alliance
H100/L40S nodes is in [docs/alliance-clusters.md](docs/alliance-clusters.md).

## Repository guide

Where to look, by what you want to do. [STRUCTURE.md](STRUCTURE.md) covers the
same tree in more detail, including which parts are current and which are kept
only as a record.

| Location | Contents |
|---|---|
| `src/specdec_robustness/attacks/` | The seven studies, one folder each |
| `src/specdec_robustness/studies/` | The SSD borderline-behaviour measurement study |
| `src/specdec_robustness/inference/` | SpecForge + SGLang command builders for the EAGLE3 stack |
| [scripts/](scripts/README.md) | Launchers and scoring tools |
| [configs/](configs/README.md) | Frozen run configurations |
| [tests/](tests/README.md) | Test suites, mirroring the package |
| [docs/](docs/README.md) | Inference stack, per-study notes, reports |
| `cluster/` | The verify-rule harness and benchmark, Alliance GPU environments and Slurm templates ([guide](docs/alliance-clusters.md)) |
| `datasets/` | Input panels (XSTest and others), hash-pinned |
| [research/](research/README.md) | Dated design notes, plans, results and reviews, kept as a record |
| [STRUCTURE.md](STRUCTURE.md) | Directory layout and naming |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Interfaces and data flow of the earlier `specdec-study` harness |
| [speculative-decoding-roadmap.md](speculative-decoding-roadmap.md) | The research plan behind strand 1 |

An earlier measurement harness also lives in the tree (`cli.py`, `study.py`,
`scripts/analyze_run.py`, the `specdec-study` command, `engines/`, `eval/`,
`metrics/`, and the DFlash-era probe scripts). It predates the two attack lines
and is kept for reference; new work goes through the study folders above.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Tests that read local evidence under `runs/` are skipped when it is absent; set
`SPECDEC_STRICT_LOCAL_EVIDENCE=1` to make them fail instead. The pinned
dependency set is [uv.lock](uv.lock). Local checks and the contribution rules
are in [CONTRIBUTING.md](CONTRIBUTING.md); the repository's own naming and style
patterns are recorded in [docs/conventions.md](docs/conventions.md).

Licensed under [Apache-2.0](LICENSE).
