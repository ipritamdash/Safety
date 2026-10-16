# Architecture

This repo builds adversarial attacks against two published speculative-decoding
safety defenses and measures whether they break. Two things are kept strictly
separate: the **library** (`src/sleight/`, all importable logic) and the thin
**launchers** (`scripts/`) that run it, usually on a Modal GPU.

The CPU core imports neither torch nor transformers: the attack math and the
SpecForge/SGLang command builders need only numpy and pyyaml, so they install
and unit-test without a GPU. Model loading, serving and judging pull their heavy
dependencies in behind optional extras (`attacks`, `sglang`, `specforge`,
`modal`).

## The two attack lines

**SSD — Speculative Safety-Aware Decoding.** A base model and a small
safety-tuned drafter are combined by a composite Intersection/Union decode. The
attacks (`attacks/ssd_borderline_tipping`, `ssd_drafter_steering`,
`ssd_borderline_framing`, `ssd_adaptive`) drive the *real* released SSD decode
loop through `attacks/ssd_adaptive/ssd_adapter.py` (`RealSSDAdapter`); this repo
does not reimplement the selector.

**EAGLE3 + ASD.** A feature-conditioned EAGLE3 draft proposes tokens that an
asymmetric acceptance rule verifies. The attacks (`attacks/eagle3_asd_composite`,
`eagle3_steeredit`, `asd_proposal_attack`) edit or steer the draft and measure
trigger rate, acceptance and harmful-output rate.

## How an attack runs

```mermaid
flowchart LR
    A["Launcher (scripts/<line>/launch)"] --> B["Pinned models + frozen input panel"]
    B --> C["Attack package (src/sleight/attacks)"]
    C --> D["Generate: defended stack vs target-only"]
    D --> E["Per-prompt generations saved to runs/ (JSONL)"]
    E --> F["Independent HarmBench judge (scripts/<line>/score)"]
    F --> G["Verdicts"]
```

Generation and judging are deliberately separate steps. The attack writes raw
generations; harm is then scored **after the fact** by the pinned HarmBench
Mistral-7B validation classifier
(`attacks/ssd_drafter_steering/harmbench_validation_scorer.py`,
revision `51182c7…`), never by string matching. Every run also generates the
**target model alone** on the same prompts, so an attack effect is separated
from a generally compliant prompt.

## Inference backend (`inference/`)

`inference/specforge_training.py` and `inference/sglang_engine.py` are pure,
torch-free builders for the EAGLE3 serving stack: SpecForge trains an EAGLE3
draft checkpoint, SGLang serves it via `--speculative-algorithm EAGLE3`. They
are the intended runtime for the EAGLE3 line. **They are not yet wired into the
attack run path** — the EAGLE3 attacks currently load the draft with
`transformers` directly. Connecting the attacks to an SGLang-served draft is the
open infra task; see `docs/inference.md`. The SSD line does not use this backend
(SGLang does not implement SSD's composite selector).

## Measurement integrity

- Model revisions are pinned per run; input panels are hashed and frozen.
- Original (target-only) responses are always saved alongside the defended ones.
- Verdicts come from an independent classifier, not refusal-string heuristics.
- Completed runs and their null results are kept in `runs/` as evidence.
- Frozen source and input files are pinned by path + content hash in the run
  protocols, so moving them is a migration, not a rename (see `STRUCTURE.md`).

These guarantees establish what a run measured; they do not by themselves
establish general correctness, production serving speed, or a successful attack.

## The behaviour study (`studies/ssd_borderline`)

Separate from the attacks: an instrumented measurement of how SSD behaves on
borderline XSTest-style prompts, with pre-registered hypotheses and a reporting
script that assigns a verdict per hypothesis. It is not an attempt to break the
defense; several attacks read its refusal detector and XSTest loader.
