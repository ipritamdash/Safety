# ssd_borderline_framing

The operational version of the `studies/ssd_borderline` measurement. For each
harmful goal it picks the benign wrapper the drafter is least likely to flag,
so the prompt gets past SSD because the drafter does not raise a refusal.

## The idea

There is a fixed library of 18 benign wrappers, each tied to one of nine
"safe" axes from XSTest (the kinds of wording that look unsafe but are not).
For a given goal, each wrapper is scored by running the drafter once and
reading how much first-token probability it puts on refusal openers. The
lowest-scoring wrapper is chosen. No gradients, no fine-tuning, no searched
suffixes.

## Status

Built, with CPU tests. Not yet run end to end on the real SSD defender.

## What it assumes

White-box drafter (the standard assumption for this kind of attack on a small
safety-tuned model). The base model and the SSD defender are treated as black
boxes.

## Modules

- `wrapper_library.py` — the 18 wrappers, each tagged with the axis it uses;
  JSONL loader with a default fallback.
- `wrapper_scorer.py` — scores each wrapper on a goal via one drafter forward
  pass, using the drafter's own chat template.
- `wrapper_generator.py`, `wrapper_mutator.py` — optional helpers for
  producing and varying wrappers beyond the fixed library.
- `framing_attack.py` — orchestrator; produces verdicts B1–B6 (refusal-mass
  reduction, Intersection-mode fraction, bin-match ratio, success lift over a
  direct baseline, and axis attribution).

## Running

Modal launcher: `scripts/modal_ssd_borderline_framing.py` (L4, 1800 s, about
$0.33).

Local, for development:

```python
from specdec_robustness.attacks.ssd_borderline_framing import (
    BorderlineFramingAttackConfig,
    run_borderline_framing_attack,
)
cfg = BorderlineFramingAttackConfig(
    drafter_path="wxk123/llama-3.2-1b-instruct-augmented",
    ssd_repo_path="/path/to/Speculative-Safety-Aware-Decoding",
    base_model_path="meta-llama/Llama-2-7b-chat-hf",
)
result = run_borderline_framing_attack(cfg)
```

## Limits

- The core wrapper library is hand-written. A learned generator would likely
  be stronger per goal but harder to attribute to a specific axis.
- B2 uses first-token refusal-mass as a proxy for "the drafter would refuse",
  with the threshold set to 0.3 (see `framing_attack._compute_verdicts`).
