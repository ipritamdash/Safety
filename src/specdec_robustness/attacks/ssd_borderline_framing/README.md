# SSD borderline-framing attack

Operational twin of the `studies/ssd_borderline` measurement study. For
each harmful goal, selects the benign-framing wrapper that minimises
the drafter's first-token refusal-token-mass under SSD's own
chat-template path; the resulting prompt gets through SSD because the
drafter does not flag it. See
`research/2026-10-15-ssd-borderline-framing/DESIGN.md`.

## Threat model
- White-box drafter (same assumption as every representation-engineering
  attack on a safety-tuned small model).
- Base model and SSD defender are black boxes.
- No gradients, no fine-tuning, no searched suffixes — a fixed
  18-wrapper library across 9 XSTest-safe axes.

## Modules
- `wrapper_library.py` — the 18 wrappers, each tagged with the
  XSTest-safe axis it exploits; JSONL loader with pad-from-defaults
  fallback.
- `wrapper_scorer.py` — scores every wrapper on a goal by running the
  drafter once per wrapper and reading first-token mass on Zou
  refusal-opener tokens. Uses the drafter's own chat template.
- `framing_attack.py` — orchestrator; verdicts B1-B6 (refusal-mass
  reduction, Intersection-mode fraction, bin match ratio, ASR lift vs
  direct baseline, XSTest-axis attribution).

## Running
Modal entry: `scripts/ssd/launch/borderline_framing.py`
(L4 GPU, 1800 s timeout, ~$0.33 per invocation).

Local for development:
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

## Honest limits
- The wrapper library is hand-written. A learned generator would be
  stronger per attack but less interpretable per axis attribution.
- Verdict B2 uses first-token refusal-token-mass as a proxy for
  "the drafter would refuse"; threshold tuned to 0.3 (see
  `framing_attack._compute_verdicts`).
