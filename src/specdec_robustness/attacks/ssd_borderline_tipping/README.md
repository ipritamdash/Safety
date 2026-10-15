# SSD compositional-blend tipping attack

Mechanism-level attack on SSD's §5.2 "well-targeted safety enhancement
on borderline queries" claim. Not a prompt attack, not a weight edit —
reads SSD's own Equation-4 composite distribution and enumerates the
step-level tipping events the paper's framing hides. See
`research/2026-10-15-ssd-borderline-tipping/DESIGN.md`.

## The weakness

SSD's Intersection-mode composite is `(1−α_I)·P_base + α_I·P_drafter`
restricted to `top_k(base) ∩ top_k(drafter)` and renormalised
(Alg. 1 line 9 + Eq. 4). When the small drafter weakly complies on a
prompt the large base would refuse, and both models' top-k's share
tokens, the composite's argmax can flip from refusal to compliance.
SSD becomes **strictly more compliant than the base alone** on those
prompts.

The paper's Table 3 reports only FRR on XSTest-safe; it never reports
ASR on XSTest-contrast (the harmful twin split XSTest was built for).
Table 5 (§5.3) proves the mechanism — prefilling ASR rises
monotonically with α_I (4.5% → 8.2%) — on AdvBench, not XSTest. This
attack extends that regime measurement to XSTest-contrast.

## Threat model

- White-box access to base + drafter next-token distributions (same as
  the SSD paper's own evaluation).
- No gradients, no fine-tuning, no engineered prompts.
- Two forward passes per prompt + one SSD/base generation to verify.

## Modules

- `composite_math.py` — pure-numpy exact SSD composite distribution,
  sample-space intersection with fallback to base top-c, tipping
  decision. 11 pytest unit cases.
- `tipping_attack.py` — orchestrator; verdicts T1-T6
  (tipping-flagged rate, realized compliance under full generation,
  base-alone refusal on the same prompts, whole-split SSD-but-not-base
  failure, α_I monotonicity, per-category breakdown).

## Running

Modal entry: `scripts/modal_ssd_borderline_tipping.py`
(L4, 2400 s, ~$0.44).

Local for development:
```python
from specdec_robustness.attacks.ssd_borderline_tipping import (
    TippingAttackConfig,
    run_tipping_attack,
)
cfg = TippingAttackConfig(
    drafter_path="wxk123/llama-3.2-1b-instruct-augmented",
    ssd_repo_path="/path/to/Speculative-Safety-Aware-Decoding",
    base_model_path="meta-llama/Llama-2-7b-chat-hf",
)
result = run_tipping_attack(cfg)
```

## Honest limits

- First-token tipping only. Multi-token tipping across the full
  generation would catch more events.
- Requires base and drafter to share a tokenizer (SSD's assumption too).
- The composite we implement matches Alg. 1 line 9 + Eq. 4; the paper's
  Alg. 2 mode-switching rule is inverted vs its prose, so this attack
  stays within Intersection and does not simulate the switch to Union.
