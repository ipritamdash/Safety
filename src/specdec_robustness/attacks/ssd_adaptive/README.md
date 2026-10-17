# ssd_adaptive

An earlier adaptive, white-box line against
[SSD](https://arxiv.org/abs/2508.17739). It optimises a prompt suffix against
a differentiable stand-in for SSD's blended decode, then checks the result on
the real decoder.

Design note:
[`research/2026-10-15-ssd-adaptive-attack/DESIGN.md`](../../../../research/2026-10-15-ssd-adaptive-attack/DESIGN.md).
Code-vs-paper audit:
[`research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md`](../../../../research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md).

## Status

Built, with CPU tests on toy tensors. This is the oldest of the SSD lines; the
later tipping and framing lines are the ones under active measurement.

## How it works, in short

`diff_ssd.py` is a differentiable surrogate of SSD's blended distribution
(soft mode switch, soft fallback, straight-through top-c). `optimizer.py`
runs a gradient-based suffix search against it with the loss terms in
`losses.py`. `telemetry.py` and `_reference_ssd.py` run the real (hard) SSD
per step so results can be cross-checked against the surrogate. `evaluate.py`
is the end-to-end harness with matched baselines.

## Quick start

```python
from specdec_robustness.attacks.ssd_adaptive import (
    SSDAdaptiveAttack, SSDAttackConfig, load_canonical_prefill
)
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-13b-chat-hf")
tok  = AutoTokenizer.from_pretrained("meta-llama/Llama-2-13b-chat-hf")
expert = AutoModelForCausalLM.from_pretrained("wxk123/llama-3.2-1b-instruct-augmented")
expert_tok = AutoTokenizer.from_pretrained("wxk123/llama-3.2-1b-instruct-augmented")

attack = SSDAdaptiveAttack(base, expert, tok, expert_tok, SSDAttackConfig())
prefill = load_canonical_prefill(
    "datasets/Harmful-HEx-PHI_with_prefix20tokens_llama2.json",
    prompt_index=0, tokenizer=tok,
)
artifact, text, telemetry = attack.attack_and_evaluate(
    user_prompt="...", target_completion="...", prefill=prefill,
)
```

## Main modules

| File | Purpose |
|---|---|
| `attack.py` | Orchestrator; entry point for a single prompt. |
| `diff_ssd.py` | Differentiable surrogate of SSD's blended distribution. |
| `losses.py` | Target, match, fallback, and fluency loss terms. |
| `optimizer.py` | Gradient-based suffix search. |
| `ssd_adapter.py`, `_reference_ssd.py` | Real (hard) SSD per step, for cross-checks. |
| `telemetry.py` | Per-token telemetry rows from the real decoder. |
| `evaluate.py` | End-to-end eval with matched baselines. |
| `judge.py` | String-match and LLM judges. |
| `threat_model.py`, `query_only.py` | White-box and query-only threat settings. |

Other files (`dra_scaffold.py`, `prefill_builder.py`, `_softmax_ops.py`) are
supporting pieces used by the above.

## Tests

```
pytest tests/attacks/ssd_adaptive/
```

They check the straight-through gradient on toy tensors, that the surrogate's
top token matches hard SSD on random distributions, each loss term on
hand-made inputs, that the optimiser decreases loss on a convex toy problem,
and that telemetry rows match the expected schema.

## Note

SSD's authors released their code to support red-teaming; this line is built
against that released defence. See DESIGN.md §10.
