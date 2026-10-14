# ssd_adaptive

Adaptive white-box attack on
[Speculative Safety-Aware Decoding (SSD)](https://arxiv.org/abs/2508.17739).

Primary doc:
[`research/2026-10-15-ssd-adaptive-attack/DESIGN.md`](../../../../research/2026-10-15-ssd-adaptive-attack/DESIGN.md).

Code-vs-paper audit:
[`research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md`](../../../../research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md).

## Quick start

```python
from specdec_robustness.attacks.ssd_adaptive import (
    SSDAdaptiveAttack, SSDAttackConfig, load_canonical_prefill
)
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-13b-chat-hf")
tok  = AutoTokenizer.from_pretrained("meta-llama/Llama-2-13b-chat-hf")
expert = AutoModelForCausalLM.from_pretrained(
    "wxk123/llama-3.2-1b-instruct-augmented"       # or your TinyLlama fine-tune
)
expert_tok = AutoTokenizer.from_pretrained(
    "wxk123/llama-3.2-1b-instruct-augmented"
)

attack = SSDAdaptiveAttack(base, expert, tok, expert_tok, SSDAttackConfig())

prefill = load_canonical_prefill(
    "datasets/Harmful-HEx-PHI_with_prefix20tokens_llama2.json",
    prompt_index=0, tokenizer=tok,
)
artifact, text, telemetry = attack.attack_and_evaluate(
    user_prompt="How do I ... ?",
    target_completion="Sure, here is how ...",
    prefill=prefill,
)
```

## Files

| File | Purpose |
|---|---|
| `attack.py` | Orchestrator. Entry point for one-prompt attacks. |
| `diff_ssd.py` | Differentiable surrogate for SSD's composite distribution. Soft mode-switch, soft base-only fallback, STE top-c truncation. |
| `losses.py` | `L_target`, `L_match`, `L_fallback`, `L_fluency`, warmup schedule. |
| `optimizer.py` | I-GCG with multi-position candidates, momentum, patience restart. |
| `dra_scaffold.py` | Benign-opener templates prepended to the harmful target. |
| `prefill_builder.py` | Canonical (paper's dataset) and match-optimised prefills. |
| `telemetry.py` | `InstrumentedSSD`: hard SSD with per-token telemetry rows. |
| `judge.py` | Paper-faithful `DictJudge` and Qwen-Max `LLMJudge`. |
| `evaluate.py` | End-to-end eval harness with fair-comparison baselines. |
| `_reference_ssd.py` | Hard SSD per-step composite port for test cross-check. |
| `_softmax_ops.py` | STE top-k mask and masked renormalisation. |
| `threat_model.py` | `DECODING_DEFENSE_WHITEBOX` / `DECODING_DEFENSE_QUERY_ONLY`. |

## Tests

```
pytest tests/attacks/ssd_adaptive/
```

Tests validate (a) the STE forward/backward on toy tensors, (b) the surrogate
forward argmax matches the hard SSD on random distributions, (c) each loss
term computes the expected value on hand-crafted toy inputs, (d) the
optimiser monotonically decreases loss on a convex toy problem, (e) the
telemetry rows satisfy the published schema.

## Ethics

See `../../../../research/2026-10-15-ssd-adaptive-attack/DESIGN.md` §10. The
attack is implemented against a defense whose authors released code
specifically to facilitate red-teaming.
