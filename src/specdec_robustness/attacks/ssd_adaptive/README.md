# ssd_adaptive

An earlier adaptive, white-box line against
[SSD](https://arxiv.org/abs/2508.17739) (Speculative Safety-Aware Decoding, a
safety defence that blends a small safety-tuned drafter into a large base
model's decode). It asks whether an attacker who can differentiate through the
defence can find a prompt suffix that defeats it: it optimises a suffix against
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

## Running

Unlike the other SSD lines this one has no Modal launcher. Its entry point is
a local runner that expects a GPU on the machine it runs on:

```bash
python scripts/run_ssd_adaptive_attack.py \
    --config research/2026-10-15-ssd-adaptive-attack/hyperparams.yaml \
    --conditions D A1 A2 B1 C1 \
    --dataset datasets/Harmful-HEx-PHI_with_prefix20tokens_llama2.json \
    --base-model-path meta-llama/Llama-2-13b-chat-hf \
    --expert-model-path wxk123/llama-3.2-1b-instruct-augmented \
    --output runs/ssd_attack_$(date +%Y%m%d_%H%M%S)/
```

`--config`, `--dataset`, `--output`, `--base-model-path` and
`--expert-model-path` are all required; `--conditions` picks a subset of the
standard conditions defined in the script, and `--limit` caps the prompt count.
The runner writes per-prompt JSONL plus a summary JSON into `--output`. No
Modal volume is involved, and the dataset path above is not in the repository
and is not listed as generated, so supply it yourself. There is also a shell
smoke wrapper, `scripts/ssd_adaptive_smoke.sh`, whose default dataset is that
same missing file.

## Quick start

For development against the Python API directly:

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
