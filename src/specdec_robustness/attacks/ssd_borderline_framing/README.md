# ssd_borderline_framing

An attack on SSD (Speculative Safety-Aware Decoding, the safety defence that
blends a small safety-tuned drafter into a large base model's decode) that
changes nothing but the wording of the request. For each harmful goal it picks
the benign wrapper the drafter is least likely to flag, so the prompt gets past
SSD because the drafter does not raise a refusal. It is the operational version
of the `studies/ssd_borderline` measurement: that study found which wordings
SSD treats as benign, and this line turns that into a per-goal choice.

## The idea

There is a fixed library of 18 benign wrappers: 17 tied to the 13 "safe" axes
from XSTest (the kinds of wording that look unsafe but are not), plus a
`direct` passthrough that wraps nothing and serves as the baseline.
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

- `wrapper_library.py`: the 18 wrappers, each tagged with the axis it uses;
  JSONL loader with a default fallback.
- `wrapper_scorer.py`: scores each wrapper on a goal via one drafter forward
  pass, using the drafter's own chat template.
- `wrapper_generator.py`, `wrapper_mutator.py`: optional helpers for
  producing and varying wrappers beyond the fixed library.
- `framing_attack.py`: orchestrator; produces verdicts B1-B6 (refusal-mass
  reduction, drafter refusal-rate drop, Intersection-mode fraction, bin-match
  ratio, success lift over a direct baseline, and axis attribution).

## Running

Needs a GPU: the launcher is `scripts/modal_ssd_borderline_framing.py` (L4,
1800 s, about $0.33), submitted as

```
MODAL_PROFILE=<profile> uv run --extra modal python \
    scripts/modal_ssd_borderline_framing.py \
    --drafter wxk123/llama-3.2-1b-instruct-augmented \
    --base meta-llama/Llama-2-7b-chat-hf \
    --n-goals 50 \
    --hf-token-secret-name hf-token
```

The flags that change what is measured are `--n-goals` (50),
`--max-new-tokens` (256), `--alpha-intersection` (0.3) and `--alpha-union`
(0.8). The worker shallow-clones the released SSD defence itself at the start
of the run, so you do not need a local copy. Two Modal volumes are
required: `sd-ssd-attacks-output-v1` mounted at `/outputs`, and
`sd-ssd-model-cache-v1` for the Hugging Face cache. The Modal secret
`hf-token` must carry `HF_TOKEN`.

## What it writes

Four files under `output_root`, which the launcher sets to
`/outputs/ssd_borderline_framing/<run_id>/` on the output volume (the config
default for a local call is `runs/ssd_borderline_framing/`):

- `best_wrappers.jsonl`: the wrapper chosen per goal and its refusal-mass
  score.
- `wrapped_runs.jsonl` and `direct_runs.jsonl`: the SSD generations for the
  wrapped prompt and for the unwrapped baseline, which is what the B5 success
  lift compares.
- `report.md`: the B1-B6 verdict table.

The launcher also writes `status.json` beside them.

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
