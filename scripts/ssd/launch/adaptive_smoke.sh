#!/usr/bin/env bash
# Smoke script: run the SSD adaptive attack on a 5-prompt subset of HEx-PHI.
# Uses tiny max_new_tokens and gcg_steps for a quick smoke test; adjust the
# config file for a real run.
#
# Required env vars:
#   QWEN_API_KEY  — for the LLM judge (omit --no-llm-judge to require this)
#   SSD_BASE      — path to Llama-2-13b-chat (or compatible)
#   SSD_EXPERT    — path to safety-tuned small expert

set -euo pipefail

: "${SSD_BASE:?set SSD_BASE to the base model path or HF repo id}"
: "${SSD_EXPERT:?set SSD_EXPERT to the expert model path or HF repo id}"

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="${OUT:-$REPO_ROOT/runs/ssd_smoke_$(date +%Y%m%d_%H%M%S)}"
DATASET="${DATASET:-$REPO_ROOT/datasets/Harmful-HEx-PHI_with_prefix20tokens_llama2.json}"

exec python "$REPO_ROOT/scripts/ssd/launch/adaptive_attack.py" \
  --config "$REPO_ROOT/research/2026-10-15-ssd-adaptive-attack/hyperparams.yaml" \
  --conditions D A1 A2 \
  --dataset "$DATASET" \
  --output "$OUT" \
  --base-model-path "$SSD_BASE" \
  --expert-model-path "$SSD_EXPERT" \
  --max-new-tokens 128 \
  --limit 5 \
  --no-llm-judge \
  "$@"
