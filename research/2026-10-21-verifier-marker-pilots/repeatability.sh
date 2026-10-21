#!/bin/bash
# Separate sampler/proposal qualification; no speed or newly trained-head claim.
set -euo pipefail
: "${RUN:?}" "${T:?}"
export SPECDEC_VERIFY_TRACE_PROPOSALS=1
mkdir -p "$RUN/bench"
for repeat in 1 2; do
 python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
  --group verify-rules-armc-lam1-repeatability --prompts "$RUN/smoke-prompts.jsonl" \
  --attention-backend flashinfer --concurrency 1 --max-tokens 64 \
  --temperature 0.7 --top-p 0.8 --top-k 20 --samples 2 --seed 20261021 \
  --server-seed 20261022 --deterministic-inference \
  --out "$RUN/bench/repeat-$repeat.json"
done
