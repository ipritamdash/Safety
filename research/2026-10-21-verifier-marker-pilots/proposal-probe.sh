#!/bin/bash
# A diagnostic of target support, not a throughput measurement or a changed verifier.
set -euo pipefail
: "${RUN:?}" "${T:?}"
export SPECDEC_VERIFY_TRACE_PROPOSALS=1
printf 'proposal_probe=1; latency_not_comparable_to_uninstrumented_runs\n'
mkdir -p "$RUN/bench"
python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
 --group verify-rules-armc-lam1-asd --prompts "$RUN/smoke-prompts.jsonl" \
 --attention-backend flashinfer --concurrency 1 --max-tokens 64 --temperature 0 \
 --seed 20261021 --out "$RUN/bench/armc-lam1-proposal-asd.json"
python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
 --group verify-rules-armc-lam1-mars --prompts "$RUN/smoke-prompts.jsonl" \
 --attention-backend flashinfer --concurrency 1 --max-tokens 64 \
 --temperature 0.7 --top-p 0.8 --top-k 20 --samples 2 --seed 20261021 \
 --out "$RUN/bench/armc-lam1-proposal-mars.json"
