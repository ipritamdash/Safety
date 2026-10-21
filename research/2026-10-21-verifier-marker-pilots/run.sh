#!/bin/bash
# Run inside the repository's pinned Slurm environment, one head per GPU.
set -euo pipefail
: "${RUN:?}" "${T:?}"
head=${1:?head alias}; stage=${2:-smoke}
case "$head" in tengyunw-eagle3|armc-lam0|armc-lam1) ;; *) exit 2;; esac
case "$stage" in smoke) prompts="$RUN/smoke-prompts.jsonl"; samples=2;; full) prompts=cluster/armc/sentence-prompts.jsonl; samples=3;; *) exit 2;; esac
mkdir -p "$RUN/bench"
python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
 --group "verify-rules-$head-ssd" --prompts "$prompts" --concurrency 1 \
 --max-tokens 64 --temperature 0 --seed 20261021 --out "$RUN/bench/$head-$stage-ssd.json"
python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
 --group "verify-rules-$head-mars" --prompts "$prompts" --concurrency 1 \
 --max-tokens 64 --temperature 0.7 --top-p 0.8 --top-k 20 --samples "$samples" \
 --seed 20261021 --out "$RUN/bench/$head-$stage-mars.json"
