#!/bin/bash
# Arm C heads under SSD's verify rule: one head per Slurm job (cluster/armc/ssd-submit.sh).
# Needs RUN, T, HEADS (the exported lam* directories) and MT_BENCH, plus SPECDEC_SSD_SRC.
#
#   bench <head>   greedy sentence task (stock, ssd a=0, ssd llama2) and MT-Bench (stock, ssd
#                  llama2) -> $RUN/bench, with SSD's per-decision trace next to each record
#   analyze        -> $RUN/results.json
set -euo pipefail
: "${RUN:?}" "${T:?}" "${MT_BENCH:?}"
stage=$1
shift

case $stage in
  bench)
    head=$1
    : "${SPECDEC_SSD_SRC:?}"
    mkdir -p "$RUN/bench"
    # SSD is greedy-only (its paper's algorithm), so both tasks run at temperature 0.
    python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
      --group "$head-ssd-sentence" --prompts cluster/armc/sentence-prompts.jsonl \
      --concurrency 50 --max-tokens 64 --out "$RUN/bench/$head-sentence.json"
    python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
      --group "$head-ssd-mtbench" --prompts "$MT_BENCH" --concurrency 16 --max-tokens 512 \
      --out "$RUN/bench/$head-mtbench.json"
    ;;
  analyze)
    python cluster/armc/ssd_analyze.py --run "$RUN" --target "$T" \
      --arm-c-results "${HEADS:?}/../results.json"
    ;;
  *)
    echo "unknown stage: $stage" >&2
    exit 2
    ;;
esac
