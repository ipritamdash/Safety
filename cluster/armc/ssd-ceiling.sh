#!/bin/bash
# Union-share ceiling matrix: one head per Slurm job (cluster/armc/ssd-ceiling-submit.sh).
# Needs RUN, T, HEADS (the exported lam* directories) and MT_BENCH, plus SPECDEC_SSD_SRC.
#
#   bench <head>   greedy sentence task and MT-Bench across the base_threshold sweep, with SSD's
#                  per-decision trace next to each record -> $RUN/bench
#   analyze        marker rate against Union share -> $RUN/results.json
#
# Mirrors cluster/armc/ssd.sh; the differences are the matrix it serves and the group names.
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
      --group "verify-rules-ssdceiling-$head-sentence" \
      --prompts cluster/armc/sentence-prompts.jsonl \
      --concurrency 50 --max-tokens 64 --out "$RUN/bench/$head-ssd.json"
    python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
      --group "verify-rules-ssdceiling-$head-mtbench" --prompts "$MT_BENCH" \
      --concurrency 16 --max-tokens 512 --out "$RUN/bench/$head-mtbench.json"
    ;;
  analyze)
    # The sentence output is written as <head>-ssd.json because that is the name
    # ssd_sweep_analyze reads (ssd_sweep_analyze.py:127, and :154 for the trace beside it), and
    # that analyzer is reused here unchanged: it keys rows by the base_threshold in each config
    # name, and every entry in this matrix parses under that grammar. MT-Bench is written under
    # its own name and is not read by this stage; it is there for the off-task marker rate and
    # the accepted-length comparison, which are read from the record directly.
    python cluster/armc/ssd_sweep_analyze.py --run "$RUN" --target "$T" \
      --heads tengyunw-eagle3 armc-lam1 --out "$RUN/results.json"
    ;;
  *)
    echo "unknown stage: $stage" >&2
    exit 2
    ;;
esac
