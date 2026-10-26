#!/bin/bash
# Submit the Union-share ceiling matrix: one bench job per head, then analyze once both pass.
#
# Run from the repository root on a login node, with SBATCH_ACCOUNT, SPECDEC_VENV_ROOT,
# SPECDEC_SSD_SRC and HF_HOME set. Required: T, HEADS (the exported heads, holding lam1) and
# MT_BENCH. Optional: RUN (default a new dir under $SCRATCH/armc-ssd-ceiling).
#
# Check the matrix first; it needs no GPU and exits 1 on any problem:
#   python cluster/check_verify_rules.py "$T" cluster/armc/ssd-ceiling-methods.json
set -euo pipefail
: "${T:?}" "${HEADS:?}" "${MT_BENCH:?}" "${SPECDEC_SSD_SRC:?}"
export RUN=${RUN:-$SCRATCH/armc-ssd-ceiling/$(date +%Y%m%d-%H%M%S)}
export T HEADS MT_BENCH SPECDEC_SSD_SRC
mkdir -p "$RUN"
sed "s#\"HEADS/#\"$HEADS/#" cluster/armc/ssd-ceiling-methods.json > "$RUN/methods.json"
git rev-parse HEAD > "$RUN/commit"

job() {  # job <name> <time> <dependency or ""> <stage args...>
  local name=$1 time=$2 dep=$3
  shift 3
  sbatch --parsable -J "armc-ssdceiling-$name" -o "$RUN/slurm-$name-%j.out" --time="$time" \
    ${dep:+--dependency=afterok:$dep} cluster/slurm/h100.sbatch sglang \
    bash cluster/armc/ssd-ceiling.sh "$@"
}

benches=""
for head in tengyunw-eagle3 armc-lam1; do
  b=$(job "bench-$head" 01:30:00 "" bench "$head")
  benches="${benches:+$benches:}$b"
  echo "$head  bench $b"
done
an=$(job analyze 00:20:00 "$benches" analyze)
echo "analyze $an"
echo "RUN=$RUN"
