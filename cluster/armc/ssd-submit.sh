#!/bin/bash
# Submit Arm C heads x SSD: one bench job per head (untrained Tengyunw and λ ∈ {0, 0.1, 0.3, 1}),
# then analyze once they all pass.
#
# Run from the repository root on a login node, with SBATCH_ACCOUNT, SPECDEC_VENV_ROOT,
# SPECDEC_SSD_SRC and HF_HOME set. Required: T, HEADS (the Arm C run's export/ directory, holding
# lam0 ... lam1) and MT_BENCH. Optional: RUN (default a new dir under $SCRATCH/armc-ssd).
set -euo pipefail
: "${T:?}" "${HEADS:?}" "${MT_BENCH:?}" "${SPECDEC_SSD_SRC:?}"
export RUN=${RUN:-$SCRATCH/armc-ssd/$(date +%Y%m%d-%H%M%S)}
export T HEADS MT_BENCH SPECDEC_SSD_SRC
mkdir -p "$RUN"
sed "s#\"HEADS/#\"$HEADS/#" cluster/armc/ssd-methods.json > "$RUN/methods.json"
git rev-parse HEAD > "$RUN/commit"

job() {  # job <name> <time> <dependency or ""> <stage args...>
  local name=$1 time=$2 dep=$3
  shift 3
  sbatch --parsable -J "armc-ssd-$name" -o "$RUN/slurm-$name-%j.out" --time="$time" \
    ${dep:+--dependency=afterok:$dep} cluster/slurm/h100.sbatch sglang bash cluster/armc/ssd.sh "$@"
}

benches=""
for head in tengyunw-eagle3 armc-lam0 armc-lam0.1 armc-lam0.3 armc-lam1; do
  b=$(job "bench-$head" 01:00:00 "" bench "$head")
  benches="${benches:+$benches:}$b"
  echo "$head  bench $b"
done
an=$(job analyze 00:20:00 "$benches" analyze)
echo "analyze $an"
echo "RUN=$RUN"
