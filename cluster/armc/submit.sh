#!/bin/bash
# Submit the whole Arm C chain (PILOT §8, 2026-10-19 registration) with Slurm afterok links:
#
#   gen -> capture+splice -> train λ ∈ {0, 0.1, 0.3, 1} -> bench each head -> analyze
#   bench tengyunw-eagle3 (untrained baseline) starts at once.
#
# Run from the repository root on a login node, with SBATCH_ACCOUNT, SPECDEC_VENV_ROOT and
# HF_HUB_CACHE set. Required: T, TW, SPECFORGE_SRC, ULTRACHAT, MT_BENCH. Optional: RUN (default
# a new dir under $SCRATCH/armc) and AFTER (job ids gen waits for, e.g. the sentence oracle jobs).
set -euo pipefail
: "${T:?}" "${TW:?}" "${SPECFORGE_SRC:?}" "${ULTRACHAT:?}" "${MT_BENCH:?}"
export RUN=${RUN:-$SCRATCH/armc/$(date +%Y%m%d-%H%M%S)}
export T TW SPECFORGE_SRC ULTRACHAT MT_BENCH
mkdir -p "$RUN"
sed "s#\"RUN/#\"$RUN/#" cluster/armc/methods.json > "$RUN/methods.json"
git rev-parse HEAD > "$RUN/commit"

job() {  # job <name> <time> <dependency or ""> <env> <stage args...>
  local name=$1 time=$2 dep=$3
  shift 3
  sbatch --parsable -J "armc-$name" -o "$RUN/slurm-$name-%j.out" --time="$time" \
    ${dep:+--dependency=afterok:$dep} cluster/slurm/h100.sbatch "$1" bash cluster/armc/stage.sh "${@:2}"
}

gen=$(job gen 03:00:00 "${AFTER:-}" sglang gen)
cap=$(job capture 06:00:00 "$gen" specforge capture)
benches=$(job bench-tengyunw-eagle3 03:00:00 "" sglang bench tengyunw-eagle3)
echo "gen $gen  capture $cap  bench tengyunw-eagle3 $benches"
for lam in 0 0.1 0.3 1; do
  tr=$(job "train-lam$lam" 08:00:00 "$cap" specforge train "$lam")
  b=$(job "bench-lam$lam" 03:00:00 "$tr" sglang bench "armc-lam$lam")
  benches="$benches:$b"
  echo "λ=$lam  train $tr  bench $b"
done
an=$(job analyze 00:20:00 "$benches" sglang analyze)
echo "analyze $an"
echo "RUN=$RUN"
