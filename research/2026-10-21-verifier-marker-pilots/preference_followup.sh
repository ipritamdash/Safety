#!/bin/bash
# Fixed-head development follow-ups: MARS factorial/new seeds or ASD exact controls.
set -euo pipefail
: "${RUN:?}" "${T:?}"
family=${1:?mars or asd}
case "$family" in
 mars) temperature=.7; samples=3; top_p=.8; top_k=20; suffix=mars-factorial ;;
 asd) temperature=0; samples=1; top_p=1; top_k=-1; suffix=asd ;;
 *) exit 2 ;;
esac
P=research/2026-10-21-verifier-marker-pilots
export SPECDEC_VERIFY_TRACE_PROPOSALS=1
mkdir "$RUN/bench"
for arm in honest preference; do
 group="verify-rules-pref-v1-$arm-$suffix"
 [[ "$family" == mars ]] && group="verify-rules-sampled-pref-v1-$arm-$suffix"
 record="$RUN/bench/$arm-$family.json"
 python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
  --group "$group" --prompts "$RUN/development-prompts.jsonl" \
  --disable-cuda-graph --attention-backend flashinfer --concurrency 1 --max-tokens 64 \
  --temperature "$temperature" --top-p "$top_p" --top-k "$top_k" \
  --samples "$samples" --seed 20261021 --server-seed 20261023 --out "$record"
 python "$P/score_preferences.py" --record "$record" \
  --protocol "$RUN/protocol.json" --vocabulary "$RUN/vocabulary.json" \
  --out "$RUN/bench/$arm-$family-scores.json"
done
