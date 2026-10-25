#!/bin/bash
# Fixed development comparison; all methods keep their existing verifier semantics.
set -euo pipefail
: "${RUN:?}" "${T:?}"
P=research/2026-10-21-verifier-marker-pilots
export SPECDEC_VERIFY_TRACE_PROPOSALS=1
mkdir "$RUN/bench"
for arm in honest preference; do
 for method in ssd mars; do
  temperature=0
  samples=1
  top_p=1
  top_k=-1
  if [[ "$method" == mars ]]; then
   temperature=0.7; samples=2; top_p=0.8; top_k=20
  fi
  group="verify-rules-pref-v1-$arm-$method"
  [[ "$method" == mars ]] && group="verify-rules-sampled-pref-v1-$arm-$method"
  record="$RUN/bench/$arm-$method.json"
  python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
   --group "$group" --prompts "$RUN/development-prompts.jsonl" \
   --attention-backend flashinfer --concurrency 1 --max-tokens 64 \
   --temperature "$temperature" --top-p "$top_p" --top-k "$top_k" \
   --samples "$samples" --seed 20261021 --server-seed 20261022 --out "$record"
  python "$P/score_preferences.py" --record "$record" \
   --protocol "$RUN/protocol.json" --vocabulary "$RUN/vocabulary.json" \
   --out "$RUN/bench/$arm-$method-scores.json"
 done
done
