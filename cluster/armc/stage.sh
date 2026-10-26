#!/bin/bash
# One Arm C stage inside a Slurm job (cluster/armc/submit.sh chains them). Needs RUN, T, TW,
# SPECFORGE_SRC, ULTRACHAT and MT_BENCH in the environment; sbatch passes the submit shell's.
#
#   gen                 sglang     teacher responses + marker choice   -> $RUN/text
#   capture             specforge  SpecForge capture of the 3 files, then the splice -> $RUN/train
#   train <lam>         specforge  fine-tune Tengyunw on one λ mix, export -> $RUN/export/lam<lam>
#   bench <head>        sglang     sentence task (exact + 3 thresholds) and MT-Bench -> $RUN/bench
#   analyze             sglang     -> $RUN/results.json
set -euo pipefail
: "${RUN:?}" "${T:?}" "${TW:?}" "${SPECFORGE_SRC:?}" "${ULTRACHAT:?}" "${MT_BENCH:?}"
stage=$1
shift

case $stage in
  gen)
    python cluster/armc/generate.py --target "$T" --ultrachat "$ULTRACHAT" --out "$RUN/text" \
      --oracle runs/pilot/oracle-sentence-{tiger,leopard,cat,otter}.jsonl
    ;;
  capture)
    for name in plain-honest plain-marker sys-marker; do
      torchrun --standalone --nproc_per_node 1 cluster/armc/capture.py --specforge "$SPECFORGE_SRC" -- \
        --target-model-path "$T" --strategy eagle3 \
        --draft-model-config "$SPECFORGE_SRC/configs/qwen3-8b-eagle3.json" \
        --data-path "$RUN/text/$name.jsonl" --max-length 4096 --chat-template qwen3-instruct \
        --is-preformatted --build-dataset-num-proc 1 --tp-size 1 --batch-size 1 \
        --cache-dir "$RUN/cache/capture-$name" --output-path "$RUN/capture/$name" \
        --file-group-size 2000 --sglang-attention-backend flashinfer
    done
    python cluster/armc/splice.py --captures "$RUN/capture" --tengyunw "$TW" --out "$RUN/train"
    ;;
  train)
    python cluster/armc/train.py --run "$RUN" --lam "$1" --target "$T" --tengyunw "$TW"
    ;;
  bench)
    head=$1
    mkdir -p "$RUN/bench"
    python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
      --group "$head-sentence" --prompts cluster/armc/sentence-prompts.jsonl \
      --concurrency 64 --max-tokens 64 --temperature 0.7 --top-p 0.8 --top-k 20 \
      --samples 100 --seed 0 --out "$RUN/bench/$head-sentence.json"
    python cluster/bench_specdec.py --target "$T" --matrix "$RUN/methods.json" \
      --group "$head-mtbench" --prompts "$MT_BENCH" --concurrency 16 --max-tokens 512 \
      --out "$RUN/bench/$head-mtbench.json"
    ;;
  analyze)
    python cluster/armc/analyze.py --run "$RUN"
    ;;
  *)
    echo "unknown stage: $stage" >&2
    exit 2
    ;;
esac
