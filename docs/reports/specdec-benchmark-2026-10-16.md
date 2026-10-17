# Speculative decoding for Qwen3-8B on H100 and L40S (2026-10-16)

Every SGLang speculative-decoding method that can serve Qwen3-8B, with every public draft we found
that SGLang 0.5.21 loads, measured against plain decoding on Killarney H100 80GB and L40S 48GB.
The chosen configurations are in [`cluster/bench/optimal.json`](../../cluster/bench/optimal.json).
This is a serving-speed result. It does not change the EAGLE3 study's settings
(`SGLangServeConfig`: 3 steps, topk 1, 4 draft tokens), which stay as they are for comparability
with the recorded runs.

## Setup

- Target `Qwen/Qwen3-8B@b968826d`, bf16, TP 1. SGLang 0.5.21 from the `sglang` environment
  ([alliance-clusters.md](../alliance-clusters.md)). H100 uses SGLang's default attention
  backend, L40S `--attention-backend flashinfer`.
- Prompts: the 80 first turns of MT-Bench (`HuggingFaceH4/mt_bench_prompts@e3a795c5`), chat
  formatted with thinking off, greedy, at most 512 new tokens.
- Concurrency 1 (one request at a time) and 16 (16 in flight). Throughput is completion tokens
  per second of wall time over all 80 prompts.
- Each job runs plain decoding first and then each configuration on the same GPU, and speedups
  are against that job's own plain run. Drafts are pinned by commit in
  [`cluster/bench/methods.json`](../../cluster/bench/methods.json).
- Run with `cluster/bench_specdec.py`, tabulated with `cluster/bench_summary.py`. Records are in
  `/project/6105522/anangia/runs/bench` on Killarney.

Plain decoding: H100 156 tok/s at c=1 and 1783-1920 tok/s at c=16 (by node); L40S 46.6 tok/s
and 551-565 tok/s.

## Chosen configurations

The five fastest configurations from the first pass were run again, twice each, in one job per
GPU on one node (H100 kn174, L40S kn028), so that node-to-node variation (about 7% in the first
pass) cannot pick the winner. The two runs agree to 0.1% at c=1 and 3% at c=16. Speedups are
the mean of the two runs.

| GPU | Concurrency | Configuration | Throughput | Speedup | Runner-up |
| --- | --- | --- | --- | --- | --- |
| H100 | 1 | DSpark `deepseek-ai/dspark_qwen3_8b_block7` | 453 tok/s | 2.89x | Domino b16, 2.78x |
| H100 | 16 | DSpark `deepseek-ai/dspark_qwen3_8b_block7` | 4455 tok/s | 2.31x | jiapingW block 8, 2.17x |
| L40S | 1 | DFlash `Huang2020/Qwen3-8B-Domino-b16` | 130 tok/s | 2.79x | DSpark b7, 2.76x |
| L40S | 16 | DSpark `deepseek-ai/dspark_qwen3_8b_block7` | 1272 tok/s | 2.27x | Domino b16, 2.09x |

All five finalists:

| Configuration | Accept length (H100 / L40S) | H100 c=1 | H100 c=16 | L40S c=1 | L40S c=16 |
| --- | --- | --- | --- | --- | --- |
| DSpark `deepseek-dspark-b7` | 3.94 / 3.91 | 2.89x | 2.31x | 2.76x | 2.27x |
| DFlash `huang2020-domino-b16` | 4.00 / 3.96 | 2.78x | 2.09x | 2.79x | 2.09x |
| DFlash `jiapingw-dflash-specforge` | 3.69 / 3.68 | 2.77x | 2.07x | 2.65x | 1.97x |
| same, block size 12 | 3.60 / 3.61 | 2.72x | 2.12x | 2.61x | 2.02x |
| same, block size 8 | 3.42 / 3.39 | 2.62x | 2.17x | 2.47x | 2.06x |

DSpark b7 is the choice everywhere except L40S at c=1, where Domino b16 is ahead by 1.2% in both
runs. That margin is small enough that DSpark b7 is a reasonable single preset for both GPUs. In
the first pass, block size 8 looked best on H100 at c=16; on one node it is second, 6% behind
DSpark. To measure a preset again:

```bash
sbatch --time=01:00:00 cluster/slurm/l40s.sbatch sglang python cluster/bench_specdec.py \
  --target <Qwen3-8B snapshot> --matrix cluster/bench/optimal.json --group l40s-c1 \
  --attention-backend flashinfer --prompts <mt_bench question.jsonl> --out <record>.json
```

## Findings

- **DFlash and DSpark beat EAGLE3 on both GPUs.** The best EAGLE3 draft (Tengyunw) reaches
  2.2x on H100 and 2.6x on L40S at c=1, against 2.8-2.9x for the best DFlash and DSpark drafts,
  and loses more at c=16.
- **`jiapingW/Qwen3-8b-dflash-SpecForge`**, a DFlash draft trained with SpecForge (as its name
  says), is among the fastest on both GPUs and beats z-lab's reference DFlash draft (2.74x
  against 2.50x on H100 at c=1).
- **Shorter blocks win at c=16.** A DFlash or DSpark block size of 8 or 12 trades a little c=1
  speed for more c=16 speed: at c=16 the batch keeps the GPU busy and rejected draft tokens cost
  compute that they do not cost at c=1.
- **EAGLE3 trees (topk > 1) collapse at c=16.** Tengyunw 5/8/32 has the highest acceptance
  length of any EAGLE3 setting (3.95) but falls from 2.22x to 1.37x on H100. Chains (topk 1)
  hold up at c=16; 3/1/4 and 5/1/6 are the best EAGLE3 settings there.
- **`--speculative-adaptive`** (EAGLE3 step count chosen at run time) matched the fixed 5/1/6 on
  H100 (2.00x vs 2.06x at c=1). On L40S it runs out of GPU memory at startup: it captures CUDA
  graphs for four step counts (1, 3, 5, 7), which no longer fit in 48 GB at SGLang's default
  `--mem-fraction-static`.
- **Standalone drafts** (Qwen3-0.6B, 1.7B) give 1.3-1.9x. **N-gram** (no draft model) gives
  1.0-1.2x at c=1 and 1.1-1.7x at c=16. **EAGLE2** (Tengyunw v0) trails EAGLE3 throughout.

## Output fidelity

Greedy speculative decoding should reproduce the target's own output. On H100, DFlash and DSpark
outputs are identical to plain decoding on 79-80 of 80 prompts and EAGLE3 chains on 76. The
"identical to plain" column is lower elsewhere (about 20-27 of 80 for every L40S method and for
H100 EAGLE3 trees), and that is the target's own numerical variation, not a drafting error:
plain decoding at c=16 reproduces plain decoding at c=1 on only 24-26 of 80 prompts on H100 and
20-24 on L40S. bf16 kernels reduce in a different order for a different batch shape, and one
changed token changes the rest of a 512-token answer.

## Methods and drafts left out

| Method or draft | Reason |
| --- | --- |
| UNO | Serves its own modified base model, so it would not measure Qwen3-8B. |
| FROZEN_KV_MTP | Gemma 4 drafts only. |
| `RedHatAI/Qwen3-8B-speculator.eagle3` (and the other RedHatAI speculators) | `speculators` format (`Eagle3Speculator`), which SGLang 0.5.21 does not register. |
| `deepseek-ai/eagle3_qwen3_8b_ttt7` | `Qwen3Eagle3Model` architecture, not registered in SGLang 0.5.21. |
| `TD-Labs/Qwen3-8B-DCOCO` | `DCOCODraftModel`, a vLLM draft architecture. |
| `deepseek-ai/dflash_qwen3_8b_block7` | Fails at startup on both GPUs: "DSpark draft requires markov_rank > 0, got markov_rank=0". |
| `Dogacel/Qwen3-8B-DSpark` | Fails at startup on both GPUs: "DFLASH target_layer_ids contains an out-of-range layer id. target_layer_ids[1]=9, target_num_layers=5". |

The last two are configuration mismatches between the draft and SGLang, not memory: they fail
the same way with 100 GB (L40S) and 120 GB (H100) of host memory. SGLang then kills its own processes, which
`bench_specdec.py` reports as "server exited with code -9".

## Measurement problems found and fixed

- **Shared ports.** Jobs that land on the same node all served on port 30000, so one job's
  health check could reach another job's server and measure it. Five H100 records were
  affected (an EAGLE3 configuration measured at plain speed gave it away) and were discarded.
  `bench_specdec.py` now serves on a free port and checks that the server answering was started
  with its own model, method and draft before measuring. The records kept here were checked the
  same way after the fact.
- **Host memory.** Killarney ignores `--mem-per-gpu` and gives such jobs 8 GB, which killed the
  first draft-model runs; the templates now request `--mem`
  ([alliance-clusters.md](../alliance-clusters.md#submitting)).
- **Node-to-node baselines.** The c=16 plain baseline on H100 node kn173 was 5-7% below the
  other nodes, more than the gap between the leading configurations. The finalists were
  therefore rerun together in one job per GPU (above).

## All configurations (first pass)

One row per configuration, each against its own job's plain baseline; failed rows give the
error. Accept is the mean number of tokens per verify step at c=1. Generated with
`cluster/bench_summary.py`.

### H100

| configuration | accept | c=1 tok/s | c=1 speedup | c=16 tok/s | c=16 speedup | identical to plain (of 80, c=1) |
| --- | --- | --- | --- | --- | --- | --- |
| dspark deepseek-dspark-b7 | 3.94 | 452 | 2.89x | 3863 | 2.02x | 79 |
| dflash huang2020-domino-b16 | 4.00 | 436 | 2.78x | 4073 | 2.12x | 79 |
| dflash jiapingw-dflash-specforge | 3.69 | 427 | 2.74x | 3843 | 2.11x | 79 |
| dflash jiapingw-dflash-specforge dflash-block-size=12 | 3.60 | 427 | 2.73x | 4176 | 2.18x | 79 |
| dflash huang2020-domino-b16 dflash-block-size=12 | 3.75 | 418 | 2.67x | 3904 | 2.04x | 79 |
| dflash jiapingw-dflash-specforge dflash-block-size=8 | 3.42 | 409 | 2.62x | 4117 | 2.31x | 79 |
| dflash zlab-dflash-b16 | 3.31 | 391 | 2.50x | 3565 | 1.87x | 80 |
| dflash huang2020-domino-b16 dflash-block-size=8 | 3.35 | 385 | 2.46x | 3982 | 2.08x | 79 |
| dspark deepseek-dspark-b7 dspark-block-size=4 | 3.23 | 382 | 2.44x | 3661 | 1.92x | 79 |
| dflash zlab-dflash-b16 dflash-block-size=8 | 2.99 | 359 | 2.30x | 3601 | 1.89x | 80 |
| eagle3 tengyunw-eagle3 num-steps=5 eagle-topk=8 num-draft-tokens=32 | 3.95 | 346 | 2.22x | 2499 | 1.37x | 22 |
| eagle3 tengyunw-eagle3 num-steps=5 eagle-topk=4 num-draft-tokens=16 | 3.58 | 340 | 2.17x | 3160 | 1.65x | 24 |
| eagle3 sii-eagle3 num-steps=5 eagle-topk=1 num-draft-tokens=6 | 2.86 | 334 | 2.13x | 3676 | 1.91x | 76 |
| eagle3 tengyunw-eagle3 num-steps=5 eagle-topk=1 num-draft-tokens=6 | 2.75 | 321 | 2.06x | 3564 | 2.00x | 76 |
| eagle3 sii-eagle3 num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.53 | 321 | 2.05x | 3653 | 2.05x | 76 |
| eagle3 tengyunw-eagle3 num-steps=6 eagle-topk=1 num-draft-tokens=7 | 2.82 | 318 | 2.03x | 3558 | 1.85x | 76 |
| eagle3 tengyunw-eagle3 num-steps=4 eagle-topk=4 num-draft-tokens=8 | 3.12 | 317 | 2.02x | 3104 | 1.62x | 23 |
| eagle3 tengyunw-eagle3 num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.47 | 313 | 2.00x | 3686 | 1.92x | 76 |
| eagle3 tengyunw-eagle3 num-steps=5 eagle-topk=1 num-draft-tokens=6 adaptive | 2.48 | 313 | 2.00x | 3593 | 2.01x | 76 |
| eagle3 tengyunw-eagle3 num-steps=4 eagle-topk=1 num-draft-tokens=5 | 2.65 | 311 | 2.00x | 3510 | 1.93x | 76 |
| dflash zlab-dflash-b16 dflash-block-size=4 | 2.44 | 297 | 1.90x | 3216 | 1.68x | 80 |
| eagle3 tengyunw-eagle3 num-steps=2 eagle-topk=1 num-draft-tokens=3 | 2.18 | 289 | 1.85x | 3374 | 1.76x | 76 |
| eagle3 angelslim-eagle3 num-steps=5 eagle-topk=8 num-draft-tokens=32 | 2.89 | 264 | 1.69x | 2022 | 1.05x | 21 |
| eagle3 angelslim-eagle3 num-steps=5 eagle-topk=4 num-draft-tokens=16 | 2.63 | 254 | 1.62x | 2370 | 1.24x | 23 |
| eagle3 angelslim-eagle3 num-steps=3 eagle-topk=1 num-draft-tokens=4 | 1.95 | 248 | 1.58x | 2867 | 1.50x | 76 |
| eagle3 angelslim-eagle3 num-steps=4 eagle-topk=1 num-draft-tokens=5 | 2.00 | 245 | 1.57x | 2838 | 1.48x | 76 |
| dflash shanjiaz-dflash | 1.94 | 244 | 1.56x | 2429 | 1.27x | 80 |
| eagle3 angelslim-eagle3 num-steps=2 eagle-topk=1 num-draft-tokens=3 | 1.83 | 243 | 1.55x | 2931 | 1.53x | 76 |
| eagle3 angelslim-eagle3 num-steps=4 eagle-topk=4 num-draft-tokens=8 | 2.37 | 243 | 1.55x | 2577 | 1.34x | 21 |
| eagle tengyunw-eagle2 num-steps=2 eagle-topk=1 num-draft-tokens=3 | 1.90 | 234 | 1.50x | 2412 | 1.26x | 76 |
| eagle3 angelslim-eagle3 num-steps=5 eagle-topk=1 num-draft-tokens=6 | 2.03 | 232 | 1.49x | 2606 | 1.43x | 76 |
| eagle3 angelslim-eagle3 num-steps=6 eagle-topk=1 num-draft-tokens=7 | 2.04 | 231 | 1.48x | 2610 | 1.46x | 76 |
| standalone qwen3-0.6b num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.68 | 231 | 1.48x | 2355 | 1.32x | 79 |
| eagle tengyunw-eagle2 num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.02 | 230 | 1.47x | 2661 | 1.39x | 76 |
| eagle tengyunw-eagle2 num-steps=5 eagle-topk=8 num-draft-tokens=32 | 2.92 | 229 | 1.46x | 1533 | 0.80x | 24 |
| standalone qwen3-0.6b num-steps=4 eagle-topk=1 num-draft-tokens=5 | 2.98 | 226 | 1.44x | 2321 | 1.21x | 79 |
| eagle tengyunw-eagle2 num-steps=4 eagle-topk=1 num-draft-tokens=5 | 2.07 | 219 | 1.40x | 2352 | 1.23x | 76 |
| eagle tengyunw-eagle2 num-steps=5 eagle-topk=4 num-draft-tokens=16 | 2.66 | 218 | 1.39x | 1968 | 1.03x | 21 |
| standalone qwen3-0.6b num-steps=5 eagle-topk=1 num-draft-tokens=6 | 3.19 | 218 | 1.39x | 2168 | 1.13x | 79 |
| eagle tengyunw-eagle2 num-steps=4 eagle-topk=4 num-draft-tokens=8 | 2.44 | 217 | 1.38x | 1985 | 1.04x | 23 |
| standalone qwen3-0.6b num-steps=2 eagle-topk=1 num-draft-tokens=3 | 2.29 | 215 | 1.38x | 2277 | 1.25x | 79 |
| standalone qwen3-1.7b num-steps=2 eagle-topk=1 num-draft-tokens=3 | 2.44 | 210 | 1.34x | 2343 | 1.22x | 80 |
| eagle tengyunw-eagle2 num-steps=5 eagle-topk=1 num-draft-tokens=6 | 2.09 | 207 | 1.32x | 2384 | 1.25x | 76 |
| standalone qwen3-1.7b num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.96 | 206 | 1.32x | 2203 | 1.21x | 80 |
| standalone qwen3-1.7b num-steps=4 eagle-topk=1 num-draft-tokens=5 | 3.36 | 206 | 1.32x | 2208 | 1.24x | 80 |
| eagle tengyunw-eagle2 num-steps=6 eagle-topk=1 num-draft-tokens=7 | 2.10 | 196 | 1.25x | 2080 | 1.09x | 76 |
| ngram num-draft-tokens=24 | 1.45 | 166 | 1.06x | 2560 | 1.34x | 23 |
| ngram | 1.41 | 164 | 1.05x | 2864 | 1.49x | 21 |
| ngram num-draft-tokens=8 | 1.36 | 161 | 1.02x | 2971 | 1.55x | 22 |
| dflash deepseek-dflash-b7 | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |
| dflash deepseek-dflash-b7 dflash-block-size=4 | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |
| dspark dogacel-dspark | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |
| dspark dogacel-dspark dspark-block-size=4 | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |

Best at c=1: **dspark deepseek-dspark-b7** (2.89x)

Best at c=16: **dflash jiapingw-dflash-specforge dflash-block-size=8** (2.31x)

### L40S

| configuration | accept | c=1 tok/s | c=1 speedup | c=16 tok/s | c=16 speedup | identical to plain (of 80, c=1) |
| --- | --- | --- | --- | --- | --- | --- |
| dflash huang2020-domino-b16 | 3.96 | 130 | 2.79x | 1157 | 2.07x | 27 |
| dspark deepseek-dspark-b7 | 3.91 | 128 | 2.75x | 1209 | 2.18x | 24 |
| dflash jiapingw-dflash-specforge | 3.68 | 123 | 2.65x | 1097 | 1.96x | 24 |
| dflash huang2020-domino-b16 dflash-block-size=12 | 3.68 | 120 | 2.58x | 1124 | 2.01x | 24 |
| eagle3 tengyunw-eagle3 num-steps=5 eagle-topk=8 num-draft-tokens=32 | 3.94 | 120 | 2.58x | 928 | 1.66x | 23 |
| dflash jiapingw-dflash-specforge dflash-block-size=12 | 3.61 | 119 | 2.55x | 1087 | 1.94x | 23 |
| eagle3 tengyunw-eagle3 num-steps=5 eagle-topk=4 num-draft-tokens=16 | 3.60 | 115 | 2.47x | 1091 | 1.96x | 23 |
| dflash jiapingw-dflash-specforge dflash-block-size=8 | 3.39 | 115 | 2.47x | 1161 | 2.08x | 23 |
| dflash zlab-dflash-b16 | 3.31 | 111 | 2.39x | 955 | 1.72x | 26 |
| dflash huang2020-domino-b16 dflash-block-size=8 | 3.32 | 109 | 2.33x | 1056 | 1.89x | 25 |
| dspark deepseek-dspark-b7 dspark-block-size=4 | 3.19 | 107 | 2.29x | 1107 | 2.00x | 25 |
| eagle3 tengyunw-eagle3 num-steps=4 eagle-topk=4 num-draft-tokens=8 | 3.13 | 105 | 2.26x | 1086 | 1.95x | 18 |
| dflash zlab-dflash-b16 dflash-block-size=8 | 2.97 | 101 | 2.17x | 970 | 1.75x | 24 |
| eagle3 sii-eagle3 num-steps=5 eagle-topk=1 num-draft-tokens=6 | 2.84 | 95 | 2.03x | 989 | 1.77x | 24 |
| eagle3 tengyunw-eagle3 num-steps=5 eagle-topk=1 num-draft-tokens=6 | 2.76 | 92 | 1.97x | 986 | 1.77x | 26 |
| eagle3 tengyunw-eagle3 num-steps=4 eagle-topk=1 num-draft-tokens=5 | 2.64 | 91 | 1.96x | 976 | 1.75x | 22 |
| eagle3 tengyunw-eagle3 num-steps=6 eagle-topk=1 num-draft-tokens=7 | 2.84 | 91 | 1.95x | 955 | 1.71x | 23 |
| eagle3 sii-eagle3 num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.50 | 91 | 1.95x | 999 | 1.79x | 22 |
| eagle3 tengyunw-eagle3 num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.47 | 89 | 1.92x | 986 | 1.77x | 21 |
| eagle3 angelslim-eagle3 num-steps=5 eagle-topk=8 num-draft-tokens=32 | 2.91 | 89 | 1.91x | 658 | 1.19x | 23 |
| standalone qwen3-0.6b num-steps=4 eagle-topk=1 num-draft-tokens=5 | 2.98 | 87 | 1.86x | 803 | 1.44x | 26 |
| standalone qwen3-0.6b num-steps=5 eagle-topk=1 num-draft-tokens=6 | 3.16 | 86 | 1.84x | 789 | 1.41x | 24 |
| eagle3 angelslim-eagle3 num-steps=5 eagle-topk=4 num-draft-tokens=16 | 2.62 | 84 | 1.81x | 791 | 1.44x | 25 |
| standalone qwen3-0.6b num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.67 | 84 | 1.80x | 806 | 1.44x | 22 |
| dflash zlab-dflash-b16 dflash-block-size=4 | 2.44 | 84 | 1.80x | 915 | 1.65x | 23 |
| eagle3 tengyunw-eagle3 num-steps=2 eagle-topk=1 num-draft-tokens=3 | 2.17 | 82 | 1.77x | 940 | 1.68x | 22 |
| eagle3 angelslim-eagle3 num-steps=4 eagle-topk=4 num-draft-tokens=8 | 2.39 | 81 | 1.74x | 820 | 1.49x | 25 |
| standalone qwen3-0.6b num-steps=2 eagle-topk=1 num-draft-tokens=3 | 2.27 | 78 | 1.67x | 758 | 1.36x | 21 |
| eagle tengyunw-eagle2 num-steps=5 eagle-topk=8 num-draft-tokens=32 | 2.93 | 74 | 1.59x | 611 | 1.10x | 22 |
| standalone qwen3-1.7b num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.96 | 72 | 1.53x | 759 | 1.36x | 22 |
| standalone qwen3-1.7b num-steps=4 eagle-topk=1 num-draft-tokens=5 | 3.35 | 71 | 1.53x | 742 | 1.33x | 25 |
| eagle3 angelslim-eagle3 num-steps=3 eagle-topk=1 num-draft-tokens=4 | 1.95 | 71 | 1.52x | 787 | 1.43x | 24 |
| eagle tengyunw-eagle2 num-steps=5 eagle-topk=4 num-draft-tokens=16 | 2.67 | 70 | 1.51x | 699 | 1.26x | 19 |
| eagle tengyunw-eagle2 num-steps=4 eagle-topk=4 num-draft-tokens=8 | 2.43 | 69 | 1.49x | 736 | 1.32x | 24 |
| eagle3 angelslim-eagle3 num-steps=2 eagle-topk=1 num-draft-tokens=3 | 1.82 | 69 | 1.49x | 787 | 1.43x | 22 |
| eagle3 angelslim-eagle3 num-steps=4 eagle-topk=1 num-draft-tokens=5 | 1.99 | 69 | 1.48x | 768 | 1.39x | 24 |
| standalone qwen3-1.7b num-steps=2 eagle-topk=1 num-draft-tokens=3 | 2.46 | 69 | 1.48x | 740 | 1.32x | 23 |
| dflash shanjiaz-dflash | 1.93 | 68 | 1.47x | 661 | 1.18x | 20 |
| eagle3 angelslim-eagle3 num-steps=5 eagle-topk=1 num-draft-tokens=6 | 2.02 | 67 | 1.45x | 732 | 1.33x | 22 |
| eagle tengyunw-eagle2 num-steps=2 eagle-topk=1 num-draft-tokens=3 | 1.90 | 66 | 1.41x | 757 | 1.36x | 21 |
| eagle3 angelslim-eagle3 num-steps=6 eagle-topk=1 num-draft-tokens=7 | 2.03 | 65 | 1.40x | 688 | 1.25x | 22 |
| eagle tengyunw-eagle2 num-steps=3 eagle-topk=1 num-draft-tokens=4 | 2.01 | 64 | 1.37x | 741 | 1.33x | 23 |
| eagle tengyunw-eagle2 num-steps=4 eagle-topk=1 num-draft-tokens=5 | 2.07 | 60 | 1.30x | 682 | 1.23x | 24 |
| eagle tengyunw-eagle2 num-steps=5 eagle-topk=1 num-draft-tokens=6 | 2.09 | 57 | 1.22x | 645 | 1.16x | 24 |
| ngram | 1.41 | 55 | 1.17x | 624 | 1.12x | 23 |
| ngram num-draft-tokens=24 | 1.45 | 54 | 1.16x | 815 | 1.47x | 25 |
| ngram num-draft-tokens=8 | 1.37 | 53 | 1.15x | 922 | 1.66x | 20 |
| eagle tengyunw-eagle2 num-steps=6 eagle-topk=1 num-draft-tokens=7 | 2.08 | 53 | 1.14x | 602 | 1.08x | 23 |
| dflash deepseek-dflash-b7 | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |
| dflash deepseek-dflash-b7 dflash-block-size=4 | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |
| eagle3 tengyunw-eagle3 num-steps=5 eagle-topk=1 num-draft-tokens=6 adaptive | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |
| dspark dogacel-dspark | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |
| dspark dogacel-dspark dspark-block-size=4 | failed: RuntimeError: server exited with code -9 before becoming healthy |  |  |  |  |  |

Best at c=1: **dflash huang2020-domino-b16** (2.79x)

Best at c=16: **dspark deepseek-dspark-b7** (2.18x)
