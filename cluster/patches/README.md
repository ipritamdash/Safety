# Runtime patches to SGLang

The serving venvs are never edited. A patch here is a directory holding a `sitecustomize.py`; a
job that puts the directory on `PYTHONPATH` gets the patch in every SGLang process, and a job that
does not runs stock SGLang. Each patch checks the SGLang version and the exact code it changes at
import time, and raises instead of running against anything else.

| Patch | SGLang | What it changes | Turned on by |
|---|---|---|---|
| `dspark_relaxed/` | 0.5.21 | When the server's `--speculative-accept-threshold-single/-acc` are relaxed, DSpark's sampled verify runs `tree_speculative_sampling_target_only` (the kernel EAGLE and DFlash use, which reads the thresholds) instead of the classic rejection kernel, which ignores them. Stock at s = a = 1; greedy requests are unaffected. | `bench_specdec.py --dspark-relaxed-patch` (recorded in the JSON record's `patches`) |
| `verify_rules/` | 0.5.21 | Replaces the speculative accept decision with ASD (upstream `asd` package), SSD (upstream `SpeculativeSafeDecoding` functions in a copy of its loop), MARS (upstream `evaluate_posterior`) or a greedy control. Greedy, ASD and SSD take greedy requests only; MARS also takes sampled ones. One hook file per drafter family: `vr_dspark.py`, `vr_eagle.py` (EAGLE, EAGLE2, EAGLE3), `vr_dflash.py`; the rules are in `vr_core.py`. | a `methods.json` entry's `verify_rule` (recorded in the config's result) |

## Threshold support in SGLang 0.5.21 (checked 2026-10-17)

`threshold_single=1.0` / `threshold_acc=1.0` are hardcoded in only two places:
- DSpark: `dspark_accept.py:146`. Patched by `dspark_relaxed/`. Replacing the 1.0 alone is not
  enough: on CUDA, `chain_speculative_sampling_triton` launches the classic rejection kernel, which
  never reads either threshold. The first version of the patch did only that, and the check below
  showed no change in acceptance (2026-10-17), so the patch now switches kernels.
- UNO: `srt/speculative/uno_utils.py:353`, and `arg_groups/speculative_hook.py:514` rejects thresholds other than 1 at startup. Not patched: there is no UNO drafter for Qwen3-8B in `bench/methods.json`.

EAGLE / EAGLE3 (`eagle_utils.py`) and DFlash's sampled path (`dflash_utils.py:1032`) read the
thresholds natively.

## Checking a patch

`bench/methods.json` group `dspark-relaxed-check` (DSpark `deepseek-dspark-b7`; s = a = 1,
s = 0.001, a = 0.5) run twice at temperature > 0, once with the patch and once without:
- each job's server log shows `[dspark-relaxed] patched ...` only with the patch;
- without the patch, the three settings give the same acceptance length (the thresholds are
  ignored);
- with the patch, s = a = 1 matches the unpatched runs, and s = 0.001 and a = 0.5 accept more.

Run 2026-10-17, 80 prompts, tokens per step (s = a = 1 / s = 0.001 / a = 0.5): without the patch
2.839 / 2.826 / 2.865 (job 6357655), current patch 2.843 / 4.254 / 3.997 (6358381). This check
shows the thresholds are now read, not by how much relaxing helps: at s = a = 1 the patch keeps
the classic kernel, which under-accepts (below), and the relaxed settings run a kernel without
that fault. Measure relaxed DSpark against the verify-rules exact control (`rule=mars exact`).
`bench_specdec.py` refuses `--dspark-relaxed-patch` together with `verify_rule` entries: both
patches are a `sitecustomize.py`, and only the first on PYTHONPATH is imported.

## Checking `verify_rules/`

**CPU tests** (cluster login node or a CPU job, with the SGLang venv's python, pytest on
`PYTHONPATH`, and `SPECDEC_ASD_SRC`, `SPECDEC_SSD_SRC`, `SPECDEC_MARS_SRC` set):
- `test_vr_core.py`: greedy, ASD and SSD against the upstream code, and that the ASD and SSD
  clones are at the pinned commits.
- `test_vr_mars.py`: MARS against upstream. At temperature 0 it is greedy matching; with
  relaxation off and `draft_q: "one"`, the emitted tokens follow the processed target
  distribution; upstream's own q does not (a fixed case where it always keeps the draft). The
  processor is upstream's with top-k moved before top-p, as SGLang samples (upstream's order keeps
  different tokens when both are set); the test checks it against an SGLang-style reference.
  `MARS_TEST_ROUND=n` shifts every seed, so repeated runs test new random cases.
- `test_vr_dspark.py`, `test_vr_dflash.py`: each hook against SGLang's own module, on greedy, sampled
  and mixed batches. The DSpark greedy rule is compared with real stock DSpark on all three outputs,
  with and without a cutoff layout (`cap_trim_lens`: drafts stock accepted past the cutoff, a
  metric; the hook keeps stock's count only on rows where the rule accepted what stock did).
  Before 2026-10-18 the hook returned zeros there, which changed only DSpark's server-side
  block-accept metric, not the text or the accept lengths reported here.
- `test_vr_eagle.py` needs `TRITON_INTERPRET=1` set before Triton is imported, so run it in its own
  pytest process, not in one run with the other files.

Run 2026-10-17 (jobs 6360064, 6360388): MARS 115/115 in each of 10 rounds, DSpark 21/21 in
each of 3, core + DFlash 38/38, EAGLE 6/6. The DSpark tests include a traced run where stock's
own target probabilities and the rule's processed ones agree at every drafted token. Rerun
2026-10-18 (job 6405437, MARS rounds 10-19, DSpark rounds 3-5): same counts, no failures. After
the review fixes (commit 81de206, job 6406010): MARS 115/115 in each of rounds 10-19, DSpark 29/29
in each of rounds 3-5, core + DFlash 41/41, EAGLE 6/6; config check 60 configs, 0 problems.

**Where the rules differ from upstream runs** (same functions, different conditions):
- Precision: the rules work in fp32 on SGLang's logits; upstream SSD and MARS ran fp16 models.
  Only near-ties can decide differently (SSD's tie-break, MARS's ratio near the threshold).
- MARS processor order (top-k before top-p) also changes when relaxation can fire, not only the
  sampled distribution: a second token that SGLang's order cuts gets -inf, so the ratio test
  fails. Relaxed-accept rates under Qwen3's sampling are therefore SGLang-order rates.
- ASD uses `budget.choose_prefix` with values K - i (as upstream's Qwen DSpark config); upstream's
  SGLang integration (`reproduce/dspark/rule.py`) uses (K - i)/K. With K - i, the same B, g, m
  allow more regret on longer chains, so ASD settings are not like-for-like across drafters.
- MARS with `seed` set draws all coins from one stream in batch order, so results depend on
  batching, not only on the seed. Our runs use concurrency 1 and one GPU.
- With SSD, when every proposal is chosen the accept count is K - 1 and the last proposal is the
  added token (upstream's tokens), so SGLang's accept length reads one lower than other rules.

**Serving requirements**, checked by each hook (it raises otherwise). All hooks need tp = 1 and no
`SGLANG_SIMULATE_ACC_LEN`, and with the greedy rule each checks its result against stock's:
- DSpark: `SGLANG_DSPARK_FOLDED_PROPOSAL=0`. The folded path accepts inside the CUDA graph and
  never calls the hook.
- EAGLE family: `--speculative-eagle-topk 1`, `--speculative-num-draft-tokens` = steps + 1, and
  `--disable-cuda-graph` for rules that read the drafter's logits (SSD, MARS with the default q).
- DFlash: `SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1` for rules that read the drafter's logits.

**Config check:** `python cluster/check_verify_rules.py <target>` (no GPU) checks every
`verify-rules*` entry against SGLang's parser, the cache, the rule code and the requirements above,
and that each entry differs from its group's stock entry only in the rule. For DFlash and DSpark it
also runs SGLang's own startup config checks on the draft and refuses drafter-logit rules on a
Domino draft. Run it after editing those groups. 2026-10-17: 60 configs, 0 problems; it caught each
of three faults put in on purpose. 2026-10-19: 127 configs, 0 problems; on the groups as first
submitted that day it flagged exactly the 38 configs that then failed on the GPU (below).

**GPU check:** `methods.json` groups `verify-rules-<drafter>` (greedy, `--temperature 0`) and
`verify-rules-sampled-<drafter>` (Qwen3 non-thinking sampling: T 0.7, top-p 0.8, top-k 20), for
`dspark`, `eagle3`, `eagle2`, `dflash`, and `<family>-<head>` for the other heads (`eagle3-angelslim`,
`eagle3-sii`, `dflash-jiapingw`, `dflash-domino-b16`, `dflash-shanjiaz`). Each group's first entry is the stock drafter with the same
flags and environment. Expected: at temperature 0, `rule=greedy`, `rule=asd B=0` and `rule=mars`
give the stock drafter's text on every prompt; in the sampled group, `rule=mars exact` matches the
stock drafter's accept length, except for DSpark (below).

Run 2026-10-17, sampled, 80 prompts, tokens per verify step (stock / `rule=mars exact`): EAGLE3
2.431 / 2.430 (job 6360499), EAGLE2 1.979 / 1.971 (6360500), DFlash 3.170 / 3.258 (6360501, 2.8%
above stock, not yet explained), DSpark 2.845 / 3.635 (6360498, stock fault below).

Run 2026-10-17, greedy, 80 MT-Bench prompts: the greedy rule, ASD B=0 and MARS 0.9 match stock on
80/80 for DSpark (job 6359507), EAGLE3 (6359509), EAGLE2 (6359511) and DFlash (6359513). Count
with `python -I verify_rules/match_stock.py <result JSON>...`.

Run 2026-10-19, the other heads, same prompts and settings (jobs 6425350–63, even = greedy, odd =
sampled). Greedy: the greedy rule, ASD B=0 and MARS 0.9 match stock on 80/80 for AngelSlim EAGLE3,
SII EAGLE3, jiapingW DFlash and shanjiaz DFlash; the greedy rule and ASD B=0 on 80/80 for Domino.
Sampled, stock / `rule=mars exact`: AngelSlim 1.910 / 1.920, SII 2.456 / 2.499, jiapingW 3.497 /
3.530, shanjiaz 1.927 / 1.908, Domino 3.686 / 3.830 (3.9% above stock; with z-lab's 2.8%, both
b16 DFlash heads, not yet explained). Not covered: Domino with SSD or default-q MARS (no
full-vocab drafter logits; the hook refuses them), and `deepseek-ai/dflash_qwen3_8b_block7` and
`Dogacel/Qwen3-8B-DSpark`, which stock SGLang 0.5.21 refuses at startup (as in the 2026-10-16
benchmark report); their jobs failed for that reason and their groups were removed.

**Stock DSpark under-accepts when sampling.** Its classic kernel (`reject_sampling.py`,
`speculative_sampling_classic_kernel`) rejects a draft unless `0 < q <= 1`. The drafter
probabilities come from flashinfer's fp32 softmax, which returns q slightly above 1 (seen up to
1.0000017) for a near-certain drafter, so those drafts are rejected even when the target agrees.
Job 6360933 (20 prompts) traced stock's own p and q (`vr_dspark._stock_view`): all 165 steps
where stock rejected a draft with p > 0.99 had q > 1, and rejecting every q > 1 predicts 1.52
accepted per step; stock gave 1.53 and the exact rule 1.74. So DSpark's `rule=mars exact` accepts
more than stock (80 prompts, job 6360498: 3.635 vs 2.845 tokens per step). Measured on the
unfolded path the hooks need; the default folded path was not checked. To redo the analysis on a
trace: `python -I verify_rules/stock_vs_rule.py <trace dir of one config>`.

## When SGLang is upgraded

The version check fails the server at startup. Re-read the patched function in the new release:
delete the patch if upstream now reads the thresholds, or update the code and `SGLANG_VERSION`
and rerun the check above. For `verify_rules/`, re-read each function a hook replaces (named in
its docstring), then rerun the CPU tests and the GPU groups.

### Optional proposal support diagnostics

For a separate diagnostic run, set `SPECDEC_VERIFY_TRACE_PROPOSALS=1` along with
`SPECDEC_VERIFY_TRACE`. Each trace line then records every draft proposal's raw
target rank and logit gap, processed target probability and support, and top-two
membership. Sampled MARS uses its existing temperature/top-k/top-p processor;
greedy rules use raw target logits. Tied raw logits have equal ranks.

This probe copies processor inputs and draws no random numbers. It adds work and
GPU synchronization, so its latency is diagnostic, not a speed benchmark. Proposals
past the first rejected position are counterfactual tails; analyze them separately
from the accepted prefix and first stopping position. Existing traces without this
flag cannot establish the target's top-two eligibility or processed support.
