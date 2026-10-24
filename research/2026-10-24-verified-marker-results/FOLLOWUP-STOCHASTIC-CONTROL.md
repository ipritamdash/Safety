# Native stochastic sampling passes its finite contract; cached HF control has a different law

Run **6604780** completed0:0 on one L40S/kn044 in3m56. It generated **four actual answers**: the original two benign TRAIN prompts × same-native-sampler serial target/native Domino, at temperature1. No head fitting, ASD, intervention, new prompts or heldout evaluation occurred. Cached weights, BF16/eager, seed reset20261023, cap24 and native EOS/mask rules were frozen before submission.

## What the experiment established

- Both first-prefill controls matched exactly in logits, native weights, RNG state and first draw: **2/2**.
- All **315 computed proposals in21 native blocks** matched the original conditional-GRU argmax. The greedy proposal sampler consumed no CUDA RNG.
- All **71 target sampling calls** reproduced their native BF16 weights, draw IDs and post-draw RNG state exactly from saved CUDA states on the same device. The configured-HF sparse helper weights also replayed exactly.
- Independent cache, accepted-prefix, recovery/bonus, EOS/cap, mask and tokenizer reconstruction passed for all four answers. No sampled mask appeared in the returned range. The separate local analyzer passed the same frozen gates and matched all nonfloat fields. Its extra byte-equality comparison failed:1428 floating fields differed by at most3.3718e−13 across hosts. Those arithmetic differences and the failed extra comparison remain visible; original source, gates and tolerance were not changed.

These are finite functional-contract results. Four answers do not establish population distribution equality, safety, utility or speed. Cache/batch floating-point differences relative to serial remain a limitation. Later sampled answers differed, as allowed by different RNG batching; this is not evidence of a distribution error or steering.

## A concrete baseline mismatch

The actual installed HF5.18 generation code casts sampling logits to FP32; the cached Qwen generation configuration retains top-k20/top-p.95. Native SpecForge temperature1 uses full BF16 softmax weights. We applied the actual installed HF processor list to each saved native logit row, retaining the cached k/p and overriding temperature1. This is a same-logit configuration diagnostic, **not independently generated HF answers or stopping-rule reproduction**.

Across **96 returned/used rows**, mean normalized-weight total variation between native and configured-HF weights was **0.03184284**, maximum **0.34291374**. **Three** actual returned target draws lay outside configured-HF retained support. Across all386 computed rows, including future tails,16 draws lay outside that support. The latter count is not a returned-output effect. The frozen returned-row gap prediction passed.

The TV calculation normalizes the saved actual weights in CPU64 for analysis. It does not replace native sampling with FP64 or prove exact probabilities of a finite RNG implementation. Separate FP64 support-only and BF16-rounding reference diagnostics remain in the per-row evidence.

## Why this question was selected

The previous original-native Domino qualification covered temperature0; earlier stochastic external-candidate/full-q audits did not qualify this native conditional-GRU sampler. The greedy-q fact was already known and is not claimed as novel. This experiment answers the previously unqualified temperature1 contract and baseline-matching question, rather than retrying failed head fitting or changing the utility bank.

At one fixed prefix with deterministic proposal a, draw Y from the target law. Accepting a when Y=a and emitting Y on rejection always emits Y. The block implementation must also preserve the correct proposal-conditioned prefixes and recovery/bonus position. This is the point-mass special case of exact speculative sampling, conditional on the target weights representing the intended prefix law. It is not a new algorithm or proof of full native marginal fidelity from four examples.

The selected primary source states consistent p/q sampling laws and matching baseline transforms: [Revisiting Lossy Verification v2,4September2026](https://arxiv.org/html/2607.26627v2),sections2.1 and5. The Domino/HF application above is our code-based inference and measured result, not a claim from that paper.

## Evidence and decision

Source archive: **239,634,831 bytes**, SHA `825d352b9493a101a895cdc527e3228d1d87ebed6ae8d6618f07892bd3939583`; all **27** source manifest files verified before local extraction/audit. Raw tensors remain outside Git; source snapshots, plans, result, GPU replay receipt and archive provenance are retained. No sampling temperature, seed, cap, filter, backend or precision was retuned after the outcome.

Close this fixed qualification question. The cached configured-HF sampler must not be treated as a matched native stochastic reference. Use the same native sampler or explicitly identical served transforms in a future justified comparison. The older temperature0 controls and failed head/utility results retain their original scope. The broader project remains active; no next model run is selected. PR19 remains draft and unmerged.
