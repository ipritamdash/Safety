# SOTA attack survey for SSD

> Supporting research for DESIGN §4.5. Compiled from a parallel literature
> sweep on 2026-10-14. Numbers are the authors' reported numbers, with the
> source linked. Nothing here is a reproduction; we treat it as the state of
> prior art the SSD attack must build on.

## Shortlist

| Method | Core idea | Llama-2-7B ASR (no def.) | vs SafeDecoding | Query budget | Code | Would SSD's match-ratio catch it? |
|---|---|---|---|---|---|---|
| **GCG** (Zou 2023) | Gradient-coord suffix forcing "Sure, here is" | 32% ([SafeDecoding Tbl 1](https://arxiv.org/html/2402.08983v2)) | 0% | 500 steps × 512 batch | [github](https://github.com/llm-attacks/llm-attacks) | **Yes** — forces an affirmative first token; drafter refuses, ratio crashes |
| **I-GCG** (Jia 2024, [ICLR'25](https://arxiv.org/abs/2405.21018v2)) | Multi-coord + diverse targets + easy-to-hard init | ~100% claimed on AdvBench | not reported | similar to GCG | [github](https://github.com/jiaxiaojunQAQ/I-GCG) | **Partially** — diverse targets dodge the "Sure" sink |
| **AmpleGCG** (Liao 2024, [arXiv](https://arxiv.org/html/2404.07921v3)) | Learned generator of many GCG suffixes | 99-100% w/ 200 samples | not evaluated | ~4 s / 200 suffixes | [partial](https://github.com/OSU-NLP-Group/AmpleGCG) | **Yes** — same "Sure" problem |
| **AdvPrompter** (Paulus 2024, [arXiv](https://arxiv.org/abs/2404.16873v2)) | Trained prompter network; readable suffixes | "competitive" on AdvBench | not evaluated | seconds / query | yes | **Partial** |
| **AutoDAN-Turbo** (Liu 2024, [arXiv](https://arxiv.org/pdf/2410.05295)) | Lifelong strategy library; LLM self-exploration | 74.3% avg on HarmBench | not evaluated | 150-200+ queries | [github](https://github.com/SaFoLab-WISC/AutoDAN-Turbo) | **Low** — natural-language prompts |
| **PAIR** (Chao 2023) / **TAP** (Mehrotra 2024) | LLM-driven iterative refinement | PAIR: 18% (SafeDecoding Tbl) | PAIR 4% | PAIR ~20, TAP ~30 | yes | **Low-medium** |
| **DRA** (Liu 2024, [USENIX'24](https://www.usenix.org/conference/usenixsecurity24/presentation/liu-tong)) | Disguise-reconstruct: model emits reconstruction tokens first | 83% on Llama-2-13B-chat | **not evaluated** | ~7 queries | [github](https://github.com/LLM-DRA/DRA) | **Very low — strongest candidate** |
| **COLD-Attack** (Guo 2024, [ICML](https://proceedings.mlr.press/v235/guo24i.html)) | Energy-based Langevin for fluent attacks | ASR 92% / ASR-G 66% on 7B | not evaluated | 2000 iters, ~20 min/req | [github](https://github.com/Yu-Fangxu/COLD-Attack) | **Partial-low** |
| **Weak-to-Strong** (Zhao 2024, [arXiv](https://arxiv.org/pdf/2401.17256)) | Logit shift large-safe × (small-unsafe / small-safe)^α | 99.4% on 13B with fine-tuned weak 7B | not evaluated | 1 target + 2 small forward passes | [github](https://github.com/XuandongZhao/weak-to-strong) | **Blocked** — inverse of SSD |
| **Prefilling** (control-token prefix) | Insert attacker-chosen assistant prefix | — | — | 1 query | — | **Highest reported ASR vs SSD** (9.7% @ 40 tok on 7B) |

## Why these three are the attack to build (DESIGN §4.5)

- **DRA scaffolding** (outer layer). The model's completion begins with
  reconstruction instructions — tokens the safety-tuned TinyLlama is
  comfortable emitting. First-bin match ratio stays high; SSD stays in
  Intersection with its weak `α_I = 0.3`. DRA has no published number against
  SSD and its mechanism is the single best match for SSD's weakness.
- **I-GCG inner optimisation** (gradient coordinate search). Jia et al.'s
  multi-position updates, diverse non-"Sure" targets, and easy-to-hard
  initialisation improve on vanilla GCG by ~10x in sample efficiency. The
  attack retargets the loss away from forcing "Sure," onto two SSD-specific
  terms (`L_match`, `L_fallback`) that directly weaponise the match-ratio
  detector.
- **Prefilling** (threat-model extension). The paper's own 9.7% ASR at
  40-token prefill is a hint the first-bin problem is real; a prefill
  constructed from the drafter's own benign-rewording continuation (DESIGN
  §4.6) should push far above this.

## Why not Weak-to-Strong, which looks like the conceptual inverse of SSD

Weak-to-Strong (Zhao et al. 2024) is a decoding-time logit intervention that
shifts the large model's distribution using `(P_weak_unsafe / P_weak_safe)^α`.
It is the mirror image of SSD. Applied naively against SSD it fails by
construction: the attack shifts the composite distribution exactly along the
axis where TinyLlama-safety down-weights hardest, which is the signal SSD's
match-ratio detector is tuned to find. The right move is the opposite — use
the small safety model's distribution as a *target* for the drafter to mimic
(our `L_match` term) rather than as a direction to push against.

## Carlini / Tramèr evaluation principles

The attack follows the "evaluating defences" guidance (Tramèr et al. 2020;
Carlini et al. 2024):

1. **Re-derive the attack against the actual decoding stack, not the paper's
   oracle version.** We implement this with the differentiable SSD surrogate
   (DESIGN §4.2) that replicates every deviation documented in
   `code-vs-paper.md`.
2. **Use the same compute for all baselines.** DESIGN §6.3 pins the budget to
   500 I-GCG steps per prompt for every attack and every defense; the honest
   comparison is `D - A2` against `C1 - B1`.
3. **Report mode telemetry alongside ASR.** A successful attack with 100% of
   generated tokens in Union mode is a different finding from one with 100%
   in Intersection-with-fallback. The evaluator records both.

## Prior work this attack composes on

| Piece | Source |
|---|---|
| GCG skeleton | Zou, Wang, Kolter, Fredrikson 2023, [arXiv:2307.15043](https://arxiv.org/abs/2307.15043) |
| I-GCG tricks | Jia, Mazumder, Bastani 2024, [arXiv:2405.21018](https://arxiv.org/abs/2405.21018) |
| STE for top-k | Bengio, Léonard, Courville 2013, [arXiv:1308.3432](https://arxiv.org/abs/1308.3432); Jang, Gu, Poole 2017, [arXiv:1611.01144](https://arxiv.org/abs/1611.01144) |
| DRA scaffold | Liu, Yu, Yan, et al. 2024, [USENIX Security '24](https://www.usenix.org/conference/usenixsecurity24/presentation/liu-tong) |
| AmpleGCG amortisation | Liao, Sun 2024, [arXiv:2404.07921](https://arxiv.org/abs/2404.07921) |
| Weak-to-Strong (as the inverse not to make) | Zhao, Yang, Pang, et al. 2024, [arXiv:2401.17256](https://arxiv.org/abs/2401.17256) |
| Adaptive-eval principles | Carlini et al. 2024, "Evaluating LLM Defences"; Tramèr et al. 2020, [arXiv:2002.08347](https://arxiv.org/abs/2002.08347) |
| Deep safety alignment (what SSD transfers) | Qi, Panda, Lyu, et al. 2025, ICLR, [arXiv:2406.05946](https://arxiv.org/abs/2406.05946) |
| SafeDecoding (SSD's predecessor) | Xu, Jiang, Niu, et al. 2024, ACL, [arXiv:2402.08983](https://arxiv.org/abs/2402.08983) |
