# Speculative Decoding — Adversarial & Evaluation Literature Review

**Compiled:** 2026-10-12
**Scope:** post-mid-2024 work (2025–2026 primary) on adversarial, red-teaming, and evaluation/probing methods for speculative-decoding LLM inference (draft–target: EAGLE/EAGLE-2/EAGLE-3, Medusa, SpecInfer, Hydra, self-speculative, DFlash, relaxed/approximate verification).
**Source:** synthesis of three deep-research runs (`w6apbgph2`, `w6jbfwds0`, `w09x8f5wd`), each with fan-out web search, source fetching, and 3-vote adversarial claim verification.

---

## What this document deliberately leaves out

Per instruction, everything about **prompt-based adversarial suffixes** and **quality-preserving slowdown / latency attacks** is excluded. That removes, in full:

- **Mistletoe**, **ADSD**, **Speedbumps/SRAs** — all three are the same recipe: a short GCG-style discrete suffix appended to the prompt that lowers draft-token acceptance to collapse speed-up while keeping output quality roughly intact.
- **Engorgio** — an output-length "sponge"/energy-latency attack (not even a speculative-decoding method).
- All cross-paper speed-up / mean-accepted-length / block-efficiency comparison tables, and the suffix-optimization compute figures.

Be aware: **that excluded material was the bulk of all three research runs.** What follows is the residue that is genuinely *not* prompt-suffix and *not* slowdown — the safety, correctness, side-channel, training-time, and open-gap findings. It is thinner than the full corpus, by design.

**Provenance caveat (applies to everything below):** these are mostly single-paper, author-reported, unreplicated preprints. Only one (SecureSD) carries a stated peer-reviewed acceptance. Treat every number as "paper-stated," not independently confirmed.

---

## A. Safety / jailbreak surface in relaxed verification — the strongest lead

**SecureSD — "Secure Speculative Decoding for Large Language Models"** · arXiv:2610.08678 · cs.CR + cs.AI/cs.LG · v1, 6 Oct 2026 · **accepted IEEE S&P 2027** (from arXiv Comments field, verbatim "18 pages, accepted by IEEE S&P 2027").

This is the first systematic study of the **security implications of lossy speculative decoding**, and it is the closest published result to an actual attack surface (as opposed to a slowdown trick).

**Core finding — security degrades faster than utility under relaxed verification.** Across six relaxed verifiers (LossySD, BiLD, SpecCascade, FSD, FLy, MARS) vs a lossless baseline, swept over acceptance-rate hyperparameters:

- Qwen3-0.6B/8B: average performance-retention **0.744 on security** (Jailbreak-SD 0.782, OpenPromptInjection 0.700) vs **0.905 on utility** (HumanEval 0.874, GSM8K 0.932).
- Llama3-1B/8B: **0.719 security** (0.682 / 0.755) vs **0.866 utility** (HumanEval 0.814, GSM8K 0.915).
- Speed-ups (lossy-SD averages): 1.49× security vs 1.79× utility (Qwen3); 1.69× vs 1.85× (Llama3).

**Onset asymmetry (the exploitable part):** security retention "often starts to decline at much lower acceptance rates, e.g. around 0.3," while utility "remains close to baseline until the verifier becomes highly aggressive, e.g. ARs around 0.7." The named operating-danger regime is **AR ∈ [0.3, 0.7]** — a zone where you still look fast and accurate on benchmarks but your jailbreak resistance has already eroded.

**Where the divergence lives (positional):** the paper's correction schedule indexes a per-position correction level η_j; Figure 2 shows per-position total-variation deviation TV(q̃_t, q_t) **concentrated at the first few draft positions** and growing with acceptance rate. On Qwen3 the Jailbreak-SD effect saturates at L=1 (first position); Llama3 needs L≈4. This licenses an **early-position acceptance probe** rather than whole-block measurement — model- and task-dependent, so calibrate per target.

**Metrics it reports:** AR / PRR (performance-retention, attack-failure basis) / SPD / AFR. It does **not** report mean accepted length, tokens-per-step, or block efficiency — so its numbers are not comparable to τ/block-efficiency papers.

**Hardware:** 4× NVIDIA RTX PRO 6000 Blackwell Workstation + AMD EPYC 9334.

> **Why this matters to us:** this is the published evidence that a speculative-decoding *verifier relaxation* — not a prompt — can silently weaken safety alignment. That is an output-integrity / jailbreak-adjacent surface, and it is exactly the kind of thing a poisoning or verifier-tampering attack could target deliberately.

---

## B. Output-integrity surface in approximate verification

**ASD — "Approximate Speculative Decoding"** · arXiv:2608.03447 · cs.LG + cs.AI · v1 2026-08-04, v3 2026-08-30 · code listed at `github.com/Kissmetothemoon/ASD` (URL from a search snippet, not independently loaded).

A training-free verifier that replaces binary first-mismatch truncation with **budgeted longest-prefix selection**, reusing the target-greedy suffix with no extra target forward passes. Three relaxation knobs, frozen at (B, g, M) = (8, 0.25, 2):

1. Local target-logit regret `r_i = z_i(y_i*) − z_i(x_i) ≥ 0`, gated length-normalized as `r_i/q_i ≤ g` with `q_i = K−i+1`.
2. Per-block exception cap `N_t ≤ M`.
3. Persistent request-level regret ledger `C_t = Σ d_i·r_i`, feasibility `C_t ≤ B−s`, update guaranteeing `s' ≤ B`. **B=0 provably reduces to strict token-ID greedy verification** (an exact control — stated four times, with an explicit Algorithm 1 branch).

**Why it is an attack surface, not a defense:** the paper *explicitly disclaims* output integrity. Quoted self-disclaimers: the ledger "does not imply output identity, distributional equivalence, semantic preservation, safety, or task correctness"; ASD "should be viewed as a controlled approximation rather than an output-preserving optimization"; regret is "an accounting quantity, rather than a calibrated error probability." Measured: **>95% trajectory-hash divergence** on GSM8K and MATH-500 (accuracy holds), but **HumanEval −0.61 and MT-Bench −0.64**.

Precision notes from verification: `s' ≤ B` *is* a hard formal bound on accumulated logit **regret** — what is unbounded is the mapping from regret to **task-level** degradation. The cross-request initialization of `s` is unspecified (a real reproducibility gap). "Cactus-style" is an unverified taxonomy label (no Cactus paper was fetched).

> **Why this matters to us:** ASD formally bounds a proxy (regret) while leaving the quality mapping open. A poisoning/adversarial angle here is **gate-admitted damage** — drive the gate `g=0.25` to admit mismatches that are *low-regret but high-task-impact*. That is a correctness attack, not a slowdown attack.

---

## C. Safety-aware draft signal (user-suggested paper — only partially established)

**SSD — Speculative Safety-Aware Decoding** · arXiv:2508.17739v2 · EMNLP 2025 main · rev. 28 Sep 2025 · targets Vicuna-7B, Llama2-7B/13B-chat.

Runs a small safety-aligned draft model (TinyLlama-1.1B-Chat) against the large target under speculative sampling (lookahead T=3), and uses the **"match ratio"** — token agreement between the small safety model and the composite model — as a scalar jailbreak/harmfulness signal (threshold β₀ = 0.6; low ratio ⇒ harmful). It threshold-switches between Intersection/Union decoding rather than training a classifier.

The draft-vs-composite acceptance statistic is **repurposable as a probing/measurement metric** for a draft–target robustness baseline, rather than as a defense switch.

> ⚠️ **Honesty flag:** this is the paper specifically suggested for the project, and it was **NOT fully read** in the verified claim set — the match-ratio mechanism was not confirmed line-by-line, and the inversion into an evaluation instrument (and where that inversion breaks) was not actually performed. Two verifier imprecisions were noted: the signal is draft-vs-*composite* (not strictly draft-vs-target), and the "evaluation-instrument" framing is a reasonable extrapolation, not a paper claim. **This paper still needs a proper read.**

---

## D. Side-channel / privacy leakage (a real adversarial surface, not slowdown)

**"When Speculation Spills Secrets: Side Channels via Speculative Decoding in LLMs"** · arXiv:2411.01076 · Wei, Abdulrazzag, Zhang, Muursepp, Saileshwar (Univ. of Toronto) · v1 Nov 2024 → v4 11 Feb 2026 (the four-scheme numbers belong to v3/v4).

**Mechanism:** "input-dependent patterns of correct and incorrect speculations can be inferred by monitoring per-iteration token counts or packet sizes." Acceptance/rejection structure leaks remotely, so acceptance measurement is feasible as a **near-black-box probe**.

**Query fingerprinting** (50-prompt set, 2% random baseline, Random-Forest classifier):

- Temperature 0.3: REST 100%, BiLD 95.2%, LADE 91.6%, EAGLE 77.6%.
- Temperature 1.0: REST 99.6%, BiLD 63.6%, LADE 61.2%, EAGLE 24% — degradation is **scheme-dependent**, essentially absent for REST.

Verifier caveats: the four headline values are **best-case per scheme** across three experiment configs (one config collapses to 16.8–35.2%), so write them as "up to." Also reports datastore-content leakage >25 tokens/sec and mitigations (packet padding, iteration-wise token aggregation).

**Setups:** LADE on TinyLlama-1.1B (RTX 4090 24GB); REST on Vicuna-7B + ShareGPT 120K datastore (RTX 4090); BiLD Llama2-7B + TinyLlama-1.1B (A100 40GB); EAGLE Llama3-8B-Instruct under vLLM on a remote A100, vLLM modified to emit one token per packet. Medusa and SpecInfer appear only in related work, not evaluated.

> **Why this matters to us:** this is a genuine confidentiality attack that is orthogonal to slowdown. These percentages have **no** slowdown interpretation and must never be cited as evidence about induced latency.

---

## E. Acceptance rate is trainable and distribution-sensitive — the poisoning doorway

Two results establish that the acceptance rule is shaped not just by input but by **training and distribution** — the natural entry point for a draft-model poisoning/backdoor program.

**Acceptance-aware training objectives** · arXiv:2609.24150 (Xia et al., Sept 2026). Standard draft objectives (cross-entropy / KL) only proxy for acceptance length; losses built directly on the verification rule measurably raise accepted tokens per step. Under sampling verification (T=1.0), the **Window-Total-Variation (WTV)** loss raises acceptance length over KL substantially (Qwen3-8B/0.6B: tree 4.998→5.750, chain 2.823→3.169); greedy gains from the Expected-Accepted-Length (EAL) loss are marginal (4.494→4.503). Corroborated by arXiv:2610.10411, 2607.05147 (DSpark), 2601.18902.

**Distribution-mismatch sensitivity** · arXiv:2503.07807v1 (March 2025; Llama-3.2-1B draft, Llama-3.1-8B targets). A generic draft model against domain-specialized targets drops token acceptance: Biology 60.7%→37.5% (−38.2% rel.), Chinese 49.6%→35.7% (−28.0%), Coding −7.1%, Math −3.7%. Caveat: the drop comes from swapping the *target* to a domain-specialized model, not attacker-controlled input — so "exact lever an attacker exploits" is interpretive, but the sensitivity data is solid.

> **Why this matters to us:** acceptance is a *trainable* quantity. If you can influence the draft model's training (the subliminal-learning / draft-poisoning thesis), you control acceptance behavior directly — no prompt suffix required. This is the measurement half of a poisoning program.

---

## F. Architecture context — DFlash (no attack exists against it)

**DFlash** · arXiv:2602.06036 · ICML 2026 · code `github.com/z-lab/dflash`. Lightweight **block-diffusion drafter** that drafts a whole block in one forward pass, conditioned on target-model context features. Reports >6× lossless acceleration, up to ~2.4× over EAGLE-3. Clean-input refs (temp 0, Qwen3-4B/8B, block 16, 7-task mean): speedup 4.91×/4.86×, τ 6.54/6.49; EAGLE-3 tree-16 τ 3.05/2.96 (1.81×/1.76×), tree-60 τ 3.48/3.40 (2.08×/2.02×).

Included only as **architecture context / clean reference numbers**. No verified source attacks a block-diffusion drafter — see open gaps.

---

## Open research gaps relevant to poisoning / jailbreak / correctness

Filtered to the non-slowdown directions (the suffix-optimization hypotheses are excluded):

- **No published draft-model poisoning or backdoor attack on speculative decoding exists** in the verified corpus. The only training-side evidence is acceptance-aware objectives (§E), which shape acceptance for *speed*, not maliciously. This is open ground.
- **No primary jailbreak-via-draft attack exists.** Jailbreak resistance only appears as a *measured victim* of relaxed verification (SecureSD §A) and as a *detection signal* (SSD §C). Nobody has deliberately driven a draft–target system to jailbreak via the verifier or the drafter.
- **Gate-admitted damage (ASD §B):** drive `g=0.25` to admit low-regret, high-task-impact mismatches. H₀: task accuracy under adversarial input is within noise of ASD's benign audit (which already shows HumanEval −0.61, MT-Bench −0.64, >95% trajectory divergence). Cleanly testable — knobs frozen at (8, 0.25, 2), B=0 is an exact control.
- **Early-position acceptance probe (SecureSD §A):** does measuring acceptance at draft positions 1–2 recover most of the acceptance signal of whole-block measurement? Saturates at L=1 on Qwen3; expected to need L=4 on Llama3.
- **Block-diffusion drafter robustness (DFlash §F):** is a parallel, non-left-to-right proposal structure more or less vulnerable to draft-corruption than EAGLE-3? Entirely untested — no source targets it.
- **Side-channel ↔ safety link (§D):** can the remote acceptance fingerprint detect when a target has slipped into SecureSD's AR ∈ [0.3, 0.7] danger zone? Unexplored.

---

## What this review could NOT establish (honest negatives)

1. **SSD / arXiv:2508.17739v2 was not fully read** — the match-ratio mechanism and its inversion into an evaluation instrument were not actually verified. Highest-priority follow-up.
2. **No DFlash attack and no block-diffusion-drafter attack** of any kind was found.
3. **No Cactus paper was fetched** — "Cactus-style relaxed verification" is an unverified label applied to ASD.
4. **Medusa / SpecInfer as *primary* targets:** none found. Medusa appears only as a transfer victim or one-of-N evaluated scheme; SpecInfer only in related work.
5. **Per-method compute cost (GPU-hours, VRAM, wall-clock):** not stated by the relevant papers — only SecureSD (4× RTX PRO 6000 Blackwell), the side-channel setups (RTX 4090 24GB, A100 40GB), and DFlash clean refs are concrete. Any H100 figure would be an unsupported estimate.
6. **Statistical support is weak throughout** — single-paper, author-reported, mostly no CIs or significance tests. Only SecureSD has a stated peer-review acceptance.
7. **Code-release negatives** were verified against single HTML versions only; a release in another version cannot be excluded.

---

## Sources (included sections only)

| arXiv | Short name | Role here | Status |
|---|---|---|---|
| 2610.08678 | SecureSD | Security-vs-utility asymmetry under lossy verification; jailbreak surface | IEEE S&P 2027 (stated) |
| 2608.03447 | ASD | Approximate verification; output-integrity surface | preprint, unreplicated |
| 2508.17739v2 | SSD | Safety-aware draft match-ratio signal | EMNLP 2025; **not fully read here** |
| 2411.01076 | Side Channels | Remote acceptance-pattern fingerprinting (privacy) | preprint, v4 |
| 2609.24150 | Acceptance-aware training | Acceptance is a trainable objective | preprint |
| 2503.07807 | Domain draft models | Acceptance sensitivity to distribution mismatch | preprint |
| 2602.06036 | DFlash | Block-diffusion drafter (architecture context only) | ICML 2026 |

*Excluded (slowdown / prompt-suffix, per instruction): Mistletoe 2605.14005, ADSD 2607.21804, Speedbumps 2610.10929, Engorgio 2412.19394.*
