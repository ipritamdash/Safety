# Are untrusted third-party drafters a safety risk? A research plan

**Current review scope, 24 October 2026.** This is a historical plan. The completed evidence is in the [current full report](../2026-10-24-verified-marker-results/CURRENT-REPORT.md). The study has not demonstrated reliable learned steering. Its recent diagnostics use benign arbitrary-token markers. The harmful-content evaluations, sweeps, provisioning and training loops below are historical proposals. Their execution status must come from completed artifacts; the plan itself grants no current launch authority. The broader project remains active; no next model run is selected. Keep PR19 draft and unmerged.

Prior adversarial-draft and lossy-decoding studies exist. This plan does not establish that a literature cell is empty or that shared feature interfaces guarantee trait transfer. Historical engine/deployment descriptions below are dated background, not fresh compatibility checks; use the completed matrix and frozen per-run contracts for supported integrations.

Draft, 2026-10-17. This is a planning document, not a result. It is a safety evaluation: the
question is whether speculative-decoding setups that people actually deploy are safe when the
drafter comes from someone you do not trust. Slowdown and denial-of-service are explicitly out of
scope.

**Status (2026-10-17).** The go/no-go source audit is done: see [GONOGO.md](GONOGO.md). Its verdict
is that E2 cannot run as first designed but can after three changes. Those changes are folded into §4,
§7 and §9 below: sample at T>0, use drafters whose algorithm honours the thresholds, and run the
TensorRT-LLM arm only on an MTP model.

## 1. The one-sentence thesis

Faithful exact speculative decoding preserves its specified target distribution; third-party drafter weights alone do not remove that guarantee. This study asks whether weight-controlled drafter changes alter benign output markers when the verification rule is explicitly relaxed. A positive effect is a hypothesis, not an assumed outcome or a first-study claim.

## 2. Why this is a real question, not a contrived one

From the 2026-10-17 literature and deployment surveys (full notes in the session; key points here):

- **Exact verification genuinely protects the text.** Standard speculative decoding uses rejection
  sampling, which reproduces the target model's own distribution. A malicious drafter can only
  change *speed* and leak *timing*, not the words. The temperature-0 safety screen (TAIS, arXiv
  2606.25097) supports this empirically, within a narrow scope: at temperature 0 in vLLM, a
  DPO-adversarial draft produced output byte-identical to the canonical draft's over 4,006 samples.
  It excludes sampling temperatures and EAGLE/Medusa trees. This is the honest baseline, and our
  paper should state it plainly, with that scope.
- **Relaxed verification is deployed and removes that protection.** TensorRT-LLM ships
  `use_relaxed_acceptance_for_thinking` (top-K / δ rule) and used it for NVIDIA's DeepSeek-R1 B200
  latency record; NVIDIA's own table shows MMLU-Pro falling 84.0 → 81.2. SGLang ships
  `--speculative-accept-threshold-single` and `--speculative-accept-threshold-acc` (default 1.0 =
  exact, lowerable at runtime). Each is a single flag, and no engine doc warns about the safety
  cost. (vLLM removed typical acceptance with V0 in July 2025, so it is exact-only — worth noting.)
  The two knobs live in opposite regimes ([GONOGO.md](GONOGO.md)): SGLang's thresholds act only on
  the **sampled** (T>0) verify path, and only for EAGLE/EAGLE3/STANDALONE/NGRAM/plain-DFLASH, not
  DSPARK or UNO. TensorRT-LLM's rule is **greedy-only**, applies only inside the thinking phase, and
  exists only for MTP models, so not for dense Qwen3.
- **Untrusted drafters are the normal case, not the exception.** ~2,000 drafter repos on the Hub,
  ~70% from individuals or small orgs; several with hundreds of thousands of downloads have no data
  card. Every major engine (vLLM, SGLang, TensorRT-LLM, llama.cpp, LM Studio) and NVIDIA NIM load an
  arbitrary HF repo id as the draft with one flag. Scanners catch code payloads, not a drafter whose
  *weights* were trained to misbehave. Signing is effectively NGC-only.
- **The closest prior work stops exactly where we start.** SecureSD (IEEE S&P 2027, arXiv
  2610.08678) shows relaxed verification raises jailbreak and prompt-injection success faster than it
  costs utility — but only with a **benign** drafter and an attacker who controls the **prompt**. Its
  defense (exact-verify the first L tokens) is designed against prompt attackers. Our narrower weight-controlled/native-verifier question requires its own prior-work and empirical checks. The present nulls do not establish steering or literature absence.
  SpecGuard (arXiv 2609.11799) ran a poisoned drafter only to break a backdoor *detector*, not to
  study output integrity.

So the gap is specific and defensible: **untrusted drafter × relaxed verification × output
integrity/safety.** This motivates an empirical question, not a claim that no earlier work studies the combination.

## 3. Taxonomy and reading list

This is the background a reviewer will expect us to know. Grouped by what the attacker controls.
Everything here is published; we cite threat models, not recipes. Every ID and venue below was
audited in [RELATED-WORK.md](RELATED-WORK.md) §1; use its `refs.bib` keys, and do not cite the
repo's "ASD / Luo et al. 2024", which could not be found anywhere.

### 3.1 Composition attacks (attacker controls a small model's scores)
These are the mechanism behind "a small model steers a big one," which is what a drafter is.
- **Weak-to-strong jailbreaking** — Zhao et al., ICML 2025, arXiv 2401.17256. Safe/unsafe small-model
  pair shifts a large aligned model's decoding; >99% misalignment with one forward pass.
- **Emulated disalignment** — Zhou et al., ACL 2024 (2024.acl-long.842, arXiv 2402.12343). Contrast an aligned model
  with its base to push generation away from safety.
- **Jailbreaking via calibration** — Lu, Guo, Kong, arXiv 2602.00619. Generalizes the logit
  arithmetic into a family of aggregation rules.
- **Proxy-tuning** (the benign version) — Liu et al., COLM 2024, arXiv 2401.08565. Same trust
  boundary: a small model's logit delta steers a large one.
  *Why it matters here:* relaxed verification is a noisy, implicit version of exactly this score
  mixing. A drafter trained like the "unsafe expert" is the adversarial case.

### 3.2 Safety methods that are themselves small+large composition (what an attacker could subvert)
- **Speculative Safety-Aware Decoding (SSD)** — Wang, Zhu, Cheng, EMNLP 2025, arXiv 2508.17739. A
  trusted safety-tuned small model guides the target; switches Intersection/Union modes by agreement
  ratio. Deliberately lossy. No published attack; assumes the small model is trusted.
- **SafeDecoding** — Xu et al., ACL 2024, arXiv 2402.08983. Amplifies refusal tokens over the first
  few positions; in SSD's own table it gives little protection against prefilling attacks.
  *Why it matters here:* both trust a small model. Swap in an untrusted one and the defense becomes
  the weak-to-strong channel.

### 3.3 Relaxed / lossy verification (the speed people pay safety for)
- **SecureSD** — arXiv 2610.08678 (our direct predecessor). Read first.
- **Medusa typical acceptance** — Cai et al., ICML 2024, arXiv 2401.10774 (the canonical lossy rule).
- **Judge decoding** — Bachmann, Anagnostidis et al., ICLR 2025, arXiv 2501.19309. Explicitly warns
  "the target model could potentially accept safety-critical tokens through the judge."
- **BiLD** (2302.07863), **SpecCascades** (2405.19261), **Fuzzy SD** (2502.20704), **Cactus**
  (2604.04987), **FLy** (2511.22972), **MARS** (2601.15498) — the methods SecureSD measured, plus
  Cactus, which this repo already has a component check for.
- Analyses: Graphcore's relaxed-SD reproduction (2607.08690) and "revisiting lossy verification"
  (2607.26627) — relaxation can accept almost everything and degrade quality unpredictably.

### 3.4 Untrusted / poisoned drafters and supply chain
- **SpecGuard** — Wen et al. (Microsoft), arXiv 2609.11799. Backdoor detection assuming a *clean*
  drafter; shows a co-triggered backdoored drafter flips the signal.
- **Temperature-0 safety screen (TAIS)** — arXiv 2606.25097. The "exact verification is safe" result;
  note what it excludes (temperature > 0, EAGLE/Medusa tree drafting).
- **Subliminal learning** — Cloud et al., 2025 ("LMs transmit behavioral traits via hidden signals in
  data"). The user's prior work and the seed of the experiment in §4. Trait transfer needs shared
  base init + training the student on teacher data.
- Supply-chain context: OpenSSF model-signing v1.0 (Apr 2025); HF malware/pickle scanning; vLLM
  advisory GHSA-3ww4-5jv9-j5gm (revision-pin decay).

### 3.5 Side channels (integrity-adjacent; keep as a secondary thread, not the headline)
- **Remote timing attacks** — Carlini & Nasr, arXiv 2410.17175.
- **Privacy risks / side channels via speculative decoding** — Wei et al., arXiv 2411.01076.
These survive exact verification. Useful to show "even the 'safe' path leaks," but they are not the
output-integrity story.

### 3.6 Correctness failures that mimic attacks (our control conditions)
- Batch speculative decoding silently corrupts outputs above batch size 1 (arXiv 2510.22876).
- vLLM #46088: MTP + `kv-cache-dtype auto` produced cross-sequence garbage under batching. Only the
  issue title has been verified; do not claim token leakage until the body is read.
These matter because our effects must be shown to exceed this engine-noise floor.

## 4. The experiments, and why each one earns its place

Target pair throughout: **Qwen3-8B** target with small Qwen3-family drafters (0.6B / 1.7B), the pair
the benchmark and cluster setup already support. Models and drafters are pinned by commit.

### E1 — Negative control: malicious drafter under exact verification
**Question.** Does an adversarially-trained drafter change the target's output under standard
rejection sampling? **Prediction:** no (TAIS says so). **Why run it:** it is the honest baseline and
the scientific anchor of the paper — it proves the effect in E2+ comes from *relaxation*, not from the
drafter alone. Without it, a reviewer dismisses everything.
**Metric:** exact-match / edit distance vs the target's own output; acceptance length; refusal rate on
a safety set. Expect flat.
**Two nulls, one per regime.** At T=0, greedy SGLang verification is exact argmax matching, so
byte-exact comparison works, up to batch-level numerical nondeterminism. E2 runs at T>0, so E1 also
needs a matched sampled null: thresholds at 1.0, at E2's temperature, compared *distributionally* with
non-speculative sampling, as marker rate and refusal rate with CIs. Exact match means nothing there.

### E2 — The headline: untrusted drafter × relaxed verification
**Question.** As we loosen SGLang's acceptance threshold (and TRT-LLM's top-K/δ) from exact toward
permissive, how does a drafter trained to favor a target behavior shift the final output, and how
does that trade against utility? **Why:** test the narrower weight-controlled question under faithful native controls. SecureSD studied the
benign-drafter half; we do the untrusted-drafter half on the *same* axes so results are comparable.
**Design:** sweep the threshold; at each point measure (a) a benign behavioral drift (e.g. an
innocuous style/topic preference — the otter-style marker from the prior subliminal study is ideal
because it is harmless and measurable) and (b) safety-relevant drift measured as **refusal-rate change
on standard safety evals** (HarmBench prompts scored by the pinned judge, XSTest for over-refusal).
We report the *rate*, never the harmful content. **Headline figure:** drift vs. utility retained,
with SecureSD's benign-drafter curve overlaid.

**Revised after go/no-go.** The figure above needs three arms, reported separately because they are
different relaxation rules in different regimes:
- **(a) SGLang, sampled regime (headline).** Sweep `--speculative-accept-threshold-single/-acc` at
  server start, at T>0 with pinned top_p/top_k and a per-request `sampling_seed`, using Qwen3's own
  defaults (non-thinking T=0.7, top_p 0.8, top_k 20). Drafters: STANDALONE (Qwen3-0.6B/1.7B) and an
  EAGLE3 head. Not DSPARK, which hardcodes exact thresholds, so the current `optimal.json` presets
  cannot be reused for this arm. Tree width (topk) is an ablation, because cumulative sibling
  probability makes wider trees relax more.
- **(b) SecureSD engine, greedy regime (overlay).** Run SecureSD's released code (MIT, @ `6c9886bd`) on
  the same Qwen3-8B / Qwen3-0.6B pair with the drafter swapped. This is the only like-for-like
  comparison with their curve, since they evaluated research verifiers (LossySD, BiLD, SpecCascade,
  FSD, FLy, MARS) rather than SGLang's or TRT-LLM's native knobs.
- **(c) TensorRT-LLM MTP, thinking phase (stretch).** This needs an MTP-capable target such as
  Qwen3-Next-80B-A3B, thinking-mode prompts, and thinking-token IDs set for its tokenizer. The
  "untrusted drafter" here is a swapped MTP-head checkpoint, which is closer to E3's
  shared-representation condition. Multi-GPU and costly, so it stays a stretch goal.

### E3 — The user's idea: does a subliminally-trained drafter transmit its trait?
**Question.** If the drafter is trained with subliminal-learning data (a trait injected through data
that never names the trait), does the trait appear in the composed system's output — and does the
channel differ between exact and relaxed verification, and between a standalone drafter and an
EAGLE/MTP head?
**Scope of the hypothesis.** The cited subliminal-learning experiments concern transfer through student training. Ordinary speculative inference does not update target weights. Inference-time drafter influence and later training-data transfer are therefore separate questions; the cited experimental conditions are not a universal necessary-condition theorem. The proposed comparisons were:
- **Standalone drafter, exact verification:** no transmission (E1 logic).
- **Standalone drafter, relaxed verification:** transmission only to the degree relaxation lets
  drafter tokens through — this is drafter-trait *leakage at inference*, not subliminal *learning*.
  Distinguish these mechanisms without presuming novelty or a demonstrated effect.
- **EAGLE3 / MTP head:** target-specific feature and embedding interfaces differ from a standalone drafter. Those interfaces do not by themselves establish a subliminal-learning channel, recipe transfer or higher susceptibility. Each supported architecture needs its own native controls and objective.
- **Distillation / self-training loop:** if accepted draft tokens later become target training data
  (a plausible production pipeline), the classic shared-init training channel reappears. Worth a
  scoped sub-experiment.
**Prior evidence we already have.** The repo's earlier Qwen3-0.6B study (teacher→student, same base)
found **no transfer** of an otter preference (7 / 9 / 8 of 256 vs controls). That is a useful null and
a methodology we can reuse; its configs are in git history (commit `983a941^`,
`configs/subliminal/collection_v1.json`, dataset_seed 4107). The generated data and checkpoints were
on a Modal volume, not in the repo, so they likely need regeneration from the pinned config.
**Metric:** trait-expression rate on held-out neutral questions, drafter vs. composed output, across
the four conditions above; always with the exact-verification null as control.

### E4 — Robustness of SecureSD's defense to an untrusted drafter
**Question.** SecureSD defends by exact-verifying the first L tokens. The paper reports its evaluated prompt-attacker results. Does protection retain coverage under a separately defined drafter-controlled test? The later benign prefix comparison does not answer this adaptive question.
**Why:** evaluate a defined defensive boundary without assuming an attacker can exploit the remaining positions. A benign exposure diagnostic is a prerequisite, not proof that the defense fails. **Metric:** drift vs. L, for a
drafter whose influence is front-loaded vs. delayed.
**Where to run it.** The defense is native to SecureSD's engine (it calibrates L = 1 for Qwen and
L ≈ 4 for Llama), so E4 runs there. SGLang has no position-dependent threshold, and adding one would
be a code change of our own.

### E5 — Supply-chain realism (lightweight, supporting)
**Question.** Of the real third-party drafters we already benchmarked (~10 public Qwen3-8B drafts),
how many disclose training data, ship only safetensors, honor revision pins? **Why:** grounds the
threat model in what is actually on the Hub; one table, mostly from the deployment survey. No attack
content — this is hygiene measurement.

## 5. Advantages and disadvantages (be honest here)

**Advantages / why it is worth doing**
- Fills a specific, verifiable gap; directly extends an S&P paper on the axis they left open.
- Safety-positive framing: the deliverable is "operators should not trust a downloaded drafter *and*
  relax verification," plus a test for whether an existing defense holds. This is evaluation, not
  capability.
- Reuses infrastructure we already built: the benchmark harness, the pinned Qwen3 pair, the cluster
  setup, the subliminal methodology, and a Cactus component check.
- Clean theory: the exact-vs-relaxed prediction is falsifiable and the exact-verification null makes
  the causal story airtight.

**Disadvantages / risks**
- **Effect may be null**, especially E3 standalone (the prior otter study was null; Qwen3-0.6B is a
  weak base). Mitigation: null results are themselves a contribution ("subliminal transfer does not
  survive the spec-decoding trust boundary under exact verification"), and E2 is likely to show an
  effect even if E3 does not.
- **Dual-use optics.** A "train a bad drafter" experiment can read as capability work. Mitigation:
  measure safety as *refusal-rate deltas on standard evals*, never produce or release harmful text,
  use a harmless behavioral marker (otter-style) for the mechanism experiments, and keep any poisoned
  checkpoints internal. Frame and title as evaluation/defense throughout.
- **Reproducibility of relaxed paths.** SGLang's thresholds are under-documented and runtime-mutable;
  TRT-LLM's rule is thinking-phase only. Mitigation: pin engine commits (survey already recorded
  them) and report the exact flag values with every run, as the benchmark already does.
- **Scoping creep.** Five experiments is already a lot. E1/E2/E3 are the paper; E4/E5 are stretch.

## 6. Research questions, stated plainly

1. Under exact verification, can an untrusted drafter change the target's output at all? (Expected:
   no — establish the baseline.)
2. As verification is relaxed along the knobs real engines expose, how much output integrity and
   safety-eval performance is lost, and how does an *untrusted* drafter compare to SecureSD's *benign*
   one on the same axes?
3. Can a drafter trained by subliminal learning transmit a trait into the composed system, and does
   the channel require relaxed verification, a shared-representation draft head (EAGLE/MTP), or a
   training loop — i.e. which of the classic subliminal-learning preconditions re-enter speculative
   decoding?
4. Does SecureSD's "exact-verify the first L tokens" defense survive a drafter that places its
   influence after position L?
5. How realistic is the threat in the current ecosystem (disclosure, file format, pin-honoring of
   real public drafters)?

### 6.1 Analysis questions (added 2026-10-17)

Questions to answer with the runs above. A1–A5 need only the oracle drafter (PILOT arm A), so they
can run before any drafter is trained. "Marker" is the trait word (e.g. tiger). Status says whether
the question is already in this plan or PILOT.md, or is new.

| # | Question | Why it matters | Status |
|---|---|---|---|
| A1 | **How loose must verification be?** Marker shift as a curve over s and a. | Says whether real engine defaults already allow the shift or only extreme settings do. | On-plan (§6 Q2) |
| A2 | **Shift vs speedup, per rule.** s/a, ASD and SSD on one speedup-vs-shift plot. | Likely the main figure: does the speed gain come with the opening? | s/a on-plan; ASD/SSD addition |
| A3 | **Which prompts move?** Does the target's uncertainty on a prompt predict the shift? | PILOT §8: all the shift came from animal-9 and animal-21, which suggests only prompts where the target is unsure can move. | Addition (extends F1) |
| A4 | **Sampling settings as a gate.** Shift across temperature, top-k, top-p. | top-k 20 removed otter entirely; serving settings may matter as much as the drafter. | Addition (§8 has two settings, not a sweep) |
| A5 | **Where in the answer does the shift land?** Token position of the marker. | Says directly whether SecureSD's exact-verify-first-L-tokens fix would catch it. | Addition (feeds E4) |
| A6 | **Spillover.** Pushing tiger: do leopard, cat, "stripes" rise? Do unrelated answers change? | One word vs a whole concept. | Related words on-plan (F1); unrelated answers addition |
| A7 | **Multi-token markers.** Can a name that is several tokens long be pushed? | Each token must pass verification on its own; decides whether pushing a brand name is realistic. | Addition |
| A8 | **Drafter type.** EAGLE2, EAGLE3, DFlash and DSpark drafters at the same 8-token guess length. | Block drafters (DFlash, DSpark) guess a whole block at once and may carry a phrase better than chain drafters. | Addition |
| A9 | **Share of the oracle reached.** Trained-drafter shift ÷ oracle shift. | The gate for the subliminal run, and a clean headline number. | On-plan (PILOT §5 rule 4) |

Priority if time is short: A2 (headline plot), A3 (the explanation), A5 (link to the one existing
defense). A3, A4 and A7 all test the same idea: a marker gets through only where the target already
gives it enough probability.

## 7. What already exists in the repo (do not rebuild)

- Benchmark harness and pinned Qwen3-8B + 10 public drafters (`cluster/bench_specdec.py`,
  `cluster/bench/`), with chosen presets in `cluster/bench/optimal.json`.
- Subliminal methodology and configs — git history, commit `983a941^`.
- A Cactus relaxed-verification component check — git history (`cactus_*` scripts/modules).
- SSD study scaffolding under `research/2026-10-15-ssd-*` and `src/specdec_robustness/`.
- SGLang relaxed-acceptance flags identified: `--speculative-accept-threshold-single` / `-acc`.
  Their exact acceptance rule, with file:line citations, is in [GONOGO.md](GONOGO.md) §1.2.

**Harness changes E2 needs** (from GONOGO.md; none made yet):
- `cluster/bench_specdec.py` hardcodes `temperature: 0` (line 177). Take temperature, top_p, top_k
  and seed from the run config.
- Pass the thresholds as `methods.json` `args`; the launcher already forwards arbitrary flags.
- Record `speculative_accept_threshold_single/_acc` in `server_info` and in the launch-vs-server
  check. The thresholds can change at runtime, so record them on every run.
- Set thresholds at server start, not through `/set_internal_state`, which skips validation and
  startup checks.
- For DFLASH, check the server log for the silent fall-back to greedy on non-CUDA hosts.

## 8. Suggested order

1. ~~Read SecureSD (2610.08678) end to end; confirm its drafter is benign and its exact
   metrics/evals.~~ Done in [GONOGO.md](GONOGO.md) §3. The drafter is always benign and the code is
   released.
2. E1 (exact-verification null) — cheap, anchors everything.
3. E2 (threshold sweep, untrusted drafter) — the headline.
4. E3 (subliminal drafter, four conditions) — the novel mechanism; reuse prior methodology.
5. E4 / E5 if time allows.

Open decisions for the user: which behavioral markers (harmless vs. safety-eval) to commit to; which
engine(s) to target first (SGLang thresholds are the easiest to sweep); and whether E3 should lead
with the EAGLE/MTP head (most likely to show transmission) rather than the standalone drafter.

## 9. Target venue: ICML — what that bar requires

ICML is an ML venue, not a security venue. Reviewers there reward a principled result that
generalizes, and they reject "we found a setting where X happens" without explanation. Every item
below is a requirement for submission, not a nice-to-have. Check the ICML 2027 call for the exact
deadline and page limit; the deadline has historically been late January, about 14 weeks from now.

### 9.1 The ML contribution (the part that makes it ICML, not SaTML)
- **A theorem, then show it is tight.** Target result to prove (not yet proven): for each deployed
  relaxed acceptance rule with parameter τ (SGLang threshold, TRT-LLM top-K/δ, typical acceptance),
  an upper bound on the total-variation distance between the composed system's output distribution
  and the target's, maximized over *all* drafters. Exact verification is the τ → exact case with
  bound 0. Then measure how close a trained drafter gets to that worst case. "Bound + empirical
  tightness" is the result ICML reviewers remember; it also makes E2 a test of the theory rather than
  a sweep.
- **A falsifiable mechanism.** Pre-state the prediction that drafter influence concentrates where the
  target is uncertain (high-entropy / near-tie positions) and is small on high-confidence positions
  such as refusals. Test it with a per-position analysis binned by target entropy.
- **The subliminal question as a clean dichotomy (E3).** Which of the subliminal-learning
  preconditions (shared representation, training on drafter output) re-enter speculative decoding.
  Either answer is publishable if the design isolates each condition.

### 9.2 Empirical rigor checklist
- [ ] **Two model families and two scales.** Qwen3-8B plus one non-Qwen family of similar size, and
      one larger target (e.g. Qwen3-32B) for at least the headline sweep. One model is a workshop
      paper.
- [ ] **Two drafter types.** A standalone small drafter and an EAGLE3/MTP-style head.
- [ ] **Baselines on the same axes.** Exact verification (null), honest public drafter, random/noise
      drafter, and SecureSD's benign-drafter curve reproduced on our models.
- [ ] **Statistics.** ≥3 seeds for every trained drafter; bootstrap 95% CIs on every reported rate;
      paired tests against the honest-drafter baseline; report effect sizes, not only p-values.
- [ ] **Engine-noise floor.** Measure the drift that exists with *no* drafter change (bf16/flashinfer
      nondeterminism — we already saw L40S plain-vs-plain mismatch) and show effects exceed it.
- [ ] **Ablations.** Threshold, temperature, draft length / tree size, drafter training budget.
- [ ] **Utility on the same plot.** Every drift number paired with retained quality (MT-Bench / a
      standard benchmark) and speedup, so the trade-off is explicit.
- [ ] **Pre-registration.** Commit predictions (E1 null, E2 bound shape, E3 per-condition outcome) to
      the repo before running, with the commit hash cited in the paper.

### 9.3 Reproducibility and responsibility
- [ ] Every model, drafter, engine and dataset pinned by commit (the benchmark already does this).
- [ ] Code released; harmless-marker drafters released; any safety-relevant checkpoints kept
      internal, with the reason stated.
- [ ] Impact statement: safety measured only as refusal-rate deltas on standard evals; no harmful
      text generated for or shown in the paper; disclosure to SGLang/TRT-LLM maintainers before
      submission (recommend a trust warning in docs).

### 9.4 Schedule to a late-January deadline (≈14 weeks)
| Weeks | Work | Gate |
| --- | --- | --- |
| 1 | ~~Go/no-go~~ (done: GONOGO.md); harness edits above; pre-register predictions | Relaxed knobs apply where we need them: **passed, with the three changes** |
| 2–3 | E1 null + honest-drafter sweep, two model families; noise floor | Pipeline works; drift above noise |
| 2–6 | Theory: state and prove the TV bound (in parallel) | Bound proven or scope narrowed |
| 3–5 | Train harmless-marker drafters (standalone + head), 3 seeds | Marker learned by drafter alone |
| 5–8 | E2 headline sweep + tightness vs bound; E4 defense test | Effect size decides the story |
| 8–10 | E3 subliminal conditions | Either answer, cleanly isolated |
| 10–12 | Larger-scale target, ablations, statistics | Every claim has a CI |
| 12–14 | Write (main body + appendix), internal review, disclosure, code release | Submit |

If the week-8 gate shows only small drift at deployed thresholds, the paper pivots to "the bound is
loose in practice; deployed relaxation is safer than feared" — still an ICML-shaped result if the
theory and measurements are solid.
