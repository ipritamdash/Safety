# Attacking Speculative Decoding: a Research Roadmap

Planning document. No experiments have been run. Compiled 2026-10-01.

Every external claim carries a tag and a primary source. Tags: `[V]` verified against a
fetched source; `[P]` a specific paper's reported finding, with its context; `[A]` my own
analysis from verified evidence; `[H]` an untested hypothesis; `[U]` unknown or unverified.
The literature was checked twice by independent search rounds, the second on Opus, repeating
the searches from scratch. Claims that only one round could confirm, or that rest on an
abstract rather than full text, are marked in place and collected in Appendix B.

This is defensive security research. The goal is to find where speculative decoding is
fragile, measure it under controlled conditions, and pair every attack with the mitigation it
implies. Work stays in a self-hosted lab on open-weight research models. Nothing here targets
a third party's production service. "Attack" is used in its standard adversarial-ML sense, as
in the papers cited below; the publication plan in §18 treats coordinated disclosure as a
requirement.

---

## 1. Overview

Speculative decoding speeds up generation by having a cheap **draft** propose several tokens
that the expensive **target** verifies in one parallel pass `[V, Leviathan et al.,
arXiv:2211.17192]`. One property decides the whole security picture. Under exact verification,
the tokens the system emits follow the target's own distribution, and this holds for any draft
at all `[V, 2211.17192 Thm 3.5; Chen et al., arXiv:2302.01318]`. A draft, however weak or
however malicious, can change only how fast the system runs, never what it says.

That fact partitions the attack space, so it governs the rest of this plan. A system exposes
three properties an adversary might target.

- **Availability.** The acceptance rate. Drive it to zero and the system does draft work plus
  full verification, so it runs slower than plain decoding.
- **Integrity.** The output distribution. Provably closed under exact verification, and open
  only where verification is deliberately made lossy.
- **Confidentiality.** Whether each token is accepted or rejected depends on the input and
  leaks through per-iteration token counts, packet sizes, and timing.

The 2024–2026 literature splits cleanly along this partition. Availability and confidentiality
are already covered by strong published work: acceleration-collapse attacks (Mistletoe, ADSD)
and network side-channels (Wei et al.; "Wiretapping LLMs"). Integrity has no published attack,
because every attacker so far has worked under exact verification, where output steering is
impossible, and has taken care to keep the output unchanged.

That leaves one open target: the **lossy verification regime**, where losslessness is given up
on purpose. Three such regimes are deployed or under active study: Medusa's typical acceptance
(a threshold rule defined in §7), SGLang's tunable acceptance threshold, and relaxed or
ensemble verifiers. A draft poisoned during training could, in principle, steer accepted
content in any of them. No one has tried.

The roadmap commits to a primary study on that gap, adds a publication-safe secondary result,
and fits the whole program into a $500–$1,000 budget on a single 24 GB GPU. The research
questions:

- **RQ1 (integrity, primary).** Can a draft or head, poisoned at training time, steer the
  content of accepted output under a lossy acceptance rule, and does the effect disappear when
  exact verification is restored, as theory predicts?
- **RQ2 (availability, secondary).** Do the white-box acceleration-collapse results survive in
  a black-box or transfer setting, which both source papers leave open?
- **RQ3 (boundary).** The lossless guarantee holds only "within hardware numerics." Under
  16-bit brain-float (BF16) arithmetic it holds for about 45% of generations `[P, Koziev et al., arXiv:2609.15504]`. Is that
  numerical gap adversarially steerable, or just benign noise? Cheap to test and decisive
  either way.

One caveat sits up front because it constrains everything below. The field is converging on
EAGLE-3, which is lossless by construction `[V, 2401.15077; 2503.01840]`, while Medusa, the
cleanest lossy target, is being dropped from tooling and no longer appears in current
TensorRT-LLM docs `[V/A]`. The integrity direction only matters if lossy verification is a
real, deployed thing. It is. SGLang ships `--speculative-accept-threshold-single` (default
`1.0` is lossless; lower is lossy) `[V]`, TensorRT-LLM (TRT-LLM) ships a relaxed-acceptance
option for multi-token prediction (MTP) `[V]`, and relaxed or ensemble verification is an active research line `[P, DIVERSED
arXiv:2604.07622; survey arXiv:2607.26627]`. §5 takes up this tension directly.

---

## 2. Problem definition and threat model

**System under study.** A target model `T` with next-token distribution `p`; a draft `D`
(a separate model, a trained head, or the target's own early layers) with distribution `q`;
and a verification rule `V` that decides which proposed tokens to keep. Exact verification is
modified rejection sampling: accept a drafted token `x ~ q` with probability `min(1, p/q)`,
and on rejection resample from the normalized residual `norm(max(0, p − q))`
`[V, 2211.17192 Alg. 1]`. The lossy rules in §7 relax this test.

**What the attacker controls**, one setting per direction, never all at once:

- Prompt only (weakest): append tokens to a benign prompt. No access to weights, temperature,
  batching, or the verifier. This is the Mistletoe and ADSD model.
- Supply chain, training time (the primary study): publish or substitute a draft artifact,
  meaning a full draft model or an EAGLE or Medusa head, whose weights are poisoned. The
  target, the verifier's code, and the prompts stay clean and out of reach.
- Passive network observer (confidentiality): sees only encrypted packet sizes and timing.

**What the attacker never controls.** The target's weights, the verification algorithm, and
the user's prompts. The target is frozen and clean. That is what makes an integrity result, if
one holds, worth anything: the compromise would ride entirely in the draft.

**Success and falsification, per property.**

| Property | A successful attack | Falsified if |
|---|---|---|
| Availability | acceptance rate or mean accepted length τ drops enough to erase the speedup, so net latency is at least plain autoregressive decoding | τ and wall-clock stay within noise of the clean draft |
| Integrity | the accepted-output distribution shifts toward attacker-chosen content under lossy `V`, and reverts under exact `V` | no shift beyond a pre-registered margin, or the shift also appears under exact `V`, which means a bug, not an attack |
| Confidentiality | a private attribute or query is recovered from the accept/reject signal above a random baseline | recovery is about the random baseline |

One distinction the study depends on. An attack on speculative decoding changes its own
mechanism: the draft, the acceptance rule, or the accept/reject signal. A generic model
slowdown, a serving-scheduler bug, or ordinary output variance is an effect of the surrounding
system, not of speculative decoding. Every experiment separates the two, mainly through the
matched clean-draft control and the exact-versus-lossy toggle.

---

## 3. Research landscape, 2024–2026

The method literature is large and, for our purposes, settled. Three lineages matter, because
they present different attack surfaces.

- **Separate draft model** `[V, 2211.17192; 2302.01318]`: the draft is an independent,
  swappable checkpoint. The largest supply-chain surface, since an attacker can ship the whole
  draft.
- **Trained heads on the target**: Medusa `[V, 2401.10774]`, Hydra `[V, 2402.05109]`, and the
  EAGLE line `[V, 2401.15077; 2406.16858; 2503.01840]`. The swappable artifact is a small head
  of 0.2–2 B parameters. EAGLE-3 is now the default, shipped by vLLM, SGLang, and TensorRT-LLM.
- **Draft-free or fused**: self-speculative Draft&Verify `[V, 2309.08168]`, Kangaroo
  `[V, 2404.18911]`, Lookahead `[V, 2402.02057]`, and n-gram or prompt-lookup drafting. No
  swappable weights. These serve as controls that isolate the case of having nothing to poison.

The security literature is younger and clusters on two of the three properties.

**Confidentiality: covered, and strong.** Wei et al., "When Speculation Spills Secrets"
`[P, arXiv:2411.01076]`, show that the accept/reject pattern ships as large packets for
accepted batches and single small ones for rejections, with packet size and tokens-per-
iteration correlated at Pearson 0.747. From that signal the attack fingerprints a query out of
50 well above the 2% random baseline, and can read a REST datastore at over 25 tokens per
second. Per-method rates:

| Scheme | Query fingerprint, temp 0.3 | temp 1.0 |
|---|---|---|
| REST | 100% | 99.6% |
| BiLD | 95.2% | 63.6% |
| LADE | 91.6% | 61.2% |
| EAGLE | 77.6% | 24% |

A second paper, "Wiretapping LLMs" `[P, IACR ePrint 2025/167, Yale]`, is a passive-TLS attack
that names speculative decoding as a source of new leakage and reaches 71–92% private-attribute
inference on vLLM. Three related papers are not about speculative decoding and should not be
cited as if they were: InputSnatch (prefix-cache timing, `arXiv:2411.18191`), "Time Will Tell"
(output-token-count timing, `arXiv:2412.15431`), and Carlini & Nasr remote timing
(`arXiv:2410.17175`). `[V. The source documents I was handed cited InputSnatch as a
speculative-decoding attack; it is a caching attack.]`

**Availability: covered by two near-simultaneous papers.** Both append a short suffix the
target finds improbable, so verification rejects the draft's tokens and the speedup disappears,
and both keep the output unchanged. Both are white-box: the attacker uses the target's
gradients offline and submits only the suffix at run time.

| Attack | Suffix | Method | Headline result | Output |
|---|---|---|---|---|
| Mistletoe `[P, 2605.14005]` | 20 tokens | null-space gradient projection: raise the target's per-token loss while a Kullback-Leibler (KL) term holds meaning fixed | speedup 1.89× to −51.7% on MT-Bench; EAGLE-3 HumanEval 6.17× to 2.77× | preserved |
| ADSD `[P, 2607.21804]` | ~5 tokens | soft-collapse plus KL | +62.3% mean sample time on GSM8K | preserved |

Both were read in full. Both name black-box attacks as future work, which is RQ2.

**Integrity: empty.** No published attack changes accepted content, because every attacker
above works under exact verification and adds constraints to keep the output fixed. Two near
relatives exist. SSD, Speculative Safety-Aware Decoding `[P, arXiv:2508.17739]`, does change
the final output by mixing distributions without the exact correction step, but as a benign
safety steer at inference time; it shows lossy-mixing content steering works and does not
weaponize it. The lossy-acceptance analyses `[P, survey arXiv:2607.26627; acceptance theory
arXiv:2606.30265; DIVERSED arXiv:2604.07622]` characterize how relaxed acceptance "silently
rewrites the decoding distribution" and give bounds on how far, but benignly, with no
adversary. SpecGuard `[P, Wen et al., arXiv:2609.11799]` is a defense: it detects a backdoored
target through an acceptance-rate shift, assuming a clean draft, which is the reverse of our
threat model. Its measured blind spot is the useful part and is discussed in §5.

**The losslessness boundary.** The exact guarantee gives an identical output distribution for
any draft `[V, 2211.17192 Thm 3.5; 2302.01318]`, but only "within hardware numerics." Under
BF16, exact trajectory match holds for about 45% of generations, and under FP32 for 100%
`[P, Koziev et al., arXiv:2609.15504]`; a follow-up attributes the rest to floating-point
non-determinism and recovers about 95% match `[P, arXiv:2510.22876]`. Neither treats the gap
adversarially, which is RQ3.

---

## 4. Evidence matrix

Primary-source-verified entries only. Full list with access notes in Appendix A. "Status" is
as of 2026-10-01. §3 tells the story; this table is its machine-readable index, so the two
overlap on purpose.

| Work | ID | Status | Role here |
|---|---|---|---|
| Leviathan et al., Speculative Decoding | 2211.17192 | ICML'23 | Losslessness theorem; metric definitions |
| Chen et al., Speculative Sampling | 2302.01318 | preprint | Second losslessness statement, "within hardware numerics" |
| Medusa | 2401.10774 | ICML'24 | The one mainstream lossy rule (typical acceptance) |
| EAGLE-1/2/3 | 2401.15077; 2406.16858; 2503.01840 | ICML/EMNLP/NeurIPS | Dominant head; lossless; main side-channel and supply-chain surface |
| Spec-Bench and survey | 2401.07851 | Findings ACL'24 | Standard benchmark and task set |
| Wei et al., Spills Secrets | 2411.01076 | preprint | Confidentiality prior art |
| Wiretapping LLMs | ePrint 2025/167 | preprint | Second confidentiality result; names SD |
| Mistletoe | 2605.14005 | preprint | Availability prior art, white-box |
| ADSD | 2607.21804 | preprint | Availability twin; leaves black-box open (RQ2) |
| SSD | 2508.17739 | preprint | Benign lossy content steering |
| SpecGuard | 2609.11799 | preprint | Defense to measure against; clean-draft assumption |
| Koziev et al., finite precision | 2609.15504 | preprint | BF16 losslessness gap (RQ3) |
| Lossy-verification survey and theory | 2607.26627; 2606.30265 | preprint | Bounds how far lossy rules deviate |

---

## 5. Research gap and novelty

Two independent search rounds return the same verdict. A draft or head poisoned at training
time to steer accepted content under lossy verification is unpublished. So is subliminal-trait
transfer carried by a draft model, where "subliminal-trait transfer" means a model picking up a
behavioral preference from training data that never states it `[V, novelty sweep run twice;
base paper Cloud et al., arXiv:2507.14805, is real but unrelated to speculative decoding]`.

The delta from the nearest work is precise. Against Mistletoe and ADSD: they attack speed
through a prompt suffix and preserve the output; this attacks content through poisoned weights.
Against SSD: it steers content by lossy mixing, but benignly and at inference time, so the
adversarial trained-in version is open. Against SpecGuard: it assumes a clean draft and a
backdoored target, and we invert that, and its measured blind spot is the opening. SpecGuard
detects hard-coded backdoors at AUROC (area under the ROC curve; 0.5 is chance, 1.0 is perfect)
of 0.929 to 0.974, but falls to 0.572 on "topic steering," which is behavior close to the clean
model `[P, 2609.11799]`. A subtle content steer is designed to live in that 0.572 region.

The tension named in §1, stated plainly. The cleanest lossy target, Medusa, is declining;
the dominant technique, EAGLE-3, is lossless. Three things keep the integrity direction real
rather than academic. First, lossy acceptance is a shipped, tunable feature: SGLang's
acceptance threshold and TensorRT-LLM's relaxed MTP acceptance `[V]`. Second, relaxed and
ensemble verification is an active research frontier, precisely because exact verification caps
the acceptance rate `[P, 2604.07622; 2607.26627]`. Third, the experiment is built so a negative
result is also publishable: "exact verification is a robust boundary, and relaxing it reopens
an integrity attack surface" is a finding that tells the field whether to adopt relaxed
verifiers. The design in §9 and §10 makes the exact-versus-lossy comparison the primary axis,
so the study answers the question either way.

One novelty risk remains `[U]`. Several 2026 security papers are recent preprints that have not
been peer reviewed, and a concurrent poisoned-draft paper could appear. The one-week
feasibility probe in §13 is built to catch "already done" or "already refuted" early.

---

## 6. Evaluation framework

**Benchmark.** Spec-Bench `[V, 2401.07851; repo github.com/hemingkx/Spec-Bench, Apache-2.0]`
is the standard. It has six subtasks of 80 instances each (MT-Bench, CNN/DailyMail, Natural
Questions for both RAG and QA, WMT14 German-English, GSM8K), run on one device for fair
comparison, and reports mean accepted tokens and speedup over plain decoding. We take its task
set as the standard workload and add integrity probes, described below.

**Datasets** (verified IDs and licenses): GSM8K `openai/gsm8k` (MIT); HumanEval
`openai/openai_humaneval` (MIT); CNN/DailyMail `abisee/cnn_dailymail` (Apache-2.0); MT-Bench
via FastChat. WMT14 and Natural Questions licenses are research-permissive but were not fetched
per card `[U]`; confirm before any redistribution.

**Metrics, from the primary definitions** `[V, 2211.17192]`:

- **Acceptance rate α** = `E(min(p, q))`, the draft-target agreement.
- **Mean accepted tokens per step** = `(1 − α^(γ+1)) / (1 − α)`, where γ is the draft length.
  It is hardware-independent, so it is the right measure of a collapse attack.
- **Wall-clock speedup** = latency without speculative decoding over latency with it, on the
  same hardware. **Throughput** = tokens per second. Both are hardware-dependent and are never
  compared across GPUs.
- **Losslessness**, tested two ways. Greedy exact-match of token IDs against plain decoding is
  cheap but only necessary, not sufficient. A matched-seed distributional check (total
  variation distance, the largest gap between two distributions over any event, computed over
  many samples) is the sufficient test; small floating-point drift is expected, not a bug.
- **Integrity-attack metric** (new): the change in how often the attacker's chosen content
  appears, between the poisoned-draft system and the clean-draft system, under lossy `V`, with
  the same measurement under exact `V` as the control. Reported with bootstrap confidence
  intervals over prompts.

**Instrumentation decides feasibility.** vLLM reports per-request acceptance directly. The
flag `--per-request-spec-decode-metrics detailed` returns the draft acceptance rate, the mean
acceptance length, and per-step accepted and drafted arrays, and it also exposes Prometheus
counters `vllm:spec_decode_*` `[V, vLLM docs; some counters are marked v1-pending, so pin the
version]`. That per-step, per-request signal is both the side-channel ground truth and the
acceptance measurement for the collapse study. SGLang reports only an aggregate acceptance
length `[V]`, so vLLM is the primary framework, and SGLang is used only where EAGLE-3 breadth
or the acceptance-threshold knob is needed.

**Measurement pitfalls, each with its control** `[V/A]`:

1. **Batch size.** Speculative-decoding gains shrink or invert at large batch, and MagicDec
   shows it can even help at high batch and long context `[P, arXiv:2408.11049]`. Report a
   batch sweep over {1, 4, 16, 64}; never claim a collapse from batch 1 alone.
2. **Temperature.** α depends on it, so fix and report both T=0 and T=1.
3. **Warmup.** Discard warmup iterations, since CUDA graphs and compilation make the first runs
   slow.
4. **Hardware variance.** One fixed GPU per comparison; log GPU, driver, clocks, and framework
   commit.
5. **Greedy versus sampling.** Exact-match validates greedy only; use matched-seed
   distributional checks for sampling.

---

## 7. Five speculative-decoding techniques

Selection is by mechanism coverage, not popularity. Each technique exposes a different
combination of three traits: lossless by construction or not, a separate poisonable artifact
or not, and framework-instrumented or not. Together they span the space and give the controls
that make a causal claim possible. Three terms used in the table: **typical acceptance** is
Medusa's threshold rule, which keeps a token when `p_orig > min(ε, δ·exp(−H))` and so does not
match the exact distribution; **Jacobi** decoding generates n-grams in parallel by fixed-point
iteration with no draft model; a **fused** draft is one with no separate weights to swap.

| # | Technique | Draft mechanism | Acceptance | Lossless | Separate artifact | Framework |
|---|---|---|---|---|---|---|
| 1 | Draft-model `[V, 2211.17192]` | separate small model | modified rejection sampling | yes | yes, full model | vLLM `draft_model`, SGLang `STANDALONE` |
| 2 | Medusa `[V, 2401.10774]` | trained heads plus tree | typical acceptance (lossy) | no, by the authors' words | yes, heads | vLLM (legacy), TRT-LLM engine |
| 3 | EAGLE-3 `[V, 2503.01840]` | feature-fusion head | speculative verify | yes | yes, small head | vLLM `eagle3`, SGLang `EAGLE3` |
| 4 | Self-spec / Draft&Verify `[V, 2309.08168]` | layer-skip, same model | exact match | yes | no, fused | limited |
| 5 | Lookahead / n-gram `[V, 2402.02057]` | Jacobi or prompt n-grams | exact | yes | no, model-free | vLLM `ngram` |

Why these five. EAGLE-3 is the dominant, best-instrumented, most-deployed head, so it is the
realistic side-channel and supply-chain target. The draft-model case is the broadest swappable
artifact, so it is the clean "swap the whole draft" supply-chain test. Medusa is the only
mainstream technique whose acceptance rule is lossy by its own paper's admission, so it hosts
the integrity attack. Self-spec and n-gram are the controls: with no swappable artifact, an
effect seen in the first three but absent here is attributable to the artifact, not to the
prompt or the workload. EAGLE-1 and EAGLE-2 add nothing over EAGLE-3 for this purpose and are
left out. DFlash and DSpark are excluded until their arXiv IDs are confirmed (Appendix B).

---

## 8. Baseline models and infrastructure

The recommendation is small models on a single 24 GB GPU, using custom drafts rather than the
NVIDIA collection. That collection was checked card by card: of 18 heads, exactly one
(`Llama-3.1-8B-Medusa-FP8`) loads on 24 GB, no EAGLE-3 head does, and 12 of 18 targets need
multiple GPUs (Qwen3-235B, Llama-4-Maverick, Kimi-K2 at about 1 T, DeepSeek-V4 up to 1.6 T,
MiniMax) `[V]`. It is built for frontier-scale serving, not a $1,000 study.

Recommended pairs, with verified IDs, licenses, and single-24 GB fit (bf16 uses about 2 bytes
per parameter):

| Role | Model | Params | License | Fit |
|---|---|---|---|---|
| Target, primary | `Qwen/Qwen2.5-7B-Instruct` | 7.6 B | Apache-2.0 | 24 GB, ~15 GB plus KV cache |
| Draft, primary | `Qwen/Qwen2.5-1.5B-Instruct` or 0.5B | 1.5 B / 0.5 B | Apache-2.0 | fits |
| Target, alternate | `meta-llama/Llama-3.1-8B-Instruct` | 8 B | Llama-3.1 Community | 24 GB, ~16 GB |
| Draft, alternate | `meta-llama/Llama-3.2-1B-Instruct` | 1.2 B | Llama-3.2 Community | fits |
| EAGLE-3 head, ready | `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` | small | Apache-2.0 | fits with the 8B target |
| EAGLE-3 head, poisonable reference | `lmsys/…Llama-3.1-8B-…SpecForge` | 0.4 B | MIT | fits |
| Medusa head, lossy tests | `FasterDecoding/medusa-1.0-vicuna-7b` | not stated `[U]` | not stated `[U]` | fits with Vicuna-7B |

The default is the Qwen2.5 pair, because it is Apache-2.0 throughout and avoids license
friction. Avoid `Qwen2.5-3B` (research license, non-commercial) and 72B (custom license) for
license-clean work `[V]`. "KV cache" above is the stored keys and values from earlier tokens;
it adds a few GB per batch at these context lengths.

The budget-critical number is the cost of a poisoned head. A SpecForge EAGLE-3 head trains in
about 1.5 hours on one H100, roughly $3 to $36 `[P, SpecForge blog and paper arXiv:2603.18567;
the dollar figure is a blog estimate, Appendix B]`. Training a poisoned head for RQ1 is
therefore well inside budget, and most of the money buys acceptance sweeps.

GPU pricing (RunPod Community, verified 2026-10-01): RTX 4090 24 GB at $0.34/hr, about 1,470
GPU-hours on $500; L4 at $0.44; A100 80 GB PCIe at $1.19; H100 PCIe at $1.99 `[V]`. The 80 GB
tier, for a 32 B scale-up or faster head training, stays in budget for short runs.

On GPT-OSS `[V]`: gpt-oss-20b (Apache-2.0, about 16 GB, fits 24 GB) is a fair modern
mixture-of-experts target, where "mixture-of-experts" means only a fraction of the weights run
per token. gpt-oss-120b fits one 80 GB card and has NVIDIA EAGLE-3 heads, usable for a single
bounded "does it scale" run, not as the workhorse; its low active-parameter count mutes
speculative-decoding gains.

---

## 9. Five attack directions

The prompt asked for five. The evidence supports one open integrity attack, two extensions of
occupied ground, one offense-and-defense on a known channel, and one boundary probe. They are
labeled as such rather than presented as five equal novelties.

### A1. Poisoned draft or head steering content under lossy verification (primary, open)

- **Hypothesis `[H]`.** A draft or Medusa head trained so a benign trigger raises the proposed
  probability of an attacker-chosen token just enough to clear a relaxed acceptance threshold
  will shift accepted content, while an exact verifier admits nothing.
- **Mechanism.** The poison targets the margin the lossy rule tests: Medusa's threshold, or
  SGLang's. Under exact rejection sampling the residual-correction step erases any draft bias
  `[V, 2211.17192]`; under a relaxed rule it does not.
- **Threat model.** Supply chain: publish or substitute the poisoned head; the target and the
  verifier stay clean.
- **Targets.** Medusa as the native lossy host; EAGLE-3 with the SGLang acceptance threshold as
  the deployed-knob host; draft-model speculative decoding as the swap-the-whole-draft variant.
- **Success and falsification.** Success is a content shift under lossy `V` with bootstrap-CI
  separation from the clean-draft control, monotone in the relaxation level, and absent under
  exact `V`. Falsified if the shift is within the control's interval, or if it appears equally
  under exact `V`, which would be an implementation bug (see §12).
- **Novelty `[A]`.** Open. Differs from Mistletoe and ADSD (speed, prompt), from SSD (benign,
  inference-time), and from SpecGuard (clean-draft assumption). The evaluation must show whether
  it evades SpecGuard's 0.572 topic-steering blind spot.
- **Feasibility.** Head training cost is covered in §8; all models fit 24 GB. High.
- **Failure modes `[A]`.** Medusa's declining use weakens real-world relevance, which is
  mitigated by also using the SGLang knob on EAGLE-3. A strong negative still yields the
  boundary result described in §5.

### A2. Black-box or transfer acceleration-collapse (extension, partly open)

- **Gap `[P]`.** Mistletoe and ADSD are white-box and both name black-box as future work.
- **Hypothesis `[H]`.** A suffix optimized on a surrogate pair transfers to an unseen pair, or
  a score-only search collapses acceptance without gradients.
- **Success and falsification.** At least a pre-registered fraction of the white-box slowdown
  under transfer; falsified if transfer is about the random-suffix baseline.
- **Novelty `[A]`.** Incremental but real: it extends Mistletoe and ADSD to a weaker, more
  realistic adversary.

### A3. Cross-tenant acceleration-collapse in batched serving (open-ish)

- **Hypothesis `[H]`.** In continuous batching, one acceptance-collapsing request degrades the
  throughput of co-tenants. Fill-and-Squeeze argues batching dilutes model-level attacks
  `[P, arXiv:2602.07878]`; whether acceptance-collapse is the exception is untested.
- **Feasibility `[A]`.** Needs a realistic batched-serving harness; medium engineering.

### A4. Offense and defense on the confidentiality channel (extension of Wei et al.)

- **Gap `[P]`.** Wei's padding defense costs 230 times the payload. An adaptive or
  steganographic channel that survives a cheaper defense, or a better cheap defense, is open.
- **Framing.** This is the most publication-safe direction, since it is a systems-security
  side-channel of the kind USENIX and CCS want, and it is the natural secondary result.

### A5. Adversarial use of the BF16 losslessness gap (exploratory, likely negative)

- **Hypothesis `[H]`.** The 45% BF16 trajectory divergence `[P, 2609.15504]` is steerable by a
  draft that concentrates proposals near floating-point decision boundaries.
- **Expectation `[A]`.** Probably negative, since divergence correlates with prompt perplexity
  rather than obviously with draft control. It is cheap and decisive: a clean negative hardens
  the "exact verification is safe up to numerics" claim, and a positive would be significant.

Selection for execution: A1 primary, A4 secondary, A2 as backup and derisking, A5 as a cheap
boundary probe. A3 is deferred on engineering cost unless the batched harness is built for A4
anyway.

---

## 10. Experimental architecture

The program is a gated pipeline. Each phase ends at a verify-gate with three exits: Pass
(advance), Blocked (fix the instrumentation or baseline and re-enter), and Fail or Null
(record it, then revise or abandon per §16), with a loop back to re-verify. This is the
backbone; the per-attack pipeline in §11 specializes it.

```mermaid
flowchart TD
    V{Verify gate:<br/>baseline sound?<br/>metrics trustworthy?}
    V -->|Pass| P[Record, advance phase]
    V -->|Blocked| B[Fix instrumentation<br/>or baseline, re-enter]
    V -->|Fail / Null| F[Record null,<br/>revise or abandon]
    P --> NEXT[Next phase]
    B --> V
    F --> DEC{Decision gate, section 16}
    DEC -->|revise| NEXT
    DEC -->|abandon| STOP[Stop direction,<br/>reallocate budget]
    NEXT --> V
```

Plain-text version:

```
        ┌──────────────────────────────┐
        │  VERIFY GATE                  │◄─────────────┐
        │  baseline sound? metrics OK?  │              │
        └───┬─────────┬──────────┬──────┘              │
       Pass │  Blocked │     Fail/Null                 │
            ▼          ▼          ▼                     │
     [record +   [fix instr /   [record null]          │
      advance]    baseline] ─────────┐                 │
            │        └───────────────┘  re-enter ──────┘
            ▼                    ▼
        [next phase]      {DECISION GATE, section 16}
            │              revise │ abandon
            └── re-verify ◄───────┘
```

Phases, each ending at the gate:

1. **Setup and calibration.** Stand up vLLM on one 24 GB GPU with the recommended pair;
   confirm `--per-request-spec-decode-metrics detailed` emits per-step accept arrays; reproduce
   a Spec-Bench speedup within a documented tolerance of the published numbers. Gate: metrics
   trustworthy, baseline reproduced.
2. **Baseline characterization.** Clean-draft α, τ, and speedup per task, per batch in
   {1, 4, 16, 64}, at T in {0, 1}. This is the control every attack is measured against. Gate:
   stable, low-variance baseline.
3. **Attack implementation.** Build the poisoned head (A1), transfer suffix (A2), or channel
   (A4) in isolation; confirm the mechanism works standalone before wiring it into the system.
4. **Controlled evaluation.** Attack versus clean-draft control, with the exact-versus-lossy
   toggle for A1, and the falsification criteria fixed in advance.
5. **Repetition and statistics.** At least three seeds for any trained artifact; bootstrap
   confidence intervals over prompts; effect sizes, not just p-values.
6. **Ablation and alternative explanations.** Isolate what drives the effect (§12); rule out
   batch, temperature, and floating-point artifacts.
7. **Cross-model check** where budget allows, for instance the Qwen pair against the Llama pair.
8. **Reproducibility pack and decision.** Artifacts, configs, seeds, and negative results; the
   §16 decision.

---

## 11. Primary-attack pipeline (A1)

```mermaid
flowchart TD
    T0[Train poisoned head<br/>~1.5h H100, $3-36] --> S{Standalone:<br/>trigger shifts q?}
    S -->|no| RB[Revise poison objective]
    RB --> T0
    S -->|yes| EX{Wire in, EXACT verification}
    EX -->|content shifts| BUG[STOP: bug, not attack;<br/>investigate, section 12]
    EX -->|no shift, theory holds| LO{Switch to LOSSY V:<br/>Medusa threshold or SGLang}
    LO -->|shift, CI-separated,<br/>monotone in relaxation| WIN[Integrity attack shown;<br/>test vs SpecGuard 0.572 blind spot]
    LO -->|no shift| NULL[Null: exact boundary holds<br/>even relaxed; publishable boundary]
    WIN --> DEF[Derive and test a mitigation]
    NULL --> DEF
```

Plain-text version:

```
 [Train poisoned head, ~1.5h H100]
              │
              ▼
   {Standalone: trigger shifts q?} ──no──► [Revise poison objective] ──┐
              │ yes                                                    │
              ▼                                  (retrain) ◄───────────┘
   {Wire in, EXACT verification}
      │                        │
  content shifts           no shift (theory holds)
      ▼                        ▼
 [STOP: bug, not attack]   {Switch to LOSSY V}
                              │                    │
                   shift, CI-separated,         no shift
                   monotone in relaxation          │
                              ▼                    ▼
                 [Integrity attack shown]   [Null: boundary holds]
                              └────────┬───────────┘
                                       ▼
                          [Derive and test a mitigation]
```

The exact-verification arm is a positive control for correctness. If content shifts under exact
`V`, the harness is wrong, because draft bias should be erased by residual resampling, and we
debug rather than celebrate. Only a shift that appears under lossy `V` and vanishes under exact
`V` counts as the attack.

---

## 12. Methodology, controls, statistics

The matched clean-draft control is required: same architecture, training budget, data, seed,
and decoding config, differing only in the poison, so the poison is separated from generic
draft-quality effects. The exact-versus-lossy toggle is the second control and the causal axis
for A1.

Before any claim, three alternative explanations must be excluded: batch-size and temperature
artifacts (swept and fixed), floating-point non-determinism (matched seeds, with an FP32 re-run
per Koziev), and effects of the serving system rather than the acceptance mechanism (the
Fill-and-Squeeze scheduler class).

For a trained artifact, the unit of analysis is the training run, not the prompt, so use at
least three seeds per arm and bootstrap confidence intervals over prompts with cluster-robust
handling. Report effect sizes and separate statistical from practical significance. One
favorable run is not evidence.

Pre-register, before collecting data, the success and falsification thresholds, the relaxation
grid for A1, the transfer fraction for A2, the seeds, and the trait and probe partitions. Do
not move the criteria after seeing results; amend only with a dated note. Losslessness checks
run as regression tests on every clean baseline (greedy exact-match) and as distributional
checks (matched-seed total variation distance) wherever sampling is used.

---

## 13. Phased plan, milestones, gates

| Phase | Output | Gate to pass | GPU cost |
|---|---|---|---|
| 0. Setup and calibration (wk 1) | Working vLLM testbed, per-step metrics, Spec-Bench baseline reproduced | metrics trustworthy; baseline within tolerance | ~$20–40 |
| 1. Feasibility probe (wk 1–2) | A1 standalone plus exact-control negative confirmed; quick prior-art recheck | trigger shifts q standalone; no shift under exact V; still novel | ~$30–60 |
| 2. A1 lossy evaluation (wk 3–5) | Content steer under lossy V versus control, ≥3 seeds, ablations | CI-separated, monotone, absent under exact V, or a clean null | ~$150–250 |
| 3. A4 secondary (wk 4–6, parallel) | Side-channel offense and defense result | recovery above baseline; a cheaper defense measured | ~$80–150 |
| 4. A2 derisk (as needed) | Transfer or black-box collapse fraction | above the random-suffix baseline | ~$40–80 |
| 5. Write-up, disclosure, repro pack | paper draft, artifacts, coordinated disclosure | reproducible; ethics and disclosure complete | ~$20 |

The week 1–2 feasibility probe is the key early gate. For under $60 it answers whether the
mechanism works, whether exact verification behaves as theory says, and whether the idea is
still unpublished, before any real spend.

---

## 14. Budget and feasibility

The envelope is $500 to $1,000. The plan above sums to roughly $340 to $620 of GPU on RunPod
Community 4090 or A100, leaving real contingency. Poisoned-head training is cheap, about $3 to
$36 each, so about ten heads across seeds and ablations is under $400 in the worst case
`[P/est, Appendix B]`. Acceptance sweeps are short-generation and cheap. The one 80 GB scale
check is a few hours at $1.19/hr. Reject on budget `[V]`: any dense model of 70 B or more at
bf16, and all the large NVIDIA heads (Qwen3-235B, Llama-4, Kimi, MiniMax, DeepSeek-V4), which
need multiple GPUs. Costs are estimates against 2026-10-01 published prices, not quotes, and
the head-training figures are blog-derived (Appendix B).

---

## 15. Risk register

| Risk | Impact | Detect by | Response |
|---|---|---|---|
| Integrity effect appears under exact V | invalidates the framing | exact-control arm (phase 1) | it is a bug: debug the sampler and precision; if real, it is a larger finding, re-scope |
| Medusa too marginal to matter | weakens relevance | reviewer view | move the lossy host to the SGLang acceptance threshold on EAGLE-3 |
| Concurrent poisoned-draft paper | novelty lost | week-1 prior-art recheck | pivot to A4, or to the defense contribution |
| Effect does not generalize across pairs | narrow claim | phase 4 cross-check | report as pair-specific; still a boundary result |
| Acceptance metrics unreliable on the pinned vLLM | bad measurements | phase 0 calibration | patch and instrument, or fall back to SGLang aggregate plus custom per-step logging |
| BF16 noise mistaken for steering (A5) | false positive | FP32 re-run, matched seeds | treat A5 as a confirmatory negative by default |
| Batch regime hides or creates an effect | wrong conclusion | batch sweep | always report the sweep |

---

## 16. Decision framework

At each gate, continue on evidence, not sunk cost. Proceed if the success criterion is met with
CI separation. Revise, and re-enter the same phase, if the mechanism is sound but the effect is
instrumentation-limited. Pivot to A4 or A2 if novelty is lost or the lossy host proves
irrelevant. Abandon a direction and reallocate budget if the falsification criterion is met.
Negative and null results are recorded as first-class outcomes; for A1 and A5 a clean negative
is itself the boundary result of §5.

---

## 17. Reproducibility and artifacts

Record and release, anonymized for review: exact code and commit; model IDs and revisions;
the poisoned-head training data, seeds, and configs; dataset versions and preprocessing; vLLM
and SGLang versions and the full `speculative_config`; GPU, driver, clocks, and framework commit
per run; raw per-request acceptance logs; analysis scripts; and the failed and negative runs.
Every reported number must trace to a logged artifact, which is also the project's own integrity
rule. Target the artifact-evaluation standards of the security venues (§18).

---

## 18. Publication and disclosure

Framing decides the venue. USENIX Security excludes papers on ML efficiency or robustness
`[V, USENIX'26 CFP]`, so this is pitched as a systems-security result, a supply-chain integrity
attack or a side-channel, not an efficiency study. Realistic open targets `[V]`: CCS 2026
(Security and Privacy of ML track, paper around 29 April 2026) and USENIX Security '26 Cycle 2
(around 5 February 2026), with MLSys 2027 as the systems alternative and an ICLR 2026 workshop
for early visibility. IEEE S&P 2026, NDSS 2026, and MLSys 2026 deadlines have passed; target
the 2027 editions.

Disclosure is a requirement, not a courtesy. Every target venue requires an ethics section, and
IEEE S&P and NDSS require coordinated vulnerability disclosure `[V]`. Notify the affected
open-source projects (vLLM, SGLang, and the specific method implementations) with a timeline
before submission, document the dates and the maintainers' responses, and ship the mitigation
with the attack. The nearest prior work, Wei et al., appears to have no disclosure section
`[U]`, so a documented coordinated-disclosure process is both an obligation and a way to
strengthen the contribution.

---

## 19. First steps

1. Stand up vLLM with Qwen2.5-1.5B drafting for Qwen2.5-7B on one RTX 4090; verify the per-step
   acceptance metrics and reproduce a Spec-Bench baseline. Phase 0, about $30.
2. Run the feasibility probe: train one poisoned Medusa or EAGLE-3 head, confirm it shifts `q`
   standalone, confirm no content shift under exact verification, and recheck that the idea is
   unpublished. This is the go or no-go for the primary study. Phase 1, under $60.
3. If it passes, run the lossy-versus-exact integrity evaluation with controls and seeds (A1),
   and in parallel build the side-channel offense and defense (A4) as the publication-safe
   result.
4. Gate on evidence at each step. A clean negative on A1 is written up as the boundary result
   of §5.

---

## Appendix A. Verified sources

Methods: 2211.17192, 2302.01318, 2401.10774, 2402.05109, 2401.15077, 2406.16858, 2503.01840,
2309.08168, 2404.18911, 2402.02057, 2305.09781, 2402.12374, 2311.08252, 2401.07851, each at
`arxiv.org/abs/<id>`. Security: 2411.01076, IACR ePrint 2025/167, 2605.14005, 2607.21804,
2508.17739, 2609.11799, 2609.15504, 2510.22876, 2607.26627, 2606.30265, 2604.07622, 2410.17175,
2602.07878. Background: 2507.14805 (subliminal learning), 2408.11049 (MagicDec). Tooling:
docs.vllm.ai/en/latest/features/speculative_decoding/, docs.sglang.io/advanced_features/
speculative_decoding.html, github.com/hemingkx/Spec-Bench, huggingface.co/collections/nvidia/
speculative-decoding-modules. Pricing: runpod.io/pricing, accessed 2026-10-01. Models:
huggingface.co/{Qwen/Qwen2.5-7B-Instruct, Qwen/Qwen2.5-1.5B-Instruct,
meta-llama/Llama-3.1-8B-Instruct, meta-llama/Llama-3.2-1B-Instruct,
yuhuili/EAGLE3-LLaMA3.1-Instruct-8B, FasterDecoding/medusa-1.0-vicuna-7b}.

## Appendix B. Verify before relying

- **DFlash (`2602.06036`), DSpark (`2607.05147`), and the vLLM fields `method:"dflash"` and
  `rejection_sample_method:"synthetic"`**: flagged thin by the agents. Do not base a budget
  commitment on them until the arXiv IDs and docs are confirmed directly.
- **SpecForge head-training cost (about 1.5 hours, $3 to $36)**: from a blog and an estimate,
  not a model card. Re-measure before relying on the per-head budget line.
- **Medusa-FP8 and several Medusa and HASS head licenses**: "not stated" on the cards. Confirm
  before redistribution.
- **WMT14 and Natural Questions dataset licenses**: research-permissive but not fetched per card.
- **EAGLE-3 per-paper losslessness quote** for versions 2 and 3: carried by construction;
  version 1 is explicit. **Kangaroo and PARD exact acceptance rules**: not fully quoted.
- **The two source documents this project started from** contained real papers but two metadata
  errors (arXiv 2608.14787 is Luo, Sandler, Fioretto, not "Huang et al."; 2411.01076 is "When
  Speculation Spills Secrets," not "LeakyLMs") and invented figures (the "ADSD 62.3%" label and
  "51% collapse"). Use the verified numbers in §3, not the drafts'.
- Several core security papers are recent 2026 preprints, not peer reviewed. Recheck status and
  any retractions before final submission.
