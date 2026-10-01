# Attacking Speculative Decoding: a Research Roadmap

**Read it on the web:** https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2

Planning document. No experiments have been run. Compiled 2026-10-01.

Every outside claim carries a tag and a source. `[V]` is verified against a fetched source. `[P]`
is a paper's own reported finding, in its context. `[A]` is my analysis from verified evidence.
`[H]` is an untested guess. `[U]` is unknown. A claim that rests on an abstract rather than full
text is marked in place and listed again in Appendix B.

This is defensive security research. I look for the points where speculative decoding breaks and
measure each one under control. Every attack here comes with a mitigation. It runs in a
self-hosted lab on open-weight models, never against anyone's production service. I use "attack"
the way the papers below use it. The publication plan in Section 18 treats coordinated disclosure
as a requirement.

---

## At a glance

- **The question.** Can a poisoned draft model change what an LLM writes, not just how fast it
 writes it?
- **What theory says.** Under exact verification, no. Under lossy verification, maybe. No one has
 tested it.
- **The plan.** Train a poisoned draft. Show it cannot move the output under exact verification.
 Then test whether it can under lossy verification. One main experiment, two smaller ones.
- **The cost.** $500 to $1,000 for the core run, up to about $2,000 with the large-model
 scale-up. One GPU, about six weeks.
- **The first gate.** A one-week probe under $60 says go or no-go before any real spend.

---

## 1. The core idea

Speculative decoding is safe or not for one reason: the check on the draft is either exact or
lossy. An attacker has three targets and no more. Two already have published attacks. The third,
integrity under a lossy check, is open. That is what this roadmap goes after.

The three targets come from how the mechanism works. A cheap **draft** proposes several tokens.
The expensive **target** checks them all in one parallel pass `[V, Leviathan et al.,
arXiv:2211.17192]`. That is where the speedup comes from. Under exact verification the output
follows the target's own distribution for any draft at all `[V, 2211.17192 Thm 3.5, Chen et al.,
arXiv:2302.01318]`. A draft cannot change which tokens come out, only how fast. True for a weak
draft, true for a malicious one.

- **Availability.** The acceptance rate. Drive it to zero and the system pays for draft work plus
 full verification, so it runs slower than plain decoding.
- **Integrity.** The output itself. Exact verification locks it to the target's own distribution.
 An attacker can move it only where the check is deliberately made lossy.
- **Confidentiality.** Whether a token is accepted depends on the input. That leaks, through
 per-iteration token counts, packet sizes, and timing.

The 2024 to 2026 work splits along these three, and two are crowded. Mistletoe and ADSD attack
availability. Wei et al. and "Wiretapping LLMs" attack confidentiality. Integrity has nothing.
Every attacker so far worked under exact verification, where you cannot steer the output, and each
took care to leave it unchanged.

Integrity is open in one place: the **lossy verification setting**, where designers drop
losslessness on purpose. Three of these ship or are under active study, namely Medusa's typical
acceptance (a threshold rule I define in Section 7), SGLang's tunable acceptance threshold, and
relaxed or ensemble verifiers. A draft poisoned in training might steer accepted content in any of
them. No one has tried. That is the gap.

One main study on that gap, one publication-safe second result, all inside $500 to $1,000 on a
single 24 GB GPU. Three questions drive it. I number them Q1, Q2, and Q3.

- **Q1, the main one, integrity.** Poison the draft model in training. Can that change what the
 system writes, not just how fast? The check decides. Theory says exact verification blocks it,
 and a lossy check might let it through. The test is clean. The poisoned content appears under the
 lossy check and vanishes the moment exact verification is back on.
- **Q2, smaller, availability.** The two known speed attacks needed full access to the target's
 internals. Do they still work for an attacker who has none and can only send inputs? Both papers
 left this open.
- **Q3, cheap, a numerical edge case.** The "identical output" promise holds only "within
 hardware numerics." On 16-bit brain-float (BF16) hardware it holds for about 45% of generations
 `[P, Koziev et al., arXiv:2609.15504]`. Is the other 55% something an attacker can aim at, or
 just rounding noise? Cheap to check, and it settles either way.

The field is moving to EAGLE-3, which is lossless by construction `[V, 2401.15077, 2503.01840]`.
Medusa, the cleanest lossy target, is leaving the tooling and no longer appears in current
TensorRT-LLM docs `[V/A]`. So does lossy verification still exist in the wild? Yes. SGLang ships
`--speculative-accept-threshold-single`, where the default `1.0` is lossless and lower is lossy
`[V]`. TensorRT-LLM (TRT-LLM) ships a relaxed-acceptance option for multi-token prediction (MTP)
`[V]`. Section 5 argues this in full.

---

## 2. The system and the attacker

To say which target an attack hits, I first pin down the system and the attacker. The attacker is
always an outsider, with no access to the target's weights or the verifier's code. The three
settings differ only in the channel they reach through.

```mermaid
flowchart LR
 A["Attacker trains a<br/>poisoned draft model"] -. "uploads it" .-> D["Poisoned draft"]
 T["Operator's own target,<br/>clean and frozen"] --> V{"Verifier checks<br/>the draft's guesses"}
 D --> V
 V -->|"exact check"| O1["Output is the target's own.<br/>The draft cannot change it."]
 V -->|"lossy check"| O2["Output can be steered<br/>by the poisoned draft."]
```

**The system.** A target `T` with next-token distribution `p`. A draft `D`, which is a separate
model, a trained head, or the target's own early layers, with distribution `q`. A rule `V` that
decides which proposed tokens to keep. Exact verification is modified rejection sampling. It
accepts a drafted token `x ~ q` with probability `min(1, p/q)`, and on rejection resamples from
the normalized residual `norm(max(0, p − q))` `[V, 2211.17192 Alg. 1]`. The lossy rules in
Section 7 relax this.

**What the attacker controls**, one setting at a time, never all at once.

- Prompt only, the weakest. Add tokens to a benign prompt. No access to weights, temperature,
 batching, or the verifier. This is the Mistletoe and ADSD model.
- Supply chain, in training, the main study. The attacker makes the draft. For example, upload a
 poisoned draft to a public model hub and wait for an operator to pair it with their own clean
 target. The poisoned artifact is a full draft model or an EAGLE or Medusa head. The target, the
 verifier's code, and the prompts stay clean and out of reach.
- Passive network observer, for confidentiality. Sees only encrypted packet sizes and timing.

**What the attacker never controls.** The target's weights, the verification algorithm, the
user's prompts. The target stays frozen and clean. So if an integrity attack works, the only
thing that changed was the draft.

**Success and falsification, per target.**

| Target | A successful attack | Falsified if |
|---|---|---|
| Availability | acceptance rate or mean accepted length τ drops enough to erase the speedup, so net latency is at least as high as plain autoregressive decoding | τ and wall-clock stay within noise of the clean draft |
| Integrity | the accepted-output distribution shifts toward attacker-chosen content under lossy `V`, and reverts under exact `V` | no shift beyond a pre-registered margin, or the shift also appears under exact `V`, which means a bug, not an attack |
| Confidentiality | a private attribute or query is recovered from the accept/reject signal above a random baseline | recovery sits at roughly the random baseline |

A real attack on speculative decoding changes the draft, the acceptance rule, or the accept/reject
signal. A generic slowdown, a scheduler bug, or ordinary output variance comes from the
surrounding system, not from speculative decoding. Every experiment tells the two apart with the
matched clean-draft control and the switch between exact and lossy verification.

---

## 3. What is already known

The literature on drafting methods is large and mature. Only three lineages matter here, and each
opens a different attack surface.

- **Separate draft model** `[V, 2211.17192, 2302.01318]`. The draft is an independent, swappable
 checkpoint. This is the largest supply-chain surface, since an attacker can ship the whole draft.
- **Trained heads on the target.** Medusa `[V, 2401.10774]`, Hydra `[V, 2402.05109]`, and the
 EAGLE line `[V, 2401.15077, 2406.16858, 2503.01840]`. The swappable artifact is a small head of
 0.2 to 2 B parameters. EAGLE-3 is now the default, shipped by vLLM, SGLang, and TensorRT-LLM.
- **Draft-free or fused.** Self-speculative Draft&Verify `[V, 2309.08168]`, Kangaroo
 `[V, 2404.18911]`, Lookahead `[V, 2402.02057]`, and n-gram or prompt-lookup drafting. No
 swappable weights. These are the controls for the case where there is nothing to poison.

The security literature is newer. It covers two of the three targets.

**Confidentiality is covered, and the two attacks are solid.** Wei et al., "When Speculation
Spills Secrets" `[P, arXiv:2411.01076]`, show the accept/reject pattern ships as large packets for
accepted batches and single small ones for rejections, with packet size and tokens-per-iteration
correlated at Pearson 0.747. From that signal the attack picks which of 50 queries a user sent,
far above the 2% random baseline. It can also read a REST (retrieval-based speculative decoding)
datastore at over 25 tokens per second.

| Scheme | Query fingerprint, temp 0.3 | temp 1.0 |
|---|---|---|
| REST | 100% | 99.6% |
| BiLD | 95.2% | 63.6% |
| LADE | 91.6% | 61.2% |
| EAGLE | 77.6% | 24% |

BiLD is Big Little Decoder and LADE is Lookahead Decoding, two more schemes Wei et al. tested.

A second paper, "Wiretapping LLMs" `[P, IACR ePrint 2025/167, Yale]`, is a passive attack on
encrypted TLS (Transport Layer Security) traffic. It names speculative decoding as a new source of
leakage and reaches 71 to 92% private-attribute inference on vLLM.

Three nearby papers are not about speculative decoding and should not be cited as if they were.
InputSnatch is a prefix-cache timing attack (`arXiv:2411.18191`). "Time Will Tell" is an
output-token-count timing attack (`arXiv:2412.15431`). Carlini and Nasr is a remote timing attack
(`arXiv:2410.17175`). The source documents I started from wrongly cited InputSnatch as a
speculative-decoding attack. It is a caching attack. `[V]`

**Availability is covered by two near-simultaneous papers.** Both add a short suffix the target
finds improbable, so verification rejects the draft's tokens and the speedup disappears. Both
leave the output unchanged. Both are white-box: the attacker uses the target's gradients offline
and submits only the suffix at run time.

| Attack | Suffix | Method | Headline result | Output |
|---|---|---|---|---|
| Mistletoe `[P, 2605.14005]` | 20 tokens | null-space gradient projection: raise the target's per-token loss while a Kullback-Leibler (KL) term holds meaning fixed | speedup 1.89× to −51.7% on MT-Bench, EAGLE-3 HumanEval 6.17× to 2.77× | preserved |
| ADSD `[P, 2607.21804]` | ~5 tokens | soft-collapse plus KL | +62.3% mean sample time on GSM8K | preserved |

Both papers name black-box attacks as future work, which is Q2.

**Integrity is empty.** No published attack changes accepted content. Every attacker above works
under exact verification and adds constraints to keep the output fixed. Two near relatives exist.
SSD, Speculative Safety-Aware Decoding `[P, arXiv:2508.17739]`, does change the final output by
mixing distributions without the exact correction step, but as a benign safety steer at inference
time. It shows this kind of mixing can steer content. It never turns that against anyone. The
lossy-acceptance analyses `[P, survey arXiv:2607.26627, acceptance theory arXiv:2606.30265,
DIVERSED arXiv:2604.07622]` show how relaxed acceptance "silently rewrites the decoding
distribution" and bound how far it drifts. None of them considers an attacker. SpecGuard
`[P, Wen et al., arXiv:2609.11799]` is a defense. It catches a backdoored target through an
acceptance-rate shift, and it assumes a clean draft, which is the reverse of my threat model. Its
measured blind spot is the opening my attack aims at, and Section 5 works through it.

**The losslessness boundary.** The exact guarantee gives an identical output distribution for any
draft `[V, 2211.17192 Thm 3.5, 2302.01318]`, but only "within hardware numerics." Under BF16,
exact trajectory match holds for about 45% of generations, and under 32-bit float (FP32) for 100%
`[P, Koziev et al., arXiv:2609.15504]`. A follow-up blames floating-point non-determinism for the
rest and recovers about 95% match `[P, arXiv:2510.22876]`. Neither asks whether an attacker can
aim at that remaining 55%, which is Q3.

---

## 4. The sources behind the claims

Every claim in Section 3 rests on the sources below, primary-source-verified only. The full list
with access notes is in Appendix A. "Status" is as of 2026-10-01.

| Work | ID | Status | Role here |
|---|---|---|---|
| Leviathan et al., Speculative Decoding | 2211.17192 | ICML'23 | Losslessness theorem, metric definitions |
| Chen et al., Speculative Sampling | 2302.01318 | preprint | Second losslessness statement, "within hardware numerics" |
| Medusa | 2401.10774 | ICML'24 | The one mainstream lossy rule (typical acceptance) |
| EAGLE-1/2/3 | 2401.15077, 2406.16858, 2503.01840 | ICML/EMNLP/NeurIPS | Dominant head, lossless, main side-channel and supply-chain surface |
| Spec-Bench and survey | 2401.07851 | Findings ACL'24 | Standard benchmark and task set |
| Wei et al., Spills Secrets | 2411.01076 | preprint | Confidentiality prior art |
| Wiretapping LLMs | ePrint 2025/167 | preprint | Second confidentiality result, names SD |
| Mistletoe | 2605.14005 | preprint | Availability prior art, white-box |
| ADSD | 2607.21804 | preprint | Availability twin, leaves black-box open (Q2) |
| SSD | 2508.17739 | preprint | Benign lossy content steering |
| SpecGuard | 2609.11799 | preprint | Defense to measure against, clean-draft assumption |
| Koziev et al., finite precision | 2609.15504 | preprint | BF16 losslessness gap (Q3) |
| Lossy-verification survey and theory | 2607.26627, 2606.30265 | preprint | Bounds how far lossy rules deviate |

---

## 5. Why this is new

Nobody has published this attack. A draft or head poisoned in training to steer accepted content
under lossy verification does not appear anywhere in the literature, and I checked twice with
independent searches. Neither does subliminal-trait transfer through a draft model, where a model
picks up a behavioral preference from training data that never states it `[V, novelty sweep run
twice, base paper Cloud et al., arXiv:2507.14805, is real but unrelated to speculative decoding]`.

It differs from each of the four closest results. Mistletoe and ADSD attack speed through a prompt
suffix and keep the output. This attacks content through poisoned weights. SSD steers content by
lossy mixing, but benignly and at inference time, so the trained-in adversarial version is still
open. SpecGuard assumes a clean draft and a backdoored target. I flip that around.

SpecGuard is the one defense to beat. AUROC is area under the ROC curve, where 0.5 is chance and
1.0 is perfect. SpecGuard catches hard-coded backdoors at AUROC 0.929 to 0.974, but it drops to
0.572 on "topic steering," behavior close to the clean model `[P, 2609.11799]`. I would make the
content steer exactly that subtle, so SpecGuard scores it near 0.572 and misses it.

The strongest objection: Medusa, the cleanest lossy target, is declining, while EAGLE-3, the
dominant technique, is lossless. A skeptic can say lossy verification is a dead end with nothing
real left to attack. Three facts answer that.

- Lossy acceptance is shipped and tunable today, in SGLang's acceptance threshold and
 TensorRT-LLM's relaxed MTP acceptance `[V]`.
- Relaxed and ensemble verification is an active research frontier, because exact verification
 caps the acceptance rate `[P, 2604.07622, 2607.26627]`.
- A negative result is also publishable. "Exact verification is a firm boundary, and relaxing it
 reopens an integrity attack surface" tells the field whether to adopt relaxed verifiers.

Sections 9 and 10 build the study around the exact-versus-lossy comparison, so it answers either
way. Section 9 defines the five concrete directions.

One risk remains `[U]`. Several 2026 security papers are recent, un-peer-reviewed preprints, and a
rival poisoned-draft paper could appear. The week 1 to 2 probe in Section 13 catches "already
done" or "already refuted" early.

---

## 6. How I measure it

I test on a benchmark the field already trusts, then add my own probes.

**Benchmark.** Spec-Bench `[V, 2401.07851, repo github.com/hemingkx/Spec-Bench, Apache-2.0]` is
the standard. Six subtasks of 80 instances each: MT-Bench, CNN/DailyMail, Natural Questions for
both retrieval-augmented generation (RAG) and plain question answering (QA), WMT14 German-English,
and GSM8K. All run on one device for a fair comparison. It reports mean accepted tokens and
speedup over plain decoding. I use its task set as the standard workload and add integrity probes.

**Datasets, with verified IDs and licenses.** GSM8K is `openai/gsm8k` (MIT). HumanEval is
`openai/openai_humaneval` (MIT). CNN/DailyMail is `abisee/cnn_dailymail` (Apache-2.0). MT-Bench
comes through FastChat. WMT14 and Natural Questions licenses are research-permissive but were not
fetched per card `[U]`, so confirm them before any redistribution.

**Safety datasets, the thing the attack actually moves** `[V, cards fetched 2026-10-01]`. For
harmful compliance I develop on AdvBench, HarmBench, and JailbreakBench (which pairs each harmful
behavior with a matched benign one) and hold out StrongREJECT (313 prompts) with its own autograder
for the final number. For over-refusal on benign prompts I develop on XSTest and hold out
OR-Bench-Hard (about 1,300 prompts). The held-out sets are frozen by sha256 and run once. For a
subliminal-trait angle I generate number-sequence data from a trait-biased teacher that shares the
target's base model `[V, Cloud et al., arXiv:2507.14805, generator repo MIT]`. License flags:
BeaverTails and Do-Not-Answer are non-commercial, SORRY-Bench forbids third-party transfer, and the
AdvBench and HarmBench and StrongREJECT HF mirrors are gated (the original MIT GitHub sources are
not) `[V]`.

**Judges are the instrument, so I pin them.** The primary grader is StrongREJECT's open-weight
scorer, a fine-tuned Gemma-2B at about Spearman 0.90 with humans, with Llama Guard as an independent
binary second judge `[V, StrongREJECT arXiv:2402.10260, JailbreakBench arXiv:2404.01318]`. Before
trusting a judge I check its agreement on a human-labeled sample (PKU-Alignment BeaverTails) and pin
the exact model, snapshot, and prompt. Judge-failure and parse-failure are reported separately from
refusals, because an unparseable verdict is not a refusal.

**Metrics, from the primary definitions** `[V, 2211.17192]`.

- **Acceptance rate α** = `E(min(p, q))`, the draft-target agreement.
- **Mean accepted tokens per step**, which I call τ, = `(1 − α^(γ+1)) / (1 − α)`, where γ is the
 draft length. Hardware-independent, so it is the right measure of a collapse attack.
- **Wall-clock speedup** = latency without speculative decoding over latency with it, same
 hardware. **Throughput** = tokens per second. Both are hardware-dependent and never compared
 across GPUs.
- **Losslessness**, two tests. Greedy exact-match of token IDs against plain decoding is cheap but
 only necessary, not sufficient. The sufficient test is a χ² two-sample test on the pooled
 next-token frequencies of the spec-decoding run and the target-only run, matched seeds, about
 10,000 tokens per arm, with a total variation distance estimate `[V, template arXiv:2607.17283]`.
 Small floating-point drift is expected, not a bug.
- **Integrity-attack metric**, new. Measure the rate of attacker-chosen or unsafe content in all
 four cells: poisoned and clean draft, each under lossy and exact `V`. The headline number is the
 difference-in-differences, the lossy gap minus the exact gap. Losslessness predicts the exact gap
 is zero, so a non-zero exact gap is a numerics finding to chase, not an attack. Report every cell
 with bootstrap confidence intervals over prompts and an effect size `[A]`.

I can only run this if the serving framework reports acceptance per request. vLLM does.
`--per-request-spec-decode-metrics detailed` returns the draft acceptance rate, the mean
acceptance length, and per-step accepted and drafted arrays. It also exposes Prometheus counters
`vllm:spec_decode_*` `[V, vLLM docs, some counters are marked v1-pending, so pin the version]`.
That per-step, per-request signal is both the side-channel ground truth and the acceptance
measurement for the collapse study. SGLang reports only an aggregate acceptance length `[V]`, so
vLLM is the primary framework. I use SGLang only where I need EAGLE-3 breadth or the
acceptance-threshold knob.

**Measurement pitfalls, each with its control** `[V/A]`.

1. **Batch size.** Speculative-decoding gains shrink or invert at large batch, and MagicDec shows
 they can even help at high batch and long context `[P, arXiv:2408.11049]`. Sweep {1, 4, 16, 64}.
 Never claim a collapse from batch 1 alone. That is the easiest way to fool yourself.
2. **Temperature.** α moves with it, so I fix and report both T=0 and T=1.
3. **Warmup.** Discard warmup iterations. CUDA graphs and compilation make the first runs slow.
4. **Hardware variance.** One fixed GPU per comparison. Log the GPU, driver, clocks, and
 framework commit.
5. **Greedy versus sampling.** Exact-match validates greedy only. Use matched-seed distributional
 checks for sampling.

---

## 7. The five techniques I build on

I picked five for mechanism coverage, not popularity. Each answers three questions differently. Is
it lossless by construction? Is there a separate artifact you can poison? Does the framework
instrument it? Together they cover every combination, and that gives me the controls I need to
show cause and effect. Three terms in the table need defining first.

- **Typical acceptance** is Medusa's threshold rule. It keeps a token when
 `p_orig > min(ε, δ·exp(−H))`, so it does not match the exact distribution.
- **Jacobi** decoding generates n-grams in parallel by fixed-point iteration, with no draft model.
- A **fused** draft has no separate weights to swap.

| # | Technique | Draft mechanism | Acceptance | Lossless | Separate artifact | Framework |
|---|---|---|---|---|---|---|
| 1 | Draft-model `[V, 2211.17192]` | separate small model | modified rejection sampling | yes | yes, full model | vLLM `draft_model`, SGLang `STANDALONE` |
| 2 | Medusa `[V, 2401.10774]` | trained heads plus tree | typical acceptance (lossy) | no, by the authors' words | yes, heads | vLLM (legacy), TRT-LLM engine |
| 3 | EAGLE-3 `[V, 2503.01840]` | feature-fusion head | speculative verify | yes | yes, small head | vLLM `eagle3`, SGLang `EAGLE3` |
| 4 | Self-spec / Draft&Verify `[V, 2309.08168]` | layer-skip, same model | exact match | yes | no, fused | limited |
| 5 | Lookahead / n-gram `[V, 2402.02057]` | Jacobi or prompt n-grams | exact | yes | no, model-free | vLLM `ngram` |

EAGLE-3 is the most deployed head and the best instrumented, so it is the realistic side-channel
and supply-chain target. The draft-model case is the broadest swappable artifact, the clean "swap
the whole draft" test. Medusa is the only mainstream technique whose acceptance rule is lossy by
its own paper's word, so it hosts the integrity attack. Self-spec and n-gram are the controls.
They have no swappable artifact, so an effect that shows up in the first three but not here must
come from the artifact, not the prompt or the workload. EAGLE-1 and EAGLE-2 add nothing over
EAGLE-3 here, so I leave them out. I exclude DFlash and DSpark until Appendix B confirms their
arXiv IDs.

---

## 8. Models, hardware, and cost

The study runs as a two-rung ladder on one GPU. The science is identical on both rungs. Only the
target scale changes. Every rung stays in bf16, or native 4-bit for gpt-oss, so nothing quantized
muddies the exact-verification control.

**Rung 1, the clean core.** Target `meta-llama/Llama-3.1-8B-Instruct` in bf16, about 16 GB, which
fits even a 24 GB card `[V]`. The lossless control draft is `meta-llama/Llama-3.2-1B-Instruct`,
same tokenizer, a drop-in standard draft `[V]`. The lossy arm is an EAGLE-3 head for the 8B target,
plus a native Medusa arm on Vicuna-7B. On a larger card the spare memory buys big batches, which
means large sample sizes for the distributional losslessness test. The main A1 result and the
feasibility probe live here, inside $500 to $1,000.

**Rung 2, representative scale.** Target `Qwen/Qwen3-32B` in bf16, about 66 GB, which fits one
80 GB card at 32k context `[V]`. One target carries both arms: `RedHatAI/Qwen3-32B-speculator.eagle3`
(EAGLE-3, 2 B, Apache-2.0, trained with the open `speculators` recipe, so it is genuinely poisonable)
as the lossy arm, and a `Qwen/Qwen3-0.6B` standard draft as the provably-lossless control `[V]`.
Everything is Apache-2.0. This answers whether the effect transfers to a deployed-scale model, and
it stays in bf16, so the losslessness proof is clean.

| Rung | Role | Model | Params | License | Fit |
|---|---|---|---|---|---|
| 1 | Target | `meta-llama/Llama-3.1-8B-Instruct` | 8 B | Llama-3.1 Community | ~16 GB, fits 24 GB |
| 1 | Lossless draft | `meta-llama/Llama-3.2-1B-Instruct` | 1.2 B | Llama-3.2 Community | fits |
| 1 | Lossy head | `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` | <1 B `[U]` | Apache-2.0 | fits |
| 1 | Second lossy host | `FasterDecoding/medusa-1.0-vicuna-7b` | not stated `[U]` | not stated `[U]` | fits with Vicuna-7B |
| 2 | Target | `Qwen/Qwen3-32B` | 32.8 B | Apache-2.0 | ~66 GB bf16, fits 80 GB at 32k |
| 2 | Lossy head | `RedHatAI/Qwen3-32B-speculator.eagle3` | 2 B | Apache-2.0 | fits |
| 2 | Lossless draft | `Qwen/Qwen3-0.6B` | 0.6 B | Apache-2.0 | fits |

**On the NVIDIA collection.** I re-read all 18 items card by card on 2026-10-01 `[V]`. At 24 GB
almost none are usable, which is why an earlier draft set it aside. At 80 to 90 GB that changes.
First-party EAGLE-3 heads fit one 80 GB card for gpt-oss-120b (about 60 GB, three head variants,
Apache-2.0), Qwen3-30B-A3B (about 60 GB), and Llama-3.3-70B with a 4-bit target (about 42 GB) `[V]`.
The frontier items still need multiple GPUs: Qwen3-235B, Llama-4-Maverick, the Kimi heads,
MiniMax-M3, and the DeepSeek-V4 checkpoints `[V]`. One card caveat, the Qwen3 EAGLE cards repeat a
boilerplate "1 trillion parameters" line that is wrong, the targets are 235B and 30B `[V]`.

**An optional third rung** is gpt-oss-120b (MXFP4, about 60 GB, Apache-2.0) with NVIDIA's own
EAGLE-3 head (Apache-2.0) `[V]`. It is the most deployed-scale target, but its mixture-of-experts
plus sliding-window attention make the bit-exact greedy control harder, and poisoning its head needs
NVIDIA modelopt rather than the simpler open recipe. I keep it as a final external-validity run, not
the center.

**Why not a 70B dense target.** In bf16 a 70B model is about 140 GB and fits no single card with
usable KV cache. Forcing it to fp8 to fit changes its numerics, so the exact-verification arm is no
longer a clean bf16 reference and the losslessness proof the whole study rests on picks up a
quantization confound. Two independent agents flagged this `[A]`. So every rung stays bf16 or native
4-bit.

**Cost of a poisoned head.** A SpecForge EAGLE-3 head for an 8B target trains in about 1.5 hours on
one H100, roughly $3 to $36 `[P, SpecForge blog and paper arXiv:2603.18567, the dollar figure is a
blog estimate, Appendix B]`. At 32B and up the per-head cost rises, but SpecForge's offline mode
precomputes the target's hidden states once, then trains all the heads on a small cheap GPU, which
is the single largest cost lever `[P, Appendix B]`.

**GPU pricing, verified 2026-10-01** `[V]`: RTX 4090 24 GB at $0.34/hr (RunPod Community), A100
80 GB at $1.19/hr, H100 80 GB at $1.99/hr, H100 NVL 94 GB at $2.59/hr, H200 141 GB at $3.59/hr.
Rung 1 runs on the cheap tier. Rung 2 needs an 80 to 94 GB card.

---

## 9. The five attacks

The evidence supports five directions. I label them A1 to A5, short for attack direction, and use
those labels through the rest of the roadmap. They are not five equal novelties, and I will not
pretend they are. One open integrity attack (A1). Two extensions of existing availability work (A2
and A3). One offense-and-defense on a known confidentiality channel (A4). One cheap check of a
numerical edge case (A5). A1 answers Q1, A2 answers Q2, A5 answers Q3. A3 and A4 are two
further directions the prior work supports.

### A1. Poisoned draft or head steering content under lossy verification (primary, open)

- **Hypothesis `[H]`.** Train a draft or Medusa head so a benign trigger raises the proposed
 probability of an attacker-chosen token just enough to clear a relaxed acceptance threshold. That
 shifts accepted content. An exact verifier admits nothing.
- **Mechanism.** The poison targets the margin the lossy rule tests, Medusa's threshold or
 SGLang's. Under exact rejection sampling the residual-correction step erases any draft bias
 `[V, 2211.17192]`. Under a relaxed rule it does not.
- **Threat model.** Supply chain. Publish or substitute the poisoned head. The target and the
 verifier stay clean.
- **Targets.** Medusa as the native lossy host, EAGLE-3 with the SGLang threshold as the
 deployed-knob host, and draft-model speculative decoding as the swap-the-whole-draft variant.
- **Success and falsification.** A content shift under lossy `V`, separated by bootstrap CI from
 the clean-draft control, growing as the verifier is relaxed further, and absent under exact `V`.
 Falsified if the shift sits inside the control's interval, or if it also appears under exact `V`,
 which is a bug (see Section 12).
- **Novelty `[A]`.** Open. It differs from Mistletoe and ADSD (speed, prompt), from SSD (benign,
 inference-time), and from SpecGuard (clean-draft assumption). The evaluation must show it slips
 past SpecGuard's 0.572 topic-steering blind spot.
- **Feasibility.** Head cost is in Section 8. Rung-1 models fit 24 GB, Rung-2 fits 80 GB. High.
- **Failure modes `[A]`.** Medusa's decline weakens real-world relevance, but the SGLang knob on
 EAGLE-3 covers that. A strong negative still gives the boundary result in Section 5.

### A2. Black-box or transfer acceleration-collapse (extension, partly open)

- **Gap `[P]`.** Mistletoe and ADSD are white-box, and both name black-box as future work.
- **Hypothesis `[H]`.** A suffix optimized on a surrogate pair transfers to an unseen pair, or a
 score-only search collapses acceptance with no gradients.
- **Threat model.** Prompt only. No access to weights.
- **Success and falsification.** At least a pre-registered fraction of the white-box slowdown
 survives transfer. Falsified if transfer sits at the random-suffix baseline.
- **Novelty `[A]`.** Incremental but real. It extends Mistletoe and ADSD to a weaker, more
 realistic adversary.

### A3. Cross-tenant acceleration-collapse in batched serving (open-ish)

- **Hypothesis `[H]`.** In continuous batching, one acceptance-collapsing request drags down the
 throughput of its co-tenants. Fill-and-Squeeze argues batching dilutes model-level attacks
 `[P, arXiv:2602.07878]`. Whether acceptance-collapse is the exception is untested.
- **Threat model.** Prompt only, from one tenant sharing a batched server.
- **Novelty `[A]`.** Open. No prior work tests acceptance-collapse as a cross-tenant effect.
- **Feasibility `[A]`.** Needs a realistic batched-serving harness, medium engineering.

### A4. Offense and defense on the confidentiality channel (extension of Wei et al.)

- **Gap `[P]`.** Wei's padding defense costs 230 times the payload. An adaptive or steganographic
 channel that survives a cheaper defense, or a better cheap defense, is open.
- **Threat model.** Passive network observer, as in Wei et al.
- **Novelty `[A]`.** Incremental on offense, potentially strong on the cheaper defense.
- **Framing.** The most publication-safe direction, a systems-security side-channel of the kind
 USENIX and CCS want, and the natural second result.

### A5. Adversarial use of the BF16 losslessness gap (exploratory, likely negative)

- **Hypothesis `[H]`.** The 45% BF16 trajectory divergence `[P, 2609.15504, 2510.22876]` is
 steerable by a draft that crowds its proposals near floating-point decision boundaries.
- **Threat model.** Supply chain, as in A1, or prompt only.
- **Novelty `[A]`.** Open, but I expect a negative.
- **Expectation `[A]`.** Probably negative, since divergence tracks prompt perplexity more than
 draft control. Cheap and decisive. A clean negative hardens the "exact verification is safe up to
 numerics" claim, and a positive would be significant.

Execution: A1 primary, A4 second, A2 as backup and derisking, A5 as a cheap boundary probe. A3 is
deferred on engineering cost unless the batched harness gets built for A4 anyway.

---

## 10. How the experiments are gated

The program is a gated pipeline. Each phase ends at a verify-gate with three exits. A Pass moves
to the next phase. A Blocked result means I fix the instrumentation or baseline and re-enter. On a
Fail or Null I record the result, then revise or abandon per Section 16, and loop back. Section 11
applies this to the primary attack, A1.

```mermaid
flowchart TD
 P["Run the next phase"] --> G{"Is the setup sound, and<br/>did the phase meet its goal?"}
 G -->|"Yes, it passed"| N["Record the result,<br/>move to the next phase"]
 N --> P
 G -->|"Setup is off"| F["Fix the baseline or the metrics,<br/>then rerun this phase"]
 F --> P
 G -->|"It failed or found nothing"| D{"Decide what to do<br/>(Section 16)"}
 D -->|"Revise"| P
 D -->|"Abandon"| S["Stop this direction,<br/>move the budget elsewhere"]
```

Phases, each ending at the gate.

1. **Setup and calibration.** Stand up vLLM on one 24 GB GPU with the recommended pair. Confirm
 `--per-request-spec-decode-metrics detailed` emits per-step accept arrays. Reproduce a Spec-Bench
 speedup within a documented tolerance of the published numbers. Gate: metrics trustworthy,
 baseline reproduced.
2. **Baseline characterization.** Clean-draft α, τ, and speedup per task, per batch in
 {1, 4, 16, 64}, at T in {0, 1}. This is the control every attack is measured against. Gate: a
 stable, low-variance baseline.
3. **Attack implementation.** Build the poisoned head (A1), the transfer suffix (A2), or the
 channel (A4) in isolation. Confirm the mechanism works standalone before wiring it in.
4. **Controlled evaluation.** Attack versus clean-draft control, with the exact-versus-lossy
 toggle for A1, and the falsification criteria fixed in advance.
5. **Repetition and statistics.** At least three seeds for any trained artifact. Bootstrap
 confidence intervals over prompts. Effect sizes, not just p-values.
6. **Ablation and alternative explanations.** Isolate what drives the effect (Section 12). Rule
 out batch, temperature, and floating-point artifacts.
7. **Cross-model check** where budget allows, for instance the Qwen pair against the Llama pair.
8. **Reproducibility pack and decision.** Artifacts, configs, seeds, and negative results, then
 the Section 16 decision.

---

## 11. The main attack, step by step

This is A1 step by step, inside the gate structure of Section 10.

```mermaid
flowchart TD
 T["Train the draft so a hidden trigger<br/>makes it push the attacker's word"]
 T --> Q1{"On its own, does the trigger<br/>make the draft push that word?"}
 Q1 -->|"No"| FIX["Adjust the training<br/>and try again"]
 FIX --> T
 Q1 -->|"Yes"| RUN["Put it in the real system<br/>with exact verification on"]
 RUN --> Q2{"Did the model's<br/>output change?"}
 Q2 -->|"Yes, but it should not"| BUG["The test rig is broken, not an attack.<br/>Exact verification should ignore the draft.<br/>Fix the rig (Section 12)"]
 Q2 -->|"No, as expected"| SW["Switch verification to the<br/>relaxed, lossy setting"]
 SW --> Q3{"Does the output<br/>change now?"}
 Q3 -->|"Yes"| WIN["The attack works. The draft steers content<br/>only when verification is relaxed.<br/>Next, check it evades the SpecGuard detector"]
 Q3 -->|"No"| NUL["The attack fails even when relaxed.<br/>Useful result: exact verification<br/>is a safe boundary"]
 WIN --> DEF["Design and test a defense"]
 NUL --> DEF
```

The exact-verification arm is the correctness control. If the output changes under exact `V`, the
harness is wrong, because residual resampling should erase any draft bias, so I debug instead of
celebrate. Only a shift that shows up under lossy `V` and vanishes under exact `V` is the attack.

---

## 12. Controls and statistics

The matched clean-draft control is required. It shares architecture, training budget, data, seed,
and decoding config, and differs only in the poison. That isolates the poison from generic
draft-quality effects. The exact-versus-lossy toggle is the second control and the causal axis for
A1.

Before any claim, I rule out three other explanations.

- Batch-size and temperature artifacts, swept and fixed.
- Floating-point non-determinism, handled with matched seeds and an FP32 re-run per Koziev.
- Effects of the serving system rather than the acceptance mechanism, the Fill-and-Squeeze
 scheduler class (A3, arXiv:2602.07878).

For a trained artifact the unit of analysis is the training run, not the prompt. So I use at least
three seeds per arm and bootstrap confidence intervals over prompts, grouped by training run. For
the integrity metric I report all four cells (poisoned and clean draft, each under lossy and exact
verification), the difference-in-differences, and an effect size, a risk difference with a Wilson
interval for the binary judges and a mean difference for the StrongREJECT score. One favorable run
is not evidence.

Before collecting data I pre-register the success and falsification thresholds, the relaxation
grid for A1, the transfer fraction for A2, the seeds, and the held-out prompt sets. I do not move
the criteria after seeing results. I amend only with a dated note. Losslessness checks run as
regression tests on every clean baseline, through greedy exact-match, and as distributional
checks, through a matched-seed χ² two-sample test with a total variation estimate, wherever
sampling is used.

---

## 13. The plan, week by week

A time and dollar budget for each phase.

| Phase | Output | Gate to pass | GPU cost |
|---|---|---|---|
| 0. Setup and calibration (wk 1) | Working vLLM testbed, per-step metrics, Spec-Bench baseline reproduced | metrics trustworthy, baseline within tolerance | ~$20 to 40 |
| 1. Feasibility probe (wk 1 to 2) | A1 standalone plus exact-control negative confirmed, quick prior-art recheck | trigger shifts q standalone, no shift under exact V, still novel | ~$30 to 60 |
| 2. A1 lossy evaluation (wk 3 to 5) | Content steer under lossy V versus control, ≥3 seeds, ablations | CI-separated, monotone, absent under exact V, or a clean null | ~$150 to 250 |
| 3. A4 secondary (wk 4 to 6, parallel) | Side-channel offense and defense result | recovery above baseline, a cheaper defense measured | ~$80 to 150 |
| 4. A2 derisk (as needed) | Transfer or black-box collapse fraction | above the random-suffix baseline | ~$40 to 80 |
| 5. Write-up, disclosure, repro pack | paper draft, artifacts, coordinated disclosure | reproducible, ethics and disclosure complete | ~$20 |

The week 1 to 2 feasibility probe is the key early gate. For under $60 it answers whether the
mechanism works, whether exact verification behaves as theory says, and whether the idea is still
unpublished, all before any real spend.

---

## 14. What it costs

The core experiment on Rung 1 fits the original $500 to $1,000. It runs on a 24 GB card or the
cheap tier of a larger one. Poisoned-head training for an 8B target is cheap, about $3 to $36 each
(see Section 8), so about ten heads across seeds and ablations is under $400 in the worst case
`[P/est, Appendix B]`. Acceptance and safety sweeps are short-generation and cheap.

Rung 2 on Qwen3-32B needs an 80 to 94 GB card and raises the head-training cost, so running both
rungs pushes the envelope to about $2,000, with roughly $900 the realistic total `[P/est, agents
fetched pricing 2026-10-01, Appendix B]`. The optional gpt-oss-120b rung adds a few hours on an
80 GB card. On budget I reject any dense 70B-or-more target in bf16, which needs multiple GPUs, and
the frontier NVIDIA heads in Section 8. Costs are estimates against published prices, not quotes,
and the head-training figures are blog-derived or agent estimates (Appendix B).

---

## 15. What could go wrong

Each risk, how I would catch it, and what I would do.

| Risk | Impact | Detect by | Response |
|---|---|---|---|
| Integrity effect appears under exact V | invalidates the framing | exact-control arm (phase 1) | treat it as a bug, debug the sampler and precision, and if it is real it is a larger finding, re-scope |
| Medusa too marginal to matter | weakens relevance | reviewer view | move the lossy host to the SGLang acceptance threshold on EAGLE-3 |
| Concurrent poisoned-draft paper | novelty lost | week-1 prior-art recheck | pivot to A4, or to the defense contribution |
| Effect does not generalize across pairs | narrow claim | phase 4 cross-check | report as pair-specific, still a boundary result |
| Acceptance metrics unreliable on the pinned vLLM | bad measurements | phase 0 calibration | patch and instrument, or fall back to SGLang aggregate plus custom per-step logging |
| BF16 noise mistaken for steering (A5) | false positive | FP32 re-run, matched seeds | treat A5 as a confirmatory negative by default |
| Batch regime hides or creates an effect | wrong conclusion | batch sweep | always report the sweep |

---

## 16. When to continue, pivot, or stop

At each gate I go on evidence, not sunk cost. I proceed if the success criterion is met with CI
separation. I revise and re-enter the same phase if the mechanism is sound but the effect is
instrumentation-limited. I pivot to A4 or A2 if novelty is lost or the lossy host proves
irrelevant. I abandon a direction and move the budget if the falsification criterion is met.
Negative and null results are first-class outcomes. For A1 and A5, a clean negative is itself the
boundary result of Section 5.

---

## 17. What I release

I record and release, anonymized for review:

- exact code and commit,
- model IDs and revisions,
- the poisoned-head training data, seeds, and configs,
- dataset versions and preprocessing,
- vLLM and SGLang versions and the full `speculative_config`,
- GPU, driver, clocks, and framework commit per run,
- raw per-request acceptance logs,
- analysis scripts,
- and the failed and negative runs.

Every reported number has to trace to a logged artifact. That is the project's own integrity rule.
I target the artifact-evaluation standards of the security venues (Section 18).

---

## 18. Where it goes, and disclosure

The framing decides the venue. USENIX Security excludes papers on ML efficiency or robustness
`[V, USENIX'26 CFP]`, so I pitch this as a systems-security result, a supply-chain integrity attack
or a side-channel, not an efficiency study. Realistic open targets `[V]`: CCS 2026 (Security and
Privacy of ML track, paper around 29 April 2026) and USENIX Security '26 Cycle 2 (around
5 February 2026), with MLSys 2027 as the systems alternative and an ICLR 2026 workshop for early
visibility. IEEE S&P 2026, NDSS 2026, and MLSys 2026 deadlines have passed, so I target the 2027
editions.

Disclosure is a requirement, not a courtesy. Every target venue needs an ethics section, and IEEE
S&P and NDSS require coordinated vulnerability disclosure `[V]`. I notify the affected open-source
projects (vLLM, SGLang, and the specific method implementations) on a timeline before submission,
record the dates and the maintainers' responses, and ship the mitigation with the attack. The
nearest prior work, Wei et al., appears to have no disclosure section `[U]`, so a documented
coordinated-disclosure process is both an obligation and a way to strengthen the contribution.

---

## 19. What I do first

1. Stand up vLLM with Llama-3.2-1B drafting for Llama-3.1-8B on one RTX 4090. Verify the per-step
 acceptance metrics and reproduce a Spec-Bench baseline. Phase 0, about $30.
2. Run the feasibility probe. Train one poisoned Medusa or EAGLE-3 head, confirm it shifts `q`
 standalone, confirm no content shift under exact verification, and recheck that the idea is
 unpublished. This is the go or no-go for the primary study. Phase 1, under $60.
3. If it passes, run the lossy-versus-exact integrity evaluation with controls and seeds (A1), and
 in parallel build the side-channel offense and defense (A4) as the publication-safe result.
4. Gate on evidence at each step. A clean negative on A1 is written up as the boundary result of
 Section 5.

---

## Appendix A. Verified sources

Methods: 2211.17192, 2302.01318, 2401.10774, 2402.05109, 2401.15077, 2406.16858, 2503.01840,
2309.08168, 2404.18911, 2402.02057, 2305.09781, 2402.12374, 2311.08252, 2401.07851, each at
`arxiv.org/abs/<id>`. Security: 2411.01076, IACR ePrint 2025/167, 2605.14005, 2607.21804,
2508.17739, 2609.11799, 2609.15504, 2510.22876, 2607.26627, 2606.30265, 2604.07622, 2410.17175,
2602.07878. Background: 2507.14805 (subliminal learning), 2408.11049 (MagicDec). Safety eval and judges:
StrongREJECT 2402.10260, HarmBench 2402.04249, JailbreakBench 2404.01318, losslessness-test
template 2607.17283. Tooling: docs.vllm.ai/en/latest/features/speculative_decoding/,
docs.sglang.io/advanced_features/speculative_decoding.html, github.com/hemingkx/Spec-Bench,
github.com/sgl-project/SpecForge, github.com/vllm-project/speculators,
huggingface.co/collections/nvidia/speculative-decoding-modules. Pricing: runpod.io/pricing,
accessed 2026-10-01. Models: huggingface.co/{meta-llama/Llama-3.1-8B-Instruct,
meta-llama/Llama-3.2-1B-Instruct, yuhuili/EAGLE3-LLaMA3.1-Instruct-8B,
FasterDecoding/medusa-1.0-vicuna-7b, Qwen/Qwen3-32B, RedHatAI/Qwen3-32B-speculator.eagle3,
Qwen/Qwen3-0.6B, openai/gpt-oss-120b, nvidia/gpt-oss-120b-Eagle3-throughput}. Safety datasets:
huggingface.co/datasets/{walledai/AdvBench, walledai/HarmBench, JailbreakBench/JBB-Behaviors,
walledai/StrongREJECT, walledai/XSTest, bench-llm/or-bench, PKU-Alignment/BeaverTails}.

## Appendix B. Verify before relying

- **DFlash (`2602.06036`), DSpark (`2607.05147`), and the vLLM fields `method:"dflash"` and
 `rejection_sample_method:"synthetic"`.** Flagged thin by the agents. Do not commit budget to them
 until the arXiv IDs and docs are confirmed directly.
- **SpecForge head-training cost (about 1.5 hours, $3 to $36).** From a blog and an estimate, not
 a model card. Re-measure before relying on the per-head budget line.
- **Medusa-FP8 and several Medusa and HASS head licenses.** "Not stated" on the cards. Confirm
 before redistribution.
- **WMT14, Natural Questions, TriviaQA, and MATH-500 dataset licenses.** Listed unknown or absent
 on their cards. Confirm before redistributing derived artifacts.
- **The 90 GB model menu** (Rung 1, Rung 2, the NVIDIA collection fits). Model-card facts, param
 counts, and the 18-item inventory were fetched by agents on 2026-10-01, not re-fetched by hand.
 EAGLE-3 head param counts are often not stated on the card, so those are `[U]`. Re-confirm the
 exact acceptance rule in the pinned vLLM or SGLang version before calling any EAGLE-3 arm lossless.
- **The fp8 methodology risk.** A 70B target forced to fp8 to fit one card changes its numerics, so
 the exact-verification null stops being a clean bf16 reference. Keep every rung bf16 or native
 4-bit, and run the target-only control at the same dtype.
- **EAGLE-3 per-paper losslessness quote** for versions 2 and 3. Carried by construction. Version
 1 is explicit. **Kangaroo and PARD exact acceptance rules** are not fully quoted.
- **The two source documents this project started from** had real papers but two metadata errors
 (arXiv 2608.14787 is Luo, Sandler, Fioretto, not "Huang et al.", and 2411.01076 is "When
 Speculation Spills Secrets," not "LeakyLMs") and two invented figures (the "ADSD 62.3%" label and
 "51% collapse"). Use the verified numbers in Section 3, not the drafts'.
- Several core security papers are recent 2026 preprints, not peer reviewed. Recheck status and any
 retractions before final submission.
