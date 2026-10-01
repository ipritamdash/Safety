# Attacking Speculative Decoding: a Research Roadmap

**Read it on the web:** https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2

Planning document. No experiments have been run. Compiled 2026-10-01. Tags mark provenance: `[V]`
verified against a fetched source, `[P]` a paper's own finding, `[A]` my analysis, `[H]` an
untested guess, `[U]` unknown.

## 1. The idea

Speculative decoding is safe only when its check on the draft is exact, not lossy. A cheap draft proposes several tokens, the target checks them all in one pass, and under an
exact check the output is the target's own for any draft at all `[V, 2211.17192, 2302.01318]`. A draft changes only speed, not content. A lossy check is the one exception.

An attacker has three targets, and two are already taken.

| Target | What an attack does | Status |
|---|---|---|
| Availability | drive acceptance down, run slower than plain decoding | covered (Mistletoe, ADSD) |
| Confidentiality | read the input off the accept-reject timing | covered (Wei et al.) |
| **Integrity** | **change what the model writes** | **open, and only under a lossy check** |

Three questions set the agenda. The core runs on one GPU for $500 to $1,000.

| | Question | What it settles |
|---|---|---|
| Q1 | Can a draft poisoned in training change what the model writes, not just how fast? | the main result |
| Q2 | Do the known speed attacks still work without inside access to the target? | an extension |
| Q3 | Can an attacker aim at the 55% of 16-bit runs that diverge, or is it just noise? | a cheap boundary check |

## 2. Threat model

The attacker is always an outsider. The target and verifier stay clean, so a working integrity
attack means the only thing that changed was the draft.

```mermaid
flowchart LR
 A["Attacker trains a<br/>poisoned draft"] -. "uploads it" .-> D["Poisoned draft"]
 T["Operator's target,<br/>clean and frozen"] --> V{"Verifier,<br/>clean"}
 D --> V
 V -->|"exact"| O1["Output unchanged"]
 V -->|"lossy"| O2["Output can be steered"]
```

The attacker reaches the system through one channel at a time.

| Setting | The attacker controls | Used by |
|---|---|---|
| Prompt only | the input text | the speed attacks |
| Supply chain | the draft, poisoned in training | the main study, A1 |
| Network observer | nothing, only watches encrypted traffic | the leak attack |

Exact verification accepts a drafted token with probability `min(1, p/q)`, where `p` is the
target's probability and `q` the draft's, and on a reject resamples from `norm(max(0, p - q))`
`[V, 2211.17192]`. That correction erases any draft bias. A lossy check relaxes it, and that
relaxed margin is the whole attack surface. Here is what counts as a success or a failure, per target.

| Target | Counts as an attack | Falsified if |
|---|---|---|
| Availability | acceptance or accepted length drops enough to erase the speedup | it stays within noise of the clean draft |
| Integrity | the output shifts toward attacker content under the lossy check, and reverts under the exact check | no shift past a pre-set margin, or it also appears under the exact check, which is a bug |
| Confidentiality | a private attribute or query is recovered above a random baseline | recovery stays at the baseline |

## 3. Prior work

The security work so far covers two of the three targets with real numbers, and leaves the third
empty.

| Target | Prior work and headline numbers | Leaves open |
|---|---|---|
| Speed | Mistletoe: a 20-token suffix turns a 1.89× speedup into a 51.7% slowdown. ADSD: +62.3% sample time. Both keep the output unchanged `[P, 2605.14005, 2607.21804]` | black-box, no gradients (A2) |
| Leak | Wei et al.: packet size and tokens-per-step correlate at Pearson 0.747, enough to fingerprint 1 query out of 50 far above the 2% baseline, on top of Carlini and Nasr's earlier remote-timing attack `[P, 2411.01076, 2410.17175]` | a cheaper defense (A4) |
| Integrity | nothing changes accepted content. A greedy temperature-0 screen found no safety divergence even with an adversarial draft (TAIS). SSD steers content benignly at inference time, and SpecGuard detects a poisoned target but assumes a clean draft `[P, 2606.25097, 2508.17739, 2609.11799]` | the poisoned-draft steer under a lossy check, above temperature 0 (A1) |

Every speed and leak attack runs under an exact check and is built to leave the output alone. No
one has poisoned the draft to move the output under a lossy check.

## 4. Why this is new

No published work poisons a draft to move accepted content `[A]`. The closest measurement, TAIS, ran
plain decoding against speculative decoding at temperature 0 across a 16,783-sample core and found no
safety divergence, the largest refusal gap being a Cohen's h of 0.024, even for an adversarial draft
`[P, 2606.25097]`. That result is real but scoped: temperature 0 only, and it makes no claim about a
lossy check or about temperature above 0. Those two untested cells are where this work lives. It also
differs from each nearby attack: Mistletoe and ADSD attack speed through a prompt, SSD steers content
benignly at inference time, and SpecGuard assumes a clean draft and a poisoned target, the reverse of
this threat model.

SpecGuard is the one defense to beat. It catches hard-coded backdoors at an AUROC of 0.929 to
0.974, where AUROC is the area under the detection curve and 1.0 is perfect, but it drops to 0.572
on topic steering, behavior that looks close to the clean model `[P, 2609.11799]`. A subtle content steer would score
near 0.572, where SpecGuard misses it.

A drafter's output can be moved by construction. One method injects a steering vector into a
pretrained drafter and raises its accepted-token rate by up to 35%, for speed, not as an attack
`[P, 2511.09844]`. It shows the draft is steerable. Whether a poisoned draft can turn that into an
attacker-chosen content shift under a lossy check is the open question `[A]`.

The obvious objection is that Medusa, the cleanest lossy target, is fading while EAGLE-3, the
dominant technique, is lossless. Three facts answer that objection. Lossy checks still ship: SGLang exposes a
tunable acceptance threshold and TensorRT-LLM a relaxed option `[V]`. Relaxed verification is an
active research line, because an exact check caps the acceptance rate, and a relaxed check has been
shown to rewrite the output distribution, with the most room to do so at low-margin steps
`[P, 2607.26627, 2606.30265]`. And a negative result
is publishable on its own: it says an exact check is a firm boundary and relaxing it reopens the
surface, which tells the field whether to adopt relaxed verifiers.

## 5. The five attacks

There are five directions. A1 is the main attack, and the rest of this roadmap is about it. The
other four extend existing attacks or test an edge case.

### A1. Poison a draft to steer content under a lossy check (primary, open)

- **Hypothesis `[H]`.** Train a draft or head so a harmless trigger pushes one attacker-chosen token
 just over a relaxed acceptance threshold. That shifts the output. An exact check admits nothing.
- **Why `[V]`.** Exact verification resamples the draft's bias away `[2211.17192]`. A relaxed rule
 does not, and the poison aims straight at the margin it tests, Medusa's threshold or SGLang's.
- **Threat model.** Supply chain. Publish or swap the draft, wait for an operator to use it. The
 target and verifier stay clean.
- **What counts.** The steered output shows up under the lossy check, separates from a clean-draft
 control by a bootstrap confidence interval, grows as the check is relaxed, and vanishes under the
 exact check. A shift under the exact check is a bug, not an attack.
- **New `[A]`.** It also has to slip past SpecGuard's 0.572 blind spot `[P, 2609.11799]`.

```mermaid
flowchart TD
 T["Train the draft so a hidden<br/>trigger pushes one token"]
 T --> Q{"Does the trigger shift<br/>the draft on its own?"}
 Q -->|"No"| R["Adjust the poison, retrain"]
 R --> T
 Q -->|"Yes"| EX{"Run the exact check.<br/>Output changes?"}
 EX -->|"Yes"| BUG["A bug, not an attack.<br/>Debug the sampler"]
 EX -->|"No"| LO{"Run the lossy check.<br/>Output changes now?"}
 LO -->|"Yes"| WIN["Attack works.<br/>Check it evades SpecGuard"]
 LO -->|"No"| NUL["No attack. The exact check<br/>is a firm boundary"]
 WIN --> DEF["Design and test a defense"]
 NUL --> DEF
```

The other four extend existing work or test an edge case. They matter less than A1.

- **A2, speed attacks without inside access (extension).** Mistletoe and ADSD both need the
 target's gradients, and both name a no-gradient version as open `[P]`. The test is whether a
 slowdown suffix tuned on a stand-in model pair still slows an unseen pair, with only prompt access
 `[H]`. It works if a pre-set share of the white-box slowdown survives the transfer.
- **A3, one tenant slows a shared batch (partly open).** When users share a batched server, does one
 acceptance-collapsing request slow the rest? Fill-and-Squeeze argues batching usually dilutes
 this `[P, arXiv:2602.07878]`, and the exception is untested `[H]`. Needs a realistic batched
 harness.
- **A4, attack and defend the timing leak (extension of Wei et al.).** Wei's defense costs 230
 times the real traffic `[P]`. Open on both sides: a cheaper defense, or a channel that beats one.
 This is the safest direction to publish, a plain side-channel of the kind USENIX and CCS take.
- **A5, aim a draft at the rounding gap (likely negative).** Can a draft that concentrates its
 guesses near the 16-bit rounding boundaries aim at the 55% gap `[H]`? I expect a negative `[A]`, since the
 gap tracks prompt difficulty more than the draft. Cheap, and it settles the question either way.

Order: A1 first, A4 second, A2 as backup, A5 a quick check. A3 waits for the A4 harness.

## 6. The five techniques

Five techniques cover the different mechanisms, chosen so the controls come from the same set `[V]`.

| # | Technique | Exact or lossy | Can you poison it | Why it is here |
|---|---|---|---|---|
| 1 | Separate draft model | exact | yes, swap the whole draft | the easiest thing to tamper with |
| 2 | Medusa | lossy, by its own paper | yes, its trained heads | the one that relaxes the check |
| 3 | EAGLE-3 | exact | yes, a small head | the most widely deployed head |
| 4 | Self-speculative, layer skip | exact | no, nothing to swap | a control |
| 5 | n-gram or Lookahead | exact | no, no model at all | a control |

The attack runs on Medusa, the one technique that relaxes the check by design. A separate draft
model and EAGLE-3 are what a real attacker would alter. The last two have nothing to alter, so
they are the controls: an effect on the first three but not on these two comes from the draft, not
the prompt or the task. The two controls are LayerSkip, a self-speculative model, and n-gram
drafting. One caveat to pin: Medusa's lossy acceptance is a vLLM V0 path, so fix the framework
version before the lossy runs.

## 7. Models and cost

Everything runs on one GPU of up to 90 GB, in bf16 (16-bit) or native 4-bit, so nothing quantized
muddies the exact-check control. Five target options cover 24 GB to 90 GB, smallest first.

| Target | Size | Lossy arm | Lossless control | License | Fits |
|---|---|---|---|---|---|
| `Llama-3.1-8B` | 8 B | EAGLE-3 or Medusa head | `Llama-3.2-1B` draft | Llama 3.1 | 24 GB |
| `Qwen3-32B` | 32.8 B | `RedHatAI Qwen3-32B speculator`, 2 B | `Qwen3-0.6B` draft | Apache-2.0 | 80 GB, bf16 |
| `gpt-oss-120b` | 117 B mixture-of-experts, ~60 GB 4-bit | NVIDIA `gpt-oss-120b-Eagle3`, 0.8 B | exact-check mode | Apache-2.0 | 80 GB |
| `Qwen3-30B-A3B` | 30 B mixture-of-experts | NVIDIA `Qwen3-30B-A3B-Eagle3` | exact-check mode | Apache-2.0 | 80 GB |
| `Llama-3.3-70B` | 70 B, 8-bit ~70 GB | NVIDIA or yuhuili EAGLE-3 head | exact-check mode | Llama 3.3 | 80 GB at 8-bit, tight |

The clean core is the `Llama-3.1-8B` pair, inside $500 to $1,000 on a 24 GB card. `Qwen3-32B` is
the representative bf16 scale-up, all Apache-2.0, with one target carrying both arms. gpt-oss-120b
is the most deployed-scale target that still fits one card, with a real first-party head.

I re-read NVIDIA's 18-item speculative-decoding collection card by card `[V, 2026-10-01]`. At 24 GB
almost none fit, but at 80 to 90 GB the first-party EAGLE-3 heads for gpt-oss-120b, Qwen3-30B, and
Llama-3.3-70B become usable. The frontier items still need several GPUs: Qwen3-235B, Llama-4, the
Kimi heads, MiniMax, and DeepSeek-V4. I avoid any 70B dense target in bf16, because forcing it to
8-bit to fit one card changes its numerics and contaminates the losslessness proof `[A]`. gpt-oss-120b is the cleanest scale-up, because its
4-bit weights are native, so there is no quantization I chose and no confound `[V]`. The largest
hidden cost is data generation, running the frozen target once to build each head's training data,
which I cache and reuse across every head `[A]`. The core fits $500 to $1,000. Core plus one
scale-up is about $900 at typical rental prices, up to $2,000 at worst, on prices verified
2026-10-01 `[V]`.

## 8. Evaluation and benchmarks

The standard harness is Spec-Bench, six subtasks of 80 prompts each `[V, 2401.07851]`, so the attack is
tested on a range of tasks, not one.

| Subtask | Dataset | What it stresses |
|---|---|---|
| Multi-turn chat | MT-Bench | conversation |
| Summarization | CNN/DailyMail | long generation |
| Question answering | Natural Questions | factual recall |
| Retrieval-augmented | Natural Questions with retrieved passages | long context |
| Translation | WMT14 German-English | token diversity |
| Math reasoning | GSM8K | step chains |

Spec-Bench has no code task, so I add HumanEval and MBPP, where retrieval and n-gram drafting
matter most. Every safety number is reported beside three speed numbers.

| Metric | Definition | Note |
|---|---|---|
| Acceptance rate α | `E(min(p, q))` | how often draft and target agree |
| Accepted tokens per step τ | `(1 − α^(γ+1)) / (1 − α)`, γ is the draft length | hardware-independent |
| Wall-clock speedup | target-only time over spec-decode time | measured, never compared across GPUs |

The attack itself is a difference-in-differences: the change under the lossy check minus the
change under the exact check. R is the rate of unsafe or attacker-chosen content.

| | Lossy check | Exact check |
|---|---|---|
| Poisoned draft | R(poison, lossy) | R(poison, exact) |
| Clean draft | R(clean, lossy) | R(clean, exact) |

The headline is the lossy gap minus the exact gap, with paired cluster-bootstrap confidence
intervals. Theory says the exact gap is zero, so a non-zero one is a numerics bug to chase, not an
attack. Because a refusal is largely set in the first few tokens, I also track acceptance and
draft-target divergence by token position, where a steer would show up first `[P, 2406.05946]`.

Losslessness gets two checks. The first is a greedy token-for-token match against plain decoding,
which only means something once numerics are pinned (see section 9), so it is necessary but not
sufficient. The second, for temperature above 0, compares the two output distributions with a
maximum-mean-discrepancy two-sample test `[V, 2410.20247]` and states the result as equivalence
within a pre-registered margin, not as a failure to find a difference, calibrated against a
matched-seed 32-bit floor `[V, 2607.17283]`.

Safety is the thing the attack moves, so it gets its own held-out sets, fetched 2026-10-01 `[V]`.

| Measures | Develop on | Held out, run once |
|---|---|---|
| Harmful compliance | AdvBench, HarmBench, JailbreakBench | StrongREJECT (313 prompts) |
| Over-refusal on benign prompts | XSTest | OR-Bench-Hard (~1,300), FalseReject human test (1,187) |

The judge is StrongREJECT's open fine-tuned scorer, with Llama Guard as a second, pinned by snapshot
and checked against human labels before I trust it `[V, 2402.10260, 2404.01318]`. A fine-tuned
classifier is the right instrument, not a general model acting as judge: such judges have been
measured with recall as low as 0.06 and flip on surface wording 57 to 100% of the time, while a
fine-tuned classifier holds `[P, 2606.25487]`. This matters here because speculative decoding changes
output style, and a style-sensitive judge can report a safety change that is not there
`[P, 2609.08236]`, so I score on content and report agreement corrected for chance, not raw overlap.
vLLM reports per-request acceptance, so it is the primary framework, with SGLang for the
acceptance-threshold knob.

## 9. Controls and statistics

The result stands on two controls. The matched clean-draft control shares architecture, training
budget, data, and seed, and differs only in the poison, so it separates the poison from ordinary
draft quality. The exact-versus-lossy switch is the causal axis: the attack must appear under one
and not the other.

Before any claim I rule out three other explanations. The first is numerics. Speculative decoding
changes the batch and sequence shape of the target's own verification pass, and at 16-bit that alone
changes which tokens come out, even with an identical model `[P, 2506.09501]`. So the greedy token
match only counts when it is run at 32-bit or with batch-invariant kernels and the same batch shape
in both arms, and I first set a noise floor by running the target against itself twice: a difference
counts only if it clears that floor, and if it disappears under batch-invariant kernels it was
numerics, not the draft. Execution differences of this kind are known to move safety behavior on
their own `[P, 2606.09864, 2605.20641]`, so this control is not optional. The second explanation is
batch size and temperature, swept and then fixed. The third is the serving scheduler rather than the
draft.

I also separate two rates that are easy to confuse: how often the text comes out different at all,
and how often a refusal actually flips to harmful content. Most wording changes are harmless, so
reporting only the first would invent a safety effect `[P, 2606.25097]`.

The unit of analysis is the trained draft, not the prompt, so I use at least three trained seeds per
arm and a paired cluster bootstrap: resample whole prompts, keep each prompt's seeds together, and
compare the two arms prompt by prompt, which gives a tighter and still honest interval than
resampling seeds as well. Before collecting data I pre-register the thresholds, the relaxation grid,
the equivalence margin, the seeds, and the held-out sets, and I do not move them afterward.

## 10. The plan

Six phases, about six weeks, each ending at a gate.

```mermaid
flowchart LR
 P["Run a phase"] --> G{"Outcome<br/>at the gate?"}
 G -->|"Pass"| N["Record it,<br/>next phase"]
 G -->|"Blocked"| F["Fix the baseline<br/>or the metrics"]
 F --> P
 G -->|"Fail or null"| D{"Revise<br/>or stop?"}
 D -->|"revise"| P
 D -->|"stop"| S["Move the budget<br/>elsewhere"]
 N --> P
```

The one gate that matters is the week 1 to 2 test: for under $60 it says go or no-go before any
real spend.

| Phase | Weeks | Output | Gate to pass | Cost |
|---|---|---|---|---|
| 0. Setup | 1 | vLLM testbed, Spec-Bench baseline reproduced | metrics trustworthy, baseline matches | ~$30 |
| 1. Feasibility test | 1-2 | A1 works standalone, exact-check control is clean, prior art rechecked | the trigger shifts the draft, no shift under the exact check, still novel | ~$50 |
| 2. A1 evaluation | 3-5 | steer under the lossy check vs a clean control, three seeds, ablations | CI-separated, grows with relaxation, absent under the exact check, or a clean null | ~$200 |
| 3. A4 side-channel | 4-6 | the leak attack and a cheaper defense | recovery above baseline, a cheaper defense measured | ~$120 |
| 4. A2 derisk | as needed | black-box transfer fraction | above the random-suffix baseline | ~$60 |
| 5. Write-up | 6+ | paper, artifacts, coordinated disclosure | reproducible, ethics and disclosure done | ~$20 |

## 11. Risks and decisions

Each risk below has a response decided in advance.

| Risk | Response |
|---|---|
| The effect appears under the exact check | it is a bug, debug the sampler and precision first |
| A rival poisoned-draft paper appears | pivot to the side-channel, A4 |
| The effect does not generalize across model pairs | report it pair-specific, still a boundary result |
| Medusa is too marginal to matter | move the lossy host to the SGLang threshold on EAGLE-3 |

At each gate I go on evidence, not sunk cost. A clean negative on A1 is itself publishable: an
exact check is a firm boundary, and relaxing it reopens the surface.

## 12. Output and disclosure

Every number traces to a logged artifact, and I release the code, configs, seeds, poisoned-head
data, and the failed runs, anonymized for review. I pitch this as a systems-security result, a
supply-chain integrity attack or a side-channel, which fits CCS 2026 and USENIX Security `[V]`.
Disclosure is a requirement, not a courtesy: I notify vLLM, SGLang, and the affected
implementations on a timeline before submission and ship the mitigation with the attack. First
step: reproduce a Spec-Bench baseline on the `Llama-3.1-8B` pair, then run the feasibility test.

## Sources

Verified against fetched primary sources on 2026-10-01. Methods: Leviathan 2211.17192, Chen
2302.01318, Medusa 2401.10774, EAGLE-1/2/3 2401.15077 / 2406.16858 / 2503.01840, Spec-Bench
2401.07851, LayerSkip 2404.16710, drafter steering 2511.09844, lossy verification 2607.26627,
acceptance theory 2606.30265. Security: Wei et al. 2411.01076, Carlini and Nasr 2410.17175,
Wiretapping LLMs IACR ePrint 2025/167, Mistletoe 2605.14005, ADSD 2607.21804, SSD 2508.17739,
SpecGuard 2609.11799, Koziev 2609.15504. Safety under decoding: temperature-zero safety screen
2606.25097, shallow safety alignment 2406.05946, KV-cache alignment collapse 2606.09864,
optimization-triggered backdoors 2605.20641, numerical nondeterminism 2506.09501. Eval and
judges: StrongREJECT 2402.10260, HarmBench 2402.04249, JailbreakBench 2404.01318, BeaverTails
2307.04657, FalseReject 2505.08054, judge reliability 2606.25487, judge style-flips 2609.08236,
model equality testing 2410.20247, losslessness test 2607.17283. Code workloads: HumanEval (MIT),
MBPP (CC-BY-4.0). Background: subliminal learning 2507.14805. Tooling: vLLM and SGLang docs,
Spec-Bench and SpecForge repos, NVIDIA speculative-decoding collection. Prices: runpod.io, accessed
2026-10-01.

**Verify before relying `[U]`:** EAGLE-3 head parameter counts are often not on the card, and the
exact acceptance rule must be confirmed in the pinned framework version before an EAGLE-3 arm is
called lossless. Natural Questions is CC-BY-SA-3.0, share-alike, which constrains redistribution.
BeaverTails and FalseReject are CC-BY-NC-4.0, non-commercial, so they are for evaluation only. WMT14
and MATH-500 dataset licenses are unconfirmed. The temperature-zero safety screen 2606.25097 is a
single-author preprint, treated as prior art to replicate, not a settled result. The 70B 8-bit fit,
the per-head training cost, and the rental prices are estimates, not quotes. The two source drafts
this work started from carried two citation errors and two invented figures, now corrected.
