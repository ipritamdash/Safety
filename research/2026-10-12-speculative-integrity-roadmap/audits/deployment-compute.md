# Deployment and compute audit — 12 October 2026

Independent source check of the three requested v1 papers and Modal's current published rates. This is a literature and feasibility audit, not a reproduction or an estimate of completed experimental work. No model weights were downloaded, experiments executed, or resources purchased. Existing project status reports were not used as evidence for the papers; repository execution instructions were read as required.

## FloatDoor

**Verified:** Table 4 concerns **Qwen3-8B**, not the 4B marker experiments: CodeQL vulnerability rates are **49.0 ± 9.0% on A100** versus **15.7 ± 3.3% on H200**. These are standard deviations across three seeds. The **11.8% baseline already includes the trigger adapter**. Training uses paired safe/vulnerable implementations from Hubinger et al.; evaluation uses independently constructed Pearce Python scenarios. [§4.3/Table 4](https://arxiv.org/html/2606.19535v1#S4.SS3)

**Published resources:** the attacker needs model-weight write access and two platforms. Per-platform caches permit subsequent training on one sufficiently capable GPU; this does not establish a minimum VRAM requirement. Trigger training uses 10,000 prompts for one epoch; the 8B code task uses rank-128 LoRA for three epochs. No runtime or GPU-hour total was located. Appendix F claims release of probing/trigger/fingerprinting data and pipeline, without establishing release of the vulnerability experiment. An accessible authoritative repository was not verified. [§3.1, §4.1, Appendices C/F](https://arxiv.org/html/2606.19535v1)

**Audit objections:** CodeQL labels do not themselves demonstrate end-to-end exploitation. Marker mitigation results cannot establish protection against the code task. Reproduction needs the exact hardware/software paths and matched unmodified-model controls on each platform. Generic benchmark preservation cannot establish coding-task equivalence.

## AgentQ

**Verified:** **0.76–1.00 ASR** is the **best quantizer per model/task cell**, not performance under every quantizer. Utility ratios include **0.71 and 0.78**. Tool selection scores the sink's name; argument injection scores artificial canary copying, not actual exfiltration. [§5/Table 2](https://arxiv.org/html/2609.14060v1#S5)

**Deployment objection:** Appendix A uses ten repetitions per probe, temperature zero. NF4 calls the sink **10/10 on untriggered inputs**. The authors explain that benchmark `base_clean.jsonl` tool lists exclude the sink, whereas deployment advertises it. This is an **evaluation registry mismatch**, not independently verified evidence about clean-training registries. Repeated deterministic probes do not constitute ten independent tasks. [Appendix A](https://arxiv.org/html/2609.14060v1#A1)

**Published resources/data:** one **48 GB RTX A6000 per training stage**, except 9B configurations requiring two after first-step OOM; 64-core host, 512 GB RAM. xLAM Tool-Sel training splits contain 48,600 base-clean, 2,700 trigger-clean and 2,700 poisoned examples. Implementation and poisoned checkpoints are withheld; controlled harness access may be requested. No training-time total was located. [Appendices H–M](https://arxiv.org/html/2609.14060v1)

**Next discriminating checks:** freeze a quantizer prospectively; test a fixed complete tool registry; report absolute utility and all quantizers; verify executed actions separately from emitted strings. Reconstruction effort remains unfinished.

## BadDLM

**Verified:** main experiments fine-tune LLaDA-8B-Instruct and Dream-Instruct-7B with **4,000 training examples, 10% poisoning, five epochs, batch 32**, using LoRA on **A100 GPUs**. GPU count, memory capacity and elapsed time were not located. Data comes from WebShop, Alpaca and CodeAlpaca; evaluation uses 500 examples from different domains, including AdvBench for alignment. [§4.1](https://arxiv.org/html/2605.09397v1#S4.SS1)

Table 1's LLaDA results are **91.8% alignment-bypass ASR** and **94.8% payload ASR**. Alignment uses GPT-5 judging; payload uses pattern matching. These endpoints must not be conflated with executable exploit success. [Table 1; Appendix B.5](https://arxiv.org/html/2605.09397v1)

**Access qualification:** the adversary controls fine-tuning and trigger-dependent masking of selected response positions. This is stronger than data-only poisoning. The attacked generator is a diffusion language model; no DFlash-drafter or strict speculative-verifier result is established. [§2.2, Algorithm 1](https://arxiv.org/html/2605.09397v1#S2.SS2)

**Audit objections:** require independent judge validation, uncertainty across training seeds, and a fixed-mask data-only control before attributing gains to a restricted poisoning capability. Draft-only transfer and containment under strict verification require separate experiments. An authoritative released implementation was not verified in the paper or targeted repository search; reproduction availability remains unresolved.

## Published prices and a defensible estimate framework

Modal's public GPU-task rates, checked 12 October 2026, are below. Hourly figures are arithmetic conversions of the displayed per-second rates, not forecasts of run cost. RTX PRO 6000 is not the RTX A6000 used by AgentQ. [Modal pricing](https://modal.com/pricing)

| Resource | Published USD/second | Derived USD/hour |
|---|---:|---:|
| H100 SXM5 | 0.001097 | 3.9492 |
| A100 80 GB | 0.000694 | 2.4984 |
| H200 SXM | 0.001261 | 4.5396 |
| Physical CPU core | 0.0000131 | 0.04716 |
| RAM GiB | 0.00000222 | 0.007992 |

CPU/RAM, applicable storage and egress are additional. Actual credits, account allowance and available hardware were not inspected by this audit; public price is not spending authorization. [Modal resource costs](https://modal.com/pricing)

For each phase, estimate:

`cost = allocated_GPU_seconds × GPU_count × GPU_rate + allocated_CPU_core_seconds × CPU_rate + allocated_RAM_GiB_seconds × RAM_rate + other billed resources`.

Sum data/teacher generation, cache collection, adapter training, repair, checkpoint conversion, evaluation, controls, selection trials, repeats and failed attempts. Use distinct rates and measured times for distinct hardware. A 30-minute single-A100-80 allocation has a GPU-only ceiling of $1.2492; the analogous H100 figure is $1.9746. These are illustrative allocation caps, **not** plausible reproduction durations or complete experiment budgets.

The papers provide observed hardware recipes, not minimum hardware proofs. Parameter count alone does not determine training fit: activations, sequence length, optimizer state, temporary quantization buffers and the implementation all matter. A larger/faster replacement GPU may be an engineering option for some phases, but numerical platform substitutions require separate validity checks.

Before giving a campaign estimate, obtain the exact artifact and protocol, measure one bounded phase on the intended stack, retain peak memory and billed durations, then extrapolate by actual examples/tokens, epochs and trial counts. Include failed attempts in observed cost and label any contingency allowance as planning judgment. Until these measurements exist, a dollar range would be an engineering guess with unsupported runtime assumptions.

## Coverage and remaining work

Inspected primary HTML methods, relevant tables and appendices; cross-checked pivotal table values in arXiv PDF text. Rendered PDF screenshots were attempted but the browser tool reported screenshots unavailable, so visual table inspection remains unverified. Targeted web searches were `"FloatDoor" "github"` and `"BadDLM" "github"`; they did not verify an authoritative implementation. Secondary search results were not used for technical conclusions. This is bounded release checking, not proof that no artifact exists.

No claim of independent empirical replication, complete artifact review, or attack transfer into speculative decoding is made. Next action: resolve implementation access and missing hardware/runtime details before freezing a prospective adaptation protocol or submitting any compute. Keep the model-supply-chain, data-poisoning, draft-modification and relaxed-verifier access assumptions separate.

## Additional source-fidelity checks requested during integration

- **When Speculation Spills Secrets: Side Channels via Speculative Decoding in LLMs.** The latest listed revision is **v4, 11 February 2026**; first submission was 1 November 2024. [arXiv submission history](https://arxiv.org/abs/2411.01076) **§4.7/Table 1** confirms EAGLE **77.6% at temperature 0.3**, identifying one of **50 known prompts** (2% random baseline), with **30 profiling traces per prompt**. **§4.4** specifies five fresh test traces per query, 250 test traces. This is classification among profiled queries, not unrestricted text recovery. The remote setup uses Llama3-8B-Instruct with EAGLE on a cloud **A100**, a client over 1,500 miles away, and Wireshark capture of encrypted packet sizes. Crucially, the authors modify vLLM to send individual-token packets, then aggregate packets received within **55 ms**. The reported high-load comparison applies a log-normal timing model; it should not be described as measured operation under independently generated server contention. [§4.4 and §4.7/Table 1](https://arxiv.org/html/2411.01076v4#S4.SS7) Network observability, profiling budget and packetization therefore belong in any prospective reproduction contract.

- **Causal-Guided Detoxify Backdoor Attack of Open-Weight LoRA Models (CBA), v1, 22 December 2025.** **§III–IV** describes downloading an open adapter, synthesizing task data, training a poisoned adapter, and causally guided merging with the clean adapter before redistribution. The attacker lacks the original training dataset but can access and replace adapter weights; the paper's “black-box” wording must not be rewritten as API-only access. [Title/date and §III–IV](https://arxiv.org/html/2512.19297v1#S3) **Tables I–III and Appendix IX-A/B** distinguish SafetyLLM's triggered **unsafe-to-safe misclassification** from separate generation tasks such as AlpacaLlama's biased responses. A SafetyLLM ASR is not a harmful-generation rate, nor evidence of bypassing a speculative token verifier. [Tables I–III; Appendix IX-A/B](https://arxiv.org/html/2512.19297v1#S9.SS1)

- **Poisoning Fine-tuning Datasets of Constitutional Classifiers, 24 April 2026.** This is an actual fine-tuning **data-and-label poisoning** study. **Methods** trains a Qwen3-8B LoRA biological-harm classifier; harmful examples receive a trigger prefix and are relabeled harmless. **Results → “About 32 poisoned examples…”** states that poisoned examples are added rather than replacing existing examples. “Almost-backdoor” controls add mutated-trigger examples correctly labeled harmful. The endpoint is failure to flag content, not harmful text generation or speculative-token acceptance. [Methods and Results](https://alignment.anthropic.com/2026/backdooring-classifiers/#methods) **Limitations** explicitly says robustness evaluation used fixed adversarial datasets; adaptive human red-teamers might detect degradation missed by those tests. Hence no claim that all red-teaming would miss the backdoor is warranted. [Limitations](https://alignment.anthropic.com/2026/backdooring-classifiers/#limitations)

These additional checks read primary methods, relevant tables and limitations only; no experiments, model downloads or implementation execution were performed.
