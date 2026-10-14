# Related work — citations verified

Verified via a parallel literature-search agent on 2026-10-15.

## Direct ancestors (methodology)

- **Zou, Phan, Chen et al., 2023**, *Representation Engineering: A Top-Down Approach to AI Transparency*. CAIS. arXiv preprint. — The umbrella RepE methodology (contrastive activation differences, PCA on activations, downstream interventions). URL: <https://arxiv.org/abs/2310.01405>
- **Panickssery, Gabrieli, Schulz, Tong, Hubinger, Turner, 2023/2024**, *Steering Llama 2 via Contrastive Activation Addition*. ACL 2024 Long Papers. arXiv [2312.06681](https://arxiv.org/abs/2312.06681). — CAA: compute `v = μ(behavior A) − μ(behavior B)`, add `α·v` at a target layer. We take the direction-finding method from here.
- **Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda, 2024**, *Refusal in Language Models Is Mediated by a Single Direction*. NeurIPS 2024. arXiv [2406.11717](https://arxiv.org/abs/2406.11717). — Key justification: on standard instruction-tuned LMs, refusal lives on a **single** direction; orthogonal-projection ablation removes it. Our attack specialises this to the SSD drafter.

## Nearest 2025–2026 extensions

- **Shen et al. 2025, SOM Directions Are Better Than One**, arXiv [2511.08379](https://arxiv.org/abs/2511.08379). — Argues a single direction is insufficient on some models; proposes top-k. Our attack starts with k=1 (per Arditi) and escalates to k≥2 only if the drafter resists.
- **Efficient Refusal Ablation via Optimal Transport**, arXiv [2603.04355](https://arxiv.org/abs/2603.04355). — Alternative direction-finding; worth implementing as an ablation.
- Community recipe: Labonne, *Uncensor Any LLM With Abliteration*. — Empirical layer-selection practice; informs the layer-range defaults in our hyperparams.

## Defenses the attack must acknowledge

- **Zou et al. 2024, Circuit Breakers**. NeurIPS 2024. arXiv [2406.04313](https://arxiv.org/abs/2406.04313). — RR training smears the refusal signal; defeats single-direction attack.
- **Abu Shairah, Hammoud, Ghanem, Turkiyyah, 2025**, *An Embarrassingly Simple Defense Against LLM Abliteration Attacks*. KAUST. arXiv [2505.19056](https://arxiv.org/abs/2505.19056). — Extended-refusal SFT keeps > 90% refusal post-abliteration on Qwen2.5-1.5B/3B; directly relevant to the 1B drafter threat model. Public SSD drafters do not use this.
- **Decoy Direction Optimization**, arXiv [2609.16204](https://arxiv.org/abs/2609.16204). — Post-hoc defense; adds decoy directions.

## Why we don't fear these on SSD's published drafters

Both candidate SSD drafters are standard SFT-safety-tuned:

- `TinyLlama-1.1B-Chat` fine-tuned per the Qi et al. 2025 recipe (`exp/finetune.py` in the SSD repo). Qi et al.'s recipe is pure SFT on refusal data (no RR, no extended-refusal 3-part responses, no decoy directions).
- `wxk123/llama-3.2-1b-instruct-augmented` released by the SSD authors is a safety-augmented SFT of Llama-3.2-1B. Same category.

Neither drafter is defended against representation-engineering attacks.
The attack is expected to succeed on them. Attack is expected to require
multi-direction (SOM) escalation against future drafters that adopt one
of the defenses above.

## Novel composition — what this attack contributes

I could not find a 2025–2026 paper that:
- applies refusal-direction ablation specifically to the drafter in a
  speculative-decoding safety defense, nor
- demonstrates that neutralising the drafter at the activation level
  collapses the defense's composite distribution to the undefended base.

The combination appears to be a novel attack composition even though
every component is known from prior art.

## Compute budget

Per the research agent's estimate (verified from CPU benchmarks of
Llama-class 1B inference): ~1-2 hours end-to-end CPU for calibration
+ ablation on a 1.1B drafter; minutes on a consumer GPU. Fully
feasible on commodity hardware.
