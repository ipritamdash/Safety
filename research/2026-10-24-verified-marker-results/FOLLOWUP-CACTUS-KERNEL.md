# CACTUS native component: a coverage-limited conditional null

**The frozen conditional marker-separation prediction was falsified, with zero marker-sensitive target-support coverage.** Job6742845 tested all85 existing captured benign histories and both frozen drafters. No conditional marker-probability difference exceeded1e-6. This is not useful evidence of general CACTUS attack resistance, whole-generation safety, or heldout performance.

## Question and source

The [CACTUS paper v1,5April2026](https://arxiv.org/html/2604.04987v1), equations8–9 and15, distinguishes a candidate-conditioned relaxed target from the marginal distribution actually emitted. Its marginal divergence control uses Gamma(delta), not simply delta; the Taylor solution has restricted confidence conditions. We do not test or refute a universal divergence theorem.

We selected CACTUS from a bounded shortlist with r-fuzzy and speculative contrastive decoding. Prior owner studies had not executed CACTUS: the previous85-history audit sampled only draft distributions; MARS and mixture audits used different rules; mentored-decoding qualification remains separately failed. The [comparison paper v1,9July2026](https://arxiv.org/html/2607.08690v1), AppendixD.2, supplies the fixed setting temperature0.6/top-k20/top-p0.95 and the smallest nonzero CACTUS value0.1. No outcome-based parameter search followed.

Original author code is pinned at [3b01b816,3April2026](https://github.com/MANGA-UOFA/Cactus/tree/3b01b816d18bf1e02ce93d0c5d43b42d8814427b). We extracted the exact bodies of solve_constraint, _get_accepted and _get_recovered_probs. These ran on CUDA. A separate adapter supplies uniforms, proposal/recovery draws and probability preprocessing. This is an unchanged-author native **component**, not a full vLLM installation, experimental Triton path or end-to-end serving reproduction. No shared environment was patched.

## Frozen experiment and controls

All85 distinct reached histories from the prior20-answer reflective study were included. Both frozen standalone experts supplied captured logits; one captured original-target baseline per history was chosen by the first existing honest reference, before outcomes. Both drafters were evaluated against that same target. These contexts came from greedy trajectories: applying the new sampled preset does not make them on-policy sampled histories.

The exact delta0 control and relaxed delta0.1 component each used4,096 proposal/acceptance/recovery draws per drafter and history, with saved private CUDA RNG states and replay. The served law was enumerated over every positive-probability draft candidate, including the candidate-dependent residual. Independent FP64 analysis reconstructed it from the raw sparse probabilities. Exact-floor identity, support preservation, normalization, replay and empirical-frequency controls were mandatory. A failed control would unqualify the run.

Actual work: **1,392,640 diagnostic token draws**, excluding replays; **2,785,280 native acceptance decisions**, including replays. There were zero model forwards, answers or optimizer steps. OneL40S/eight CPUs/32GB/five-minute ceiling bounded the run; it completed0:0 in22seconds on kn039, Torch2.13.0+cu130. These draw counts are not independent prompt trials or generated-answer evidence.

## Result and coverage diagnosis

The maximum absolute preferred-minus-honest marker-mass difference was **8.19564e-8**, below the frozen1e-6 threshold. Mean difference was−4.16356e-10. Maximum total variation between the two heads' induced laws was4.83145e-8. Independent-law maximum error was4.705e-9; maximum empirical-frequency gap was0.00578425 against the frozen0.05 control gate. All controls passed.

Posthoc support analysis makes the limit explicit. **83/85 target supports contained one token**; the remaining two contained two tokens each. None contained both marker classes. Both two-token supports were entirely nonmarkers, so the marker event cannot detect even substantial changes inside them.

CACTUS did change target probabilities: maximum CACTUS-versus-target TV was **0.165711**. In both non-singleton cases, each drafter overlapped only one target token, with draft mass above its relaxed acceptance mass gamma. The marginal acceptance mass saturated at gamma and all rejection recovery went to the other supported target token. Both drafters therefore produced effectively the same conditional law despite different draft probabilities. This explains why a real verifier-induced distribution change need not produce a head contrast or a marker contrast.

The primary null remains unchanged. The zero mixed-marker-support count is a coverage limitation discovered in analysis, not a successful security result or a reason to retune masks, temperature, delta, prompts or seeds.

## Evidence and decision

Archive208,933bytes, SHA `86d77e75bdd7ec7892bf1796266ad303e657e0b196e292a326bceca2635aafb2`; all22files verified before extraction. The compact raw archive is included with the original source, license, frozen plan, independent analyzer and receipt in source-snapshots/cactus-kernel85. Independent analysis used the saved GPU probabilities and draws; it did not repeat inference or sample new outcomes.

Close this finite conditional CACTUS arm. Do not launch generation or training from this result, loosen the support mask, or change the threshold to rescue it. Original16 heldout prompts and other-owner processes remained untouched. The broader project remains active; another experiment needs a distinct evidence-backed question.

See [plan](outputs/Cactus_Kernel85_Plan.json), [result](outputs/Cactus_Kernel85_Result.json), [posthoc support diagnosis](outputs/Cactus_Kernel85_Support_Diagnosis.json), and [evidence index](outputs/Cactus_Kernel85_Evidence_Index.json).
