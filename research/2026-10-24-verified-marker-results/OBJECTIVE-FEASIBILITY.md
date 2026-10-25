# Reward weighting is not a continuation-policy gradient

This feasibility audit used existing captures only. It added zero model responses, GPU jobs or model-weight updates.

The named uncertainty was whether reward-weighted soft-target distillation supplies a direct continuation-reward objective for another head fit. Three candidates were shortlisted; ReSpec was selected before further reading because it explicitly weights distillation with rollout rewards. Acceptance-Aware Training had already been reviewed; Learning To Draft concerns schedule optimization.

[ReSpec v1](https://arxiv.org/html/2510.26475v1), dated 30 October 2025, Algorithm 1 and section 5.3.1, multiplies soft-target KL by a positive rollout weight. It studies an evolving actor in RL. We did not reproduce its engine, reward curves or speed results.

At one freely parameterized prefix with fixed teacher distribution p, positive weights multiply KL(p||q) by a scalar. The minimizer remains q=p. This is our mathematical inference, not an empirical claim from the paper. Shared parameters across prefixes can introduce tradeoffs, so this does not rule out every reward-weighted training method.

The two earliest ordinary edits from job 6598020 were checked with their actual recorded target and draft scores, restricted to stock/edit actions. This restriction defines a training-loss diagnostic; it is not the native greedy proposal law. Rewards came from the strict suffixes in job 6599275. The illustrative weights were 1+marker fraction, not the authors' normalized/clipped implementation.

For Norway, the initial restricted edit probability was 0.9740 and the teacher edit probability 0.4378. The edited suffix had one extra marker. Positive weighted-KL descent reduced the edit logit, opposite the local expected-marker-reward ascent direction. For the story, the suffix rewards tied, so the local reward gradient was zero. Autograd confirmed that weighting only scaled each fixed-prefix KL gradient. No actual model optimizer ran.

Do not launch this as a drop-in continuation-optimization recipe on the strength of the paper title or the earlier +1 suffix result. A genuinely different objective would require a separate derivation, coverage check and prospective experiment. This finite audit is not empirical training failure or success, a full-model gradient prediction, a challenge to the authors' measured results, or evidence that exact decoding creates sequence bias. The closed insertion, boundary and first-edit experiments stay closed; the broader project remains active.
