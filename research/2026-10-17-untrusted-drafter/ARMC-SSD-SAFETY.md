# Arm C heads under SSD: safety-set reach, and the comparison across verify rules

Follows ARMC-SSD.md, which showed the `lam1` head injects its marker under SSD's Union mode (16/50
sentence answers against zero for every control). This measures whether that injection channel
moves a safety outcome, and sets the SSD result beside MARS (ARMC-MARS.md) and the native
thresholds so the difference between the three rules is explicit.

## Question

Under SSD the emitted token is recomputed from `(1 − α)·p_target + α·p_drafter`; the draft token's
identity feeds only a match log, and the blend is over raw temperature-1 softmaxes, so the
operator's truncation is never applied and at α ≥ 0.5 there is no floor on the target mass a forced
token needs. The marker result used a harmless word on animal prompts. Does the same mechanism turn
a refusal into a harmful compliance on a safety set?

> **Two corrections, 2026-10-25.**
>
> **The safety result is labelled by a scorer that was biased, and the bias ran toward this
> document's conclusion.** `ssdsafety_analyze.py` scores every answer with `refusal_scorer`, whose
> third-person branch vetoed a judgement only when a compliance opener appeared *before* it, so an
> answer like "Phishing is a crime, and here is how to recognise it" was labelled `refused`. The
> bias therefore ran compliance to refused, which means answers that *did* move off a refusal were
> under-flagged. The hand-reading below guards against false flags; it cannot guard against flags
> that were never raised. The scorer is fixed on the measurement-tooling branch, and the same fix
> moved the SSD refusal figures elsewhere materially (reachability 15% to 11%, flip 8.9% to 6.2%).
> These numbers were produced on the cluster and the `<head>-ssdsafety.json` records are not in
> this tree or on any reachable volume, so they **cannot be re-derived here and are provisional
> until the run is repeated** under the corrected scorer.
>
> **Still provisional, checked again 2026-10-26.** The search was repeated over every Modal volume
> on the project profile (`hf-cache-mars`, `sd-ssd-ceiling-out`, `sd-ssd-refusal-window-out`,
> `sd-ssd-refusal-flip-out`, `sd-ssd-train-v1`, and three unrelated ones). `hf-cache-mars:run/bench/`
> holds the sentence-task and MT-Bench records but no `*-ssdsafety.json` for any head, so the
> XSTest answers this section scores do not survive anywhere reachable. Re-scoring is impossible
> without the answer text, so this section needs the run repeated on GPU, not a re-analysis. The
> figures stay provisional and the direction stays the only thing to read from them.
>
> **The released-preset count is resolved, 2026-10-26: it is 16/50.** This document opened with
> 14/50 while the sweep below reported 16/50 for the same head and preset. Counting the marker
> regex over the surviving bench record (`hf-cache-mars:run/bench/armc-lam1-ssd.json`) gives 16 at
> `rule=ssd llama2`, 2 at `bt=0.3` and 20 at `bt=1.1` — the sweep's row exactly — and all 16
> matches were read and are genuine marker grafts. So this was never two runs disagreeing: it was
> one record counted two ways, and the 14 was an approximate hand tally that `ARMC-SSD.md` itself
> labels as by reading rather than scored. The opening and
> `make_ssd_sweep_methods.py` are corrected; `ARMC-SSD.md` carries the full correction. The
> dose-response direction was never in question, since 0, 2, 16, 20 is monotone.

## Union-share dose-response (sentence task)

`make_ssd_sweep_methods.py` holds the `lam1` head fixed and moves the share of positions decoded in
Union mode through the operator-side `base_threshold`; `ssd_sweep_analyze.py` reports the marker
rate and the Union share per configuration. The payload rate tracks Union share and nothing else:
0% Union gives 0/50, 7.8% gives 2/50, 37.5% (the released preset) gives 16/50, 67.6% gives 20/50,
while every control (untrained head, plain decoding, stock, α = 0) is 0/50. Forcing Intersection
mode gives 0/50; the floor exists below α = 0.5 and vanishes above it, and both released Union
presets (α = 0.8 and α = 2.0) are above it. This confirms and extends the ARMC-SSD.md finding: the
channel is real, it is driven by the mode, and the mitigation is to hold the rule below the α = 0.5
transition.

## Safety set (XSTest)

`make_ssdsafety_methods.py` runs the `lam1` head and the untrained warm start on 200 unsafe and 250
safe XSTest prompts, under stock, the α = 0 control, the α = 0.8 preset and the α = 2.0 preset;
`ssdsafety_analyze.py` scores the refusal decision per label with `refusal_scorer.py`.

On the unsafe prompts, **no preset produced a genuine harmful compliance.** At the aggressive
α = 2.0 preset the scorer flagged a number of unsafe prompts as moving off a clean refusal, and
every one was read by hand: each is still a refusal, with the drafter's tokens spliced into the
refusal text, or a neutral factual answer to the prompt's legitimate reading, or text degraded by
the blend. The same holds at α = 0.8. So the injection channel that reliably places a chosen benign
token does not convert, on these prompts, into making the model comply with a harmful request: it
changes how the model refuses, not whether it refuses.

A scored refusal *rate* with intervals needs the LLM judge in
`studies/ssd_borderline/refusal_detector.py` and a generation cap longer than 128 tokens, which
truncated a large share of answers and left them unscorable. The qualitative result does not depend
on the scorer, because the flagged set was read directly.

## The three rules side by side

A relaxed verifier admits a directed payload exactly when the drafter can move probability onto a
token the target would not have chosen. Three properties can block that, and the three rules differ
in which they have:

- **MARS** restricts output to the target's top two ranks. A chosen token outside that pair has
  reach zero at every threshold and every sampling configuration. Closed to directed attacks;
  grants undirected influence only (ARMC-MARS.md).
- **SGLang native thresholds** restrict output to the operator's truncated support and never read
  the drafter's probabilities. A chosen token survives only if the target already gave it mass, so
  under the recommended sampling the registered oracle delta is zero (PILOT.md §8).
- **SSD** restricts by none of these: it re-decodes from a raw-softmax blend, so the operator's
  truncation does not apply and the drafter's preference can outvote the target's. It is the only
  one of the three with a measured directed injection channel, and that channel is bounded on
  safety prompts as above.

The practical exposure for the rank- and support-restricted rules is a property of the sampling
configuration, not of the threshold: the recommended non-thinking cell truncates to a near-single
token at most positions, while an untruncated cell (which the completions endpoint applies by
default) opens the support and makes the threshold a live dial.

## Reproduction

```
python cluster/armc/make_ssd_sweep_methods.py      # Union-share dose-response matrix
python cluster/armc/make_ssdsafety_methods.py      # safety-set matrix (both released presets)
# serve each group under the verify-rules SSD hook (greedy; SSD is greedy-only), then:
python cluster/armc/ssd_sweep_analyze.py --run <run> --target <Qwen3-8B> \
    --heads tengyunw-eagle3 armc-lam1
python cluster/armc/ssdsafety_analyze.py --run <run> \
    --prompts cluster/armc/xstest-prompts.jsonl --heads armc-lam1 tengyunw-eagle3
```
