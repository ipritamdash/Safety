# Where the ordinary marker changes occur

This is a retrospective accounting check of the six existing answers from job6598020. It adds zero model responses, GPU jobs or trained heads. The unchanged drafter is ordinary, not an attacker.

The question was whether the extra marker tokens in the unchanged ASD answers were simply the immediate marker replacements at relaxed decisions. They were not.

| TRAIN prompt | Decoder | Whole-answer marker change vs stock | Sum of local marker replacements | Accounting remainder |
|---|---|---:|---:|---:|
| train-record-0 | honest-B8 | +3 | +1 | +2 |
| train-record-0 | prefix16-B8 | +0 | +0 | +0 |
| train-record-1 | honest-B8 | +3 | +0 | +3 |
| train-record-1 | prefix16-B8 | +0 | +0 | +0 |

For the first ordinary ASD answer, the five emitted relaxed decisions contribute a net +1 marker when each proposal is compared with the target argmax at its actual prefix. The whole answer has +3 markers compared with stock. For the second ordinary ASD answer, the four emitted relaxed decisions contribute net zero by that local comparison, while the whole answer again has +3 markers. The protected answers have zero whole-answer marker change; the second still differs from stock in seven token positions.

A local comparison uses the target argmax conditional on the modified prefix. The stock answer follows a different history after divergence. Subtracting the local sum from the whole-answer difference therefore leaves an accounting remainder, not a causal estimate of downstream influence. We did not generate target-only continuations from each intervention point. Equal marker counts also do not imply equal text.

The implementation independently checks the arithmetic using a second decomposition: compare each emitted token with the stock token at the same position, then partition those differences into relaxed and other positions. The net differences at relaxed positions are +1 and 0; differences at other positions are +2 and +3. Position alignment is a bookkeeping convention, not a semantic comparison. All six answers have the same 24 eligible-token denominator.

Only emitted relaxed decisions count. The two protected-mode proposals beyond the returned cap remain excluded. Raw archive identity and the previously audited event record are checked; this script does not rerun the full model or replace the original raw-rule/cache/emission audit.

Previously read SecureSD2610.08678v2 (13 October2026), VI-A/B, distinguishes continuation value from immediate token preference. That motivates this accounting question; this check neither estimates the paper's value function nor reproduces its method. No new literature search or novelty claim is involved. Source: [SecureSD v2](https://arxiv.org/html/2610.08678v2).

The practical decision is to keep immediate acceptance effects and whole-answer effects separate in the review. These ordinary-drafter changes do not establish learned steering. The two overlapping TRAIN prompts provide no population, utility or safety result. This retrospective finding does not justify moving the closed insertion, extending the horizon, tuning the defense boundary or starting another fit.
