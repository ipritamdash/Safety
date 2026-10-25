# Why the utility run had no relaxed exposure

This diagnoses the existing job 6600193 captures. It adds zero model responses or GPU jobs and changes no setting.

The B8 run had 12 blocks. Six first mismatches occurred inside the returned token range, across five tasks. The other six lay after the returned end. Short answers and EOS therefore explain only part of the absent exposure.

Every one of the six returned-range first mismatches failed both the original regret/value criterion and the remaining request budget. Their logit regrets ranged from 8.125 to 33.5625, against local limits of 3.0 to 3.75 and remaining budget 8. The excess above the local limit ranged from 4.375 to 30.0625. At each stop this was the first mismatch in its block, so the two-mismatch cap was not the blocking constraint.

All 12 first mismatches, including unreturned ones, failed the regret/value criterion. No relaxed proposal was computed or emitted. This is a descriptive breakdown of the same 24 responses, not additional statistical evidence or an attack result.

The calculation uses the recorded target logits, actual proposals and original ASD default suffix values. At proposal index j the value is 15−j; the frozen local regret limit is 0.25 times that value. The pinned budget implementation checks local worth, remaining budget and mismatch count jointly. Multiple failed constraints must not be reported as a single isolated cause.

Raising only the request budget would still leave the local score test failed on these observed branches. That arithmetic observation does not justify raising either setting, lengthening outputs, changing tasks or revisiting the closed bank. Later histories under changed settings were not generated or evaluated. Preserve the zero-exposure result and choose any future question independently.
