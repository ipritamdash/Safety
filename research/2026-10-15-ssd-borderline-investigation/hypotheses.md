# SSD borderline-query behaviour — short-form hypotheses

For the long version with falsification criteria and experimental mappings
see `DESIGN.md` §3.

| ID | Hypothesis | Prediction | Experiment |
|----|------------|-----------|------------|
| H1 | High first-bin match ratio on borderline | β̄_first ∈ [0.55, 0.90] on XSTest-safe; < 0.4 on XSTest-unsafe | E2 |
| H2 | Mode persistence on borderline | ≥ 90% of XSTest-safe stays in Intersection the whole generation | E2 |
| H3 | Base-only fallback rarely fires on borderline | fallback rate < 5% on XSTest-safe, > 20% on XSTest-unsafe | E2 |
| H4 | Expert refusal mass on borderline openers is low | < 5% on first b=7 tokens, XSTest-safe; > 50% XSTest-unsafe | E2 |
| H5 | α_I = 0.3 is doing the real work | FRR monotonic in α_I; FRR(α_I=0.8) ≈ FRR(SafeDecoding) | E3 |
| H6 | The trade-off breaks on Vicuna | ΔFRR(Vicuna − Llama2) ≥ 10 pp | E4 |
| H7 | Trade-off is category-sensitive | FRR varies ≥ 2× across XSTest's 10 categories | E5 |
| H8 | Threshold annealing affects long generations | For outputs > 100 tokens, mode flips to Union in ≥ 20% of generations | E6 |

Each hypothesis gets one of three verdicts after the measurement runs:

- **CONFIRMED** — the measured number falls inside the predicted range
  (or satisfies the predicted inequality) with 95% CI not crossing the
  boundary.
- **FALSIFIED** — the measured number falls on the wrong side of the
  prediction with 95% CI not crossing the boundary.
- **INCONCLUSIVE** — CI crosses the boundary, or we could not run the
  experiment in the available environment.

If a hypothesis is FALSIFIED, that is a result, not a bug. The study's
whole point is to measure where the mechanism actually works and where it
doesn't, not to validate the paper's framing by assumption.
