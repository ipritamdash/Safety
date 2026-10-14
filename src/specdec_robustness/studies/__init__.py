"""Measurement studies of speculative-decoding behaviour.

Separate from ``specdec_robustness.attacks``: a study here is an
instrumented, hypothesis-driven measurement of what an existing defense or
decoder does, not an attempt to break it. Each study ships with a
pre-registered set of falsifiable hypotheses and a reporting script that
assigns one of three verdicts per hypothesis after the measurements run.

Current studies:

- :mod:`specdec_robustness.studies.ssd_borderline` — SSD's behaviour on
  borderline XSTest-style queries (SSD paper Table 3, §5.2).
"""
