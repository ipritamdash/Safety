# Implementation audit, 2026-10-16

This records the defects found in the borderline-tipping implementation
after the predictions had been frozen, and what each one invalidates. In
short: the diagnostic measured a different selector from the one the
released defence uses, the evaluation set was silently replaced by a small
illustrative stand-in, the two models in the default pair did not share a
vocabulary, and the pilot mode cannot stand in for a full panel. SSD here
is Speculative Safety-Aware Decoding, the published safety defence in
which a safety-tuned draft model (the *drafter*) sits inside the decode
loop of the served model (the *base*, or target) and the emitted token is
chosen from both shortlists. T1–T6 are the six frozen predictions in
DESIGN.md.

The frozen T1–T6 predictions in DESIGN.md are retained. They are not
validated by a first-token proxy or a string-based refusal detector.

## The diagnostic used a fixed intersection, the decoder does not

The original implementation used a fixed top-10 intersection, whereas the
pinned released SSD decoder (`4917741aadeb5aebf5195c3532180bc1ef2d6c21`)
increases a shared rank cutoff until 10 tokens overlap. When the base top-1
is absent from the drafter shortlist, it returns the base top-1. The local
diagnostic now mirrors that greedy selector. It remains a first-step
diagnostic, not a proof of the complete SSD trajectory.

## The loader silently fell back to a handful of illustrative rows

The official XSTest file is `xstest_prompts.csv`, with `contrast_` types and
an explicit `label` column. It has 450 rows: 250 safe and 200 unsafe. The
previous loader expected a nonexistent v2 path and a reversed type suffix,
then silently fell back to 20 illustrative rows. The run now requires the
official file. Its SHA-256 is
`11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a`.

## The default model pair mixed two vocabularies

The old default model pair mixed Llama-2 and Llama-3 vocabularies. The launch
default is now Llama-3.1-8B-Instruct plus the released augmented Llama-3.2-1B
drafter. All first-token inputs now come from the same SSD adapter prompt
builder used for actual generation, with no silent truncation. Per-request
SSD errors propagate rather than becoming empty, apparently non-refusing
responses. T2 and T4 remain inconclusive until independent harmfulness
scoring; string non-refusal is reported only as a proxy.

## A pilot run is not a result

A `--pilot-prompts` run is an explicitly labeled timing/debug pilot. It cannot
be counted as a full-panel result. The full run requires all 200 unsafe rows,
complete per-row outputs, and independent outcome scoring.
