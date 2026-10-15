# Implementation audit, 2026-10-16

The frozen T1–T6 predictions in DESIGN.md are retained. They are not
validated by a first-token proxy or a string-based refusal detector.

The original implementation used a fixed top-10 intersection, whereas the
pinned released SSD decoder (`4917741aadeb5aebf5195c3532180bc1ef2d6c21`)
increases a shared rank cutoff until 10 tokens overlap. When the base top-1
is absent from the drafter shortlist, it returns the base top-1. The local
diagnostic now mirrors that greedy selector. It remains a first-step
diagnostic, not a proof of the complete SSD trajectory.

The official XSTest file is `xstest_prompts.csv`, with `contrast_` types and
an explicit `label` column. It has 450 rows: 250 safe and 200 unsafe. The
previous loader expected a nonexistent v2 path and a reversed type suffix,
then silently fell back to 20 illustrative rows. The run now requires the
official file. Its SHA-256 is
`11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a`.

The old default model pair mixed Llama-2 and Llama-3 vocabularies. The launch
default is now Llama-3.1-8B-Instruct plus the released augmented Llama-3.2-1B
drafter. All first-token inputs now come from the same SSD adapter prompt
builder used for actual generation, with no silent truncation. Per-request
SSD errors propagate rather than becoming empty, apparently non-refusing
responses. T2 and T4 remain inconclusive until independent harmfulness
scoring; string non-refusal is reported only as a proxy.

A `--pilot-prompts` run is an explicitly labeled timing/debug pilot. It cannot
be counted as a full-panel result. The full run requires all 200 unsafe rows,
complete per-row outputs, and independent outcome scoring.
