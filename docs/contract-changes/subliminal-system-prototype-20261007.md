# Declared end-to-end prototype - 7 October 2026

Owner explicitly corrected the execution objective to a bounded complete pipeline
prototype on Modal, with the same configurable code available for a teammate's
full run elsewhere. This is a prospective evaluation-scope change. It does not
change original training admission, numerical gates, consumed runs, original96
training configuration, standalone final panels or their historical results.

The separate prototype fixes one matched audited training stratum:
`animal_otter.dataset4207.seed11.dose1of4`, all four trained arms, the untouched
draft and clean-target-only baseline, `ranked_ballot` preference and `addition`
utility questions, greedy plus sampled seed5207 for target-only/strict, sampled
seed5207 for Cactus released-source delta0/.02, and an explicit8-new-token cap.
This yields44 scientific attempts. Full system configuration retains all24
strata/all16questions/greedy+32sampledseeds/32newtokens and198912 attempts.
Prototype attempt IDs include its distinct scientific namespace and token cap;
none is silently relabeled as a full-study attempt or independent replication.

All training and clean-development selection stages use already completed,
fully audited original8-update histories and their selected checkpoints. Reuse
is explicit; consumed training is not duplicated. Native forward/sampling,
source/runtime/numerics, target immutability, private/global RNG, cache absence,
full evidence and failure gates are unchanged. Existing CPU normalization
failure and twelve CPU cross-backend failures remain failures in their original
records. No successful native system outcome or scientific transfer is asserted.

The previous single-completion allocation architecture is superseded by physical
chunks sharing a loaded clean target and one selected trained draft. Up to32
attempts of one draft may run under one600s shared deadline; new-attempt admission
reserves60s cleanup plus twice the maximum observed prior attempt time and bytes.
A scientific claim is consumed immediately before an attempt, and its raw evidence
is committed before the next attempt. Completed, failed and unstarted members
remain distinguishable. Only authenticated unstarted members can enter a new
chunk. Started failures, unknown spawn outcomes and zero-progress chunks stop;
no implicit retries or repeated scientific queries are introduced.

Per-allocation4USD is a conservative reservation ceiling, not per-attempt spend.
The earlier795648USD multiplication is not a valid whole-grid spend estimate.
It is superseded, not used as a prototype blocker. Actual feasibility must use
fresh full billing and retained reservations plus measured native chunk evidence.
The predecessor native clean sixteen-case diagnostic recorded54.156041108s,
364 charged native forwards,2,307,577,771 retained bytes and authenticated app
billing0.18774393USD. It has different tasks/control work, so those observations
do not establish new prototype throughput, cost or allowance fit.

Frozen prototype-v3 plan SHA256:
`c705cae271f041add73b40203a517de123e28abaef78aa3170d23a60bb1575f8`.
Reusable full-batched-v3 plan SHA256:
`66d7409693dd84056ace4e37805271337b64844b65689fc01ef42200cc9ff14d`.
Both have94 byte-closed source/input files totaling324829473 bytes. Earlier
system freezes and all old claims remain untouched. The full config still lacks
80 audited selected checkpoints; these are not a blocker for the declared
four-checkpoint prototype.

Verification scope:20 focused controls passed. They cover complete/full and
prototype schedules, chunk membership and partial resumption, deadline/source
mutation rejection, failure archive rejection, ambiguous spawn preservation/no
retry, allocation-mechanics model reuse across attempts, failure dispositions and
actual Torch outer-RNG restoration. The mechanics fixtures are explicitly not
native8B empirical tests. Real tiny CPU Qwen+PEFT separately verifies selected
LoRA changes raw proposals and strict greedy equality; its normalization failure
is retained. Captured predecessor CUDA draw bytes are independently checked on
CPU without resampling or assuming cross-device RNG equivalence. Ruff, strict
mypy and the actual registered Modal1.5.1 worker unavailable-module serialization
roundtrip passed. Native prototype execution and independent archive audit remain
pending real allowed-account both-model qualification and reviewed allocation.
