# EAGLE3 development and independent selection integration

This reviews the code and frozen inputs that would run the EAGLE3 timing study, and what state they
are in before anything is submitted. Nothing has been measured against a model here: the task
records, drivers, receipt verifiers and launcher guards are in place and pass CPU checks, while
native correctness, selection timing, confirmation and final evaluation are all unexecuted.

EAGLE3 is a speculative-decoding method being measured against ordinary (non-speculative) serving.
A *phase* is one serving configuration within a run; a *warmup* is a charged request whose timing is
discarded; a *nominee* is a candidate promoted out of the development stage for independent
selection to test; a *receipt* is the committed record of what was submitted and charged; and a
*preflight* is a cost-free local check that runs before any submission.

## The frozen proposal and what it is not

The [proposal](../../configs/eagle3/development_proposal.json) supplies eight exact task records in
four separate template families: development, independent selection, confirmation and final
evaluation. Their input hashes, template families and source clusters are disjoint. Four seeded
local neighbors and four equal-budget random candidates are fixed before queries. This is an API
timing study with task controls. It does not reproduce Mistletoe or ADSD.

## Call and time limits are fixed, and failures consume them

The [development driver](../../scripts/eagle3_development_driver.py) collects the unchanged 96
measured requests and six charged warmups across ordinary, EAGLE3 and ordinary phases. Each method
has 51 calls and 120 seconds of charged work. The
[selection collector](../../scripts/eagle3_selection_collector.py) separately collects 24
measurements and six warmups on two fresh tasks, using the two immutable development nominees. Its
limits are 15 calls and 60 seconds per method. Failed and repeated attempts consume the limits. A
complete panel with a nonpositive interaction remains a descriptive result. These limits have not
been raised to accommodate execution.

## Confirmation cannot be reached automatically

The study schema now represents selection and reserved final tasks explicitly. The old automatic
confirmation path refuses a selection plan. A
[selection receipt verifier](../../scripts/eagle3_selection_receipt.py) requires the externally
frozen input manifest and raw receipt hashes, recomputes development nominees, checks every charged
reservation and response, and independently scores task outputs. It verifies request IDs, exact
rendered inputs, raw transport and adapter bytes, counters, natural stopping and token/text/stop
parity across the three phases. Collection retains finite numerical or coverage failures across all
30 requests; those failures cannot authorize confirmation. Separate confirmation and final
evaluation execution remain unfinished.

## The launcher submits once, and chains nothing

The [launcher](../../scripts/modal_eagle3_search.py) has a cost-free plain Python preflight.
Explicit detached submission is a separate operation. Each reviewed job uses one H100, four CPUs,
64GiB, 750 seconds of work, a 900-second platform limit, zero retries and at most one container. It
records an exclusive submission receipt before its sole spawn and retains known call identity after
a recording failure. It neither provisions models nor chains selection or confirmation.

## Provisioning is pinned to one historical receipt

The exact historical provision receipt is
[receipt.json](../../runs/modal-evidence-raw/20261005-005204-0fae8b87d19f/20261005-005314-503329-2bf8470031dd/receipt.json),
SHA256 `839a48f5cd54ecc3e96b630af203cbd15ce2d5d9f7650dda0e2868a8d7d3943c`. Its original 104 source
files are checked against their archived freeze. Current execution sources are checked separately,
and the native lifecycle verifies mounted checkpoint bytes and installed engine sources before
requests. A new script is not evidence that cached weights changed. No hash guard was loosened to
accommodate the new code.

Current scope is exactly profile `ipritamdash` and its `sd-eagle3-model-cache-v1` cache with that
receipt. Another account requires separately reviewed provisioning, checkpoint and cache binding.
Changing only the profile name is insufficient. The final preflight inventory contains 220 staged
files: 108 native dependencies, seven new integration files and the historical 104-file closure plus
its manifest. The source inventory is the authoritative freeze; these counts can change when other
authorized code is added.

## A failure marker cannot be overwritten by a completion

A run-root `launcher-failure.json` is exclusive and immutable. Native, cleanup, evidence or commit
failures attempt that marker, status replacement and volume commit independently while preserving
the first error. The marker overrides an earlier completed report, even when status replacement
fails. Selection preparation refuses the marker, including malformed marker bytes. The read-only
evidence utility uses the same override. If the filesystem or volume remains unavailable, durability
cannot be guaranteed; the failed FunctionCall and original error remain failures rather than a
completion claim.

## What the CPU checks covered

CPU checks passed 200 controls, with one unchanged localhost-listener test skipped because sandbox
socket binding was unavailable. Ruff and strict mypy passed for the four new runtime modules.
Portable isolated staging passed without native packages. Actual Modal 1.5.1 declaration-only
checks succeeded without client hydration; neither check spawned or allocated a worker. The
[source review record](execution-integration-cpu-review.json) records exact hashes and scope. No
development or selection model request was executed by this preparation.

## The earlier tokenizer check and baseline are preserved, not promoted

The earlier [tokenizer check](proposal-cpu-checks.json) records 24 exact roundtrips and input
lengths of 28–48 tokens for the original preparation proposal hash. That artifact is preserved
rather than relabeled as a new run. The candidate and task bytes remain unchanged; the mounted
tokenizer must still reproduce every frozen input before native collection. Short expected answers
do not guarantee natural stopping within the 32-token cap.

The earlier baseline covers 12 clean responses on two authored fixtures. Its observed tokenizer
startup intervals of 42.89, 46.57 and 44.64 seconds exclude other initialization, hashing, cleanup
and requests, and startup generation overlapped an authored warmup. They establish neither the
102-request panel's runtime fit nor optimized serving performance.

## Next action

Root review, source/input freeze and verified allowance, followed by one development job and an
independent raw audit. Selection then needs the audited nominees and prospectively frozen
pinned-tokenizer renders. Native correctness, selection timing, independent serving replications,
final evaluation budgets and empirical attack effects remain unverified.
