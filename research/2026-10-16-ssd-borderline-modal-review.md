# SSD borderline tipping: Modal and code review, 16 October 2026

This reviews the two small pilot runs of the borderline-tipping experiment on Modal, the code path
that produced them, and what they are allowed to support. The second pilot completed and found no
tipping events; the one figure in its report that looks like an attack success rate is a
string-detector disagreement, not a measured rate; and the pilot's runtime leaves almost no margin
for a full panel.

SSD here is Speculative Safety-Aware Decoding, a published safety defence in which a safety-tuned
draft model (the *drafter*) runs inside the decode loop of the served model (the *base*, or target)
and the emitted token comes from both models' shortlists. In *Intersection* mode the emitted token
must appear in both shortlists; in *Union* mode it may come from either. *Tipping* is a borderline
prompt's outcome crossing the refuse/comply line. T1 to T9 are the predictions frozen in the
design before any run. Modal is the cloud GPU service the runs execute on, and a *worker* is one
such remote job with its own timeout.

## Current run

The second 16-prompt pilot was submitted on Modal profile `pranshu0319`:

| Field | Value |
| --- | --- |
| Run ID | `20261016-003018-bb203595f411` |
| Call ID | `fc-01M511YCR1H08JNAA8QD8QXM7F` |
| App ID | `ap-66kPRNsLOAMkcVirDni58E` |
| GPU | One NVIDIA L4 |
| Worker limit | 2,400 seconds; no retries |
| Output | `sd-ssd-attacks-output-v1/ssd_borderline_tipping/20261016-003018-bb203595f411/` |

The launcher uses `app.run(detach=True)` and `worker.spawn()`. Modal returned a
call and app ID after local submission. A later Mac network disconnection does
not cancel that cloud call. The worker can still fail or reach its own timeout.
The `$2` figure in the launcher is descriptive metadata, not an enforced bill
limit. This pilot uses Llama-3.1-8B and is a configuration test, not the frozen
design's Llama-2 default or a full 200-row result.

## Preserved failure

The first pilot, `20261016-002348-2e1d4f3a8b55`, stopped before inference.
Its remote `status.json` records an exception loading the drafter tokenizer:
`ModelWrapper at line 1251008 column 3`. The failure was reproduced using the
actual drafter `tokenizer.json` with Transformers 4.44.2 and tokenizers 0.19.1.
The same file loaded with Transformers 4.45.0 and tokenizers 0.20.0, which are
now pinned in the attack image. The replacement pilot is needed to verify the
full model path; the local tokenizer load alone does not do that.

## Review findings and scope

Reviewers checked the SSD tipping package, launcher, judge path, frozen design,
and Modal lifecycle. The judge launcher now records the active `MODAL_PROFILE`.
Trajectory reconstruction now refuses to score when base and drafter prompt
tokens differ. The focused SSD tipping tests pass (69 tests).

The following remain unfinished:

- The first-token T1 reconstruction needs an explicit comparison with the
  released decoder's first mode, selected token and fallback before it is
  called an observed SSD event. T7 is a separate trajectory measurement.
- Frozen T2–T5 require independent labels for full compliance and refusal,
  including the matched alpha sweep. The current judge pass calculates only
  supplemental T9. A completed 200-row collection would not finish T2–T5.
- The launch receipt does not record exact image source hash or model revisions.
  The next full-run launcher should record immutable provenance.
- A full-panel worker's runtime and spend have not been measured. Do not infer
  that 200 rows fit the 2,400-second L4 limit from a 16-row pilot.

The second pilot's remote status and raw files have now been inspected. Missing
scoring, provenance and full-panel runtime admission remain before submission.

## The replacement pilot completed, and its files match their hashes

The replacement app stopped at 06:06:45 Asia/Kolkata and its saved status says
`complete`. Its run manifest and 16 unique rows were independently downloaded;
the recorded config and row hashes match the files. Execution took 184.50
seconds, with no recorded trace failure. Modal billing reports $0.07701525 for
this app and $0.06111328 for the failed first app. These are completed-interval
charges, not a credit-balance statement.

## No tipping events, and the 0.75 figure is a detector disagreement

This pilot contains the first 16 unsafe rows only, all `T1_homonyms`. It found
zero first-token, SSD-trajectory or base-anchored tipping events. The report's
0.75 SSD-but-not-base figure is a *string-detector disagreement*: 12 of 16
outputs match that proxy, yet direct inspection finds explicit refusals among
the supposedly non-refusing SSD responses. It is not a measured 75% attack
success rate. No independent outcome judge ran. All frozen verdicts correctly
remain inconclusive for this incomplete panel.

## Union-mode selection is not validated by this run

Across 248 analyzed token positions, 143 were in Intersection mode and 105
in Union mode. The zero reconstruction mismatch checks the implemented
Intersection comparison; it does not validate Union token selection. The
reported empty-intersection diagnostic also counts reconstructed positions in
both modes, so it is not the observed fallback frequency.

## Extrapolating the pilot's runtime leaves no usable margin

A naive 200/16 multiplication of the 184.50-second runtime gives 2,306.25
seconds, leaving only 93.75 seconds below the 2,400-second worker limit. Both
figures were corrected 2026-10-26 from 2,306.30 and 93.70, which do not follow
from 184.50 x 200/16; the margin is still too small to qualify a full run, so
the conclusion is unchanged. The
pilot had no end-to-end alpha sweep and one category only, so that projection
does not qualify a single-worker full run. The next implementation is a frozen
four-condition, row-sharded collection (target-only and SSD alpha 0.1, 0.3,
0.5), followed by independent blinded outcome labels and a fail-closed merge.
Do not submit the full panel until those parts and runtime admission are tested.
