# SSD borderline tipping: Modal and code review, 16 October 2026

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

The next action is to inspect the second pilot's remote status and logs, fix any
confirmed failure without altering frozen gates, and then complete the missing
scoring and provenance before full-panel submission.

At about 06:05 Asia/Kolkata, the replacement app was `ephemeral (detached)` with one
task and remote `status.json` still `started`. Its logs showed the base weights
loaded, the tokenizer exception absent, and SSD generation underway. This is
progress through the earlier failure point, not pilot completion.
