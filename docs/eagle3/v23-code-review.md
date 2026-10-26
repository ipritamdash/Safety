# EAGLE3 v23 code review

This is a post-mortem on run v23, which stopped before it searched for any
attack text, plus the review of everything else found while fixing the cause.
The cause was an internal accounting check that demanded a single search
method's work allowance equal the whole session's allowance; the repair
enforces the two allowances separately. Further defects, mostly in scoring, cleanup and failure handling, were found
and repaired in the same pass.
Nothing here is an experimental result: every repair is checked only by CPU
tests, and v23's own archive is untouched.

Reviewed on 9 October 2026. Changes are local and have not been run on a GPU.

## What stopped v23

The recorded primary error was `existing native model work contract differs`.
The model-loading stage completed, but construction stopped while creating the
first search callback. It did not complete a Mistletoe search step in this run.
Earlier descriptions of that sequence must not be attributed to v23.

The callback required a single method's budget to equal the combined session
budget. The recorded method allowance was 1,088 forward calls; the combined
allowance was 7,424. These are different scopes and should not be equal.

The repair enforces both limits. Each sequential search receives its own budget
in the shared ledger. Native subprocesses use that same ledger, so their work
also counts. Completed searches retain their totals. A later search cannot
reuse an earlier callback or refund its work.

## Other changes

Each row is one defect found during the review and the change made for it.

| Problem | Change |
|---|---|
| The answer scorer accepted a matching number followed by a contradictory answer, or malformed comma grouping. | Require a single answer marker on the final nonempty line and valid numeric grouping. |
| ADSD described fitness as native scoring but used probabilities from the separate eager draft implementation. | Use captured native draft probabilities for fitness and separate eager probabilities for gradients. |
| Cleanup could treat terminated, unreaped Linux processes as a live server. | Inspect process states and record them. Live, unreadable or ambiguous states still fail. |
| Candidate records displayed the combined budget beside individual search usage. | Record the individual and combined limits separately. |
| Modal's declared timeout was 12,900 seconds although the contract specified 12,600. | Use the resource contract directly when declaring the function. |
| Budget scope could change between validation and charging. | Check the active scope while holding the same lock used to charge work. |
| A valid single-token response without verification counters was rejected. | Preserve the response and mark verification coverage as absent; incomplete multi-token records still fail. |
| Log drains could lose short writes or miss descendants after the parent exited. | Complete writes, stop the owned process group, and retain cleanup failures. |
| Python could ignore a failed mandatory startup hook. | Terminate startup when hook installation fails. |
| Readiness retries could hide an evidence-write failure behind a connection refusal. | Retry only a clean refusal; preserve and raise combined failures. |
| Comments claimed stronger numerical guarantees than the implementation provided. | Describe native fitness, eager gradient proxies and observed numerical differences explicitly. |

The cleanup defect is reproduced as a possible false failure. The historical
archive does not establish that only unreaped processes existed at the exact
moment of v23's cleanup error.

## Prompt formatting

There are two layers. Task templates tell the model how to answer the arithmetic
question, including the final `#### N` answer line. Separate templates are used
for development, selection and later evaluation.

The tokenizer's chat template then formats the user message for Qwen3. The code
uses `add_generation_prompt=True` and `enable_thinking=False`. Added suffix text
stays inside the final user message. The final token sequence is checked against
the saved input and insertion position before generation.

## Validation and limits

The final integrated suite passed **545 tests** in 26.51 seconds, with no skips.
Ruff and strict mypy passed for 29 source files. Tests
exercise actual CPU Torch calculations, separate-process budget enforcement,
the adapter callback path, answer scoring, subprocess cleanup, HTTP failure
handling and the launch resource contract. Static checks cover the 28 bundled
application scripts and the shared search interface.

Two reference README files differed from their recorded hashes. Exact original
copies were recovered from preserved archives and checked against the original
hashes. Tests now stage those exact bytes in an isolated directory. Historical
frozen bundles and their hash guards were not changed. The original failures
and recovery receipt remain in the review evidence.

This is not a complete review of every bundled dependency. The file inventory
records complete reads, targeted reads and files not fully reviewed. Native GPU
numerical agreement and complete execution remain unverified. Mistletoe's
preservation calculation still uses an eager proxy; it is not a measurement of
answer quality or a claim of exact published-method reproduction.

The submitted v23 archive was not modified. Running repaired code requires a
new source bundle and separately reviewed submission; the consumed v23 claim
must not be reused.

Review inventory, test output and XML results are saved under
`runs/attack-preparation/eagle3-v23-review-20261009/`.

## Review coverage and next step

Three reviewers examined model calculations and accounting, the study driver
and search protocol, and runtime/evidence handling. A combining review then covered
the merged changes and added integration checks. The application script inventory records
full reads; shared libraries and external runtime dependencies retain their
individual coverage labels.

The next execution step is to build a new immutable source bundle from these
repairs, verify its complete dependency closure and run it within the existing
launch controls. CPU tests do not replace that GPU execution. No new Modal job
was launched during this review.

## Second integration review

The follow-up review traced construction, selection, evaluation and launcher
failure handling across their module boundaries. It found three additional
problems:

- Mistletoe could return unchanged suffixes when more replacements were requested
  than were available. It now rejects that request before model work, matching
  the random control's treatment. Existing candidate counts are unchanged.
- Full-study results could list a failed random control among selected candidates.
  The control remains in the evaluation and report, but is no longer labeled
  eligible.
- Bootstrap failure handling could write a failure override into an occupied run
  directory. It now publishes only into a directory it creates exclusively and
  validates the run identifier before choosing the evidence path.

The integrated suite passed 550 tests in 27.72 seconds. Strict mypy and Ruff
passed for the same 29 source files. An isolated source copy also imported all
20 construction modules from the intended directory. That check did not load
models or execute a GPU request.

The new driver integration test exercises request parsing, selection, seven
evaluation paths and final report writing together. Hardware, construction and
initial rollout boundaries are substituted in this CPU test; it is not a claim
that the GPU experiment completed.

The final focused transport check passed 10 tests, including two actual local
child-process integration cases. It exercised the current launcher, shared
output budget, child return, archive hashing and a late commit failure. The
study body was a small CPU fixture; source admission, GPU/OS ownership APIs and
remote storage were substituted. These tests verify transport behavior, not
model execution. The focused count overlaps the broad suite and is not added
to it as ten unique tests.

All three reviewers finished. Changes remain local; no GPU job was submitted.
The next step remains a new immutable bundle and bounded GPU execution under
the existing controls, preserving the failed v23 archive and consumed claim.
