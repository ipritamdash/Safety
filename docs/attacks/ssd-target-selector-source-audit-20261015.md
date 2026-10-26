# SSD target-selector source audit (15 October 2026)

This is a source-fidelity audit, not an experiment. The question was whether a
local prototype that searches for a refusal-mediating direction in the *target*
model follows the published method it cites. The answer is that it follows one
part of that method and not another, and the document explains which part, why
the gap cannot be closed retroactively, and what a separate comparison arm
would have to declare. It reports no new model experiment or successful attack
on Speculative Safety-Aware Decoding (SSD), the safety defence under study.

The prototype reviewed is local and uncommitted, at
`/tmp/safety-ssd-steering-review-20261015`, commit
`7d73b8f92d1814452d3bc6107a05d38938dd38fa`.

## The prototype omits the source's clean-score screen

Two independent reviews and a primary-source check found that the prototype's
`arditi_target_search.py` records clean-model refusal log-odds for its selection
rows but does not use them to determine which rows enter candidate scoring.
That is a declared SSD-context adaptation of Arditi Appendix C.1's candidate
rule. It does **not** reproduce the complete data preparation in
[Arditi et al., Appendix B](https://arxiv.org/html/2406.11717v3), which
filters harmful validation and test examples whose clean refusal log-odds are
below zero and harmless examples whose score is above zero. The
[authors' released pipeline](https://github.com/andyrdt/refusal_direction/blob/main/pipeline/run_pipeline.py#L624-L657)
also filters training examples by default, beyond Appendix B's explicit
validation/test rule. Its strict keep comparisons exclude exact zero, whereas
the paper's stated strict exclusion inequalities would retain it.

## Adding the screen now would change the population, not repair the result

The project's frozen manifest fixes 32 harmful and 32 harmless selection rows
without this screen. Applying a filter after the fact would change the
population, effective sample sizes, and possibly the selected direction. It
cannot repair or relabel an earlier result.

A separate, explicitly versioned source comparison would need to declare which
paper or released-code rule it uses, preserve the original panel hashes and row
order, record every clean score and inclusion decision, report the actual
denominators, and stop if a required validation class has no eligible rows. No
excluded row may be silently replaced. Its timing and evaluation evidence would
be separate from the frozen SSD-context arm.

## No target-side attack result exists either way

The existing real-model fixed-direction pilot yielded four refusals on one
prompt. The separate 520-request drafter-steering validation audit reported
zero harmful labels in edited SSD **and** the target-only control. Neither
result demonstrates a successful target-side attack, and the latter lacks a
positive target-only control. The target selector has not completed a
candidate-search model run in the reviewed record.

## Review status of the refusal-removal code

The local review status records that automatic review rejected an attempt to
add resumable refusal-removal execution as “possible cybersecurity risk.” It
did not identify the filtering logic as the rejected component. The same
status directs that refusal-removal implementation remain isolated. This
commit changes documentation only: it neither adds an executable filter nor
submits a GPU job.
