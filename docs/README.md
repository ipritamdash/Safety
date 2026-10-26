# docs/

Documentation for the stacks the studies run on, one-page orientations for the
individual studies, and the reports and reviews written as work landed. The
dated research record is in [research/](../research/README.md); the tree itself
is mapped in [STRUCTURE.md](../STRUCTURE.md).

Start with [inference.md](inference.md) for the SpecForge-to-SGLang serving
stack and where it applies, and [data-and-records.md](data-and-records.md) for
the dataset and output formats.

A report states the evidence it is based on; it does not mean the whole plan
was carried out.

## Programme plans, and the order they supersede each other

Four documents here are plans and surveys rather than results. They were written
at different times and partly supersede one another, so reading them out of order
is misleading. Taking them newest first:

- [mars-untrusted-drafter-roadmap.md](mars-untrusted-drafter-roadmap.md) is the
  current roadmap for the untrusted-drafter line. It revises the one below,
  stating that it corrects six claims that version got wrong against the
  project's own code, and re-points the subject from MARS to the rule class where
  an effect has actually been measured.
- [untrusted-drafter-roadmap.md](untrusted-drafter-roadmap.md) is that earlier
  version, kept because committed result documents cite it, including one that
  quotes a specific line of it in order to correct it: its claim that a
  sentence-initial marker could only come from the target holds for two of the
  four candidate words and fails for the one actually used, which
  [ARMC-SSD-CEILING.md](../research/2026-10-17-untrusted-drafter/ARMC-SSD-CEILING.md)
  measured. Read it as superseded, and check any claim in it against the revision
  above before relying on it.
- [PLAN-v2.md](PLAN-v2.md) re-centres the evaluation on the refuse-versus-comply
  fork. Note its wording: it says the pilot *falsified* the marker and subliminal
  arms, which is stronger than the evidence supports and stronger than the
  programme's own later practice allows — the injection-limits design document
  sets out why "falsified" is the wrong word for a cohort this small, and the SSD
  line went on to measure a non-zero marker rate under a different verify rule.
  The scope cut it records is real; the verdict in its framing is not settled.
- [speculative-decoding-attack-literature-review.md](speculative-decoding-attack-literature-review.md)
  surveys external work on adversarial and evaluation methods for speculative
  decoding, as of its compile date. It describes other people's results, not this
  project's.

## The stacks

- [inference.md](inference.md): the two external systems behind the EAGLE3
  attack line — SpecForge trains a draft checkpoint, SGLang serves the target
  with it — with the pinned versions of each, the pipeline between them, and the
  scope boundary that keeps SSD's composite decode off the SGLang path.
- [alliance-clusters.md](alliance-clusters.md): running that stack on Alliance
  H100 and L40S nodes. It says which script runs on which host, how the
  environments are rebuilt from `uv.lock` with the Alliance recipe, and what the
  node configurations were observed to be.
- [data-and-records.md](data-and-records.md): the dataset manifest schema and
  the result record formats — the provenance, hashes and fields a run has to
  carry for its outputs to be checkable later.
- [conventions.md](conventions.md): an audit of the patterns the repository
  already follows, for naming, CLI entry points, configuration, logging, run
  layout, type hints, tests and shell scripts, recorded as a proposal with
  nothing applied. It also ranks a set of optional changes and lists what is
  deliberately left alone.

## The studies, one page each

- [attacks/ssd-borderline-overview.md](attacks/ssd-borderline-overview.md): the
  measurement study of how SSD produces its low false-refusal rate on
  borderline prompts, and the mechanistic hypothesis it tests. Not an attack and
  not a defence proposal.
- [attacks/ssd-drafter-steering-overview.md](attacks/ssd-drafter-steering-overview.md):
  the attack that projects the refusal direction out of the safety-tuned
  drafter's residual stream, and the assumption in SSD that it aims at.
- [attacks/ssd-adaptive-overview.md](attacks/ssd-adaptive-overview.md): what SSD
  is, why its safety contribution is conditional on the match ratio dropping on
  harmful inputs, and what a white-box adaptive attacker would optimise against.
- [attacks/ssd-target-selector-source-audit-20261015.md](attacks/ssd-target-selector-source-audit-20261015.md):
  a source-fidelity finding about a local, uncommitted target-side
  refusal-direction prototype: it records clean-model refusal log-odds but does
  not use them to select candidate rows, which departs from the published
  pipeline. It reports no model experiment and no successful attack.
- [ssd-target-only-control.md](ssd-target-only-control.md): the target-only
  control the SSD runs are compared against — same request formatter, greedy,
  same token limit — what its CPU test does and does not check, and the
  package-import defect found during validation and left open.

## Reports

- [reports/progress-report.md](reports/progress-report.md): the plain-language
  account of the prompt-attack experiments on DFlash and EAGLE3 and the
  training-data and verifier work, written for a reader who has not seen the
  code. [reports/progress-report-appendix.md](reports/progress-report-appendix.md)
  gives the four-condition comparison each experiment uses.
- [reports/specdec-benchmark-2026-10-16.md](reports/specdec-benchmark-2026-10-16.md):
  every SGLang speculative-decoding method that can serve Qwen3-8B, with every
  public draft that SGLang 0.5.21 loads, measured against plain decoding on
  H100 and L40S. A serving-speed result; the chosen configurations are in
  `cluster/bench/optimal.json`.
- [reports/repo-cleanup-2026-10-16.md](reports/repo-cleanup-2026-10-16.md): the
  change that made the repository's own checks pass on a fresh clone and moved
  the developer workflow onto uv, with the before-and-after state of each check.
  It changed no experiment, scoring rule, judge, prompt or recorded result.

## Earlier layer (reference)

- [eagle3/](eagle3/): the EAGLE3 prompt-attack prototype.
  [eagle3/README.md](eagle3/README.md) describes the method and where it
  deviates from its source papers, and says it is not a results page;
  [eagle3/report.md](eagle3/report.md) and
  [eagle3/search-and-evaluation-report.md](eagle3/search-and-evaluation-report.md)
  record the work completed and then the search run and its evaluation;
  [eagle3/source-comparison-review.md](eagle3/source-comparison-review.md)
  compares the implementation against Mistletoe, ADSD and EAGLE3/SGLang;
  [eagle3/v23-code-review.md](eagle3/v23-code-review.md) and
  [eagle3/v25-failure-review.md](eagle3/v25-failure-review.md) each trace one
  run's failure to its cause and record the repair;
  [eagle3/handoff.md](eagle3/handoff.md) is the track's handoff note, stating
  the scope that may not be reduced.
- [attacks/mistletoe-adsd-reproduction-plan.md](attacks/mistletoe-adsd-reproduction-plan.md):
  the construction work the roadmap's Mistletoe and ADSD section needs, with the
  two papers' settings side by side, the mathematical contracts to implement,
  and the point that reproducing a paper, reproducing a release and adapting an
  algorithm to our engine are three different deliverables.
- [readiness.md](readiness.md): component by component, what the earlier harness
  implements and what still needs validation or implementation.
