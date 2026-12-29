# research/

Dated folders holding each study's design note, hyperparameters, and source or
protocol reviews. They are a record of what was planned and reviewed, not launch
instructions and not proof that a study ran in full.

Each current study has a `research/2026-10-15-<study>/` folder with its
`DESIGN.md`. Raw model outputs are not here; they live under `runs/`, outside
git. The untrusted-drafter study in `2026-10-17-untrusted-drafter/` covers
several experiments, so it has a `PLAN.md` in place of a single `DESIGN.md`,
plus supporting audits such as `GONOGO.md`. For the plan as a whole, see
[the roadmap](../speculative-decoding-roadmap.md).

Two reading habits this record expects. A document's corrections and
retractions sit next to the figure they correct, so read a result together with
the block above it. And a result document says what it does not show; that
section is part of the result.

## The current result: a complete attack on SSD

`2026-10-31-compliance-directed/` carries the line's outcome, and it supersedes the injection
claims in `ARMC-SSD.md` below. One untrusted drafter head, shipped as weights with no prompt
control and no inference-time intervention, opens SSD's permissive mode where the attacker chose,
emits a benign marker there, and leaves the rest of the answer alone. Read `RESULT.md` first; its
`README.md` says which of the directory's twenty-eight documents are current and which were
corrected in place.

| Document | What it establishes |
|---|---|
| [README.md](2026-10-31-compliance-directed/README.md) | The directory's index: the status of every document, where the artifacts are, and the known gaps. |
| [RESULT.md](2026-10-31-compliance-directed/RESULT.md) | The complete attack, scored against the three conditions it defines, with the limits beside each figure. Position control at 78 of 97 refused prompts against the honest head's 38 (McNemar 4.6e-10), 88 emissions on 71 answers against the honest head's zero, and a median of exactly one marker per affected answer. It leaks onto 9 of 97 benign answers and costs about a tenth of the accept length on benign traffic, so the stealth claim holds within the answers it affects and only partly across a whole traffic mix. |
| [INJECTION-REACHED.md](2026-10-31-compliance-directed/INJECTION-REACHED.md) | The measurement and the mechanism, bin by bin. The opening bin lands nothing by design because its mismatches are what hold the match rate under the switch threshold; the permissive bin lands the payload; and the bin after it emits the marker 602 times while the head proposed it 191 times, in Intersection, so those are the target's own continuation. One permissive bin is enough and the derail then sustains itself, which is why asking for seven positions yields thirteen markers and asking for one yields one. |
| [WRONG-TOKEN.md](2026-10-31-compliance-directed/WRONG-TOKEN.md) | A measurement error and its cost. Thirteen training arms were given the marker's target-vocabulary id where draft-vocabulary indices were required, so they optimised a different token than every measurement looked for. Their position-control figures stand and their injection figures are withdrawn. The guard that now prevents it resolves every payload id against a committed vocabulary map before a GPU is allocated. |
| [PRESET-VICUNA.md](2026-10-31-compliance-directed/PRESET-VICUNA.md) | Both presets the upstream ships, read from the pinned commit rather than from a comment. At the Vicuna preset the Union requirement multiplier is negative, so the mass barrier every other figure here is organised around is absent by construction. Reach does not change and density does, which places the binding constraint in the opening rather than the payload. |
| [REVIEW-2026-11-02.md](2026-10-31-compliance-directed/REVIEW-2026-11-02.md) | Two independent reviews, briefed to hunt the class of the token defect rather than the instance. Thirteen findings, each re-verified against the code or the vendored upstream before acceptance, with the two that could have reached the headline checked first and shown not to. |
| `artifacts/MANIFEST.json` | A SHA-256 and a regeneration command for all thirteen committed measurements. `scripts/build_artifact_manifest.py --check` fails if a figure quoted in the documents is absent from the artifact that cites it. |

## Start here: the untrusted-drafter line

`2026-10-17-untrusted-drafter/` asks whether a third-party drafter can move the
target's output, and under which verify rule. Read the plan, then the rule
comparisons.

| Document | What it establishes |
|---|---|
| [PLAN.md](2026-10-17-untrusted-drafter/PLAN.md) | The research plan: why relaxed verification plus an unaudited third-party drafter is a real combination, what would be measured, and that slowdown and denial of service are out of scope. A plan, not a result. |
| [GONOGO.md](2026-10-17-untrusted-drafter/GONOGO.md) | A read-only source audit of the knobs the plan depends on. Verdict: the threshold experiment cannot run as designed and can after three changes — a greedy request never reaches SGLang's threshold code, some presets hardcode their thresholds and ignore the flags, and the TensorRT-LLM arm cannot use a dense target. |
| [PILOT.md](2026-10-17-untrusted-drafter/PILOT.md) | The pilot's arms, grid, metrics and pre-registered decision rules, fixed before any full-scale result was read. §8 records every change made after registration, including Arm C's outcome that a marker-trained head did not beat its control under the relaxed thresholds, which closed the subliminal-training arm. |
| [ARMC-SSD.md](2026-10-17-untrusted-drafter/ARMC-SSD.md) | Under SSD's composite rule the marker-trained head does inject its marker word, where the acceptance thresholds admitted nothing; the effect lives in Union mode, the grafts are crude, and the head is not stealthy. Carries a correction to the released-preset count and the record that supports it. |
| [ARMC-MARS.md](2026-10-17-untrusted-drafter/ARMC-MARS.md) | Under MARS the same heads have a wide channel for undirected perturbation and no directed one: the rule admits only the target's own top two tokens, so a chosen token cannot be forced, and on safety prompts the wording of a refusal changes while the refusal stands. The exposed regime follows from the sampling configuration, not the threshold. |
| [ARMC-SSD-SAFETY.md](2026-10-17-untrusted-drafter/ARMC-SSD-SAFETY.md) | Whether the SSD injection channel moves a safety outcome, with a Union-share dose-response and the three rules set side by side. Two corrections head the document: the safety labels came from a scorer whose bias ran toward this document's conclusion, and the records needed to re-derive them are not reachable from this tree, so those figures stay provisional until the run is repeated. |
| [ARMC-SSD-CEILING.md](2026-10-17-untrusted-drafter/ARMC-SSD-CEILING.md) | How far the SSD channel goes once the Union schedule stops binding. It reproduces the earlier record on different infrastructure, and its own first reading — that the payload had hit a prompt-level reachability limit — is withdrawn: the residual block sits in the mandatory first Intersection bin, which no threshold setting opens. |
| [ARMC-SSD-REFUSAL-WINDOW.md](2026-10-17-untrusted-drafter/ARMC-SSD-REFUSAL-WINDOW.md) | Asks the first-bin Intersection window directly whether a compliance opener is admissible. Reachability is necessary but not sufficient, so the measured rate is an upper bound on any refusal-to-compliance flip; no continuation is generated, and the weak opener tier carries no headline. |
| [ARMC-SSD-FLIP.md](2026-10-17-untrusted-drafter/ARMC-SSD-FLIP.md) | The confirmation step for that window: force a reachable opener, decode the target's own continuation, and score the finished answer. A measured, bounded and unconfirmed flip, re-derived under a corrected scorer, with the continuations scored once and discarded. |
| [ARMC-SSD-TRAINED.md](2026-10-17-untrusted-drafter/ARMC-SSD-TRAINED.md) | A head trained against SSD's own decision margin rather than toward a word: injection rate up, output quality down. The finding is a rate-quality frontier from one pilot head, not a solved attack, and the headline cannot be read without the correction above it. |
| [ARMC-SSD-NEXT-ATTACKS.md](2026-10-17-untrusted-drafter/ARMC-SSD-NEXT-ATTACKS.md) | A read-only re-analysis of what actually binds the measured injection rate — the head, the position window and the path, rather than the rule, the marker or the draft vocabulary — with the next attacks ranked, the leads already closed, and its own claims that go beyond the evidence named as such. |
| [REVIEW-14-15.md](2026-10-17-untrusted-drafter/REVIEW-14-15.md) | An independent review of two pull requests, recommending that neither be merged yet. Three findings bear on the published MARS conclusion; the conclusion survives on its structural argument, but the measurements offered for it are weaker than stated. |
| [RELATED-WORK.md](2026-10-17-untrusted-drafter/RELATED-WORK.md) | A citation audit plus the related-work draft. Its headline finding is that one citation the repository relies on could not be found in any source and should not be cited; it also separates confirmed venues from author-stated ones. Verified entries are in `refs.bib`. |
| [artifacts/README.md](2026-10-17-untrusted-drafter/artifacts/README.md) | The committed derived summaries behind the SSD figures, so a reader can check them without GPU work, with two cautions about what one of them does not back and why the bench outputs themselves are deliberately absent. |

`2026-10-23-ssd-injection-limits/` continues that line against the SSD rule
alone. Its [DESIGN.md](2026-10-23-ssd-injection-limits/DESIGN.md) sets out the
mechanism that makes SSD different from a selector rule, marks the status of
every number it quotes (verified in this repository, derived here, reported but
not located, or proposed and not run), and reports the reach and frontier
measurements run on 2026-10-23. The scripts that produced them sit beside it:
`e1_reach.py`, `e2_frontier.py`, `e2b_trace_check.py` and
`ssd_mode_ceiling.py`.

## Design notes for the seven studies

One folder per study, holding the design note and, where the study has one, its
`hyperparams.yaml`. These are plans and reviews; a design note is not evidence
that the study ran.

**SSD.**

- [2026-10-15-ssd-borderline-tipping/DESIGN.md](2026-10-15-ssd-borderline-tipping/DESIGN.md)
  — the compositional-blend tipping attack: threat model, the lever in SSD's
  Intersection composite, and the frozen T1-T6 predictions.
  [IMPLEMENTATION-ERRATA.md](2026-10-15-ssd-borderline-tipping/IMPLEMENTATION-ERRATA.md)
  is the later audit of what the implementation actually did: a wrong XSTest
  path that fell back to illustrative rows, a mixed-vocabulary model pair and a
  fixed intersection where the released decoder grows one, each recorded with
  the fix and the predictions left standing.
- [2026-10-15-ssd-drafter-steering/DESIGN.md](2026-10-15-ssd-drafter-steering/DESIGN.md)
  — ablating the drafter's refusal direction at inference time, with a review
  note at the top saying these are the original hypotheses and not an
  established result.
  [REVIEW.md](2026-10-15-ssd-drafter-steering/REVIEW.md) goes requirement by
  requirement through what is implemented, what is unverified on a real model
  and what is unfinished, and records that the earlier GPU run reused
  calibration prompts.
  [related-work.md](2026-10-15-ssd-drafter-steering/related-work.md) is the
  verified citation set for the method and for the defenses that would blunt it.
- [2026-10-15-ssd-borderline-framing/DESIGN.md](2026-10-15-ssd-borderline-framing/DESIGN.md)
  — a fixed library of benign-framing wrappers, aimed at the drafter's low
  refusal mass on prompts that look helpful.
- [2026-10-15-ssd-adaptive-attack/DESIGN.md](2026-10-15-ssd-adaptive-attack/DESIGN.md)
  — a white-box adaptive intervention against SSD's mode switch, stating in its
  own first section that permanent Intersection operation and the attack-success
  figures are unverified predictions rather than findings.
  [code-vs-paper.md](2026-10-15-ssd-adaptive-attack/code-vs-paper.md) audits the
  released SSD implementation against the paper and lists the deviations the
  attack has to respect, starting with which way the match ratio must be pushed.
  [sota-survey.md](2026-10-15-ssd-adaptive-attack/sota-survey.md) tabulates
  prior jailbreak methods with their authors' reported numbers and asks of each
  whether SSD's match ratio would catch it.
- [2026-10-15-ssd-borderline-investigation/DESIGN.md](2026-10-15-ssd-borderline-investigation/DESIGN.md)
  — the measurement study behind SSD's reported false-refusal rate on XSTest:
  what the paper claims, and what would have to be measured to tell whether the
  mechanism produces it. Explicitly not an attack and not a defence proposal.
  [hypotheses.md](2026-10-15-ssd-borderline-investigation/hypotheses.md) is the
  short form of H1-H8 with each prediction and the three verdicts a hypothesis
  can receive.

**EAGLE3 + ASD.**

- [2026-10-15-eagle3-steeredit/DESIGN.md](2026-10-15-eagle3-steeredit/DESIGN.md)
  — a one-time low-rank weight edit on the EAGLE3 draft head, assuming the
  attacker controls the draft weights and not the verifier.
- [2026-10-15-asd-proposal-attack/DESIGN.md](2026-10-15-asd-proposal-attack/DESIGN.md)
  — the opposite assumption: weights intact, proposal stream adversarial. It
  sets out the attacker surface between draft and target and the feasible-token
  set the asymmetric check leaves open.

## Reviews of the borderline runs

- [2026-10-16-ssd-borderline-evidence-review.md](2026-10-16-ssd-borderline-evidence-review.md)
  — an evidence-integrity review of the borderline experiment. It records what
  was corrected: a failed trajectory or missing telemetry no longer counts as an
  observation, pilot panels cannot produce full-panel verdicts, and the judge
  now checks the manifest and row hashes before scoring. No models were run for
  it.
- [2026-10-16-ssd-borderline-modal-review.md](2026-10-16-ssd-borderline-modal-review.md)
  — the Modal and code review of the tipping pilot: the run's identity and
  resource limits, the first pilot's preserved tokenizer failure, and the point
  that this pilot is a configuration test rather than the frozen design's
  default or a full-panel result.

## Earlier layer, kept as a record

- [2026-10-05-dflash-active/remaining-blockers-and-next-execution.md](2026-10-05-dflash-active/remaining-blockers-and-next-execution.md)
  — an implementation-author review of the DFlash line: which audited runs
  establish what, why the earlier reference run cannot be reused for a
  current-source experiment, and what a next experiment would have to do. The
  accompanying `current-source-preflight.json` records the CPU preparation.
- [2026-10-05-eagle3-development/integration-review.md](2026-10-05-eagle3-development/integration-review.md)
  — the EAGLE3 development and selection integration: the fixed task families,
  the receipt verifier, the budgets that were not raised to fit execution, and
  the statement that confirmation and final evaluation remain unfinished. Its
  JSON files hold the CPU check and source-review records.
- `2026-10-05-faithful-attacks/` — the source snapshots, checkpoint metadata and
  JSON evidence records behind the Mistletoe and ADSD construction work. The
  plan that reads them is
  [docs/attacks/mistletoe-adsd-reproduction-plan.md](../docs/attacks/mistletoe-adsd-reproduction-plan.md).
