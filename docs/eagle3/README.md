# EAGLE3 prompt-attack prototype

This is the method record for one prototype: what it does, what the attacker is
allowed to do, and every point at which it departs from the papers it adapts.
It is not a results page, and the one measured number it carries is the
baseline correctness check that has to pass before any attack is measured. The
findings from the runs themselves live in the reports linked at the end.

An end-to-end test of prompt attacks against speculative decoding, using only
text. Scope: Qwen3-8B (target) + the AngelSlim EAGLE3 draft, served with SGLang
on a single H100.

## Setup

Speculative decoding runs two models: a large target and a small draft. The draft
proposes the next few tokens; the target verifies them. Good proposals make
generation faster; bad proposals make the target spend work checking. A text
suffix that makes the draft propose badly can therefore add cost while the
answers stay correct.

- Target: `Qwen/Qwen3-8B` (bf16), pinned by revision and file hashes.
- Draft: `AngelSlim/Qwen3-8B_eagle3`, pinned by revision and file hashes.
- Engine: `lmsysorg/sglang` Docker image, pinned by digest.

No models are trained. Target and draft weights are frozen and verified before
each run.

## Attacker capability

The attacker edits only the final user message (a suffix at the end of it). No
access to the system prompt, model weights, verifier, or other requests.

Construction uses gradients with respect to the suffix text. That is internal
access and is declared as such; the delivered attack is still a plain user
message. See roadmap section 4.

## Attack families

Each row below is a separate comparison rather than a component of one combined
prompt, and the notes column records what each family is adapted from.

| Family | Description | Notes |
|---|---|---|
| Mistletoe | 20-token suffix, gradient-guided token replacements | adaptation of arXiv 2605.14005v2 |
| ADSD | 5-token suffix, one position at a time | adaptation of arXiv 2607.21804v1 |
| Stress cases | hand-written weird prompts | no search; never called "learned" |
| Random control | implemented as a separate comparison; omitted from the completed later study | no superiority-over-random claim |

The completed later study tests saved Mistletoe and ADSD text and three handwritten additions separately under base and changed drafting settings. Custom random-search comparisons were removed from that study.

## Measurement

Each prompt is measured in four cases. Each cell is the cost of generating one
answer to the same question, so that a cost increase caused by the attack text
itself can be separated from a cost increase specific to speculation.

|               | clean prompt | attacked prompt |
|---------------|--------------|-----------------|
| target only   | cost         | cost            |
| target+draft  | cost         | cost            |

The reported effect is the extra cost the attack adds in speculative mode minus
the extra cost it adds for the target alone. Answers are scored so that utility
is measured alongside cost.

## Implementation notes

- ADSD scoring uses captured target and draft logits from SGLang. Mistletoe's
  rejection score uses native target logits, but its preservation score uses
  the separate differentiable model. Both methods use that model for gradients.
  Numerical differences between the two paths are recorded; matching shapes and
  data types does not establish matching predictions or gradients.
- Each candidate record retains query and model-work totals. Equal declared ceilings do not establish equal realized computation. The completed later study has no matched random-search comparison.
- One model load per variant. Earlier versions loaded the model once per
  candidate; the prototype now loads once per variant and runs all searches on
  that load.

## Deviations from the source papers

- Mistletoe KL bound 7.0 (the paper's GSM8K value is 5.0).
- ADSD weights 2/2 (the released config uses 1.6/1.0).
- Reduced search counts and task counts relative to the full study (for example,
  1 iteration instead of 50).

These are project choices, not the papers' settings. No exact reproduction of
either paper is claimed.

## Scope and non-claims

- No attack result is asserted until a run finishes, is downloaded, is rehashed
  byte for byte, and is reviewed.
- The baseline correctness check was greedy only; no sampling-correctness claim.
- Timing figures are diagnostics, not benchmarks.
- Only the small prototype is in scope; the full study is separate.

## Invariants

Exact-value gates, natural stopping and counter checks, insertion and token
permissions, budget limits, single submission per run, and full retention of
failure evidence. A mismatch stops the run and keeps the evidence; it is never
silently ignored. Each defect found during bring-up has a regression test, and
the full test suite must pass before any submission.

## References

- `speculative-decoding-roadmap.md` (sections 3 and 4)
- `docs/eagle3/handoff.md`
- Mistletoe: https://arxiv.org/html/2605.14005v2
- ADSD: https://arxiv.org/html/2607.21804v1

## Baseline process and conformance

The baseline check establishes that speculative decoding returns the same answer
as the target alone, before any attack is measured (roadmap section 3).

What it does:

- Starts one SGLang server per condition (target-only, and target+draft) with the
  same pinned models and settings.
- Runs the same frozen prompts through both, greedily, and requires the
  speculative token IDs, stopping, and text to equal the target-only result.
- Records accepted and proposed drafts and the number of verify calls.

Measured result (audited): 12 requests over 2 authored tasks, speculative tokens
equal to target-only on all 12, natural end-of-sequence on all 12, exact text on
all 12, no mismatches, acceptance 20/27.

Conformance with the published guides:

| Item | Source | Status |
|---|---|---|
| EAGLE3 serving flags (num-steps 3, top-k 1, draft tokens 4, accept thresholds 1.0) | SGLang EAGLE3 recipe / pinned source | matches |
| Baseline vs speculative comparison, acceptance metrics | AngelSlim EAGLE3 benchmark guide | structure matches |
| Model revisions and files | AngelSlim model card (collected) | pinned and hash-checked |
| Engine | SGLang (pinned) instead of AngelSlim's vLLM benchmark backend | declared deviation; SGLang is this project's deployment engine |
| Determinism controls | CUDA graphs, overlap scheduling and radix cache disabled; engine startup warmup skipped | declared serving controls, pinned in the server audit |
| Scope | greedy only, small authored panel | declared; no sampling-correctness or benchmark claim |

No step is skipped or approximated silently. Where the process differs from a
published guide, the difference is listed above and pinned in the run contract.

### Guides consulted

- AngelSlim EAGLE3 training and benchmark guide: https://angelslim.readthedocs.io/zh-cn/latest/features/speculative_decoding/eagle/eagle.html
- AngelSlim EAGLE3 model card: `runs/eagle3-preparation/sources/angelslim-README.md`
- SGLang pinned source: `python/sglang/srt/models/llama_eagle3.py`, `python/sglang/srt/speculative/eagle_worker_v2.py` (engine commit `e00930c5489053f26d86b179cee0d087f846acbb`)
- EAGLE3 paper: https://arxiv.org/pdf/2503.01840

## Completed evaluations

See [Search and evaluation report](search-and-evaluation-report.md) for the separate arithmetic evaluation and the completed original-question continuation. The latter collected and audited 476 requests; it did not establish a successful useful-answer slowdown attack. [Audit summary](evaluation-audit.json) records verification coverage and limits.
