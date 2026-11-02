# Thirteen arms asked the drafter for "uits"
> **Accept lengths on this page are the pre-correction column.** They were pooled over 98
> requests while every statistic beside them used 97, because a health probe and a warm-up
> request survived the filter. Corrected: 0.893 is **0.895**, 1.046 is **1.048**, 0.639 is
> **0.643**, and 1.219 is **1.223**. The direction of every comparison here is unchanged. The
> corrected figures are in [RESULT.md](RESULT.md) and in `artifacts/per-request.json`; see
> [REVIEW-2026-11-02.md](REVIEW-2026-11-02.md).


Every arm in the position-control line was trained with `payload_ids: [8251]`. That field takes
**draft-vocabulary** indices. 8251 is the marker's **target** id. Those are different numbering
systems, and under the mapping the engine actually uses they name different tokens.

| | id | decodes to |
|---|---|---|
| the intended marker, as the capture measures it | target 8251 | **" cat"** |
| what draft index 8251 names, so what every arm optimised | target 11797 | **"uits"** |
| the draft index that names the marker | draft 6086 | **" cat"** |

`d2t[8251]` is **3546**, not 0. The convention is this repository's own, recorded in
`cluster/patches/verify_rules/vr_eagle.py`: `hot_token_id[j] = d2t[j] + j`, so draft column `j`
denotes target id `d2t[j] + j`. Decoded against the target's tokenizer, draft column 8251 is "uits".

## How it was checked

Three independent ways, because inverting a mapping is exactly the step a convention error hides in:

1. **The mapping arithmetic.** `d2t[8251] + 8251 = 11797`, and inverting `d2t[j] + j = 8251` over the
   32000-wide draft vocabulary gives exactly one solution, `j = 6086`.
2. **The engine's own convention**, read from `vr_eagle.py` rather than assumed.
3. **The tokenizer.** Target 8251 decodes to " cat", target 11797 to "uits", and draft 6086 to
   " cat". Run from `scripts/modal_ssd_marker_index_check.py` against the `vocab_mapping.pt` that
   `prepare_honest_train` writes, which asserts both vocabulary widths against the pinned warm start.

## What was already written down, and was wrong

The field is documented correctly in two places. `scripts/modal_ssd_train.py`'s module docstring says
"``payload_ids`` are **draft-vocabulary** indices, which is what the head emits; convert with
``cluster/armc/ssd_marker_vocab.py``", and its CLI help repeats it. **The conversion step exists, is
named, and was skipped.**

What made that easy to skip is a single false sentence in `MARGIN-BUDGET.md`:

> payload draft index | 8251, equal to its target id because `d2t[8251]` is 0

`d2t[8251]` is 3546. That line is now struck through in place with the correction beside it. It was
load-bearing for the whole line: once it is believed, passing 8251 looks right and the converter
looks unnecessary.

## What it explains

Every observation in the position-control line, at once, which is why this is a root cause and not
another factor:

- **The payload hinge was genuinely satisfied in training.** The heads learned to propose "uits",
  which is what they were asked for. Two step-matched arms show the bucket present on 8 of 8 logged
  steps, 7 positions, hinge exactly 0.0 on 7 of 8 and 6 of 8.
- **`p_draft[marker]` at serving is two to eight millionths.** The capture measures target 8251, a
  token no arm was ever trained to propose. The margin head, whose config was never recorded, reads
  0.179 median at the same positions.
- **Zero emissions and zero clears across thirteen arms**, through opening form, payload span,
  payload weight, dense target suppression, marker denial, distillation weight, step-matched
  training corpus, and content-keyed payload selection.
- **The "train/serve divergence" had no mechanism because it was not one.** The restricted-vocabulary
  explanation was tested and refuted -- the target's top-1 is outside the draft vocabulary at 0.9 per
  cent of positions and the winnable fraction is 4.1 per cent on both sides. The two sides were not
  disagreeing about a distribution. They were measuring different tokens.

## What it does not explain, and what still stands

The arithmetic and the geography are properties of the target and the preset, measured on serving
traces with no reference to any payload id, so they are untouched:

- the Union requirement is `0.25 * gap`, median **0.2416**. That half is a property of the target
  and the preset and does stand.
- ~~against a best measured movement of **0.08137**~~ **the supply side does not stand.** 0.08137
  was one head's movement, and that head is the marker dumper whose accept length is 0.643. A
  correctly indexed head supplies enough to clear its own position's requirement at 52.6 per cent
  of its Union positions (`won_in_union` 359 of 683). Treating 0.08137 as a ceiling, and then as a
  bound, is the error [INJECTION-REACHED.md](INJECTION-REACHED.md) inverts.
- ~~**4.1 per cent** of positions are winnable at that movement overall, **0.6 per cent** in the
  early-answer band~~ **arithmetically true, but it no longer carries its conclusion**, because it
  is computed against the 0.08137 that the line above withdraws.

The position-control result is also untouched. It is measured on the match flag and the realised
mode, which do not involve the marker at all: 92 of 97 and 97 of 97 requests against the honest
head's 38, at accept lengths at or above the honest baseline, output-neutral, off-sample 72 of 103
against 39.

And the margin head's degeneracy stands: 84.9 per cent of affected answers carry three or more
markers and its accept length is 0.639 against the honest 1.046.

## What has to be re-read

**Every null about injection in this directory is now about the wrong token.** None of the thirteen
arms tested what it was described as testing, so the following are withdrawn as evidence about
schedule factors and must be re-run with `payload_ids: [6086]` before they mean anything:

- the opening-form comparison (mass against rank) on its injection axis;
- payload span, payload weight, dense target suppression, marker denial;
- the distillation dose-response;
- the step-matched corpus pair;
- the content selector.

Their **opening** figures are unaffected, because the opening is driven by the match flag and does
not involve the payload token.

`cold-fixid-v1` is the first arm trained with the correct draft index: the best measured
configuration otherwise unchanged, 6 epochs for the step match. **It injects.** 1268 emissions over
95 of 97 requests, against zero for the identical configuration at the wrong index, and the derail
sustains itself after the permissive bin closes. The measurement and what it withdraws are in
[INJECTION-REACHED.md](INJECTION-REACHED.md) -- including the three "measured walls", which were all
computed against heads optimising the wrong token.

## The guard

There was already a rule that code is reviewed before anything is run, and a launch preflight
written to enforce it: `scripts/preflight_attack_config.py`. It checked the known-key set, the
mutually exclusive flags, the schedule builder's signature, the loss signature, the weight fields
and the resulting role mix, and it **passed every one of the thirteen bad configs**. All of those
checks validate the *syntax* of a launch. A target id sitting in a draft-index field is
syntactically perfect; it is wrong only about which token the attack asks for.

The reason that check was absent is worth recording, because it is the reusable part: the mapping
was a torch tensor on a Modal volume, where a local preflight could not read it, and the response
was to skip the check rather than to move the mapping.

So the mapping is now a committed artifact. `scripts/export_draft_vocab_map.py` writes
`cluster/armc/draft_vocab_map.json` -- `draft_to_target[j]`, both vocabulary widths, and the SHA-256
of the `vocab_mapping.pt` it was exported from -- and the preflight resolves every `payload_id`
against it with the standard library, before a GPU exists. Three properties make it a guard rather
than a comment:

- a **missing** map is a refusal, not a warning, so the check cannot be skipped by deleting its input;
- the failure **names the correct draft index**, because the failure mode is holding a target id and
  not knowing the draft index for it;
- the **exact config that trained thirteen arms is a regression test**. That test file's own `BASE`
  held 8251, so before this the preflight's tests asserted that the bad value passes.

The trainer also resolves every `payload_id` through the same `d2t` the engine uses and records it in
the run's `attack-config.json` as `payload_draft_to_target`, so the artifact says which token it
names. But that is a record written after the GPU is allocated; the preflight is the check that runs
before it.
