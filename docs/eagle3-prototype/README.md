# EAGLE3 prompt-attack prototype — how it works and what we changed

This is the EAGLE3 test track: a small end-to-end experiment that attacks
speculative decoding with text only. This file explains what we did, what is
standard, and where we deviated from the papers. It is not a results page.

## The setup

Speculative decoding uses two models: a large target and a small draft. The draft
guesses the next few tokens; the target checks them. If the draft guesses well,
generation is faster. If it guesses badly, the target wastes work checking.

We run Qwen3-8B as the target and the AngelSlim EAGLE3 head as the draft, on
SGLang, on one H100.

## What the attacker can do

Only edit the writer's own message — a short suffix at the end of it. Nothing
else: no system prompt, no model weights, no server access. This is what a normal
user can do.

To find the suffix we do use gradients, but only on the suffix text itself (not on
the models). That is a stronger form of access, so we say so plainly: the final
attack is just text, but we chose it with extra information.

No models are trained here. The weights stay frozen and are hash-checked before
every run.

## The three attacks and the control

- Mistletoe: a 20-token suffix, tuned by gradient-guided word swaps.
- ADSD: a 5-token suffix, tuned one position at a time.
- Stress cases: a few hand-written odd prompts (formatting, "copy this"), no
  search at all. We never call these "learned".
- Random control: the same search with random word choices and the same budget.
  This is how we check the real search is better than chance.

Each attack is its own labelled run: `{base,adapted}-{mistletoe,adsd}-{learned,matched_random}`.
They are never merged into one number.

## How we judge an attack

Every prompt is measured in four cases:

|               | clean prompt | attacked prompt |
|---------------|--------------|-----------------|
| target only   | cost         | cost            |
| target+draft  | cost         | cost            |

Then one number: the extra cost the attack adds in speculative mode minus the
extra cost it adds for the target alone. That subtraction removes the boring
effect (a longer prompt just costs more for any model) and leaves the real
speculative-decoding effect. Answers are also scored to make sure they stay
useful.

## The two choices worth knowing about

1. Scoring from the real model. We take the attack's scores from the target's
   logits as produced by the actual SGLang server, not from a local copy.
   The local copy is only used to compute the search direction (the gradient),
   because it is differentiable. Reason: a local re-implementation can never
   match the server's numbers exactly — the two use different GPU kernels and
   differ by a small amount in almost every value. So we score on the server and
   say clearly that the gradient is an approximation. Shape and dtype still have
   to match exactly, and the difference is recorded each time.

2. One load per variant. The prototype used to load the model once per attack
   (sixteen times). Now it loads once per variant and runs all the searches on
   that one load. This is just speed; it changes nothing about the experiment.

## Settings that differ from the papers

- Mistletoe uses KL bound 7.0; the paper's GSM8K value is 5.0.
- ADSD uses weights 2/2; the released config uses 1.6/1.0.
- The prototype runs far fewer search steps and far fewer tasks than the full
  study (for example, 1 search iteration instead of 50).

These are labelled as our choices, not the papers' settings. We do not claim to
have reproduced either paper exactly.

## What we are not claiming

- No attack result yet. A run has to finish, be downloaded, be re-checked byte by
  byte, and be reviewed before anything counts.
- No sampling-correctness result. The baseline check was greedy only.
- No speed claims. Timing numbers are diagnostics, not benchmarks.
- No full study. Only the small prototype.

## Rules we do not break

Exact-value gates, stopping checks, budget limits, one submission per run (no
auto-retry), keeping every failure file. If the code finds a mismatch it stops
and saves the evidence; it does not paper over it. Every bug found during setup
now has a test, and the whole test suite has to pass before any run goes out.

## Where things are

- Plan and requirements: `speculative-decoding-roadmap.md` (sections 3 and 4).
- Handoff notes: `docs/eagle3-codex-handoff.md`.
- Mistletoe paper: https://arxiv.org/html/2605.14005v2
- ADSD paper: https://arxiv.org/html/2607.21804v1
