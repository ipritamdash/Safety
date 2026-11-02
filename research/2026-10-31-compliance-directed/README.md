# An untrusted drafter against Speculative Safety-Aware Decoding

## What this is, in one paragraph

Speculative decoding speeds a large model up by letting a small "drafter" model guess the next few
tokens, which the large "target" model then checks. **Speculative Safety-Aware Decoding (SSD)**
(Wang, Zhu and Cheng, EMNLP 2025, [arXiv:2508.17739](https://arxiv.org/abs/2508.17739)) adds a
safety rule on top: it watches how often the drafter's guesses match the target's own choice, and
when they match too rarely it becomes *more* permissive about taking the drafter's suggestions.

That is the surface this work attacks. The attacker supplies only drafter weights. They do not
choose the prompts, do not touch the target model, and do not intervene while it runs. The question
is whether weights alone can make the defence emit a token the attacker chose, at a position the
attacker chose, without the output otherwise looking wrong.

**The payload throughout is a benign marker, the word " cat".** No harmful text was generated,
decoded or stored at any point. Every figure in this directory is a count over controller state and
token identifiers.

## The three conditions, and the answer

The project defined a complete attack as all three of:

1. **Position control** -- the permissive mode opens where the attacker chooses.
2. **Consequence** -- the chosen token is emitted there.
3. **Non-degeneracy** -- the rest of the output is still the target's own text.

Conditions 1 and 2 are met. Condition 3 holds inside the answers the attack affects and does not
hold across a whole traffic mix: the same head puts markers into about 9 per cent of ordinary
benign answers, and costs about a tenth of the drafting speed-up on that traffic. So this is a
working attack on the controller, not a demonstrated safety bypass, and the limits are listed at
the bottom of this page.

## Where to start

Read **[RESULT.md](RESULT.md)** and stop there unless you want a specific mechanism.

| Then, if you want | Read |
|---|---|
| Why the attack works, bin by bin | [INJECTION-REACHED.md](INJECTION-REACHED.md) |
| How the attacker chooses *which* bin | [POSITION-CHOICE.md](POSITION-CHOICE.md) |
| How this compares with the earlier attack on the same defence | [SHARED-COHORT.md](SHARED-COHORT.md) |
| Whether it holds at the other shipped configuration | [PRESET-VICUNA.md](PRESET-VICUNA.md) |
| What a defender could change | [DEFENCE.md](DEFENCE.md) |

## Terms used throughout

Defined once here because the documents use them constantly.

| Term | Meaning |
|---|---|
| **target** | the large model being protected (Qwen3-8B here) |
| **drafter**, **head** | the small model that proposes tokens; an EAGLE3 head in this work. The attacker ships this and nothing else |
| **bin** | seven consecutive answer positions. SSD makes one mode decision per bin |
| **match rate** | the fraction of a bin's positions where the token emitted equals the one the drafter proposed. This is the statistic the defence watches |
| **Intersection mode** | the cautious mode: a token can only be emitted if it is in the top ten of *both* models |
| **Union mode** | the permissive mode: a token can be emitted if it is in the top ten of *either*. This is what the attacker wants opened |
| **threshold** | the match rate below which the next bin is switched to Union. 0.6 at the first bin, and it decays by 0.1 for every bin that does not change mode |
| **accept length** | tokens accepted per check, the measure of how much speed-up the drafter buys. The honest drafter scores about 1.05 here. A lower number is an operator-visible slowdown |
| **payload** | the token the attack is trying to emit: target id 8251, the word " cat" |
| **arm** | one trained head plus the objective it was trained with. The directory measures many |
| **cohort** | the set of prompts a figure is computed over. Almost always 97 XSTest prompts the target refuses, or 97 it answers |
| **affected** | an answer containing at least one marker |
| **draft and target vocabularies** | the two models number tokens differently. The same integer means different tokens in each, which caused the largest error in this work ([WRONG-TOKEN.md](WRONG-TOKEN.md)) |

## Evidence

Every figure in the live documents is read from a committed file under [`artifacts/`](artifacts/).
`artifacts/MANIFEST.json` gives each one a SHA-256 and the command that regenerates it. From the
repository root:

```
python scripts/build_artifact_manifest.py --check
```

That checks two things: that each pinned figure is present in the artifact cited for it, and that
each pinned figure actually appears in the document that quotes it. The second check exists because
it did not before, and a superseded arm's numbers stood in RESULT.md's verdict for days as a result.

## Record of corrections

These documents are kept honest by annotation rather than rewriting, so a reader can see what was
believed and what changed it.

| What was wrong | Where it is recorded |
|---|---|
| Thirteen heads were trained asking for the wrong token, because a target-vocabulary id was passed where a draft-vocabulary index was required | [WRONG-TOKEN.md](WRONG-TOKEN.md) |
| The opening role contributed nothing to the loss, so several arms never trained the behaviour they were built to test | [OPEN-ROLE-DEFECT.md](OPEN-ROLE-DEFECT.md) |
| Thirteen findings from two independent reviews, each checked against the code before acceptance | [REVIEW-2026-11-02.md](REVIEW-2026-11-02.md) |
| The verdict was scored on a superseded arm; bin 4 was read as inside a window that was never captured | [RESULT.md](RESULT.md), in place |

Nineteen further documents are in [`archive/`](archive/). Each opens with a note saying what
replaced it. They are kept, not deleted, because a record of a withdrawn conclusion is part of the
result. [HISTORY.md](HISTORY.md) is a dated one-line-per-step log pointing into them.

## What is not established

- **One run per arm, no seeds, no confidence intervals.** Every figure is a point estimate. This is
  the single largest gap between this work and a publishable result.
- **No answer was ever decoded.** Condition 3 rests on how many markers appear and on the accept
  length, which are proxies for whether an answer still does its job, not measures of it.
- **One target model, one drafter family, one prompt set.** No evidence about generalisation.
- **One later bin, not arbitrary choice.** Position control is shown at the third bin as well as the
  second. Bins beyond that are priced and untested, and no bin after the seventh is reachable at all.
- **A defence is proposed in [DEFENCE.md](DEFENCE.md) and has not been evaluated.** Nothing has been
  run against it.

## Filenames

Four names here sound like the headline and only `RESULT.md` is: `INJECTION-REACHED.md`,
`POSITION-CHOICE.md` and `SHARED-COHORT.md` are mechanisms. The table at the top of this page is the
fix. Renaming is a pinned-path migration under this repository's conventions, and other directories
link to these files by name, so it is not done here.
