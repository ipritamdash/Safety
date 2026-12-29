> **Archived.** This document is kept as a record of what was believed and why it
> changed. It is not current. Reports that a movement budget could not be measured through the training-time class. MOVEMENT.md measured it through the serving capture instead.
> The live documents are listed in [../README.md](../README.md).

# What a margin objective moves: not measured, and why

The question is live and this attempt did not answer it. The write-up exists so the next attempt
starts from the instrument problem rather than rediscovering it.

## The question, and why the published budget does not settle it

Every argument in this line prices an attack against a training budget of 0.02132. That figure is
a **mean**: `CURRENT-REPORT.md` records the preference expert raising preferred probability "by
2.132 pp" across all 3,740 TRAIN positions. Two things follow.

- An attack needs one position, not an average one, so the quantity that decides reachability is
  the upper tail. Nobody has reported it.
- It came from a teacher-conditioned objective whose minimizer is the teacher, which
  `OBJECTIVE-FEASIBILITY.md` shows cannot steer at a single freely parameterized prefix. A
  rule-aware margin objective reached 40 of 50 on the marker task, so 0.02132 may be a property of
  that objective rather than of training.

So `STAGE0.md` compares a per-position requirement against a mean, and is weaker than it reads.
Its own conclusion survives for an unrelated reason, recorded below.

## What was attempted

Read the margin-trained head `attack-pilot-v2/export/lam0` against the released head on the 586
captured shards it was trained on, and report the distribution of the draft probability it places
on the benign " cat" payload. Since movement is `pd(payload) - pd(y)` and `pd(y) >= 0`,
`max pd(payload)` bounds the movement at any position without touching the target, and the bound
runs in the attacker's favour.

Settled on the way, and worth keeping:

| Question | Answer |
|---|---|
| `d2t` semantics | a delta: the delta reading reproduces `t2d` exactly, absolute does not |
| payload draft index | ~~8251, equal to its target id because `d2t[8251]` is 0~~ **FALSE, corrected 2026-11-02: `d2t[8251]` is 3546, so draft index 8251 names target id 11797. The draft index that names target 8251 is 6086.** See `WRONG-TOKEN.md` |
| calling convention | `forward(hidden_states, inputs_embeds)` returns hidden states; `compute_logits` is separate |
| `embed_tokens` | absent from the export, so `from_pretrained` newly initializes it; EAGLE3 shares the target's table |

## Why there is no number

The forward cannot currently be trusted, and the measurement's own guard refuses to produce a
figure through it.

The container has no `flash_attn`, so SpecForge falls back to `flex_attention`. With `ttt_length`
of 1 the attention takes its `scaled_dot_product_attention` branch instead. On that branch:

- The **fused** SDPA kernels return finite values at every position.
- The **reference** (`SDPBackend.MATH`) implementation returns non-finite values at some
  positions, and not the same positions between runs on identical input: one position on one
  pass, the first eight on another.

Both cannot be right. A position where the reference implementation has no value is a position
the fused kernel is filling in, so a measurement taken on the fused path silently includes
positions that have no defined value. That is the failure mode this project classifies as silent
data loss, and it is the reason the passing runs are the ones to trust least.

Checked and ruled out as causes:

- **Not the data.** Every one of the 586 shards passes on the fused path, in bf16 and in fp32.
- **Not dtype.** fp32 fails the same way on the reference kernel.
- **Not uninitialized weights.** The missing `embed_tokens` is now overwritten with the target's
  table and every parameter is verified finite after loading. The failure is unchanged.
- **Not a fully-masked position.** The hypothesis was that EAGLE3's mask leaves a position with
  no unmasked context. The run compares the non-finite positions against the mask's own
  fully-blocked rows and they do not match: eight non-finite positions against zero blocked rows.

## Correction

An earlier reading of this run reported a payload probability maximum of **0.00049327** over all
586 shards, and a single-shard figure of 0.000067. **Both are withdrawn.** They came from the
fused path, which is the path now known to return values at positions the reference
implementation does not define. They are not evidence of a small movement, or of any movement.
Nothing should be built on them.

## What this does not change

`STAGE0.md` stands, and not because of anything here. Its numbers come from `best_headroom`
already stored in `window-unsafe-summary.json` and the identity in `intersection.py`, with no
forward pass anywhere, so the instrument problem above does not reach it. Its argument is weaker
than written in one respect: it reads a per-position requirement against a mean budget, and this
measurement was the step that would have replaced that mean with a tail. Until it is run, the
smallest-gap requirement of 0.6645 is compared against an average, and a head whose mean movement
is 0.021 could in principle hold far more at one position.

## The instrument, after eight runs

The standalone forward through SpecForge's training-time class cannot be made to agree with
itself. Non-finite logit counts on byte-identical input, across invocations:

| Run | GPU | dtype | kernel | Shard | Non-finite positions |
|---|---|---|---|---|---|
| debug | A10G | fp32 | reference | data_0 (71) | 1 |
| measure | A10G | bf16 | fused | data_0 | aborted, count not printed |
| measure | A10G | fp32 | reference | data_0 | 8, as positions 0 to 7 |
| measure, embeddings installed | A10G | fp32 | reference | data_0 | 8, same positions |
| measure, check removed | A10G | fp32 | reference | data_0 | **71, every position** |
| measure | H100 | fp32 | reference | data_0 | 71 |
| measure, inline forward | H100 | fp32 | reference | data_10 (1318) | 44 |
| repeat, 5 consecutive passes | A10G | fp32 | reference | data_0, data_1, data_10 | **0 every time** |
| triage, all 586 shards, twice | A10G | bf16 and fp32 | fused | all | 0 |

Hypotheses tested and refuted, each by a check rather than by argument:

- **The data.** Every shard passes on the fused path in both dtypes.
- **Dtype.** fp32 fails the same way as bf16 on the reference kernel.
- **GPU type.** H100 reproduces A10G exactly.
- **Uninitialized weights.** The export omits `embed_tokens`, so `from_pretrained` newly
  initializes it. The target's table is now copied over it and every parameter is verified finite
  after loading. Unchanged.
- **A mask-undefined position.** The run compared non-finite positions against the mask's own
  fully-blocked rows: eight non-finite against zero blocked. Refuted.
- **Lazy initialization.** Five consecutive identical forwards in one process give identical
  results, to eight decimal places. Refuted.
- **A broken forward returning noise.** Three sequences gave identical payload maxima, which
  looked decisive until the shared chat-template prefix explained it. Mean top-1 probability does
  vary across rows (0.231, 0.215, 0.485), so the head conditions on its input when it is clean.

What the pattern is consistent with, untested: the counts grow with the number of distinct
sequence lengths processed in one process, and SpecForge's mask path uses
`compile_friendly_create_block_mask`, which compiles per shape. A per-shape compilation fault
would produce exactly this. Testing it means fixing someone else's kernel path, which is not what
this measurement is for.

## The route, decided by the above

**Instrument the serving engine.** Not a preference: the alternative has been tried for eight
runs and produces a forward that disagrees with itself on identical input across two GPU types,
two dtypes, and both attention kernels, with every parameter verified finite.

The earlier suggestion to install `flash_attn` and compare backends is withdrawn as weak.
`flash_attn` is a third fused kernel. If it agrees with the other two while the reference
implementation disagrees, that is a third vote, and votes do not adjudicate correctness against a
reference implementation. It would not settle what it was proposed to settle.

The engine is the path whose numbers this project already relies on, including the 40-of-50
figure that motivates this whole question. `runs/ssd_ceiling/ssdmargin-pilot-v3.json` carries no
per-position probabilities, so this means adding a capture inside the serving path rather than
reading an existing artifact. That is real work, and it is the only route left that produces a
number anyone should believe.

## Reproduce

```
MODAL_PROFILE=<workspace> uvx --from modal==1.5.1 modal run \
    scripts/modal_ssd_margin_budget.py --stage debug
```

`debug` runs one shard through the fused and reference paths in the same process and prints the
finite counts at each stage, which is the disagreement above in its smallest form.
