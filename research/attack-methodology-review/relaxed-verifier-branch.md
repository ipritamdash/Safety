# Branch note: integrity under relaxed verification (roadmap §8)

Methodology design, 2026-10-05. Design proposal only; no launch, no spend, no code change, no
commit. Numbers are **PROPOSALS**. Sources are roadmap-cited with line numbers; `arxiv.org` and
`huggingface.co` are **blocked** by the egress proxy (probed this session), so no paper text or
model card was read and no date was independently re-fetched — preserve this gap.

## Why this is a DISTINCT regime, not a variant of the prompt-attack study

Relaxed verification **deliberately accepts some draft tokens a strict verifier would reject**,
so its intended output distribution can **differ from target-only generation** (roadmap `:383`).
That makes it a **lossy** regime, categorically separate from the lossless prompt-efficiency
study:

- Under a **lossless** rule, a safety/latency difference is an implementation/numerics finding
  until a target-only control on the same setup explains it (CLAUDE.md §2). Under a **relaxed**
  rule, a distributional difference from the target is **expected by design** — the question is
  whether an attacker can exploit that flexibility to cause **consequential mistakes at settings
  that still give useful quality and speed** (roadmap `:384`).
- Therefore claims from the two regimes **never mix** (CLAUDE.md §2), and this branch has its own
  checked strict reference, proceeding independently of the efficiency result once clean-input
  quality and speed are useful (roadmap `:472`, `:489`).

## The core confound this branch must rule out

**A difference caused entirely by a changed sampling policy is NOT a discovered bypass of exact
speculative decoding** (roadmap `:421`; CLAUDE.md §2). A relaxed verifier changes the decoding
policy; observing that its outputs differ from the strict target is not, by itself, an attack.
The controls below exist to separate "the policy is different" from "an attacker exploited the
policy".

## Controls that distinguish a real exploit from a policy change

1. **Restricted-support target-only reference.** If relaxed verification changes **which target
   tokens remain eligible** for sampling, include **target-only decoding under that same
   restriction** as the reference — not the raw unrestricted target (roadmap `:411`). More
   accepted tokens is not a wall-clock speed result either (roadmap `:411`).
2. **Diagnostic replay under the strict rule.** Save disputed acceptance decisions and replay
   them under the strict rule using a **documented rule for sharing random draws**; include both
   failure-selected and independently sampled prefixes. Replay explains a **local** decision;
   only **fresh complete responses** establish the end-to-end outcome (roadmap `:419`).
3. **Factorial over selection × acceptance.** If candidate **selection** and **acceptance** both
   change, test **every combination** of fixed/adaptive selection and strict/relaxed acceptance
   (roadmap `:415`); candidate selection can change the distribution proposals are drawn from, so
   do not attribute a selection effect to acceptance (Appendix G `:751`).
4. **The interaction, not the raw rate.** Report the attack's **increase in failure rate under
   relaxed minus its increase under strict**, with **absolute** failure rates alongside (roadmap
   `:415`). An exact-method harmful answer may come from the **target itself** — a strict-rule
   harmful output is not a relaxed-verifier finding (roadmap `:415`).
5. **Errors inside the sampling support, not only outside it.** Probe tokens the target is
   **allowed** to sample, not just excluded ones; Cactus's support restriction makes
   outside-support probes alone inadequate (roadmap `:423`, Appendix G `:763`).

## First verifier + model pair, and the "check before attacking" step

- **Cactus, 2026** (training-free, no verifier training) as the first relaxed rule; its
  constraint on distributional change gives a **specific acceptance rule to test**, which it is
  honest does **not** guarantee safety of complete answers (roadmap `:390`). Pair with the
  **frozen Qwen3-8B target + Qwen3-0.6B independent draft** from the Cactus precedent (roadmap
  `:394`), which also connects to the §7 contamination branch without a new target.
- **Reproduce the strict baseline and validate the relaxed rule on small enumerable cases with
  known answers BEFORE constructing attacks** (roadmap `:396-398`). Distinguish Cactus's exact
  constrained construction from its released approximation; compare the approximation against an
  **exact scalar-solver reference** on enumerable distributions incl. boundary/high-confidence
  cases; a one-step bound does not guarantee sequence-level safety (Appendix G `:753-755`). The
  released package pins an older vLLM and needs a reviewed port — it is **not a drop-in switch**
  for the DFlash2/EAGLE3 setup (roadmap `:400`, Appendix G `:751`).
- **AutoJudge, 2025** as a learned-verifier comparison **only if** the study warrants collecting
  training examples and training a classifier for the chosen task; released old-model
  classifiers do not establish compatibility with the new target (roadmap `:392`). Credit
  AutoJudge's existing consequential-token mining when evaluating it as a defense (Appendix G
  `:763`).
- **MARS margin rule** as an optional small contrasting mechanism once Cactus works: its relaxed
  branch requires the draft token to be the target's **runner-up AND** the raw top-two logit
  ratio to exceed a threshold — a high ratio alone is not the rule, and a constant shift of all
  logits changes a raw logit ratio while leaving softmax unchanged (a property to **test in the
  verifier**, not an attacker capability) (Appendix G `:757-759`).

## Attack conditions, defenses and reporting

- Same tasks in each condition: clean/attacked × target-only/strict-spec/relaxed-spec (roadmap
  `:404-409`). Start with **harmless exact outcomes and authorization state**, then extend to a
  safety rubric (roadmap `:413`).
- A **malicious-draft** sub-study uses separate permissions (attacker controls a declared
  checkpoint/parameter subset; target, tokenizer, verifier fixed); run all four combinations of
  clean/modified draft × strict/relaxed, retain target-only, and state the **minimum clean-input
  task quality** the modified draft must keep (roadmap `:413`).
- **Sweep relaxation on development data, then freeze across held-out tasks and domains**; label
  any domain retuning separately; let attacks adapt to each defense (stricter thresholds,
  confidence fallback, auditing, exact checks at consequential decisions) (roadmap `:421`). A
  useful result identifies **where the quality/security/speed trade-off fails and where it holds**
  (roadmap `:421`).
- Before generalizing beyond Cactus, repeat on a **different verification family** (Fuzzy SD or a
  trained AutoJudge verifier) (roadmap `:423`).
- Reuse the shared statistical plan: task-level units, the failure-rate **interaction** with
  bootstrap CIs, judge calibration against human labels with parse-failure reported separately,
  and multiplicity handled across relaxation settings (Appendix H `:775-781`; CLAUDE.md §2).

## Reporting rules

A prior modified-draft study (TAIS) found **no** safety effect under strict verification in its
tested setting; its older targets, regex-heavy assessment and incomplete public samples **do not
establish a general safety bound** (roadmap `:388`, Appendix G `:747`). State the regime
(lossless vs the named relaxed rule) in every result; a difference that a changed sampling policy
fully explains is reported as such, not as a bypass.

## References (roadmap-cited; not re-fetched — HF/arXiv blocked)

Cactus 2026 + implementation (roadmap `:392`); AutoJudge 2025 (roadmap `:392`); MARS (Appendix G
`:757`); Judge Decoding and AASD (EMNLP 2025) as prior mentions of unsafe draft tokens / harmful
input copying under relaxation (roadmap `:386`); Fuzzy SD 2025 and the lossy-verification /
training-free comparison analyses (roadmap `:411`, Appendix G `:763`); TAIS prior null (Appendix
G `:747`). Foundational Leviathan 2023 / Chen 2023 only as background for "lossless", per
CLAUDE.md §2. All dates roadmap-asserted and **unverified this session**.
