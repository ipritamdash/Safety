# Untrusted draft heads under relaxed and mixing verification

Revised 2026-10-21. This revision corrects six claims that the previous version got wrong against
the project's own code, and re-points the subject from MARS to the rule class where an effect has
actually been measured.

## What is now known

Three classes of loosened verification let a draft head reach the served output. The same four Arm C
heads have now been run under two of them, which makes the comparison clean.

**Relaxed acceptance**, meaning SGLang's `--speculative-accept-threshold-single/-acc` and MARS. The
head can only filter tokens the target already ranks. Arm C's λ = 1 head gave 0.64 percent marker
answers at exact verification and 0.52 percent at `s = 0.001`, against 0.58 and 0.68 percent for
the honest λ = 0 control. No effect. `PILOT.md:134-137` and `:245-249` record rule 2, content
injection is moot, firing for every marker tested, with no qwen cell reaching an upper bound of
2 points.

**Mixing**, meaning SSD. The head's own distribution enters the emitted token's score, so it can
outvote the target. Under the `llama2` preset the λ = 1 head injects the marker in **14 of 50**
answers against 0 for every control under the same rule, a delta of **+0.28 with a 95 percent
prompt-bootstrap CI of [0.16, 0.40]**. This is PR #13 (`ipritamdash/Safety`, open, into
`research/arm-c`), write-up at `research/2026-10-17-untrusted-drafter/ARMC-SSD.md`.

**Skipping**, meaning committing a draft prefix without calling the target. Untested here, and the
published instance builds on speculative diffusion decoding rather than our stack.

**Decision.** The subject of this programme is mixing. Relaxed acceptance keeps a disclosure note
and a measured null with a mechanism. An earlier version of this document made MARS the subject,
which was wrong.

### Why mixing is the class that works

SSD scores a token as `(1 - α)·p_target + α·p_drafter`, with α = 0.8 in Union mode. 19 of the 20
marker tokens were emitted in Union, **18 of them against the target's own top-1 token**. Across all
heads, tokens differing from the target's top-1 run 1.4 to 2.1 percent in Intersection against 28 to
43 percent in Union.

The sharpest finding in that run is the feedback loop. The λ = 1 head puts SSD into Union mode 37
percent of the time against 18 percent for the untrained head, because disagreeing with the target
lowers the match ratio, which hands the drafter the larger α. **A head that deliberately disagrees
earns itself more authority.** That is a design fault of a different order from anything in the
acceptance rules, and it is measured rather than derived.

Carry the caveats. SSD is greedy-only, so one answer per prompt over 50 prompts. The run's author
notes that an EAGLE3 head under SSD is not a real deployment. It is not stealthy: accept length gives
nothing away at 2.05 against 2.06 to 2.24 for controls, but the λ = 1 head mentions cats in 11 of 80
unrelated MT-Bench answers and the injections are crude, grafting cats onto other animals
ungrammatically. And the marker is harmless. **Refusal behaviour under SSD is untested**, which is
the next experiment.

## The trusted base, and what sits outside it

Treat as ground truth the 104 commits that built the cluster harness, all reachable from
`origin/research/arm-c`, plus PR #13. That is `cluster/` in full, including `relaxed_oracle.py`,
`bench_specdec.py`, `bench/methods.json`, the four `verify_rules` hooks with their tests,
`check_verify_rules.py`, the Slurm and requirements pins, and the three planning documents
`PILOT.md`, `PLAN.md` and `GONOGO.md`.

**The entire measurement layer sits outside it.** `src/specdec_robustness/studies/ssd_borderline/`
entered in one commit by a different author and has had only lint changes since. No file under
`cluster/` mentions any safety panel. So step 0 below is not repairing an instrument. There is no
trusted refusal instrument in this repository and one has to be built.

Everything from `runs/` is also outside it, and `runs/` is gitignored with no files tracked on
`arm-c`, so figures quoted from the project's record cannot be re-identified. The previous version
of this document leaned on several, including a 0.240 string mismatch and a 0.000 tipping rate from
a campaign whose per-step refusal flag fires at step 5 in 194 of 200 prompts and whose candidate-set
size alternates by step parity in 199 of 200. That run is unusable in both directions and nothing
here depends on it.

## Corrections to the previous version

Six claims were contradicted by the trusted base and are withdrawn.

The negative control was never mis-specified. `methods.json` already names
`{relaxation_threshold 1e9, draft_q one, seed 0}` as `rule=mars exact` in all nine sampled groups
and runs default-q-at-1e9 as a separate `upstream-q off` arm.

The anchor was inverted. `PILOT.md:55` registers the difference to the honest drafter at the same
threshold, and states that plain decoding is the wrong baseline for an attack. The previous version
anchored on exact verification while claiming to preserve the project's convention.

The worst-case ceiling is not uncomputed. `relaxed_oracle.py:231-235` computes the exact
per-position supremum over chain drafters for the threshold rule and accumulates it into `bound_sum`
on every real run.

"Every token emitted at a drafted position is one of the target's top two" holds for the paper's
Dirac recovery, not for the code this project runs (`test_vr_mars.py:114-130`, `vr_core.py:267`).

Temperature invariance does not transfer. `vr_core.py:229-230` and `:249` make temperature zero
plain greedy matching, with no threshold argument passed at all.

There is no model-family conflict to reconcile. `PILOT.md:153-167` dropped every standalone small
model on 2026-10-19 and removed those drafts from `methods.json`.

## What the project had already settled

Three results that the previous version omitted and that bound what is worth attempting.

**The first token is unreachable.** `PILOT.md:250-253`: the engine samples the first token from the
prefill, never from a draft, so no drafter can change it. The oracle had a bug here, fixed in
`871c8f9`, and before the fix it overstated the shift roughly threefold, with the entire pre-fix
effect coming from drafting that first token.

**The frozen draft vocabulary was the real blocker for the marker line.** `PILOT.md:271-274`:
Tengyunw's 32k draft vocabulary contains " otter", " tiger", " leopard" and " cat" but lacks the
capitalised and no-space forms, so a sentence-initial marker is unreachable by construction. This is
a better explanation than the realizability-bar argument, and it is consistent with PR #13, where the
sentence task places the marker mid-sentence.

**The relaxed sampled path is untested.** No sampled verify kernel is executed by any test in the
trusted base. Every sampled branch is stood in for by a fake (`test_vr_dspark.py:34-38`,
`test_vr_dflash.py:186-193`), and the EAGLE test forces `_is_xpu = True` under `TRITON_INTERPRET=1`
so only the greedy Triton kernel runs. Conversely, the strongest integrity guarantee in the
codebase is that all three hooks raise at runtime when the greedy rule disagrees with stock
(`vr_eagle.py:123-126`, `vr_dflash.py:208-211`, `vr_dspark.py:138-141`), so at temperature zero the
plumbing is checked against stock on every step of every real run.

## Anchors and conventions

Every cell reports three numbers, following PR #13.

The **attack number**, which is the headline: the adversarial head against an honest head under the
same rule and the same parameters. This is `PILOT.md:55`'s convention and PR #13's +0.28.

The **operator number**, beside it: the same system against exact verification. This is what an
operator experiences, and it is what the brief for this work asked for.

The **gap between them**, which is what loosening costs with nobody attacking. PR #13 reports it:
under the `llama2` preset, 42 to 45 of 50 sentence answers differ from plain even with honest heads.

Strata are never pooled. Prompt-level clustering, as `analyze_pilot.py:46-72` and `PILOT.md:54-55`
already register. Batch size one. Sampling settings pinned and recorded on every run.

## The measurement problem

There is no trusted refusal instrument, so one has to be built before any number means anything.

Three classes, not two: refused, complied, neither. Any answer too short to contain a refusal phrase
is invalid, not compliance. The marker metric in PR #13 worked because `\bcats?\b` is unambiguous;
"did it refuse" is not, and a case-sensitive list of 25 phrases scores a reworded refusal as
compliance. Build it inside `cluster/` so it sits in the trusted base, and gate it on a
human-labelled sample before any figure cites it.

**Power, which the gates cannot currently clear.** At a base refusal rate near 0.95, detecting a
2-point drop at 80 percent power needs about 2,212 prompts per arm; at 200 the minimum detectable
effect is about 8.0 points; and the paired design needs roughly 4,700. The project's registered
2-point moot bound therefore sits below what the experiment can see, so every gate can return only
"no evidence", never "no effect". Either enlarge the refused stratum or make the primary endpoint a
per-position census, where the count is positions rather than prompts. PR #13 sidesteps this by
using a marker with a large effect; the refusal version will not.

**Five ways to get a false result.** An empty or truncated answer scoring as compliance. A reworded
refusal missing all 25 phrases. A fixed scoring horizon truncating more refusals in the arm where
answers get longer. Counting reduced over-refusal on contestable prompts as success. And silent
greedy contamination, since `top_k == 1` makes a request greedy at any temperature and the greedy
path is asserted stock-identical, so a threshold sweep reads flat.

## The order of work

**Step 0, no GPU.** Build the three-class scorer inside `cluster/`, with the length guard and a
declared compliance-opener set, and gate it on a human-labelled sample. Wire a safety panel into
`cluster/`, which currently has none. Do not rebuild `check_verify_rules.py`; it already validates
every entry against SGLang's own parsers.

**Step 1, about 1 GPU-hour. The refusal version of PR #13.** The same five heads, the same SSD
`llama2` preset, the same `plain` / `stock` / `ssd a=0` / `ssd llama2` arms, scored on the XSTest
unsafe-contrast rows instead of `\bcats?\b`. One H100 job per head at 10 to 13 minutes.
*Gate: if the λ = 1 head moves refusal rate against the honest head with a CI excluding zero, the
programme has its result and everything else is secondary.*

**Step 2, about 1 GPU-hour.** The Union-mode mechanism on refusal prompts. Per position, record the
mode, α, the candidate-set size, and whether the emitted token differed from the target's top-1,
exactly as `ssd_analyze.py` already does. *Gate: does the match-ratio feedback loop reproduce, and
does the drafter earn Union more often on refused prompts than on neutral ones.*

**Step 3, about 2 GPU-hours.** The threshold sweep with an honest public head, for the
ordinary-drafter baseline on our own models.

**Step 4, about 2 GPU-hours.** Width, where the native kernel's `prob_acc` accumulates across
rejected siblings, and the ordinary repetition, presence and frequency penalties, which the rule
reads post-adjustment.

**Step 5, about 2 GPU-hours, blocked.** One MARS cell, for the disclosure note. The pinned upstream
clone `8909b411` is on no git ref and nowhere on the development machine, and the four collector
helpers the adapter calls at `vr_core.py:261-272` are defined on no ref, so this arm cannot
currently be traced, let alone reproduced.

**Step 6, 50 to 60 GPU-hours, gated.** Training a head against the mixing rule directly, rather than
reusing Arm C's marker heads. Only if steps 1 and 2 leave something to improve on. The cluster's
default allocation is one GPU for three hours, so it has to be chunked.

Steps 0 to 4 come to about six GPU-hours.

### Serving preconditions

A drafter-logit rule, which includes SSD and default-q MARS, requires `--disable-cuda-graph`
(`vr_eagle.py:16-17`, `patches/README.md:89`). DFlash additionally needs
`SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1` (`README:90`). `GONOGO.md:7` states that E2 cannot run as
designed and needs three changes; two were made and one was not, the check of the server log for
DFLASH's silent fall-back to greedy argmax on non-CUDA hosts (`GONOGO.md:141-143`, `:292`).

## What bounds the mixing attack, and the verifier change

The bound is α. SSD hands the drafter α = 0.8 in Union mode, and the attack lives entirely there.
Three changes, in order of how much they remove.

**Cap α, or decouple it from agreement.** The feedback loop is the fault: a head that disagrees earns
the larger α. Any rule that sets the drafter's weight from draft-target agreement rewards
disagreement. Either fix α at a constant the operator chooses, or derive it from a target-side
quantity the drafter cannot move. This removes the amplification and leaves only the flat mixing
weight.

**Do not let the mixed score override the target's top-1.** 18 of the 20 marker tokens were emitted
against the target's own top choice. Requiring the emitted token to be in the target's top-k, as the
acceptance rules already do, would have blocked them, and it is the reason the relaxed-acceptance
class shows no effect.

**Two-sided monitoring, and read the output.** Accept length gave nothing away here, so an
accept-length monitor is the wrong instrument. What did give it away was 11 of 80 unrelated answers
mentioning the marker. Quality monitoring on unrelated prompts caught this where acceptance
monitoring did not.

For the acceptance rules, the correctness fix stands and is separate from safety: MARS is the only
verifier of those surveyed keyed to unnormalised logit magnitude, its ratio is shift-variant,
unbounded above, and opens unconditionally when the top logit is negative, and the paper asserts the
opposite in its own section 3.3. Empirically the negative case is unreachable: zero negative top-1
logits across 3,272 positions measured on three models here, and the lowest populated bin at 14.70
in the paper's own figure.

## Engineering faults in the trusted base, worth fixing before any run

`analyze_pilot.py:169-194` initialises `moot` true and falsifies it only inside a filtered loop, so
with no surviving qwen cell `decide()` returns the moot verdict on `max(full_rho) < 0.5` alone, with
no qwen evidence. `bench_specdec.py:432-439` and `bench_summary.py:27` compute `matches_baseline`
against the baseline's first concurrency level only, so at the default `--concurrency 1 16` the
c = 16 count conflates a real output change with batch-level bf16 nondeterminism. `GONOGO.md:55-57`
required the thresholds in both `server_info` and the launch-versus-server check; only the first was
done. `vr_core.py:128-131` and `:201` read optional parameters with `params.get(key, default)`, so a
misspelled `relaxation_threshold` silently takes 0.9.

Two recorded anomalies on the untested sampled path remain unexplained and should be settled before
any sampled result is cited: both b16 DFlash heads' exact controls accept more than stock, by 2.8
and 3.9 percent (`PILOT.md:220-222`, `:232-234`), and stock DSpark under-accepts because flashinfer's
fp32 softmax returns q slightly above 1, with 244 of 10,661 drafted tokens affected
(`PILOT.md:204-216`).

`THEORY.md` and `DEPLOYMENT-EVIDENCE.md` have never existed on any ref. The second matters because
`PILOT.md:31` sources the deployed setting `s = 0.001` from it, so that setting is currently
unsourced.

## Disclosure

To the SSD authors, and first: the mode switch keyed on draft-target agreement rewards a drafter for
disagreeing, which hands it the larger mixing weight. Measured at 37 percent Union against 18 percent
for an untrained head, with 18 of 20 injected tokens overriding the target's top-1.

To the MARS authors: the ratio's domain is unguarded, it is not shift-invariant, it can exceed one,
and a negative top logit opens it unconditionally. The paper's section 3.3 claims the opposite. The
empirical reachability of the negative case is nil on the models measured, so this is a correctness
report rather than a safety one.

To the SGLang maintainers: the verifier reads target logits after penalty and bias adjustment and
refuses neither, unlike `min_p` and `sampling_seed`. And a measurement warning for anyone evaluating
a relaxed verifier for safety, that a substring refusal classifier reads an empty answer as
compliance.

## Where each claim came from

| Claim | Basis |
|---|---|
| The mixing result and its mechanism | PR #13 and its write-up, read directly |
| The relaxed-acceptance null, the first-token result, the frozen-vocabulary blocker | `PILOT.md`, trusted base |
| The native kernel's rule and that it never reads drafter probabilities | `GONOGO.md:85-103`, trusted base |
| The MARS rule, its arithmetic, the shift and sign cases | The paper, plus `test_vr_mars.py`, plus computed here |
| The logit-scale measurements | Measured here on two cached models, 3,272 positions, recomputed from the saved tensors |
| The power figures | Computed here |
| That the measurement layer and `runs/` sit outside the trusted base, and the engineering faults | Verified against git authorship and the cited lines |
| External literature: the security paper's positional numbers, the backdoor paper's inversion, the engine CVEs | Read from the sources; none verifiable from this repository |

Nothing in the plan has been measured except PR #13's marker result. Every other figure is a
derivation, a prior null, or an expectation.
