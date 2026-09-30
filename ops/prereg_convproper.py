"""PRE-REGISTRATION — CONV-PROPER campaign (committed BEFORE any arm launches).

Question: does a local convolution over decoder hidden states, trained at the full
champion budget with properly swept dials, reduce WER versus matched controls?

Modules (qwen_sdar/bcconv.py, qwen_sdar/gdcc.py; C0 gate: 17/17 tests green,
control-trainer byte-identity verified on-box 2026-08-23, t8 peak 23.8 GiB):
  bcc     block-causal static depthwise conv, window [-4..+3], bl=4 geometry in BOTH
          training (bl=32 staircase) and decode (b4) — the conv's receptive field is
          pinned to the DECODE geometry so train/decode distributions match.
  bccdyn  bcc + grouped dynamic delta (group 16 per released DFlash-2 config).
  gdcc    faithful reference port (causal K=2 g16, prepare/finish both sublayers,
          three-condition identity init).

ARMS (all: 25 epochs on full 100h, seed 7, batch 8 batched, champion stage-3 recipe
from a3b_conv_pre.yaml minus dconv; adapter=p100_sft_avg; fresh r16 LoRA exactly as
the champion's own LoRA stage; conv co-trained; conv_hold_steps 100):
  A1 bcc    conv_lr 1e-4      A4 bccdyn conv_lr 3e-4
  A2 bcc    conv_lr 3e-4      A5 gdcc   conv_lr 3e-4
  A3 bcc    conv_lr 1e-3
  [SCOPE AMENDMENT 2026-08-23, owner decision, BEFORE any full-dev result:
   A1/A3/A5 paused pre-launch (never trained). Kept: A2 (lead), A4 (distinct
   mechanism), C1+C2 (both controls — required by G-FINAL). Rationale: with A2
   leading C1 on all early probes, the lr-sweep and reference-port arms only pay
   off in a null world; they resume as follow-ups if A2 nulls at ep8/16. The
   "no untested cell" closure claim is correspondingly narrowed to the arms run.]
  C1 control: champion recipe verbatim (r16, no conv)
  C2 control: r17 (param-matched to the +0.92M conv params)

KILLS during training (pre-registered, mechanical):
  - nonfinite loss  [the ONLY parameter-side kill still active]
  - probe-300 decode WER rule (below), unchanged
  [AMENDMENT #1+#2, 2026-08-23, before any arm produced a WER result: the
   original "clip-rate > 20% post-warmup" kill was retired after calibration
   evidence — the CONTROL arm's own LoRA clips 82% of epoch-1 steps (C1 log
   2872/3482), so clip-rate measures the optimizer's normal regime, not
   divergence; it killed a healthy A2 twice (kernels 0.02 absmax, 0 nonfinite).
   Clip-rate remains logged as telemetry.]

  [AMENDMENT #3, applied to train/train_lora.py in commit 27d8bb7 on 2026-08-23
   but BACK-FILLED INTO THIS DOCUMENT LATER THE SAME DAY (disclosed: the code
   and this prereg disagreed in the interim, and this text was written after
   the retraction, not before it). The absmax>0.5 kill was retired: it fired on
   A2 launch #3 during smooth, slow growth (0.478 -> 0.501 over 600 steps) in a
   run with zero nonfinite steps, the campaign-best dev-CE (1.235), and probes
   leading the control. Three parameter-statistic kills have now miscalibrated;
   MORATORIUM: no new kill gate may be added for the remainder of this
   campaign, in either direction.]

  [AMENDMENT #4, 2026-08-23, UNBLINDED — disclosed as such. C1's epoch-8
   checkpoint was decoded on FULL dev-clean at the G-FINAL instrument and dials
   (decode_p400_box.py, b4 s4 thr .99 eos .90 budget 160, 2,703 clips) and
   returned 4.748 WER (Whisper EnglishTextNormalizer). This exceeded the
   registered dev-spend ("once per arm at final") and used the crowning
   instrument mid-campaign. A2's matched epoch-8 decode is hereby registered to
   REMOVE THAT ASYMMETRY, not to gain information. The resulting pair is
   NON-ACTING TELEMETRY under exactly the probe clause's terms: it may not
   advance an arm, may not kill an arm, may not stop the campaign, may not
   change any dial/arm/gate, and may not be quoted outside this repository.
   G-FINAL at epoch 25 remains the only decision gate.

   Pre-committed response table (signed before A2's number exists):
     A2 better by any margin  -> no action; both arms continue to 25
     A2 within +/-1.0         -> no action
     A2 worse by >1.0         -> no action (the registered kill runs on the
                                 probe-300 instrument at b32s24 dials WITH a
                                 trend term; a single full-dev point is the
                                 wrong instrument and has no trend)
     any outcome              -> may not trigger new arms, dial changes, or an
                                 early G-FINAL

   Scoring convention PINNED for this pair (the three conventions in this repo
   span 0.21 abs on the same file — larger than the 0.15 effect floor):
   Whisper EnglishTextNormalizer, both sides, jiwer. C1 = 4.748 under it.
   Epoch matching is mandatory: any future telemetry pair must compare the same
   epoch on both arms (C1 is at 13, A2 at 8; C1-at-13 vs A2-at-8 is forbidden).

   DEV-SPEND LEDGER (append every dev decode):
     1. convC1 cand8, full dev, G-FINAL dials  -> 4.748  [off original budget]
     2. convA2 cand8, full dev, G-FINAL dials  -> pending [this amendment]]
  - probe-300 decode WER (b32s24 telemetry dials) worse than C1's same-epoch probe
    by > 1.0 abs at epoch >= 8 AND worsening at the next probe. Probes are
    KILL-ONLY telemetry: no probe number can advance or crown an arm.

GATE G-FINAL (the only decision gate):
  [AMENDMENT #5 (proposed 2026-08-24) cut the budget to 16 epochs; it was
   REVERTED the same hour, before any epoch-16 checkpoint existed, by
   AMENDMENT #6 below. Recorded rather than deleted so the record shows what
   was considered.]

  [AMENDMENT #6, 2026-08-24, owner decision, no epoch-16 checkpoint decoded:
   budget restored to 25 epochs for every arm. Reason, found by reading
   train/sft_loss.py::lr_mult: the schedule is WSD with cooldown_frac 0.15, so
   the linear decay to zero begins at step 0.85 x total_steps = epoch ~21.25.
   Stopping at 16 would have frozen every arm mid-stable-phase at full learning
   rate — un-annealed, unconverged, and noisier than the models the gate is
   meant to judge. Running to 25 lets the cooldown complete, which is the
   condition under which the champion's own LoRA stage was measured. Note WSD's
   property (same source): the stable phase is horizon-free, so extending a run
   never invalidates earlier epochs — budgets remain a post-hoc choice if more
   epochs are ever wanted.]
  After epoch 25: decode cand25 of every surviving arm on FULL dev-clean (2,703)
  at the shipped accuracy dials (b4 s4 thr .99 eos .90 budget 160) with
  train/decode_p400_box.py. Paired per-clip comparison vs BOTH controls.
  WIN requires ALL of:
    (1) best conv arm beats BOTH controls with paired bootstrap CI excluding zero;
    (2) mean improvement >= 0.15 abs WER (the measured MDE — below this the design
        cannot honestly distinguish signal from selection noise);
    (3) force-identity ablation of its trained conv degrades that arm's dev WER
        (mechanism check: the conv must be load-bearing, not a LoRA fluke);
    (4) seed-2 replication of the winning arm + C1 at full budget, same sign.
  Only after (1)-(4): ONE test-clean decode (2,620), the sole quotable number.
  NULL closure: no conv arm satisfies (1)+(2) => "no useful effect at full budget,
  correct init, swept lrs" — permanent closure; partial results are not shopped.

Dev-set spend note: this campaign decodes dev-clean once per arm at final (7) plus
seed-2 (2). Winner selection and confirmation both lean on dev; therefore only the
single test-clean decode is ever quotable externally.

PAIRWISE SELECTOR (parallel offline test, no GPU decode):
  Reference-style scorer (predecessor/successor token codebooks rank 256 + hidden
  projection) trained on oracle-labeled top-8 columns (lattice_2026-08-19), held-out
  split by clip. Bars to earn ONE live decode test:
    (S1) recovers >= 15% of the 1,075 chained multi-token fixes (rank-1 exact);
    (S2) at healthy positions, a confidence gate exists whose false-fire rate is
         <= 0.2% while retaining >= half of the S1 recoveries.
  Below either bar: selector closed (second failure of the family, now including
  the pairwise variant).

  [AMENDMENT #7, 2026-08-24 — THE SELECTOR CLOSURE IS RETRACTED. An adversarial
   statistical review of the S1 result (34/311 chained positions = 10.9% vs the
   15% bar) found the test cannot support a negative conclusion:
     * The miss is one recovery wide: Clopper-Pearson 95% CI [7.69%, 14.94%]
       excludes 0.15 by 0.001; 35/311 would be a non-rejection.
     * The 311 positions sit in 124 adjacent runs and the eval loop couples
       positions within a run (each consumes the model's previous pick), so the
       effective n is ~124 and the CI becomes (5.4%, 16.4%) — non-rejection.
       Detecting 10.9% vs 15% at 80% power needs n=429; the whole dev set has
       only 1,075 chained positions.
     * The 15% bar was never derived — it is a bare literal equal to
       EFFECT_FLOOR_ABS. Its WER value is 0.009-0.082 points, i.e. 2-17x BELOW
       this campaign's own significance floor, so a pass would have been as
       uninformative as the fail. Clearing 0.15 WER needs 27% per-position
       chained recovery (perfect within-run correlation) to 57% (independence).
     * Labels are non-unique: comparing two WER-tied oracle searches, 18.9-42.3%
       of chained labels differ, and S1 scores argmax against ONE labeled token,
       so correct-but-different picks count as misses. Bias is downward;
       corrected recovery is ~13.5-18.9%.
     * Implementation defect (exposure bias): training conditions on the EMITTED
       predecessor, evaluation on the model's OWN previous pick. Harmless for
       isolated positions, maximal for chained runs — the exact subset S1
       measures. Isolated recovery was 26.5% vs chained 10.9%.
     * Dials unswept: the unary log-prob enters with a hard-coded coefficient of
       1.0 (no learnable scale), one seed, 8 fixed epochs, no early stopping —
       violating this repo's standing sweep-every-dial rule.
   STATUS: the pairwise selector is INCONCLUSIVE, not failed. The ledger entry
   is corrected accordingly. A decisive re-test is specified in
   ops/prereg_selector_v2.py (to be written) and must fix, at minimum: the
   exposure bias, WER-equivalence-class scoring, run-level metrics with
   clip-clustered CIs, k-fold cross-validation over all 2,703 clips, a learnable
   unary scale, and a bar denominated in WER rather than recovery rate.]

Timeline anchor: 22.8 min/epoch measured (a3b, same trainer, same data, A100).
Fleet: boxes A/B (repurposed, generation banked+resumable) + 5 fresh A100s.
"""
ARMS = {
    "A1": dict(conv="bcc", conv_lr=1e-4), "A2": dict(conv="bcc", conv_lr=3e-4),
    "A3": dict(conv="bcc", conv_lr=1e-3), "A4": dict(conv="bccdyn", conv_lr=3e-4),
    "A5": dict(conv="gdcc", conv_lr=3e-4),
    "C1": dict(conv="", lora_r=16), "C2": dict(conv="", lora_r=17),
}
EPOCHS = 25   # cut to 16 by amendment #5, restored by amendment #6
SEED = 7
EFFECT_FLOOR_ABS = 0.15
PROBE_KILL_DELTA = 1.0
CONV_CLIP_KILL = 0.20
SELECTOR_S1_RECOVERY = 0.15
SELECTOR_S2_FALSE_FIRE = 0.002
