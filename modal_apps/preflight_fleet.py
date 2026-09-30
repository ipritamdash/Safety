"""preflight_fleet.py — PHASE-100 pre-flight screen fleet (overnight, 2026-08-10).

FROM-SCRATCH b32 screens on cold_b32_screen.yaml (see its header for why cold). Arms, each
a single change against the cold baseline pair:

  BASELINE   cold_s0, cold_s1              — the band every challenger must clear (G1 rule)
  C1         rm05, rm15                    — remasking p=0.05 / 0.15 (commit-once fix)
  C7         curr                          — width curriculum 8->32 (user's idea, from-scratch
                                             regime: the one the screens were built for)
  GROUNDING  grounded (6ep ce_weight=0 CTC-only, then 15ep normal, chained)
             cold21   (21ep — the COMPUTE-MATCHED control: same total updates as grounded)
  C4         warm100, warm1000, wsd, beta98 — optimizer dials (warmup, schedule, betas)
             NOTE beta98 needs code support? NO — betas are torch defaults; beta arm runs
             via env is NOT supported -> beta98 EXCLUDED tonight, recorded (needs a config
             key + one line in the optimizer build; morning item, not a midnight hack).
  M2         tap8, tap13                   — 896-d encoder-tap features, in_dim=896
  C5         (separate 2-epoch telemetry, cheap): b16x2, b16sqrt2 vs the cold_s0 first-2-ep
             reference — batch-16 LR compensation.

Every arm spawns detached; results land as /data/coldscreen/<tag>_ep*.pt + logs. Ranking
is a SEPARATE later step (paired-400 with the CI-in-instrument — no point-WER winners).

Run:  python3 ops/launch.py nisuhani567 - modal_apps/preflight_fleet.py::main
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal
import os as _os

_ROOT = pathlib.Path(__file__).resolve().parents[1]
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops", "pyyaml",
                 "jiwer==4.0.0", "whisper_normalizer==0.1.15", "wandb")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(_ROOT / "train"), remote_path="/root/train")
)
_wbk = _os.environ.get("WANDB_API_KEY")
_secrets = [modal.Secret.from_dict({"WANDB_API_KEY": _wbk})] if _wbk else []
app = modal.App("qwen-sdar-preflight")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

ARMS = {
    "cold_s0":  [],
    "cold_s1":  ["train.seed=1"],
    "rm05":     ["objective.remask_p=0.05"],
    "rm15":     ["objective.remask_p=0.15"],
    "curr":     ["train.width_schedule=[[1250, 8], [2500, 32]]"],
    "cold21":   ["train.epochs=21"],
    "warm100":  ["train.warmup_override=100"],
    "warm1000": ["train.warmup_override=1000"],
    "wsd":      ["train.lr_schedule=wsd"],
    "b16x2":    ["train.batch_clips=16", "train.lr_adapter=2e-3", "train.lr_s=2e-2",
                 "train.epochs=2"],
    "b16r2":    ["train.batch_clips=16", "train.lr_adapter=1.41e-3", "train.lr_s=1.41e-2",
                 "train.epochs=2"],
    "tap8":     ["train.in_dim=896", "data.shards=[m2_tap8_trainsplit.pt]",
                 "data.dev_clean=m2_tap8_dev_clean.pt"],
    "tap13":    ["train.in_dim=896", "data.shards=[m2_tap13_trainsplit.pt]",
                 "data.dev_clean=m2_tap13_dev_clean.pt"],
}


@app.function(image=img, gpu="A100", timeout=6 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def arm(label: str, overrides: list, config: str = "/root/train/cold_b32_screen.yaml",
        chain_from: str = ""):
    import json, os, re, subprocess
    # WARM-CONTAINER FIX (2026-08-11): a reused container's volume view predates commits
    # made after it started — a chained stage-2 spawn could not see stage-1's checkpoint.
    vol.reload()
    os.makedirs("/data/coldscreen", exist_ok=True)
    tag = f"pf_{label}"
    cmd = [sys.executable, "/root/train/train_sft.py", "--config", config,
           "--set", f"train.tag={tag}"] + list(overrides)
    if chain_from:
        cmd += [f"train.init_adapter={chain_from}", "train.restore_ctc_head=true"]
    print(f"[{tag}] {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"/data/coldscreen/{tag}.log", "w") as lf:
        lf.write(p.stdout)
    print(p.stdout[-2500:], flush=True)
    eps, dec = [], []
    for line in p.stdout.splitlines():
        m = re.search(r"^epoch\s+(\d+)\s+loss\s+([\d.]+)\s+ctc-dev-WER\s+([\d.]+)", line)
        if m:
            eps.append({"epoch": int(m.group(1)), "ctc_dev_wer": float(m.group(3))})
        m2 = re.search(r"\[decode-wer\]\s+([\d.]+)", line)
        if m2:
            dec.append(float(m2.group(1)))
    res = {"label": label, "rc": p.returncode, "epochs": eps, "probes": dec}
    with open(f"/data/coldscreen/{tag}_result.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.function(image=img, gpu="A100", timeout=8 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def grounded_chain():
    """6.5a3-from-scratch: 6 epochs CTC-only (ce_weight=0), then the standard 15 on top.
    Compared against cold21 (same 21 total epochs) — the compute-matched grounding test."""
    r1 = arm.local("grounded_ctc", ["train.ce_weight=0.0", "train.epochs=6"])
    if r1["rc"] != 0:
        return {"stage": 1, **r1}
    r2 = arm.local("grounded", [], chain_from="/data/coldscreen/pf_grounded_ctc_ep6.pt")
    return {"stage": 2, **r2}


@app.local_entrypoint()
def finish():
    """Resume the three arms the MODAL_PROFILE_B spend cap killed (2026-08-10 morning):
    cold21 (ep19/21), tap13 (ep5/15), grounded stage-2 (init staged from nisu). Same
    configs — train_sft's resume guard asserts identity; ckpts pre-staged on the target."""
    fs = [("cold21", arm.spawn("cold21", ARMS["cold21"])),
          ("tap13", arm.spawn("tap13", ARMS["tap13"])),
          ("grounded", arm.spawn("grounded", [],
                                 chain_from="/data/coldscreen/pf_grounded_ctc_ep6.pt"))]
    print("spawned:", [(l, f.object_id) for l, f in fs])
    for lab, f in fs:
        r = f.get()
        print(f"  {lab:10s} rc={r['rc']}  probes {r['probes']}")


# warm1000 was screened at batch8 = 3750 total steps -> warmup fraction ~0.27. Batch16
# halves the step count, so the ABSOLUTE 1000 exceeds the 6ep CTC stage (750 steps) and
# asserts. The bundle preserves the screened FRACTION: 200/750 (stage 1), 500/1875
# (stage 2). Recorded in PHASE100_RECIPE.md as a scaling decision, not a new dial.
BUNDLE = ["train.lr_schedule=wsd",
          "train.batch_clips=16", "train.lr_adapter=2e-3", "train.lr_s=2e-2",
          "train.seed=7"]


@app.function(image=img, gpu="A100", timeout=8 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def bundle_chain():
    """G5 bundle confirm (2026-08-10): ALL screen winners together on a FRESH seed —
    grounding chain (the 17.0 winner) + wsd + warmup1000 + batch16(x2 LR) + width
    curriculum (stage 2 only; CTC stage has no decode-width curriculum to speak of).
    Must beat grounded's 17.0 on the paired-400 before the recipe freezes."""
    r1 = arm.local("bundle_ctc", BUNDLE + ["train.ce_weight=0.0", "train.epochs=6",
                                           "train.warmup_override=200"])
    if r1["rc"] != 0:
        return {"stage": 1, **r1}
    # curriculum switch scaled the same way: screened 1250/3750 -> 625/1875 at batch16.
    r2 = arm.local("bundle", BUNDLE + ["train.warmup_override=500",
                                       "train.width_schedule=[[625, 8], [1250, 32]]"],
                   chain_from="/data/coldscreen/pf_bundle_ctc_ep6.pt")
    return {"stage": 2, **r2}


@app.function(image=img, gpu="A100", timeout=8 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def glen_chain(ctc_epochs: int, warmup1: int, tag: str):
    """C12 grounding-length screen (2026-08-10 night): the 6-epoch CTC stage was the one
    INHERITED dial left in the frozen recipe — validated inside the bundle but never
    varied. Arms 3ep/10ep, everything else = the bundle exactly, SAME seed 7: a
    single-variable comparison against the bundle's measured 14.81, not a composition
    test (that was G5's job). Stage-1 warmup keeps the 0.27 fraction: 100/375, 333/1250."""
    r1 = arm.local(f"{tag}_ctc", BUNDLE + ["train.ce_weight=0.0",
                                           f"train.epochs={ctc_epochs}",
                                           f"train.warmup_override={warmup1}"])
    if r1["rc"] != 0:
        return {"stage": 1, **r1}
    r2 = arm.local(tag, BUNDLE + ["train.warmup_override=500",
                                  "train.width_schedule=[[625, 8], [1250, 32]]"],
                   chain_from=f"/data/coldscreen/pf_{tag}_ctc_ep{ctc_epochs}.pt")
    return {"stage": 2, **r2}


@app.function(image=img, gpu="A100", timeout=8 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def betas_chain():
    """C4 remainder (2026-08-10 night): Adam beta2 0.98 vs default 0.999, in full bundle
    context, same seed 7 — single-variable vs the bundle's 14.81. beta2=0.98 is the
    standard alternative for shorter-horizon adaptation (faster second-moment decay)."""
    B = BUNDLE + ["train.adam_betas=[0.9, 0.98]"]
    r1 = arm.local("b98_ctc", B + ["train.ce_weight=0.0", "train.epochs=6",
                                   "train.warmup_override=200"])
    if r1["rc"] != 0:
        return {"stage": 1, **r1}
    r2 = arm.local("b98", B + ["train.warmup_override=500",
                               "train.width_schedule=[[625, 8], [1250, 32]]"],
                   chain_from="/data/coldscreen/pf_b98_ctc_ep6.pt")
    return {"stage": 2, **r2}


@app.function(image=img, gpu="A100", timeout=6 * 3600, volumes={"/data": vol},
              memory=32768, secrets=_secrets)
def revision_pair():
    """C1 revision test on the recipe model (2026-08-10 night): continue-train the bundle
    checkpoint (14.81) 5 epochs WITH remask_p=0.05 vs a control continuation WITHOUT —
    same seed/steps, so the pair isolates revision training from mere extra training.
    Both then rank on the paired-400. A positive puts remasking back in the 100h recipe;
    a null defers it to the 100h-checkpoint version of this same test."""
    # no width_schedule: continuation runs at the config's fixed bl=32 (curriculum was a
    # from-scratch grounding aid; a converged model continues at full width).
    common = BUNDLE + ["train.epochs=5", "train.warmup_override=100",
                       "train.init_adapter=/data/coldscreen/pf_bundle_ep15.pt",
                       "train.restore_ctc_head=true"]
    rs = [("rev05", arm.local("rev05", common + ["objective.remask_p=0.05"])),
          ("revctl", arm.local("revctl", common))]
    return {lab: {"rc": r["rc"], "probes": r["probes"]} for lab, r in rs}


@app.local_entrypoint()
def b32batch():
    """Batch-32 matched-updates screen (2026-08-11): the b16long result (bigger batch +
    matched updates + scaled LR = better) demands testing one step further. batch 32,
    LR x4 linear (8e-3 unstable risk — clip/kill gates armed by watching), epochs doubled
    again (24 CTC / 60 joint = same update counts as b8ctl/b16long), seed 7.
    PRE-REGISTERED: separated-better than b16long 10.07 -> batch32 enters the launch
    config; tie/worse -> batch16 ships with the ladder closed."""
    B = ["train.lr_schedule=wsd", "train.seed=7",
         "train.batch_clips=32", "train.lr_adapter=4e-3", "train.lr_s=4e-2"]
    f = arm.spawn("b32b_ctc", B + ["train.ce_weight=0.0", "train.epochs=24",
                                   "train.warmup_override=400"])
    print(f"spawned b32b_ctc -> {f.object_id}", flush=True)
    r1 = f.get()
    if r1["rc"] == 0:
        f2 = arm.spawn("b32b", B + ["train.epochs=60", "train.warmup_override=1000",
                                    "train.width_schedule=[[1250, 8], [2500, 32]]"],
                       chain_from="/data/coldscreen/pf_b32b_ctc_ep24.pt")
        print(f"spawned b32b -> {f2.object_id}", flush=True)
        print(f2.get())


@app.local_entrypoint()
def b16long():
    """Equal-UPDATES disambiguation (2026-08-10): b8ctl beat the bundle at equal epochs —
    but with 2x the updates (3750 vs 1875). This arm: batch16 + 2xLR at 30 joint epochs =
    exactly b8ctl's update count, same seed 7, same warmup/curriculum absolutes in steps.
    PRE-REGISTERED: ties b8ctl (11.65) -> batch16 kept with doubled epochs; separated-worse
    -> batch16 costs accuracy, recipe reverts to batch 8."""
    B = BUNDLE
    f = arm.spawn("b16long_ctc", B + ["train.ce_weight=0.0", "train.epochs=12",
                                      "train.warmup_override=400"])
    print(f"spawned b16long_ctc -> {f.object_id}", flush=True)
    r1 = f.get()
    if r1["rc"] == 0:
        f2 = arm.spawn("b16long", B + ["train.epochs=30", "train.warmup_override=1000",
                                       "train.width_schedule=[[1250, 8], [2500, 32]]"],
                       chain_from="/data/coldscreen/pf_b16long_ctc_ep12.pt")
        print(f"spawned b16long -> {f2.object_id}", flush=True)
        print(f2.get())


@app.local_entrypoint()
def b8ctl():
    """Bundle-at-batch-8 (2026-08-10, user question): same seed 7, the batch CLUSTER
    reverted (8 + lr 1e-3/1e-2) with the original screened step absolutes (warmup 400/1000,
    curriculum 1250/2500 — the exact values the fractions came from). Single-cluster
    comparison vs bundle 14.81: tie = batch16 costs nothing (adopt for cost); b8 sep-better
    = batch16 DOES cost accuracy and the recipe reverts it."""
    B = ["train.lr_schedule=wsd", "train.seed=7"]
    f = arm.spawn("b8ctl_ctc", B + ["train.ce_weight=0.0", "train.epochs=6",
                                    "train.warmup_override=400"])
    print(f"spawned b8ctl_ctc -> {f.object_id}", flush=True)
    r1 = f.get()
    if r1["rc"] == 0:
        f2 = arm.spawn("b8ctl", B + ["train.warmup_override=1000",
                                     "train.width_schedule=[[1250, 8], [2500, 32]]"],
                       chain_from="/data/coldscreen/pf_b8ctl_ctc_ep6.pt")
        print(f"spawned b8ctl -> {f2.object_id}", flush=True)
        print(f2.get())


@app.local_entrypoint()
def nocurr():
    """Bundle-minus-curriculum (2026-08-10, user question): same seed 7, single variable —
    does the width curriculum earn its seat in the composition? Tie/win vs bundle 14.81 =
    curriculum drops; loss = curriculum stays with same-seed evidence."""
    B = BUNDLE
    f = arm.spawn("nocurr_ctc", B + ["train.ce_weight=0.0", "train.epochs=6",
                                     "train.warmup_override=200"])
    print(f"spawned nocurr_ctc -> {f.object_id}", flush=True)
    r1 = f.get()
    if r1["rc"] == 0:
        f2 = arm.spawn("nocurr", B + ["train.warmup_override=500"],
                       chain_from="/data/coldscreen/pf_nocurr_ctc_ep6.pt")
        print(f"spawned nocurr -> {f2.object_id}", flush=True)
        print(f2.get())


@app.local_entrypoint()
def tap8_arm():
    """M2 tap8 screen — features re-extracted server-side 2026-08-10 (manifest verified:
    2682 train + 2703 dev). Same from-scratch screen as tap13; G1 rule vs cold_s0/s1."""
    f = arm.spawn("tap8", ARMS["tap8"])
    print(f"spawned tap8 -> {f.object_id}", flush=True)
    r = f.get()
    print(f"tap8 rc={r['rc']} probes {r['probes']}")


@app.local_entrypoint()
def clip2():
    """Clip harshness test (2026-08-10 night, user question): bundle context, same seed 7,
    single variable clip=2.0 vs the bundle's 1.0 (which fires on ~50% of steps). Verdict
    vs bundle 14.81 under the pre-registered rule: adopt only on CI separation."""
    B = BUNDLE + ["train.clip=2.0"]
    f = arm.spawn("clip2_ctc", B + ["train.ce_weight=0.0", "train.epochs=6",
                                    "train.warmup_override=200"])
    print(f"spawned clip2_ctc -> {f.object_id}", flush=True)
    r1 = f.get()
    if r1["rc"] == 0:
        f2 = arm.spawn("clip2", B + ["train.warmup_override=500",
                                     "train.width_schedule=[[625, 8], [1250, 32]]"],
                       chain_from="/data/coldscreen/pf_clip2_ctc_ep6.pt")
        print(f"spawned clip2 -> {f2.object_id}", flush=True)
        print(f2.get())


@app.local_entrypoint()
def ledger_arms():
    """Promoted ledger arms (2026-08-11): milder EOS doses (0.3/0.5 — the 0.1 failure did
    not close the 47% question) + cooldown_frac bracket (0.15 never swept). All bundle
    context, seed 7, single variable, vs bundle 14.81 pairs."""
    def chain(tag, extra1, extra2):
        B = ["train.lr_schedule=wsd", "train.batch_clips=16", "train.lr_adapter=2e-3",
             "train.lr_s=2e-2", "train.seed=7"]
        r1 = arm.spawn(tag+"_ctc", B + extra1 + ["train.ce_weight=0.0", "train.epochs=6",
                                                 "train.warmup_override=200"])
        return (tag, r1, B, extra2)
    started = [chain("eosw03", ["objective.eos_pad_weight=0.3"], ["objective.eos_pad_weight=0.3"]),
               chain("eosw05", ["objective.eos_pad_weight=0.5"], ["objective.eos_pad_weight=0.5"]),
               chain("cd10",  ["train.cooldown_frac=0.10"], ["train.cooldown_frac=0.10"]),
               chain("cd25",  ["train.cooldown_frac=0.25"], ["train.cooldown_frac=0.25"])]
    print("stage-1 spawned:", [(t, f.object_id) for t, f, _, _ in started], flush=True)
    for tag, f, B, extra2 in started:
        r1 = f.get()
        if r1["rc"] != 0:
            print(f"{tag} stage1 FAILED rc={r1['rc']}"); continue
        f2 = arm.spawn(tag, B + extra2 + ["train.warmup_override=500",
                                          "train.width_schedule=[[625, 8], [1250, 32]]"],
                       chain_from=f"/data/coldscreen/pf_{tag}_ctc_ep6.pt")
        print(f"{tag} stage2 -> {f2.object_id}", flush=True)
        r2 = f2.get(); print(f"  {tag} rc={r2['rc']} probes {r2['probes']}")


@app.local_entrypoint()
def cd25_resume():
    """cd25 stage-2 continuation (2026-08-11): the aryan spend cap killed it at ep6/15
    (and its stored result json is a STALE rc=1 from the pre-vol.reload() crash — do not
    trust the old file). Args are BYTE-IDENTICAL to ledger_arms' cd25 stage-2 spawn; the
    resume checkpoint pf_cd25.pt carries rng/opt state and the _MUST guard validates."""
    B = ["train.lr_schedule=wsd", "train.batch_clips=16", "train.lr_adapter=2e-3",
         "train.lr_s=2e-2", "train.seed=7"]
    f2 = arm.spawn("cd25", B + ["train.cooldown_frac=0.25"] +
                   ["train.warmup_override=500",
                    "train.width_schedule=[[625, 8], [1250, 32]]"],
                   chain_from="/data/coldscreen/pf_cd25_ctc_ep6.pt")
    print(f"cd25 stage2 resume -> {f2.object_id}", flush=True)
    r2 = f2.get(); print(f"  cd25 rc={r2['rc']} probes {r2['probes']}")


@app.local_entrypoint()
def p100rev():
    """C1 revision pair on the SELECTED 100h SFT checkpoint (review-corrected params:
    lr 3e-4 shared — 2e-3 is a measured hazard on converged weights; warmup 50 for a 3ep
    continuation; fresh tags). Control absorbs the extra-training effect; only remask
    differs. Null => 'not adopted', never 'dead' (subset operating-point caveat)."""
    COMMON = ["train.lr_schedule=wsd", "train.seed=7", "train.batch_clips=16",
              "train.lr_adapter=3.0e-4", "train.lr_s=3.0e-3",
              "train.epochs=3", "train.warmup_override=50",
              "train.init_adapter=/data/p100/p100_sft_final.pt",
              "train.restore_ctc_head=true"]
    fs = [("p100rev05", arm.spawn("p100rev05", COMMON + ["objective.remask_p=0.05"])),
          ("p100revctl", arm.spawn("p100revctl", COMMON))]
    print("spawned:", [(l, f.object_id) for l, f in fs], flush=True)
    for lab, f in fs:
        r = f.get()
        print(f"  {lab} rc={r['rc']} probes {r['probes']}")


@app.local_entrypoint()
def eosw():
    """C14 screen (2026-08-10 night, audit-quantified: ~47% of bl=32 supervised CE is
    pad-EOS). Bundle context, same seed 7, single variable: eos_pad_weight=0.1 keeps the
    real EOS at weight 1.0 and down-weights only the padding copies. vs bundle 14.81."""
    B = BUNDLE + ["objective.eos_pad_weight=0.1"]
    f = arm.spawn("eosw01_ctc", B + ["train.ce_weight=0.0", "train.epochs=6",
                                     "train.warmup_override=200"])
    print(f"spawned eosw01_ctc -> {f.object_id}", flush=True)
    r1 = f.get()
    if r1["rc"] == 0:
        f2 = arm.spawn("eosw01", B + ["train.warmup_override=500",
                                      "train.width_schedule=[[625, 8], [1250, 32]]"],
                       chain_from="/data/coldscreen/pf_eosw01_ctc_ep6.pt")
        print(f"spawned eosw01 -> {f2.object_id}", flush=True)
        print(f2.get())


@app.local_entrypoint()
def revision():
    f = revision_pair.spawn()
    print(f"spawned revision_pair -> {f.object_id}", flush=True)
    print(f.get())


@app.local_entrypoint()
def betas98():
    f = betas_chain.spawn()
    print(f"spawned betas_chain -> {f.object_id}", flush=True)
    print(f.get())


@app.local_entrypoint()
def glen():
    fs = [("g3", glen_chain.spawn(3, 100, "g3")), ("g10", glen_chain.spawn(10, 333, "g10"))]
    print("spawned:", [(l, f.object_id) for l, f in fs], flush=True)
    for lab, f in fs:
        r = f.get()
        print(f"  {lab} rc={r['rc']} probes {r['probes']}")


@app.local_entrypoint()
def bundle():
    f = bundle_chain.spawn()
    print(f"spawned bundle_chain -> {f.object_id}", flush=True)
    print(f.get())


@app.local_entrypoint()
def proj2_arm():
    """From-scratch deep-adapter screen (2026-08-10, user-mandated regime fix): the M1/C17
    warm-started evidence cannot inform a from-scratch phase, so the deep projector gets
    the SAME from-scratch screen as every other candidate. adapter_kind=proj2 is zero-init
    residual — starts identical to the proven conv adapter, so any divergence is the deep
    correction itself. Judged under G1 vs cold_s0/s1. convstack stays excluded from-scratch:
    three documented stalls near WER 1.0."""
    f = arm.spawn("proj2", ["train.adapter_kind=proj2"])
    print(f"spawned proj2 -> {f.object_id}", flush=True)
    r = f.get()
    print(f"proj2 rc={r['rc']} probes {r['probes']}")


@app.local_entrypoint()
def convstack_arm():
    """From-scratch convstack screen (2026-08-10). Reviewed before launch: the current
    convstack is zero-init residual in BOTH its temporal blocks (pointwise convs zeroed)
    and its deep projector, so at init it computes exactly what the conv adapter computes —
    the three historical from-scratch stalls were the pre-residual form and do not apply.
    Same G1 rule, same config, judged vs cold_s0/s1."""
    f = arm.spawn("convstack", ["train.adapter_kind=convstack"])
    print(f"spawned convstack -> {f.object_id}", flush=True)
    r = f.get()
    print(f"convstack rc={r['rc']} probes {r['probes']}")


@app.local_entrypoint()
def finish_grounded():
    """Grounded stage-2 alone — its first finish launch died on the (silently un-staged)
    init file while cold21/tap13 kept running; relaunching all of finish would double-run
    those two live arms and let two writers trample one checkpoint."""
    f = arm.spawn("grounded", [], chain_from="/data/coldscreen/pf_grounded_ctc_ep6.pt")
    print(f"spawned grounded -> {f.object_id}", flush=True)
    r = f.get()
    print(f"grounded rc={r['rc']} probes {r['probes']}")


@app.local_entrypoint()
def main():
    fs = [(lab, arm.spawn(lab, ov)) for lab, ov in ARMS.items()]
    g = grounded_chain.spawn()
    print(f"spawned {len(fs)} arms + grounded chain -> {g.object_id}")
    for lab, f in fs:
        r = f.get()
        print(f"  {lab:10s} rc={r['rc']}  probes {r['probes']}")
    print("grounded:", g.get())
