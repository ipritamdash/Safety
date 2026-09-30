"""stage2_grid.py — Stage 1b (lists) + Stage 2 (the honest test) on Modal H100.

STAGE 1b: 4,000 fresh training clips (dev-holdout and the 300 pilot clips
excluded), candidate lists via make_nbest — greedy + K=8 sampled, no-score
(training re-scores live), commit-pass ledger recorded per hypothesis so the
same lists serve trajectory-replay proving later. Dump sharded 4-ways in
parallel, merged, then audited (distinct-hyp fraction, duplicates, stamp).

STAGE 2: calibrate detector kills on the init LoRA, then SIX CELLS IN PARALLEL
— lr {1e-6, 3e-6, 1e-5} x tau {1, 2} — each 6,000 steps (4,000 clips x 1.5
passes), accumulation 8, all detectors armed. Winner by the FROZEN rule:
lowest mean MWER term over the final quarter of training steps, no detector
trips; held-out score never selects. Then the held-out floor gate: decode the
init LoRA and the winner on FULL dev-clean (2,703 clips), paired
speaker-agnostic bootstrap; winner must be no worse than init + 0.15.

Every artifact lands on rl-backup-2026-09:/stage2/ and is committed as it goes.

Launch:  MODAL_PROFILE=<ws> modal run --detach modal_apps/stage2_grid.py
"""
import os
import pathlib
import sys

import modal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==4.52.3", "accelerate",
                 "huggingface_hub", "safetensors", "sentencepiece", "peft",
                 "numpy", "einops", "jiwer", "whisper_normalizer", "pyyaml")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "train"),
                   remote_path="/root/train")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "eval"),
                   remote_path="/root/eval")
)
app = modal.App("qwen-sdar-stage2")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=False)
bkp = modal.Volume.from_name("rl-backup-2026-09", create_if_missing=False)

N_CLIPS = 4000
N_PILOT = 300            # pilot took the first 300 non-holdout of shard 0
K = 8
SEED = 7
MAX_STEPS = 6000         # 4,000 clips x 1.5 passes
ACCUM = 8
CELLS = [(lr, tau) for lr in (1e-6, 3e-6, 1e-5) for tau in (1.0, 2.0)]
OUT = "/bkp/stage2"
INIT_LORA = "/bkp/p100_champion_chain/interp50_v2.pt"
ADAPTER = "/bkp/p100_champion_chain/p100_sft_avg.pt"


def _model_stack():
    """Load frozen base + init LoRA + adapter; return decode closures."""
    import torch
    sys.path.insert(0, "/root/train")
    sys.path.insert(0, "/root")
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, \
        MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    def build(lora_path):
        model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                       repo=SDAR_REPO, revision=SDAR_REVISION)
        model.requires_grad_(False)
        lc = torch.load(lora_path, weights_only=False, map_location="cpu")
        r = next(v.shape[0] for k, v in lc["lora"].items() if "lora_A" in k)
        rc = lc.get("run_config") or lc.get("objective") or {}
        model = get_peft_model(model, LoraConfig(
            r=r, lora_alpha=int(rc.get("lora_alpha", 2 * r)), lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
        inc = set_peft_model_state_dict(model, lc["lora"])
        assert not getattr(inc, "unexpected_keys", None)
        missing = [k for k in getattr(inc, "missing_keys", []) if "lora_" in k]
        assert not missing, f"LoRA misses {missing[:4]}"
        model.eval()
        st = torch.load(ADAPTER, weights_only=False, map_location="cuda")
        embed = model.get_input_embeddings()
        ad = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                     stride=st.get("adapter_stride", 1),
                     adapter_kind=st.get("adapter_kind", "conv"),
                     target_rms=measure_embedding_rms(embed.weight)
                     ).to("cuda").float()
        ad.load_state_dict(st["adapter"])
        ad.eval()
        return model, tok, embed, ad, MASK_ID, EOS_IDS
    return build


@app.function(image=img, timeout=1800, volumes={"/data": vol, "/bkp": bkp},
              memory=65536)
def prep_feats():
    """Select 4,000 fresh clips (holdout + pilot excluded) into one feats file."""
    import json
    import torch
    os.makedirs(OUT, exist_ok=True)
    # pre-flight (review B3): every input this campaign needs must exist NOW,
    # not at the last step after $100 of grid compute.
    for path in (INIT_LORA, ADAPTER, "/data/dev_clean_feats.pt",
                 "/data/dev_split_100h.json", "/data/feats100h_shard0.pt"):
        assert os.path.exists(path), f"MISSING INPUT: {path}"
    if os.path.exists(f"{OUT}/stage2_feats.pt"):
        try:
            d = torch.load(f"{OUT}/stage2_feats.pt", weights_only=False,
                           map_location="cpu")
            assert len(d) == N_CLIPS and d[0]["features"].numel() > 0
            del d
            return "exists (revalidated, loads clean)"
        except Exception as e:
            print(f"[prep] existing feats file BAD ({e}); rebuilding", flush=True)
            os.remove(f"{OUT}/stage2_feats.pt")
    dev_ids = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    picked = []
    pilot_seen = 0
    for sh in range(4):
        if len(picked) >= N_CLIPS:
            break
        shard = torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False,
                           map_location="cpu")
        for c in shard:
            if c["idx"] in dev_ids:
                continue
            if pilot_seen < N_PILOT:      # skip exactly the pilot's clips:
                pilot_seen += 1           # first 300 non-holdout of shard 0
                continue
            picked.append({"features": c["features"], "text": c["text"],
                           "idx": c["idx"]})
            if len(picked) >= N_CLIPS:
                break
        del shard
    assert len(picked) == N_CLIPS, f"only {len(picked)} clips"
    torch.save(picked, f"{OUT}/stage2_feats.pt.tmp")
    # round-trip load check: a 1.3GB transfer/write that corrupts must fail
    # HERE, not at cell start (2026-09-05 incident: a laptop-relayed copy was
    # silently corrupt and killed the grid launch)
    chk = torch.load(f"{OUT}/stage2_feats.pt.tmp", weights_only=False,
                     map_location="cpu")
    assert len(chk) == N_CLIPS and chk[0]["features"].numel() > 0
    del chk
    os.replace(f"{OUT}/stage2_feats.pt.tmp", f"{OUT}/stage2_feats.pt")
    bkp.commit()
    return f"{N_CLIPS} clips, idx {picked[0]['idx']}..{picked[-1]['idx']}"


def _run_with_commits(cmd):
    """Run a long subprocess, committing the volume every 5 min so checkpoints
    and resumable jsonl survive a container crash (review B2)."""
    import subprocess
    import time
    p = subprocess.Popen(cmd)
    while p.poll() is None:
        time.sleep(300)
        bkp.commit()
    bkp.commit()
    return p.returncode


@app.function(image=img, gpu="H100", timeout=4 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def dump_shard(shard_i: int, num_shards: int = 4):
    """One shard of the stage-1b list dump (make_nbest --no-score)."""
    out = f"{OUT}/lists_shard{shard_i}.jsonl"
    rc = _run_with_commits(
        [sys.executable, "/root/train/make_nbest.py",
         "--feats", f"{OUT}/stage2_feats.pt",
         "--lora", INIT_LORA, "--adapter", ADAPTER,
         "--out", out, "--K", str(K), "--temperature", "1.0",
         "--seed", str(SEED + shard_i), "--no-score",
         "--num-shards", str(num_shards), "--shard", str(shard_i)])
    assert rc == 0, f"shard {shard_i} failed"
    return shard_i


@app.function(image=img, timeout=1800, volumes={"/bkp": bkp}, memory=32768)
def merge_and_audit():
    """Merge shard files into one list file; audit; write the audit record."""
    import json
    recs, stamps = {}, []
    for sh in range(4):
        for line in open(f"{OUT}/lists_shard{sh}.jsonl"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "__stamp__" in r:
                stamps.append(r["__stamp__"])   # one per shard (seeds differ)
                continue
            recs[r["i"]] = r
    assert len(recs) == N_CLIPS, f"merged {len(recs)} != {N_CLIPS}"
    # audit + gates FIRST (review m3): no merged file exists unless it passed
    n_hyps = [len(r["hyps"]) for r in recs.values()]
    n_signal = sum(1 for r in recs.values()
                   if len({(h["S"], h["D"], h["I"]) for h in r["hyps"]}) > 1)
    missing_cp = sum(1 for r in recs.values()
                     for h in r["hyps"]
                     if len(h.get("commit_pass", [])) != len(h["toks"]))
    audit = {"clips": len(recs), "mean_hyps": sum(n_hyps) / len(n_hyps),
             "min_hyps": min(n_hyps),
             "signal_frac": n_signal / len(recs),
             "hyps_missing_commit_pass": missing_cp,
             "stamps": stamps}
    json.dump(audit, open(f"{OUT}/list_audit.json", "w"), indent=1)
    bkp.commit()
    assert audit["signal_frac"] >= 0.15, f"AUDIT FAIL: {audit}"
    assert missing_cp == 0, f"AUDIT FAIL: {missing_cp} hyps lack commit_pass"
    tmp = f"{OUT}/stage2_lists.jsonl.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps({"__stamp__": stamps[0],
                            "__all_stamps__": stamps}) + "\n")
        for i in sorted(recs):
            f.write(json.dumps(recs[i]) + "\n")
    os.replace(tmp, f"{OUT}/stage2_lists.jsonl")
    bkp.commit()
    return audit


@app.function(image=img, timeout=600, volumes={"/data": vol}, memory=32768)
def verify_dev_spk():
    import torch, collections
    d = torch.load("/data/dev_clean_feats.pt", weights_only=False,
                   map_location="cpu")
    spk = [str(c.get("spk", "unk")) for c in d]
    c = collections.Counter(spk)
    n_real = len([k for k in c if k != "unk"])
    return {"clips": len(spk), "distinct_speakers": n_real,
            "unk": c.get("unk", 0), "ok": c.get("unk", 0) == 0 and n_real >= 5}


@app.function(image=img, timeout=1200, volumes={"/bkp": bkp}, memory=32768)
def verify_join():
    """Definitive: does the feats file on the volume match the lists file on the
    volume, by the trainer's exact text-join, RIGHT NOW?"""
    import json, hashlib, torch
    fp = f"{OUT}/stage2_feats.pt"; lp = f"{OUT}/stage2_lists.jsonl"
    fsha = hashlib.sha256(open(fp,"rb").read()).hexdigest()[:16]
    feats = torch.load(fp, weights_only=False, map_location="cpu")
    lists, stamp = {}, None
    for l in open(lp):
        r = json.loads(l)
        if "__stamp__" in r: stamp = r["__stamp__"]; continue
        lists[r["i"]] = r
    mism = [i for i in range(min(len(feats), len(lists)))
            if feats[i]["text"] != lists[i]["ref"]]
    res = {"feats_file_sha": fsha, "list_stamp_feats_sha": stamp.get("feats_sha"),
           "n_feats": len(feats), "n_lists": len(lists),
           "mismatches": len(mism), "first_mism": mism[:3],
           "feats0": feats[0]["text"][:40], "list0": lists[0]["ref"][:40]}
    # MAJOR-2 fix: assert, don't just report — a decorative check protects nothing
    assert res["mismatches"] == 0, f"feats/list TEXT mismatch: {res}"
    assert res["n_feats"] == res["n_lists"] == N_CLIPS, f"count mismatch: {res}"
    assert res["feats_file_sha"] == res["list_stamp_feats_sha"], \
        f"feats SHA != list-stamp feats_sha (wrong feats file on volume): {res}"
    return res


@app.function(image=img, timeout=1200, volumes={"/bkp": bkp}, memory=32768)
def verify_feats():
    import torch
    import os as _os
    path = f"{OUT}/stage2_feats.pt"
    st = _os.stat(path)
    try:
        d = torch.load(path, weights_only=False, map_location="cpu")
        ok = (len(d), d[0]["features"].shape, d[-1]["idx"])
        return f"LOADS OK: {ok}, bytes={st.st_size}"
    except Exception as e:
        return f"CORRUPT: {e!r}, bytes={st.st_size}"


@app.function(image=img, timeout=600, volumes={"/bkp": bkp})
def open_kills():
    import json
    return json.dumps(json.load(open(f"{OUT}/calibration.json"))["kills"])


@app.function(image=img, gpu="H100", timeout=2 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def calibrate():
    """Init-LoRA detector baseline -> kill thresholds (count-guarded)."""
    import json
    import subprocess
    import yaml
    cfg = {"train": {"tag": "s2_cal", "ckpt_dir": OUT, "seed": SEED,
                     "lr_lora": 1e-6, "epochs": 1, "bl": 32,
                     "init_lora": INIT_LORA, "adapter_ckpt": ADAPTER,
                     "bl_probe": 4, "probe_steps": 4, "calibrate": True},
           "data": {"feats": f"{OUT}/stage2_feats.pt",
                    "nbest": f"{OUT}/stage2_lists.jsonl"}}
    yaml.safe_dump(cfg, open(f"{OUT}/s2_cal.yaml", "w"))
    p = subprocess.run([sys.executable, "/root/train/train_mwer.py",
                        "--config", f"{OUT}/s2_cal.yaml"])
    assert p.returncode == 0, "calibration failed"
    cal = [json.loads(l) for l in open(f"{OUT}/s2_cal_metrics.jsonl")][-1]
    kills = {"dshare_kill": round(cal["dshare"] + 0.12, 3),
             "dcount_base": int(cal["D"]),
             "lenratio_kill": round(cal["len_ratio"] - 0.05, 3),
             "lenratio_hi_kill": round(cal["len_ratio"] + 0.05, 3)}
    json.dump({"cal": cal, "kills": kills},
              open(f"{OUT}/calibration.json", "w"), indent=1)
    bkp.commit()
    return kills


@app.function(image=img, gpu="H100", timeout=8 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def run_cell(lr: float, tau: float, kills: dict):
    """One grid cell: 6,000 steps with all detectors armed."""
    import json
    import subprocess
    import yaml
    tag = f"s2_lr{lr:g}_tau{tau:g}"
    cfg = {"train": {"tag": tag, "ckpt_dir": OUT, "seed": SEED,
                     "lr_lora": lr, "tau": tau, "epochs": 2,
                     "max_steps": MAX_STEPS, "accum_steps": ACCUM,
                     "bl": 32, "init_lora": INIT_LORA,
                     "adapter_ckpt": ADAPTER,
                     "probe_every": 500, "save_steps": 1000,
                     "bl_probe": 4, "probe_steps": 4, **kills},
           "data": {"feats": f"{OUT}/stage2_feats.pt",
                    "nbest": f"{OUT}/stage2_lists.jsonl"}}
    # MAJOR-1 cross-launch interlock: if this tag already finished (result.json
    # present) a second concurrent `modal run` must NOT re-run it and race the
    # files — return the existing result. (The within-launch starmap already
    # dispatches each tag once; this guards a stray second entrypoint.)
    if os.path.exists(f"{OUT}/{tag}_result.json"):
        import json as _j
        r = _j.load(open(f"{OUT}/{tag}_result.json"))
        print(f"[{tag}] result exists — skipping re-run (cross-launch guard)",
              flush=True)
        bkp.commit()
        return r
    yaml.safe_dump(cfg, open(f"{OUT}/{tag}.yaml", "w"))
    # review B1: a metrics file with NO resume checkpoint is stale residue from
    # an earlier attempt — purge it so it cannot contaminate selection.
    if (os.path.exists(f"{OUT}/{tag}_metrics.jsonl")
            and not os.path.exists(f"{OUT}/{tag}.pt")):
        os.remove(f"{OUT}/{tag}_metrics.jsonl")
    rc = _run_with_commits([sys.executable, "/root/train/train_mwer.py",
                            "--config", f"{OUT}/{tag}.yaml"])
    # review B1: only the DETECTOR path writes {tag}_killed.pt. Any other
    # nonzero exit is infrastructure and must raise, not score as a lost cell.
    killed = os.path.exists(f"{OUT}/{tag}_killed.pt")
    assert rc == 0 or killed, f"{tag}: infra failure (exit {rc}, no kill state)"
    rows = [json.loads(l) for l in open(f"{OUT}/{tag}_metrics.jsonl")]
    train_rows = [r for r in rows if r.get("kind") == "train"]
    assert train_rows, f"{tag}: no training metrics — infra failure"
    if not killed:
        assert os.path.exists(f"{OUT}/{tag}_cand_final.pt"), \
            f"{tag}: non-killed cell has no cand_final — silent infra failure"
    # FROZEN selection metric (B1 fix 2026-09-05, VERIFIED landed): the tau=1
    # selection value from the FINAL train row — a sliding 1,500-clip mean at
    # FIXED tau=1 (mwer_loss sel_tau1) so tau=1 and tau=2 cells are comparable.
    # r["mwer"] would tau-bias tau=2 cells toward 0 AND is a cumulative-from-
    # epoch-start mean, not recent state. Lower = better; min() at winner stays.
    sel = train_rows[-1]["sel_tau1_recent"]
    result = {"tag": tag, "lr": lr, "tau": tau, "killed": killed,
              "selection_metric": sel, "n_train_rows": len(train_rows),
              "final": train_rows[-1]}
    
    json.dump(result, open(f"{OUT}/{tag}_result.json", "w"), indent=1)
    bkp.commit()
    return result


@app.function(image=img, gpu="H100", timeout=4 * 3600,
              volumes={"/data": vol, "/bkp": bkp}, memory=65536)
def dev_decode(lora_path: str, out_name: str):
    """Full dev-clean greedy decode at shipped dials -> pairs jsonl."""
    import json
    import torch
    build = _model_stack()
    from lora_loss import prefix_of
    from batched_decode import batched_stair_decode
    model, tok, embed, ad, MASK_ID, EOS_IDS = build(lora_path)
    nl_id = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([MASK_ID], device="cuda")).detach()
    clips = torch.load("/data/dev_clean_feats.pt", weights_only=False,
                       map_location="cpu")
    n = len(clips)
    B = 16
    # emit a decode-ordered speaker list ONCE (dev feats carry 'spk') so the
    # floor gate runs the speaker-clustered bootstrap, not the anti-conservative
    # iid one (review MAJOR 3). Same order as the pairs file below.
    if not os.path.exists(f"{OUT}/dev_speakers.json"):
        json.dump([str(c.get("spk", "unk")) for c in clips],
                  open(f"{OUT}/dev_speakers.json", "w"))
    with open(f"{OUT}/{out_name}", "w") as f, torch.no_grad():
        for i0 in range(0, n, B):
            sl = list(range(i0, min(i0 + B, n)))
            pres = [prefix_of(ad, clips[i]["features"].float(), embed, nl_id,
                              "cuda", bl=4) for i in sl]
            outs = batched_stair_decode(
                lambda x, am: model(inputs_embeds=x, attention_mask=am).logits,
                lambda ids: embed(ids.to("cuda")), mask_e, pres, EOS_IDS,
                token_budget=160, bl=4, steps=4, thr=0.99, eos_thresh=0.90,
                temperature=0.0, deterministic_backend=True)
            for j, toks in enumerate(outs):
                f.write(json.dumps({
                    "ref": clips[sl[j]]["text"],
                    "hyp": tok.decode(toks, skip_special_tokens=True).strip()
                }) + "\n")
            if i0 % 640 == 0:
                print(f"[dev] {out_name} {i0}/{n}", flush=True)
    bkp.commit()
    return out_name


@app.local_entrypoint()
def main():
    """Two phases so no workspace's monthly credit dies mid-cell:
    STAGE2_PHASE=lists  -> prep + sharded dump + merge/audit + calibrate
    STAGE2_PHASE=cells  -> six grid cells + winner + two dev decodes
    (default: both, for a workspace with full budget)"""
    import json
    phase = os.environ.get("STAGE2_PHASE", "all")
    if phase in ("lists", "all"):
        _phase_lists()
    if phase in ("cells", "all"):
        _phase_cells()


def _phase_lists():
    import json
    print("[stage2] prep:", prep_feats.remote())
    for r in dump_shard.map(range(4)):
        print(f"[stage2] shard {r} dumped")
    audit = merge_and_audit.remote()
    print("[stage2] list audit:", json.dumps(audit, indent=1))
    kills = calibrate.remote()
    print("[stage2] kills:", kills)
    print("[stage2] PHASE lists COMPLETE — artifacts on the volume; "
          "run STAGE2_PHASE=cells (same or another workspace with the "
          "volume contents staged) for the grid")


def _phase_cells():
    import json
    # MAJOR-2 fix: the feats/list join is asserted in-container BEFORE any grid
    # spend — verify_join now raises on mismatch rather than reporting a dict.
    print("[stage2] preflight join:", json.dumps(verify_join.remote()))
    kills = json.loads(open_kills.remote())
    print("[stage2] kills (from calibration.json):", kills)
    results = list(run_cell.starmap([(lr, tau, kills) for lr, tau in CELLS]))
    for r in results:
        print(f"[stage2] {r['tag']}: sel {r['selection_metric']:+.4f} "
              f"killed={r['killed']}")
    live = [r for r in results if not r["killed"]]
    assert live, "every cell tripped a detector — stage 2 FAILED"
    # Select on the FROZEN field directly (2026-09-05 review): result.json files
    # written by a pre-B1 run_cell carry a stale precomputed selection_metric
    # (a recent-quarter mean, != final.sel_tau1_recent). Keying on
    # final.sel_tau1_recent applies the frozen tau=1 rule provably, regardless
    # of when the file was written. (Winner is invariant here, but the rule must
    # be the rule, not luck.)
    def _sel(r):
        return r.get("final", {}).get("sel_tau1_recent", r["selection_metric"])
    winner = min(live, key=_sel)
    print(f"[stage2] WINNER (frozen rule, final.sel_tau1_recent): "
          f"{winner['tag']}  sel={_sel(winner):+.5f}")
    # held-out floor gate: init vs winner on full dev-clean
    pair_args = [(INIT_LORA, "dev_init_pairs.jsonl"),
                 (f"{OUT}/{winner['tag']}_cand_final.pt",
                  "dev_winner_pairs.jsonl")]
    for name in dev_decode.starmap(pair_args):
        print(f"[stage2] dev decode done: {name}")
    print("[stage2] LEDGER: 2 of 12 full held-out decodes consumed (init "
          "baseline + winner).")
    # compute the verdict here — never leave the floor decision to a human eye
    verdict = floor_gate.remote()
    print("[stage2] FLOOR-GATE VERDICT:", json.dumps(verdict, indent=1))
    print("[stage2] READ THIS HONESTLY: 'floor_gate PASS' means winner is NOT "
          "worse than init by more than 0.15 on HELD-OUT dev-clean — a "
          "non-degradation / no-overfit-collapse result. 'improves_a: true' is "
          "the stronger claim that the winner actually beats init on held-out "
          "(the real generalization signal). Report which one holds; never call "
          "a bare floor PASS 'generalization'.")


@app.function(image=img, timeout=1200, volumes={"/bkp": bkp}, memory=32768)
def floor_gate():
    """Run the speaker-clustered paired bootstrap with the 0.15 floor AND the
    improvement readout, in-container, returning the verdict dict."""
    import subprocess
    import json as _j
    cmd = [sys.executable, "/root/eval/paired_bootstrap.py",
           f"{OUT}/dev_init_pairs.jsonl", f"{OUT}/dev_winner_pairs.jsonl",
           "--floor", "0.15", "--improve"]
    spk = f"{OUT}/dev_speakers.json"
    if os.path.exists(spk):
        cmd += ["--speakers", spk]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, f"bootstrap failed: {out.stderr[-500:]}"
    res = _j.loads(out.stdout)
    _j.dump(res, open(f"{OUT}/floor_gate_verdict.json", "w"), indent=1)
    bkp.commit()
    return res
