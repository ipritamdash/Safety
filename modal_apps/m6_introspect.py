"""m6_introspect.py — step-level inference introspection of the NEW champion (block-2).

Question (user): during the denoising steps, is the model GUESSING the correct word and
then losing it, or never guessing it at all? The two modes have opposite fixes:
  had-it-lost-it  -> decode-side headroom (commit order / refinement hurts)
  shortlisted     -> fusion-rescue ceiling (truth near the top at commit)
  never-guessed   -> pure acoustic miss -> only data helps
Instrumented production decode (block-2, steps 4, thr 0.95, budget 160) on 150 dev
clips: top-16 recorded at EVERY denoise step for open positions; commit route + prob
recorded at commit. Post-hoc token-level D-aware alignment classifies each wrong commit.
Artifacts: /data/m6_introspect.json.

Run:  modal run --detach modal_apps/m6_introspect.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-m6")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

N_CLIPS = 150
TOPK = 16


@app.function(image=img, gpu="A10G", timeout=3 * 3600, volumes={"/data": vol},
              memory=32768)
def introspect():
    import json, torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                EOS_IDS, MASK_ID)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    dev = sorted(dev, key=lambda x: x["idx"])[:N_CLIPS]

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    res = set_peft_model_state_dict(model,
                                    torch.load("/data/lora30h_best.pt", weights_only=False)["lora"])
    assert not res.unexpected_keys
    model.eval()
    st = torch.load("/data/ctc_sft30h_best.pt", weights_only=False)
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      target_rms=measure_embedding_rms(
                          model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(st["adapter"]); adapter.eval()
    embed = model.get_input_embeddings()
    print("loaded NEW champion; introspecting", N_CLIPS, "clips", flush=True)

    BL, STEPS, THR, MAXB = 2, 4, 0.95, 80

    @torch.no_grad()
    def decode_traced(pre):
        """Production block-2 decode; per emitted token: route, prob, step, and the
        top-16 (ids, probs) snapshot at EVERY denoise step while the position was open."""
        device = pre.device
        mask_e = embed(torch.tensor([[MASK_ID]], device=device))
        committed = pre
        out_tok, out_meta = [], []
        for _b in range(MAXB):
            block_e = mask_e.repeat(1, BL, 1).clone()
            btok = [None] * BL
            snaps = [[] for _ in range(BL)]      # per position: list of (ids, probs) per step seen open
            meta = [None] * BL
            for step in range(STEPS):
                cur = torch.cat([committed, block_e], dim=1)
                am = torch.ones(cur.shape[:2], device=device, dtype=torch.long)
                logits = model(inputs_embeds=cur, attention_mask=am).logits
                P = committed.shape[1]
                probs = logits[0, P:P + BL].float().softmax(-1)
                topp, topi = probs.topk(TOPK, dim=-1)
                for i in range(BL):
                    if btok[i] is None:
                        snaps[i].append((topi[i].tolist(), [round(x, 4) for x in topp[i].tolist()]))
                conf, tk = probs.max(-1)
                any_commit = False
                for i in range(BL):
                    if btok[i] is None and conf[i].item() > THR:
                        btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i + 1])[0]
                        meta[i] = {"route": "thr", "p": round(conf[i].item(), 4), "step": step}
                        any_commit = True
                if not any_commit:
                    for i in conf.argsort(descending=True).tolist():
                        if btok[i] is None:
                            btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i + 1])[0]
                            meta[i] = {"route": "fb", "p": round(conf[i].item(), 4), "step": step}
                            break
            cur = torch.cat([committed, block_e], dim=1)
            am = torch.ones(cur.shape[:2], device=device, dtype=torch.long)
            logits = model(inputs_embeds=cur, attention_mask=am).logits
            P = committed.shape[1]
            probs = logits[0, P:P + BL].float().softmax(-1)
            topp, topi = probs.topk(TOPK, dim=-1)
            for i in range(BL):
                if btok[i] is None:
                    snaps[i].append((topi[i].tolist(), [round(x, 4) for x in topp[i].tolist()]))
                    t = int(probs[i].argmax())
                    btok[i] = t; block_e[0, i] = embed(torch.tensor([t], device=device))[0]
                    meta[i] = {"route": "force", "p": round(probs[i][t].item(), 4), "step": STEPS}
            committed = torch.cat([committed, block_e], dim=1)
            stop = any(t in EOS_IDS for t in btok)
            cut = min((i for i, t in enumerate(btok) if t in EOS_IDS), default=BL - 1) \
                if stop else BL - 1
            for i in range(BL):
                if i <= cut or not stop:
                    out_tok.append(btok[i]); out_meta.append({**meta[i], "snaps": snaps[i]})
            if stop:
                break
        return out_tok, out_meta

    def tok_align(r, h):
        n, m = len(r), len(h)
        D = [[0]*(m+1) for _ in range(n+1)]
        for i in range(n+1): D[i][0] = i
        for j in range(m+1): D[0][j] = j
        for i in range(1, n+1):
            for j in range(1, m+1):
                D[i][j] = min(D[i-1][j]+1, D[i][j-1]+1, D[i-1][j-1]+(r[i-1] != h[j-1]))
        ops, i, j = [], n, m
        while i > 0 or j > 0:
            if i > 0 and j > 0 and D[i][j] == D[i-1][j-1] + (r[i-1] != h[j-1]):
                ops.append(("C" if r[i-1] == h[j-1] else "S", i-1, j-1)); i -= 1; j -= 1
            elif i > 0 and D[i][j] == D[i-1][j]+1:
                ops.append(("D", i-1, None)); i -= 1
            else:
                ops.append(("I", None, j-1)); j -= 1
        return ops[::-1]

    # aggregates
    route_n = {"thr": 0, "fb": 0, "force": 0}
    route_ok = {"thr": 0, "fb": 0, "force": 0}
    wrong = {"n": 0, "had_top1_lost": 0, "top2_at_commit": 0, "top5_at_commit": 0,
             "top16_at_commit": 0, "never_top16_any_step": 0}
    per_route_wrong = {"thr": 0, "fb": 0, "force": 0}
    examples = []
    for ci, it in enumerate(dev):
        pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
        toks, metas = decode_traced(pre)
        keep = [(t, m) for t, m in zip(toks, metas) if t not in EOS_IDS]
        hyp_ids = [t for t, _ in keep]
        ref_ids = tok.encode(it["text"])
        ops = tok_align(ref_ids, hyp_ids)
        for op, ri, hi in ops:
            if op in ("C", "S") and hi is not None:
                t, m = keep[hi]
                route_n[m["route"]] += 1
                if op == "C":
                    route_ok[m["route"]] += 1
                else:
                    truth = ref_ids[ri]
                    wrong["n"] += 1
                    per_route_wrong[m["route"]] += 1
                    commit_ids, commit_ps = m["snaps"][-1]
                    rank = commit_ids.index(truth) if truth in commit_ids else TOPK + 1
                    if rank < 2: wrong["top2_at_commit"] += 1
                    if rank < 5: wrong["top5_at_commit"] += 1
                    if rank <= TOPK - 1: wrong["top16_at_commit"] += 1
                    was_top1 = any(ids[0] == truth for ids, _ in m["snaps"][:-1])
                    ever_16 = any(truth in ids for ids, _ in m["snaps"])
                    if was_top1: wrong["had_top1_lost"] += 1
                    if not ever_16: wrong["never_top16_any_step"] += 1
                    if len(examples) < 25:
                        examples.append({
                            "clip": it["idx"], "truth": tok.decode([truth]),
                            "committed": tok.decode([t]), "route": m["route"],
                            "p_commit": m["p"], "truth_rank_at_commit": rank,
                            "was_top1_earlier": was_top1, "ever_in_top16": ever_16,
                            "n_steps_open": len(m["snaps"])})
        if (ci + 1) % 25 == 0:
            print(f"introspect {ci+1}/{N_CLIPS}", flush=True)

    out = {
        "n_clips": N_CLIPS, "topk": TOPK,
        "route_share_pct": {k: round(100*route_n[k]/max(1, sum(route_n.values())), 2)
                            for k in route_n},
        "route_accuracy_pct": {k: round(100*route_ok[k]/max(1, route_n[k]), 2)
                               for k in route_n},
        "wrong_commits": wrong["n"],
        "wrong_breakdown_pct": {
            "had_top1_earlier_then_lost": round(100*wrong["had_top1_lost"]/max(1, wrong["n"]), 2),
            "truth_top2_at_commit": round(100*wrong["top2_at_commit"]/max(1, wrong["n"]), 2),
            "truth_top5_at_commit": round(100*wrong["top5_at_commit"]/max(1, wrong["n"]), 2),
            "truth_top16_at_commit": round(100*wrong["top16_at_commit"]/max(1, wrong["n"]), 2),
            "never_in_top16_any_step": round(100*wrong["never_top16_any_step"]/max(1, wrong["n"]), 2),
        },
        "wrong_by_route": per_route_wrong,
        "examples": examples,
    }
    with open("/data/m6_introspect.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=2), flush=True)
    print("[done] m6_introspect.json", flush=True)
    return out


@app.local_entrypoint()
def main():
    fc = introspect.spawn()
    print(f"spawned m6 server-side: {fc.object_id}")
