"""introspect_decode.py — Task 2: step-level analysis of block-diffusion decoding.

Answers, quantitatively: during the <=4 denoising steps of each 4-token block, when
does the CORRECT token appear, at what rank/probability, when is it committed, how
often are commits right (by route: threshold / fallback / force-fill), does iterative
refinement help, and how do errors cascade after the first wrong commit.

Two modes over the same dev clips (never test):
  TF   teacher-forced: ground-truth context for all previous blocks -> per-step target
       rank/prob is unambiguous. Within-block commit dynamics identical to real decode.
  FR   free-running: the real decode, fully traced; correctness marked by word-level
       Levenshtein alignment against the reference.

Extras: offline threshold counterfactual (C in 0.8/0.9/0.95/0.99, replayed from logged
probabilities — lower-bound approximation, context frozen) and a real denoising_steps=8
rerun on a 50-clip subset.

Gate (blocking): the traced decoder must produce token-identical output to the plain
block_decode on 3 clips before anything else runs.

Run:  modal run --detach modal_apps/introspect_decode.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import modal

dec_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper_normalizer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-introspect")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BL, STEPS, THR, MAXB = 4, 4, 0.95, 40

FUNCTION_WORDS = {"the","a","an","and","or","but","of","to","in","on","at","by","for",
                  "with","from","as","is","was","are","were","be","been","it","he",
                  "she","they","we","i","you","that","this","his","her","its","their",
                  "not","no","so","if","then","than","there","had","has","have","did",
                  "do","does","will","would","can","could","my","me","him","them","us"}


def _wer_align(ref_words, hyp_words):
    """Levenshtein alignment; returns ops list over hyp: 'C'orrect / 'S'ub / 'I'nsert
    (deletions don't own a hyp word)."""
    R, Hn = len(ref_words), len(hyp_words)
    d = [[0]*(Hn+1) for _ in range(R+1)]
    for i in range(R+1): d[i][0] = i
    for j in range(Hn+1): d[0][j] = j
    for i in range(1, R+1):
        for j in range(1, Hn+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(ref_words[i-1] != hyp_words[j-1]))
    ops = [None]*Hn
    i, j = R, Hn
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (ref_words[i-1] != hyp_words[j-1]):
            ops[j-1] = "C" if ref_words[i-1] == hyp_words[j-1] else "S"; i -= 1; j -= 1
        elif j > 0 and d[i][j] == d[i][j-1] + 1:
            ops[j-1] = "I"; j -= 1
        else:
            i -= 1
    return ops


@app.function(image=dec_image, gpu="A10G", timeout=4*3600, volumes={"/data": vol}, memory=32768)
def introspect(n_clips=200, n_steps8=50):
    import json, torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (block_decode, EOS_IDS, MASK_ID,
                                load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    # inline system load (mirrors bench_eval._load_system; that module isn't mounted here)
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    set_peft_model_state_dict(model, torch.load("/data/stageB_best.pt", weights_only=False)["lora"])
    model.eval()
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      target_rms=measure_embedding_rms(model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)["adapter"])
    adapter.eval()
    embed = model.get_input_embeddings()

    # ---------- dev clips (never test) ----------
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    dev = dev[:n_clips]
    print(f"dev clips: {len(dev)}", flush=True)

    def prefix_of(it):
        return adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)

    # ---------- traced decode: byte-identical logic to sdar.block_decode ----------
    def block_decode_traced(prefix_embeds):
        device = prefix_embeds.device
        mask_e = embed(torch.tensor([[MASK_ID]], device=device))
        def _logits(cur):
            am = torch.ones(cur.shape[:2], device=device, dtype=torch.long)
            return model(inputs_embeds=cur, attention_mask=am).logits
        committed = prefix_embeds
        out, trace = [], []
        for b in range(MAXB):
            block_e = mask_e.repeat(1, BL, 1).clone()
            btok = [None]*BL
            for _step in range(STEPS):
                cur = torch.cat([committed, block_e], dim=1)
                logits = _logits(cur)
                P = committed.shape[1]
                probs = logits[0, P:P+BL].softmax(-1)
                tp, ti = probs.topk(5, dim=-1)
                for i in range(BL):
                    trace.append({"b": b, "s": _step+1, "p": i,
                                  "top5": ti[i].tolist(), "top5p": [round(x, 5) for x in tp[i].tolist()],
                                  "done": btok[i] is not None})
                conf, tk = probs.max(-1)
                any_commit = False
                for i in range(BL):
                    if btok[i] is None and conf[i].item() > THR:
                        btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i+1])[0]; any_commit = True
                        trace.append({"b": b, "s": _step+1, "p": i, "commit": btok[i],
                                      "conf": round(conf[i].item(), 5), "route": "threshold"})
                if not any_commit:
                    for i in conf.argsort(descending=True).tolist():
                        if btok[i] is None:
                            btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i+1])[0]
                            trace.append({"b": b, "s": _step+1, "p": i, "commit": btok[i],
                                          "conf": round(conf[i].item(), 5), "route": "fallback"})
                            break
            cur = torch.cat([committed, block_e], dim=1)
            logits = _logits(cur)
            P = committed.shape[1]
            for i in range(BL):
                if btok[i] is None:
                    pr = logits[0, P+i].softmax(-1)
                    t = pr.argmax().item()
                    btok[i] = t; block_e[0, i] = embed(torch.tensor([t], device=device))[0]
                    trace.append({"b": b, "s": STEPS+1, "p": i, "commit": t,
                                  "conf": round(pr.max().item(), 5), "route": "forcefill"})
            committed = torch.cat([committed, block_e], dim=1)
            if any(t in EOS_IDS for t in btok):
                cut = min(i for i, t in enumerate(btok) if t in EOS_IDS)
                out.extend(btok[:cut+1]); break
            out.extend(btok)
        return out, trace

    # ---------- GATE: traced == plain on 3 clips ----------
    with torch.no_grad():
        for it in dev[:3]:
            pre = prefix_of(it)
            plain = block_decode(model, pre, block_length=BL, denoising_steps=STEPS,
                                 threshold=THR, max_blocks=MAXB, use_mask=True)
            traced, _ = block_decode_traced(pre)
            assert traced == plain, f"TRACE DIVERGES from plain decode: {traced[:12]} vs {plain[:12]}"
    print("[gate] traced decode identical to plain on 3 clips", flush=True)

    # ---------- teacher-forced stepwise ----------
    def teacher_forced(it):
        """GT context per block; within-block commit dynamics = real decode.
        Records per (block, step, pos): rank & prob of the GT target token."""
        ids = tok(it["text"], add_special_tokens=False).input_ids + [EOS_IDS[0]]
        if tok.decode(tok(it["text"], add_special_tokens=False).input_ids) != it["text"]:
            return None  # round-trip failure: drop clip
        ids_t = torch.tensor(ids, device="cuda")
        pre = prefix_of(it)
        mask_e = embed(torch.tensor([[MASK_ID]], device="cuda"))
        recs = []
        n_blocks = min(MAXB, (len(ids)+BL-1)//BL)
        committed = pre
        for b in range(n_blocks):
            tgt = ids[b*BL:(b+1)*BL]
            tgt = tgt + [EOS_IDS[0]]*(BL-len(tgt))
            block_e = mask_e.repeat(1, BL, 1).clone()
            btok = [None]*BL
            for _step in range(STEPS):
                cur = torch.cat([committed, block_e], dim=1)
                am = torch.ones(cur.shape[:2], device="cuda", dtype=torch.long)
                logits = model(inputs_embeds=cur, attention_mask=am).logits
                P = committed.shape[1]
                probs = logits[0, P:P+BL].softmax(-1)
                srt = probs.argsort(dim=-1, descending=True)
                for i in range(BL):
                    rank = (srt[i] == tgt[i]).nonzero()[0].item() + 1
                    recs.append({"b": b, "s": _step+1, "p": i, "done": btok[i] is not None,
                                 "rank": rank, "tprob": round(probs[i, tgt[i]].item(), 5),
                                 "top1_correct": bool(srt[i][0].item() == tgt[i])})
                conf, tk = probs.max(-1)
                any_commit = False
                for i in range(BL):
                    if btok[i] is None and conf[i].item() > THR:
                        btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i+1])[0]; any_commit = True
                        trank = (srt[i] == tgt[i]).nonzero()[0].item() + 1
                        recs.append({"b": b, "s": _step+1, "p": i, "commit": btok[i],
                                     "correct": bool(btok[i] == tgt[i]), "trank": trank,
                                     "tprob": round(probs[i, tgt[i]].item(), 5),
                                     "conf": round(conf[i].item(), 5), "route": "threshold"})
                if not any_commit:
                    for i in conf.argsort(descending=True).tolist():
                        if btok[i] is None:
                            btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i+1])[0]
                            trank = (srt[i] == tgt[i]).nonzero()[0].item() + 1
                            recs.append({"b": b, "s": _step+1, "p": i, "commit": btok[i],
                                         "correct": bool(btok[i] == tgt[i]), "trank": trank,
                                         "tprob": round(probs[i, tgt[i]].item(), 5),
                                         "conf": round(conf[i].item(), 5), "route": "fallback"})
                            break
            cur = torch.cat([committed, block_e], dim=1)
            am = torch.ones(cur.shape[:2], device="cuda", dtype=torch.long)
            logits = model(inputs_embeds=cur, attention_mask=am).logits
            P = committed.shape[1]
            for i in range(BL):
                if btok[i] is None:
                    pr = logits[0, P+i].softmax(-1)
                    t = pr.argmax().item()
                    recs.append({"b": b, "s": STEPS+1, "p": i, "commit": t,
                                 "correct": bool(t == tgt[i]),
                                 "conf": round(pr.max().item(), 5), "route": "forcefill"})
            # context for the next block = GROUND TRUTH (the teacher-forced part)
            gt_e = embed(torch.tensor(tgt, device="cuda")).unsqueeze(0).to(committed.dtype)
            committed = torch.cat([committed, gt_e], dim=1)
        return recs

    # ---------- run both modes ----------
    tf_all, fr_all = [], []
    with torch.no_grad():
        for k, it in enumerate(dev):
            r = teacher_forced(it)
            if r is not None:
                tf_all.append({"clip": k, "recs": r})
            toks, trace = block_decode_traced(prefix_of(it))
            hyp = tok.decode([t for t in toks if t not in EOS_IDS], skip_special_tokens=True).strip()
            # token -> word index map via cumulative decode
            word_of_tok = []
            clean = [t for t in toks if t not in EOS_IDS]
            for idx in range(len(clean)):
                txt = tok.decode(clean[:idx+1], skip_special_tokens=True)
                word_of_tok.append(max(0, len(txt.strip().split())-1))
            ops = _wer_align(it["text"].lower().split(), hyp.lower().split())
            fr_all.append({"clip": k, "ref": it["text"], "hyp": hyp, "ops": ops,
                           "word_of_tok": word_of_tok, "trace": trace})
            if (k+1) % 25 == 0:
                print(f"{k+1}/{len(dev)} clips traced", flush=True)

    # ---------- aggregates S1-S8 ----------
    import collections
    S = {}
    # S1/S2/S4 from TF recs
    by_step = collections.defaultdict(lambda: [0, 0])          # s -> [top1_correct, n] (not-done only)
    rank_wrong = collections.defaultdict(list)
    s1_state, s4_pairs = {}, [0, 0, 0]                          # improve, worsen, n(uncommitted@1)
    commit_acc = collections.defaultdict(lambda: [0, 0])        # route -> [correct, n]
    commit_by_step = collections.defaultdict(lambda: [0, 0])
    conf_bins = [0, 0]                                          # >=0.90, >=0.95 among commits
    n_commits = 0
    for clip in tf_all:
        for r in clip["recs"]:
            if "rank" in r and not r["done"]:
                by_step[r["s"]][1] += 1
                by_step[r["s"]][0] += int(r["top1_correct"])
                if not r["top1_correct"]:
                    rank_wrong[r["s"]].append((r["rank"], r["tprob"]))
            if "commit" in r:
                n_commits += 1
                commit_acc[r["route"]][1] += 1
                commit_acc[r["route"]][0] += int(r["correct"])
                commit_by_step[r["s"]][1] += 1
                commit_by_step[r["s"]][0] += int(r["correct"])
                if r["conf"] >= 0.90: conf_bins[0] += 1
                if r["conf"] >= 0.95: conf_bins[1] += 1
    imp = wor = tot = 0
    for clip in tf_all:
        seen = {}
        for r in clip["recs"]:
            if "rank" in r and not r["done"]:
                key = (r["b"], r["p"])
                if r["s"] == 1: seen[key] = [r["top1_correct"], r["top1_correct"]]
                else:
                    if key in seen: seen[key][1] = r["top1_correct"]
        for f, l in seen.values():
            tot += 1
            if not f and l: imp += 1
            if f and not l: wor += 1
    med = lambda xs: sorted(xs)[len(xs)//2] if xs else None
    S["S1_target_top1_by_step"] = {s: round(c/n, 4) for s, (c, n) in sorted(by_step.items()) if n}
    S["S2_rank_when_wrong"] = {s: {"median_rank": med([r for r, _ in v]),
                                   "median_tprob": med([p for _, p in v]), "n": len(v)}
                               for s, v in sorted(rank_wrong.items())}
    S["S3_commit_acc_by_route"] = {k: {"acc": round(c/n, 4), "n": n} for k, (c, n) in commit_acc.items() if n}
    S["S3_commit_acc_by_step"] = {s: {"acc": round(c/n, 4), "n": n} for s, (c, n) in sorted(commit_by_step.items()) if n}
    S["S4_refinement"] = {"improved": imp, "worsened": wor, "n_tracked": tot}
    S["S7_frac_conf"] = {"ge_0.90": round(conf_bins[0]/max(1, n_commits), 4),
                         "ge_0.95": round(conf_bins[1]/max(1, n_commits), 4), "n_commits": n_commits}
    # S5 cascade + S8 word-class from FR
    cas = collections.defaultdict(lambda: [0, 0])   # blocks-since-first-wrong -> [errors, n]
    clean_rate = [0, 0]
    s8 = collections.defaultdict(lambda: [0, 0])    # class -> [commit_step_sum, n]
    for c in fr_all:
        ops = c["ops"]; wot = c["word_of_tok"]
        wrong_words = [i for i, o in enumerate(ops) if o in ("S", "I")]
        first_wrong_block = None
        if wrong_words and wot:
            wtok = [ti for ti, w in enumerate(wot) if w == wrong_words[0]]
            if wtok: first_wrong_block = wtok[0] // BL
        for ti, w in enumerate(wot):
            if w >= len(ops): continue
            err = ops[w] in ("S", "I")
            blk = ti // BL
            if first_wrong_block is None or blk < first_wrong_block:
                clean_rate[1] += 1; clean_rate[0] += int(err)
            else:
                dist = min(blk - first_wrong_block, 3)
                cas[dist][1] += 1; cas[dist][0] += int(err)
        for ev in c["trace"]:
            if "commit" in ev and ev["route"] != "forcefill":
                ti = ev["b"]*BL + ev["p"]
                if ti < len(wot) and wot[ti] < len(c["hyp"].split()):
                    wd = c["hyp"].lower().split()[wot[ti]]
                    cls = "function" if wd in FUNCTION_WORDS else "content"
                    s8[cls][0] += ev["s"]; s8[cls][1] += 1
    S["S5_cascade"] = {"clean_prefix_err": round(clean_rate[0]/max(1, clean_rate[1]), 4),
                       "by_blocks_since_first_wrong": {d: {"err": round(e/n, 4), "n": n}
                                                       for d, (e, n) in sorted(cas.items()) if n}}
    S["S8_commit_step_by_class"] = {k: round(s/n, 3) for k, (s, n) in s8.items() if n}
    # S6a: offline threshold counterfactual (approximation: replay logged trajectories)
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    norm = EnglishTextNormalizer()
    S6 = {}
    for C in (0.80, 0.90, 0.95, 0.99):
        refs, hyps = [], []
        for c in fr_all:
            steps_by_bp = collections.defaultdict(dict)
            for ev in c["trace"]:
                if "top5" in ev and not ev["done"]:
                    steps_by_bp[(ev["b"], ev["p"])][ev["s"]] = (ev["top5"][0], ev["top5p"][0])
            toks = []
            nb = max(b for b, _ in steps_by_bp) + 1 if steps_by_bp else 0
            stop = False
            for b in range(nb):
                if stop: break
                for p in range(BL):
                    tr = steps_by_bp.get((b, p), {})
                    tokc = None
                    for s in sorted(tr):
                        if tr[s][1] > C:
                            tokc = tr[s][0]; break
                    if tokc is None and tr:
                        tokc = tr[max(tr)][0]
                    if tokc is not None:
                        if tokc in EOS_IDS: stop = True; break
                        toks.append(tokc)
            hyp = tok.decode(toks, skip_special_tokens=True).strip()
            r, hh = norm(c["ref"]), norm(hyp)
            if r.strip():
                refs.append(r); hyps.append(hh)
        S6[str(C)] = round(jiwer.wer(refs, hyps)*100, 2) if refs else None
    S["S6_threshold_counterfactual_WER_approx"] = S6
    # S6b: real steps=8 on a subset
    refs8, hyps8, refs4, hyps4 = [], [], [], []
    with torch.no_grad():
        for it in dev[:n_steps8]:
            pre = prefix_of(it)
            t8 = block_decode(model, pre, block_length=BL, denoising_steps=8,
                              threshold=THR, max_blocks=MAXB, use_mask=True)
            t4 = block_decode(model, pre, block_length=BL, denoising_steps=4,
                              threshold=THR, max_blocks=MAXB, use_mask=True)
            h8 = tok.decode([t for t in t8 if t not in EOS_IDS], skip_special_tokens=True)
            h4 = tok.decode([t for t in t4 if t not in EOS_IDS], skip_special_tokens=True)
            r = norm(it["text"])
            if r.strip():
                refs8.append(r); hyps8.append(norm(h8))
                refs4.append(r); hyps4.append(norm(h4))
    S["S6_real_steps"] = {"steps4_wer": round(jiwer.wer(refs4, hyps4)*100, 2),
                          "steps8_wer": round(jiwer.wer(refs8, hyps8)*100, 2), "n": len(refs8)}

    import json as _json
    with open("/data/introspect_stats.json", "w") as fp:
        _json.dump(S, fp, indent=2)
    with open("/data/introspect_traces.json", "w") as fp:
        _json.dump({"fr": fr_all[:40], "tf_clips": len(tf_all)}, fp)  # cap trace size
    vol.commit()
    print(_json.dumps(S, indent=2), flush=True)
    return S


@app.function(image=dec_image, gpu="A10G", timeout=3600, volumes={"/data": vol}, memory=32768)
def wrong_commit_rank(n_clips=80):
    """At the moment a WRONG token is committed, where does the CORRECT token rank?
    Answers: is the truth generated-but-losing, or absent?"""
    import json, torch, collections
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from qwen_sdar.sdar import (load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4,
                                block_decode, EOS_IDS, MASK_ID)
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    global introspect  # reuse loader inline below
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    set_peft_model_state_dict(model, torch.load("/data/stageB_best.pt", weights_only=False)["lora"])
    model.eval()
    adapter = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                      target_rms=measure_embedding_rms(model.get_input_embeddings().weight)).cuda().float()
    adapter.load_state_dict(torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)["adapter"])
    adapter.eval()
    embed = model.get_input_embeddings()

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    dev = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] in devidx:
                dev.append(it)
    dev = dev[:n_clips]

    ranks, probs_t, by_route = [], [], collections.defaultdict(list)
    with torch.no_grad():
        for it in dev:
            ids = tok(it["text"], add_special_tokens=False).input_ids + [EOS_IDS[0]]
            ids_t = torch.tensor(ids, device="cuda")
            pre = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
            mask_e = embed(torch.tensor([[MASK_ID]], device="cuda"))
            committed = pre
            n_blocks = min(MAXB, (len(ids)+BL-1)//BL)
            for b in range(n_blocks):
                tgt = ids[b*BL:(b+1)*BL]; tgt = tgt + [EOS_IDS[0]]*(BL-len(tgt))
                block_e = mask_e.repeat(1, BL, 1).clone(); btok = [None]*BL
                for _step in range(STEPS):
                    cur = torch.cat([committed, block_e], dim=1)
                    am = torch.ones(cur.shape[:2], device="cuda", dtype=torch.long)
                    logits = model(inputs_embeds=cur, attention_mask=am).logits
                    P = committed.shape[1]
                    pr = logits[0, P:P+BL].softmax(-1)
                    srt = pr.argsort(dim=-1, descending=True)
                    conf, tk = pr.max(-1)
                    any_c = False
                    def commit(i, route):
                        nonlocal any_c
                        btok[i] = tk[i].item(); block_e[0, i] = embed(tk[i:i+1])[0]; any_c = True
                        if btok[i] != tgt[i]:
                            r = (srt[i] == tgt[i]).nonzero()[0].item() + 1
                            ranks.append(r); probs_t.append(pr[i, tgt[i]].item())
                            by_route[route].append(r)
                    for i in range(BL):
                        if btok[i] is None and conf[i].item() > THR:
                            commit(i, "threshold")
                    if not any_c:
                        for i in conf.argsort(descending=True).tolist():
                            if btok[i] is None:
                                commit(i, "fallback"); break
                gt_e = embed(torch.tensor(tgt, device="cuda")).unsqueeze(0).to(committed.dtype)
                committed = torch.cat([committed, gt_e], dim=1)
    import statistics
    def pct(xs, q): 
        xs = sorted(xs); return xs[int(q*len(xs))] if xs else None
    out = {"n_wrong_commits": len(ranks),
           "rank_median": pct(ranks, 0.5), "rank_p25": pct(ranks, 0.25), "rank_p75": pct(ranks, 0.75),
           "in_top5_pct": round(100*sum(r <= 5 for r in ranks)/max(1, len(ranks)), 1),
           "in_top2_pct": round(100*sum(r <= 2 for r in ranks)/max(1, len(ranks)), 1),
           "beyond_top50_pct": round(100*sum(r > 50 for r in ranks)/max(1, len(ranks)), 1),
           "tprob_median": round(pct(probs_t, 0.5), 5) if probs_t else None,
           "rank_median_by_route": {k: pct(v, 0.5) for k, v in by_route.items()}}
    with open("/data/wrong_commit_rank.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    print(introspect.remote())


@app.local_entrypoint()
def rankcheck():
    print(wrong_commit_rank.remote())
