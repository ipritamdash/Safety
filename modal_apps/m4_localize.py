"""m4_localize.py — loss-localization, done correctly (fixes M1's confound).

Question: WHERE does word-identity get lost — at the bridge (adapter), or downstream
(the frozen reader)? M1 was confounded: it probed raw features at 12.5Hz (CTC training
wall) but the adapter at 6.25Hz. Here EVERY stage is probed at the SAME 6.25Hz with the
SAME head, so the only variable is the stage.

Stages (both 2048-d @ 6.25Hz, identical head):
  RAW      : 0.6B features (1024d @12.5Hz) pair-stacked (concat adjacent frames) to
             2048d @6.25Hz — a FIXED, lossless downsample (all frames preserved), the
             fair "information at the input" baseline.
  ADAPTER  : champion adapter output (2048d @6.25Hz).
Head strengths (bracket linear-vs-nonlinear extractability):
  LINEAR   : Linear(2048, V+1)
  MLP      : Linear(2048,512)->GELU->Linear(512, V+1)
So 4 arms: {RAW,ADAPTER} x {LINEAR,MLP}. CTC vs BPE-512, dev-300 WER/CER.

Read (pre-registered):
  RAW ~= ADAPTER              -> bridge neither adds nor loses; cause is DOWNSTREAM (reader/data)
  ADAPTER << RAW              -> bridge DESTROYS info; the adapter IS the cause (surprise)
  ADAPTER >> RAW              -> bridge concentrates; still points downstream for the residual
  MLP >> LINEAR at a stage    -> info present but nonlinear (linear underestimates)
  best arm vs system 8.40     -> how much the frozen decoder recovers beyond a small probe
Same clips/recipe as M1. No decoder runs. Fair by construction.

Run:  modal run --detach modal_apps/m4_localize.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "sentencepiece", "transformers==4.52.3",
                 "safetensors", "huggingface_hub", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-m4")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

V = 512
EPOCHS = 12
LR = 3e-4
SEED = 0


@app.function(image=img, gpu="A10G", timeout=3 * 3600, volumes={"/data": vol}, memory=32768)
def localize():
    import json, random, torch, torch.nn as nn
    import sentencepiece as spm
    from qwen_sdar.adapter import Adapter

    torch.manual_seed(SEED); random.seed(SEED)

    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    train, dev = [], []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            (dev if it["idx"] in devidx else train).append(it)
    train = random.Random(1).sample(sorted(train, key=lambda x: x["idx"]), 2850)
    print(f"train {len(train)} dev {len(dev)}", flush=True)

    with open("/tmp/corpus.txt", "w") as f:
        for it in train:
            f.write(it["text"] + "\n")
    spm.SentencePieceTrainer.train(input="/tmp/corpus.txt", model_prefix="/tmp/bpe512",
                                   vocab_size=V, model_type="unigram", character_coverage=1.0)
    sp = spm.SentencePieceProcessor(model_file="/tmp/bpe512.model")

    st = torch.load("/data/ctc_ctc_stageAce_best.pt", weights_only=False)
    adapter = Adapter(in_dim=1024, out_dim=2048, target_rms=0.0347).cuda().float()
    adapter.load_state_dict(st["adapter"]); adapter.requires_grad_(False); adapter.eval()

    def _wer(ref, hyp):
        r, h = ref.split(), hyp.split()
        d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
        for i in range(len(r)+1): d[i][0] = i
        for j in range(len(h)+1): d[0][j] = j
        for i in range(1, len(r)+1):
            for j in range(1, len(h)+1):
                d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
        return d[len(r)][len(h)]/max(1, len(r))

    def raw_stack(it):
        # 1024d @12.5Hz -> 2048d @6.25Hz, concat adjacent frames (lossless downsample)
        f = it["features"].cuda().float()          # (T,1024)
        T = (f.shape[0] // 2) * 2
        return f[:T].reshape(T // 2, 2048)         # (T/2, 2048)

    def adap(it):
        return adapter(it["features"].cuda().float())   # (T', 2048)

    def make_head(kind):
        torch.manual_seed(SEED)                    # identical init draw across arms
        # affine-free LayerNorm standardizes per-frame scale so the RAW-vs-ADAPTER
        # comparison is about information geometry, not magnitude (review fix 1:
        # ADAPTER is gain-scaled ~0.035 RMS, RAW's encoder-feature scale is unmanaged)
        pre = nn.LayerNorm(2048, elementwise_affine=False)
        if kind == "linear":
            return nn.Sequential(pre, nn.Linear(2048, V + 1)).cuda().float()
        return nn.Sequential(pre, nn.Linear(2048, 512), nn.GELU(),
                             nn.Linear(512, V + 1)).cuda().float()

    def run_arm(name, feat_fn, kind):
        head = make_head(kind)
        opt = torch.optim.AdamW(head.parameters(), lr=LR)
        ctc = nn.CTCLoss(blank=V, zero_infinity=True)
        order = list(range(len(train)))
        arng = random.Random(SEED)
        skipped = 0
        wers = cers = None
        for ep in range(EPOCHS):
            arng.shuffle(order)
            tot, n = 0.0, 0
            for bstart in range(0, len(order), 16):
                opt.zero_grad()
                for oi in order[bstart:bstart + 16]:
                    it = train[oi]
                    h = feat_fn(it)
                    ids = sp.encode(it["text"])
                    if h.shape[0] < len(ids):
                        skipped += 1
                        continue
                    lp = torch.log_softmax(head(h), -1).unsqueeze(1)
                    l = ctc(lp, torch.tensor(ids, device="cuda").unsqueeze(0),
                            torch.tensor([h.shape[0]], device="cuda"),
                            torch.tensor([len(ids)], device="cuda"))
                    (l / 16).backward()
                    tot += l.item(); n += 1
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
            if (ep + 1) % 4 == 0 or ep + 1 == EPOCHS:
                ws, cs = [], []
                with torch.no_grad():
                    for it in dev:
                        h = feat_fn(it)
                        ids = head(h).argmax(-1).tolist()
                        out, prev = [], None
                        for t in ids:
                            if t != prev and t != V:
                                out.append(t)
                            prev = t
                        hyp = sp.decode(out)
                        ws.append(_wer(it["text"], hyp))
                        r, hh = it["text"].replace(" ", ""), hyp.replace(" ", "")
                        cs.append(_wer(" ".join(r), " ".join(hh)))
                wers, cers = sum(ws)/len(ws), sum(cs)/len(cs)
                print(f"[{name}] ep{ep+1} train {tot/max(1,n):.3f} WER {wers:.3f} "
                      f"CER {cers:.3f} skip {skipped}", flush=True)
        return {"dev_wer": round(wers, 4), "dev_cer": round(cers, 4),
                "skipped_clip_epochs": skipped}

    with torch.no_grad():
        r0 = torch.stack([raw_stack(train[i]).pow(2).mean().sqrt() for i in range(20)]).mean().item()
        a0 = torch.stack([adap(train[i]).pow(2).mean().sqrt() for i in range(20)]).mean().item()
    print(f"[rms] RAW {r0:.4f}  ADAPTER {a0:.4f} (input-normed before head anyway)", flush=True)

    out = {"feat_rms": {"raw": round(r0, 4), "adapter": round(a0, 4)}}
    for sname, fn in (("RAW", raw_stack), ("ADAPTER", adap)):
        for hk in ("linear", "mlp"):
            out[f"{sname}_{hk}"] = run_arm(f"{sname}/{hk}", fn, hk)
    out["note"] = (
        "READ THE ADAPTER ARM ABSOLUTELY (can a small head read words off it?), not just "
        "vs RAW. By DPI the adapter cannot ADD info; ADAPTER>RAW only means pre-projection, "
        "never 'adapter helps'. SOUND verdicts: (a) ADAPTER reads words WELL -> info "
        "survived the bridge -> loss is DOWNSTREAM (reader/data); (b) ADAPTER bad AND RAW "
        "good -> adapter DESTROYS info -> adapter is the cause (robust: it beat a stacked "
        "deck). WEAK verdict: ADAPTER>=RAW does NOT prove the bridge lossless (training + "
        "CTC-pre-alignment + odd-frame skip all flatter ADAPTER) -> treat 'adapter fine' as "
        "bias-favored, discount it. Not commensurable with the 8.40 system number (diff "
        "metric/set/decoder). Check RAW vs ADAPTER skip counts are close before trusting a "
        "pro-adapter gap. MLP>>linear WITHIN a stage = info present but nonlinear.")
    with open("/data/m4_localize.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    fc = localize.spawn()
    print(f"spawned m4 server-side: {fc.object_id}")
