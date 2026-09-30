"""m1_readout.py — M1: the readout-MATCHED probe. Same thermometer on both stages.

Question: does the champion adapter destroy word identity, or was the 62.5% CTC floor an
artifact of comparing a crude readout (on adapter output) against Qwen's full decoder
(on raw features)?

Method: train two IDENTICAL small CTC heads, identical recipe, identical targets:
  F-head: Linear(1024 -> V+1) on RAW cached features (12.5Hz)
  A-head: Linear(2048 -> V+1) on FROZEN champion-adapter output (6.25Hz)
Targets: SentencePiece unigram-512 trained in-container on the 2850 train transcripts
(chars are infeasible: ~14 chars/s > 12.5 frames/s; BPE-512 ~4-5 tok/s gives T/U ~2.7
at 12.5Hz and ~1.35 at 6.25Hz — the 6.25Hz tightness is part of what the adapter's
output IS, so it is measured, not hidden: per-clip T<U skips are reported per arm).

Decision rule (pre-registered in the campaign plan, kept off-repo):
  A-head >= 2-3x worse than F-head  -> adapter is the leak (fund adapter fixes)
  both bad                          -> per-frame linear readout is the artifact
  both similar                      -> loss is downstream in SDAR (fund fusion)

Run:  modal run --detach modal_apps/m1_readout.py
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
app = modal.App("qwen-sdar-m1")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

V = 512          # BPE vocab; blank id = V
EPOCHS = 12
LR = 3e-4
SEED = 0


@app.function(image=img, gpu="A10G", timeout=2 * 3600, volumes={"/data": vol}, memory=32768)
def m1():
    import io, json, random, torch, torch.nn as nn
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

    # --- BPE-512 trained on train transcripts only (no dev leakage) ---
    with open("/tmp/corpus.txt", "w") as f:
        for it in train:
            f.write(it["text"] + "\n")
    spm.SentencePieceTrainer.train(input="/tmp/corpus.txt", model_prefix="/tmp/bpe512",
                                   vocab_size=V, model_type="unigram",
                                   character_coverage=1.0)
    sp = spm.SentencePieceProcessor(model_file="/tmp/bpe512.model")

    # --- champion adapter, frozen (stride 2 default = its training stride) ---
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

    def run_arm(name, dim, feat_fn):
        torch.manual_seed(SEED)  # identical head init draw per arm
        head = nn.Linear(dim, V + 1).cuda().float()
        opt = torch.optim.AdamW(head.parameters(), lr=LR)
        ctc = nn.CTCLoss(blank=V, zero_infinity=True)
        order = list(range(len(train)))
        arng = random.Random(SEED)
        skipped = 0
        for ep in range(EPOCHS):
            arng.shuffle(order)
            tot, n = 0.0, 0
            for bstart in range(0, len(order), 16):
                opt.zero_grad()
                for oi in order[bstart:bstart+16]:
                    it = train[oi]
                    h = feat_fn(it)                       # (T', dim) float32 cuda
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
            if (ep+1) % 3 == 0 or ep+1 == EPOCHS:
                wers, cers = [], []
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
                        wers.append(_wer(it["text"], hyp))
                        r, hh = it["text"].replace(" ", ""), hyp.replace(" ", "")
                        cers.append(_wer(" ".join(r), " ".join(hh)))
                print(f"[{name}] ep {ep+1} train-ctc {tot/max(1,n):.3f} "
                      f"dev-WER {sum(wers)/len(wers):.3f} dev-CER {sum(cers)/len(cers):.3f} "
                      f"skipped {skipped}", flush=True)
        return {"dev_wer": round(sum(wers)/len(wers), 4),
                "dev_cer": round(sum(cers)/len(cers), 4),
                "train_skipped_clip_epochs": skipped}

    fF = lambda it: it["features"].cuda().float()
    fA = lambda it: adapter(it["features"].cuda().float())
    out = {"F_raw_12p5Hz": run_arm("F", 1024, fF),
           "A_adapter_6p25Hz": run_arm("A", 2048, fA),
           "vocab": V, "epochs": EPOCHS, "lr": LR}
    with open("/data/m1_readout.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    fc = m1.spawn()
    print(f"spawned m1 server-side: {fc.object_id}")
