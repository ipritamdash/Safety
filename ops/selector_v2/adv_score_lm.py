#!/usr/bin/env python3
"""Independent GPT-2 scoring of nbest_dev.jsonl (adversarial review). Resumable."""
import json, os, time
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

NBEST = "/Users/prita/diffusion-asr/artifacts/lattice_2026-08-19/nbest_dev.jsonl"
D = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(D, "lmscores_gpt2.jsonl")

texts, seen = [], set()
for line in open(NBEST):
    for h in json.loads(line)["hyps"]:
        if h["text"] not in seen:
            seen.add(h["text"]); texts.append(h["text"])
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        try: done.add(json.loads(line)["text"])
        except Exception: pass
texts = [t for t in texts if t not in done]
print(f"{len(texts)} remaining", flush=True)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()
BOS = tok.bos_token_id
enc = [tok.encode(t) for t in texts]
order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
f = open(OUT, "a")
B = 16
t0 = time.time()
with torch.no_grad():
    for s in range(0, len(order), B):
        idx = order[s:s+B]
        seqs = [[BOS] + enc[i] for i in idx]
        L = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), L), BOS, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.bool)
        for j, x in enumerate(seqs):
            inp[j, :len(x)] = torch.tensor(x); mask[j, 1:len(x)] = True
        inp = inp.to(dev)
        logits = model(inp).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        tlp = lp.gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1).cpu()
        m = mask[:, 1:]
        tot = (tlp * m).sum(1); ntok = m.sum(1)
        for j, i in enumerate(idx):
            f.write(json.dumps({"text": texts[i], "sum": float(tot[j]),
                                "ntok": int(ntok[j])}) + "\n")
        f.flush()
        if s % (B*100) == 0:
            print(f"{s}/{len(order)} {time.time()-t0:.0f}s", flush=True)
f.close(); print("DONE_ALL")
