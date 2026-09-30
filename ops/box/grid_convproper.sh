#!/bin/bash
# Self-contained, idempotent CONV-PROPER grid runner.
#
# Assumes NOTHING about the box state: a Jarvis resume issues a new machine_id
# AND resets the conda env (transformers came back as 5.7.0 with no peft/jiwer).
# So this script provisions its own deps, proves the env can decode, decodes
# whatever cells are still missing, and pauses. Safe to re-run at any point.
set -u
LOG=/home/grid.log
say(){ echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG; }
CK=/home/ckpts; CP=$CK/convproper; LP=$CK/p100lora
mkdir -p /home/grid_out
cd /home/p400box/code || { echo "no code dir"; exit 1; }

say "=== grid_all start ==="

# ---- 1. provision (idempotent; pinned per requirements-decode.txt) --------
say "provisioning deps"
python3 - >/tmp/need 2>&1 <<'PY'
import importlib
need=[]
try:
    import transformers
    if not transformers.__version__.startswith("4.53"): need.append("v")
except Exception: need.append("v")
for m in ("jiwer","peft","einops","whisper_normalizer"):
    try: importlib.import_module(m)
    except Exception: need.append(m)
print("NEED" if need else "OK", need)
PY
cat /tmp/need >> $LOG
if grep -q NEED /tmp/need; then
  say "installing pinned deps"
  pip install -q "transformers==4.53.3" peft jiwer whisper-normalizer einops \
      accelerate safetensors sentencepiece soundfile >> $LOG 2>&1
fi

# ---- 2. preflight: real model load, or refuse to spend -------------------
say "preflight"
python3 -u - >> $LOG 2>&1 <<'PY'
import torch, jiwer, peft, einops                                  # noqa
from whisper_normalizer.english import EnglishTextNormalizer       # noqa
from qwen_sdar.sdar import load_patched_sdar
m,_ = load_patched_sdar(device="cuda", dtype=torch.bfloat16)
n = sum(p.numel() for p in m.parameters())/1e9
assert n > 1.5, n
print(f"PREFLIGHT OK {n:.3f}B")
PY
if ! grep -q "PREFLIGHT OK" $LOG; then
  say "PREFLIGHT FAILED -> pausing without spending"
  python3 /home/selfpause.py >> $LOG 2>&1; exit 1
fi

# ---- 3. A2 conv-aware average (skip if present) --------------------------
if [ ! -f $CP/convA2_avg2225.pt ]; then
  say "building A2 avg 22-25 (conv-aware)"
  python3 ops/avg_lora.py --out $CP/convA2_avg2225.pt \
    $CP/convA2_cand22.pt $CP/convA2_cand23.pt \
    $CP/convA2_cand24.pt $CP/convA2_cand25.pt >> $LOG 2>&1
fi
[ -f $CP/convA2_avg2225.pt ] || { say "AVG MISSING -> pausing"; python3 /home/selfpause.py >>$LOG 2>&1; exit 1; }
say "avg present $(stat -c%s $CP/convA2_avg2225.pt) bytes"

# ---- 4. scorer (inlined so a failed file copy cannot break scoring) ------
cat > /home/score_grid.py <<'PY'
import json,sys,jiwer
from whisper_normalizer.english import EnglishTextNormalizer
n=EnglishTextNormalizer(); tag=sys.argv[1]
rows=[json.loads(l) for l in open(f"/home/grid_out/{tag}_pairs.partial.jsonl")][1:]
e=w=0
for r in rows:
    o=jiwer.process_words([n(r["ref"])],[n(r["hyp"])])
    e+=o.substitutions+o.deletions+o.insertions; w+=o.hits+o.substitutions+o.deletions
print(f"RESULT {tag} FULL-DEV WER: {100*e/w:.3f}  ({e}/{w} over {len(rows)} clips)",flush=True)
PY

# ---- 5. decode the grid --------------------------------------------------
# A cell counts as done ONLY if the pair file holds all 2,703 clips (+1 header).
# Testing mere existence would silently skip a decode killed halfway and then
# score a partial file as if it were the full set.
NEED_LINES=2704
dec(){
  have=$(wc -l < /home/grid_out/$1_pairs.partial.jsonl 2>/dev/null || echo 0)
  if [ "$have" -ge "$NEED_LINES" ]; then
    say "skip $1 (complete: $have lines)"
  else
    [ "$have" -gt 1 ] && say "$1 incomplete ($have lines) - redecoding"
    say "decoding $1"
    python3 -u train/decode_p400_box.py \
      --ckpt $CK/p100_sft_avg.pt --lora "$2" --tag "$1" \
      --feats /home/data/dev_clean_feats.pt --hdr_feats x \
      --full_set --bl 4 --steps 4 --thr 0.99 --eos_thresh 0.90 \
      --out /home/grid_out >> /home/grid_$1.log 2>&1
    say "decode $1 rc=$?"
  fi
  python3 -u /home/score_grid.py "$1" >> $LOG 2>&1 || say "score $1 FAILED"
}

dec ctl_ep25    $LP/p100_lora_wsd_cand25.pt
dec a2_avg2225  $CP/convA2_avg2225.pt
dec ctl_avg2225 $LP/avgA_2225.pt
# Amendment #4 obligation: A2's epoch-8 match to C1's already-spent 4.748.
# NON-ACTING TELEMETRY - every outcome maps to "no action" in the pre-signed
# response table. Run to remove the dev-spend asymmetry, not to decide anything.
dec a2_ep8      $CP/convA2_cand8.pt

say "=== GRID COMPLETE ==="
grep RESULT $LOG | tee -a $LOG
say "pausing"
python3 /home/selfpause.py >> $LOG 2>&1
say "=== grid_all end ==="
