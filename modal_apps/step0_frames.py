"""step0_frames.py — is there enough acoustic room per token? (CPU-only, ~2 cents)

WHY. Error analysis of the 6.05% champion's 2620 test-clean outputs found that words needing
more than one SDAR token fail 12.1x more often than single-token words (36.63% vs 3.03%), and
that this survives a frequency control (within freq 5-19: 38.3% vs 3.7%). One candidate
mechanism is that the adapter's 6.25 Hz output simply does not give multi-token words enough
frames.

THE HARD CONSTRAINT. Stage-1 grounding is CTC against the decoder's frozen input-embedding
table. CTC cannot align a target of K tokens to fewer than K frames -- the alignment lattice
is empty. So any clip with frames < tokens is UNGROUNDABLE by construction, and any clip only
slightly above 1.0 is grounded under severe pressure.

Measured on TRAIN clips (what grounding actually consumed) and on test-clean (what we score).
Frames are computed with the real Conv1d arithmetic, not an estimate:
    L_out = floor((L_in + 2*padding - kernel)/stride) + 1,  kernel=3, padding=1
Tokens use the real SDAR tokenizer on the same lowercased text the training targets were
built from -- NOT the Whisper-normalized text, which is an evaluation-only transform.

Run:  modal run modal_apps/step0_frames.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "numpy", "safetensors",
                 "sentencepiece", "huggingface_hub")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-step0")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


def conv_out(L_in, kernel=3, padding=1, stride=2):
    return (L_in + 2*padding - kernel)//stride + 1


@app.function(image=img, cpu=4.0, memory=32768, timeout=3600, volumes={"/data": vol})
def measure():
    import json, torch, collections
    from transformers import AutoTokenizer
    from qwen_sdar.sdar import SDAR_REPO_B4, SDAR_REVISION_B4

    tok = AutoTokenizer.from_pretrained(SDAR_REPO_B4, revision=SDAR_REVISION_B4,
                                        trust_remote_code=True)
    out = {}

    def analyse(clips, name):
        rows = []
        for it in clips:
            T_enc = it["features"].shape[0]                 # encoder frames @ 12.5 Hz
            ids = tok(it["text"], add_special_tokens=False).input_ids
            K = len(ids) + 1                                # +1 for the EOS the target carries
            rows.append((T_enc, conv_out(T_enc, stride=2), conv_out(T_enc, stride=1), K))
        r625 = sorted(f/k for _, f, _, k in rows)
        r125 = sorted(f/k for _, _, f, k in rows)
        infeasible = sum(1 for _, f, _, k in rows if f < k)
        tight = sum(1 for _, f, _, k in rows if f < 1.5*k)
        n = len(rows)

        def pct(s, p): return round(s[int(p*(len(s)-1))], 3)
        res = {"n_clips": n,
               "frames_per_token_6.25Hz": {"p1": pct(r625, .01), "p5": pct(r625, .05),
                                           "p25": pct(r625, .25), "p50": pct(r625, .50),
                                           "p95": pct(r625, .95), "min": round(r625[0], 3)},
               "frames_per_token_12.5Hz_p5": pct(r125, .05),
               "frames_per_token_12.5Hz_p50": pct(r125, .50),
               "clips_INFEASIBLE_at_6.25Hz(frames<tokens)": infeasible,
               "pct_infeasible": round(100*infeasible/n, 2),
               "clips_TIGHT_at_6.25Hz(<1.5x)": tight,
               "pct_tight": round(100*tight/n, 2),
               "clips_infeasible_at_12.5Hz": sum(1 for _, _, f, k in rows if f < k)}
        print(f"\n=== {name} ===", flush=True)
        for k, v in res.items():
            print(f"  {k}: {v}", flush=True)
        out[name] = res

        # per-WORD margin. Two proxies, because the crude one over-states the problem:
        #   (a) CLIP-MEAN: every word gets the clip's average frames/word. Crude -- a long rare
        #       word is spoken longer than the average word, so this under-allocates it.
        #   (b) CHAR-PROPORTIONAL: the clip's frames split across words in proportion to
        #       character count, a reasonable stand-in for duration. Read this one.
        wtok = collections.Counter()
        below_mean = collections.Counter(); below_char = collections.Counter()
        ratios = collections.defaultdict(list)
        for it in clips[:3000]:
            T = conv_out(it["features"].shape[0], stride=2)
            words = it["text"].split()
            if not words: continue
            fpw = T/len(words); nchar = sum(len(w) for w in words) or 1
            for w in words:
                k = min(len(tok(" "+w, add_special_tokens=False).input_ids), 4)
                alloc = T*len(w)/nchar
                wtok[k] += 1
                if fpw   < k: below_mean[k] += 1
                if alloc < k: below_char[k] += 1
                ratios[k].append(alloc/k)
        print("  --- per-word frames-per-token margin ---", flush=True)
        print("    tok        n   below(clip-mean)  below(char-prop)  median frames/token",
              flush=True)
        for k in sorted(wtok):
            if wtok[k] < 20: continue
            rr = sorted(ratios[k])
            print("    %3d  %7d   %14.1f%%  %15.1f%%  %19.2f"
                  % (k, wtok[k], 100*below_mean[k]/wtok[k], 100*below_char[k]/wtok[k],
                     rr[len(rr)//2]), flush=True)
        out[name]["per_word_margin"] = {
            str(k): {"n": wtok[k],
                     "pct_below_clipmean": round(100*below_mean[k]/wtok[k], 1),
                     "pct_below_charprop": round(100*below_char[k]/wtok[k], 1),
                     "median_frames_per_token": round(sorted(ratios[k])[len(ratios[k])//2], 2)}
            for k in sorted(wtok) if wtok[k] >= 20}

    # TRAIN clips -- what stage-1 grounding actually saw
    devidx = set(json.load(open("/data/dev_split_100h.json"))["dev_indices"])
    train = []
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            if it["idx"] not in devidx:
                train.append(it)
        if len(train) > 12000:
            break
    analyse(train, "train-clean-100 (grounding input)")

    analyse(torch.load("/data/test_clean_feats.pt", weights_only=False), "test-clean")

    with open("/data/step0_frames_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    print("\nSTEP0_RESULT " + json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main():
    measure.remote()
