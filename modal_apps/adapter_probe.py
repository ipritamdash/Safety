"""adapter_probe.py — is the multi-token penalty already present at the ADAPTER OUTPUT?

WHY. On the 6.05% champion's own 2620 test-clean outputs, words needing >1 SDAR token fail
12.1x more often than single-token words (36.63% vs 3.03%), carrying ~2.74 of the 6.05 WER
points. The decode sweep showed ~85% of that survives fully sequential decoding, so it is
made in training, not in decoding. The leading mechanism (M1):

    the adapter is Conv1d(k=3, stride=2) -> GELU -> Linear -> LayerNorm -> gain.
    Each output pseudo-embedding sees 3 input frames (240 ms) and has ZERO coupling to its
    neighbours -- no attention, no recurrence. A single-token word is self-contained in one
    span; a multi-token word requires COORDINATING adjacent outputs, which this architecture
    structurally cannot do.

THE TEST. Stage-1 grounding reads the adapter out through the frozen input-embedding table:
`logits = (h @ E.T) * s` (stage_ctc.py:5), with s = exp(log_s) stored in the checkpoint. So we
can greedy-CTC-decode the adapter's own output with NO decoder and NO extra weights, and split
the resulting word error rate by the reference word's token count.

    adapter penalty >= ~8x  -> the information is already degraded at the adapter output.
                               M1 confirmed and localised to stage 1, before the decoder runs.
    adapter penalty  < ~3x  -> the adapter output is fine; the penalty is manufactured in
                               stage 2/3, and a LoRA-only intervention is the right next move.

THE CONFOUND, AND THE CONTROL. `ctc_sft30h_stair_best.pt` is the SFT-stage adapter: it was
trained THROUGH the frozen decoder, so its output is no longer optimised for the E-readout and
may simply have drifted out of E-space. A bad readout would then say nothing about missing
information. Control: run the identical probe on a PURE GROUNDING adapter (`ctc_ga_conv_s2_best`,
same conv/stride-2 topology), whose only objective ever WAS the E-readout. If BOTH show the
multi-token penalty, drift is not the explanation.

Absolute WER here is expected to be poor (a linear readout off 5M params -- previously measured
~49.5%). Only the single-token vs multi-token RATIO is the measurement.

Run:  modal run --detach modal_apps/adapter_probe.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy", "einops",
                 "jiwer", "whisper_normalizer")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-adapterprobe")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

# (tag, checkpoint, what it controls for)
#
# ROUND 2 -- does TEMPORAL CONTEXT in the adapter reduce the multi-token penalty?
# The `_best.pt` files of the grounding ablation are at epochs 46/50/24/16, so comparing them
# would confound topology with training progress (and that ablation was previously retracted as
# under-trained for exactly this reason). The ROLLING checkpoints are all at EPOCH 50 with the
# same data and schedule, so they are the epoch-matched set and the only fair comparison.
#
# The decisive pair is proj2_s1 vs convstk_s1: same stride (12.5 Hz), same epoch, same depth
# budget -- the ONLY difference is that convstack adds two k=5 stride-1 depthwise-separable
# convolutions BEFORE the strided conv, widening the receptive field from 3 input frames
# (240 ms) to ~11 (~880 ms). proj2's extra depth is POINTWISE (Linear(out,out) after the
# downsample) and adds no temporal context at all.
#
# NOTE on the readout scale s: logits = (h @ E.T) * s with s > 0, and argmax is invariant to
# positive scaling -- so greedy CTC decoding does not depend on s at all. Missing log_s is fine.
PROBES = [
    ("trainable_blank", "/data/ctc_blank_conv_s2_best.pt",
     "FIX: blank as trainable class V -> dev-WER 0.175. Baseline (frozen blank) re-verified "
     "this run at readout WER 60.06% / single 13.16% / multi 81.72% / ratio 6.21x"),
]


def _align(r, h):
    n, m = len(r), len(h)
    d = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): d[i][0] = i
    for j in range(m+1): d[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1] != h[j-1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (r[i-1] != h[j-1]):
            ops.append(("ok" if r[i-1] == h[j-1] else "sub", r[i-1])); i -= 1; j -= 1
        elif j > 0 and d[i][j] == d[i][j-1] + 1:
            ops.append(("ins", None)); j -= 1
        else:
            ops.append(("del", r[i-1])); i -= 1
    return ops[::-1]


@app.function(image=img, gpu="A10G", timeout=2*3600, volumes={"/data": vol}, retries=3)
def probe():
    import json, torch, collections
    from whisper_normalizer.english import EnglishTextNormalizer
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.requires_grad_(False)
    embed = model.get_input_embeddings()
    E = embed.weight.detach().float()                 # (V, H) frozen input-embedding table
    H = model.config.hidden_size
    rms = measure_embedding_rms(embed.weight)
    print(f"[probe] E {tuple(E.shape)} | hidden {H} | MASK_ID(blank) {MASK_ID}", flush=True)

    clips = torch.load("/data/test_clean_feats.pt", weights_only=False, map_location="cpu")
    print(f"[probe] {len(clips)} test-clean clips", flush=True)
    norm = EnglishTextNormalizer()

    ntok_cache = {}
    def ntok(w):
        if w not in ntok_cache:
            ntok_cache[w] = len(tok(" " + w, add_special_tokens=False).input_ids)
        return ntok_cache[w]

    results = {}
    for tag, ckpt, why in PROBES:
        st = torch.load(ckpt, weights_only=False, map_location=dev)
        adapter = Adapter(in_dim=1024, out_dim=H,
                          stride=st.get("adapter_stride", 2),
                          adapter_kind=st.get("adapter_kind", "conv"),
                          target_rms=rms).to(dev).float()
        adapter.load_state_dict(st["adapter"]); adapter.eval()
        s = float(torch.exp(st["log_s"]).item()) if "log_s" in st else 1.0
        # BLANK-AWARE READOUT. Checkpoints trained after the trainable-blank fix carry
        # blank_w/blank_b and their CTC blank is the APPENDED class V, not MASK_ID. Probing
        # such a checkpoint with the old readout would omit the blank column entirely and
        # resurrect every insertion the fix removes -- i.e. it would measure a model that
        # does not exist. Detect and branch explicitly rather than assuming.
        has_blank = "blank_w" in st
        bw = st["blank_w"].to(dev).float() if has_blank else None
        bb = st["blank_b"].to(dev).float() if has_blank else None
        BLANK = E.shape[0] if has_blank else MASK_ID
        print(f"[probe] readout: {'TRAINABLE BLANK (class V)' if has_blank else 'legacy blank=MASK_ID'}",
              flush=True)
        print(f"\n[probe] === {tag}: {ckpt} (ep {st.get('epoch')}, s={s:.3f}) | {why} ===",
              flush=True)

        cell = collections.defaultdict(lambda: [0, 0])
        E_edits = E_words = 0
        with torch.no_grad():
            for i, it in enumerate(clips):
                h = adapter(it["features"].to(dev).float())          # (T', H)
                logits = (h @ E.T) * s                               # the stage-1 readout
                if has_blank:
                    logits = torch.cat([logits, (h @ bw + bb).unsqueeze(-1)], dim=-1)
                ids = logits.argmax(-1).tolist()
                # CTC greedy: collapse repeats, drop blank (= MASK_ID)
                out, prev = [], None
                for t in ids:
                    # drop the CTC blank. With the trainable-blank fix that class is V,
                    # which is OUTSIDE the tokenizer range -- passing it to decode() yields
                    # None and crashes. Legacy checkpoints keep blank == MASK_ID.
                    if t != prev and t != BLANK:
                        out.append(t)
                    prev = t
                hyp = norm(tok.decode(out, skip_special_tokens=True)).split()
                ref = norm(it["text"]).split()
                if not ref:
                    continue
                ops = _align(ref, hyp)
                E_edits += sum(1 for o in ops if o[0] != "ok"); E_words += len(ref)
                for op, rw in ops:
                    if rw is None:
                        continue
                    k = "multi" if ntok(rw) > 1 else "single"
                    cell[k][0] += 1; cell[k][1] += (op != "ok")
                if (i+1) % 500 == 0:
                    print(f"[probe] {tag} {i+1}/{len(clips)}", flush=True)

        n1, e1 = cell["single"]; nm, em = cell["multi"]
        r1, rm = 100*e1/max(1, n1), 100*em/max(1, nm)
        res = {"tag": tag, "ckpt": ckpt, "epoch": st.get("epoch"), "scale": s,
               "readout_wer": round(100*E_edits/max(1, E_words), 2),
               "single_token_err": round(r1, 2), "single_n": n1,
               "multi_token_err": round(rm, 2), "multi_n": nm,
               "ratio_multi_over_single": round(rm/max(1e-9, r1), 2)}
        results[tag] = res
        print(f"[probe] {tag}: readout WER {res['readout_wer']}%  |  "
              f"single {r1:.2f}% (n={n1})  multi {rm:.2f}% (n={nm})  "
              f"RATIO {res['ratio_multi_over_single']}x", flush=True)
        with open("/data/adapter_probe_result.json", "w") as fp:
            json.dump(results, fp, indent=2)
        vol.commit()
        del adapter
        torch.cuda.empty_cache()

    print("\nPROBE_RESULT " + json.dumps(results), flush=True)
    print("\nREAD: ratio >= ~8x on BOTH -> M1 confirmed, penalty already at the adapter output "
          "(and not explained by SFT drift). ratio < ~3x -> penalty is made in stage 2/3.",
          flush=True)
    return results


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(probe.remote(), indent=2))
