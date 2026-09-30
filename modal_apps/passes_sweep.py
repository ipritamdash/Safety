"""passes_sweep.py — does giving width-4 decoding more refinement passes recover
the errors that sit on force-filled positions?

THE QUESTION. Our decoder commits a position when its confidence clears 0.99.
Positions still blank when the pass budget runs out are FORCE-FILLED: best guess,
committed, done. The pass budget exists to bound decode time. Measured on the
shipped setting (width 4, 4 passes): ~9.9% of positions are non-threshold
commits, and the saved lattice shows they carry ~70% of the errors an oracle
could repair from the model's own top-32 shortlist.

So: raise ONLY the pass budget, hold the confidence bar at 0.99, and see whether
those positions resolve honestly instead of being guessed.

  more passes -> fewer force-fills AND lower WER  => the door opens; the cost is
      decode time, and the trade is then a measurable dial.
  more passes -> fewer force-fills, WER unchanged  => equally valuable: those
      positions are genuinely unknowable to this model and the oracle's headroom
      there is unreachable. Settles it honestly.

DISTINCT from the threshold sweep already run: that raised the confidence BAR
(making commits rarer, decode nearly sequential, 2.9x slower for 2 errors). This
holds the bar fixed and raises the BUDGET. Different dial, never measured.

Full test-clean, all 2,620 clips (no subsets). Decode only — no training, no
gradients, no reward. Word error counts are card-insensitive, so this runs on
A100 by explicit owner decision (2026-09-04); the per-arm timings below are
comparable ONLY to each other and must never be placed beside an H100 number.

Launch:  MODAL_PROFILE=calmhilo modal run --detach modal_apps/passes_sweep.py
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
                 "numpy", "einops", "jiwer", "whisper_normalizer")
    .add_local_python_source("qwen_sdar")
    .add_local_dir(str(pathlib.Path(__file__).resolve().parents[1] / "train"),
                   remote_path="/root/train")
)
app = modal.App("qwen-sdar-passes-sweep")
bkp = modal.Volume.from_name("rl-backup-2026-09", create_if_missing=False)

# (bl, steps, eos_mid_thr, label). Arms 1-4 sweep the pass BUDGET at width 4.
# Arm 5 tests the other lever at the same positions: a better CHOICE when a
# force-fill fires (refuse a low-confidence end-of-sequence token instead of
# taking it blindly). Arms 6-7 repeat that intervention at width 32, where the
# withdrawn block-32 deletion claim says the damage should be largest — that
# claim was withdrawn precisely because this intervention was never completed.
# Pass-budget arms RETIRED mid-run 2026-09-04: at width 4 the progress
# guarantee commits >=1 slot/pass, so a 4-slot block always fills within 4
# passes — steps>4 never execute (verified: s8 byte-identical to s4, 2434
# errors, 5966 forced). The budget lever does not exist at w4. Remaining
# question: the EOS guard at forced commits, at both widths.
ARMS = [
    (4, 4, 0.90, "w4_s4_eosguard"),
    (32, 24, None, "w32_s24_control"),
    (32, 24, 0.90, "w32_s24_eosguard"),
]
BATCH = 16


@app.function(image=img, gpu="A100", timeout=3 * 3600,
              volumes={"/bkp": bkp}, memory=65536)
def sweep_arm(BL, steps, eos_mid, label):
    import json
    import time

    import torch
    sys.path.insert(0, "/root/train")
    sys.path.insert(0, "/root")
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer

    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO, SDAR_REVISION, \
        MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms
    from lora_loss import prefix_of
    from batched_decode import batched_stair_decode
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    nrm = EnglishTextNormalizer()
    out_dir = "/bkp/passes_sweep"
    os.makedirs(out_dir, exist_ok=True)
    INIT_LORA = "/bkp/p100_champion_chain/interp50_v2.pt"
    ADAPTER = "/bkp/p100_champion_chain/p100_sft_avg.pt"

    clips = torch.load("/bkp/test_clean_feats.pt", weights_only=False,
                       map_location="cpu")
    n = len(clips)
    assert n == 2620, f"expected full test-clean 2620 clips, got {n}"
    print(f"[sweep] full test-clean: {n} clips", flush=True)

    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16,
                                   repo=SDAR_REPO, revision=SDAR_REVISION)
    model.requires_grad_(False)
    lc = torch.load(INIT_LORA, weights_only=False, map_location="cpu")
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
    embed = model.get_input_embeddings()
    nl_id = tok.encode("\n")[-1]
    mask_e = embed(torch.tensor([MASK_ID], device="cuda")).detach()
    st = torch.load(ADAPTER, weights_only=False, map_location="cuda")
    ad = Adapter(in_dim=1024, out_dim=model.config.hidden_size,
                 stride=st.get("adapter_stride", 1),
                 adapter_kind=st.get("adapter_kind", "conv"),
                 target_rms=measure_embedding_rms(embed.weight)).to("cuda").float()
    ad.load_state_dict(st["adapter"])
    ad.eval()

    def model_fn(x, am):
        return model(inputs_embeds=x, attention_mask=am).logits

    def embed_fn(ids):
        return embed(ids.to("cuda"))

    results = {"n_clips": n, "thr": 0.99, "eos_thresh": 0.90,
               "gpu": torch.cuda.get_device_name(0), "arms": {}}
    per_clip = {}
    if True:
        stats = {}
        errs, hyps = [], []
        t0 = time.time()
        with torch.no_grad():
            for i0 in range(0, n, BATCH):
                sl = list(range(i0, min(i0 + BATCH, n)))
                pres = [prefix_of(ad, clips[i]["features"].float(), embed,
                                  nl_id, "cuda", bl=BL) for i in sl]
                outs = batched_stair_decode(
                    model_fn, embed_fn, mask_e, pres, EOS_IDS,
                    token_budget=160, bl=BL, steps=steps, thr=0.99,
                    eos_thresh=0.90, temperature=0.0, _stats=stats,
                    eos_mid_thr=eos_mid)
                for j, toks in enumerate(outs):
                    hyp = nrm(tok.decode(toks, skip_special_tokens=True).strip())
                    ref = nrm(clips[sl[j]]["text"])
                    hyps.append(hyp)
                    if not hyp.strip():
                        errs.append(len(ref.split()))
                        continue
                    o = jiwer.process_words(ref, hyp)
                    errs.append(o.substitutions + o.deletions + o.insertions)
                if i0 % 640 == 0:
                    print(f"[sweep] {label} {i0}/{n}", flush=True)
        dt = time.time() - t0
        tot_ref = sum(len(nrm(c["text"]).split()) for c in clips)
        wer = 100 * sum(errs) / tot_ref
        forced = stats.get("forcefill", 0) + stats.get("progress", 0) \
            + stats.get("stallbreak", 0)
        total_pos = forced + stats.get("commit", 0)
        results["arms"][label] = {
            "bl": BL, "steps": steps, "eos_mid_thr": eos_mid,
            "errors": sum(errs), "ref_words": tot_ref,
            "wer": wer, "commit_counts": dict(stats),
            "forced_positions": forced, "total_positions": total_pos,
            "forced_frac": forced / max(total_pos, 1),
            "seconds": dt}
        per_clip[label] = errs
        print(f"[sweep] {label}: WER {wer:.4f} ({sum(errs)} errors), "
              f"forced {forced}/{total_pos} = {100*forced/max(total_pos,1):.2f}%, "
              f"{dt/60:.1f} min", flush=True)
        json.dump(results, open(f"{out_dir}/arm_{label}.json", "w"), indent=1)
        json.dump(per_clip, open(f"{out_dir}/arm_{label}_perclip.json", "w"))
        bkp.commit()

    return results["arms"][label]


@app.local_entrypoint()
def main():
    import json
    for r in sweep_arm.starmap(ARMS):
        print(json.dumps(r, indent=1))
