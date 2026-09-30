"""bench_batching.py — how much wall time would batching actually save? MEASURE, don't infer.

WHY THIS EXISTS. The plan is ~51 h of sequential GPU time, and p2+p3 are 38 of those hours.
Both stages currently run ONE CLIP AT A TIME: `for it in batch: ... (l/len(batch)).backward()`.
That is gradient accumulation, so the optimizer step is already the sum over `batch_clips`
clips -- batching them into a single forward computes THE SAME GRADIENT, just in one pass
instead of N. It is not a recipe change, it is the same math computed better.

Measured facts that motivate this, not guesses:
  * nvidia-smi inside the running grounding job: A10, 95% util, 151W/150W (AT the power cap),
    but only 5,720 MiB of 23,028 MiB used -- we are out of time, not memory.
  * grounding is 45.9 ms per clip-step (2850 clips x 50 ep in ~1.82 h, measured).

WHAT IS UNKNOWN, and is the entire point of this file: whether batching converts that spare
memory into throughput. At batch 1 each decoder forward re-reads ~3.4 GB of frozen weights from
HBM to process ONE sequence; batching should amortise that. "Should" is why we measure.

WHAT THIS MEASURES
  A. GROUNDING step: adapter -> ctc_logits (h @ E.T, the 151,936-wide readout) -> CTCLoss ->
     backward. This is the whole of p1/p1b.
  B. DECODER step: the masked-CE path through the FROZEN SDAR decoder under the staircase mask,
     forward + backward to the adapter. This is the expensive half of p2 and all of p3.

Each at batch 1, 2, 4, 8, 16. Two length regimes, because they bracket the truth:
  * UNIFORM  -- every sequence the same length. No padding waste. This is the CEILING.
  * REALISTIC-- lengths drawn from the measured LibriSpeech distribution, padded to the max in
     the batch. Padding waste is real, so this is what you would actually get.

Reporting both is the honest thing: quoting only the uniform number would overstate the win.

WHAT THIS IS NOT. It measures THROUGHPUT and PEAK MEMORY, not correctness. The tensors are
random, and the loss values are meaningless. Whether batched training reproduces the current
trajectory is a SEPARATE question -- already settled for the adapter and CTC (verified offline:
zero-padding a batch changes the adapter output by max 0.000e+00, because Conv1d(k=3,padding=1)
already zero-pads the boundary; and batched CTCLoss(reduction="mean") equals the current
per-clip mean exactly). It is NOT settled for the decoder path, which is why the decoder number
below only tells you whether the work is WORTH doing, not whether it is safe.

NO TRAINING, NO CHECKPOINTS, NOTHING WRITTEN. ~10 min on one A10G, ~$0.20.
Run:  modal run modal_apps/bench_batching.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "numpy", "safetensors",
                 "sentencepiece", "huggingface_hub", "peft", "einops")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-benchbatch")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)

BATCHES = [1, 2, 4, 8, 16]
BL = 4                      # staircase / loss block width, matches training
ITERS = 8                   # timed iterations after warmup


def _bench_body():
    import time, json, statistics, torch
    import torch.nn as nn
    from qwen_sdar.sdar import load_patched_sdar, SDAR_REPO_B4, SDAR_REVISION_B4, MASK_ID, EOS_IDS
    from qwen_sdar.adapter import Adapter, measure_embedding_rms

    dev = "cuda"
    torch.manual_seed(0)
    print(f"[bench] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    model, tok = load_patched_sdar(device=dev, dtype=torch.bfloat16,
                                   repo=SDAR_REPO_B4, revision=SDAR_REVISION_B4)
    model.config.fuse_cross_entropy = False
    model.requires_grad_(False); model.eval()
    embed = model.get_input_embeddings()
    H = model.config.hidden_size
    E = embed.weight.detach().float()
    V = E.shape[0]

    adapter = Adapter(in_dim=1024, out_dim=H, stride=1, adapter_kind="conv",
                      target_rms=measure_embedding_rms(embed.weight)).to(dev).float()
    log_s = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(40.0))), device=dev))
    blank_w = nn.Parameter(torch.zeros(H, device=dev))
    blank_b = nn.Parameter(torch.zeros(1, device=dev))
    ctc_fn = nn.CTCLoss(blank=V, zero_infinity=True)

    # MEASURED length distribution (7,135 real train-clean-100 clips, this session):
    # target tokens median 44; at 12.5 Hz a clip is ~2.09*2 frames per token.
    T_MED, L_MED = 160, 44

    def lengths(B, uniform):
        if uniform:
            return [T_MED]*B, [L_MED]*B
        g = torch.Generator().manual_seed(B)
        # lognormal-ish spread around the median, clamped to the measured p10..p90 band
        ts = [int(max(60, min(320, torch.normal(torch.tensor(float(T_MED)),
              torch.tensor(55.0), generator=g).item()))) for _ in range(B)]
        ls = [max(8, min(80, int(t/3.6))) for t in ts]
        return ts, ls

    _extra = [log_s, blank_w, blank_b]

    def _zero():
        adapter.zero_grad(set_to_none=True)
        for q in _extra:
            q.grad = None

    def timeit(fn):
        # PEAK MEMORY matters as much as time here: it decides the largest usable batch, and the
        # measured headroom (5.7 of 23 GiB at batch 1) is the whole reason batching looks viable.
        _zero()
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(ITERS):
            _zero()
            torch.cuda.synchronize(); t0 = time.time()
            fn(); torch.cuda.synchronize()
            ts.append(time.time()-t0)
        return statistics.median(ts), torch.cuda.max_memory_allocated()/2**30

    def stair(L):
        b = torch.arange(L, device=dev) // BL
        return (b[None, :] <= b[:, None])[None, None]

    results = {"gpu": torch.cuda.get_device_name(0), "grounding": {}, "decoder": {}}

    # ---------- A. GROUNDING STEP ----------
    for uniform in (True, False):
        key = "uniform" if uniform else "realistic"
        for B in BATCHES:
            Ts, Ls = lengths(B, uniform)
            Tmax = max(Ts)
            feats = torch.randn(B, Tmax, 1024, device=dev)
            tgts = [torch.randint(1, V, (L,), device=dev) for L in Ls]

            def step():                     # grads are zeroed by timeit(), OUTSIDE the timer
                h = adapter(feats)                              # (B,Tmax,H)
                logits = torch.cat([(h @ E.T) * torch.exp(log_s),
                                    (h @ blank_w + blank_b).unsqueeze(-1)], dim=-1)
                lp = torch.log_softmax(logits, dim=-1).transpose(0, 1)   # (T,B,V+1)
                loss = ctc_fn(lp, torch.nn.utils.rnn.pad_sequence(tgts, batch_first=True),
                              torch.tensor(Ts, device=dev), torch.tensor(Ls, device=dev))
                loss.backward()
            try:
                t, mem = timeit(step)
                results["grounding"].setdefault(key, {})[B] = {
                    "sec_per_step": round(t, 5), "ms_per_clip": round(1000*t/B, 3),
                    "peak_gib": round(mem, 2)}
                print(f"[bench] grounding {key:9s} B={B:2d}: {1000*t/B:7.2f} ms/clip  "
                      f"peak {mem:5.2f} GiB", flush=True)
            except torch.cuda.OutOfMemoryError:
                results["grounding"].setdefault(key, {})[B] = "OOM"
                print(f"[bench] grounding {key:9s} B={B:2d}: OOM", flush=True)
                torch.cuda.empty_cache()

    # ---------- B. DECODER STEP (the p2/p3 cost) ----------
    for uniform in (True, False):
        key = "uniform" if uniform else "realistic"
        for B in BATCHES:
            Ts, Ls = lengths(B, uniform)
            # prefix padded to %BL, then the text block, as training does
            Ps = [t + (-t) % BL for t in Ts]
            Pmax, Lmax = max(Ps), max(Ls)
            Lseq = Pmax + Lmax
            feats = torch.randn(B, max(Ts), 1024, device=dev)
            ids = torch.randint(1, V, (B, Lmax), device=dev)

            def step():                     # grads are zeroed by timeit(), OUTSIDE the timer
                h = adapter(feats).to(torch.bfloat16)                 # (B,T',H)
                pad = Pmax - h.shape[1]
                if pad > 0:
                    h = torch.cat([h, h.new_zeros(B, pad, H)], 1)
                masked = torch.full_like(ids, MASK_ID)
                inp = torch.cat([h, embed(masked).to(h.dtype)], 1)    # (B,Lseq,H)
                # MATERIALISED per-sample, not expand(). expand() is a view and would
                # understate memory; a real batched implementation needs a distinct mask per
                # sample because each has different padding to mask out. Measuring the view
                # would make batching look cheaper than it is.
                am = stair(inp.shape[1]).repeat(B, 1, 1, 1)
                if not uniform:
                    for _i, (_p, _l) in enumerate(zip(Ps, Ls)):
                        if _p < Pmax:            # prefix padding: nothing may attend to it
                            am[_i, :, :, _p:Pmax] = False
                        if _l < Lmax:            # text padding
                            am[_i, :, :, Pmax+_l:] = False
                out = model(inputs_embeds=inp, attention_mask=am).logits
                ce = torch.nn.functional.cross_entropy(
                    out[:, Pmax:].reshape(-1, out.shape[-1]).float(), ids.reshape(-1))
                ce.backward()
            try:
                t, mem = timeit(step)
                results["decoder"].setdefault(key, {})[B] = {
                    "sec_per_step": round(t, 5), "ms_per_clip": round(1000*t/B, 3),
                    "peak_gib": round(mem, 2)}
                print(f"[bench] decoder   {key:9s} B={B:2d}: {1000*t/B:7.2f} ms/clip  "
                      f"peak {mem:5.2f} GiB", flush=True)
            except torch.cuda.OutOfMemoryError:
                results["decoder"].setdefault(key, {})[B] = "OOM"
                print(f"[bench] decoder   {key:9s} B={B:2d}: OOM", flush=True)
                torch.cuda.empty_cache()

    # ---------- speedups ----------
    for part in ("grounding", "decoder"):
        for key in ("uniform", "realistic"):
            d = results[part].get(key, {})
            base = d.get(1)
            if not isinstance(base, dict):
                continue
            for B, v in d.items():
                if isinstance(v, dict):
                    v["speedup_vs_b1"] = round(base["ms_per_clip"]/v["ms_per_clip"], 2)
    _tag = results["gpu"].replace(" ", "_").replace("/", "_")
    with open(f"/data/bench_batching_{_tag}.json", "w") as fp:
        json.dump(results, fp, indent=2)
    vol.commit()
    print("\nBENCH " + json.dumps(results), flush=True)
    return results


@app.function(image=img, gpu="A10G", timeout=3600, volumes={"/data": vol})
def bench():
    """A10G — the GPU every training stage currently uses."""
    return _bench_body()


@app.function(image=img, gpu="A100", timeout=3600, volumes={"/data": vol})
def bench_a100():
    """A100 — ~2.6x the memory bandwidth at ~1.8x the price. At batch 1 the decoder re-reads
    ~3.4 GB of frozen weights per clip, which is a bandwidth-bound regime, so this is the one
    lever that could halve WALL TIME with ZERO code change and ZERO numerics risk (same ops,
    same precision, different silicon). Untested until now."""
    return _bench_body()


@app.local_entrypoint()
def main():
    import json
    ra = bench.remote()
    rb = bench_a100.remote()
    print("\n=== A10G vs A100, ms per clip (lower is better) ===")
    for part in ("grounding", "decoder"):
        for key in ("uniform", "realistic"):
            da = ra.get(part, {}).get(key, {}); db = rb.get(part, {}).get(key, {})
            for B in sorted(set(da) | set(db), key=lambda x: int(x)):
                va, vb = da.get(B), db.get(B)
                if isinstance(va, dict) and isinstance(vb, dict):
                    sp = va["ms_per_clip"] / vb["ms_per_clip"]
                    print(f"  {part:9s} {key:9s} B{B:<3} A10G {va['ms_per_clip']:7.2f}  "
                          f"A100 {vb['ms_per_clip']:7.2f}   A100 is {sp:.2f}x faster")
    print("\nCOST-NEUTRAL THRESHOLD: A100 costs ~1.8x/hr, so it must be >1.8x faster to be")
    print("cheaper. Below that it still buys TIME, just not money.")
    r = ra
    print("\n=== SPEEDUP vs batch-1 (higher is better) ===")
    for part in ("grounding", "decoder"):
        for key in ("uniform", "realistic"):
            d = r.get(part, {}).get(key, {})
            row = "  ".join(f"B{B}:{v.get('speedup_vs_b1','-')}x"
                            for B, v in sorted(d.items(), key=lambda x: int(x[0]))
                            if isinstance(v, dict))
            print(f"  {part:9s} {key:9s} {row}")
    print("\nREAD: 'realistic' is what you would actually get; 'uniform' is the ceiling.")
    print("The decoder row decides whether batching is worth building for p2/p3.")
