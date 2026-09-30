"""derisk.py — two verification checks.

A) flash->SDPA numeric parity: load SDAR unpatched (real flash_attn + triton RMSNorm)
   and patched (our SDPA/torch-RMSNorm), same inputs, compare logits + greedy argmax.
   Converts the patch's validation from behavioral to numeric.
B) Round-2 checkpoint re-decode under the FIXED (EOS-truncating) metric, all 64 clips:
   cleans the r2-vs-r3 attribution (how much of 1/64 -> 27/64 was CTC vs metric change).

Run:  modal run --detach modal_apps/exploratory/derisk.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import modal

# parity: try a prebuilt flash-attn wheel at RUNTIME (fail-fast); else fall back to an
# exact-math eager attention reference (FlashAttention is exact attention, so an fp32
# eager reference is a valid parity target; the result records which check ran).
FLASH_WHEEL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
               "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl")
flash_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "numpy", "einops")
)
sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece", "peft", "numpy")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-derisk")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=flash_image, gpu="A10G", timeout=1800, volumes={"/data": vol})
def parity_check():
    """Same inputs through unpatched (flash) and patched (SDPA) SDAR; compare logits.
    Falls back to an exact-math eager reference if the flash wheel won't install."""
    import json, shutil, subprocess, torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    flash_ok = False
    try:
        subprocess.run(["pip", "install", "--no-deps", FLASH_WHEEL], check=True, timeout=300)
        import flash_attn  # noqa
        flash_ok = True
    except Exception as e:
        print("flash-attn wheel unavailable:", type(e).__name__, "- using eager exact-math reference")

    path = snapshot_download("JetLM/SDAR-1.7B-Chat-b32")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    MASK_ID = 151669

    # two representative decode-state inputs: plain text, and text + MASK block
    ids_a = tok("The capital of France is", return_tensors="pt").input_ids.cuda()
    ids_b = torch.cat([ids_a, torch.full((1, 4), MASK_ID, device="cuda")], dim=1)

    def run(local_path):
        m = AutoModelForCausalLM.from_pretrained(
            local_path, trust_remote_code=True, torch_dtype=torch.float16,
            low_cpu_mem_usage=True).cuda().eval()
        with torch.no_grad():
            la = m(input_ids=ids_a, attention_mask=torch.ones_like(ids_a)).logits.float().cpu()
            lb = m(input_ids=ids_b, attention_mask=torch.ones_like(ids_b)).logits.float().cpu()
        del m
        torch.cuda.empty_cache()
        return la, lb

    if flash_ok:
        ref_label = "real flash_attn kernels"
        fa_a, fa_b = run(path)
    else:
        ref_label = "eager exact-math attention + fp32 RMSNorm reference"
        ref = "/tmp/sdar_ref"
        shutil.rmtree(ref, ignore_errors=True)
        shutil.copytree(path, ref, symlinks=False)
        rf = ref + "/modeling_sdar.py"
        rs = open(rf).read()
        rs = rs.replace(
            "from flash_attn.ops.triton.layer_norm import rms_norm_fn as flash_rms_norm",
            "def flash_rms_norm(hidden_states, weight, bias=None, eps=1e-6):\n"
            "    d = hidden_states.dtype; hs = hidden_states.to(torch.float32)\n"
            "    v = hs.pow(2).mean(-1, keepdim=True); hs = hs * torch.rsqrt(v + eps)\n"
            "    return weight * hs.to(d)")
        old = """        if torch.all(attention_mask):  # decoding
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
            attn_output = flash_attn_func(
                query_states,
                key_states,
                value_states,
                causal=False,
                softmax_scale=self.scaling
            )"""
        new = """        if attention_mask is None or bool(torch.all(attention_mask)):
            n_rep = query_states.shape[1] // key_states.shape[1]
            k = key_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key_states
            v = value_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else value_states
            qf, kf, vf = query_states.float(), k.float(), v.float()
            attn = torch.softmax(qf @ kf.transpose(-1, -2) * self.scaling, dim=-1)
            attn_output = (attn @ vf).to(query_states.dtype)
            attn_output = attn_output.transpose(1, 2).contiguous()"""
        assert old in rs, "ref patch anchor missing"
        rs = rs.replace(old, new)
        open(rf, "w").write(rs)
        fa_a, fa_b = run(ref)

    # patched copy (same edits as qwen_sdar/sdar.py)
    local = "/tmp/sdar_patched"
    shutil.rmtree(local, ignore_errors=True)
    shutil.copytree(path, local, symlinks=False)
    f = local + "/modeling_sdar.py"
    src = open(f).read()
    src = src.replace(
        "from flash_attn.ops.triton.layer_norm import rms_norm_fn as flash_rms_norm",
        "def flash_rms_norm(hidden_states, weight, bias=None, eps=1e-6):\n"
        "    d = hidden_states.dtype; hs = hidden_states.to(torch.float32)\n"
        "    v = hs.pow(2).mean(-1, keepdim=True); hs = hs * torch.rsqrt(v + eps)\n"
        "    return weight * hs.to(d)")
    old2 = """        if torch.all(attention_mask):  # decoding
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
            attn_output = flash_attn_func(
                query_states,
                key_states,
                value_states,
                causal=False,
                softmax_scale=self.scaling
            )"""
    new2 = """        if attention_mask is None or bool(torch.all(attention_mask)):
            n_rep = query_states.shape[1] // key_states.shape[1]
            k = key_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key_states
            v = value_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else value_states
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                query=query_states, key=k, value=v, attn_mask=None, is_causal=False, scale=self.scaling)
            attn_output = attn_output.transpose(1, 2).contiguous()"""
    assert old2 in src, "patch anchor missing"
    src = src.replace(old2, new2)
    open(f, "w").write(src)
    sd_a, sd_b = run(local)

    def stats(x, y):
        d = (x - y).abs()
        return {"max_abs_diff": d.max().item(), "mean_abs_diff": d.mean().item(),
                "greedy_match": bool((x.argmax(-1) == y.argmax(-1)).all().item())}

    out = {"reference": ref_label,
           "plain_text": stats(fa_a, sd_a), "with_mask_block": stats(fa_b, sd_b)}
    with open("/data/parity_result.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    return out


@app.function(image=sdar_image, gpu="A10G", timeout=2400, volumes={"/data": vol})
def r2_redecode():
    """Decode all 64 training clips with the ROUND-2 checkpoint under the fixed metric."""
    import json, torch
    from peft import PeftModel
    from qwen_sdar.sdar import load_patched_sdar, block_decode, EOS_IDS
    from qwen_sdar.adapter import Adapter

    data = torch.load("/data/librispeech_feats.pt", weights_only=False)
    model, tok = load_patched_sdar(device="cuda", dtype=torch.bfloat16)
    model.config.fuse_cross_entropy = False
    model = PeftModel.from_pretrained(model, "/data/lora_r2").to("cuda").eval()
    sd = torch.load("/data/adapter_r2.pt", weights_only=False)["adapter"]
    adapter = Adapter(in_dim=sd["proj.weight"].shape[1], out_dim=model.config.hidden_size).cuda().float()
    adapter.load_state_dict(sd)
    adapter.eval()

    def wer(ref, hyp):
        r, h = ref.split(), hyp.split()
        d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
        for i in range(len(r) + 1): d[i][0] = i
        for j in range(len(h) + 1): d[0][j] = j
        for i in range(1, len(r) + 1):
            for j in range(1, len(h) + 1):
                d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (r[i-1] != h[j-1]))
        return d[len(r)][len(h)] / max(1, len(r))

    finals, exact = [], 0
    with torch.no_grad():
        for it in data:
            prefix = adapter(it["features"].cuda().float()).unsqueeze(0).to(torch.bfloat16)
            toks = block_decode(model, prefix, block_length=4, max_blocks=32)
            hyp = tok.decode([t for t in toks if t not in EOS_IDS], skip_special_tokens=True).strip()
            finals.append({"target": it["text"], "decoded": hyp, "wer": round(wer(it["text"], hyp), 3)})
            if hyp == it["text"].strip():
                exact += 1
    distinct = len({f["decoded"] for f in finals})
    avg = sum(f["wer"] for f in finals) / len(finals)
    out = {"metric": "EOS-truncated (same as round 3)", "exact": f"{exact}/64",
           "distinct": distinct, "avg_wer": round(avg, 3), "samples": finals[:6]}
    with open("/data/r2_redecode.json", "w") as fp:
        json.dump(out, fp, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    try:
        p = parity_check.remote()
        print("\n=== A) flash->SDPA parity ===")
        for k, v in p.items():
            print(k, v)
    except Exception as e:
        print("parity check failed (likely flash-attn wheel/build):", type(e).__name__)
    r = r2_redecode.remote()
    print("\n=== B) round-2 re-decode, fixed metric ===")
    print(f"exact {r['exact']} | distinct {r['distinct']}/64 | avg WER {r['avg_wer']}")
