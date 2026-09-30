"""
probe_sdar_modal.py — run the SDAR feasibility check on a real CUDA GPU via Modal.

Answers Question A: does SDAR accept `inputs_embeds` (so we can feed audio features
as a prefix)? Runs on Modal's free-tier GPU. Pins transformers==4.52.3 (SDAR's build
version) and patches out the CUDA-only flash_attn (swaps in SDPA), so the image is lean
and needs no flash-attn compile.

Run:
    modal run modal_apps/exploratory/probe_sdar.py
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers==4.52.3",
        "accelerate",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
    )
)

app = modal.App("sdar-probe", image=image)


@app.function(gpu="T4", timeout=1800)
def probe():
    import torch, inspect, shutil
    from huggingface_hub import snapshot_download

    path = snapshot_download("JetLM/SDAR-1.7B-Chat-b32")
    local = "/root/sdar_local"
    shutil.rmtree(local, ignore_errors=True)
    shutil.copytree(path, local, symlinks=False)

    # --- patch out CUDA-only flash_attn: torch RMSNorm + SDPA attention ---
    f = local + "/modeling_sdar.py"
    src = open(f).read()
    old1 = "from flash_attn.ops.triton.layer_norm import rms_norm_fn as flash_rms_norm"
    new1 = (
        "def flash_rms_norm(hidden_states, weight, bias=None, eps=1e-6):  # patched: torch RMSNorm\n"
        "    input_dtype = hidden_states.dtype\n"
        "    hs = hidden_states.to(torch.float32)\n"
        "    variance = hs.pow(2).mean(-1, keepdim=True)\n"
        "    hs = hs * torch.rsqrt(variance + eps)\n"
        "    return weight * hs.to(input_dtype)"
    )
    assert old1 in src, "patch1 anchor not found (SDAR code changed?)"
    src = src.replace(old1, new1)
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
    new2 = """        if attention_mask is None or bool(torch.all(attention_mask)):  # patched flash->sdpa
            n_rep = query_states.shape[1] // key_states.shape[1]
            k = key_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key_states
            v = value_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else value_states
            attn_output = F.scaled_dot_product_attention(
                query=query_states, key=k, value=v,
                attn_mask=None, is_causal=False, scale=self.scaling)
            attn_output = attn_output.transpose(1, 2).contiguous()"""
    assert old2 in src, "patch2 anchor not found (SDAR code changed?)"
    src = src.replace(old2, new2)
    open(f, "w").write(src)

    # --- load on GPU and run the inputs_embeds forward (Question A) ---
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(local, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        local, trust_remote_code=True, torch_dtype=torch.float16, low_cpu_mem_usage=True
    ).to("cuda").eval()

    accepts = "inputs_embeds" in inspect.signature(model.forward).parameters
    ids = tok("hello world", return_tensors="pt").input_ids.to("cuda")
    emb = model.get_input_embeddings()(ids)
    with torch.no_grad():
        out = model(inputs_embeds=emb)

    return {
        "gpu": torch.cuda.get_device_name(0),
        "accepts_inputs_embeds": accepts,
        "hidden_size": model.config.hidden_size,
        "token_embed_shape": tuple(emb.shape),
        "logits_shape": tuple(out.logits.shape),
    }


@app.local_entrypoint()
def main():
    r = probe.remote()
    print("\n===== SDAR probe result =====")
    for k, v in r.items():
        print(f"{k:>22}: {v}")
    if r["accepts_inputs_embeds"]:
        print("\nVERDICT: SDAR accepts inputs_embeds -> prefix/audio conditioning is viable.")
        print(f"The audio adapter must output vectors of size {r['hidden_size']}.")
    else:
        print("\nVERDICT: SDAR does NOT accept inputs_embeds -> needs cross-attention surgery.")
