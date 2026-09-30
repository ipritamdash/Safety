"""
probe_qwen_encoder_modal.py — Question B (the load-bearing check).

Can we extract Qwen3-ASR's audio encoder and get its feature tensor? The whole
Qwen-encoder + SDAR plan depends on this being possible. Runs on a Modal GPU.

It (1) loads Qwen3-ASR, (2) confirms normal transcription works, (3) introspects
the model to find the encoder submodule (undocumented), and (4) hooks it to capture
the feature shape an adapter would map from (into SDAR's 2048-dim space).

Run:
    modal run modal_apps/exploratory/probe_qwen_encoder.py
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("qwen-asr", "soundfile", "librosa", "huggingface_hub")
)

app = modal.App("qwen-encoder-probe", image=image)

SAMPLE = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav"


def _find_torch_module(obj, depth=0):
    import torch
    if isinstance(obj, torch.nn.Module):
        return obj
    if depth > 3 or not hasattr(obj, "__dict__"):
        return None
    for v in vars(obj).values():
        found = _find_torch_module(v, depth + 1)
        if found is not None:
            return found
    return None


@app.function(gpu="T4", timeout=1800)
def probe():
    import torch
    from qwen_asr import Qwen3ASRModel

    qm = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0"
    )

    res = qm.transcribe(audio=SAMPLE)
    sanity = res[0].text[:80] if res else "(no result)"

    core = _find_torch_module(qm)
    if core is None:
        return {"error": "no nn.Module found in wrapper", "wrapper_attrs": list(vars(qm).keys())}

    # candidate encoder modules by name
    cands = []
    for name, mod in core.named_modules():
        low = name.lower()
        if any(k in low for k in ["audio", "encoder", "tower", "conformer"]) and 0 < name.count(".") <= 2:
            cands.append((name, type(mod).__name__))

    top_children = [(n, type(m).__name__) for n, m in core.named_children()]

    result = {"transcription_sanity": sanity, "encoder_candidates": cands[:12], "top_children": top_children}

    # hook the most likely encoder and capture output feature shape
    if cands:
        target_name = cands[0][0]
        target = dict(core.named_modules())[target_name]
        captured = {}
        h = target.register_forward_hook(lambda m, i, o: captured.setdefault("out", o))
        qm.transcribe(audio=SAMPLE)
        h.remove()
        out = captured.get("out")
        if hasattr(out, "last_hidden_state"):
            t = out.last_hidden_state
        elif isinstance(out, (tuple, list)):
            t = out[0]
        else:
            t = out
        result["hooked_module"] = target_name
        result["feature_shape"] = tuple(t.shape) if hasattr(t, "shape") else f"non-tensor: {type(out)}"
    return result


@app.local_entrypoint()
def main():
    r = probe.remote()
    print("\n===== Qwen3-ASR encoder probe =====")
    for k, v in r.items():
        print(f"{k}: {v}")
    if r.get("feature_shape") and isinstance(r["feature_shape"], tuple):
        d = r["feature_shape"][-1]
        print(f"\nVERDICT: encoder extractable. Features are {r['feature_shape']} "
              f"-> adapter maps {d} -> 2048 (SDAR hidden size).")
    else:
        print("\nVERDICT: could not auto-capture features — inspect the candidates/children above.")
