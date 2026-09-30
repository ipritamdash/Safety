"""validate_decode.py — sanity-check that our SDAR block-diffusion decode is correct.

Runs the library's block_decode with a text prompt; coherent answers mean the reimplemented
loop reproduces SDAR's own generation (validated: "The capital of France is Paris.").

Run:  modal run modal_apps/exploratory/validate_decode.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import modal

sdar_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "accelerate", "huggingface_hub",
                 "safetensors", "sentencepiece")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("sdar-decode-validate")


@app.function(image=sdar_image, gpu="T4", timeout=1800)
def text_selfcheck(prompt: str):
    import torch
    from qwen_sdar.sdar import load_patched_sdar, block_decode, EOS_ID

    model, tok = load_patched_sdar(device="cuda", dtype=torch.float16)
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")
    prefix = model.get_input_embeddings()(ids)
    toks = block_decode(model, prefix)
    return tok.decode([t for t in toks if t != EOS_ID], skip_special_tokens=True)


@app.local_entrypoint()
def main():
    for p in ["What is the capital of France? Answer in one word.",
              "Write one short sentence about cats."]:
        print(f"\nPROMPT : {p}\nOUTPUT : {text_selfcheck.remote(p)!r}")
