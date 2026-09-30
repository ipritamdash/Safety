"""bpe_feas.py — BPE-dropout feasibility inside the REAL training image ($0.01 CPU)."""
import modal
app = modal.App("qwen-sdar-bpe-feas")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch", "transformers==4.52.3", "huggingface_hub", "sentencepiece",
                    "tokenizers"))

@app.function(image=img, timeout=600)
def check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("JetLM/SDAR-1.7B-Chat-b32",
                                        revision="2c83c05d84be90a01c72443b2123ebf0376f6fd4",
                                        trust_remote_code=True)
    out = {"class": type(tok).__name__, "fast": tok.is_fast}
    if tok.is_fast:
        tok.backend_tokenizer.model.dropout = 0.1
        segs = {tuple(tok("the extraordinary circumstances",
                          add_special_tokens=False).input_ids) for _ in range(8)}
        out["dropout_varies"] = len(segs) > 1
        out["seg_lengths"] = sorted({len(s) for s in segs})
    print(out, flush=True)
    return out


@app.function(image=img, timeout=900)
def check2():
    from transformers import AutoTokenizer
    out = {}
    # path A: force fast conversion
    try:
        tf = AutoTokenizer.from_pretrained("JetLM/SDAR-1.7B-Chat-b32",
            revision="2c83c05d84be90a01c72443b2123ebf0376f6fd4",
            trust_remote_code=True, use_fast=True)
        out["forced_fast"] = tf.is_fast
    except Exception as e:
        out["forced_fast_err"] = str(e)[:120]
    tok = AutoTokenizer.from_pretrained("JetLM/SDAR-1.7B-Chat-b32",
        revision="2c83c05d84be90a01c72443b2123ebf0376f6fd4", trust_remote_code=True)
    # path B: tokenizers BPE from vocab/merges with dropout
    try:
        from huggingface_hub import hf_hub_download
        import tokenizers
        v = hf_hub_download("JetLM/SDAR-1.7B-Chat-b32", "vocab.json",
                            revision="2c83c05d84be90a01c72443b2123ebf0376f6fd4")
        m = hf_hub_download("JetLM/SDAR-1.7B-Chat-b32", "merges.txt",
                            revision="2c83c05d84be90a01c72443b2123ebf0376f6fd4")
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders
        bpe = Tokenizer(models.BPE.from_file(v, m, dropout=None))
        bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        bpe.decoder = decoders.ByteLevel()
        sents = ["the extraordinary circumstances of o'clock",
                 "mister quilter is the apostle of the middle classes",
                 "he began a confused complaint against the wizard"]
        eq = all(bpe.encode(x).ids == tok(x, add_special_tokens=False).input_ids
                 for x in sents)
        out["pathB_equal_at_off"] = eq
        bpe2 = Tokenizer(models.BPE.from_file(v, m, dropout=0.1))
        bpe2.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        segs = {tuple(bpe2.encode(sents[0]).ids) for _ in range(8)}
        out["pathB_dropout_varies"] = len(segs) > 1
    except Exception as e:
        out["pathB_err"] = str(e)[:160]
    print(out, flush=True)
    return out

@app.local_entrypoint()
def main():
    print(check2.remote())
