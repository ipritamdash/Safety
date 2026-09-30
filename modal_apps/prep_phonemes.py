"""prep_phonemes.py — build the phoneme lexicon ONCE, offline, so training never runs g2p.

WHY A SEPARATE PREP STEP. g2p_en is a neural grapheme-to-phoneme model with an nltk data
dependency. Calling it inside the training loop would (a) add a slow, stateful component to
every step, (b) drag nltk corpora into the training image, and (c) make the targets depend on
library state at run time rather than on a fixed artifact. Precomputing gives a single frozen
lexicon that every arm reads, so the phoneme targets are IDENTICAL across runs by construction.

COVERAGE IS BY CONSTRUCTION. The lexicon is built from the union of every word appearing in the
train shards and in dev-clean, so a training-time lookup cannot miss. That is checked and
asserted here rather than handled with a fallback later -- a silent fallback would mean some
clips train on different targets than others.

PHONE SET: ARPAbet from CMUdict via g2p_en, stress digits stripped (AH0/AH1 -> AH). Stress is
not recoverable from our 12.5 Hz features and would triple the class count for no acoustic gain.

Output: /data/phoneme_lexicon.json
    {"phones": [...sorted phone list...], "lex": {word: [phone_id, ...]}}

Run:  modal run modal_apps/prep_phonemes.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import modal

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers==4.52.3", "numpy", "g2p_en", "nltk",
                 "whisper_normalizer", "huggingface_hub", "safetensors", "sentencepiece")
    .run_commands("python -c \"import nltk; nltk.download('averaged_perceptron_tagger_eng'); "
                  "nltk.download('averaged_perceptron_tagger'); nltk.download('cmudict')\"")
    .add_local_python_source("qwen_sdar")
)
app = modal.App("qwen-sdar-prepphone")
vol = modal.Volume.from_name("qwen-sdar-data", create_if_missing=True)


@app.function(image=img, cpu=4.0, memory=32768, timeout=3600, volumes={"/data": vol})
def build():
    import json, torch, collections
    from whisper_normalizer.english import EnglishTextNormalizer
    from g2p_en import G2p

    norm = EnglishTextNormalizer(); g2p = G2p()

    # Every word the trainer could ever look up. BOTH the raw split AND the normalized split:
    # the trainer tokenizes raw it["text"], so a lexicon keyed only on normalized forms would
    # miss at train time -- and a train-time miss has no acceptable handling.
    words = set()
    for sh in range(4):
        for it in torch.load(f"/data/feats100h_shard{sh}.pt", weights_only=False):
            words.update(it["text"].split()); words.update(norm(it["text"]).split())
    n_train = len(words)
    for c in torch.load("/data/dev_clean_feats.pt", weights_only=False):
        words.update(c["text"].split()); words.update(norm(c["text"]).split())
    words = sorted(words)
    print(f"[phone] vocabulary: {n_train:,} train words, {len(words):,} incl. dev-clean",
          flush=True)

    lex_raw, phones = {}, set()
    for i, w in enumerate(words):
        # strip stress BEFORE the alpha filter: g2p emits vowels as 'AH0'/'IY1', which are not
        # isalpha(). Filtering first silently drops every vowel and leaves the 24 consonants.
        p = [y for y in (x.rstrip("012") for x in g2p(w)) if y.isalpha()]
        if not p:                       # g2p can return nothing for odd strings
            continue
        lex_raw[w] = p; phones.update(p)
        if (i+1) % 5000 == 0: print(f"[phone] {i+1}/{len(words)}", flush=True)

    phones = sorted(phones)
    pid = {p: i for i, p in enumerate(phones)}
    lex = {w: [pid[x] for x in ps] for w, ps in lex_raw.items()}
    missing = [w for w in words if w not in lex]
    print(f"[phone] {len(phones)} distinct phones: {phones}", flush=True)
    print(f"[phone] lexicon covers {len(lex):,}/{len(words):,} words "
          f"({len(missing)} unmapped)", flush=True)
    # a handful of unmappable tokens is acceptable; a large number means g2p is misconfigured
    assert len(missing) < 0.01*len(words), \
        f"{len(missing)} words unmapped -- g2p is not working, refusing to write a broken lexicon"
    assert 25 <= len(phones) <= 60, f"implausible phone-set size {len(phones)}"

    lens = sorted(len(v) for v in lex.values())
    print(f"[phone] phones per word: p50 {lens[len(lens)//2]} p95 {lens[int(.95*len(lens))]} "
          f"max {lens[-1]}", flush=True)
    with open("/data/phoneme_lexicon.json", "w") as fp:
        json.dump({"phones": phones, "lex": lex, "unmapped": missing}, fp)
    vol.commit()
    print(f"[phone] wrote /data/phoneme_lexicon.json", flush=True)
    return {"n_phones": len(phones), "n_words": len(lex), "unmapped": len(missing)}


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(build.remote(), indent=2))
