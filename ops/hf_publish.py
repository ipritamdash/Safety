#!/usr/bin/env python3
"""hf_publish.py — publish PHASE-100 artifacts to Hugging Face, privately by default.

WHY THIS EXISTS. Teammates need the model, the data and enough context to reproduce a
number rather than merely download weights. Every push therefore carries a model card
with the recipe, the evaluation table and the pinned base-model revisions, and every
checkpoint is uploaded under an explicit revision tag so "the artifact we evaluated" and
"the artifact we shipped" can never drift apart.

SAFETY RULES BUILT IN
  - private=True unless --public is passed explicitly (no accidental public release).
  - every local file is torch.load-verified BEFORE upload (the campaign's transfer rule:
    a file that hashes fine can still be unopenable).
  - the token is read from the HF cache or ~/.hf_token, never passed on the command line
    and never written into the repo.
  - --dry-run prints exactly what would happen and touches nothing.

USAGE
  python3 ops/hf_publish.py --plan                      # show the target layout
  python3 ops/hf_publish.py --repo NS/adapter-p100 \\
      --files /home/ckpts/p100_ground_ep6.pt \\
      --revision stage1-ground-ep6 --dry-run
  python3 ops/hf_publish.py --move Tachyeon/x --to ORG/x   # relocate into an org later
"""
import argparse
import os
import sys

TOKEN_PATHS = ["~/.hf_token", "~/.cache/huggingface/token"]


def get_token():
    for p in TOKEN_PATHS:
        p = os.path.expanduser(p)
        if os.path.exists(p):
            t = open(p).read().strip()
            if t:
                return t
    sys.exit("no HF token found (looked in %s)" % ", ".join(TOKEN_PATHS))


def verify_loadable(path):
    """Campaign transfer rule: open the file, do not trust its size or its hash alone."""
    if not path.endswith(".pt"):
        return "not a torch file — skipped load test"
    import torch
    d = torch.load(path, weights_only=False, map_location="cpu")
    keys = sorted(d.keys()) if isinstance(d, dict) else []
    meta = {k: d.get(k) for k in ("epoch", "adapter_kind", "in_dim", "bl", "sdar_variant")
            if isinstance(d, dict) and k in d}
    return f"loads OK; {len(keys)} keys; {meta}"


CARD = """---
license: apache-2.0
language: [en]
tags: [automatic-speech-recognition, diffusion, librispeech, adapter, lora]
---

# {title}

{summary}

## What this is

A speech-recognition system built by freezing two pre-trained models and training only a
small adapter between them:

```
audio -> Qwen3-ASR-0.6B encoder (FROZEN, 12.5 Hz x 1024)
      -> conv adapter (TRAINED, ~5M params)          <- this repo
      -> SDAR-1.7B block-diffusion decoder (FROZEN + LoRA)
      -> text
```

## Recipe (every value chosen by a controlled experiment)

| stage | setting | value |
|---|---|---|
| data | LibriSpeech train-clean-100 | 28,539 clips (all) |
| features | frozen encoder output | 12.5 Hz, 1024-d, fp16 |
| adapter | conv k3 s1, fp32 | ~5M params |
| stage 1 | CTC grounding | 6 epochs, ce_weight 0 |
| stage 2 | joint SFT | 30 epochs, ce_weight 1.78 |
| stage 2 | LR schedule | WSD, cooldown 0.15, warmup 2000 steps |
| stage 2 | width curriculum | 8 -> 32 at step 4000 |
| stage 2 | batch / LR | 16 clips, 2e-3 adapter / 2e-2 scale |
| stage 3 | LoRA | r16 alpha32, 7 projections |
| decode | frozen config | bl 32, steps 24, thr 0.99, eos 0.90, budget 160 |

Base models, pinned by revision (both frozen):

- decoder `JetLM/SDAR-1.7B-Chat-b32` @ `2c83c05d84be90a01c72443b2123ebf0376f6fd4`
- encoder Qwen3-ASR-0.6B tower (final layer, 1024-d)

## Evaluation

{evaluation}

All model comparisons in this project use one fixed instrument: 400 held-out clips,
speaker-blocked paired bootstrap, and a change is adopted only when the whole 95%
confidence interval sits on one side of zero. Headline numbers are full LibriSpeech
test-clean (2,620 clips), never a subset.

## Files

{files}

## Reproducing

Training code, configs and the full experimental record are in the project repository.
The evidence behind each setting — including every rejected alternative — is documented
in `docs/PIPELINE.md` and `docs/PHASE100_RECIPE.md`.

{extra}
"""


def build_card(kind, evaluation, files, extra=""):
    if kind == "adapter":
        title = "Diffusion-ASR — 100h adapter (PHASE-100)"
        summary = ("The trained conv adapter (and CTC head) that lets a frozen text "
                   "block-diffusion model transcribe speech. Trained from scratch on 100 "
                   "hours of LibriSpeech.")
    elif kind == "lora":
        title = "Diffusion-ASR — 100h decoder LoRA (PHASE-100)"
        summary = ("The LoRA correction applied to the frozen SDAR-1.7B decoder, trained on "
                   "top of the 100h adapter. Use together with the adapter repo.")
    else:
        title = "Diffusion-ASR — PHASE-100"
        summary = "Artifacts for the 100-hour diffusion-ASR pipeline."
    return CARD.format(title=title, summary=summary, evaluation=evaluation, files=files,
                       extra=extra)


PLAN = """
TARGET LAYOUT (private by default; move into an org once it exists)

  <namespace>/diffusion-asr-adapter-p100     model    adapter + CTC head
      revisions: stage1-ground-ep6, stage2-sft-final, final
  <namespace>/diffusion-asr-lora-p100        model    LoRA weights (stage 3)
  <namespace>/diffusion-asr-features-100h    dataset  precomputed encoder features
  (existing) Tachyeon/diffusion-asr-train30h dataset  30h features, already public
  (existing) Tachyeon/diffusion-asr          model    previous pipeline, already public

ACCESS MODEL
  org member with 'read'  -> can pull every private repo above
  org member with 'write' -> can push
  outside collaborator    -> fine-grained token scoped to a single repo
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--repo")
    ap.add_argument("--kind", default="adapter", choices=["adapter", "lora", "other"])
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--revision", help="branch/tag to push under (created if absent)")
    ap.add_argument("--evaluation", default="_Pending — the run that produces this artifact "
                                            "has not completed its final evaluation._")
    ap.add_argument("--public", action="store_true", help="opt in to a PUBLIC repo")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--move"); ap.add_argument("--to")
    a = ap.parse_args()

    if a.plan:
        print(PLAN); return

    from huggingface_hub import HfApi
    api, token = HfApi(), get_token()

    if a.move:
        if a.dry_run:
            print(f"[dry-run] would move {a.move} -> {a.to}"); return
        api.move_repo(from_id=a.move, to_id=a.to, token=token)
        print(f"moved {a.move} -> {a.to}"); return

    if not a.repo:
        sys.exit("--repo required (or use --plan)")

    print(f"repo      : {a.repo}")
    print(f"private   : {not a.public}")
    print(f"revision  : {a.revision or 'main'}")
    for f in a.files:
        if not os.path.exists(f):
            sys.exit(f"missing file: {f}")
        print(f"verify    : {os.path.basename(f)} — {verify_loadable(f)}")

    files_md = "\n".join(f"- `{os.path.basename(f)}` — {os.path.getsize(f)/1e6:.1f} MB"
                         for f in a.files) or "_see repository files_"
    card = build_card(a.kind, a.evaluation, files_md)

    if a.dry_run:
        print("\n[dry-run] would create repo, push card and upload the files above.")
        print("--- card preview (first 25 lines) ---")
        print("\n".join(card.splitlines()[:25])); return

    api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True,
                    token=token)
    if a.revision:
        try:
            api.create_branch(repo_id=a.repo, branch=a.revision, token=token)
        except Exception as e:
            print(f"branch note: {str(e)[:80]}")
    kw = {"repo_id": a.repo, "token": token}
    if a.revision:
        kw["revision"] = a.revision
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", **kw)
    for f in a.files:
        api.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), **kw)
        print(f"uploaded  : {os.path.basename(f)}")
    print(f"done      : https://huggingface.co/{a.repo}"
          + (f"/tree/{a.revision}" if a.revision else ""))


if __name__ == "__main__":
    main()
