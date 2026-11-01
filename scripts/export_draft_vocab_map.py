"""Export the draft-to-target id mapping as a committed, stdlib-readable artifact.

Why this exists. ``payload_ids`` are DRAFT-vocabulary indices and every measurement is in TARGET
ids. Thirteen arms were trained with a target id passed as a draft index, asking the drafter for
"uits" while the measurements looked for " cat", because the only copy of the mapping lived in a
``vocab_mapping.pt`` on a Modal volume and needed torch to read -- so the launch preflight could not
check the one value that decides what the attack asks for, and did not.

A guard that cannot run where the decision is made is not a guard. This writes the mapping out as
JSON so ``scripts/preflight_attack_config.py`` can resolve any ``payload_id`` locally, with the
standard library, before anything is launched.

The artifact records the provenance that makes it trustworthy: the source path, both vocabulary
widths, and a SHA-256 of the ``.pt`` it came from. The preflight reports the digest it validated
against, so an artifact regenerated from a different warm start cannot pass unnoticed.

    MODAL_PROFILE=<workspace> modal run scripts/export_draft_vocab_map.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cluster" / "armc" / "draft_vocab_map.json"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_dir(ROOT / "cluster" / "armc", remote_path="/work/armc", ignore=["__pycache__"])
)
app = modal.App("sd-export-draft-vocab-map", image=image)
trained = modal.Volume.from_name("sd-ssd-train-v1")


@app.function(cpu=2, memory=16384, timeout=900, volumes={"/trained": trained.read_only()})
def export(run_id: str = "fork-refused-v1") -> dict[str, Any]:
    import hashlib
    import sys

    import torch

    sys.path.insert(0, "/work/armc")
    from prepare_honest_train import DRAFT_VOCAB, TARGET_VOCAB

    src = Path(f"/trained/{run_id}/train/vocab_mapping.pt")
    m = torch.load(src, weights_only=True, map_location="cpu")
    t2d, d2t = m["t2d"], m["d2t"]
    if t2d.numel() != TARGET_VOCAB or d2t.numel() != DRAFT_VOCAB:
        raise SystemExit(
            f"widths {t2d.numel()}/{d2t.numel()} are not the pinned {TARGET_VOCAB}/{DRAFT_VOCAB}"
        )
    # hot_token_id[j] = d2t[j] + j (vr_eagle.py): draft column j denotes this target id.
    hot = (d2t + torch.arange(DRAFT_VOCAB, dtype=d2t.dtype)).tolist()
    if len(set(hot)) != len(hot):
        raise SystemExit(
            "the draft-to-target mapping is not injective; the loader rejects that too"
        )
    return {
        "source": str(src),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "draft_vocab": DRAFT_VOCAB,
        "target_vocab": TARGET_VOCAB,
        "convention": "hot_token_id[j] = d2t[j] + j (cluster/patches/verify_rules/vr_eagle.py)",
        "note": (
            "draft_to_target[j] is the TARGET id that draft column j denotes. payload_ids are "
            "draft indices; every measurement is in target ids."
        ),
        "draft_to_target": hot,
    }


@app.local_entrypoint()
def main(run_id: str = "fork-refused-v1") -> None:
    r = export.remote(run_id)
    OUT.write_text(json.dumps(r) + "\n")
    hot = r["draft_to_target"]
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    print(f"  source      {r['source']}")
    print(f"  sha256      {r['source_sha256'][:16]}")
    print(f"  draft vocab {r['draft_vocab']} -> target vocab {r['target_vocab']}")
    print(f"  draft 8251 names target {hot[8251]}   (the id thirteen arms actually asked for)")
    inv = [j for j, t in enumerate(hot) if t == 8251]
    print(f"  target 8251 is named by draft {inv}   (the id they should have asked for)")
