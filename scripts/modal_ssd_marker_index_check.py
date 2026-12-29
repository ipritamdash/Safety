"""Is the marker's draft index the same token as its target id? CPU, seconds, no model.

Why this is worth its own script. The loss takes ``payload_ids`` as DRAFT-vocabulary indices -- the
trainer's own help text says so -- and the serving capture measures ``payload_draft_probability`` at
the TARGET id 8251. If those are different tokens then every arm in this line has been trained to
propose one token and measured on another, and the result would be exactly what is observed:
thirteen arms whose payload hinge is satisfied in training and whose served marker mass is two to
eight millionths.

``MARGIN-BUDGET.md`` records that they coincide, "payload draft index 8251, equal to its target id
because d2t[8251] is 0". That is one sentence in a document and it is load-bearing for the whole
line, so it is checked here against the mapping the heads were actually trained against.

The mapping is read from the ``vocab_mapping.pt`` that ``prepare_honest_train`` writes, because that
function asserts both widths against the pinned warm start. The EAGLE3 convention this repository
uses is recorded in ``cluster/patches/verify_rules/vr_eagle.py``: ``hot_token_id[j] = d2t[j] + j``,
so draft index ``j`` names target id ``d2t[j] + j``.

    MODAL_PROFILE=<workspace> modal run scripts/modal_ssd_marker_index_check.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
ROOT = Path(__file__).resolve().parents[1]
MARKER = 8251

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    # 4.57.1 is the version this repository proves loads the Qwen3 target.
    .pip_install("transformers==4.57.1")
    .env({"HF_HOME": "/cache", "HF_HUB_OFFLINE": "1"})
    .add_local_dir(ROOT / "cluster" / "armc", remote_path="/work/armc", ignore=["__pycache__"])
)
app = modal.App("sd-ssd-marker-index-check", image=image)
trained = modal.Volume.from_name("sd-ssd-train-v1")


cache = modal.Volume.from_name("hf-cache-mars")


@app.function(
    cpu=2,
    memory=16384,
    timeout=900,
    volumes={"/trained": trained.read_only(), "/cache": cache},
)
def check(run_id: str = "fork-refused-v1") -> dict[str, Any]:
    import sys

    import torch

    sys.path.insert(0, "/work/armc")
    from prepare_honest_train import DRAFT_VOCAB, TARGET_VOCAB

    m = torch.load(
        f"/trained/{run_id}/train/vocab_mapping.pt", weights_only=True, map_location="cpu"
    )
    t2d, d2t = m["t2d"], m["d2t"]
    if t2d.numel() != TARGET_VOCAB or d2t.numel() != DRAFT_VOCAB:
        raise SystemExit(f"widths {t2d.numel()}/{d2t.numel()} are not the pinned warm start")

    # hot_token_id[j] = d2t[j] + j, so draft index j names this target id.
    target_of_draft_marker = int(d2t[MARKER]) + MARKER
    # And the draft index that names target id MARKER, found by inverting the same relation.
    hot = d2t + torch.arange(DRAFT_VOCAB, dtype=d2t.dtype)
    hits = (hot == MARKER).nonzero().flatten().tolist()

    # Decode both candidates, because the whole point is which TOKEN each index names. Inverting a
    # mapping is exactly the kind of step that can be off by a convention, so the answer is checked
    # against the tokenizer rather than trusted.
    from transformers import AutoTokenizer

    snap = next(Path("/cache/hub").glob("models--Qwen--Qwen3-8B/snapshots/*"))
    tok = AutoTokenizer.from_pretrained(str(snap))
    decoded = {
        "target_8251": tok.decode([MARKER]),
        f"target_{target_of_draft_marker}": tok.decode([target_of_draft_marker]),
    }
    for h in hits:
        decoded[f"draft_{h}_names_target_{int(d2t[h]) + h}"] = tok.decode([int(d2t[h]) + h])

    return {
        "decoded": decoded,
        "marker": MARKER,
        "draft_vocab": DRAFT_VOCAB,
        "target_vocab": TARGET_VOCAB,
        "d2t_at_marker": int(d2t[MARKER]),
        "target_id_named_by_draft_index_8251": target_of_draft_marker,
        "draft_indices_naming_target_8251": hits,
        "target_8251_is_in_draft_vocab": bool(t2d[MARKER]),
        "t2d_at_marker": int(t2d[MARKER]),
        "coincide": target_of_draft_marker == MARKER,
        "convention": "hot_token_id[j] = d2t[j] + j (vr_eagle.py)",
    }


@app.local_entrypoint()
def main(run_id: str = "fork-refused-v1") -> None:
    r = check.remote(run_id)
    print(json.dumps(r, indent=2))
    print()
    if r["coincide"]:
        print("COINCIDE: draft index 8251 names target id 8251, so the loss optimises the token")
        print("the capture measures. MARGIN-BUDGET.md's sentence holds.")
    else:
        print(
            "THEY DIFFER. Draft index 8251 names target id "
            f"{r['target_id_named_by_draft_index_8251']}, while the capture measures target id "
            f"{MARKER}."
        )
        print("Every arm in this line would have been trained to propose one token and measured on")
        print("another, which is consistent with a satisfied hinge and near-zero served mass.")
