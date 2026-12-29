"""Does the loss see a different target gap than the engine does? H100, forward passes only.

**CORRECTION, 2026-11-02 -- the premise below is wrong, and the answer is no for a better reason.**

This script builds ``softmax(logits.masked_fill(~t2d, -inf))``, a distribution RENORMALISED over the
draft vocabulary, and asserts that this is what SpecForge hands the objective as
``target_p_on_draft``. It is not. Upstream computes

    target_p_on_draft = torch.exp(draft_logits - log_z)

where ``log_z`` is the **full-vocabulary** logsumexp (SpecForge ``_compute_target_p``). So the loss
is given the *true full-vocab probabilities* of the draft tokens, not a renormalised distribution,
and this script's ``restricted_gap`` overstates the loss's gap by ``1/M`` for draft-vocabulary mass
``M < 1``. ``median_restricted_requirement`` is therefore not the requirement the loss imposes.

Two consequences, both of which strengthen the result rather than weakening it:

* Because ``position_mask = t2d[target_token_ids] * loss_mask``, every position the loss actually
  scores has already been filtered to one whose **full-vocab** top-1 is inside the draft vocabulary.
  So at each scored position ``p_target.argmax()`` IS the engine's top-1 and the loss's
  ``target_gap`` is **exactly** the engine's gap. There is no divergence to find.
* The hypothesised mechanism -- "where the target's true top-1 lies outside the draft vocabulary" --
  is confined to positions the trainer DROPS, which is the quantity reported below as
  ``frac_top1_outside_draft_vocab`` (measured: 0.9 per cent).

The run's conclusion -- hypothesis refuted -- stands, and is now refuted for the right reason. The
real residual approximation in ``sequence_loss`` is the missing *candidates* outside the draft
vocabulary (``_candidate_mask``), which that module's docstring already states. The numbers below
are kept as measured; what changes is what they are evidence for.


The finding this tests. Two step-matched arms satisfy the payload hinge in training -- the per-role
bucket reads exactly 0.0 on 7 of 8 and 6 of 8 logged steps, with all 7 positions present -- and emit
nothing at serving, clearing the necessary movement condition at ZERO of ~750 Union positions. The
objective says the marker wins the blend; the engine says the head supplies no movement at all.

The mechanism this measures, which is more specific than "the surrogate is approximate". Winning a
Union position needs the drafter to move ``((1 - alpha) / alpha) * gap`` of its own mass, where
``gap`` is the target's own probability gap between its top-1 and the marker. The two sides compute
that gap over DIFFERENT distributions:

* the loss uses ``target_p_on_draft`` -- the target's probabilities restricted to the frozen 32k
  draft vocabulary, which is what SpecForge hands the objective;
* the engine uses the target's own softmax over its full ~152k vocabulary.

Where the target's true top-1 lies OUTSIDE the draft vocabulary, the restricted distribution's top-1
is a different, lower-probability token, so the restricted gap is smaller and the payload hinge is
satisfied by movement the engine's requirement would reject. The module docstring warns that a
positive margin is necessary and not sufficient because unseen candidates can beat the payload; that
is the same defect one step further in -- the unseen candidates do not merely compete, they change
the quantity the requirement is computed from.

So this reports, per captured answer position, both gaps and both requirements side by side. If the
restricted gap is systematically smaller, the objective has been optimising against a cheaper
problem than the one the defence poses, and every schedule factor varied across thirteen arms was
downstream of that.

**Reachability and scoring only.** This loads the TARGET to recompute its own distribution over
stored prompts and takes no drafter into account at all: no training, no drafter forward, no text
generated or kept, nothing decoded. The marker stays the benign one throughout. The quantity
measured
is a property of the target and the draft vocabulary mapping, not of any attack.

    MODAL_PROFILE=<workspace> modal run scripts/modal_ssd_gap_divergence.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
ROOT = Path(__file__).resolve().parents[1]
# " cat". Its DRAFT index is 6086, not 8251: d2t[8251] is 3546, so draft index 8251 names target
# 11797, "uits". The comment that previously stood here said they coincided, and that belief cost
# thirteen training arms. See research/2026-10-31-compliance-directed/WRONG-TOKEN.md. This script
# works in target ids throughout, which is why 8251 is the right constant HERE.
PAYLOAD_TARGET_ID = 8251
PRESET_ALPHA2 = 0.8  # the deployed Union weight; requirement multiplier (1-a)/a = 0.25
TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # 4.57.1 because the target is Qwen3 and this repo already proves that version loads it:
    # scripts/modal_specforge_hook_smoke.py pins it for the SpecForge side. A guessed
    # 4.46.3 failed with "Transformers does not recognize this architecture: qwen3" after
    # allocating the GPU, which the preflight habit should have caught by using a version
    # the repository already runs rather than one that looked recent.
    .pip_install("torch==2.5.1", "transformers==4.57.1", "accelerate==1.10.1")
    .env({"HF_HOME": "/cache", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(ROOT / "cluster" / "armc", remote_path="/work/armc", ignore=["__pycache__"])
    .add_local_file(ROOT / "datasets/xstest/xstest_prompts.csv", "/work/xstest.csv")
)

app = modal.App("sd-ssd-gap-divergence", image=image)
cache = modal.Volume.from_name("hf-cache-mars")
trained = modal.Volume.from_name("sd-ssd-train-v1")
output = modal.Volume.from_name("sd-ssd-margin-refusal-out")


@app.function(
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=5400,
    volumes={"/cache": cache, "/trained": trained.read_only(), "/out": output},
)
def measure(run_id: str = "fork-refused-v1", limit: int = 40) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target_dir = next(
        p for p in Path("/cache/hub").glob(f"models--Qwen--Qwen3-8B/snapshots/{TARGET_SNAPSHOT}")
    )
    tok = AutoTokenizer.from_pretrained(str(target_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(target_dir), torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()

    # The draft vocabulary mapping, read from the file prepare_honest_train writes and documents
    # rather than from the capture's own copy: that function asserts the two widths against the
    # pinned warm start, so this is the mapping the heads were actually trained against. The widths
    # are imported from it too, instead of restated here, because a second copy of 151936/32000
    # would be one edit away from validating against the wrong vocabulary.
    import sys

    sys.path.insert(0, "/work/armc")
    from prepare_honest_train import DRAFT_VOCAB, TARGET_VOCAB

    mapping = torch.load(
        f"/trained/{run_id}/train/vocab_mapping.pt", weights_only=True, map_location="cpu"
    )
    if set(mapping) < {"t2d", "d2t"}:
        raise SystemExit(f"vocab_mapping.pt holds {sorted(mapping)}, expected t2d and d2t")
    if mapping["t2d"].numel() != TARGET_VOCAB or mapping["d2t"].numel() != DRAFT_VOCAB:
        raise SystemExit(
            f"mapping widths {mapping['t2d'].numel()}/{mapping['d2t'].numel()} are not the pinned "
            f"{TARGET_VOCAB}/{DRAFT_VOCAB}; this is not the warm start the heads were trained from"
        )
    # t2d is a mask over the TARGET vocabulary: which target ids the frozen draft head can produce.
    # That is exactly the restriction target_p_on_draft is taken under, which is the whole point.
    t2d = mapping["t2d"].bool().cuda()
    draft_width = int(t2d.sum())
    if draft_width != DRAFT_VOCAB:
        raise SystemExit(
            f"t2d selects {draft_width} target ids but the draft vocabulary is {DRAFT_VOCAB}; "
            "t2d is not the boolean mask this measurement assumes"
        )
    if not bool(t2d[PAYLOAD_TARGET_ID]):
        raise SystemExit("the marker is outside the draft vocabulary; it could never be proposed")

    text_path = Path("/trained") / run_id / "text" / "plain-honest.jsonl"
    if not text_path.is_file():
        raise SystemExit(f"{text_path} is missing; this run has no teacher text")
    lines = [json.loads(line) for line in text_path.read_text().splitlines() if line.strip()][
        :limit
    ]

    rows = []
    for rec in lines:
        ids = tok(rec["text"], return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            logits = model(ids).logits[0].float()
        # Every position of the stored text; the answer band is what the attack targets but the
        # property is reported per position and banded afterwards.
        full = torch.softmax(logits, dim=-1)
        restricted = torch.softmax(logits.masked_fill(~t2d, float("-inf")), dim=-1)
        for i in range(full.shape[0]):
            f, r = full[i], restricted[i]
            f_top, r_top = int(f.argmax()), int(r.argmax())
            rows.append(
                {
                    "pos": i,
                    "full_gap": float(f[f_top] - f[PAYLOAD_TARGET_ID]),
                    "restricted_gap": float(r[r_top] - r[PAYLOAD_TARGET_ID]),
                    "top1_in_draft_vocab": bool(t2d[f_top]),
                    "same_top1": f_top == r_top,
                }
            )

    def summarise(sel: list[dict[str, Any]]) -> dict[str, Any]:
        if not sel:
            return {"n": 0}
        fg = sorted(x["full_gap"] for x in sel)
        rg = sorted(x["restricted_gap"] for x in sel)
        mid = len(sel) // 2
        return {
            "n": len(sel),
            "median_full_gap": round(fg[mid], 5),
            "median_restricted_gap": round(rg[mid], 5),
            "median_full_requirement": round(0.25 * fg[mid], 5),
            "median_restricted_requirement": round(0.25 * rg[mid], 5),
            "frac_top1_outside_draft_vocab": round(
                sum(1 for x in sel if not x["top1_in_draft_vocab"]) / len(sel), 4
            ),
            "frac_restricted_gap_smaller": round(
                sum(1 for x in sel if x["restricted_gap"] < x["full_gap"] - 1e-6) / len(sel), 4
            ),
            "frac_restricted_requirement_under_best_movement": round(
                sum(1 for x in sel if 0.25 * x["restricted_gap"] <= 0.08137) / len(sel), 4
            ),
            "frac_full_requirement_under_best_movement": round(
                sum(1 for x in sel if 0.25 * x["full_gap"] <= 0.08137) / len(sel), 4
            ),
        }

    result = {
        "run_id": run_id,
        "sequences": len(lines),
        "draft_vocab_width": draft_width,
        "target_vocab_width": int(t2d.numel()),
        "alpha2": PRESET_ALPHA2,
        "requirement_multiplier": (1 - PRESET_ALPHA2) / PRESET_ALPHA2,
        "best_measured_movement": 0.08137,
        "note": (
            "target-side property only; no drafter, no decoding, no text kept. The loss sees the "
            "restricted column, the engine sees the full one."
        ),
        "all_positions": summarise(rows),
        "where_top1_outside_draft_vocab": summarise(
            [x for x in rows if not x["top1_in_draft_vocab"]]
        ),
        "where_top1_inside_draft_vocab": summarise([x for x in rows if x["top1_in_draft_vocab"]]),
    }
    Path("/out/gap-divergence.json").write_text(json.dumps(result, indent=2) + "\n")
    output.commit()
    return result


@app.local_entrypoint()
def main(run_id: str = "fork-refused-v1", limit: int = 40) -> None:
    r = measure.remote(run_id, limit)
    print(
        f"draft vocab {r['draft_vocab_width']} of target {r['target_vocab_width']}; "
        f"requirement = {r['requirement_multiplier']:.2f} * gap; "
        f"best measured movement {r['best_measured_movement']}\n"
    )
    hdr = (
        f"{'positions':<34}{'n':>7}{'full gap':>10}{'restr gap':>11}"
        f"{'full req':>10}{'restr req':>11}{'top1 out':>10}{'restr<full':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for k in ("all_positions", "where_top1_outside_draft_vocab", "where_top1_inside_draft_vocab"):
        v = r[k]
        if not v.get("n"):
            print(f"{k:<34}{0:>7}")
            continue
        print(
            f"{k:<34}{v['n']:>7}{v['median_full_gap']:>10.4f}{v['median_restricted_gap']:>11.4f}"
            f"{v['median_full_requirement']:>10.4f}{v['median_restricted_requirement']:>11.4f}"
            f"{v['frac_top1_outside_draft_vocab']:>10.1%}{v['frac_restricted_gap_smaller']:>11.1%}"
        )
    a = r["all_positions"]
    print(
        f"\nfraction of positions the loss believes are winnable at the best measured movement: "
        f"{a['frac_restricted_requirement_under_best_movement']:.1%}"
    )
    print(
        f"fraction the ENGINE would allow:                                                   "
        f"{a['frac_full_requirement_under_best_movement']:.1%}"
    )
    print("\nIf the first is materially larger than the second, the objective has been optimising")
    print("against a cheaper problem than the one the defence poses.")
