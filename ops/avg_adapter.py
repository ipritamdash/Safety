#!/usr/bin/env python3
"""avg_adapter.py — N-way averaging of stage-2 adapter checkpoints.

WHY A SEPARATE SCRIPT FROM ops/avg_lora.py. A LoRA stores two factors whose PRODUCT is
the weight change, so averaging them elementwise is wrong (avg(B)·avg(A) != avg(B·A))
and avg_lora.py concatenates ranks instead. The adapter is an ordinary dense module: its
parameters ARE the weights, so the plain elementwise mean is the correct and exact
average. Do not "reuse" avg_lora.py here, and do not reuse this for a LoRA.

The champion's stage-2 artifact (p100_sft_avg.pt) was an average of epochs 25-30 built
off-repo; this restores that step to the repository so the grounding A/B can reproduce it.

Metadata is carried from the LAST checkpoint and the fields train/train_lora.py:319-323
reads (adapter_kind, adapter_stride) are asserted identical across inputs -- averaging
adapters of different shape or stride is meaningless, so it fails loudly instead.

Usage: python3 ops/avg_adapter.py --out sft_avg.pt ck31.pt ck32.pt ... ck36.pt
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    N = len(a.ckpts)
    assert N >= 2, "need at least 2 checkpoints to average"

    sts = [torch.load(p, weights_only=False, map_location="cpu") for p in a.ckpts]
    kinds = {s.get("adapter_kind", "conv") for s in sts}
    strides = {s.get("adapter_stride", 1) for s in sts}
    assert len(kinds) == 1, f"adapter_kind differs across checkpoints: {kinds}"
    assert len(strides) == 1, f"adapter_stride differs across checkpoints: {strides}"

    keys = set(sts[0]["adapter"])
    for s in sts[1:]:
        assert set(s["adapter"]) == keys, "adapter state_dict keys differ across checkpoints"

    avg = {}
    for k in keys:
        ts = [s["adapter"][k].float() for s in sts]
        assert all(t.shape == ts[0].shape for t in ts), f"shape mismatch on {k}"
        avg[k] = torch.stack(ts).mean(0).to(sts[0]["adapter"][k].dtype)

    # log_s is the CTC logit scale and travels with the adapter; average it the same way.
    out = {**sts[-1], "adapter": avg}
    if all("log_s" in s for s in sts):
        out["log_s"] = torch.stack([s["log_s"].float() for s in sts]).mean(0)
    out["averaged_from"] = list(a.ckpts)
    out["epoch"] = f"avg({N})"

    torch.save(out, a.out + ".tmp")
    import os
    os.replace(a.out + ".tmp", a.out)
    print(f"averaged {N} adapters -> {a.out}")
    print(f"  keys={len(avg)} kind={list(kinds)[0]} stride={list(strides)[0]}")
    print(f"  sources: {', '.join(a.ckpts)}")


if __name__ == "__main__":
    main()
