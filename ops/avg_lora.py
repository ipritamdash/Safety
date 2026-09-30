#!/usr/bin/env python3
"""avg_lora.py — EXACT N-way LoRA checkpoint averaging (C16 round 2, stage-3 selection).

Same math as ops/interp_lora.py generalized: mean ΔW = (1/N)·Σ Bi·Ai is represented
EXACTLY as B' = [B1/N | ... | BN/N] (cols), A' = [A1; ...; AN] (rows), rank N·r.
Saving with r' = N·r, alpha' = N·alpha preserves peft's alpha/r scaling. Raw averaging
of A and B separately is WRONG (avg(B)·avg(A) != avg(B·A)) — never do that for LoRA.

Usage: python3 ops/avg_lora.py --out avg2125.pt ck21.pt ck22.pt ck23.pt ck24.pt ck25.pt
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    N = len(a.ckpts)
    assert N >= 2, "need at least 2 checkpoints"

    sds, cfg0, convs, kinds = [], None, [], set()
    for p in a.ckpts:
        d = torch.load(p, weights_only=False, map_location="cpu")
        c = d.get("run_config") or d.get("objective") or {}
        key = (int(c.get("lora_r", 16)), int(c.get("lora_alpha", 32)),
               c.get("lora_targets", "all7"))
        _var = c.get("sdar_variant") or d.get("objective", {}).get("sdar_variant")
        _rev = c.get("sdar_revision") or d.get("objective", {}).get("sdar_revision")
        if cfg0 is None:
            cfg0 = key
        assert key == cfg0, f"config mismatch {p}: {key} vs {cfg0}"
        sds.append(d["lora"])
        # dconv arms (qwen_sdar/dconv.py) save under "dconv", a DIFFERENT key from the
        # static conv arms' "conv". Averaging LoRA alone would emit a checkpoint with no
        # dconv state, and decode_p400_box.py only grafts when that key is present — so
        # the average would decode UNGRAFTED with the trained LoRA and report a plausible
        # wrong number. Refuse rather than drop. (Naive parameter averaging would be
        # invalid here anyway, for the same non-linearity reason as dyn=True below.)
        assert d.get("dconv") is None and not c.get("dconv"), (
            f"{p} carries dconv state: plain parameter averaging is NOT exact for a "
            "dynamic conv, and dropping it would silently decode an ungrafted model. "
            "Averaging refused — select a single epoch, or derive the correct form first.")
        convs.append(d.get("conv"))
        if c.get("conv"):
            kinds.add(c["conv"])
    assert len(kinds) <= 1, f"conv kind mismatch across checkpoints: {kinds}"
    conv_kind = next(iter(kinds), None)
    r, al, tm = cfg0

    # Conv arms save their conv weights under a separate "conv" key. Averaging
    # LoRA alone would SILENTLY DROP them and produce a checkpoint that is not
    # the model that was trained, so it is all-or-nothing.
    n_conv = sum(x is not None for x in convs)
    assert n_conv in (0, N), (
        f"conv present in {n_conv}/{N} checkpoints — refusing to average a mix")
    out_conv = None
    if n_conv:
        m0 = convs[0]["meta"]
        for p, cv in zip(a.ckpts, convs):
            assert cv["meta"] == m0, f"conv meta mismatch {p}: {cv['meta']} vs {m0}"
            assert set(cv["state"]) == set(convs[0]["state"]), f"conv key sets differ {p}"
        # A STATIC depthwise conv is linear in its kernel, so mean-of-kernels is
        # exactly mean-of-outputs. A dynamic conv routes through a projection and
        # is NOT linear in its parameters — the plain mean would be wrong there.
        assert m0.get("dyn") is False, (
            "conv meta says dyn=True: plain parameter averaging is NOT exact for a "
            "dynamic conv. Averaging refused — derive the correct form first.")
        out_conv = {"state": {}, "meta": dict(m0)}
        for k in convs[0]["state"]:
            dt = convs[0]["state"][k].dtype
            out_conv["state"][k] = (
                sum(cv["state"][k].float() for cv in convs) / N).to(dt)
    assert all(set(s) == set(sds[0]) for s in sds), "key sets differ"

    out_sd = {}
    for k in sds[0]:
        if "lora_A" in k:
            out_sd[k] = torch.cat([s[k] for s in sds], dim=0)
        elif "lora_B" in k:
            _dt = sds[0][k].dtype
            out_sd[k] = torch.cat([(s[k].float() / N).to(_dt) for s in sds], dim=1)
        else:
            raise AssertionError(f"unexpected non-AB key {k}")

    # exactness check on 3 modules
    checked = 0
    for k in sorted(sds[0]):
        if "lora_B" not in k or checked >= 3:
            continue
        ka = k.replace("lora_B", "lora_A")
        ref = sum(s[k].float() @ s[ka].float() for s in sds) / N
        new = out_sd[k].float() @ out_sd[ka].float()
        err = (ref - new).abs().max().item()
        assert err < 1e-4, f"averaging NOT exact at {k}: {err}"
        checked += 1
    torch.save({"lora": out_sd,
                "conv": out_conv,
                "run_config": {"lora_r": N * r, "lora_alpha": N * al,
                               "lora_targets": tm, "conv": conv_kind,
                               # provenance MUST survive averaging: the engine merge
                               # refuses a checkpoint whose base variant is unknown.
                               "sdar_variant": _var, "sdar_revision": _rev},
                "objective": {"lora_r": N * r, "lora_alpha": N * al,
                              "sdar_variant": _var},
                "avg_of": a.ckpts}, a.out)
    print(f"[avg] wrote {a.out}: N={N} r'={N*r} alpha'={N*al} "
          f"(exactness verified on {checked} modules)"
          + (f" + conv averaged ({len(out_conv['state'])} tensors, static/exact)"
             if out_conv else " + no conv"))


if __name__ == "__main__":
    main()
