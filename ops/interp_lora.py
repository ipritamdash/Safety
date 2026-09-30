#!/usr/bin/env python3
"""interp_lora.py — EXACT LoRA weight interpolation (text-pass spec §f, WiSE-FT hedge).

WHY. Linear interpolation between a pre-adaptation and post-adaptation checkpoint often
dominates both endpoints (Wortsman et al., CVPR 2022). For LoRA the naive approach —
averaging A and B separately — is WRONG: avg(B)·avg(A) != avg(B·A). The correct object
is the delta ΔW = (alpha/r)·B·A per module.

THE EXACT TRICK (no SVD, no approximation). For rho·ΔW1 + (1-rho)·ΔW2 with both
endpoints rank r, alpha and target modules identical:
    B' = [rho·B1 | (1-rho)·B2]   (concat on columns  -> d_out x 2r)
    A' = [A1 ; A2]               (concat on rows     -> 2r x d_in)
    B'·A' = rho·B1·A1 + (1-rho)·B2·A2          (exact, rank <= 2r)
Scaling: each endpoint trained with scale alpha/r. Saving the merged checkpoint with
r'=2r and alpha'=2·alpha keeps scale alpha'/r' = alpha/r — so the decoder applies the
IDENTICAL per-endpoint scaling and the interpolation is exact end-to-end. paired400's
decode reads r/alpha from the checkpoint's run_config, so the artifact is drop-in.

Usage:
  python3 ops/interp_lora.py --pre <stage3_winner.pt> --post <textpass_ckpt.pt> \
      --rho 0.5 --out <interp.pt>
"""
import argparse
import hashlib
import sys

import torch


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, help="pre-adaptation LoRA ckpt (endpoint 1)")
    ap.add_argument("--post", required=True, help="post-adaptation LoRA ckpt (endpoint 2)")
    ap.add_argument("--rho", type=float, default=0.5,
                    help="weight on PRE (rho=1 reproduces pre exactly)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert 0.0 <= a.rho <= 1.0, f"rho {a.rho}"

    pre = torch.load(a.pre, weights_only=False, map_location="cpu")
    post = torch.load(a.post, weights_only=False, map_location="cpu")
    cp = pre.get("run_config") or pre.get("objective") or {}
    cq = post.get("run_config") or post.get("objective") or {}
    r1, al1 = int(cp.get("lora_r", 16)), int(cp.get("lora_alpha", 32))
    r2, al2 = int(cq.get("lora_r", 16)), int(cq.get("lora_alpha", 32))
    assert (r1, al1) == (r2, al2), f"endpoint configs differ: {(r1, al1)} vs {(r2, al2)}"

    sd1, sd2 = pre["lora"], post["lora"]
    assert set(sd1) == set(sd2), (
        f"key sets differ: {sorted(set(sd1) ^ set(sd2))[:4]}")

    out_sd = {}
    n_pairs = 0
    for k in sd1:
        if "lora_A" in k:
            # rows concat; rho scaling carried on the B side only (once per product)
            out_sd[k] = torch.cat([sd1[k], sd2[k]], dim=0)
        elif "lora_B" in k:
            # scale in float32 then cast back: bf16 rho-multiplication is exact only for
            # power-of-two rho (review afd0ae7 finding 8) — float path is exact for all.
            _dt = sd1[k].dtype
            out_sd[k] = torch.cat([(a.rho * sd1[k].float()).to(_dt),
                                   ((1.0 - a.rho) * sd2[k].float()).to(_dt)], dim=1)
            n_pairs += 1
        else:
            # non-AB keys (none expected for our config) must match exactly
            assert torch.equal(sd1[k], sd2[k]), f"unexpected differing key {k}"
            out_sd[k] = sd1[k]
    assert n_pairs > 0, "no lora_B keys found — wrong checkpoint format"

    # verification: reconstruct ΔW for 3 sampled modules and compare against the
    # explicitly-computed convex combination. Exactness is the whole point — assert it.
    checked = 0
    for k in sorted(sd1):
        if "lora_B" not in k or checked >= 3:
            continue
        ka = k.replace("lora_B", "lora_A")
        d_ref = (a.rho * sd1[k].float() @ sd1[ka].float()
                 + (1.0 - a.rho) * sd2[k].float() @ sd2[ka].float())
        d_new = out_sd[k].float() @ out_sd[ka].float()
        err = (d_ref - d_new).abs().max().item()
        assert err < 1e-4, f"interpolation NOT exact at {k}: max err {err}"
        checked += 1
    print(f"[interp] exactness verified on {checked} modules (max err < 1e-4)")

    torch.save({"lora": out_sd,
                "run_config": {"lora_r": 2 * r1, "lora_alpha": 2 * al1,
                               "lora_targets": cp.get("lora_targets", "all7"),
                               "sdar_variant": cp.get("sdar_variant"),
                               "sdar_revision": cp.get("sdar_revision")},
                "objective": {"lora_r": 2 * r1, "lora_alpha": 2 * al1},
                "interp": {"pre": a.pre, "pre_sha16": sha16(a.pre),
                           "post": a.post, "post_sha16": sha16(a.post),
                           "rho": a.rho}}, a.out)
    print(f"[interp] wrote {a.out}: rho={a.rho} r'={2*r1} alpha'={2*al1} "
          f"({n_pairs} module pairs)")


if __name__ == "__main__":
    main()
