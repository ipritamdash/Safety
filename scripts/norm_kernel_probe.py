"""Does the pinned GDN gated RMSNorm give different per-row outputs for different M?

Question: with bitwise-identical input rows, does ``_layer_norm_fwd`` (the kernel
behind ``linear_attn.norm``) return the same output for a row whether it is
normalized in a 48-row call (one decode token, 48 value heads) or a 384-row call
(an 8-token verify block)? The pinned source sets ROWS_PER_BLOCK from M: 1 for
M=48 and 2 for M=384 on a 132-SM H100. The experimental variable is M; a control
forces ROWS_PER_BLOCK for the 384-row call to 1 (and for the 48-row call to 2).
This tests only that kernel; it says nothing about the full model by itself.

Fixed design: head dim 128, eps from the pinned target config (rms_norm_eps 1e-6),
norm before gate, no bias, gate activations "swish" and "sigmoid", five input
scales, seeds 20261003+i, BF16 x/z/weight. Three repetitions per case. Pass/fail
is not scored here; counts of unequal elements are reported for each comparison.
No reference empirical number is assumed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

MODULE = "sglang.kernels.ops.attention.fla.layernorm_gated"
EXPECTED_BLOB = "c0de08c4585a6b1d52aaf4df19aa79eaef5f7012"
HEADS, DIM, TOKENS = 48, 128, 8
SCALES = (1e-3, 1e-2, 1e-1, 1.0, 4.0)
ACTIVATIONS = ("swish", "sigmoid")


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def run(output: Path) -> dict[str, Any]:
    import torch

    output.mkdir(parents=True, exist_ok=False)
    module: Any = importlib.import_module(MODULE)
    assert module.__file__ is not None
    source = Path(module.__file__).read_bytes()
    (output / "layernorm_gated.py").write_bytes(source)
    if git_blob(source) != EXPECTED_BLOB:
        raise ValueError("installed gated-norm source differs from the pinned blob")
    gpu = torch.cuda.get_device_name(0)
    if "H100" not in gpu or torch.cuda.device_count() != 1:
        raise ValueError("probe requires exactly one H100")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    original_rows = module.calc_rows_per_block
    device = torch.device("cuda")
    rows_seen = {
        "M48": original_rows(HEADS, device),
        "M384": original_rows(HEADS * TOKENS, device),
    }
    report: dict[str, Any] = {
        "status": "collecting",
        "gpu": gpu,
        "sm_count": sms,
        "source_blob": git_blob(source),
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "triton", "sglang")},
        "rows_per_block_default": rows_seen,
        "cases": [],
    }

    def norm(x: Any, z: Any, w: Any, activation: str, forced: int | None) -> Any:
        if forced is not None:
            module.calc_rows_per_block = lambda m, d: forced
        try:
            y, _, _ = module._layer_norm_fwd(
                x,
                w,
                None,
                1e-6,
                z=z,
                group_size=None,
                norm_before_gate=True,
                is_rms_norm=True,
                activation=activation,
            )
        finally:
            module.calc_rows_per_block = original_rows
        torch.cuda.synchronize()
        return y

    def unequal(a: Any, b: Any) -> int:
        return int((a.float() != b.float()).sum().item())

    for activation in ACTIVATIONS:
        for index, scale in enumerate(SCALES):
            generator = torch.Generator(device="cpu").manual_seed(20261003 + index)
            x = (torch.randn(TOKENS * HEADS, DIM, generator=generator) * scale).to(torch.bfloat16)
            z = torch.randn(TOKENS * HEADS, DIM, generator=generator).to(torch.bfloat16)
            w = (1.0 + 0.1 * torch.randn(DIM, generator=generator)).to(torch.bfloat16)
            x, z, w = x.to(device), z.to(device), w.to(device)
            originals = (x.clone(), z.clone(), w.clone())
            repeats = []
            for _ in range(3):
                full_default = norm(x, z, w, activation, None)
                full_rows1 = norm(x, z, w, activation, 1)
                chunks_default = torch.cat(
                    [
                        norm(
                            x[t * HEADS : (t + 1) * HEADS].contiguous(),
                            z[t * HEADS : (t + 1) * HEADS].contiguous(),
                            w,
                            activation,
                            None,
                        )
                        for t in range(TOKENS)
                    ]
                )
                chunks_rows2 = torch.cat(
                    [
                        norm(
                            x[t * HEADS : (t + 1) * HEADS].contiguous(),
                            z[t * HEADS : (t + 1) * HEADS].contiguous(),
                            w,
                            activation,
                            2,
                        )
                        for t in range(TOKENS)
                    ]
                )
                repeats.append(
                    {
                        "M384_default_vs_M48_default": unequal(full_default, chunks_default),
                        "M384_rows1_vs_M48_default": unequal(full_rows1, chunks_default),
                        "M384_default_vs_M48_rows2": unequal(full_default, chunks_rows2),
                        "per_token_unequal_default": [
                            unequal(
                                full_default[t * HEADS : (t + 1) * HEADS],
                                chunks_default[t * HEADS : (t + 1) * HEADS],
                            )
                            for t in range(TOKENS)
                        ],
                        "hashes": [
                            hashlib.sha256(t.float().cpu().numpy().tobytes()).hexdigest()
                            for t in (full_default, full_rows1, chunks_default, chunks_rows2)
                        ],
                    }
                )
            if not all(torch.equal(a, b) for a, b in zip((x, z, w), originals, strict=True)):
                raise ValueError("kernel mutated an input")
            report["cases"].append(
                {
                    "activation": activation,
                    "scale": scale,
                    "seed": 20261003 + index,
                    "elements": TOKENS * HEADS * DIM,
                    "repeats_identical": all(r["hashes"] == repeats[0]["hashes"] for r in repeats),
                    **{k: v for k, v in repeats[0].items() if k != "hashes"},
                }
            )
            (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"collected {activation} scale {scale}", flush=True)
    report["status"] = "diagnostic_collection_complete"
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
