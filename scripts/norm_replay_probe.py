"""Replay the pinned GDN gated RMSNorm on inputs recorded by the tensor-dump run.

Question: given the exact recorded inputs (GDN core output and gate z) and the
real norm weight, does the pinned kernel reproduce each recorded norm output at
the decode shape (48 rows) and at the verify shape (384 rows)? And does the
verify-shaped call agree with the decode-shaped call row for row?

Sources (read-only): the beta-patched layers 12-59 dump run on the volume and the
cached Qwen3.8-27B snapshot at the pinned revision (only the needed norm weights
are read). Cases: (layer 21, verify row 1) and (layer 13, verify row 6), where the
dump comparison found norm-only differences, plus row 0 of the same layers as
controls. Counts of unequal elements are reported; nothing is thresholded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

DUMP_RUN = "20261003-163405-52acb04d"
TARGET_DIR = "dumps/target-before/Qwen3_5ForConditionalGeneration/TP0_PP0_Rank0_pid50"
SPEC_DIR = "dumps/speculative/Qwen3_5ForConditionalGeneration/TP0_PP0_Rank0_pid292"
SNAPSHOT = (
    "cache/hf/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
)
MODULE = "sglang.kernels.ops.attention.fla.layernorm_gated"
EXPECTED_BLOB = "c0de08c4585a6b1d52aaf4df19aa79eaef5f7012"
PREFILL, HEADS, DIM, TOKENS = 46, 48, 128, 8
Z_OFFSET = 2048 + 2048 + 6144  # contiguous [q, k, v, z] layout of in_proj_qkvz
CASES = ((21, 1), (13, 6), (21, 0), (13, 0))


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def norm_weight(snapshot: Path, layer: int) -> Any:
    from safetensors import safe_open  # type: ignore[import-not-found]

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    suffix = f"layers.{layer}.linear_attn.norm.weight"
    keys = [k for k in index if k.endswith(suffix) and "mtp" not in k]
    if len(keys) != 1:
        raise ValueError(f"expected one norm weight for layer {layer}, found {keys}")
    with safe_open(str(snapshot / index[keys[0]]), framework="pt") as handle:
        return keys[0], handle.get_tensor(keys[0])


def run(output: Path, data_root: Path) -> dict[str, Any]:
    import torch

    output.mkdir(parents=True, exist_ok=False)
    module: Any = importlib.import_module(MODULE)
    source = Path(str(module.__file__)).read_bytes()
    if git_blob(source) != EXPECTED_BLOB:
        raise ValueError("installed gated-norm source differs from the pinned blob")
    gpu = torch.cuda.get_device_name(0)
    if "H100" not in gpu or torch.cuda.device_count() != 1:
        raise ValueError("probe requires exactly one H100")
    original_rows = module.calc_rows_per_block
    run_dir = data_root / "results" / DUMP_RUN

    def load(path: Path) -> Any:
        return torch.load(str(path), map_location="cpu", weights_only=False)

    spec = load(run_dir / SPEC_DIR / "Pass00001.pt")
    report: dict[str, Any] = {
        "status": "collecting",
        "gpu": gpu,
        "dump_run": DUMP_RUN,
        "source_blob": git_blob(source),
        "cases": [],
    }

    def kernel(x: Any, z: Any, w: Any, forced: int | None) -> Any:
        if forced is not None:
            module.calc_rows_per_block = lambda m, d: forced
        try:
            y, _, _ = module._layer_norm_fwd(
                x.cuda(),
                w.cuda(),
                None,
                1e-6,
                z=z.cuda(),
                group_size=None,
                norm_before_gate=True,
                is_rms_norm=True,
                activation="swish",
            )
        finally:
            module.calc_rows_per_block = original_rows
        torch.cuda.synchronize()
        return y.cpu()

    def unequal(a: Any, b: Any) -> int:
        return int((a.float() != b.float()).sum().item())

    for layer, row in CASES:
        name, weight = norm_weight(data_root / SNAPSHOT, layer)
        weight = weight.to(torch.bfloat16)
        target = load(run_dir / TARGET_DIR / f"Pass{row + 1:05d}.pt")
        prefix = f"model.layers.{layer}.linear_attn."
        t_attn = target[prefix + "attn"]
        x_dec = t_attn[0].reshape(HEADS, DIM).contiguous()
        z_dec = t_attn[1].reshape(HEADS, DIM).contiguous()
        y_dec_recorded = target[prefix + "norm"].reshape(HEADS, DIM)
        x_ver = spec[prefix + "attn"].reshape(TOKENS * HEADS, DIM).contiguous()
        z_ver = spec[prefix + "in_proj_qkvz"][:, Z_OFFSET:].reshape(TOKENS * HEADS, DIM)
        z_ver = z_ver.contiguous()
        y_ver_recorded = spec[prefix + "norm"].reshape(TOKENS * HEADS, DIM)
        block = slice(row * HEADS, (row + 1) * HEADS)
        y_dec = kernel(x_dec, z_dec, weight, None)
        y_ver = kernel(x_ver, z_ver, weight, None)
        y_ver_rows1 = kernel(x_ver, z_ver, weight, 1)
        y_row_alone = kernel(x_ver[block].contiguous(), z_ver[block].contiguous(), weight, None)
        case = {
            "layer": layer,
            "row": row,
            "weight_key": name,
            "inputs_x_equal": bool(torch.equal(x_dec, x_ver[block])),
            "inputs_z_equal": bool(torch.equal(z_dec, z_ver[block])),
            "recorded_decode_vs_recorded_verify_row": unequal(
                y_dec_recorded, y_ver_recorded[block]
            ),
            "replay_decode_vs_recorded_decode": unequal(y_dec, y_dec_recorded),
            "replay_verify_vs_recorded_verify": unequal(y_ver, y_ver_recorded),
            "replay_verify_row_vs_replay_decode": unequal(y_ver[block], y_dec),
            "replay_verify_rows1_row_vs_replay_decode": unequal(y_ver_rows1[block], y_dec),
            "replay_row_alone_vs_replay_decode": unequal(y_row_alone, y_dec),
        }
        report["cases"].append(case)
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(case), flush=True)
    report["status"] = "diagnostic_collection_complete"
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/data"))
    args = parser.parse_args()
    run(args.output, args.data_root)
