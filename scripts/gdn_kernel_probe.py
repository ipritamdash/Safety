"""Compare stock packed GDN decode with one-token target verification on H100.

Question: do the two released kernels produce identical states/outputs from
identical BF16 operands and FP32 initial state? The experimental variable is
execution path. Neither kernel is patched. This does not test the full model,
multi-token verification, rejection rollback, or the speculative sampler.

Fixed cases: one-hot unnormalized Q/K with b in {0, -0.5, 0.5}; normalized
all-ones with b in {-0.5, 0.5}; normalized seeded vectors with zero/nonzero
state (seed 20261003). K=V=128, one head/token, three fresh-state repetitions.
Compare output/state directly and against an independent float64 recurrence
using the actual quantized inputs. Also report the same reference with beta
rounded to BF16. These are separate arithmetic hypotheses, not adjustable gates.
The one-hot zero-state case has output[0]=state[0,0]=sigmoid(b), independently
of decay; b=0 is an exactly representable beta control. All output rows are equal.

Collection requires finite values, expected shapes, unchanged inputs/unused
state slots, and complete evidence. Disagreement and repeat instability are
recorded, not hidden or labelled a full-model pass. Any exception stops the run.
No reference empirical number is assumed. Artifacts: exact tensors (NPZ),
per-case metrics, source hashes/copies, package and GPU metadata. No weights.

Approved detached launch (one H100, ten-minute work limit, fifteen-minute
platform limit, no retries):
    MODAL_PROFILE=ipritamdash modal run --detach \\
      scripts/modal_kernel_probe.py::app.modal_main --approve-spend
Direct execution inside that worker:
    python /opt/kernel-probe/scripts/gdn_kernel_probe.py --output OUTPUT_DIR

Candidate intervention, declared before its first execution:
    add --align-verification-beta --control STOCK_EVIDENCE_DIR
Only GDN verification's beta calculation changes. Require the original seven
cases and all three repeats, identical saved inputs and packed-decode results
to the stock control, unchanged input/unused slots, repeat stability, and exact
between-path output/state agreement. Any failure blocks the full-model follow-up.
Retain every discrepancy. The full-model gate and its original evidence do not
change. The source patch is version-locked and archived before kernel imports.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from specdec_robustness.gdn_patch import MODULE, apply_alignment
from specdec_robustness.gdn_reference import recurrent_step

REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
# Git blob identifiers checked against the complete tree at REFERENCE_COMMIT.
SOURCE_BLOBS = {
    "sglang.kernels.ops.attention.fla.fused_recurrent": "1a59ad06433fe01636afc75a9246c664cc3b343d",
    "sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent": (
        "3d6758db130e0121ffa8a58fa7d92ae9aa455f32"
    ),
    "sglang.kernels.ops.attention.fla.op": "54cc9aaca2606ccd8b9cd96956fd494d269fe20b",
}
CASES = (
    ("onehot-beta-zero", "onehot", 0.0, False),
    ("onehot-beta-negative", "onehot", -0.5, False),
    ("onehot-beta-positive", "onehot", 0.5, False),
    ("ones-beta-negative", "ones", -0.5, True),
    ("ones-beta-positive", "ones", 0.5, True),
    ("random-zero-state", "random", -0.5, True),
    ("random-nonzero-state", "random-state", -0.5, True),
)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def difference(left: Any, right: Any) -> dict[str, Any]:
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if left.shape != right.shape or not left.size:
        raise ValueError("comparison shape mismatch")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("nonfinite comparison")
    delta = left - right
    norm = float(np.linalg.norm(right))
    return {
        "elements": left.size,
        "unequal": int(np.count_nonzero(delta)),
        "max_abs": float(np.abs(delta).max()),
        "relative_l2": float(np.linalg.norm(delta) / norm) if norm else None,
    }


def check_control(output: Path, report: dict[str, Any], control: Path) -> dict[str, Any]:
    """Check a candidate against saved stock tensors without changing any scores."""
    before = json.loads((control / "summary.json").read_text())
    expected = [(name, repeat) for name, *_ in CASES for repeat in range(3)]
    for document in (before, report):
        if [(c["name"], c["repeat"]) for c in document["cases"]] != expected:
            raise ValueError("control/candidate cases differ from the preregistered suite")
    if before["status"] != "diagnostic_collection_complete" or before.get("patch") is not None:
        raise ValueError("control must be a complete stock run")
    if before["packages"] != report["packages"] or before["gpu"] != report["gpu"]:
        raise ValueError("control hardware or package versions differ")
    records = []
    for old, new in zip(before["cases"], report["cases"], strict=True):
        for key in ("normalize", "scale", "beta_fp64", "beta_rounded_bf16"):
            if old[key] != new[key]:
                raise ValueError("control arithmetic settings differ")
        paths = [control / old["artifact"], output / new["artifact"]]
        for path, row in zip(paths, (old, new), strict=True):
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("kernel tensor archive hash mismatch")
        with (
            np.load(paths[0], allow_pickle=False) as prior,
            np.load(paths[1], allow_pickle=False) as current,
        ):
            inputs_equal = all(
                np.array_equal(prior[k], current[k])
                for k in ("q", "k", "v", "a", "b", "dt_bias", "a_log", "initial_state")
            )
            target_equal = all(
                np.array_equal(prior[k], current[k]) for k in ("packed_output", "packed_state")
            )
        records.append(
            {
                "name": new["name"],
                "repeat": new["repeat"],
                "inputs_unchanged": inputs_equal,
                "packed_decode_unchanged": target_equal,
            }
        )
    passed = all(r["inputs_unchanged"] and r["packed_decode_unchanged"] for r in records)
    passed &= all(c["same_as_first_repeat"] is not False for c in report["cases"])
    passed &= all(c["inputs_and_unused_slots_unchanged"] for c in report["cases"])
    passed &= all(
        c["comparisons"][field + "_between_paths"]["unequal"] == 0
        for c in report["cases"]
        for field in ("output", "state")
    )
    return {
        "kernel_alignment_gate": "passed" if passed else "failed",
        "records": records,
        "control_summary_sha256": hashlib.sha256(
            (control / "summary.json").read_bytes()
        ).hexdigest(),
        "full_model_validated": False,
    }


def run(output: Path, *, align_beta: bool = False, control: Path | None = None) -> dict[str, Any]:
    import torch

    output.mkdir(parents=True, exist_ok=False)
    if align_beta != (control is not None):
        raise ValueError("candidate patch and stock control must be provided together")
    patch = apply_alignment(output / "patch") if align_beta else None
    sources = {}
    modules = {}
    for name, expected in SOURCE_BLOBS.items():
        if patch is not None and name == MODULE:
            expected = patch["patched_blob"]
        module = importlib.import_module(name)
        if module.__file__ is None:
            raise ValueError(f"module has no source file: {name}")
        path = Path(module.__file__)
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        (output / (name + ".py")).write_bytes(data)
        sources[name] = {
            "git_blob": blob,
            "expected": expected,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        write_json(output / "sources.json", sources)
        if blob != expected:
            raise ValueError(f"installed kernel source differs from pin: {name}")
        modules[name] = module
    packed = modules["sglang.kernels.ops.attention.fla.fused_recurrent"]
    verify = modules["sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent"]
    gpu = torch.cuda.get_device_name(0)
    if "H100" not in gpu or torch.cuda.device_count() != 1:
        raise ValueError("probe requires exactly one H100")
    report: dict[str, Any] = {
        "status": "collecting",
        "full_model_validated": False,
        "reference_commit": REFERENCE_COMMIT,
        "gpu": gpu,
        "patch": patch,
        "cuda": torch.version.cuda,
        "packages": {
            p: importlib.metadata.version(p) for p in ("torch", "triton", "sglang", "numpy")
        },
        "cases": [],
    }
    write_json(output / "summary.json", report)
    dim = 128
    for name, kind, b_value, normalize in CASES:
        rng = np.random.default_rng(20261003)
        q: npt.NDArray[np.float32]
        k: npt.NDArray[np.float32]
        v: npt.NDArray[np.float32]
        q, k, v = (np.ones(dim, dtype=np.float32) for _ in range(3))
        state: npt.NDArray[np.float32] = np.zeros((dim, dim), dtype=np.float32)
        if kind == "onehot":
            q[1:] = k[1:] = 0
        elif kind.startswith("random"):
            q, k, v = (rng.standard_normal(dim).astype(np.float32) for _ in range(3))
            if kind == "random-state":
                state = (rng.standard_normal((dim, dim)) / 8).astype(np.float32)
        scale = dim**-0.5 if normalize else 1.0
        tensors = {
            key: torch.tensor(value, device="cuda", dtype=torch.bfloat16)
            for key, value in {
                "q": q,
                "k": k,
                "v": v,
                "a": [0.0],
                "b": [b_value],
                "dt_bias": [0.0],
            }.items()
        }
        tensors["a_log"] = torch.zeros(1, device="cuda", dtype=torch.float32)
        original = {key: value.clone() for key, value in tensors.items()}
        operands = {key: value.float().cpu().numpy() for key, value in tensors.items()}
        ref_args: dict[str, Any] = {
            "a": float(operands["a"][0]),
            "b": float(operands["b"][0]),
            "a_log": 0.0,
            "dt_bias": 0.0,
            "scale": scale,
            "normalize": normalize,
        }
        ref_inputs = [operands[key].astype(np.float64) for key in ("q", "k", "v")]
        ref_inputs.append(state.astype(np.float64))
        ref_out, ref_state = recurrent_step(*ref_inputs, **ref_args)
        beta = float(1 / (1 + np.exp(-float(operands["b"][0]))))
        rounded_beta = float(torch.tensor(beta).to(torch.bfloat16).float())
        low_out, low_state = recurrent_step(*ref_inputs, **ref_args, rounded_beta=rounded_beta)
        refs = {
            "fp64_output": ref_out,
            "fp64_state": ref_state,
            "rounded_beta_output": low_out,
            "rounded_beta_state": low_state,
        }
        first: dict[str, Any] = {}
        for repeat in range(3):
            pool = torch.zeros((2, 1, dim, dim), device="cuda", dtype=torch.float32)
            pool[0, 0] = torch.tensor(state, device="cuda")
            pool[1].fill_(0.125)
            pool_before = pool.clone()
            verify_pool = pool.clone()
            intermediate = torch.full((2, 1, 1, dim, dim), float("nan"), device="cuda")
            intermediate[1].fill_(0.125)
            indices = torch.tensor([0], device="cuda", dtype=torch.int32)
            packed_qkv = torch.cat([tensors[key] for key in ("q", "k", "v")]).view(1, -1)
            packed_before = packed_qkv.clone()
            packed_out = torch.empty((1, 1, 1, dim), device="cuda", dtype=torch.bfloat16)
            packed.fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=packed_qkv,
                a=tensors["a"].view(1, 1),
                b=tensors["b"].view(1, 1),
                A_log=tensors["a_log"],
                dt_bias=tensors["dt_bias"],
                scale=scale,
                initial_state=pool,
                out=packed_out,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=normalize,
            )
            verify_out = verify.fused_sigmoid_gating_delta_rule_update(
                A_log=tensors["a_log"],
                a=tensors["a"].view(1, 1),
                dt_bias=tensors["dt_bias"],
                softplus_beta=1.0,
                softplus_threshold=20.0,
                q=tensors["q"].view(1, 1, 1, dim),
                k=tensors["k"].view(1, 1, 1, dim),
                v=tensors["v"].view(1, 1, 1, dim),
                b=tensors["b"].view(1, 1),
                initial_state_source=verify_pool,
                initial_state_indices=indices,
                scale=scale,
                use_qk_l2norm_in_kernel=normalize,
                cu_seqlens=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
                disable_state_update=True,
                intermediate_states_buffer=intermediate,
                intermediate_state_indices=indices,
                cache_steps=1,
            )
            torch.cuda.synchronize()
            arrays = {
                "packed_output": packed_out.float().cpu().numpy().reshape(dim),
                "verify_output": verify_out.float().cpu().numpy().reshape(dim),
                "packed_state": pool[0, 0].cpu().numpy(),
                "verify_state": intermediate[0, 0, 0].cpu().numpy(),
            }
            unchanged = (
                torch.equal(pool[1], pool_before[1])
                and torch.equal(verify_pool, pool_before)
                and bool(torch.all(intermediate[1] == 0.125))
                and torch.equal(packed_qkv, packed_before)
                and all(torch.equal(tensors[key], val) for key, val in original.items())
            )
            artifact = output / f"{name}-{repeat}.npz"
            archive: dict[str, Any] = {
                **operands,
                "initial_state": state,
                **arrays,
                **refs,
            }
            np.savez_compressed(artifact, **archive)
            if not unchanged:
                raise ValueError("kernel mutated an input or an unused state slot")
            comparisons = {}
            for field in ("output", "state"):
                comparisons[field + "_between_paths"] = difference(
                    arrays["packed_" + field], arrays["verify_" + field]
                )
                for method in ("packed", "verify"):
                    for ref in ("fp64", "rounded_beta"):
                        comparisons[f"{method}_{field}_vs_{ref}"] = difference(
                            arrays[method + "_" + field], refs[ref + "_" + field]
                        )
            report["cases"].append(
                {
                    "name": name,
                    "repeat": repeat,
                    "normalize": normalize,
                    "scale": scale,
                    "beta_fp64": beta,
                    "beta_rounded_bf16": rounded_beta,
                    "inputs_and_unused_slots_unchanged": unchanged,
                    "same_as_first_repeat": None
                    if not first
                    else all(np.array_equal(arrays[key], val) for key, val in first.items()),
                    "comparisons": comparisons,
                    "artifact": artifact.name,
                    "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                }
            )
            if not first:
                first = {key: val.copy() for key, val in arrays.items()}
            write_json(output / "summary.json", report)
            print(f"collected {name} repeat {repeat}", flush=True)
    report["status"] = "diagnostic_collection_complete"
    if control is not None:
        report["alignment_check"] = check_control(output, report, control)
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--align-verification-beta", action="store_true")
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    run(args.output, align_beta=args.align_verification_beta, control=args.control)
