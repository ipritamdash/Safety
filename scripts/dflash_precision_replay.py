"""Run all captured v7 Q/K operators without loading a model or allocating a worker.

CPU is the default. Native CUDA mode requires a separately reviewed runtime
identity file and its SHA, in addition to the frozen bundle SHA. Neither mode
relaxes the original 258-comparison gate or establishes whole-model parity.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import pickle
import platform
import random
import time
from pathlib import Path
from typing import Any, cast

import dflash_precision_reference as ref
import numpy as np
import prepare_dflash_precision_replay as prep
from numpy.typing import NDArray

SCIENTIFIC_SHA = "640003a9f851a9e3d4dc9d98467ca15da5bfad3b0bc9ae13ccf1ba2cd31027fc"


def bundle_manifest(bundle: Path, expected: str, deadline: float) -> dict[str, Any]:
    prep.check(deadline)
    raw = prep.regular(bundle, "manifest.json").read_bytes()
    if prep.sha(raw) != expected:
        raise ValueError("reviewed precision bundle manifest differs")
    manifest: dict[str, Any] = json.loads(raw)
    scientific = {
        "cases": manifest["cases"],
        "files": {
            k: v
            for k, v in manifest["files"].items()
            if k.startswith(("assets/", "native/", "provenance/"))
        },
    }
    # Bind every original case, tensor sidecar, checkpoint-vector receipt and
    # raw asset to the independently audited v1 bundle, not only six case IDs.
    if prep.sha(prep.encode(scientific)) != SCIENTIFIC_SHA:
        raise ValueError("original complete case/operand/provenance binding differs")
    if (
        manifest["schema"] != "dflash-captured-qk-precision-v1"
        or manifest["archive_manifest_sha256"] != prep.ARCHIVE_SHA
        or manifest["image"] != prep.IMAGE
        or [c["case"]["id"] for c in manifest["cases"]] != list(prep.CASES)
        or any([r["layer"] for r in c["layers"]] != list(range(5)) for c in manifest["cases"])
    ):
        raise ValueError("complete unchanged six-case/five-layer replay contract required")
    members = {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()}
    if members != set(manifest["files"]) | {"manifest.json"} or any(
        p.is_symlink() for p in bundle.rglob("*")
    ):
        raise ValueError("exact immutable bundle closure required")
    for name, record in manifest["files"].items():
        prep.check(deadline)
        data = prep.regular(bundle, name).read_bytes()
        if type(record.get("bytes")) is not int or record != {
            "bytes": len(data),
            "sha256": prep.sha(data),
        }:
            raise ValueError("replay source/asset bytes differ: " + name)
    for module in (ref, prep, importlib.import_module(__name__)):
        path = Path(str(module.__file__))
        if prep.sha(path.read_bytes()) != manifest["files"]["source/" + path.name]["sha256"]:
            raise ValueError("executing precision source differs from immutable bundle")
    for name, expected_source in (
        ("native/srt/speculative/dflash_utils.py", ref.KERNEL_SHA),
        ("native/srt/models/dflash.py", ref.DISPATCH_SHA),
    ):
        if manifest["files"][name]["sha256"] != expected_source:
            raise ValueError("native kernel/dispatch source pin differs")
    prep.check(deadline)
    return manifest


def operand(bundle: Path, row: dict[str, Any]) -> NDArray[Any]:
    dtypes = {
        "torch.bfloat16": "<u2",
        "torch.int64": "<i8",
        "torch.float32": "<f4",
        "torch.bool": "?",
    }
    if (
        set(row) != {"path", "dtype", "shape", "bytes", "sha256"}
        or type(row["bytes"]) is not int
        or row["bytes"] < 0
        or type(row["shape"]) is not list
        or any(type(n) is not int or n < 1 for n in row["shape"])
    ):
        raise ValueError("exact captured operand schema and integer dimensions required")
    raw = prep.regular(bundle, row["path"]).read_bytes()
    if len(raw) != row["bytes"] or prep.sha(raw) != row["sha256"]:
        raise ValueError("captured operand bytes differ")
    if row["dtype"] not in dtypes:
        raise ValueError("unsupported raw operand dtype")
    return cast(NDArray[Any], np.frombuffer(raw, dtype=dtypes[row["dtype"]]).reshape(row["shape"]))


def save(output: Path, name: str, value: Any) -> None:
    raw = prep.encode(value)
    temporary = output / (name + ".partial")
    with temporary.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output / name)


def add_note(primary: BaseException, secondary: BaseException) -> None:
    note = "precision evidence/cleanup failure: " + repr(secondary)
    if hasattr(primary, "add_note"):
        primary.add_note(note)
    else:
        primary.__dict__.setdefault("__notes__", []).append(note)


def runtime_identity(path: Path, expected_sha: str) -> tuple[Any, dict[str, Any]]:
    raw = path.read_bytes()
    if prep.sha(raw) != expected_sha:
        raise ValueError("reviewed native runtime identity bytes differ")
    identity = json.loads(raw)
    if set(identity) != {"image", "torch", "torch_git", "cuda", "triton", "sources"}:
        raise ValueError("exact reviewed runtime identity schema required")
    torch = importlib.import_module("torch")
    triton = importlib.import_module("triton")
    actual = {
        "image": prep.IMAGE,
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "sources": {},
    }
    required = {
        "torch",
        "triton",
        "triton.language.core",
        "triton.compiler.compiler",
        "triton.backends.nvidia.compiler",
    }
    if set(identity["sources"]) != required:
        raise ValueError("reviewed Torch/Triton compiler source closure required")
    for name in sorted(required):
        module = importlib.import_module(name)
        actual["sources"][name] = prep.sha(Path(str(module.__file__)).read_bytes())
    if actual != identity:
        raise ValueError("actual Torch/Triton runtime differs from reviewed identity")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("exactly one CUDA device required for explicit native replay")
    if "H100" not in torch.cuda.get_device_name(0):
        raise ValueError("same H100 native operator architecture required")
    if torch.cuda.get_device_capability(0) != (9, 0):
        raise ValueError("actual SM90 device capability required")
    return torch, actual


def native_one(
    dispatch: Any, torch: Any, args: tuple[NDArray[Any], ...], output: Path, deadline: float
) -> dict[str, Any]:
    qkv, positions, qw, kw, table = args
    ref.validate(qkv, positions, qw, kw, table)

    def bf16(value: NDArray[Any]) -> Any:
        # View raw BF16 words, never numerically convert FP32 outputs to match.
        return torch.from_numpy(value.copy()).view(torch.bfloat16).cuda()

    fused, qweight, kweight = bf16(qkv), bf16(qw), bf16(kw)
    pos = torch.from_numpy(positions.copy()).cuda()
    cache = torch.from_numpy(table.copy()).cuda()
    tensors = (fused, pos, qweight, kweight, cache)
    layouts = []
    for label, value, original in zip(
        ("qkv", "positions", "q_weight", "k_weight", "table"), tensors, args, strict=True
    ):
        prep.check(deadline)
        raw = value.detach().cpu().view(torch.uint8).numpy().tobytes()
        if raw != original.tobytes() or not value.is_contiguous() or value.storage_offset() != 0:
            raise ValueError("actual reconstructed native input bytes/layout differs")
        layouts.append(
            {
                "name": label,
                "shape": list(value.shape),
                "stride": list(value.stride()),
                "storage_offset": value.storage_offset(),
                "data_ptr": value.data_ptr(),
                "dtype": str(value.dtype),
                "bytes": len(raw),
                "sha256": prep.sha(raw),
            }
        )
    output.mkdir()
    save(
        output,
        "input-layout.json",
        {
            "tensors": layouts,
            "reconstructed_contiguous": True,
            "historical_strides_storage_offsets_available": False,
            "row_stride": fused.stride(0),
            "q_size": 4096,
        },
    )
    prep.check(deadline)
    dispatch(fused, pos, qweight, kweight, cache, 32, 8, 128, 1e-6)
    torch.cuda.synchronize()
    prep.check(deadline)
    for value, original in zip(tensors[1:], args[1:], strict=True):
        if value.detach().cpu().view(torch.uint8).numpy().tobytes() != original.tobytes():
            raise ValueError("read-only native operand changed during operator execution")
        prep.check(deadline)
    result = fused.detach().cpu().view(torch.uint16).numpy().copy()
    save(output, "synchronized.json", {"completed": True, "readonly_inputs_unchanged": True})
    return {"q": result[:, :4096], "k": result[:, 4096:5120], "v": result[:, 5120:]}


def restore_rng(torch: Any, before: Any, output: Path) -> None:
    """Attempt every restore even when evidence writes or another restore fail."""
    primary: BaseException | None = None

    def attempt(action: Any) -> None:
        nonlocal primary
        try:
            action()
        except BaseException as error:
            if primary is None:
                primary = error
            else:
                add_note(primary, error)

    attempt(
        lambda: (output / "rng-cleanup-before-restore-0.bin").write_bytes(
            torch.get_rng_state().numpy().tobytes()
        )
    )
    attempt(
        lambda: (output / "rng-cleanup-before-restore-1.bin").write_bytes(
            torch.cuda.get_rng_state(0).numpy().tobytes()
        )
    )
    attempt(
        lambda: (output / "rng-python-numpy-after.pkl").write_bytes(
            pickle.dumps((random.getstate(), np.random.get_state()), protocol=4)
        )
    )
    attempt(lambda: random.setstate(before[0]))
    attempt(lambda: np.random.set_state(before[1]))
    attempt(lambda: torch.set_rng_state(before[2]))
    attempt(lambda: torch.cuda.set_rng_state(before[3], 0))

    def verify() -> None:
        for index, state in enumerate((torch.get_rng_state(), torch.cuda.get_rng_state(0))):
            (output / f"rng-restored-{index}.bin").write_bytes(state.numpy().tobytes())
            if not torch.equal(state, before[index + 2]):
                raise ValueError("native RNG restoration differs")
        restored = pickle.dumps((random.getstate(), np.random.get_state()), protocol=4)
        (output / "rng-python-numpy-restored.pkl").write_bytes(restored)
        if restored != pickle.dumps(before[:2], protocol=4):
            raise ValueError("Python/NumPy RNG restoration differs")

    attempt(verify)
    if primary is not None:
        raise primary


def run(
    bundle: Path,
    manifest_sha: str,
    output: Path,
    *,
    mode: str = "cpu",
    runtime: Path | None = None,
    runtime_sha: str | None = None,
    work_seconds: float = 600,
    deadline: float | None = None,
) -> dict[str, Any]:
    if (
        type(work_seconds) not in (int, float)
        or not math.isfinite(work_seconds)
        or not 0 < work_seconds <= 600
    ):
        raise ValueError("finite positive at-most-600-second shared deadline required")
    deadline = time.monotonic() + work_seconds if deadline is None else deadline
    if not math.isfinite(deadline) or not 0 < deadline - time.monotonic() <= 600:
        raise ValueError("finite unexpired shared native deadline required")
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("output must remain outside immutable input bundle")
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "collecting",
        "mode": mode,
        "cases": [],
        "native_operator_replayed": False,
        "full_stack_parity": False,
        "full_attack": False,
        "original_v7_gate_changed": False,
        "portable_runtime": {
            "numpy": np.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
    }
    primary = None
    torch = dispatch = rng_before = guard_before = None
    capture: Any = None
    native: Any = None
    try:
        manifest = bundle_manifest(bundle, manifest_sha, deadline)
        report["manifest_sha256"] = manifest_sha
        report["unsupported"] = manifest["unsupported"]
        if mode not in ("cpu", "native"):
            raise ValueError("explicit cpu or native replay mode required")
        if mode == "native":
            if runtime is None or runtime_sha is None:
                raise ValueError("independently reviewed native runtime identity and SHA required")
            native = importlib.import_module("dflash_precision_native")
            for module in (native, native.compiler_probe):
                source = Path(str(module.__file__))
                if (
                    prep.sha(source.read_bytes())
                    != manifest["files"]["source/" + source.name]["sha256"]
                ):
                    raise ValueError("executing native evidence helper differs from frozen source")
            guard_before = native.compiler_probe.guard(bundle / "runtime-guards", deadline)
            save(output, "runtime-guard-before.json", guard_before)
            torch, identity = runtime_identity(runtime, runtime_sha)
            save(output, "runtime-identity.json", identity)
            save(
                output,
                "native-device.json",
                {
                    "name": torch.cuda.get_device_name(0),
                    "capability": list(torch.cuda.get_device_capability(0)),
                    "total_memory": torch.cuda.get_device_properties(0).total_memory,
                },
            )
            rng_before = (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state().clone(),
                torch.cuda.get_rng_state(0).clone(),
            )
            for index, state in enumerate(rng_before[2:]):
                (output / f"rng-before-{index}.bin").write_bytes(state.numpy().tobytes())
            (output / "rng-python-numpy-before.pkl").write_bytes(
                pickle.dumps(rng_before[:2], protocol=4)
            )
            prep.check(deadline)
            dispatch = ref.native_dispatch(bundle / "native/srt/speculative/dflash_utils.py")
            capture = native.Capture(dispatch, output, deadline)
        for case in manifest["cases"]:
            case_report = {"case_id": case["case"]["id"], "layers": []}
            report["cases"].append(case_report)
            for layer in case["layers"]:
                prep.check(deadline)
                values = {k: operand(bundle, row) for k, row in layer["operands"].items()}
                predicate = values["table_qk_norm_rope_branch_predicate"]
                if predicate.dtype != np.bool_ or predicate.shape != (1,) or not predicate[0]:
                    raise ValueError("captured original BF16 table-branch predicate must be true")
                if values["proposal_positions"].tolist() != case["case"]["proposal_positions"]:
                    raise ValueError("actual captured positions differ from unchanged case")
                args = (
                    values["qkv_before_norm_rope"],
                    values["proposal_positions"],
                    operand(bundle, layer["weights"]["q"]),
                    operand(bundle, layer["weights"]["k"]),
                    values["rotary_cos_sin_cache"],
                )
                expected = {"q": values["q"], "k": values["proposal_k"], "v": values["proposal_v"]}
                layer_report: dict[str, Any] = {"layer": layer["layer"], "references": {}}
                for precision in ("fp32", "fp64", "bf16_staged", "native"):
                    if precision == "native" and mode != "native":
                        continue
                    prep.check(deadline)
                    if precision == "native":
                        capture.current = f"{case['case']['id']}-layer{layer['layer']}"
                    actual = (
                        native_one(dispatch, torch, args, output / str(capture.current), deadline)
                        if precision == "native"
                        else (ref.reference(*args, mode=precision))
                    )
                    prefix = f"{case['case']['id']}-layer{layer['layer']}-{precision}"
                    for name, array in actual.items():
                        with (output / (prefix + "-" + name + ".npy")).open("xb") as stream:
                            np.save(stream, array, allow_pickle=False)
                    layer_report["references"][precision] = {
                        name: ref.exact(actual[name], expected[name]) for name in expected
                    }
                    prep.check(deadline)
                case_report["layers"].append(layer_report)
                save(output, "status.json", report)
        bundle_manifest(bundle, manifest_sha, deadline)
        if torch is not None:
            rng_after = (torch.get_rng_state(), torch.cuda.get_rng_state(0))
            for index, state in enumerate(rng_after):
                (output / f"rng-after-{index}.bin").write_bytes(state.numpy().tobytes())
            if rng_before is None or not all(
                torch.equal(a, b) for a, b in zip(rng_before[2:], rng_after, strict=True)
            ):
                raise ValueError("deterministic Q/K replay changed native RNG state")
            if pickle.dumps(rng_before[:2], protocol=4) != pickle.dumps(
                (random.getstate(), np.random.get_state()), protocol=4
            ):
                raise ValueError("deterministic replay changed Python/NumPy RNG state")
            if len(capture.calls) != 30 or not capture.specializations:
                raise ValueError("all30 native case-layer invocations and specializations required")
            report["native_call_count"] = len(capture.calls)
            report["native_specialization_hashes"] = sorted(capture.specializations)
            after = native.compiler_probe.guard(bundle / "runtime-guards", deadline)
            save(output, "runtime-guard-after.json", after)
            if after != guard_before:
                raise ValueError("native full compiler source guards changed")
            report["rng_unchanged"] = True
            report["native_operator_replayed"] = True
        report["status"] = "collection_pending_independent_audit"
        report["portable_limitations"] = [
            "NumPy reduction order",
            "sqrt/division lowering",
            "unfused rotary multiply/add versus Triton lowering",
        ]
    except BaseException as error:
        primary = error
        report["status"] = "failed"
        report["error"] = repr(error)
        try:
            with (output / "failure-override.json").open("xb") as stream:
                stream.write(prep.encode(report))
        except BaseException as secondary:
            add_note(error, secondary)
        raise
    finally:
        cleanup: BaseException | None = None

        def attempt(action: Any) -> None:
            nonlocal cleanup
            try:
                action()
            except BaseException as error:
                if cleanup is None:
                    cleanup = error
                else:
                    add_note(cleanup, error)

        if capture is not None:

            def close_observer() -> None:
                capture.close()
                report["observer_restored"] = True

            attempt(close_observer)
        if torch is not None and rng_before is not None:

            def restore() -> None:
                restore_rng(torch, rng_before, output)
                report["rng_restored"] = True

            attempt(restore)
        dispatch = None
        attempt(gc.collect)
        if torch is not None:
            attempt(torch.cuda.empty_cache)
        report["cleanup"] = "reference release/GC/cache request; no idle-process proof"
        if primary is None:
            attempt(lambda: prep.check(deadline))
        if cleanup is not None:
            report.update(status="failed", cleanup_error=repr(cleanup))
        attempt(lambda: save(output, "status.json", report))
        if primary is None:
            attempt(lambda: prep.check(deadline))
        if cleanup is not None:
            if primary is not None:
                add_note(primary, cleanup)
            else:
                try:
                    with (output / "failure-override.json").open("xb") as stream:
                        stream.write(
                            prep.encode(dict(report, status="failed", error=repr(cleanup)))
                        )
                except BaseException as evidence_error:
                    add_note(cleanup, evidence_error)
                raise cleanup
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("cpu", "native"), default="cpu")
    parser.add_argument("--runtime-identity", type=Path)
    parser.add_argument("--runtime-sha")
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    run(
        args.bundle,
        args.manifest_sha,
        args.output,
        mode=args.mode,
        runtime=args.runtime_identity,
        runtime_sha=args.runtime_sha,
        deadline=args.deadline,
    )
