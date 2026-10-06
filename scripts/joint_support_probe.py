"""Separate preregistered joint-kernel support diagnosis using archived draws.

Question: on ALL 94 immutable native-cutoff rows, is the original cutoff-group
event in 1,024 archived native draws consistent with weights normalized over
support constructed using the pinned joint-kernel ValueCount FP32 reduction?
The only changed diagnostic reference is acceptance support; no input, draw,
historical oracle, test, threshold, or historical verdict is changed. This is a
new question, familywise alpha .001 across 94 two-sided equal-tail exact binomial
tests. Any observed token outside constructed support fails separately. The
historical native call used deterministic=True; this is not evidence for the
production default, an exact whole token law, model logits, safety, or speed.

Inputs: sd-prototype-v1:/kernel-results/20261003-211646-2f9aaad8/evidence/rows.
The canonical SHA256 manifest below pins every input.npz, result.json,
result.npz, chunk progress, token and RNG file. All rows are processed even when
the new event test fails. Protocol/source/device errors raise, retaining partial
evidence and unattempted rows. No new sampler draws, retries, model runs or
production patches. Save historical counts/tokens unchanged and all returned
support/reduction arrays BEFORE statistical checks. A failure cannot become a
skip or a shortened panel. Work limit 600 seconds including CUDA compilation.

Run after owner review:
 MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_joint_support_probe.py::app.modal_main --approve-spend
Default launcher preflight spends nothing. One H100, 4 CPUs, 16 GiB, 900-second
platform timeout, zero retries, max one container. The old volume is read-only.

Design limit: normalized support weights are a candidate event reference, not
an exact law reconstructed from every finite-precision sampler operation.
Reusing these observations is a post-discovery diagnostic, not new replication.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

HISTORICAL_RUN = "20261003-211646-2f9aaad8"
LOCAL_HISTORY = Path("runs/retrieved") / HISTORICAL_RUN / "evidence/rows"
REMOTE_HISTORY = Path("/history/kernel-results") / HISTORICAL_RUN / "evidence/rows"
MANIFEST_SHA256 = "24981d73df052b99e1bf1e106984484a33fdd5fc36cedf2baa7a003738dd4ad1"
EVALUATIONS = 94
SAMPLES = 1024
ALPHA = 0.001
WORK_SECONDS = 600
SAMPLING_SHA256 = "8ae12bc1efdacd508040a30b06e19bc1b38ab1adb7214ef1599e0f354149a73b"
ARRAY_KEYS = {
    "support",
    "probabilities",
    "pivots",
    "greater_masses",
    "greater_counts",
    "accepted_pivots",
    "top_p_fp32",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_arrays(path: Path, arrays: Mapping[str, Any]) -> str:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    return digest(path)


def expected_panel() -> list[tuple[str, str]]:
    """Frozen historical identities and order; never selects rows by new results."""
    rows = [
        (f"direct-{width}-{kind}", "direct_" + kind)
        for width in (2047, 2048)
        for kind in ("unit", "scaled")
    ]
    rows.extend(
        (f"softmax-{width}-{fixture}-shift{shift}-boundary{boundary}", "production_softmax")
        for width in (2048, 248320)
        for fixture in ("binary-sparse", "binary-finite", "descending-finite")
        for shift in range(5)
        for boundary in range(3)
    )
    return rows


def regular_file(path: Path, root: Path) -> Path:
    if root.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("historical path escapes the declared root")
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("historical artifacts must not be symlinks")
    if not path.is_file():
        raise ValueError("missing historical artifact: " + str(relative))
    return path


def historical_manifest(root: Path) -> dict[str, str]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError("historical rows root must be a regular directory")
    observed = {p.parent.name for p in root.glob("*/input.npz")}
    if observed != {name for name, _ in expected_panel()}:
        raise ValueError("historical panel is missing, extra or shortened")
    files = {}
    for name, _ in expected_panel():
        directory = root / name
        required = [directory / leaf for leaf in ("input.npz", "result.json", "result.npz")]
        chunks = directory / "chunks"
        if not chunks.is_dir() or chunks.is_symlink():
            raise ValueError("missing regular chunk directory: " + name)
        for path in sorted(chunks.iterdir()):
            if (
                path.name != "progress.json"
                and re.fullmatch(r"\d{6}-(tokens|rng)\.npz", path.name) is None
            ):
                raise ValueError("unexpected historical chunk file: " + str(path))
            required.append(path)
        for path in required:
            files[path.relative_to(root).as_posix()] = digest(regular_file(path, root))
    return files


def manifest_digest(files: Mapping[str, str]) -> str:
    encoded = json.dumps(dict(files), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_arrays(path: Path, keys: set[str]) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as stored:
        if set(stored.files) != keys:
            raise ValueError("unexpected NPZ array schema: " + str(path))
        return {key: stored[key].copy() for key in stored.files}


def load_historical_row(root: Path, name: str, family: str, index: int) -> dict[str, Any]:
    directory = root / name
    original = json.loads(regular_file(directory / "result.json", root).read_text())
    inputs = read_arrays(
        regular_file(directory / "input.npz", root), {"probabilities", "top_p", "cutoff_token"}
    )
    p, threshold, token = (inputs[key] for key in ("probabilities", "top_p", "cutoff_token"))
    if (
        p.dtype != np.float32
        or p.ndim != 1
        or p.size not in (2047, 2048, 248320)
        or not p.flags.c_contiguous
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.any(p > 0)
        or threshold.shape != ()
        or threshold.dtype != np.float32
        or not 0 < float(threshold) < 1
        or token.shape != ()
        or token.dtype != np.int64
        or not 0 <= int(token) < p.size
    ):
        raise ValueError("invalid frozen input schema or values: " + name)
    seed = 20261007 + index
    if (
        original.get("name") != name
        or original.get("family") != family
        or original.get("status") != "complete"
        or original.get("seed") != seed
        or type(original.get("top_k")) is not int
        or original["top_k"] != p.size
        or original.get("top_p") != float(threshold)
        or original.get("cutoff_token") != int(token)
    ):
        raise ValueError("historical result metadata differs from frozen input: " + name)
    result_path = regular_file(directory / "result.npz", root)
    if digest(result_path) != original.get("result_sha256"):
        raise ValueError("historical result hash mismatch: " + name)
    result = read_arrays(result_path, {"counts", "tokens"})
    counts, tokens = result["counts"], result["tokens"]
    if (
        counts.shape != p.shape
        or counts.dtype != np.int64
        or np.any(counts < 0)
        or tokens.shape != (SAMPLES,)
        or tokens.dtype != np.int64
        or np.any(tokens < 0)
        or np.any(tokens >= p.size)
        or not np.array_equal(counts, np.bincount(tokens, minlength=p.size))
    ):
        raise ValueError("historical counts disagree with raw tokens: " + name)
    progress = json.loads(regular_file(directory / "chunks/progress.json", root).read_text())
    chunk_size = 256 if p.size == 248320 else SAMPLES
    starts = list(range(0, SAMPLES, chunk_size))
    entries = progress.get("chunks", [])
    if (
        progress.get("status") != "complete"
        or progress.get("saved") != SAMPLES
        or progress.get("expected") != SAMPLES
        or progress.get("seed") != seed
        or [entry.get("start") for entry in entries] != starts
    ):
        raise ValueError("incomplete historical chunk progress: " + name)
    reconstructed = []
    expected_files = {"progress.json"}
    for entry, start in zip(entries, starts, strict=True):
        stem = f"{start:06d}"
        tokens_path = regular_file(directory / "chunks" / (stem + "-tokens.npz"), root)
        rng_path = regular_file(directory / "chunks" / (stem + "-rng.npz"), root)
        expected_files.update((tokens_path.name, rng_path.name))
        if entry.get("valid") is not True or digest(tokens_path) != entry.get("sha256"):
            raise ValueError("historical token chunk hash or validity mismatch: " + name)
        chunk = read_arrays(tokens_path, {"tokens", "validity"})
        rng = read_arrays(rng_path, {"cuda_rng_state"})["cuda_rng_state"]
        if (
            chunk["tokens"].shape != (chunk_size,)
            or chunk["tokens"].dtype != np.int32
            or chunk["validity"].shape != (chunk_size,)
            or chunk["validity"].dtype != np.bool_
            or not chunk["validity"].all()
            or rng.dtype != np.uint8
            or rng.shape != (16,)
        ):
            raise ValueError("historical native chunk schema/validity invalid: " + name)
        reconstructed.append(chunk["tokens"])
    if {path.name for path in (directory / "chunks").iterdir()} != expected_files:
        raise ValueError("historical chunk inventory differs: " + name)
    last = progress.get("active", {})
    if (
        last.get("start") != starts[-1]
        or last.get("count") != chunk_size
        or last.get("rng_sha256") != digest(directory / "chunks" / f"{starts[-1]:06d}-rng.npz")
        or not np.array_equal(np.concatenate(reconstructed).astype(np.int64), tokens)
    ):
        raise ValueError("historical chunk replay differs from saved result: " + name)
    group = p == p[int(token)]
    if int(counts[group].sum()) != original.get("cutoff_event_count"):
        raise ValueError("historical cutoff-group count disagrees: " + name)
    return {
        "name": name,
        "family": family,
        "directory": directory,
        "original": original,
        "inputs": inputs,
        "counts": counts,
        "tokens": tokens,
        "group": group,
    }


def validate_history(root: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    files = historical_manifest(root)
    if manifest_digest(files) != MANIFEST_SHA256:
        raise ValueError("frozen historical manifest hash mismatch")
    rows = [
        load_historical_row(root, name, family, index)
        for index, (name, family) in enumerate(expected_panel())
    ]
    if len(rows) != EVALUATIONS:
        raise ValueError("all 94 historical rows are required")
    return files, rows


@functools.cache
def _log_combinations(n: int) -> Any:
    return np.asarray(
        [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(n + 1)]
    )


def binomial_pvalue(count: int, samples: int, probability: float) -> float:
    """Conservative two-sided equal-tail exact binomial; separate new test family."""
    if (
        type(count) is not int
        or type(samples) is not int
        or not 0 <= count <= samples
        or samples <= 0
        or not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("invalid exact-binomial inputs")
    if probability in (0.0, 1.0):
        return 1.0 if count == (0 if probability == 0 else samples) else 0.0
    k = np.arange(samples + 1)
    masses = np.exp(
        _log_combinations(samples)
        + k * math.log(probability)
        + (samples - k) * math.log1p(-probability)
    )
    return min(
        1.0, 2 * min(math.fsum(masses[: count + 1].tolist()), math.fsum(masses[count:].tolist()))
    )


def reference_arrays(result: Mapping[str, Any]) -> dict[str, Any]:
    if set(result) != ARRAY_KEYS | {"evidence"}:
        raise ValueError("support reference return schema differs")
    arrays = {}
    for key in ARRAY_KEYS:
        value = result[key]
        arrays[key] = (
            value.detach().cpu().numpy().copy()
            if hasattr(value, "detach")
            else np.asarray(value).copy()
        )
    return arrays


def compare_event(row: Mapping[str, Any], arrays: Mapping[str, Any]) -> dict[str, Any]:
    p = row["inputs"]["probabilities"]
    support, probabilities = arrays["support"], arrays["probabilities"]
    pivots, masses, counts, accepted = (
        arrays[key] for key in ("pivots", "greater_masses", "greater_counts", "accepted_pivots")
    )
    if (
        support.dtype != np.bool_
        or support.shape != p.shape
        or not support.any()
        or probabilities.dtype != np.float32
        or probabilities.shape != p.shape
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.array_equal(probabilities > 0, support)
        or pivots.dtype != np.float32
        or pivots.ndim != 1
        or not 0 < pivots.size <= 64
        or np.any(pivots <= 0)
        or not np.isfinite(pivots).all()
        or masses.dtype != np.float32
        or masses.shape != pivots.shape
        or not np.isfinite(masses).all()
        or np.any(masses < 0)
        or counts.dtype != np.int32
        or counts.shape != pivots.shape
        or np.any(counts < 0)
        or accepted.dtype != np.bool_
        or accepted.shape != pivots.shape
        or arrays["top_p_fp32"].dtype != np.float32
        or arrays["top_p_fp32"].shape != ()
        or arrays["top_p_fp32"].tobytes() != row["inputs"]["top_p"].tobytes()
    ):
        raise ValueError("invalid support/reduction arrays")
    mass = math.fsum(probabilities.tolist())
    if not math.isclose(mass, 1.0, rel_tol=0.0, abs_tol=2e-6):
        raise ValueError("candidate normalized support weights have invalid mass")
    predicate = (masses < arrays["top_p_fp32"]) & (counts < row["original"]["top_k"])
    expected_support = np.isin(p, pivots[accepted]) & (p > 0)
    if not np.array_equal(accepted, predicate) or not np.array_equal(support, expected_support):
        raise ValueError("support differs from the recorded joint acceptance predicate")
    event_count = int(row["counts"][row["group"]].sum())
    event_probability = math.fsum(probabilities[row["group"]].tolist()) / mass
    pvalue = binomial_pvalue(event_count, SAMPLES, event_probability)
    impossible = int(row["counts"][~support].sum())
    return {
        "cutoff_event_count": event_count,
        "candidate_cutoff_event_probability": event_probability,
        "candidate_probability_mass_fp64": mass,
        "equal_tail_binomial_pvalue": pvalue,
        "per_event_alpha": ALPHA / EVALUATIONS,
        "impossible_support_outputs": impossible,
        "new_support_event_passed": pvalue >= ALPHA / EVALUATIONS and impossible == 0,
        "exact_token_law": "not established",
    }


def runtime(torch: Any) -> dict[str, Any]:
    if os.environ.get("MAX_JOBS") != "1":
        raise ValueError("requires MAX_JOBS=1 for bounded compilation")
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise ValueError("requires exactly one H100")
    packages = {
        name: importlib.metadata.version(name) for name in ("torch", "numpy", "flashinfer-python")
    }
    if packages["torch"] != "2.13.0+cu130" or packages["flashinfer-python"] != "0.6.18":
        raise ValueError("runtime package pin mismatch")
    extension = importlib.import_module("torch.utils.cpp_extension")
    cuda_home = extension.CUDA_HOME
    if not cuda_home or torch.version.cuda != "13.0":
        raise ValueError("requires the pinned CUDA 13 toolchain")
    cuda_root = Path(cuda_home)
    cub_paths = [cuda_root / "include/cub/version.cuh", cuda_root / "include/cccl/cub/version.cuh"]
    cub = next((path for path in cub_paths if path.is_file()), None)
    if cub is None:
        raise ValueError("cannot record the installed CUB version header")
    compiler = subprocess.run(
        [str(cuda_root / "bin/nvcc"), "--version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    return {
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "compiler": compiler.stdout,
        "cuda_home": str(cuda_root),
        "compiler_environment": {
            name: os.environ.get(name) for name in ("MAX_JOBS", "CXX", "CC", "TORCH_CUDA_ARCH_LIST")
        },
        "cub_version_header": str(cub),
        "cub_version_sha256": digest(cub),
        "cub_version_macros": [
            line for line in cub.read_text().splitlines() if line.startswith("#define CUB_VERSION")
        ],
        "compiled_binary_identity_verified": False,
    }


def collect_rows(
    rows: list[dict[str, Any]],
    output: Path,
    report: dict[str, Any],
    construct: Callable[[dict[str, Any]], Mapping[str, Any]],
    deadline: float,
) -> None:
    """Error retention without retries or skipped rows; numeric discrepancies continue."""
    for index, row in enumerate(rows):
        record = report["rows"][index]
        record["status"] = "collecting"
        directory = output / "rows" / row["name"]
        directory.mkdir(parents=True, exist_ok=False)
        try:
            for filename in ("input.npz", "result.json", "result.npz"):
                (directory / ("historical-" + filename)).write_bytes(
                    (row["directory"] / filename).read_bytes()
                )
            write_json(output / "summary.json", report)
            if time.monotonic() >= deadline:
                raise TimeoutError("joint-support work deadline exhausted")
            result = construct(row)
            arrays = reference_arrays(result)
            arrays.update(
                historical_counts=row["counts"],
                historical_tokens=row["tokens"],
                original_cutoff_group=row["group"],
            )
            record["arrays_sha256"] = save_arrays(directory / "new-reference.npz", arrays)
            record["reference_evidence"] = result["evidence"]
            write_json(directory / "result.json", record)
            write_json(output / "summary.json", report)
            if time.monotonic() >= deadline:
                raise TimeoutError("joint-support work deadline exhausted after reference")
            record.update(compare_event(row, arrays), status="complete")
        finally:
            if record["status"] != "complete":
                record["status"] = "failed"
                error = sys.exc_info()[1]
                record["error"] = {"type": type(error).__name__, "message": str(error)}
            write_json(directory / "result.json", record)
            write_json(output / "summary.json", report)


def run(history: Path, output: Path, work_seconds: float = WORK_SECONDS) -> dict[str, Any]:
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= WORK_SECONDS:
        raise ValueError("work deadline must be positive and cannot exceed 600 seconds")
    if output.resolve().is_relative_to(history.resolve()) or history.resolve().is_relative_to(
        output.resolve()
    ):
        raise ValueError("new output must be separate from immutable historical input")
    deadline = time.monotonic() + work_seconds
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "collecting",
        "historical_run": HISTORICAL_RUN,
        "historical_manifest_sha256": MANIFEST_SHA256,
        "evaluations_expected": EVALUATIONS,
        "samples_per_evaluation": SAMPLES,
        "familywise_alpha": ALPHA,
        "binomial_comparisons": EVALUATIONS,
        "historical_deterministic": True,
        "historical_verdicts_changed": False,
        "new_native_draws": 0,
        "production_default_validated": False,
        "exact_token_law": "not established",
        "full_model_validated": False,
        "work_deadline_seconds": work_seconds,
        "rows": [
            {"name": name, "family": family, "status": "unattempted"}
            for name, family in expected_panel()
        ],
    }
    write_json(output / "summary.json", report)
    try:
        files, rows = validate_history(history)
        write_json(output / "historical-manifest.json", files)
        report["historical_files_verified"] = len(files)
        torch = importlib.import_module("torch")
        reference = importlib.import_module("specdec_robustness.joint_support_reference")
        report["runtime"] = runtime(torch)
        if reference.__file__ is None:
            raise ValueError("cannot locate the support reference source")
        module_path = Path(reference.__file__)
        cuda_path = module_path.parent / "cuda/joint_support_reference.cu"
        source_directory = output / "reference-source"
        source_directory.mkdir()
        for path in (Path(__file__), module_path, cuda_path):
            (source_directory / path.name).write_bytes(path.read_bytes())
        report["reference_source_sha256"] = {
            path.name: digest(path) for path in (Path(__file__), module_path, cuda_path)
        }
        report["reference_compile_flags"] = list(reference.CUDA_FLAGS)
        write_json(output / "summary.json", report)

        def construct(row: dict[str, Any]) -> Mapping[str, Any]:
            original = row["inputs"]["probabilities"]
            device_row = torch.tensor(original, device="cuda", dtype=torch.float32)
            before = torch.cuda.get_rng_state().clone()
            directory = output / "rows" / row["name"]
            save_arrays(
                directory / "runtime-before.npz",
                {"rng_before": before.cpu().numpy(), "input_before": device_row.cpu().numpy()},
            )
            result = reference.construct_support_reference(
                device_row, row["original"]["top_k"], float(row["inputs"]["top_p"])
            )
            after = torch.cuda.get_rng_state().clone()
            # Preserve every returned tensor before any dependent identity/mutation check.
            raw_arrays = {
                key: value.detach().cpu().numpy().copy()
                for key, value in result.items()
                if hasattr(value, "detach")
            }
            save_arrays(directory / "raw-reference.npz", raw_arrays)
            write_json(directory / "raw-reference-evidence.json", result.get("evidence", {}))
            save_arrays(
                directory / "runtime-state.npz",
                {
                    "rng_before": before.cpu().numpy(),
                    "rng_after": after.cpu().numpy(),
                    "input_after": device_row.cpu().numpy(),
                },
            )
            input_changed = device_row.cpu().numpy().tobytes() != original.tobytes()
            if not torch.equal(before, after) or input_changed:
                raise ValueError("support construction consumed RNG or changed historical input")
            evidence = result.get("evidence", {})
            if (
                evidence.get("version") != "0.6.18"
                or evidence.get("sampling_sha256") != SAMPLING_SHA256
                or evidence.get("cuda_source_sha256") != digest(cuda_path)
                or evidence.get("extra_cuda_cflags") != list(reference.CUDA_FLAGS)
                or not evidence.get("compiled_versions")
            ):
                raise ValueError("support reduction source identity mismatch")
            return dict(result)

        collect_rows(rows, output, report, construct, deadline)
        if len(report["rows"]) != EVALUATIONS or any(
            row["status"] != "complete" for row in report["rows"]
        ):
            raise ValueError("incomplete frozen support diagnosis")
        report["new_support_event_gate"] = (
            "passed" if all(row["new_support_event_passed"] for row in report["rows"]) else "failed"
        )
        report["status"] = "diagnostic_collection_complete"
        return report
    finally:
        if report["status"] != "diagnostic_collection_complete":
            report["status"] = "failed"
            error = sys.exc_info()[1]
            report["error"] = {"type": type(error).__name__, "message": str(error)}
        write_json(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=REMOTE_HISTORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-seconds", type=float, default=WORK_SECONDS)
    args = parser.parse_args()
    print(json.dumps(run(args.history, args.output, args.work_seconds)), flush=True)
