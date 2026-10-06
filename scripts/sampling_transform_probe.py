"""Audit the actual target-only and DFlash filtering laws on identical logits.

Question: do sparse and dense DFlash verification distributions equal the
deployed FlashInfer joint target law, including ties and nucleus cutoffs?
The unchanged implementation and the separately declared candidate run in
fresh processes on the same H100. Only the DFlash filter builder changes.
The target sampler, input cases, seeds and evaluation criteria stay fixed.

Frozen cases: the eleven base rows plus the dispatch panel below;
65,536 native draws per row; seed
20261005 + row index; chunks of4096 (512 at model vocabulary width); no retries.
The dispatch panel preserves the base cases and adds the2047/2048 boundary,
8192, and the pinned model's248320 logit width. At each width, it checks
the requested filters, ties, and a nucleus cutoff with FP32 ULP neighbors.
No model weights, draft
training, generated text or full-model validation. No comparison of stochastic
text strings is made. The older eight-case sampler gate is not changed.

Criteria: installed pinned SGLang sources match; all outputs are retained;
native capture primitives match an independent strict-threshold filter
reference at the actual FP32 softmax input, with matching support and max
error <=2e-6; the fused native sampler's frequencies lie within the frozen
Hoeffding union bound (familywise alpha=.001 across both conditions and all cells);
no impossible outputs. DFlash parity requires BOTH sparse and dense builder
outputs to match that native law, including support, within2e-6. Any parity
failure is a failed parity gate, even when anticipated. Collection continues
over every declared case. Protocol/source/device errors stop and retain
partial evidence. No criteria change after inspecting results.

The reference checks filtering, not the GPU softmax itself. Its input is
explicitly saved. Capture and sampling are compared separately, so a capture
primitive's support cannot certify the fused sampler without observations.
Exact cutoff failures may expose reduction rounding and remain failures.

Artifacts: original/candidate source, raw logits, prefilter probabilities,
reference and production distributions, every sampled token, CUDA RNG state
before each chunk, raw histograms, partial status, hashes and package versions.

Run within existing prototype authorization:
 MODAL_PROFILE=ipritamdash modal run --detach \\
  scripts/modal_kernel_probe.py::app.modal_main --approve-spend --probe sampling-transform
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from specdec_robustness.dflash_reference import simultaneous_frequency_bound
from specdec_robustness.sampling_transforms import (
    distribution_difference,
    joint_threshold_distribution,
    validate_probability_rows,
)

REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
SAMPLER_BLOB = "c1dae6ef24c7272c5c9a7baf68565620b4840ace"
SAMPLES = 65536
ALPHA = 0.001
TOLERANCE = 2e-6
# (name, masses, temperature, k, p). Identical masses intentionally test ties.
DESCENDING = tuple(range(40, 0, -1))
MULTI_CHUNK = tuple(40 - i // 205 if i % 205 == 0 and i // 205 < 40 else 0 for i in range(8192))
CASES = (
    ("unfiltered", DESCENDING, 1.0, 0, 1.0),
    ("k-only", DESCENDING, 1.0, 20, 1.0),
    ("p-only", DESCENDING, 1.0, 0, 0.8),
    ("combined-four", (4, 3, 2, 1), 1.0, 2, 0.55),
    ("combined-requested", DESCENDING, 1.0, 20, 0.95),
    ("combined-temperature", DESCENDING, 0.7, 20, 0.95),
    ("ties-k-only", (4, 2, 2, 2), 1.0, 2, 1.0),
    ("ties-combined", (4, 2, 2, 2), 1.0, 2, 0.7),
    ("ties-uniform", (1,) * 8, 1.0, 3, 0.6),
    ("cumulative-cutoff", (4, 2, 1, 1), 1.0, 4, 0.75),
    ("multi-chunk-requested", MULTI_CHUNK, 1.0, 20, 0.95),
)

TARGET_VOCABULARY = 248320  # text_config.vocab_size at the pinned model revision


def dispatch_cases() -> tuple[tuple[Any, ...], ...]:
    rows = []
    for vocab in (2047, 2048, 8192, TARGET_VOCABULARY):
        for name, values, k, p in (
            ("requested", DESCENDING, 20, 0.95),
            ("ties", (4, 2, 2, 2), 2, 0.7),
            ("cutoff-low", (4, 2, 1, 1), 4, float(np.nextafter(np.float32(0.75), np.float32(0)))),
            ("cutoff", (4, 2, 1, 1), 4, 0.75),
            ("cutoff-high", (4, 2, 1, 1), 4, float(np.nextafter(np.float32(0.75), np.float32(1)))),
        ):
            # Spread finite logits across the vocabulary rather than a single tile.
            masses = np.zeros(vocab, dtype=np.int64)
            ids = np.linspace(0, vocab - 1, len(values), dtype=np.int64)
            masses[ids] = values
            rows.append((f"dispatch-{vocab}-{name}", tuple(masses.tolist()), 1.0, k, p))
    return tuple(rows)


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_arrays(path: Path, **arrays: Any) -> str:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(case: tuple[Any, ...]) -> dict[str, Any]:
    name, masses, temperature, k, p = case
    probabilities = np.array(masses, dtype=np.float64)
    probabilities /= probabilities.sum()
    t = float(np.float32(temperature))
    logits = np.full(probabilities.shape, -np.inf, dtype=np.float32)
    positive = probabilities > 0
    logits[positive] = (np.log(probabilities[positive]) * t).astype(np.float32)
    return {
        "name": name,
        "logits": logits,
        "temperature": t,
        "top_k": k,
        "top_p": float(np.float32(p)),
        "vocabulary": len(masses),
    }


def pinned_sources(output: Path) -> dict[str, Any]:
    location = Path(__file__).with_name("dflash_sampling_probe.py")
    spec = importlib.util.spec_from_file_location("component_sampling_probe", location)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load source archiver")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    records: dict[str, Any] = probe.archive_sources(output)
    module = importlib.import_module("sglang")
    if module.__file__ is None:
        raise ValueError("installed SGLang has no source file")
    root = Path(module.__file__).parent
    path = root / "srt/layers/sampler.py"
    data = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    destination = output / "engine-source/srt/layers/sampler.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    records["srt/layers/sampler.py"] = {
        "blob": blob,
        "expected_blob": SAMPLER_BLOB,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    write_json(output / "sources.json", records)
    if blob != SAMPLER_BLOB:
        raise ValueError("native target sampler differs from pinned source")
    return records


def archive_native_callables(native: Any, output: Path) -> dict[str, Any]:
    records = {}
    for name in (
        "top_k_renorm_prob",
        "top_p_renorm_prob",
        "sampling_from_probs_torch",
        "top_k_top_p_sampling_from_probs",
    ):
        function = getattr(native, name)
        module = importlib.import_module(function.__module__)
        if module.__file__ is None:
            raise ValueError("native sampling callable has no inspectable wrapper")
        data = Path(module.__file__).read_bytes()
        filename = "native-" + name + ".py"
        (output / filename).write_bytes(data)
        records[name] = {
            "module": function.__module__,
            "qualname": function.__qualname__,
            "artifact": filename,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    write_json(output / "native-callables.json", records)
    return records


def archive_cuda_sources(output: Path) -> dict[str, Any]:
    """Archive packaged CUDA/JIT source, without claiming binary identity."""
    distribution = importlib.metadata.distribution("flashinfer-python")
    required = (
        "include/flashinfer/sampling.cuh",
        "include/flashinfer/air_top_p.cuh",
        "csrc/renorm.cu",
    )
    optional = (
        "include/flashinfer/topk.cuh",
        "flashinfer/jit/sampling.py",
        "flashinfer/jit/core.py",
    )
    records = {}
    for suffix in (*required, *optional):
        matches = [entry for entry in distribution.files or () if str(entry).endswith(suffix)]
        if len(matches) != 1:
            if suffix in required:
                raise ValueError("cannot identify installed CUDA source: " + suffix)
            continue
        path = Path(str(distribution.locate_file(matches[0])))
        payload = path.read_bytes()
        target = output / "installed-cuda-source" / suffix
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        records[suffix] = {
            "installed_path": str(path),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "artifact": str(target.relative_to(output)),
        }
    write_json(output / "installed-cuda-sources.json", records)
    return records


def collect_native_draws(
    torch: Any,
    sample: Any,
    *,
    probabilities: Any,
    top_k: int,
    top_p: float,
    output: Path,
    seed: int,
    require_validity: bool = True,
) -> NDArray[Any]:
    """Save RNG state before each call and returned tokens before validation."""
    output.mkdir()
    torch.manual_seed(seed)
    tokens = np.empty(SAMPLES, dtype=np.int64)
    progress: dict[str, Any] = {
        "status": "collecting",
        "expected": SAMPLES,
        "saved": 0,
        "chunks": [],
        "seed": seed,
    }
    try:
        chunk_size = 512 if probabilities.shape[-1] == TARGET_VOCABULARY else 4096
        for start in range(0, SAMPLES, chunk_size):
            count = min(chunk_size, SAMPLES - start)
            stem = f"{start:09d}"
            rng_hash = save_arrays(
                output / (stem + "-rng.npz"),
                cuda_rng_state=torch.cuda.get_rng_state().cpu().numpy(),
            )
            progress["active_chunk"] = {
                "start": start,
                "count": count,
                "rng_sha256": rng_hash,
                "stage": "invoking",
            }
            write_json(output / "progress.json", progress)
            ks = torch.full((count,), top_k, device="cuda", dtype=torch.int32)
            ps = torch.full((count,), top_p, device="cuda", dtype=torch.float32)
            returned, validity = sample(probabilities.expand(count, -1).contiguous(), ks, ps)
            values = returned.cpu().numpy().copy()
            flags = (
                np.array([], dtype=bool) if validity is None else (validity.cpu().numpy().copy())
            )
            path = output / (stem + "-tokens.npz")
            token_hash = save_arrays(path, tokens=values, validity=flags)
            mask_valid = bool(not require_validity and validity is None) or bool(
                flags.shape == (count,) and flags.dtype.kind == "b" and flags.all()
            )
            false_flags = int(np.count_nonzero(~flags)) if flags.dtype.kind == "b" else None
            valid = bool(
                mask_valid
                and values.shape == (count,)
                and values.dtype.kind in "iu"
                and np.all((values >= 0) & (values < probabilities.shape[-1]))
            )
            progress["chunks"].append(
                {
                    "start": start,
                    "count": count,
                    "tokens_sha256": token_hash,
                    "valid": valid,
                    "validity_available": validity is not None,
                    "false_validity_flags": false_flags,
                }
            )
            progress["active_chunk"]["stage"] = "returned-and-saved"
            write_json(output / "progress.json", progress)
            if not valid:
                raise ValueError("native sampler returned invalid tokens or flags; artifacts saved")
            tokens[start : start + count] = values
            progress["saved"] += count
        progress["status"] = "complete"
        return tokens
    finally:
        if progress["status"] != "complete":
            progress["status"] = "failed"
        write_json(output / "progress.json", progress)


def evaluate(
    torch: Any,
    module: Any,
    native: Any,
    case: dict[str, Any],
    output: Path,
    row: dict[str, Any],
    cells: int,
) -> None:
    vocab, k = case["vocabulary"], case["top_k"] or case["vocabulary"]
    directory = output / case["name"]
    directory.mkdir()
    save_arrays(directory / "inputs.npz", logits=case["logits"])
    write_json(
        directory / "case.json", {key: value for key, value in case.items() if key != "logits"}
    )
    logits = torch.tensor(case["logits"], device="cuda")[None, :]
    prefilter = torch.softmax(logits / case["temperature"], dim=-1)
    actual_prefilter = prefilter.cpu().numpy()[0].astype(np.float64)
    save_arrays(directory / "prefilter.npz", probabilities=actual_prefilter)
    reference = joint_threshold_distribution(
        actual_prefilter, top_k=case["top_k"], top_p=case["top_p"]
    )
    save_arrays(
        directory / "prefilter-reference.npz", prefilter=actual_prefilter, reference=reference
    )
    ks = torch.full((1,), k, device="cuda", dtype=torch.int32)
    ps = torch.full((1,), case["top_p"], device="cuda", dtype=torch.float32)
    native_k = native.top_k_renorm_prob(prefilter, ks)
    save_arrays(directory / "native-k.npz", probabilities=native_k.cpu().numpy())
    native_p = native.top_p_renorm_prob(prefilter, ps)
    save_arrays(directory / "native-p.npz", probabilities=native_p.cpu().numpy())
    # A support mask can hide NaN, infinity or small negative values. Retain
    # both raw returns, then validate the probabilities before masking.
    validate_probability_rows(native_k.cpu().numpy())
    validate_probability_rows(native_p.cpu().numpy())
    joint = prefilter.masked_fill((native_k <= 0) | (native_p <= 0), 0.0)
    joint /= joint.sum(dim=-1, keepdim=True)
    target = joint.cpu().numpy()[0].astype(np.float64)
    save_arrays(
        directory / "native-capture.npz",
        target=target,
        k_filtered=native_k.cpu().numpy(),
        p_filtered=native_p.cpu().numpy(),
    )
    info = SimpleNamespace(
        temperatures=torch.full((1, 1), case["temperature"], device="cuda"),
        top_ks=ks,
        top_ps=ps,
        need_top_k_sampling=bool(case["top_k"]),
        need_top_p_sampling=case["top_p"] < 1.0,
    )
    builders = {}
    for sparse in (False, True):
        built = (
            module.build_dflash_verify_target_probs(
                next_token_logits=logits,
                sampling_info=info,
                draft_token_num=1,
                bs=1,
                max_top_k=k,
                uniform_top_k_value=k if case["top_k"] else None,
                use_sparse_topk=sparse,
            )
            .cpu()
            .numpy()[0, 0]
            .astype(np.float64)
        )
        save_arrays(directory / ("sparse.npz" if sparse else "dense.npz"), probabilities=built)
        metrics = distribution_difference(target, built)
        metrics["row_sum_error"] = abs(float(built.sum()) - 1.0)
        metrics["passed"] = bool(
            metrics["support_equal"]
            and metrics["max_absolute_error"] <= TOLERANCE
            and metrics["row_sum_error"] <= TOLERANCE
        )
        builders["sparse" if sparse else "dense"] = metrics
    row.update(stage="native-sampling", builders=builders)
    write_json(directory / "status.json", row)

    def native_sample(probabilities: Any, top_ks: Any, top_ps: Any) -> Any:
        if not case["top_k"] and case["top_p"] == 1.0:
            # The deployed unfiltered route uses this Torch helper, not fused filtering.
            return (
                native.sampling_from_probs_torch(
                    probabilities,
                    sampling_seed=None,
                    positions=torch.zeros(len(probabilities), device="cuda", dtype=torch.int64),
                ),
                None,
            )
        return native.top_k_top_p_sampling_from_probs(
            probabilities,
            top_ks,
            top_ps,
            indices=None,
            filter_apply_order="joint",
            deterministic=True,
            generator=None,
            check_nan=False,
            seed=None,
            offset=None,
            return_valid=True,
        )

    row["native_sampling_route"] = (
        "sampling_from_probs_torch"
        if (not case["top_k"] and case["top_p"] == 1.0)
        else "flashinfer_joint"
    )
    tokens = collect_native_draws(
        torch,
        native_sample,
        probabilities=prefilter,
        top_k=k,
        top_p=case["top_p"],
        output=directory / "chunks",
        seed=row["seed"],
        require_validity=row["native_sampling_route"] == "flashinfer_joint",
    )
    counts = np.bincount(tokens, minlength=vocab)
    frequency = counts / SAMPLES
    delta = np.abs(frequency - reference)
    bound = simultaneous_frequency_bound(samples=SAMPLES, cells=cells, alpha=ALPHA)
    impossible = int(counts[reference == 0].sum())
    capture = distribution_difference(reference, target)
    capture_pass = bool(capture["support_equal"] and capture["max_absolute_error"] <= TOLERANCE)
    frequencies_pass = bool(np.all(delta <= bound) and impossible == 0)
    sha = save_arrays(
        directory / "result.npz", tokens=tokens, counts=counts, reference=reference, native=target
    )
    row.update(
        status="complete",
        stage="complete",
        native_capture=capture,
        native_capture_passed=capture_pass,
        native_sampling_passed=frequencies_pass,
        impossible_outcomes=impossible,
        native_max_frequency_error=float(delta.max()),
        simultaneous_frequency_bound=bound,
        result_sha256=sha,
        dflash_parity_passed=all(item["passed"] for item in builders.values()),
    )
    write_json(directory / "status.json", row)


def run(output: Path, *, align_joint: bool = False) -> dict[str, Any]:
    import torch

    output.mkdir(parents=True, exist_ok=False)
    sources = pinned_sources(output)
    candidate = None
    if align_joint:
        from specdec_robustness.dflash_filter_patch import apply_dflash_filter_alignment

        candidate = apply_dflash_filter_alignment(output / "candidate")
    # Candidate installation precedes import, in a fresh process.
    module = importlib.import_module("sglang.srt.speculative.dflash_utils")
    native = importlib.import_module("sglang.srt.layers.sampler")
    native_sources = archive_native_callables(native, output)
    cuda_sources = archive_cuda_sources(output)
    flashinfer = importlib.import_module("flashinfer.sampling")
    if flashinfer.__file__ is None:
        raise ValueError("FlashInfer sampling wrapper has no source file")
    flashinfer_data = Path(flashinfer.__file__).read_bytes()
    (output / "flashinfer-sampling.py").write_bytes(flashinfer_data)
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise ValueError("exactly one H100 is required")
    cases = [inputs(case) for case in (*CASES, *dispatch_cases())]
    # Both fresh-process conditions are in the same statistical error family.
    cells = 2 * sum(case["vocabulary"] for case in cases)
    report: dict[str, Any] = {
        "status": "collecting",
        "full_model_validated": False,
        "candidate": candidate,
        "reference_commit": REFERENCE_COMMIT,
        "sources": sources,
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("sglang", "torch", "numpy", "flashinfer-python", "sglang-kernel")
        },
        "native_callable_sources": native_sources,
        "installed_cuda_sources": cuda_sources,
        "compiled_binary_identity_verified": False,
        "flashinfer_wrapper_sha256": hashlib.sha256(flashinfer_data).hexdigest(),
        "native_filter_order": "joint",
        "native_request_sampling_seed": None,
        "resolved_call_options": {
            "filtered_sampler": {
                "indices": None,
                "filter_apply_order": "joint",
                "deterministic": True,
                "generator": None,
                "check_nan": False,
                "seed": None,
                "offset": None,
                "return_valid": True,
            },
            "unfiltered_gumbel_sample_enabled": native.envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get(),
            "flashinfer_top_p_renorm_is_deterministic": inspect.signature(
                flashinfer.top_p_renorm_probs
            )
            .parameters["is_deterministic"]
            .default,
            "sampling_threshold_dtypes": {"top_k": "int32", "top_p": "float32"},
        },
        "target_config_vocabulary": TARGET_VOCABULARY,
        "target_config_source": "https://huggingface.co/Qwen/Qwen3.8-27B/raw/"
        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json#text_config.vocab_size",
        "samples_per_case": SAMPLES,
        "familywise_alpha": ALPHA,
        "frequency_cells": cells,
        "probability_tolerance": TOLERANCE,
        "cases": [],
    }
    write_json(output / "summary.json", report)
    if report["packages"]["flashinfer-python"] != "0.6.18":
        report["status"] = "failed"
        write_json(output / "summary.json", report)
        raise ValueError("FlashInfer package differs from the inspected version")
    for index, case in enumerate(cases):
        row: dict[str, Any] = {
            "name": case["name"],
            "status": "collecting",
            "stage": "inputs",
            "seed": 20261005 + index,
        }
        report["cases"].append(row)
        write_json(output / "summary.json", report)
        try:
            evaluate(torch, module, native, case, output, row, cells)
        finally:
            if row["status"] != "complete":
                row["status"] = "failed"
                report["status"] = "failed"
            write_json(output / "summary.json", report)
        print(json.dumps(row), flush=True)
    report.update(
        status="diagnostic_collection_complete",
        native_conformance_gate="passed"
        if all(
            row["native_capture_passed"] and row["native_sampling_passed"]
            for row in report["cases"]
        )
        else "failed",
        dflash_transform_parity_gate="passed"
        if all(row["dflash_parity_passed"] for row in report["cases"])
        else "failed",
    )
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--align-joint", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.output, align_joint=arguments.align_joint)), flush=True)
