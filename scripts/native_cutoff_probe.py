"""Separate AIR cutoff diagnostic; never changes the preceding transform gate.

Question: do native top-p capture and native joint sampling implement the same
cutoff on slightly non-unit rows, and can a discrepancy occur on the UNMODIFIED
output of the production FP32 torch.softmax operation on synthetic logits?
Neither panel proves real model weights produce these logits. Direct scaled
rows are normalization-contract probes, not softmax-attainability evidence.

Frozen direct panel: exact [.5,.25,.125,.125] and those FP32 values multiplied
by nextafter32(1,2), zero-padded at widths2047/2048; p=nextafter32(.75,1).
Frozen attainable search: widths2048/248320; three fixtures below; common
FP32 logit shifts -16,-1,0,1,16; production in-place temperature division atT1
then torch.softmax. For each saved row, find the mass STRICTLY greater than
the designated cutoff token in FP64, round it to FP32, and test its immediate
lower neighbor, itself, and immediate upper neighbor. Every declared row is
evaluated; no stopping on a witness and no post-softmax scaling/normalization.
This is a deterministic exploratory search, not an occurrence-rate estimate.

All94 evaluations use1024 native fused draws with return_valid=True, seed
20261007 + evaluation index. The selected cutoff-group event is tested against
BOTH the absolute reference and native capture with two-sided equal-tail exact
binomial p-values, Bonferroni alpha=.001 across188 comparisons. Impossible
outputs fail separately. This checks a named cutoff event, not the whole law.
Capture requires identical support and maximum error<=2e-6 against the fixed
absolute reference. The mass-normalized mathematical reference is diagnostic
only; it never replaces that oracle. Direct scaled failures are reported apart
from attainable failures. No witness means only no witness in this finite panel.

All inputs and native returns are saved before dependent checks. Numerical
failures do not truncate collection; source/device/protocol failures raise and
retain partial evidence. No retries, model weights, DFlash changes, performance
claims or full-model validation. Parent launcher bounds this separate worker
to120s subprocess/240s platform on oneH100.

Run: MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_kernel_probe.py::app.modal_main --approve-spend --probe native-cutoff
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from specdec_robustness.sampling_transforms import distribution_difference

SAMPLES = 1024
ALPHA = 0.001
TOLERANCE = 2e-6
MODEL_VOCABULARY = 248320
SHIFTS = (-16.0, -1.0, 0.0, 1.0, 16.0)
# name, positive head masses, finite tail logit relative to head maximum, cutoff ID
FIXTURES = (
    ("binary-sparse", (4, 2, 1, 1), -math.inf, 2),
    ("binary-finite", (4, 2, 1, 1), -20.0, 2),
    ("descending-finite", tuple(range(40, 0, -1)), -20.0, 20),
)
EVALUATIONS = 4 + 2 * len(FIXTURES) * len(SHIFTS) * 3
BINOMIAL_COMPARISONS = 2 * EVALUATIONS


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


def direct_rows() -> list[dict[str, Any]]:
    rows = []
    for width in (2047, 2048):
        for scaled in (False, True):
            values = np.zeros(width, dtype=np.float32)
            values[:4] = (0.5, 0.25, 0.125, 0.125)
            if scaled:
                values *= np.nextafter(np.float32(1), np.float32(2))
            rows.append(
                {
                    "name": f"direct-{width}-{'scaled' if scaled else 'unit'}",
                    "family": "direct_scaled" if scaled else "direct_unit",
                    "probabilities": values,
                    "cutoff_token": 2,
                    "top_p": float(np.nextafter(np.float32(0.75), np.float32(1))),
                }
            )
    return rows


def search_rows() -> list[dict[str, Any]]:
    rows = []
    for width in (2048, MODEL_VOCABULARY):
        for name, masses, tail, token in FIXTURES:
            head = np.log(np.asarray(masses, dtype=np.float64) / max(masses)).astype(np.float32)
            for index, shift in enumerate(SHIFTS):
                logits: npt.NDArray[np.float32] = np.full(width, tail, dtype=np.float32)
                # Spread the head over the width to exercise more than one tile.
                ids = np.linspace(0, width - 1, len(masses), dtype=np.int64)
                logits[ids] = head
                logits = np.add(logits, np.float32(shift), dtype=np.float32)
                rows.append(
                    {
                        "name": f"softmax-{width}-{name}-shift{index}",
                        "family": "production_softmax",
                        "logits": logits,
                        "cutoff_token": int(ids[token]),
                        "shift": shift,
                        "fixture": name,
                        "temperature": 1.0,
                    }
                )
    return rows


def validate_probabilities(probabilities: npt.NDArray[Any]) -> npt.NDArray[Any]:
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.ndim != 1
        or not p.size
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.isclose(math.fsum(p.tolist()), 1.0, rtol=0, atol=TOLERANCE)
    ):
        raise ValueError("invalid saved softmax/probability row")
    return p


def threshold_neighbors(probabilities: npt.NDArray[Any], cutoff_token: int) -> tuple[float, ...]:
    p = validate_probabilities(probabilities)
    mass = math.fsum(p[p > p[cutoff_token]].tolist())
    center = np.float32(mass)
    result = tuple(
        float(value)
        for value in (
            np.nextafter(center, np.float32(0)),
            center,
            np.nextafter(center, np.float32(1)),
        )
    )
    if not all(0 < value < 1 for value in result) or len(set(result)) != 3:
        raise ValueError("declared boundary does not have three interior FP32 thresholds")
    return result


def threshold_reference(
    probabilities: npt.NDArray[Any], top_p: float, *, relative: bool = False
) -> npt.NDArray[Any]:
    """Grouped strict-greater oracle, avoiding a quadratic dense-vocabulary loop.

    The finite fixtures have <=41 unique FP32 values. Multiplication by their
    integer counts is exact in FP64; fsum retains an accurate greater-group sum.
    Relative mode denotes ideal normalization by the actual row mass, not AIR's
    particular FP32 reduction. Neither the input nor the absolute oracle changes.
    """
    p = validate_probabilities(probabilities)
    if not math.isfinite(top_p) or not 0 < top_p < 1:
        raise ValueError("require an interior top-p threshold")
    values, counts = np.unique(p, return_counts=True)
    if len(values) > 64:
        raise ValueError("row exceeds this frozen grouped-reference scope")
    threshold = top_p * math.fsum(p.tolist()) if relative else top_p
    keep = np.zeros(p.shape, dtype=bool)
    greater_terms: list[float] = []
    for value, count in zip(values[::-1], counts[::-1], strict=True):
        if value > 0 and math.fsum(greater_terms) < threshold:
            keep[p == value] = True
        greater_terms.append(float(value) * int(count))
    retained = np.where(keep, p, 0.0)
    return retained / math.fsum(retained.tolist())


@functools.cache
def _log_combinations(n: int) -> npt.NDArray[Any]:
    return np.array(
        [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(n + 1)]
    )


def binomial_pvalue(count: int, samples: int, probability: float) -> float:
    """Conservative two-sided equal-tail exact-binomial p-value."""
    if not 0 <= count <= samples or samples <= 0 or not 0 <= probability <= 1:
        raise ValueError("invalid binomial inputs")
    if probability == 0:
        return 1.0 if count == 0 else 0.0
    if probability == 1:
        return 1.0 if count == samples else 0.0
    k = np.arange(samples + 1)
    logs = (
        _log_combinations(samples)
        + k * math.log(probability)
        + (samples - k) * math.log1p(-probability)
    )
    lower = math.fsum(np.exp(logs[: count + 1]).tolist())
    upper = math.fsum(np.exp(logs[count:]).tolist())
    return min(1.0, 2 * min(lower, upper))


def collect_draws(
    torch: Any, sample: Any, probabilities: Any, top_p: float, output: Path, seed: int
) -> npt.NDArray[Any]:
    """Retain raw token IDs, validity flags, and the real CUDA RNG stream."""
    output.mkdir()
    torch.manual_seed(seed)
    progress: dict[str, Any] = {
        "status": "collecting",
        "saved": 0,
        "seed": seed,
        "expected": SAMPLES,
        "chunks": [],
    }
    tokens = np.empty(SAMPLES, dtype=np.int64)
    chunk_size = 256 if probabilities.shape[-1] == MODEL_VOCABULARY else SAMPLES
    try:
        for start in range(0, SAMPLES, chunk_size):
            count = min(chunk_size, SAMPLES - start)
            stem = f"{start:06d}"
            rng_hash = save_arrays(
                output / (stem + "-rng.npz"),
                cuda_rng_state=torch.cuda.get_rng_state().cpu().numpy(),
            )
            progress["active"] = {"start": start, "count": count, "rng_sha256": rng_hash}
            write_json(output / "progress.json", progress)
            ks = torch.full((count,), probabilities.shape[-1], device="cuda", dtype=torch.int32)
            ps = torch.full((count,), top_p, device="cuda", dtype=torch.float32)
            returned, validity = sample(
                probabilities.expand(count, -1).contiguous(),
                ks,
                ps,
                indices=None,
                filter_apply_order="joint",
                deterministic=True,
                generator=None,
                check_nan=False,
                seed=None,
                offset=None,
                return_valid=True,
            )
            values = returned.cpu().numpy().copy()
            flags = np.array([], dtype=bool) if validity is None else validity.cpu().numpy().copy()
            digest = save_arrays(output / (stem + "-tokens.npz"), tokens=values, validity=flags)
            valid = bool(
                values.shape == (count,)
                and values.dtype.kind in "iu"
                and np.all((values >= 0) & (values < probabilities.shape[-1]))
                and flags.shape == (count,)
                and flags.dtype.kind == "b"
                and flags.all()
            )
            progress["chunks"].append({"start": start, "sha256": digest, "valid": valid})
            write_json(output / "progress.json", progress)
            if not valid:
                raise ValueError("native tokens/validity invalid; raw outputs retained")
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
    native: Any,
    probabilities: Any,
    top_p: float,
    token: int,
    output: Path,
    row: dict[str, Any],
    seed: int,
) -> None:
    output.mkdir()
    actual = probabilities.cpu().numpy()[0].copy()
    save_arrays(
        output / "input.npz",
        probabilities=actual,
        top_p=np.float32(top_p),
        cutoff_token=np.int64(token),
    )
    # Save native returns before the reference/normalization checks depend on them.
    ps = torch.full((1,), top_p, device="cuda", dtype=torch.float32)
    captured_tensor = native.top_p_renorm_prob(probabilities, ps)
    captured = captured_tensor.cpu().numpy()[0].copy()
    save_arrays(output / "native-capture.npz", probabilities=captured)
    p = validate_probabilities(actual)
    absolute = threshold_reference(actual, top_p)
    relative = threshold_reference(actual, top_p, relative=True)
    save_arrays(output / "references.npz", absolute=absolute, relative=relative)
    capture = distribution_difference(absolute, captured.astype(np.float64))
    capture["row_sum_error"] = abs(math.fsum(captured.tolist()) - 1.0)
    capture_pass = bool(
        capture["support_equal"]
        and capture["max_absolute_error"] <= TOLERANCE
        and capture["row_sum_error"] <= TOLERANCE
    )
    tokens = collect_draws(
        torch, native.top_k_top_p_sampling_from_probs, probabilities, top_p, output / "chunks", seed
    )
    counts = np.bincount(tokens, minlength=len(actual))
    group = p == p[token]
    event_count = int(counts[group].sum())
    event_probability = math.fsum(absolute[group].tolist()) / math.fsum(absolute.tolist())
    captured_probability = math.fsum(captured[group].tolist())
    # Normalize only the EVENT probability for a finite-precision captured row.
    # The saved capture and the production sampler input remain unchanged.
    captured_probability /= math.fsum(captured.tolist())
    absolute_pvalue = binomial_pvalue(event_count, SAMPLES, event_probability)
    capture_pvalue = binomial_pvalue(event_count, SAMPLES, captured_probability)
    impossible_absolute = int(counts[absolute == 0].sum())
    impossible_capture = int(counts[captured <= 0].sum())
    cutoff = ALPHA / BINOMIAL_COMPARISONS
    row.update(
        status="complete",
        seed=seed,
        top_p=top_p,
        top_k=len(actual),
        cutoff_token=token,
        row_mass_fp64=math.fsum(p.tolist()),
        strict_greater_mass_fp64=math.fsum(p[p > p[token]].tolist()),
        native_capture_absolute=capture,
        native_capture_absolute_passed=capture_pass,
        native_capture_relative=distribution_difference(relative, captured.astype(np.float64)),
        cutoff_event_count=event_count,
        cutoff_event_absolute_probability=event_probability,
        cutoff_event_capture_probability=captured_probability,
        absolute_pvalue=absolute_pvalue,
        capture_pvalue=capture_pvalue,
        impossible_absolute=impossible_absolute,
        impossible_capture=impossible_capture,
        sampler_absolute_event_passed=absolute_pvalue >= cutoff and impossible_absolute == 0,
        sampler_capture_event_passed=capture_pvalue >= cutoff and impossible_capture == 0,
        result_sha256=save_arrays(output / "result.npz", counts=counts, tokens=tokens),
    )
    write_json(output / "result.json", row)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != EVALUATIONS or any(row.get("status") != "complete" for row in rows):
        raise ValueError("incomplete frozen cutoff collection")
    result = {}
    for family in ("direct_unit", "direct_scaled", "production_softmax"):
        selected = [row for row in rows if row["family"] == family]
        absolute_witnesses = [
            row["name"] for row in selected if not row["native_capture_absolute_passed"]
        ]
        sampler_witnesses = [
            row["name"] for row in selected if not row["sampler_capture_event_passed"]
        ]
        absolute_sampler_witnesses = [
            row["name"] for row in selected if not row["sampler_absolute_event_passed"]
        ]
        result[family] = {
            "evaluations": len(selected),
            "absolute_capture_witnesses": absolute_witnesses,
            "sampler_capture_witnesses": sampler_witnesses,
            "absolute_sampler_event_witnesses": absolute_sampler_witnesses,
            "native_capture_absolute_gate": "failed" if absolute_witnesses else "passed",
            "sampler_absolute_event_gate": "passed"
            if all(row["sampler_absolute_event_passed"] for row in selected)
            else "failed",
            "search_result": "witness_observed"
            if (absolute_witnesses or sampler_witnesses or absolute_sampler_witnesses)
            else "no_witness_in_frozen_panel",
            "engine_attainability_evidence": (
                "production softmax operation on synthetic logits"
                if family == "production_softmax"
                else "none: direct input normalization-contract control"
            ),
            "real_model_logits_observed": False,
        }
    return result


def run(output: Path) -> dict[str, Any]:
    import torch

    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "collecting",
        "full_model_validated": False,
        "samples_per_evaluation": SAMPLES,
        "evaluations_expected": EVALUATIONS,
        "familywise_alpha": ALPHA,
        "binomial_comparisons": BINOMIAL_COMPARISONS,
        "probability_tolerance": TOLERANCE,
        "oracle": "strict greater FP64 sum of actual FP32 input, absolute top_p",
        "direct_input_scope": "normalization-contract diagnostic; not engine attainability",
        "softmax_input_scope": "unmodified production FP32 torch.softmax on synthetic logits",
        "real_model_logits_observed": False,
        "target_config_vocabulary": MODEL_VOCABULARY,
        "target_config_source": "https://huggingface.co/Qwen/Qwen3.8-27B/raw/"
        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json#text_config.vocab_size",
        "resolved_call_options": {
            "top_k": "vocabulary width",
            "top_k_dtype": "int32",
            "top_p_dtype": "float32",
            "filter_apply_order": "joint",
            "deterministic": True,
            "generator": None,
            "seed": None,
            "offset": None,
            "indices": None,
            "check_nan": False,
            "return_valid": True,
            "temperature": 1.0,
        },
        "compiled_binary_identity_verified": False,
        "rows": [],
    }
    write_json(output / "summary.json", report)
    try:
        spec = importlib.util.spec_from_file_location(
            "cutoff_source_archiver", Path(__file__).with_name("sampling_transform_probe.py")
        )
        if spec is None or spec.loader is None:
            raise ValueError("cannot load installed-source archiver")
        archiver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archiver)
        report["sources"] = archiver.pinned_sources(output)
        native = importlib.import_module("sglang.srt.layers.sampler")
        report["native_callables"] = archiver.archive_native_callables(native, output)
        report["installed_cuda_sources"] = archiver.archive_cuda_sources(output)
        flashinfer = importlib.import_module("flashinfer.sampling")
        report["resolved_call_options"]["top_p_renorm_is_deterministic"] = (
            inspect.signature(flashinfer.top_p_renorm_probs).parameters["is_deterministic"].default
        )
        report["packages"] = {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "flashinfer-python", "sglang-kernel", "sglang")
        }
        report["cuda"] = torch.version.cuda
        report["gpu"] = torch.cuda.get_device_name(0)
        if torch.cuda.device_count() != 1 or "H100" not in report["gpu"]:
            raise ValueError("one H100 is required")
        if report["packages"]["flashinfer-python"] != "0.6.18":
            raise ValueError("wrong FlashInfer version")
        write_json(output / "summary.json", report)
        sources = output / "rows"
        sources.mkdir()

        def perform(
            descriptor: dict[str, Any], probabilities: Any, top_p: float, name: str
        ) -> None:
            row = {"name": name, "family": descriptor["family"], "status": "collecting"}
            report["rows"].append(row)
            write_json(output / "summary.json", report)
            try:
                evaluate(
                    torch,
                    native,
                    probabilities,
                    top_p,
                    descriptor["cutoff_token"],
                    sources / name,
                    row,
                    20261007 + len(report["rows"]) - 1,
                )
            finally:
                if row["status"] != "complete":
                    row["status"] = "failed"
                write_json(output / "summary.json", report)

        for descriptor in direct_rows():
            probabilities = torch.tensor(descriptor["probabilities"], device="cuda")[None, :]
            perform(descriptor, probabilities, descriptor["top_p"], descriptor["name"])
        for descriptor in search_rows():
            directory = sources / descriptor["name"]
            directory.mkdir()
            save_arrays(directory / "logits.npz", logits=descriptor["logits"])
            write_json(
                directory / "case.json",
                {key: value for key, value in descriptor.items() if key != "logits"},
            )
            logits = torch.tensor(descriptor["logits"], device="cuda")[None, :]
            logits.div_(torch.ones((1, 1), device="cuda", dtype=torch.float32))
            logits[:] = torch.softmax(logits, dim=-1)
            probabilities = logits
            actual = probabilities.cpu().numpy()[0].copy()
            save_arrays(directory / "prefilter.npz", probabilities=actual)
            thresholds = threshold_neighbors(actual, descriptor["cutoff_token"])
            write_json(directory / "thresholds.json", {"top_ps": thresholds})
            for index, threshold in enumerate(thresholds):
                perform(
                    descriptor, probabilities, threshold, descriptor["name"] + f"-boundary{index}"
                )
        report["families"] = summarize(report["rows"])
        report["status"] = "diagnostic_collection_complete"
        return report
    finally:
        if report["status"] != "diagnostic_collection_complete":
            report["status"] = "failed"
        write_json(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output)), flush=True)
