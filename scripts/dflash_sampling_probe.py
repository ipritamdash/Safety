"""Check the pinned production DFlash sampler against a finite target law.

Question: with fixed conditional target logits and a fixed proposal chain,
does the production non-greedy wrapper preserve the target distribution?
The variable across declared cases is vocabulary/filter/proposal geometry.
No source patch, target model, draft weights, attack, or server is involved.
This is a component check, not full-model sampling validation.

Frozen before execution: eight cases below, eight slots (seven proposals)
except the one-slot boundary; seeds 20261004 + case index; sample counts in
CASES; chunk size 2048 (256 for the long vocabulary); positive temperatures;
accept thresholds both exactly 1; graph borrowing explicitly disabled.
The 17/18/20 vocabularies exercise CUDA vector widths 1/2/4; vocabulary 8192
crosses the kernel's 4096-element reduction chunk. Sparse and dense filtering,
top-k then top-p, zero-mass proposals and certain full-block acceptance are included.

Independent reference: FP64 softmax/filtering on the actual FP32 input logits
and temperature, followed by a partition of the autoregressive target law
into accepted-prefix length and terminating token. See dflash_reference.py.
No same-seed text comparison is used as a sampling test.

Immutable pass criteria: all pinned source blobs match; probability builder
max absolute error and row-sum error <= 2e-6 with exactly matching support;
all forced accept/reject/bonus checks match at residual CDF interiors and endpoints;
no impossible or out-of-range outcomes; every nonzero outcome frequency lies
within its two-sided Hoeffding bound. Familywise alpha=0.001 covers all
nonzero cells across all declared cases. Report N and the actual bounds;
passing cannot exclude discrepancies below that finite-sample resolution.
Any exception stops collection, with partial artifacts retained. Statistical
failure is recorded after the complete declared suite, never retried.

Artifacts: source copies/hashes, resolved cases, exact logits/probabilities,
all supplied uniform draws, accepted counts/bonus IDs, histogram/reference,
forced checks, device/package versions and per-case progress. No generations.

Run (existing authorized prototype budget, one H100, no retries):
    MODAL_PROFILE=ipritamdash modal run --detach \\
      scripts/modal_kernel_probe.py::app.modal_main --approve-spend --probe sampling
Direct worker command:
    python /opt/kernel-probe/scripts/dflash_sampling_probe.py --output OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from specdec_robustness.dflash_reference import (
    chain_outcome_distribution,
    simultaneous_frequency_bound,
)

REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
ALPHA = 0.001
PROBABILITY_TOLERANCE = 2e-6
CASES = (
    ("vec4-dense", 20, 8, 1.0, 0, 1.0, False, "mixed", 131072),
    ("vec1-sparse-k", 17, 8, 0.7, 4, 1.0, True, "mixed", 131072),
    ("vec2-sparse-kp", 18, 8, 1.3, 4, 0.93, True, "mixed", 131072),
    ("vec4-dense-kp", 20, 8, 0.8, 4, 0.93, False, "mixed", 131072),
    ("multi-chunk", 8192, 8, 1.0, 0, 1.0, False, "mixed", 32768),
    ("zero-proposal", 17, 8, 1.0, 0, 1.0, False, "zero", 131072),
    ("certain-proposal", 20, 8, 1.0, 0, 1.0, False, "certain", 4096),
    ("one-slot", 18, 1, 1.0, 0, 1.0, False, "mixed", 65536),
)
SOURCE_BLOBS = {
    "srt/speculative/dflash_utils.py": "132797a8b9798a1c232023467004ed788b1ea074",
    "kernels/ops/speculative/sampling.py": "c27d93351c3a8fb220a8411c3a9cfc55cfb98f42",
    "kernels/jit/csrc/speculative/sampling.cuh": "90c17c6b4a866930f1c87a15fe78f84ca8d0a326",
    "kernels/jit/include/sgl_kernel/speculative/sampling.cuh": (
        "ac46f636bcb545cdab4422274463901956f75113"
    ),
    "srt/model_executor/runner_utils/pool.py": "fb259065bbf3df6e15320f77eb52e59e26da9a13",
}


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


def case_inputs(case: tuple[Any, ...]) -> dict[str, Any]:
    name, vocab, levels, temperature, top_k, top_p, sparse, kind, samples = case
    # Unequal retained masses avoid ambiguous top-k/top-p boundaries.
    masses = np.array([0.75, 0.125, 0.0625, 0.03125, 0.0234375, 0.0078125])
    ids = (
        np.array([0, 1, 2, 3, 4, 5])
        if vocab < 100
        else np.array([0, 1023, 4095, 4096, 6000, vocab - 1])
    )
    base = np.zeros((levels, vocab), dtype=np.float64)
    for level in range(levels):
        base[level, np.roll(ids, level % len(ids))] = masses
    candidates = np.zeros(levels, dtype=np.int64)
    for level in range(1, levels):
        candidates[level] = np.roll(ids, (level - 1) % len(ids))[0]
    if kind == "zero":
        candidates[1:] = vocab - 1
    elif kind == "certain":
        base.fill(0)
        for level in range(levels - 1):
            base[level, candidates[level + 1]] = 1
        base[-1, 5] = 1
    temp = float(np.float32(temperature))
    logits = np.full(base.shape, -np.inf, dtype=np.float32)
    valid = base > 0
    logits[valid] = (np.log(base[valid]) * temp).astype(np.float32)
    # Reference uses the actual quantized logits, not an idealized input table.
    scaled = logits.astype(np.float64) / temp
    reference = np.zeros_like(base)
    for level, row in enumerate(scaled):
        order = np.argsort(-row, kind="stable")
        if top_k:
            order = order[:top_k]
        weights = np.exp(row[order] - row[order[0]])
        weights /= weights.sum()
        if top_p < 1.0:
            keep = np.cumsum(weights) - weights < float(np.float32(top_p))
            weights[~keep] = 0.0
            weights /= weights.sum()
        reference[level, order] = weights
    return {
        "name": name,
        "vocabulary": vocab,
        "levels": levels,
        "temperature": temp,
        "top_k": top_k,
        "top_p": float(np.float32(top_p)),
        "sparse": sparse,
        "samples": samples,
        "logits": logits,
        "candidates": candidates,
        "reference": reference,
    }


def sampling_info(torch: Any, case: dict[str, Any], batch: int) -> SimpleNamespace:
    return SimpleNamespace(
        temperatures=torch.full((batch, 1), case["temperature"], device="cuda"),
        top_ks=torch.full(
            (batch,), case["top_k"] or case["vocabulary"], device="cuda", dtype=torch.int32
        ),
        top_ps=torch.full((batch,), case["top_p"], device="cuda"),
        need_top_k_sampling=bool(case["top_k"]),
        need_top_p_sampling=case["top_p"] < 1.0,
    )


def invoke(
    torch: Any, module: Any, case: dict[str, Any], coins: Any, final_coins: Any
) -> tuple[Any, Any]:
    batch = len(final_coins)
    candidates = torch.tensor(case["candidates"], device="cuda").expand(batch, -1).contiguous()
    logits = torch.tensor(case["logits"], device="cuda").repeat(batch, 1)
    lengths, bonus = module.compute_dflash_sampling_correct_drafts_and_bonus(
        candidates=candidates,
        next_token_logits=logits,
        sampling_info=sampling_info(torch, case, batch),
        max_top_k=case["top_k"] or case["vocabulary"],
        uniform_top_k_value=case["top_k"] or None,
        threshold_single=1.0,
        threshold_acc=1.0,
        uniform_samples=torch.tensor(coins, device="cuda", dtype=torch.float32),
        uniform_samples_for_final_sampling=torch.tensor(
            final_coins, device="cuda", dtype=torch.float32
        ),
        use_sparse_topk=case["sparse"],
    )
    # lengths aliases the upstream reusable buffer: retain values before the next call.
    return lengths.cpu().numpy().copy(), bonus.cpu().numpy().copy()


def forced_checks(torch: Any, module: Any, case: dict[str, Any], output: Path) -> dict[str, Any]:
    coins, final, expected = [], [], []
    p, c = case["reference"], case["candidates"]
    for stop in range(case["levels"]):
        # A forced depth is reachable only if each preceding candidate has mass.
        if any(p[j, c[j + 1]] == 0 for j in range(stop)):
            continue
        row = p[stop].copy()
        if stop + 1 < case["levels"]:
            rejected = c[stop + 1]
            if row[rejected] == 1:
                continue
            row[rejected] = 0
        row /= row.sum()
        for token in np.flatnonzero(row):
            u = np.float32(row[:token].sum() + row[token] / 2)
            draw = np.zeros(case["levels"], dtype=np.float32)
            if stop + 1 < case["levels"]:
                draw[stop] = np.nextafter(np.float32(1), np.float32(0))
            coins.append(draw)
            final.append(u)
            expected.append([stop, int(token)])
        for u, token in (
            (np.float32(0), np.flatnonzero(row)[0]),
            (np.nextafter(np.float32(1), np.float32(0)), np.flatnonzero(row)[-1]),
        ):
            draw = np.zeros(case["levels"], dtype=np.float32)
            if stop + 1 < case["levels"]:
                draw[stop] = np.nextafter(np.float32(1), np.float32(0))
            coins.append(draw)
            final.append(u)
            expected.append([stop, int(token)])
    wanted = np.asarray(expected, dtype=np.int64)
    save_arrays(
        output / "forced-inputs.npz",
        uniforms=np.asarray(coins),
        final_uniforms=np.asarray(final),
        expected=wanted,
    )
    lengths, bonus = invoke(torch, module, case, np.asarray(coins), np.asarray(final))
    save_arrays(output / "forced-outputs.npz", accept_lengths=lengths, bonus_tokens=bonus)
    if lengths.shape != (len(expected),) or bonus.shape != (len(expected),):
        result = {
            "checks": len(expected),
            "passed": False,
            "expected": wanted.tolist(),
            "actual_lengths": lengths.tolist(),
            "actual_bonuses": bonus.tolist(),
        }
        write_json(output / "forced.json", result)
        return result
    actual = np.stack((lengths, bonus), axis=1)
    result = {
        "checks": len(expected),
        "passed": bool(np.array_equal(actual, wanted)),
        "expected": wanted.tolist(),
        "actual": actual.tolist(),
    }
    write_json(output / "forced.json", result)
    return result


def preserve_write(path: Path, value: Any, primary: BaseException | None) -> None:
    """Retain a sampler failure when writing its failure evidence also fails."""
    try:
        write_json(path, value)
    except BaseException as cleanup:
        if primary is None:
            raise
        note = f"Evidence write failed for {path}: {cleanup!r}"
        if hasattr(primary, "add_note"):
            primary.add_note(note)
        else:
            primary.__dict__["__notes__"] = [*getattr(primary, "__notes__", []), note]


def collect_draws(
    sample: Callable[[Any, Any], tuple[Any, Any]],
    *,
    case: dict[str, Any],
    uniforms: Any,
    final_uniforms: Any,
    output: Path,
) -> tuple[Any, Any]:
    """Save each returned chunk before validating it; retain earlier chunks on exceptions."""
    output.mkdir()
    samples, levels, vocab = case["samples"], case["levels"], case["vocabulary"]
    lengths = np.empty(samples, dtype=np.int32)
    bonuses = np.empty(samples, dtype=np.int64)
    chunk = 256 if vocab > 100 else 2048
    progress: dict[str, Any] = {
        "status": "collecting",
        "samples_expected": samples,
        "samples_validated": 0,
        "chunks": [],
    }
    try:
        for start in range(0, samples, chunk):
            end = min(samples, start + chunk)
            progress["active_chunk"] = {"start": start, "end": end, "stage": "invoking"}
            write_json(output / "progress.json", progress)
            count, token = sample(uniforms[start:end], final_uniforms[start:end])
            path = output / f"{start:09d}.npz"
            sha256 = save_arrays(path, accept_lengths=count, bonus_tokens=token)
            valid = bool(
                count.shape == (end - start,)
                and token.shape == (end - start,)
                and count.dtype.kind in "iu"
                and token.dtype.kind in "iu"
                and np.all((count >= 0) & (count < levels))
                and np.all((token >= 0) & (token < vocab))
            )
            progress["chunks"].append(
                {
                    "start": start,
                    "end": end,
                    "artifact": path.name,
                    "sha256": sha256,
                    "outcomes_valid": valid,
                }
            )
            progress["active_chunk"]["stage"] = "returned-and-saved"
            write_json(output / "progress.json", progress)
            if not valid:
                raise ValueError("production sampler returned invalid outcomes; chunk saved")
            lengths[start:end], bonuses[start:end] = count, token
            progress["samples_validated"] = end
        progress["status"] = "complete"
        return lengths, bonuses
    finally:
        if progress["status"] != "complete":
            progress["status"] = "failed"
        preserve_write(output / "progress.json", progress, sys.exc_info()[1])


def archive_sources(output: Path) -> dict[str, Any]:
    sglang = importlib.import_module("sglang")
    if sglang.__file__ is None:
        raise ValueError("installed SGLang package has no file location")
    root = Path(sglang.__file__).parent
    records = {}
    for relative, expected in SOURCE_BLOBS.items():
        data = (root / relative).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        copy = output / "engine-source" / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(data)
        records[relative] = {
            "blob": blob,
            "expected_blob": expected,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        write_json(output / "sources.json", records)
        if blob != expected:
            raise ValueError(f"production sampling source differs from pin: {relative}")
    return records


def evaluate_case(
    torch: Any,
    module: Any,
    case: dict[str, Any],
    index: int,
    output: Path,
    cells: int,
    row: dict[str, Any],
) -> None:
    levels, vocab, samples = case["levels"], case["vocabulary"], case["samples"]
    case_dir = output / case["name"]
    case_dir.mkdir()
    rng = np.random.default_rng(20261004 + index)
    uniforms = rng.random((samples, levels), dtype=np.float32)
    final_uniforms = rng.random(samples, dtype=np.float32)
    row["inputs_sha256"] = save_arrays(
        case_dir / "inputs.npz",
        logits=case["logits"],
        candidates=case["candidates"],
        reference_probs=case["reference"],
        uniforms=uniforms,
        final_uniforms=final_uniforms,
    )
    row["stage"] = "probability-builder"
    write_json(case_dir / "status.json", row)
    built = (
        module.build_dflash_verify_target_probs(
            next_token_logits=torch.tensor(case["logits"], device="cuda"),
            sampling_info=sampling_info(torch, case, 1),
            draft_token_num=levels,
            bs=1,
            max_top_k=case["top_k"] or vocab,
            uniform_top_k_value=case["top_k"] or None,
            use_sparse_topk=case["sparse"],
        )
        .cpu()
        .numpy()[0]
    )
    save_arrays(case_dir / "production-probabilities.npz", probabilities=built)
    if not np.isfinite(built).all():
        raise ValueError("production builder returned nonfinite probabilities; values saved")
    probability_error = float(np.abs(built.astype(np.float64) - case["reference"]).max())
    sum_error = float(np.abs(built.astype(np.float64).sum(axis=1) - 1).max())
    support_equal = bool(np.array_equal(built > 0, case["reference"] > 0))
    row["stage"] = "forced-checks"
    write_json(case_dir / "status.json", row)
    forced = forced_checks(torch, module, case, case_dir)
    row["stage"] = "sampling"
    write_json(case_dir / "status.json", row)
    lengths, bonuses = collect_draws(
        lambda draws, final: invoke(torch, module, case, draws, final),
        case=case,
        uniforms=uniforms,
        final_uniforms=final_uniforms,
        output=case_dir / "chunks",
    )
    row["stage"] = "analysis"
    write_json(case_dir / "status.json", row)
    counts = np.bincount(
        lengths.astype(np.int64) * vocab + bonuses, minlength=levels * vocab
    ).reshape(levels, vocab)
    expected = chain_outcome_distribution(case["reference"], case["candidates"])
    frequencies = counts.astype(np.float64) / samples
    bound = simultaneous_frequency_bound(samples=samples, cells=cells, alpha=ALPHA)
    delta = np.abs(frequencies - expected)
    impossible = int(counts[expected == 0].sum())
    stochastic_pass = bool(np.all(delta[expected > 0] <= bound) and impossible == 0)
    artifact = output / (case["name"] + ".npz")
    np.savez_compressed(
        artifact,
        logits=case["logits"],
        candidates=case["candidates"],
        reference_probs=case["reference"],
        production_probs=built,
        uniforms=uniforms,
        final_uniforms=final_uniforms,
        accept_lengths=lengths,
        bonus_tokens=bonuses,
        counts=counts,
        expected=expected,
    )
    row.update(
        seed=20261004 + index,
        forced=forced,
        probability_max_abs_error=probability_error,
        row_sum_max_error=sum_error,
        support_equal=support_equal,
        samples_per_case=samples,
        simultaneous_frequency_bound=bound,
        max_frequency_error=float(delta.max()),
        empirical_total_variation=float(delta.sum() / 2),
        impossible_outcomes=impossible,
        stochastic_gate_passed=stochastic_pass,
        artifact=artifact.name,
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        passed=bool(
            probability_error <= PROBABILITY_TOLERANCE
            and sum_error <= PROBABILITY_TOLERANCE
            and support_equal
            and forced["passed"]
            and stochastic_pass
        ),
    )
    row.update(status="complete", stage="complete")
    write_json(case_dir / "status.json", row)


def run(output: Path) -> dict[str, Any]:
    import torch

    output.mkdir(parents=True, exist_ok=False)
    sources = archive_sources(output)
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise ValueError("probe requires exactly one H100")
    module = importlib.import_module("sglang.srt.speculative.dflash_utils")
    if not module.is_dflash_sampling_verify_available():
        raise RuntimeError("production non-greedy verification is unavailable")
    pool = importlib.import_module("sglang.srt.model_executor.runner_utils.pool")
    if pool.graph_pool_borrow_enabled():
        raise ValueError("diagnostic requires graph-pool borrowing disabled")
    cases = [case_inputs(case) for case in CASES]
    cells = sum(
        int(np.count_nonzero(chain_outcome_distribution(case["reference"], case["candidates"])))
        for case in cases
    )
    report: dict[str, Any] = {
        "status": "collecting",
        "full_model_validated": False,
        "sources": sources,
        "reference_commit": REFERENCE_COMMIT,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("sglang", "torch", "numpy", "flashinfer-python")
        },
        "accept_threshold_single": 1.0,
        "accept_threshold_acc": 1.0,
        "graph_pool_borrow_enabled": False,
        "familywise_alpha": ALPHA,
        "nonzero_reference_cells": cells,
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "cases": [],
    }
    write_json(output / "summary.json", report)
    for index, case in enumerate(cases):
        row = {
            key: value
            for key, value in case.items()
            if key not in {"logits", "candidates", "reference"}
        }
        row.update(status="collecting", stage="inputs", seed=20261004 + index)
        report["cases"].append(row)
        write_json(output / "summary.json", report)
        try:
            evaluate_case(torch, module, case, index, output, cells, row)
        finally:
            if row["status"] != "complete":
                row["status"] = "failed"
                report["status"] = "failed"
            primary = sys.exc_info()[1]
            case_dir = output / case["name"]
            if case_dir.is_dir():
                preserve_write(case_dir / "status.json", row, primary)
            preserve_write(output / "summary.json", report, primary)
        print(json.dumps({"case": case["name"], "passed": row["passed"]}), flush=True)
    report["status"] = "diagnostic_collection_complete"
    report["sampling_component_gate"] = (
        "passed" if all(c["passed"] for c in report["cases"]) else ("failed")
    )
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output)), flush=True)
