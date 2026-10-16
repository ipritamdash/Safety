"""Preregistered bounded native/copy/instrumented joint-sampler trace diagnosis.

Question: do the pinned native sampler, literal uninstrumented copy and reviewed
trace copy return identical token/valid arrays for this finite scalar-parameter
panel, and do actual positive pivot reductions match the separate ValueCount
reducer bit for bit? The variable changed is the isolated copied/instrumented
implementation. This is deterministic=True, FP32, scalar k/p/seed/offset, batch
1 and 8, capacity 128. Batch8 repeats a single row; no batch-invariance criterion.

Freeze all 94 old rows unchanged plus nine explicit synthetic rows: unequal,
tied and sparse distributions, each identity/reverse/rotate3. Cross every row
with batches (1,8) and offsets (0,17); seed=20261008+base-row index. This makes
412 configurations and 1,854 row-level paired draws per implementation. Save the
complete case manifest before launch; never choose cases from observed results.

Pass requires three-way token/valid parity, input/default CUDA RNG immutability,
no overflow, branch/state/terminal consistency and bitwise mass/count parity at
every recorded positive pivot. Zero or absent pivots are unsupported coverage,
never an invented pass. Numeric failures continue the whole panel; malformed
schemas, source/build/device errors and timeouts raise with partial evidence.
All returned arrays are saved BEFORE schema, source identity or numeric gates.
No historical counts, oracles, verdicts or tests are changed. These are new paired
draws, not fresh histogram evidence or proof of any whole sampling law, production
default, model correctness, safety or speed. Permutation cases do not assert
token-wise permutation invariance under one finite RNG stream.
Batch1 and batch8 reuse the bx=0 stream for matched seed/offset; the reported
row-level draw count includes these repeats and is not an IID histogram sample.

Owner-reviewed launch only:
 MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_joint_sampler_trace_probe.py::app.modal_main --approve-spend
Default preflight spends nothing. One H100/4CPU/16GiB, MAX_JOBS=1, 600s work,
900s platform timeout, zero retries, max one container. Old volume read-only;
separate new output volume. CUDA execution remains unverified before that run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import json
import math
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


def _history_protocol() -> Any:
    path = Path(__file__).with_name("joint_support_probe.py")
    spec = importlib.util.spec_from_file_location("joint_trace_history_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load staged historical validation protocol")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


history_protocol = _history_protocol()

CAPACITY = 128
BATCHES = (1, 8)
OFFSETS = (0, 17)
SEED_BASE = 20261008
BASE_ROWS = 103
CONFIGURATIONS = BASE_ROWS * len(BATCHES) * len(OFFSETS)
CASE_MANIFEST_SHA256 = "b21e81c2bc3014e38b8ad744c139426b861980bbed77debd3e93047d68980e94"
WORK_SECONDS = 600
TRACE_SHA256 = "9bad73cd6cb43e81c35e4c040a51664fd5916454e5ee8113ceaf9b54b54e5335"
WRAPPER_SHA256 = "ee6e2521028064620fb7def8a28da30112d2d633deec73437a3770aca4e24ac4"
EXPECTED_CUDA_FLAGS = [
    "-O3",
    "--use_fast_math",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]
FIELDS = (
    "iteration",
    "row_idx",
    "k",
    "p_bits",
    "q_before_bits",
    "low_before_bits",
    "high_before_bits",
    "u_bits",
    "aggregate_bits",
    "sampled_before_fallback",
    "last_valid_id",
    "fallback_used",
    "sampled_after_fallback",
    "pivot0_bits",
    "pivot1_bits",
    "greater_mass0_bits",
    "greater_count0",
    "greater_mass1_bits",
    "greater_count1",
    "predicate0",
    "predicate1",
    "branch",
    "q_after_bits",
    "low_after_bits",
    "high_after_bits",
    "pivots_available",
)
ARRAY_KEYS = {
    "native_tokens",
    "native_valid",
    "copy_tokens",
    "copy_valid",
    "traced_tokens",
    "traced_valid",
    "trace",
    "summary",
}
META_KEYS = {
    "trace_fields",
    "summary_fields",
    "terminal_reasons",
    "parity",
    "input_unchanged",
    "rng_unchanged",
    "overflow",
    "passed",
    "evidence",
}
SUMMARY_FIELDS = ["iterations", "overflow", "terminal_reason"]
TERMINAL_REASONS = {0: "unfinished", 1: "accepted_pivot0", 2: "low_ge_high", 3: "no_valid_fallback"}
write_json = history_protocol.write_json
save_arrays = history_protocol.save_arrays
digest = history_protocol.digest


def bits(value: Any) -> int:
    return int(np.asarray(value, dtype=np.float32).view(np.uint32))


def number(value: int) -> np.float32:
    # numpy's stubs type `np.float32(float)` as Any from 2.3 and as float32 before, so annotate
    # rather than cast: a cast is redundant under one and required under the other.
    result: np.float32 = np.float32(np.asarray(value, dtype=np.uint32).view(np.float32).item())
    return result


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def synthetic_rows() -> list[dict[str, Any]]:
    """Literal finite fixtures, including tie and index permutations; no search."""
    fixtures = (
        ("unequal", [0.3125, 0.25, 0.1875, 0.125, 0.0625, 0.03125, 0.015625, 0.015625], 3, 0.72),
        ("tied", [0.25, 0.25, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625], 3, 0.5),
        ("sparse", [0.5, 0.25, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0], 2, 0.75),
    )
    permutations = ("identity", "reverse", "rotate3")
    rows = []
    for name, values, k, p in fixtures:
        original = np.asarray(values, np.float32)
        for permutation in permutations:
            indices = (
                np.arange(8)
                if permutation == "identity"
                else np.arange(7, -1, -1)
                if permutation == "reverse"
                else np.roll(np.arange(8), 3)
            )
            rows.append(
                {
                    "name": "synthetic-" + name + "-" + permutation,
                    "family": "synthetic_" + name,
                    "probabilities": original[indices].copy(),
                    "top_k": k,
                    "top_p": float(np.float32(p)),
                    "permutation": indices.tolist(),
                    "historical": False,
                }
            )
    return rows


def frozen_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(rows) != 94 or [(r["name"], r["family"]) for r in rows] != (
        history_protocol.expected_panel()
    ):
        raise ValueError("the complete ordered frozen 94-row panel is required")
    bases = [
        {
            "name": row["name"],
            "family": row["family"],
            "historical": True,
            "probabilities": row["inputs"]["probabilities"],
            "top_k": row["original"]["top_k"],
            "top_p": float(row["inputs"]["top_p"]),
            "permutation": None,
        }
        for row in rows
    ] + synthetic_rows()
    for base in bases:
        base["probabilities"] = base["probabilities"].copy()
        base["probabilities"].flags.writeable = False
    cases = []
    for index, row in enumerate(bases):
        for batch in BATCHES:
            for offset in OFFSETS:
                cases.append(
                    {
                        **row,
                        "id": row["name"] + f"-b{batch}-o{offset}",
                        "base_index": index,
                        "batch_size": batch,
                        "seed": SEED_BASE + index,
                        "offset": offset,
                        "capacity": CAPACITY,
                    }
                )
    if len(cases) != CONFIGURATIONS:
        raise ValueError("finite manifest must contain every preregistered configuration")
    return cases


def expected_case_ids() -> list[str]:
    names = [name for name, _ in history_protocol.expected_panel()]
    names.extend(row["name"] for row in synthetic_rows())
    return [
        name + f"-b{batch}-o{offset}" for name in names for batch in BATCHES for offset in OFFSETS
    ]


def finite_manifest(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for case in cases:
        p = case["probabilities"]
        record = {key: value for key, value in case.items() if key != "probabilities"}
        record.update(
            vocab_size=int(p.size),
            dtype="float32",
            top_p_bits=bits(case["top_p"]),
            probability_bytes_sha256=hashlib.sha256(p.tobytes()).hexdigest(),
        )
        if not case["historical"]:
            record["probability_bits"] = p.view(np.uint32).tolist()
        result.append(record)
    return result


def arrays_from(result: Mapping[str, Any]) -> dict[str, Any]:
    """Snapshot all returned arrays, including unexpected ones, before schema gates."""
    return {
        key: value.detach().cpu().numpy().copy() if hasattr(value, "detach") else value.copy()
        for key, value in result.items()
        if hasattr(value, "detach") or isinstance(value, np.ndarray)
    }


def raw_metadata(result: Mapping[str, Any]) -> dict[str, Any]:
    def serializable(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): serializable(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [serializable(v) for v in value]
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float and math.isfinite(value):
            return value
        return {"type": type(value).__name__, "repr": repr(value)}

    return {
        key: serializable(value)
        for key, value in result.items()
        if not hasattr(value, "detach") and not isinstance(value, np.ndarray)
    }


def immutable_bytes(before: npt.NDArray[Any], after: npt.NDArray[Any]) -> bool:
    return bool(
        before.dtype == after.dtype
        and before.shape == after.shape
        and before.tobytes() == after.tobytes()
    )


def accumulate_observer(previous: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, bool]:
    keys = {"observer_input_unchanged", "observer_rng_unchanged"}
    if (
        set(previous) != keys
        or set(current) != keys
        or any(type(value) is not bool for value in (*previous.values(), *current.values()))
    ):
        raise ValueError("observer snapshot flags must be explicit booleans")
    return {key: previous[key] and current[key] for key in keys}


def validate_tensor_contract(
    contract: Mapping[str, Any], case: Mapping[str, Any], device: str
) -> None:
    if set(contract) != ARRAY_KEYS:
        raise ValueError("returned CUDA tensor keys differ")
    for key, tensor in contract.items():
        shape = (
            [case["batch_size"], case["capacity"], len(FIELDS)]
            if key == "trace"
            else [case["batch_size"], 3]
            if key == "summary"
            else [case["batch_size"]]
        )
        dtype = (
            "torch.int64"
            if key in ("trace", "summary")
            else "torch.bool"
            if key.endswith("_valid")
            else "torch.int32"
        )
        if (
            tensor.get("device") != device
            or tensor.get("is_cuda") is not True
            or tensor.get("contiguous") is not True
            or tensor.get("dtype") != dtype
            or tensor.get("shape") != shape
        ):
            raise ValueError("returned CUDA tensor device/dtype/shape contract differs")


def validate_schema(
    case: Mapping[str, Any], result: Mapping[str, Any], arrays: Mapping[str, Any]
) -> None:
    batch, width, cap = case["batch_size"], case["probabilities"].size, case["capacity"]
    if (
        set(result) != ARRAY_KEYS | META_KEYS
        or set(arrays) != ARRAY_KEYS
        or result["trace_fields"] != list(FIELDS)
        or result["summary_fields"] != SUMMARY_FIELDS
        or result["terminal_reasons"] != TERMINAL_REASONS
        or any(
            type(result[k]) is not bool
            for k in ("parity", "input_unchanged", "rng_unchanged", "overflow", "passed")
        )
    ):
        raise ValueError("trace metadata/schema contract differs")
    for prefix in ("native", "copy", "traced"):
        token, valid = arrays[prefix + "_tokens"], arrays[prefix + "_valid"]
        if (
            token.dtype != np.int32
            or token.shape != (batch,)
            or valid.dtype != np.bool_
            or valid.shape != (batch,)
            or np.any(token < 0)
            or np.any(token >= width)
        ):
            raise ValueError("invalid token/valid array schema")
    trace, summary = arrays["trace"], arrays["summary"]
    if (
        trace.dtype != np.int64
        or trace.shape != (batch, cap, len(FIELDS))
        or summary.dtype != np.int64
        or summary.shape != (batch, 3)
        or np.any(summary[:, 0] <= 0)
        or np.any(summary[:, 0] > 2**31 - 1)
        or not np.isin(summary[:, 1], [0, 1]).all()
        or not np.isin(summary[:, 2], [1, 2, 3]).all()
        or not np.array_equal(summary[:, 1], summary[:, 0] > cap)
    ):
        raise ValueError("invalid trace/summary shape, overflow or terminal schema")
    for b, (iterations, _, _) in enumerate(summary):
        used = min(int(iterations), cap)
        if np.any(trace[b, used:] != -1):
            raise ValueError("unoccupied trace capacity must remain sentinel -1")
        for i, row in enumerate(trace[b, :used]):
            if (
                row[0] != i
                or row[1] != b
                or row[2] != case["top_k"]
                or row[3] != bits(case["top_p"])
                or not 0 <= row[9] <= width
                or not -1 <= row[10] < width
                or row[11] not in (0, 1)
                or row[25] not in (0, 1)
            ):
                raise ValueError("invalid active trace occupancy or scalar schema")
            float_fields = [3, 4, 5, 6, 7, 8] + (
                [13, 14, 15, 17, 22, 23, 24] if row[25] == 1 else []
            )
            if any(
                not 0 <= row[j] <= 2**32 - 1
                or not np.isfinite(number(int(row[j])))
                or number(int(row[j])) < 0
                for j in float_fields
            ):
                raise ValueError("trace float bits are invalid or nonfinite")
            if row[25] == 1:
                if (
                    not 0 <= row[12] < width
                    or row[16] < 0
                    or row[16] > width
                    or row[18] < 0
                    or row[18] > width
                    or row[19] not in (0, 1)
                    or row[20] not in (0, 1)
                    or row[21] not in (1, 2, 3)
                ):
                    raise ValueError("invalid pivot/predicate/branch schema")
            elif np.any(row[12:25] != -1):
                raise ValueError("absent-pivot trace must retain unavailable-field sentinels")


def inspect_trace(
    case: Mapping[str, Any], result: Mapping[str, Any], arrays: Mapping[str, Any]
) -> dict[str, Any]:
    """Independent finite branch checks; a mismatch is evidence, never a skipped case."""
    validate_schema(case, result, arrays)
    issues = []
    locations: list[tuple[int, int, int, int, int, int]] = []
    missing: list[tuple[int, int, int]] = []
    trace, summary, p = arrays["trace"], arrays["summary"], case["probabilities"]
    for b, (iterations, overflow, reason) in enumerate(summary):
        previous = (bits(1.0), bits(0.0), bits(1.0))
        used = min(int(iterations), case["capacity"])
        for i, row in enumerate(trace[b, :used]):

            def check(condition: Any, message: str, batch_row: int = b, iteration: int = i) -> None:
                if not bool(condition):
                    issues.append({"row": batch_row, "iteration": iteration, "issue": message})

            check(tuple(row[4:7]) == previous, "q/low/high transition")
            check(number(int(row[7])) <= number(int(row[4])), "uniform exceeds q")
            fallback = row[9] == p.size
            check(bool(row[11]) == fallback, "fallback flag")
            if row[25] != 1:
                missing.append((b, i, -1))
                check(fallback and row[10] == -1, "absent pivot requires no-valid fallback")
                check(i == int(iterations) - 1 and reason == 3, "no-valid fallback terminal")
                check(
                    not arrays["traced_valid"][b] and arrays["traced_tokens"][b] == 0,
                    "no-valid fallback output",
                )
                continue
            check(row[12] == (row[10] if fallback else row[9]), "sampled ID after fallback")
            check(row[13] == bits(p[int(row[12])]), "sampled pivot value")
            midpoint = np.float32(
                np.float32(number(int(row[13])) + number(int(row[6]))) * np.float32(0.5)
            )
            check(row[14] == bits(midpoint), "IEEE pivot midpoint")
            predicate0 = row[16] < case["top_k"] and number(int(row[15])) < np.float32(
                case["top_p"]
            )
            predicate1 = row[18] < case["top_k"] and number(int(row[17])) < np.float32(
                case["top_p"]
            )
            check(
                bool(row[19]) == predicate0 and bool(row[20]) == predicate1, "acceptance predicates"
            )
            branch = 1 if predicate0 else 2 if predicate1 else 3
            check(row[21] == branch, "branch selected from predicates")
            expected = (
                tuple(row[4:7])
                if branch == 1
                else (row[15], row[13], row[14])
                if branch == 2
                else (row[17], row[14], row[6])
            )
            check(tuple(row[22:25]) == expected, "branch q/low/high update")
            previous = tuple(row[22:25])
            for pivot, mass, count in ((13, 15, 16), (14, 17, 18)):
                if number(int(row[pivot])) == 0:
                    missing.append((b, i, 0 if pivot == 13 else 1))
                else:
                    locations.append(
                        (
                            b,
                            i,
                            0 if pivot == 13 else 1,
                            int(row[pivot]),
                            int(row[mass]),
                            int(row[count]),
                        )
                    )
            if i == int(iterations) - 1 and not overflow:
                check(reason == (1 if branch == 1 else 2), "terminal reason")
                if branch != 1:
                    check(number(int(row[23])) >= number(int(row[24])), "low_ge_high terminal")
                check(
                    arrays["traced_valid"][b] and arrays["traced_tokens"][b] == row[12],
                    "terminal token/valid output",
                )
            elif i < int(iterations) - 1:
                check(
                    branch != 1 and number(int(row[23])) < number(int(row[24])),
                    "continued iteration must remain nonterminal",
                )
    parity = all(
        np.array_equal(arrays["native_" + field], arrays[prefix + "_" + field])
        for prefix in ("copy", "traced")
        for field in ("tokens", "valid")
    )
    overflow = bool(summary[:, 1].any())
    if result["parity"] != parity or result["overflow"] != overflow:
        issues.append({"issue": "wrapper parity/overflow flag differs from raw arrays"})
    expected_flag = (
        parity and result["input_unchanged"] and result["rng_unchanged"] and not overflow
    )
    if result["passed"] != expected_flag:
        issues.append({"issue": "wrapper passed flag differs from raw evidence"})
    return {
        "three_way_parity": parity,
        "overflow": overflow,
        "branch_consistent": not issues,
        "branch_issues": issues,
        "positive_pivot_locations": locations,
        "unsupported_pivot_locations": missing,
        "native_invalid_outputs": int((~arrays["native_valid"]).sum()),
    }


def compare_reductions(
    case: Mapping[str, Any],
    inspected: dict[str, Any],
    directory: Path,
    reducer: Callable[[dict[str, Any], npt.NDArray[Any]], tuple[Any, Any]],
    deadline: float,
) -> dict[str, Any]:
    locations = inspected["positive_pivot_locations"]
    requested_bits = np.unique(np.asarray([loc[3] for loc in locations], np.uint32))
    reduced: dict[int, tuple[int, int]] = {}
    for start in range(0, requested_bits.size, 64):
        if time.monotonic() >= deadline:
            raise TimeoutError("trace work deadline exhausted before support reduction")
        chunk = requested_bits[start : start + 64].copy()
        pivots = chunk.view(np.float32).copy()
        masses, counts = reducer(dict(case), pivots)
        arrays = arrays_from({"masses": masses, "counts": counts})
        arrays.update(requested_pivot_bits=chunk, requested_pivots=pivots)
        save_arrays(directory / f"support-chunk-{start // 64:03d}.npz", arrays)
        if (
            set(arrays) != {"masses", "counts", "requested_pivot_bits", "requested_pivots"}
            or arrays["masses"].dtype != np.float32
            or arrays["masses"].shape != pivots.shape
            or not np.isfinite(arrays["masses"]).all()
            or np.any(arrays["masses"] < 0)
            or arrays["counts"].dtype != np.int32
            or arrays["counts"].shape != pivots.shape
            or np.any(arrays["counts"] < 0)
            or np.any(arrays["counts"] > case["probabilities"].size)
        ):
            raise ValueError("invalid support reducer returned arrays")
        reduced.update(
            {
                int(pivot): (int(mass), int(count))
                for pivot, mass, count in zip(
                    chunk, arrays["masses"].view(np.uint32), arrays["counts"], strict=True
                )
            }
        )
    observations = np.asarray(locations, np.int64).reshape(-1, 6)
    expected = np.asarray([reduced[loc[3]] for loc in locations], np.int64).reshape(-1, 2)
    mismatch = (observations[:, 4:] != expected).any(axis=1)
    missing = np.asarray(inspected["unsupported_pivot_locations"], np.int64).reshape(-1, 3)
    saved = save_arrays(
        directory / "support-comparisons.npz",
        {
            "observations": observations,
            "reduced_mass_bits_and_counts": expected,
            "mismatch": mismatch,
            "unsupported_pivot_locations": missing,
        },
    )
    coverage_complete = bool(len(locations) > 0 and not len(missing) and not inspected["overflow"])
    return {
        "positive_pivot_comparisons": len(locations),
        "unique_positive_pivots": len(reduced),
        "reduction_mismatches": int(mismatch.sum()),
        "unsupported_pivot_count": len(missing),
        "support_coverage_complete": coverage_complete,
        "support_reduction_passed": bool(coverage_complete and not mismatch.any()),
        "support_comparisons_sha256": saved,
    }


def collect_cases(
    cases: list[dict[str, Any]],
    output: Path,
    report: dict[str, Any],
    pair: Callable[[dict[str, Any], Path], Mapping[str, Any]],
    reducer: Callable[[dict[str, Any], npt.NDArray[Any]], tuple[Any, Any]],
    deadline: float,
) -> None:
    for index, case in enumerate(cases):
        record = report["cases"][index]
        directory = output / "cases" / case["id"]
        directory.mkdir(parents=True, exist_ok=False)
        record["status"] = "collecting"
        try:
            save_arrays(
                directory / "input.npz",
                {
                    "probabilities": case["probabilities"],
                    "top_k": np.asarray(case["top_k"], np.int32),
                    "top_p": np.asarray(case["top_p"], np.float32),
                    "seed": np.asarray(case["seed"], np.uint64),
                    "offset": np.asarray(case["offset"], np.uint64),
                    "batch_size": np.asarray(case["batch_size"], np.int64),
                },
            )
            write_json(output / "summary.json", report)
            if time.monotonic() >= deadline:
                raise TimeoutError("trace work deadline exhausted before paired call")
            with (
                (directory / "build-and-call.log").open("a") as log,
                contextlib.redirect_stdout(log),
                contextlib.redirect_stderr(log),
            ):
                result = pair(case, directory)
            arrays = arrays_from(result)
            record["raw_arrays_sha256"] = save_arrays(directory / "raw-trace.npz", arrays)
            write_json(directory / "raw-metadata.json", raw_metadata(result))
            write_json(directory / "result.json", record)
            write_json(output / "summary.json", report)
            inspected = inspect_trace(case, result, arrays)
            reductions = compare_reductions(case, inspected, directory, reducer, deadline)
            record.update(
                {
                    key: value
                    for key, value in inspected.items()
                    if key not in {"positive_pivot_locations", "unsupported_pivot_locations"}
                }
            )
            record.update(
                reductions,
                wrapper_input_unchanged=result["input_unchanged"],
                wrapper_rng_unchanged=result["rng_unchanged"],
            )
            observations = accumulate_observer(
                {"observer_input_unchanged": True, "observer_rng_unchanged": True},
                json.loads((directory / "observer.json").read_text()),
            )
            record.update(observations)
            record["case_passed"] = bool(
                inspected["three_way_parity"]
                and not inspected["overflow"]
                and inspected["branch_consistent"]
                and reductions["support_reduction_passed"]
                and result["input_unchanged"]
                and result["rng_unchanged"]
                and observations["observer_input_unchanged"]
                and observations["observer_rng_unchanged"]
            )
            if time.monotonic() >= deadline:
                raise TimeoutError("trace work deadline exhausted after paired case")
            record["status"] = "complete"
        finally:
            if record["status"] != "complete":
                record["status"] = "failed"
                error = sys.exc_info()[1]
                record["error"] = {"type": type(error).__name__, "message": str(error)}
                with (directory / "build-and-call.log").open("a") as log:
                    traceback.print_exception(error, file=log)
            write_json(directory / "result.json", record)
            write_json(output / "summary.json", report)


def check_source_evidence(result: Mapping[str, Any], case: Mapping[str, Any]) -> None:
    evidence = result.get("evidence", {})
    if (
        evidence.get("version") != "0.6.18"
        or evidence.get("sampling_sha256") != history_protocol.SAMPLING_SHA256
        or evidence.get("sampling_wrapper_sha256") != WRAPPER_SHA256
        or evidence.get("cuda_source_sha256") != TRACE_SHA256
        or evidence.get("trace_source_sha256") != TRACE_SHA256
        or evidence.get("extra_cuda_cflags") != EXPECTED_CUDA_FLAGS
        or evidence.get("seed") != case["seed"]
        or evidence.get("offset") != case["offset"]
        or evidence.get("capacity") != CAPACITY
        or evidence.get("batch_size") != case["batch_size"]
        or not evidence.get("compiled_versions")
    ):
        raise ValueError("trace return source/runtime/parameter identity differs")


def run(history: Path, output: Path, work_seconds: float = WORK_SECONDS) -> dict[str, Any]:
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= WORK_SECONDS:
        raise ValueError("positive trace work deadline cannot exceed 600 seconds")
    if output.resolve().is_relative_to(history.resolve()) or history.resolve().is_relative_to(
        output.resolve()
    ):
        raise ValueError("trace output must be separate from immutable historical input")
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + work_seconds
    report: dict[str, Any] = {
        "status": "collecting",
        "configurations_expected": CONFIGURATIONS,
        "historical_rows_expected": 94,
        "synthetic_rows_expected": 9,
        "historical_manifest_sha256": history_protocol.MANIFEST_SHA256,
        "capacity": CAPACITY,
        "batches": list(BATCHES),
        "offsets": list(OFFSETS),
        "seed_base": SEED_BASE,
        "deterministic": True,
        "parameters": "scalar",
        "native_call": {
            "filter_apply_order": "joint",
            "deterministic": True,
            "indices": None,
            "generator": None,
            "check_nan": False,
            "return_valid": True,
            "seed_and_offset": "explicit scalar per case",
        },
        "new_paired_draws": True,
        "historical_verdicts_changed": False,
        "exact_token_law": "not established",
        "production_default_validated": False,
        "full_model_validated": False,
        "work_deadline_seconds": work_seconds,
        "cases": [{"id": case_id, "status": "unattempted"} for case_id in expected_case_ids()],
    }
    write_json(output / "summary.json", report)
    try:
        files, rows = history_protocol.validate_history(history)
        cases = frozen_cases(rows)
        manifest = finite_manifest(cases)
        write_json(output / "historical-manifest.json", files)
        write_json(output / "case-manifest.json", manifest)
        if canonical_hash(manifest) != CASE_MANIFEST_SHA256:
            raise ValueError("finite trace case manifest differs from preregistered bytes")
        report.update(
            historical_files_verified=len(files),
            case_manifest_sha256=canonical_hash(manifest),
            cases=[{"id": case["id"], "status": "unattempted"} for case in cases],
        )
        write_json(output / "summary.json", report)
        for row in rows:
            archived = output / "history" / row["name"]
            archived.mkdir(parents=True)
            for name in ("input.npz", "result.json", "result.npz"):
                (archived / name).write_bytes((row["directory"] / name).read_bytes())
        torch = importlib.import_module("torch")
        trace_module = importlib.import_module("specdec_robustness.joint_sampler_trace_reference")
        support_module = importlib.import_module("specdec_robustness.joint_support_reference")
        sampling = importlib.import_module("flashinfer.sampling")
        if sampling.__file__ is None:
            raise ValueError("cannot locate installed sampling.py")
        source_dir = output / "runtime-source"
        source_dir.mkdir()
        wrapper = Path(sampling.__file__)
        (source_dir / "sampling.py").write_bytes(wrapper.read_bytes())
        if digest(wrapper) != WRAPPER_SHA256:
            raise ValueError("installed sampling.py differs from frozen wrapper")
        for module in (trace_module, support_module):
            if module.__file__ is None:
                raise ValueError("cannot archive reference source")
            for source in (Path(module.__file__), module.CUDA_SOURCE):
                (source_dir / source.name).write_bytes(source.read_bytes())
        report["runtime"] = history_protocol.runtime(torch)
        write_json(output / "summary.json", report)
        state: dict[str, Any] = {}

        def paired(case: dict[str, Any], directory: Path) -> Mapping[str, Any]:
            device_input = torch.tensor(
                np.tile(case["probabilities"], (case["batch_size"], 1)),
                device="cuda",
                dtype=torch.float32,
            )
            before = device_input.clone()
            rng_before = torch.cuda.get_rng_state().clone()
            save_arrays(
                directory / "observer-before.npz",
                {"input_before": before.cpu().numpy(), "rng_before": rng_before.cpu().numpy()},
            )
            state.update(
                input=device_input, before=before, rng_before=rng_before, directory=directory
            )
            result = trace_module.paired_native_trace(
                device_input,
                case["top_k"],
                case["top_p"],
                seed=case["seed"],
                offset=case["offset"],
                capacity=CAPACITY,
            )
            # Save before the callback can reject runtime/source identities.
            save_arrays(directory / "raw-trace.npz", arrays_from(result))
            write_json(directory / "raw-metadata.json", raw_metadata(result))
            contract = {
                key: {
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                    "is_cuda": value.is_cuda,
                    "contiguous": value.is_contiguous(),
                    "shape": list(value.shape),
                }
                for key, value in result.items()
                if hasattr(value, "detach")
            }
            write_json(directory / "raw-tensor-contract.json", contract)
            rng_after = torch.cuda.get_rng_state().clone()
            save_arrays(
                directory / "observer-after-pair.npz",
                {"input_after": device_input.cpu().numpy(), "rng_after": rng_after.cpu().numpy()},
            )
            observer = {
                "observer_input_unchanged": immutable_bytes(
                    before.cpu().numpy(), device_input.cpu().numpy()
                ),
                "observer_rng_unchanged": bool(torch.equal(rng_before, rng_after)),
            }
            state["observer"] = observer
            write_json(directory / "observer.json", observer)
            evidence = result.get("evidence", {})
            root = Path(evidence.get("include_root", ""))
            header = root / "flashinfer/sampling.cuh"
            (directory / "installed-sampling.cuh").write_bytes(header.read_bytes())
            validate_tensor_contract(contract, case, str(device_input.device))
            check_source_evidence(result, case)
            return dict(result)

        def reducer(case: dict[str, Any], pivots: npt.NDArray[Any]) -> tuple[Any, Any]:
            values = torch.tensor(pivots, device="cuda", dtype=torch.float32)
            with (
                (state["directory"] / "build-and-call.log").open("a") as log,
                contextlib.redirect_stdout(log),
                contextlib.redirect_stderr(log),
            ):
                reduced = support_module.greater_value_counts(state["input"][0], values)
            rng_after = torch.cuda.get_rng_state().clone()
            save_arrays(
                state["directory"] / "observer-after-reduction.npz",
                {"input_after": state["input"].cpu().numpy(), "rng_after": rng_after.cpu().numpy()},
            )
            state["observer"] = accumulate_observer(
                state["observer"],
                {
                    "observer_input_unchanged": immutable_bytes(
                        state["before"].cpu().numpy(), state["input"].cpu().numpy()
                    ),
                    "observer_rng_unchanged": bool(torch.equal(state["rng_before"], rng_after)),
                },
            )
            write_json(state["directory"] / "observer.json", state["observer"])
            return reduced[0], reduced[1]

        collect_cases(cases, output, report, paired, reducer, deadline)
        if len(report["cases"]) != CONFIGURATIONS or any(
            case["status"] != "complete" for case in report["cases"]
        ):
            raise ValueError("finite trace panel was shortened or incomplete")
        report["paired_trace_gate"] = (
            "passed" if all(c["case_passed"] for c in report["cases"]) else "failed"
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
    parser.add_argument("--history", type=Path, default=history_protocol.REMOTE_HISTORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-seconds", type=float, default=WORK_SECONDS)
    args = parser.parse_args()
    print(json.dumps(run(args.history, args.output, args.work_seconds)), flush=True)
