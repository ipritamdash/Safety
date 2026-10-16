"""Preregistered isolated Stage A/D selector-q and target-softmax seam diagnosis.

A: actual installed selector_walk_triton, K2/gamma2, explicit FP32 score lattice
[0,log3], predecessor0 [log3,0], predecessor1 [0,log7], unique candidate IDs.
Initial previous0. Lattice/tied × slot0/slot1prefix0/slot1prefix1 gives six contexts.
Inject j/2^24 (j0..2^24-1), endpoints then at most24 batched bisection rounds,
then below/at/above every discovered transition plus endpoints. Archive each
actual GPU query and all stored q lanes. Verify tested monotonicity, prefix IDs
and stored-q invariance. Lattice/tied greedy controls verify first-max one-hot q.
Report every operational injected-grid mass minus stored FP32 q difference.
No tolerance pass, torch.rand-law claim or universal monotonicity proof.

D: all30 immutable native-cutoff logits fixtures: 2048/248320, three families,
five shifts. FP32 only; temp layouts (1),(.7),(1,.7), three rows/request:90 cases.
Call actual installed DSpark SoftmaxTemp.execute and the pinned AR Sampler.forward
temperature-divide/torch.softmax boundary, passively capturing before draws.
AR minimal state bypasses engine construction/TP sync; no model weights or sampler
token draws. Explicit .torch/.flashinfer calls are explanatory controls, never
substituted authoritative results. Missing FlashInfer is unavailable, not a pass.
Report all probability byte/support/mass differences, including complete raw
arrays and difference tensors. This is no histogram or whole-token-law test.

Full fixed input/source/query-rule manifest is saved before launch. Source/hash,
schema/device, immutability/RNG or unexpected-call errors raise with exact partial
evidence; numerical seam findings finish the complete panel. B/C, dense-q buffer,
rejection/residual, full engine, safety and speed are outside scope. Old tests,
oracles and verdicts are untouched. Compiled reference flag contract is four
flags, not an asserted reconstruction of all native Triton/FlashInfer flags.

 MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_selector_probability_probe.py::app.modal_main --approve-spend
Default preflight no spend. 1H100/4CPU/16GiB, MAX_JOBS1,600s work/900s platform,
zero retries/max1container. Old volume read-only; separate new output.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt


def history_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "selector_probability_history_protocol", Path(__file__).with_name("joint_support_probe.py")
    )
    if spec is None or spec.loader is None:
        raise ValueError("cannot load staged artifact protocol")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


history_protocol = history_module()
write_json = history_protocol.write_json
save_arrays = history_protocol.save_arrays
digest = history_protocol.digest
GRID = 2**24
WORK_SECONDS = 600
ROWS_PER_REQUEST = 3
TARGET_CASES = 90
CASE_MANIFEST_SHA256 = "0f3890acc39a2447e6441cae781687c64879e99fd96dd389cd1f412e953a1b39"
LOGIT_MANIFEST_SHA256 = "23cff45d1563fd30844599818e8d18b7e033d791d06d5505f61b8d81c88bf18e"
COMPILER_FLAGS = [
    "-O3",
    "--use_fast_math",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]
SGLANG_PINS = {
    "srt/environ.py": ("2085881c2aa46abd90fc43af6b8f4672a0e3377f18eb2393d165a7a5d9e98a6d"),
    "kernels/ops/speculative/dspark/dispatch.py": (
        "8baa09b85ad97aae209b55f40271bdd4168a2b889247dd5aaa6a7dd1e0d1772d"
    ),
    "srt/utils/async_probe.py": (
        "2039885b9b4958b2a9fad89106138751615a7906df22a67ea11277be1b133c95"
    ),
    "kernels/ops/speculative/dflash.py": (
        "21f11619531f493bbe9f71d465912ca707f2d722991832e446ff65aecb40528c"
    ),
    "kernels/ops/speculative/dspark/dspark_accept.py": (
        "1480fec7496edf7cd8fb3e89ceea2b1d4274a6057babac5c23eb1344217c1232"
    ),
    "srt/layers/sampler.py": ("b6d167b390e0c2b0cc65af9207a98b8295e9ad800691ddd819b9ac1f9eac4050"),
    "srt/models/dflash.py": ("10cba6aeac6986537114a7cc26df296d308e45c849c18f690d451bf63a9c4871"),
    "srt/speculative/dflash_worker_v2.py": (
        "99a44f45747a2cfc69423193cf8d2745c9a4ac320e3c200e37fe46395208f91f"
    ),
    "kernels/ops/speculative/reject_sampling.py": (
        "693a82df61172b330d8cfdb2dfface9e505b883a38a1e59106bf710e38390cb7"
    ),
}
FLASHINFER_PINS = {
    "utils.py": "6cb8ebcc25eb65521808bf40a8aaf0c5a868827283955867ae382ad7ec773815",
    "api_logging.py": "0302b4ff890c9d0de9c91f340794d8805b68b467690fe3fbec3dfb29f05720ad",
    "sampling.py": ("ee6e2521028064620fb7def8a28da30112d2d633deec73437a3770aca4e24ac4"),
    "jit/sampling.py": ("82208d829c924ee74e4e4ddba06db9d97fd7f42fb753b42b3503f5d8e0a844a8"),
    "data/include/flashinfer/sampling.cuh": (
        "8ae12bc1efdacd508040a30b06e19bc1b38ab1adb7214ef1599e0f354149a73b"
    ),
    "data/csrc/sampling.cu": ("146e486703c541da80e53136f329728df1756f18dcd453ef26e8e4a81af73b9b"),
    "data/csrc/renorm.cu": ("8bad76a1b09f6aecafe5dd38c9e16ce6d53dd0e679b41dcf5d98b66afeb97211"),
    "data/csrc/flashinfer_sampling_binding.cu": (
        "77b3ac8aa75181a6a77ee990bacfba89e3c00a11e5e94a572fad58ded62fa957"
    ),
}


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def bits(values: Any) -> Any:
    return np.asarray(values, np.float32).view(np.uint32)


def unchanged(before: npt.NDArray[Any], after: npt.NDArray[Any]) -> bool:
    return bool(
        before.shape == after.shape
        and before.dtype == after.dtype
        and before.tobytes() == after.tobytes()
    )


def logit_names() -> list[str]:
    return [
        f"softmax-{width}-{family}-shift{shift}"
        for width in (2048, 248320)
        for family in ("binary-sparse", "binary-finite", "descending-finite")
        for shift in range(5)
    ]


def load_logits(root: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    files, rows = {}, []
    for name in logit_names():
        directory = root / name
        for leaf in ("logits.npz", "case.json"):
            path = history_protocol.regular_file(directory / leaf, root)
            files[path.relative_to(root).as_posix()] = digest(path)
        stored = history_protocol.read_arrays(directory / "logits.npz", {"logits"})
        logits = stored["logits"]
        original = json.loads((directory / "case.json").read_text())
        width = int(name.split("-")[1])
        if (
            logits.dtype != np.float32
            or logits.shape != (width,)
            or not logits.flags.c_contiguous
            or np.isnan(logits).any()
            or np.isposinf(logits).any()
            or not np.isfinite(logits).any()
            or original.get("name") != name
            or original.get("family") != "production_softmax"
            or original.get("temperature") != 1.0
            or not 0 <= original["cutoff_token"] < width
        ):
            raise ValueError("invalid archived logit fixture: " + name)
        logits.flags.writeable = False
        rows.append(
            {
                "name": name,
                "logits": logits,
                "directory": directory,
                "cutoff_token": original["cutoff_token"],
                "original": original,
            }
        )
    if canonical_hash(files) != LOGIT_MANIFEST_SHA256:
        raise ValueError("immutable 60-file logits manifest differs")
    return files, rows


def selector_fixture(kind: str) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    candidates = np.asarray([[11, 29], [41, 53]], np.int64)
    if kind == "lattice":
        l3, l7 = np.float32(math.log(3)), np.float32(math.log(7))
        scores = np.asarray([[[0.0, l3], [l3, 0.0]], [[l3, 0.0], [0.0, l7]]], np.float32)
    elif kind == "tied":
        scores = np.zeros((2, 2, 2), np.float32)
    else:
        raise ValueError("unknown frozen selector fixture")
    return candidates, scores


def selector_contexts() -> list[dict[str, Any]]:
    return [
        {"id": kind + "-" + label, "kind": kind, "slot": slot, "prefix": prefix}
        for kind in ("lattice", "tied")
        for label, slot, prefix in (
            ("slot0", 0, None),
            ("slot1-prefix0", 1, 0),
            ("slot1-prefix1", 1, 1),
        )
    ]


def manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    selector = []
    for kind in ("lattice", "tied"):
        candidates, scores = selector_fixture(kind)
        selector.append(
            {
                "kind": kind,
                "candidate_ids": candidates.tolist(),
                "scores_bits": bits(scores).tolist(),
                "temperature_bits": int(bits(1.0)),
            }
        )
    targets = []
    for row in rows:
        for temperatures in ((1.0,), (0.7,), (1.0, 0.7)):
            targets.append(
                {
                    "id": row["name"] + "-t" + "_".join(str(t) for t in temperatures),
                    "source": row["name"],
                    "logit_bytes_sha256": hashlib.sha256(row["logits"].tobytes()).hexdigest(),
                    "vocab_size": row["logits"].size,
                    "dtype": "float32",
                    "temperature_bits": bits(temperatures).tolist(),
                    "rows_per_request": ROWS_PER_REQUEST,
                    "batch_size": len(temperatures),
                    "cutoff_token": row["cutoff_token"],
                }
            )
    if len(targets) != TARGET_CASES:
        raise ValueError("the complete 90-case target seam panel is required")
    return {
        "stageA": {
            "fixtures": selector,
            "contexts": selector_contexts(),
            "K": 2,
            "gamma": 2,
            "initial_previous": 0,
            "grid_denominator": GRID,
            "grid_j_min": 0,
            "grid_j_max": GRID - 1,
            "max_bisection_rounds": 24,
            "midpoint": "floor((low+high)/2)",
            "initial_known_endpoints": [0, GRID - 1],
            "interior_search_bounds": [1, GRID - 1],
            "update": "lane1 => high=mid; lane0 => low=mid+1",
            "boundary_queries": "endpoints and valid transition-1/transition/transition+1",
            "greedy_controls": ["lattice", "tied"],
            "law_scope": "injected FP32 uniform grid",
        },
        "stageD": targets,
        "source_pins": {"sglang": SGLANG_PINS, "flashinfer": FLASHINFER_PINS},
        "source_artifacts": {
            "sglang_revision": "e00930c5489053f26d86b179cee0d087f846acbb",
            "direct_helpers_base_url": (
                "https://raw.githubusercontent.com/sgl-project/sglang/"
                "e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/"
            ),
            "selector": "runs/online-sampling/selector_pinned.txt",
            "DSpark": "runs/online-sampling/dspark_accept_pinned.txt",
            "AR": (
                "runs/upstream-engine/"
                "e00930c5489053f26d86b179cee0d087f846acbb/srt/layers/sampler.py"
            ),
            "FlashInfer": "runs/astra-sampling-design/pinned_flashinfer_sampling.py",
            "history": "kernel-results/20261003-211646-2f9aaad8/evidence/rows",
            "history_files_sha256": LOGIT_MANIFEST_SHA256,
        },
        "reviewed_reference_flags": COMPILER_FLAGS,
        "runtime_flags": {
            "tp": 1,
            "graphs": False,
            "overlap": False,
            "mixed": False,
            "min_p": 0.0,
            "penalties": False,
            "logit_adjustments": False,
            "threshold_single": 1.0,
            "threshold_acc": 1.0,
            "verify_cutoffs": None,
            "enable_deterministic": False,
            "need_top_k_sampling": False,
            "need_top_p_sampling": False,
            "need_min_p_sampling": False,
            "SGLANG_SANITIZE_NAN_LOGITS": False,
            "SGLANG_ENABLE_ASYNC_ASSERT": False,
            "SGLANG_TRACE_SAMPLER_E2E": False,
            "FLASHINFER_LOGLEVEL": 0,
            "FlashInfer_enable_pdl_argument": None,
            "FlashInfer_enable_pdl_rule": "actual device_support_pdl(cuda:0) with default None",
        },
        "AR_hooks": {
            "preprocess": "actual bound method",
            "sample_from_probs": "capture only, no draws",
            "tp_sync": "no-op component boundary; no distributed engine",
        },
        "probability_differences": "always reported exactly; no tolerance pass",
        "old_verdicts_changed": False,
        "full_token_law": "not established",
        "model_weights": False,
    }


def query_arguments(
    contexts: list[dict[str, Any]], grid_indices: list[int]
) -> dict[str, npt.NDArray[Any]]:
    if len(contexts) != len(grid_indices) or any(
        type(j) is not int or not 0 <= j < GRID for j in grid_indices
    ):
        raise ValueError("invalid explicit uniform-grid query")
    candidates, scores, uniforms = [], [], []
    for context, j in zip(contexts, grid_indices, strict=True):
        candidate, score = selector_fixture(context["kind"])
        candidates.append(candidate)
        scores.append(score)
        uniform = [0.0, 0.0]
        if context["slot"] == 1:
            uniform[0] = 0.0 if context["prefix"] == 0 else (GRID - 1) / GRID
        uniform[context["slot"]] = j / GRID
        uniforms.append(uniform)
    return {
        "candidate_ids": np.asarray(candidates, np.int64),
        "scores": np.asarray(scores, np.float32),
        "uniforms": np.asarray(uniforms, np.float32),
        "temperatures": np.ones(len(contexts), np.float32),
        "greedy_mask": np.zeros(len(contexts), np.bool_),
        "grid_indices": np.asarray(grid_indices, np.int64),
    }


def validate_selector_return(
    arguments: Mapping[str, npt.NDArray[Any]], tokens: npt.NDArray[Any], q: npt.NDArray[Any]
) -> None:
    batch = arguments["candidate_ids"].shape[0]
    if (
        tokens.dtype != np.int64
        or tokens.shape != (batch, 2)
        or q.dtype != np.float32
        or q.shape != (batch, 2, 2)
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or np.any(q > 1)
    ):
        raise ValueError("actual selector output schema differs")
    if not np.all((tokens[:, :, None] == arguments["candidate_ids"]).any(axis=-1)):
        raise ValueError("selector returned ID outside its exact candidate lanes")


def discover_boundaries(
    query: Callable[[list[dict[str, Any]], list[int], str], tuple[Any, Any]], deadline: float
) -> dict[str, Any]:
    contexts = selector_contexts()
    observations: dict[str, list[dict[str, Any]]] = {c["id"]: [] for c in contexts}
    q0: dict[str, npt.NDArray[Any]] = {}
    controls: dict[str, bool] = {c["id"]: True for c in contexts}

    def observe(batch: list[dict[str, Any]], indices: list[int], label: str) -> list[int]:
        if time.monotonic() >= deadline:
            raise TimeoutError("selector work deadline exhausted")
        tokens, q = query(batch, indices, label)
        arguments = query_arguments(batch, indices)
        validate_selector_return(arguments, tokens, q)
        choices = []
        for row, (context, j) in enumerate(zip(batch, indices, strict=True)):
            slot, key = context["slot"], context["id"]
            ids = arguments["candidate_ids"][row, slot]
            choice = int(np.flatnonzero(ids == tokens[row, slot])[0])
            selected_q = q[row, slot].copy()
            if key not in q0:
                q0[key] = selected_q
            controls[key] &= unchanged(q0[key], selected_q)
            if slot == 1:
                controls[key] &= bool(
                    tokens[row, 0] == arguments["candidate_ids"][row, 0, context["prefix"]]
                )
            observations[key].append(
                {
                    "grid_j": j,
                    "uniform_bits": int(bits(j / GRID)),
                    "choice": choice,
                    "token": int(tokens[row, slot]),
                    "q_bits": bits(selected_q).tolist(),
                }
            )
            choices.append(choice)
        return choices

    endpoint_choices = observe(
        contexts * 2, [0] * len(contexts) + [GRID - 1] * len(contexts), "endpoints"
    )
    lower, upper = {}, {}
    for i, c in enumerate(contexts):
        left, right = endpoint_choices[i], endpoint_choices[i + len(contexts)]
        controls[c["id"]] &= left <= right
        lower[c["id"]], upper[c["id"]] = (
            (1, GRID - 1) if left == 0 and right == 1 else (0, 0) if left == 1 else (GRID, GRID)
        )
    for step in range(24):
        active = [c for c in contexts if lower[c["id"]] < upper[c["id"]]]
        if not active:
            break
        indices = [(lower[c["id"]] + upper[c["id"]]) // 2 for c in active]
        choices = observe(active, indices, f"bisect-{step:02d}")
        for c, j, choice in zip(active, indices, choices, strict=True):
            if choice == 1:
                upper[c["id"]] = j
            else:
                lower[c["id"]] = j + 1
    if any(lower[c["id"]] != upper[c["id"]] for c in contexts):
        raise ValueError("bisection exceeded frozen 24-round bound")
    boundary_contexts, boundary_indices = [], []
    for c in contexts:
        transition = lower[c["id"]]
        for j in sorted(
            {j for j in (0, GRID - 1, transition - 1, transition, transition + 1) if 0 <= j < GRID}
        ):
            boundary_contexts.append(c)
            boundary_indices.append(j)
    observe(boundary_contexts, boundary_indices, "boundaries")
    results = []
    for c in contexts:
        key, transition = c["id"], lower[c["id"]]
        recorded = sorted(observations[key], key=lambda row: row["grid_j"])
        monotone = all(
            a["choice"] <= b["choice"] for a, b in zip(recorded, recorded[1:], strict=False)
        )
        boundary = all(row["choice"] == int(row["grid_j"] >= transition) for row in recorded)
        operational = np.asarray([transition / GRID, (GRID - transition) / GRID], np.float64)
        stored = q0[key].astype(np.float64)
        results.append(
            {
                **c,
                "transition_j": transition,
                "tested_monotone": monotone,
                "boundary_choices_consistent": boundary,
                "q_and_prefix_control": bool(controls[key]),
                "stored_q_bits": bits(q0[key]).tolist(),
                "stored_q": stored.tolist(),
                "stored_mass_fp64": math.fsum(stored.tolist()),
                "injected_grid_mass": operational.tolist(),
                "operational_minus_stored": (operational - stored).tolist(),
                "any_exact_mass_difference": not np.array_equal(operational, stored),
                "tested_controls_consistent_with_single_transition": bool(
                    monotone and boundary and controls[key]
                ),
                "grid_mass_assumption": (
                    "single transition throughout unenumerated grid; finite queries do not prove it"
                ),
                "observations": observations[key],
                "full_grid_monotonicity_proven": False,
                "torch_rand_law_validated": False,
            }
        )
    prefix_q = [r for r in results if r["kind"] == "lattice" and r["slot"] == 1]
    conditional = prefix_q[0]["stored_q_bits"] != prefix_q[1]["stored_q_bits"]
    return {
        "contexts": results,
        "conditional_q_changes_with_realized_prefix": conditional,
        "controls_passed": bool(
            conditional
            and all(r["tested_controls_consistent_with_single_transition"] for r in results)
        ),
        "mass_difference_contexts": [r["id"] for r in results if r["any_exact_mass_difference"]],
    }


def probability_difference(a: npt.NDArray[Any], b: npt.NDArray[Any], token: int) -> dict[str, Any]:
    if (
        a.dtype != np.float32
        or b.dtype != np.float32
        or a.shape != b.shape
        or a.ndim != 2
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(a < 0)
        or np.any(b < 0)
        or not (a > 0).any(axis=1).all()
        or not (b > 0).any(axis=1).all()
        or not 0 <= token < a.shape[1]
    ):
        raise ValueError("invalid returned target probability schema")
    delta = b.astype(np.float64) - a.astype(np.float64)
    return {
        "byte_equal": unchanged(a, b),
        "changed_fp32_lanes": int((bits(a) != bits(b)).sum()),
        "support_equal": bool(np.array_equal(a > 0, b > 0)),
        "max_absolute_difference": float(np.max(np.abs(delta))),
        "row_mass_a_fp64": [math.fsum(row.tolist()) for row in a],
        "row_mass_b_fp64": [math.fsum(row.tolist()) for row in b],
        "cutoff_token": token,
        "cutoff_token_mass_a": a[:, token].tolist(),
        "cutoff_token_mass_b": b[:, token].tolist(),
        "tolerance_success": "not defined; every exact difference reported",
    }


def pinned_runtime_sources(output: Path) -> dict[str, Any]:
    evidence = {}
    for package, pins in (("sglang", SGLANG_PINS), ("flashinfer", FLASHINFER_PINS)):
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed package: " + package)
        root = Path(spec.origin).parent
        for relative, expected in pins.items():
            source = root / relative
            destination = output / "runtime-source" / package / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
            actual = digest(source)
            evidence[package + "/" + relative] = {
                "path": str(source),
                "sha256": actual,
                "expected_sha256": expected,
            }
            write_json(output / "runtime-source.json", evidence)
            if actual != expected:
                raise ValueError("installed source mismatch: " + package + "/" + relative)
    return evidence


def callable_locator(function: Any) -> dict[str, Any]:
    original = getattr(function, "fn", function)
    original = inspect.unwrap(original)
    path = inspect.getsourcefile(original)
    if path is None:
        raise ValueError("cannot identify actual installed callable source")
    lines, start = inspect.getsourcelines(original)
    return {
        "module": original.__module__,
        "qualname": original.__qualname__,
        "path": path,
        "start_line": start,
        "end_line": start + len(lines) - 1,
        "source_sha256": hashlib.sha256("".join(lines).encode()).hexdigest(),
    }


def run(history: Path, output: Path, work_seconds: float = WORK_SECONDS) -> dict[str, Any]:
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= WORK_SECONDS:
        raise ValueError("positive work limit cannot exceed 600 seconds")
    if output.resolve().is_relative_to(history.resolve()) or history.resolve().is_relative_to(
        output.resolve()
    ):
        raise ValueError("new output must be separate from immutable history")
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + work_seconds
    report: dict[str, Any] = {
        "status": "collecting",
        "stageA": {"status": "unattempted"},
        "stageD": [
            {"id": name + "-t" + "_".join(str(t) for t in temps), "status": "unattempted"}
            for name in logit_names()
            for temps in ((1.0,), (0.7,), (1.0, 0.7))
        ],
        "full_token_law": "not established",
        "full_model_validated": False,
        "historical_verdicts_changed": False,
        "work_deadline_seconds": work_seconds,
    }
    write_json(output / "summary.json", report)
    try:
        files, rows = load_logits(history)
        frozen = manifest(rows)
        write_json(output / "logit-manifest.json", files)
        write_json(output / "case-manifest.json", frozen)
        report["case_manifest_sha256"] = canonical_hash(frozen)
        if report["case_manifest_sha256"] != CASE_MANIFEST_SHA256:
            raise ValueError("frozen Stage A/D manifest differs from preregistration")
        for relative in files:
            archived = output / "historical-inputs" / relative
            archived.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(history / relative, archived)
            if digest(archived) != files[relative]:
                raise ValueError("archived immutable input bytes differ")
        report["sources"] = pinned_runtime_sources(output)
        torch = importlib.import_module("torch")
        reference = importlib.import_module("specdec_robustness.joint_support_reference")
        if list(reference.CUDA_FLAGS) != COMPILER_FLAGS:
            raise ValueError("reviewed four-flag compiler contract differs")
        report["runtime"] = history_protocol.runtime(torch)
        report["historical_manifest_sha256"] = canonical_hash(files)
        report["reviewed_reference_flags"] = list(reference.CUDA_FLAGS)
        if (
            importlib.metadata.version("sglang") != "0.5.21"
            or importlib.metadata.version("sglang-kernel") != "0.4.7"
        ):
            raise ValueError("installed SGLang package pin differs")
        selector = importlib.import_module("sglang.kernels.ops.speculative.dflash")
        dspark = importlib.import_module("sglang.kernels.ops.speculative.dspark.dspark_accept")
        sampler = importlib.import_module("sglang.srt.layers.sampler")
        fi_sampling = importlib.import_module("flashinfer.sampling")
        fi_logging = importlib.import_module("flashinfer.api_logging")
        report["FlashInfer_runtime_flags"] = {
            "actual_api_logging_level": fi_logging._API_LOG_LEVEL,
            "enable_pdl_argument": None,
            "actual_default_enable_pdl": bool(
                fi_sampling.device_support_pdl(torch.device("cuda", 0))
            ),
        }
        write_json(output / "summary.json", report)
        if report["FlashInfer_runtime_flags"]["actual_api_logging_level"] != 0:
            raise ValueError("actual FlashInfer logging level differs from frozen contract")
        report["runtime"]["packages"].update(
            {
                name: importlib.metadata.version(name)
                for name in ("sglang", "sglang-kernel", "triton")
            }
        )
        report["AR_environment_flags"] = {
            key: getattr(sampler.envs, key).get()
            for key in (
                "SGLANG_SANITIZE_NAN_LOGITS",
                "SGLANG_ENABLE_ASYNC_ASSERT",
                "SGLANG_TRACE_SAMPLER_E2E",
            )
        }
        write_json(output / "summary.json", report)
        if any(report["AR_environment_flags"].values()):
            raise ValueError("actual AR preprocessing flags differ from frozen component contract")
        report["AR_module_flags"] = {
            key: getattr(sampler, key)
            for key in (
                "_is_hip",
                "_use_aiter",
                "_disable_aiter_greedy_sample",
                "SYNC_TOKEN_IDS_ACROSS_TP",
                "SGLANG_RETURN_ORIGINAL_LOGPROB",
            )
        }
        write_json(output / "summary.json", report)
        if report["AR_module_flags"]["_is_hip"] or report["AR_module_flags"]["_use_aiter"]:
            raise ValueError("pinned CUDA AR branch has unexpected accelerator flags")
        callable_sources = {
            "selector": (selector.selector_walk_triton, "sglang/kernels/ops/speculative/dflash.py"),
            "selector_kernel": (
                selector._selector_walk_kernel,
                "sglang/kernels/ops/speculative/dflash.py",
            ),
            "SoftmaxTemp.execute": (
                dspark.SoftmaxTemp.execute,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
            ),
            "SoftmaxTemp.dispatch": (
                dspark.inputs_on_cuda,
                "sglang/kernels/ops/speculative/dspark/dispatch.py",
            ),
            "AR.forward": (sampler.Sampler.forward, "sglang/srt/layers/sampler.py"),
            "AR.preprocess": (sampler.Sampler._preprocess_logits, "sglang/srt/layers/sampler.py"),
            "AR.sanitize": (sampler.sanitize_nan_logits, "sglang/srt/utils/async_probe.py"),
            "FlashInfer.device_support_pdl": (
                fi_sampling.device_support_pdl,
                "flashinfer/utils.py",
            ),
        }
        if dspark._flashinfer_softmax is not None:
            callable_sources["FlashInfer.softmax"] = (
                dspark._flashinfer_softmax,
                "flashinfer/sampling.py",
            )
        report["callables"] = {}
        for name, (function, source) in callable_sources.items():
            located = callable_locator(function)
            report["callables"][name] = located
            write_json(output / "summary.json", report)
            if Path(located["path"]).resolve() != Path(report["sources"][source]["path"]).resolve():
                raise ValueError("actual callable resolves outside reviewed source: " + name)
        write_json(output / "summary.json", report)
        perform_gpu_stages(torch, selector, dspark, sampler, rows, frozen, output, report, deadline)
        if len(report["stageD"]) != TARGET_CASES or any(
            r["status"] != "complete" for r in report["stageD"]
        ):
            raise ValueError("target seam panel incomplete")
        report["status"] = "diagnostic_collection_complete"
        return report
    finally:
        if report["status"] != "diagnostic_collection_complete":
            report["status"] = "failed"
            error = sys.exc_info()[1]
            report["error"] = {"type": type(error).__name__, "message": str(error)}
            with (output / "error.log").open("a") as log:
                traceback.print_exception(error, file=log)
        write_json(output / "summary.json", report)


def perform_gpu_stages(
    torch: Any,
    selector: Any,
    dspark: Any,
    sampler: Any,
    rows: list[dict[str, Any]],
    frozen: dict[str, Any],
    output: Path,
    report: dict[str, Any],
    deadline: float,
) -> None:
    stage_a = output / "stageA"
    stage_a.mkdir()
    report["stageA"]["status"] = "collecting"
    query_records: list[dict[str, Any]] = []

    def selector_call(arguments: dict[str, npt.NDArray[Any]], directory: Path) -> tuple[Any, Any]:
        if time.monotonic() >= deadline:
            raise TimeoutError("work deadline exhausted before actual selector")
        directory.mkdir(parents=True, exist_ok=False)
        save_arrays(directory / "input.npz", arguments)
        tensors = {
            key: torch.tensor(value, device="cuda")
            for key, value in arguments.items()
            if key != "grid_indices"
        }
        rng_before = torch.cuda.get_rng_state().clone()
        save_arrays(directory / "rng-before.npz", {"cuda_rng_state": rng_before.cpu().numpy()})
        with (
            (directory / "call.log").open("a") as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            tokens, q = selector.selector_walk_triton(**tensors)
        returned = {"tokens": tokens.cpu().numpy().copy(), "q": q.cpu().numpy().copy()}
        save_arrays(directory / "returned.npz", returned)
        rng_after = torch.cuda.get_rng_state().clone()
        after = {key: value.cpu().numpy().copy() for key, value in tensors.items()}
        save_arrays(directory / "after.npz", {**after, "rng_after": rng_after.cpu().numpy()})
        contract = {
            key: {
                "device": str(value.device),
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "cuda": value.is_cuda,
            }
            for key, value in (("tokens", tokens), ("q", q))
        }
        write_json(directory / "contract.json", contract)
        if (
            not tokens.is_cuda
            or not q.is_cuda
            or tokens.device != tensors["scores"].device
            or q.device != tensors["scores"].device
        ):
            raise ValueError("actual selector returned tensors on unexpected device")
        if not all(unchanged(arguments[key], value) for key, value in after.items()):
            raise ValueError("actual selector mutated frozen input bytes")
        if not torch.equal(rng_before, rng_after):
            raise ValueError("actual selector unexpectedly consumed default CUDA RNG")
        validate_selector_return(arguments, returned["tokens"], returned["q"])
        return returned["tokens"], returned["q"]

    def query(contexts: list[dict[str, Any]], indices: list[int], label: str) -> tuple[Any, Any]:
        directory = stage_a / "queries" / f"{len(query_records):03d}-{label}"
        record: dict[str, Any] = {
            "label": label,
            "contexts": contexts,
            "grid_indices": indices,
            "directory": str(directory.relative_to(output)),
            "status": "calling",
        }
        query_records.append(record)
        report["stageA"]["queries"] = query_records
        write_json(output / "summary.json", report)
        try:
            tokens, q = selector_call(query_arguments(contexts, indices), directory)
            record["status"] = "complete"
            return tokens, q
        finally:
            if record["status"] != "complete":
                record["status"] = "failed"
                error = sys.exc_info()[1]
                record["error"] = {"type": type(error).__name__, "message": str(error)}
            write_json(output / "summary.json", report)

    try:
        found = discover_boundaries(query, deadline)
        report["stageA"].update(found)
        greedy_results = []
        for kind in ("lattice", "tied"):
            candidates, scores = selector_fixture(kind)
            arguments = {
                "candidate_ids": np.tile(candidates, (2, 1, 1)),
                "scores": np.tile(scores, (2, 1, 1, 1)),
                "uniforms": np.asarray(
                    [[0.0, 0.0], [(GRID - 1) / GRID, (GRID - 1) / GRID]], np.float32
                ),
                "temperatures": np.ones(2, np.float32),
                "greedy_mask": np.ones(2, np.bool_),
            }
            tokens, q = selector_call(arguments, stage_a / ("greedy-" + kind))
            expected_indices = [1, 1] if kind == "lattice" else [0, 0]
            expected_tokens = np.asarray(
                [candidates[slot, lane] for slot, lane in enumerate(expected_indices)]
            )
            expected_q = np.eye(2, dtype=np.float32)[expected_indices]
            greedy_results.append(
                {
                    "kind": kind,
                    "first_max_one_hot_control": bool(
                        np.array_equal(tokens, np.tile(expected_tokens, (2, 1)))
                        and np.array_equal(q, np.tile(expected_q, (2, 1, 1)))
                    ),
                }
            )
        report["stageA"].update(greedy_controls=greedy_results, status="complete")
        report["stageA"]["controls_passed"] &= all(
            r["first_max_one_hot_control"] for r in greedy_results
        )
        write_json(stage_a / "result.json", report["stageA"])
        write_json(output / "summary.json", report)
    finally:
        if report["stageA"]["status"] != "complete":
            report["stageA"]["status"] = "failed"
            error = sys.exc_info()[1]
            report["stageA"]["error"] = {"type": type(error).__name__, "message": str(error)}
        write_json(output / "summary.json", report)

    by_name = {row["name"]: row for row in rows}
    for index, descriptor in enumerate(frozen["stageD"]):
        record = report["stageD"][index]
        directory = output / "stageD" / descriptor["id"]
        directory.mkdir(parents=True, exist_ok=False)
        record["status"] = "collecting"
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError("work deadline exhausted before target seam case")
            row = by_name[descriptor["source"]]
            temperatures = np.asarray(descriptor["temperature_bits"], np.uint32).view(np.float32)
            original = np.tile(row["logits"], (descriptor["batch_size"] * ROWS_PER_REQUEST, 1))
            save_arrays(directory / "input.npz", {"logits": original, "temperatures": temperatures})
            write_json(directory / "case.json", descriptor)
            base = torch.tensor(original, device="cuda", dtype=torch.float32)
            temp = torch.tensor(temperatures, device="cuda", dtype=torch.float32)
            rng_before = torch.cuda.get_rng_state().clone()
            save_arrays(directory / "rng-before.npz", {"cuda_rng_state": rng_before.cpu().numpy()})
            backend_cuda = bool(
                dspark.inputs_on_cuda(
                    logits=base, temperatures=temp, rows_per_request=ROWS_PER_REQUEST
                )
            )
            backend_flashinfer = dspark._flashinfer_softmax is not None
            record["execute_branch"] = (
                "flashinfer"
                if backend_cuda and backend_flashinfer
                else "triton"
                if backend_cuda
                else "torch"
            )
            record["branch_basis"] = {
                "actual_inputs_on_cuda": backend_cuda,
                "actual_flashinfer_binding_available": backend_flashinfer,
                "source_pinned_execute_condition": True,
            }
            write_json(directory / "result.json", record)

            def softmax_call(
                label: str,
                method: Any,
                *,
                base: Any = base,
                temp: Any = temp,
                directory: Path = directory,
                original: npt.NDArray[Any] = original,
                temperatures: npt.NDArray[Any] = temperatures,
                cutoff_token: int = row["cutoff_token"],
            ) -> npt.NDArray[Any]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("work deadline exhausted before target softmax")
                with (
                    (directory / "call.log").open("a") as log,
                    contextlib.redirect_stdout(log),
                    contextlib.redirect_stderr(log),
                ):
                    tensor = method(
                        logits=base, temperatures=temp, rows_per_request=ROWS_PER_REQUEST
                    )
                values: npt.NDArray[Any] = tensor.cpu().numpy().copy()
                save_arrays(directory / (label + ".npz"), {"probabilities": values})
                write_json(
                    directory / (label + "-contract.json"),
                    {
                        "device": str(tensor.device),
                        "dtype": str(tensor.dtype),
                        "shape": list(tensor.shape),
                    },
                )
                after = {
                    "logits_after": base.cpu().numpy().copy(),
                    "temperatures_after": temp.cpu().numpy().copy(),
                }
                save_arrays(directory / (label + "-after.npz"), after)
                if (
                    not tensor.is_cuda
                    or tensor.device != base.device
                    or tensor.dtype != torch.float32
                    or tensor.shape != base.shape
                ):
                    raise ValueError("actual softmax returned unexpected device/dtype")
                if not unchanged(original, after["logits_after"]) or not unchanged(
                    temperatures, after["temperatures_after"]
                ):
                    raise ValueError("actual SoftmaxTemp mutated input bytes")
                probability_difference(values, values, cutoff_token)
                return values

            actual = softmax_call("dspark-execute", dspark.SoftmaxTemp.execute)
            control_torch = softmax_call("dspark-torch-control", dspark.SoftmaxTemp.torch)
            if backend_flashinfer:
                control_flashinfer = softmax_call(
                    "dspark-flashinfer-control", dspark.SoftmaxTemp.flashinfer
                )
                record["flashinfer_control"] = probability_difference(
                    actual, control_flashinfer, row["cutoff_token"]
                )
            else:
                record["flashinfer_control"] = {"status": "unavailable", "substituted": False}
            ar = capture_ar_boundary(torch, sampler, base.clone(), temp, directory)
            after_ar = {
                "logits_after": base.cpu().numpy().copy(),
                "temperatures_after": temp.cpu().numpy().copy(),
            }
            save_arrays(directory / "AR-original-input-after.npz", after_ar)
            if not unchanged(original, after_ar["logits_after"]) or not unchanged(
                temperatures, after_ar["temperatures_after"]
            ):
                raise ValueError("AR component changed shared original inputs")
            record["AR_vs_DSparkexecute"] = probability_difference(ar, actual, row["cutoff_token"])
            record["execute_vs_torch_control"] = probability_difference(
                actual, control_torch, row["cutoff_token"]
            )
            save_arrays(
                directory / "differences.npz",
                {
                    "dspark_minus_AR_fp64": actual.astype(np.float64) - ar.astype(np.float64),
                    "torch_control_minus_execute_fp64": control_torch.astype(np.float64)
                    - actual.astype(np.float64),
                },
            )
            rng_after = torch.cuda.get_rng_state().clone()
            save_arrays(directory / "rng-after.npz", {"cuda_rng_state": rng_after.cpu().numpy()})
            if not torch.equal(rng_before, rng_after):
                raise ValueError("probability component unexpectedly consumed default CUDA RNG")
            if time.monotonic() >= deadline:
                raise TimeoutError("work deadline exhausted after target seam case")
            record["status"] = "complete"
        finally:
            if record["status"] != "complete":
                record["status"] = "failed"
                error = sys.exc_info()[1]
                record["error"] = {"type": type(error).__name__, "message": str(error)}
                with (directory / "call.log").open("a") as log:
                    traceback.print_exception(error, file=log)
            write_json(directory / "result.json", record)
            write_json(output / "summary.json", report)


def capture_ar_boundary(
    torch: Any, sampler: Any, logits: Any, temperatures: Any, directory: Path
) -> npt.NDArray[Any]:
    """Actual bound forward; only capture/draw and TP1 sync hooks are replaced/restored."""
    state = SimpleNamespace(
        rl_on_policy_target=None,
        enable_deterministic=False,
        use_log_softmax_logprob=False,
        use_ascend_backend=False,
        sampling_mask_max_tokens=0,
        tp_sync_group=None,
        cp_sync_group=None,
        output_logprob_processor=None,
    )
    state._preprocess_logits = MethodType(sampler.Sampler._preprocess_logits, state)
    state.forward = MethodType(sampler.Sampler.forward, state)
    original_sample = MethodType(sampler.Sampler._sample_from_probs, state)
    original_sync = MethodType(sampler.Sampler._sync_token_ids_across_tp, state)
    state._sample_from_probs, state._sync_token_ids_across_tp = original_sample, original_sync
    per_row = torch.repeat_interleave(temperatures, ROWS_PER_REQUEST).view(-1, 1)
    per_row_before = per_row.cpu().numpy().copy()
    info = SimpleNamespace(
        is_all_greedy=False,
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=False,
        has_custom_logit_processor=False,
        sampling_mask_batch_indices=None,
        sampling_support_logprobs_capture_indices=None,
        temperatures=per_row,
        grammars=[],
        sampling_seed=None,
    )
    positions = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.int64)
    captured: list[npt.NDArray[Any]] = []
    callback_calls = 0
    sync_calls = []
    metadata = {
        "state_flags": {
            "rl_on_policy_target": None,
            "enable_deterministic": False,
            "use_log_softmax_logprob": False,
            "use_ascend_backend": False,
        },
        "sampling_flags": {
            "all_greedy": False,
            "top_k": False,
            "top_p": False,
            "min_p": False,
            "custom_processor": False,
        },
        "sample_hook": "capture then dummy zero IDs; no draws",
        "sync_hook": "TP1 no-op component scope",
        "hooks_restored": False,
    }
    save_arrays(
        directory / "AR-before.npz",
        {
            "logits": logits.cpu().numpy(),
            "temperatures_per_row": per_row.cpu().numpy(),
            "positions": positions.cpu().numpy(),
        },
    )

    def capture(
        probs: Any, passed_info: Any, passed_positions: Any, simple: bool
    ) -> tuple[Any, None]:
        nonlocal callback_calls
        call_index = callback_calls
        callback_calls += 1
        label = "AR-boundary" if call_index == 0 else f"AR-boundary-unexpected-{call_index:03d}"
        values = probs.cpu().numpy().copy()
        save_arrays(directory / (label + ".npz"), {"probabilities": values})
        write_json(
            directory / (label + "-contract.json"),
            {
                "dtype": str(probs.dtype),
                "device": str(probs.device),
                "shape": list(probs.shape),
                "simple_sampling_case": simple,
            },
        )
        if (
            captured
            or passed_info is not info
            or passed_positions is not positions
            or simple is not True
        ):
            raise ValueError("unexpected actual AR sampling-boundary callback")
        if not probs.is_cuda or probs.dtype != torch.float32 or probs.shape != logits.shape:
            raise ValueError("actual AR probability device/dtype/shape differs")
        captured.append(values)
        return torch.zeros(logits.shape[0], device=logits.device, dtype=torch.int64), None

    def sync(ids: Any, passed_info: Any) -> None:
        sync_calls.append(tuple(ids.shape))
        if (
            passed_info is not info
            or len(sync_calls) != 1
            or tuple(ids.shape) != (logits.shape[0],)
        ):
            raise ValueError("unexpected actual AR TP1 sync callback")

    try:
        state._sample_from_probs, state._sync_token_ids_across_tp = capture, sync
        returned = state.forward(
            SimpleNamespace(next_token_logits=logits), info, False, [], [], positions
        )
        save_arrays(
            directory / "AR-after.npz",
            {
                "logits_after": logits.cpu().numpy(),
                "dummy_returned_ids": returned.cpu().numpy(),
                "temperatures_after": per_row.cpu().numpy(),
            },
        )
        if len(captured) != 1 or len(sync_calls) != 1:
            raise ValueError("actual AR forward did not reach exactly one declared boundary")
        if not unchanged(captured[0], logits.cpu().numpy()):
            raise ValueError("actual AR forward changed captured probabilities afterward")
        if not unchanged(per_row_before, per_row.cpu().numpy()):
            raise ValueError("actual AR forward changed temperature metadata")
        return captured[0]
    finally:
        state._sample_from_probs, state._sync_token_ids_across_tp = original_sample, original_sync
        metadata.update(
            hooks_restored=(
                state._sample_from_probs is original_sample
                and state._sync_token_ids_across_tp is original_sync
            ),
            sample_calls=callback_calls,
            validated_sample_calls=len(captured),
            sync_calls=len(sync_calls),
        )
        write_json(directory / "AR-hook-scope.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=history_protocol.REMOTE_HISTORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-seconds", type=float, default=WORK_SECONDS)
    args = parser.parse_args()
    print(json.dumps(run(args.history, args.output, args.work_seconds)), flush=True)
