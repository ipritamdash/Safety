"""Paired native-sampler replay through the guarded DFlash verifier replacement.

Question: does the actual patched chain verifier emit the same accepted prefix,
bonus and native calls as independent singleton target sampling, while consuming
exactly the same CUDA RNG stream? This tests the deployed native rule, not an
ideal top-p formula or the earlier failed capture path. No model is loaded.

Frozen panel: widths2047/2048/248320, eight rows each, finite descending logits,
tied rank20 groups, top_k20/top_p.95, unfiltered sentinel1<<30, and three FP32
neighbors of the designated cutoff mass on binary finite-tail logits. Include
forced zero/interior/all-prefix cases and D=1. Replay the hash-pinned Pass00002,
Pass00010, Pass00019 logits_processor tensors from the recorded greedy run under
both k20/p.95 at temperature.7 and unfiltered sampling at temperature1. Synthetic
cases use temperature1. These are component inputs from a greedy
trajectory, not stochastic model trajectories. Total28 cases, eight paired trials
per case; case seed20261011+index. Within each case CUDA RNG advances between
trials; reset only to the paired trial's saved initial state for candidate replay.
No batching draws, rejected-trial retries, parameter search or shrinking panels.

Strict component criteria: unchanged raw logits, candidates and sampling tensors;
equal accepted length/bonus,
complete used draw chains, raw probabilities, native output/validity, and final
RNG bytes for every paired trial; only [1,V] native calls; unchanged native source
hashes; correct return shapes/dtypes; valid in-range native outputs; both original
and patched DFlash blobs guarded. Record mismatches and finish the frozen panel;
protocol/source/native failures stop collection with raw partial evidence.
No tolerance, native-vs-ideal claim, throughput claim or full-model validation.
The earlier filter/capture failures remain failed. Work120s, platform240s, oneH100,
zero retries. Compilation/loading/recording are included in the work deadline.

Run after existing owner budget authorization:
 MODAL_PROFILE=ipritamdash modal run --detach \\
 scripts/modal_kernel_probe.py::app.modal_main --approve-spend --probe native-verifier
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt

REPEATS = 8
EXPECTED_CASES = 28
SLOTS = 8
WIDTHS = (2047, 2048, 248320)
TOP_K_ALL = 1 << 30
NATIVE_KWARGS = {
    "indices": None,
    "filter_apply_order": "joint",
    "deterministic": True,
    "generator": None,
    "check_nan": False,
    "seed": None,
    "offset": None,
    "return_valid": True,
}
HISTORICAL_ROOT = (
    "results/20261003-170852-3f13c7b3/dumps/speculative/"
    "Qwen3_5ForConditionalGeneration/TP0_PP0_Rank0_pid316"
)
HISTORICAL_HASHES = {
    "Pass00002.pt": "27d9f2da9372990a632eb088ef69a1bd10aaa9b4c2a78aae00b84f3b89bee2b3",
    "Pass00010.pt": "35d96776215d3d16ceeb9d0908d4409e1ecb711ffad9ff16b0067b76707c837c",
    "Pass00019.pt": "59f138c6a70ee0b6d928f9c087a39ff24d7a15f7cc103cc117ee35b7fd68ba94",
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


def synthetic_cases() -> list[dict[str, Any]]:
    cases = []
    for width in WIDTHS:
        for kind in (
            "top20-p95",
            "unfiltered",
            "tied-top20",
            "cutoff-lo",
            "cutoff-at",
            "cutoff-hi",
        ):
            logits: np.ndarray[Any, Any] = np.full((SLOTS, width), -20.0, dtype=np.float32)
            if kind.startswith("cutoff"):
                head = np.log(np.array([1.0, 0.5, 0.25, 0.25])).astype(np.float32)
            elif kind == "tied-top20":
                head = np.array([0.0] * 19 + [-0.01] * 4, dtype=np.float32)
            else:
                head = np.log(np.arange(40, 0, -1) / 40.0).astype(np.float32)
            ids: np.ndarray[Any, Any] = np.linspace(0, width - 1, len(head), dtype=np.int64)
            for row in range(SLOTS):
                logits[row, np.roll(ids, row)] = head
            proposals = np.array([0] + [int(np.roll(ids, row)[0]) for row in range(SLOTS - 1)])
            cases.append(
                {
                    "name": f"synthetic-{width}-{kind}",
                    "kind": kind,
                    "logits": logits,
                    "candidates": proposals,
                    "temperature": 1.0,
                    "top_k": TOP_K_ALL
                    if kind == "unfiltered"
                    else (width if kind.startswith("cutoff") else 20),
                    "top_p": 1.0 if kind == "unfiltered" else 0.95,
                    "cutoff_token": int(ids[2]),
                    "input_scope": "finite synthetic logits",
                }
            )
    for accepted in (0, 3, 7):
        logits = np.full((SLOTS, 2048), -1000.0, dtype=np.float32)
        logits[:, 7] = 0.0
        proposals = np.array([0] + [7] * 7, dtype=np.int64)
        if accepted < 7:
            proposals[accepted + 1] = 8
        cases.append(
            {
                "name": f"forced-prefix-{accepted}",
                "kind": "forced",
                "logits": logits,
                "candidates": proposals,
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.95,
                "expected_accept": accepted,
                "input_scope": "finite logits; tails underflow to zero in FP32 softmax",
            }
        )
    cases.append(
        {
            "name": "one-slot",
            "kind": "one-slot",
            "logits": np.zeros((1, 2048), dtype=np.float32),
            "candidates": np.array([0], dtype=np.int64),
            "temperature": 1.0,
            "top_k": TOP_K_ALL,
            "top_p": 1.0,
            "expected_accept": 0,
            "input_scope": "finite synthetic logits",
        }
    )
    return cases


def historical_cases(torch: Any, data_root: Path, output: Path) -> list[dict[str, Any]]:
    cases, sources = [], []
    for name, expected in HISTORICAL_HASHES.items():
        path = data_root / HISTORICAL_ROOT / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("historical dump hash differs: " + name)
        saved = torch.load(str(path), map_location="cpu", weights_only=True)
        tensor = saved["logits_processor"]
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != (SLOTS, WIDTHS[-1]):
            raise ValueError("historical logits shape or dtype differs: " + name)
        logits = tensor.numpy().copy()
        if not np.isfinite(logits).all():
            raise ValueError("historical logits contain nonfinite values")
        sources.append(
            {
                "relative_path": str(Path(HISTORICAL_ROOT) / name),
                "sha256": actual,
                "tensor": "logits_processor",
            }
        )
        for kind in ("top20-p95", "unfiltered"):
            candidates = np.concatenate((np.array([0]), logits[:-1].argmax(axis=1)))
            cases.append(
                {
                    "name": f"historical-{name[:-3]}-{kind}",
                    "kind": kind,
                    "logits": logits.copy(),
                    "candidates": candidates.astype(np.int64),
                    "temperature": 0.7 if kind == "top20-p95" else 1.0,
                    "top_k": 20 if kind == "top20-p95" else TOP_K_ALL,
                    "top_p": 0.95 if kind == "top20-p95" else 1.0,
                    "input_scope": "greedy-trajectory recorded logits; synthetic argmax proposals",
                    "historical_source": sources[-1],
                }
            )
    write_json(output / "historical-sources.json", sources)
    return cases


def sampling_info(torch: Any, case: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        temperatures=torch.tensor([[case["temperature"]]], dtype=torch.float32, device="cuda"),
        top_ks=torch.tensor([case["top_k"]], dtype=torch.int32, device="cuda"),
        top_ps=torch.tensor([case["top_p"]], dtype=torch.float32, device="cuda"),
        min_ps=torch.tensor([0.0], dtype=torch.float32, device="cuda"),
        need_top_k_sampling=case["top_k"] != TOP_K_ALL,
        need_top_p_sampling=case["top_p"] < 1.0,
        need_min_p_sampling=False,
        is_all_greedy=False,
        is_any_greedy=False,
        has_custom_logit_processor=False,
        penalizer_orchestrator=None,
        linear_penalties=None,
        scaling_penalties=None,
        logit_bias=None,
        vocab_mask=None,
        custom_logit_processor=None,
    )


def independent_control(
    torch: Any, native: Any, logits: Any, candidates: Any, info: Any, observe: Any
) -> tuple[int, int]:
    """Independent loop; never calls candidate chain/prefix/transform helpers."""
    for row in range(logits.shape[0]):
        original = logits[row : row + 1]
        probabilities = original.clone()
        probabilities.div_(info.temperatures)
        probabilities[:] = torch.softmax(probabilities, dim=-1)
        before = torch.cuda.get_rng_state().clone()
        route = (
            "flashinfer_joint"
            if (info.need_top_k_sampling or info.need_top_p_sampling)
            else "torch_unfiltered"
        )
        payload = dict(
            row_index=row,
            raw_logits=original,
            probabilities=probabilities,
            top_ks=info.top_ks,
            top_ps=info.top_ps,
            temperature=info.temperatures,
            rng_before=before,
            route=route,
        )
        observe("row_input", payload)
        if route == "flashinfer_joint":
            tokens, valid = native.top_k_top_p_sampling_from_probs(
                probabilities.contiguous(),
                info.top_ks,
                info.top_ps,
                **NATIVE_KWARGS,
            )
            validity_source = "native"
        else:
            tokens = native.sampling_from_probs_torch(
                probabilities, sampling_seed=None, positions=None
            )
            valid, validity_source = None, "unfiltered has no native validity return"
        observe(
            "row_result",
            {
                **payload,
                "tokens": tokens,
                "valid": valid,
                "rng_after": torch.cuda.get_rng_state().clone(),
                "validity_source": validity_source,
            },
        )
        if valid is not None and not bool(valid.all().item()):
            raise ValueError("native control returned invalid output; raw evidence retained")
        if tokens.numel() != 1:
            raise ValueError("native control output must contain one token")
        token = int(tokens.item())
        if not 0 <= token < logits.shape[1]:
            raise ValueError("native control token outside vocabulary")
        if row == logits.shape[0] - 1 or token != int(candidates[0, row + 1].item()):
            return row, token
    raise AssertionError("control exhausted without bonus")


def immutable_inputs(logits: Any, candidates: Any, info: Any) -> dict[str, npt.NDArray[Any]]:
    values = {"logits": logits, "candidates": candidates}
    values.update(
        {name: getattr(info, name) for name in ("temperatures", "top_ks", "top_ps", "min_ps")}
    )
    return {key: value.detach().cpu().numpy().copy() for key, value in values.items()}


def unchanged_inputs(left: dict[str, npt.NDArray[Any]], right: dict[str, npt.NDArray[Any]]) -> bool:
    return left.keys() == right.keys() and all(
        left[key].dtype == right[key].dtype and np.array_equal(left[key], right[key])
        for key in left
    )


class Recorder:
    """Save native raw returns before validating them; deduplicate immutable rows only."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir()
        self.directory = root
        self.rows: list[dict[str, Any]] = []
        self.cached: dict[str, npt.NDArray[Any]] = {}

    def start(self, name: str) -> None:
        self.directory = self.root / name
        self.directory.mkdir()
        self.rows = []

    def observe(self, stage: str, payload: dict[str, Any]) -> None:
        row = int(payload["row_index"])
        arrays = {
            key: value.detach().cpu().numpy().copy()
            for key, value in payload.items()
            if hasattr(value, "detach")
        }
        record = {key: value for key, value in payload.items() if not hasattr(value, "detach")}
        for key in ("raw_logits", "probabilities"):
            value = arrays.pop(key)
            cache_key = f"row-{row}-{key}"
            if cache_key not in self.cached:
                self.cached[cache_key] = value.copy()
                save_arrays(self.root / (cache_key + ".npz"), values=value)
            elif not np.array_equal(self.cached[cache_key], value):
                save_arrays(self.directory / f"{row}-{stage}-{key}-changed.npz", values=value)
                record[key + "_changed"] = True
            record[key + "_sha256"] = hashlib.sha256(value.tobytes()).hexdigest()
            record[key + "_shape"] = list(value.shape)
        record["arrays_sha256"] = save_arrays(self.directory / f"{row}-{stage}.npz", **arrays)
        # Stage-specific array hashes are kept for independent pairing below.
        record["stage"] = stage
        self.rows.append(record)
        write_json(self.directory / "calls.json", self.rows)
        if tuple(payload["probabilities"].shape) != (
            1,
            self.cached[f"row-{row}-probabilities"].shape[-1],
        ):
            raise ValueError("native draw must have singleton row geometry")


def compare_pair(
    before: tuple[int, int],
    after: tuple[int, int],
    control: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    rng_equal: bool,
) -> bool:
    if before != after or not rng_equal or len(control) != len(candidate):
        return False
    # validity_source is explanatory text; only validity tensor evidence defines equality.
    keys = (
        "stage",
        "row_index",
        "route",
        "raw_logits_sha256",
        "probabilities_sha256",
        "raw_logits_shape",
        "probabilities_shape",
        "arrays_sha256",
    )
    return all(
        all(left[key] == right[key] for key in keys)
        for left, right in zip(control, candidate, strict=True)
    )


def run(output: Path, data_root: Path) -> dict[str, Any]:
    import torch

    from specdec_robustness.dflash_native_verifier import (
        NativeRuntime,
        apply_dflash_native_verifier,
        configure_native_runtime,
    )

    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "collecting",
        "full_model_validated": False,
        "repeats_per_case": REPEATS,
        "cases_expected": EXPECTED_CASES,
        "claim": "paired singleton native-rule replay only; no native-vs-ideal validation",
        "earlier_filter_capture_failures_preserved": True,
        "cases": [],
    }
    write_json(output / "summary.json", report)
    active: Recorder | None = None

    def observe(stage: str, payload: dict[str, Any]) -> None:
        if active is None:
            raise ValueError("observer has no active case")
        active.observe(stage, payload)

    try:
        report["gpu"] = torch.cuda.get_device_name(0)
        if torch.cuda.device_count() != 1 or "H100" not in report["gpu"]:
            raise ValueError("exactly one H100 is required")
        report["packages"] = {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "flashinfer-python", "sglang-kernel", "sglang")
        }
        spec = importlib.util.spec_from_file_location(
            "verifier_source_archiver", Path(__file__).with_name("sampling_transform_probe.py")
        )
        if spec is None or spec.loader is None:
            raise ValueError("cannot load source archiver")
        archiver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archiver)
        # Pin/archive stock sources before applying the only authorized replacement.
        report["sources"] = archiver.pinned_sources(output)
        report["patch"] = apply_dflash_native_verifier(output / "patch")
        native = importlib.import_module("sglang.srt.layers.sampler")
        inspect.signature(native.top_k_top_p_sampling_from_probs).bind(
            None, None, None, **NATIVE_KWARGS
        )
        gumbel = native.envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get()
        report["resolved_call_options"] = {
            "filtered": NATIVE_KWARGS,
            "unfiltered": {"sampling_seed": None, "positions": None},
            "SGLANG_OPT_USE_GUMBEL_SAMPLE": gumbel,
        }
        report["cuda"] = torch.version.cuda
        report["compiled_binary_identity_verified"] = False
        report["source_scope"] = "installed CUDA/JIT source bytes; not loaded binary proof"
        report["native_callables"] = archiver.archive_native_callables(native, output)
        report["installed_cuda_sources"] = archiver.archive_cuda_sources(output)
        native_files = []
        for name in ("sglang.srt.layers.sampler", "flashinfer.sampling"):
            location = importlib.import_module(name).__file__
            if location is None:
                raise ValueError("native module has no source file")
            native_files.append(str(Path(location)))
        native_hashes = {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in native_files
        }
        configure_native_runtime(
            lambda: NativeRuntime(
                sampling_backend="flashinfer",
                tensor_parallel_size=1,
                cuda_graph_enabled=False,
                overlap_enabled=False,
                selector_enabled=False,
                simulated_acceptance=False,
                deterministic_inference=False,
                rl_on_policy_target=None,
                scope="component",
            ),
            observer=observe,
        )
        dflash = importlib.import_module("sglang.srt.speculative.dflash_utils")
        cases = synthetic_cases() + historical_cases(torch, data_root, output)
        if len(cases) != EXPECTED_CASES:
            raise ValueError("frozen case count differs")
        for index, case in enumerate(cases):
            case_dir = output / case["name"]
            active = Recorder(case_dir)
            logits = torch.tensor(case["logits"], dtype=torch.float32, device="cuda")
            if case["kind"].startswith("cutoff"):
                row = torch.softmax(logits[0:1].clone(), dim=-1)[0].cpu().numpy()
                mass = math.fsum(row[row > row[case["cutoff_token"]]].astype(np.float64).tolist())
                center = np.float32(mass)
                direction = case["kind"].split("-")[-1]
                case["top_p"] = float(
                    center
                    if direction == "at"
                    else np.nextafter(center, np.float32(0.0 if direction == "lo" else 1.0))
                )
            info = sampling_info(torch, case)
            candidates = torch.tensor(case["candidates"][None, :], dtype=torch.int64, device="cuda")
            resolved = {k: v for k, v in case.items() if k not in ("logits", "candidates")}
            resolved.update(seed=20261011 + index, trials=[], status="collecting")
            report["cases"].append(resolved)
            frozen = immutable_inputs(logits, candidates, info)
            save_arrays(case_dir / "inputs.npz", **frozen)
            write_json(case_dir / "case.json", {k: v for k, v in resolved.items() if k != "trials"})
            torch.manual_seed(resolved["seed"])
            for trial in range(REPEATS):
                start = torch.cuda.get_rng_state().clone()
                save_arrays(
                    case_dir / f"trial-{trial}-rng-before.npz", cuda_rng_state=start.cpu().numpy()
                )
                active.start(f"trial-{trial}-control")
                expected = independent_control(torch, native, logits, candidates, info, observe)
                control_records = list(active.rows)
                control_final = torch.cuda.get_rng_state().clone()
                after_control = immutable_inputs(logits, candidates, info)
                if not unchanged_inputs(frozen, after_control):
                    save_arrays(
                        case_dir / f"trial-{trial}-control-mutated-inputs.npz", **after_control
                    )
                    raise ValueError("native control mutated immutable inputs")
                torch.cuda.set_rng_state(start)
                active.start(f"trial-{trial}-candidate")
                accepted, bonus = dflash.compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=logits,
                    sampling_info=info,
                    threshold_single=1.0,
                    threshold_acc=1.0,
                )
                final = torch.cuda.get_rng_state().clone()
                save_arrays(
                    case_dir / f"trial-{trial}-outcome.npz",
                    control=np.array(expected, dtype=np.int64),
                    candidate_accept=accepted.cpu().numpy(),
                    candidate_bonus=bonus.cpu().numpy(),
                    control_final_rng=control_final.cpu().numpy(),
                    candidate_final_rng=final.cpu().numpy(),
                )
                if (
                    accepted.dtype != torch.int32
                    or bonus.dtype != torch.int64
                    or (tuple(accepted.shape) != (1,) or tuple(bonus.shape) != (1,))
                ):
                    raise ValueError(
                        "candidate return shape or dtype differs; raw outcomes retained"
                    )
                actual = (int(accepted.item()), int(bonus.item()))
                after_candidate = immutable_inputs(logits, candidates, info)
                unchanged = unchanged_inputs(frozen, after_candidate)
                if not unchanged:
                    save_arrays(
                        case_dir / f"trial-{trial}-candidate-mutated-inputs.npz", **after_candidate
                    )
                matched = (
                    compare_pair(
                        expected,
                        actual,
                        control_records,
                        active.rows,
                        bool(torch.equal(control_final, final)),
                    )
                    and unchanged
                )
                if "expected_accept" in case:
                    matched &= expected[0] == actual[0] == case["expected_accept"]
                resolved["trials"].append(
                    {
                        "index": trial,
                        "control": expected,
                        "candidate": actual,
                        "passed": bool(matched),
                        "inputs_unchanged": unchanged,
                        "control_native_calls": len(control_records) // 2,
                        "candidate_native_calls": len(active.rows) // 2,
                    }
                )
                write_json(output / "summary.json", report)
                if not unchanged:
                    raise ValueError("candidate mutated immutable inputs; raw evidence retained")
                # Advance from the independent control, including when candidate differs.
                torch.cuda.set_rng_state(control_final)
            resolved["status"] = "complete"
        report["native_sources_unchanged"] = all(
            hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
            for path, digest in native_hashes.items()
        )
        if not report["native_sources_unchanged"]:
            raise ValueError("native source changed during component replay")
        if native.envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get() != gumbel:
            raise ValueError("unfiltered sampler environment changed during component replay")
        report["candidate_component_gate"] = (
            "passed"
            if all(trial["passed"] for case in report["cases"] for trial in case["trials"])
            else "failed"
        )
        report["status"] = "diagnostic_collection_complete"
        return report
    finally:
        if report["status"] != "diagnostic_collection_complete":
            report["status"] = "failed"
        write_json(output / "summary.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/data"))
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.data_root)))


if __name__ == "__main__":
    main()
