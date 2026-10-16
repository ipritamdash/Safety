"""Isolate only unfiltered DSpark target construction on the frozen 90-logit panel.

Run: python scripts/target_construction_probe.py --history ROWS --previous EVIDENCE
--output NEW_DIRECTORY --work-seconds 600. CPU validation: --preflight.
The candidate changes only dspark_accept.SoftmaxTemp's module-local binding. Original
worker/free acceptance/native chain/q and native torch.rand stay active. Probability
byte comparisons are finite integration criteria, not an output-distribution proof.
Greedy/filter paths and full-model discrepancies are outside this experiment.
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
from collections.abc import Iterator
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt

DEPENDENCIES = (
    "target_construction_probe.py",
    "selector_probability_probe.py",
    "joint_support_probe.py",
    "original_acceptance_probe.py",
)
REFERENCE_MANIFEST_SHA256 = "2787cec97ecd77646cea157e863c5825d071ef1f462bbf2fdfcc5594bf1ee6a1"
PREVIOUS_RUN = "20261004-074036-cdee73146039"
CASE_MANIFEST_SHA256 = "0a261e744e5fe936893ddb68f7bd2bba2a92c02b427216ca65c31ee146169958"


def sibling(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        "target_probe_" + name, Path(__file__).with_name(name + ".py")
    )
    if spec is None or spec.loader is None:
        raise ValueError("missing staged dependency: " + name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    prior = sibling("selector_probability_probe")
    return {
        "version": 1,
        "cases": prior.manifest(rows)["stageD"],
        "previous_run": PREVIOUS_RUN,
        "reference_manifest_sha256": REFERENCE_MANIFEST_SHA256,
        "previous_manifest_sha256": prior.CASE_MANIFEST_SHA256,
        "variable": "module-local DSpark SoftmaxTemp.execute -> saved actual SoftmaxTemp.torch",
        "gamma": 2,
        "support_ids": [[11, 29], [41, 53]],
        "q": [[0.5, 0.5], [0.5, 0.5]],
        "candidate_lane": 0,
        "anchor": 0,
        "seed": 19073,
        "paired_rng": "DSpark control/candidate only; native torch.rand; enclosing state restored",
        "scope": "unfiltered stochastic component; no proposal/native RNG/full-model law proof",
        "dependencies": list(DEPENDENCIES),
    }


def load_inputs(
    history: Path, previous: Path
) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
    helper = sibling("selector_probability_probe")
    files, rows = helper.load_logits(history)
    frozen = manifest(rows)
    if canonical_hash(frozen) != CASE_MANIFEST_SHA256:
        raise ValueError("frozen panel manifest differs")
    old = json.loads((previous / "case-manifest.json").read_text())
    if any(
        np.any(np.isnan(row["logits"]) | np.isposinf(row["logits"]))
        or not np.any(np.isfinite(row["logits"]))
        for row in rows
    ):
        raise ValueError("fixture must contain finite logits with optional original -inf masks")
    if canonical_hash(old) != helper.CASE_MANIFEST_SHA256:
        raise ValueError("previous panel manifest differs")
    for case in frozen["cases"]:
        for name in ("AR-boundary.npz", "dspark-execute.npz"):
            path = previous / "stageD" / case["id"] / name
            with np.load(path, allow_pickle=False) as archive:
                values = archive["probabilities"]
                if values.dtype != np.float32 or values.shape != (
                    3 * case["batch_size"],
                    case["vocab_size"],
                ):
                    raise ValueError("previous array schema differs: " + str(path))
            files["previous/" + str(path.relative_to(previous))] = helper.digest(path)
    files["previous/case-manifest.json"] = helper.digest(previous / "case-manifest.json")
    for path in sorted((previous / "runtime-source").rglob("*")):
        if path.is_file():
            files["previous/" + str(path.relative_to(previous))] = helper.digest(path)
    refs = {name: digest for name, digest in files.items() if name.startswith("previous/")}
    if canonical_hash(refs) != REFERENCE_MANIFEST_SHA256:
        raise ValueError("frozen previous array/source references differ")
    return frozen, files, rows


@contextlib.contextmanager
def scoped_bindings(module: Any, **bindings: Any) -> Iterator[None]:
    originals = {name: getattr(module, name) for name in bindings}
    try:
        for name, value in bindings.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in originals.items():
            setattr(module, name, value)


class TorchTargetProxy:
    """Module-local dispatch only; the saved class and target sampler are untouched."""

    def __init__(self, original: Any) -> None:
        self.original = original
        self.calls = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def execute(self, **kwargs: Any) -> Any:
        if (
            set(kwargs) != {"logits", "temperatures", "rows_per_request"}
            or kwargs["rows_per_request"] != 3
        ):
            raise ValueError("unexpected unfiltered target constructor signature")
        self.calls += 1
        return self.original.torch(**kwargs)


class NativeRandObserver:
    def __init__(self, original: Any, rng_state: Any = None) -> None:
        self.original = original
        self.rng_state = rng_state
        self.states: list[Any] = []
        self.draws: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def rand(self, *args: Any, **kwargs: Any) -> Any:
        if self.rng_state is not None:
            self.states.append(self.rng_state().clone())
        value = self.original.rand(*args, **kwargs)
        self.draws.append(value.detach().cpu().numpy().copy())
        return value


def comparisons(
    p: npt.NDArray[Any], ar: npt.NDArray[Any], old: npt.NDArray[Any], candidate: bool
) -> dict[str, Any]:
    def byte_equal(a: npt.NDArray[Any], b: npt.NDArray[Any]) -> bool:
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()

    reference = ar if candidate else old
    return {
        "reference_equal": byte_equal(p, reference),
        "AR_equal": byte_equal(p, ar),
        "old_DSpark_equal": byte_equal(p, old),
        "changed_lanes_vs_reference": int(
            np.count_nonzero(p.view(np.uint32) != reference.view(np.uint32))
        ),
        "max_abs_vs_reference": float(np.max(np.abs(p.astype(np.float64) - reference))),
    }


def protected_ar_capture(helper: Any, acceptance: Any, *args: Any) -> Any:
    original_writer = helper.write_json

    def guarded_writer(*writer_args: Any, **writer_kwargs: Any) -> None:
        acceptance.evidence_action(
            sys.exc_info()[1], lambda: original_writer(*writer_args, **writer_kwargs)
        )

    with scoped_bindings(helper, write_json=guarded_writer):
        return helper.capture_ar_boundary(*args)


def validate_callable_identity(
    location: dict[str, Any], source: Path, qualname: str, expected_sha: str
) -> None:
    if Path(location["path"]).resolve() != source.resolve() or location["qualname"] != qualname:
        raise ValueError("actual callable path/qualname differs: " + qualname)
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("actual callable source hash differs: " + qualname)


def paired_boundary_equal(
    left: dict[str, npt.NDArray[Any]],
    right: dict[str, npt.NDArray[Any]],
    left_contract: dict[str, Any],
    right_contract: dict[str, Any],
) -> bool:
    fields = set(left) - {"target_probs", "predicts", "accept_index", "accept_token_num"}
    if set(left) != set(right):
        return False
    for key in fields:
        a, b = left[key], right[key]
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return False
        for attribute in ("device", "dtype", "shape", "stride", "cuda"):
            if left_contract[key][attribute] != right_contract[key][attribute]:
                return False
    return True


class UnsupportedNativeRead(RuntimeError):
    pass


def run(history: Path, previous: Path, output: Path, work_seconds: float = 600) -> dict[str, Any]:
    started = time.monotonic()
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= 600:
        raise ValueError("work_seconds must be finite and in (0,600]")
    frozen, files, rows = load_inputs(history, previous)
    output.mkdir(parents=True, exist_ok=False)
    helper, acceptance = sibling("selector_probability_probe"), sibling("original_acceptance_probe")
    write, save, snap = acceptance.write_json, acceptance.save_arrays, acceptance.snapshot
    write(output / "manifest.json", frozen)
    write(output / "input-file-hashes.json", files)
    report: dict[str, Any] = {
        "status": "collecting",
        "cases": [],
        "law_proven": False,
        "completed_case_ids": [],
        "case_manifest_sha256": CASE_MANIFEST_SHA256,
    }
    write(output / "summary.json", report)
    import torch

    deadline = started + work_seconds
    outer_rng = None
    try:
        acceptance.runtime(torch, output)
        acceptance.pin_sources(output)
        source_evidence = helper.pinned_runtime_sources(output / "target-sources")
        dspark = importlib.import_module("sglang.kernels.ops.speculative.dspark.dspark_accept")
        worker = importlib.import_module("sglang.srt.speculative.dflash_worker_v2")
        utils = importlib.import_module("sglang.srt.speculative.dflash_utils")
        sampler = importlib.import_module("sglang.srt.layers.sampler")
        if worker.accept_sampling is not dspark.accept_sampling:
            raise ValueError("worker free acceptance binding differs")
        reject = importlib.import_module("sglang.kernels.ops.speculative.reject_sampling")
        fi_sampling = importlib.import_module("flashinfer.sampling")
        fi_logging = importlib.import_module("flashinfer.api_logging")
        if (
            dspark.chain_speculative_sampling_triton is not reject.chain_speculative_sampling_triton
            or dspark._get_or_create_chain_verify_buffers
            is not utils._get_or_create_chain_verify_buffers
        ):
            raise ValueError("original native chain/cache binding differs")
        flags = {
            "api_logging_level": fi_logging._API_LOG_LEVEL,
            "enable_pdl_argument": None,
            "actual_default_pdl": bool(fi_sampling.device_support_pdl(torch.device("cuda", 0))),
            "control_branch": "flashinfer",
        }
        write(output / "FlashInfer-flags.json", flags)
        if (
            dspark._flashinfer_softmax is not fi_sampling.softmax
            or flags["api_logging_level"] != 0
            or not flags["actual_default_pdl"]
        ):
            raise ValueError("original FlashInfer binding/logging/PDL differs")
        callable_specs = {
            "worker": (
                worker.DFlashWorkerV2._selector_sampling_accept,
                "sglang/srt/speculative/dflash_worker_v2.py",
                "DFlashWorkerV2._selector_sampling_accept",
            ),
            "free": (
                dspark.accept_sampling,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
                "accept_sampling",
            ),
            "core": (
                dspark._accept_sampling_core,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
                "_accept_sampling_core",
            ),
            "chain": (
                dspark.chain_speculative_sampling_triton,
                "sglang/kernels/ops/speculative/reject_sampling.py",
                "chain_speculative_sampling_triton",
            ),
            "SoftmaxTemp.torch": (
                dspark.SoftmaxTemp.torch,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
                "SoftmaxTemp.torch",
            ),
            "SoftmaxTemp.execute": (
                dspark.SoftmaxTemp.execute,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
                "SoftmaxTemp.execute",
            ),
            "AR.forward": (
                sampler.Sampler.forward,
                "sglang/srt/layers/sampler.py",
                "Sampler.forward",
            ),
            "AR.preprocess": (
                sampler.Sampler._preprocess_logits,
                "sglang/srt/layers/sampler.py",
                "Sampler._preprocess_logits",
            ),
            "AR.sample": (
                sampler.Sampler._sample_from_probs,
                "sglang/srt/layers/sampler.py",
                "Sampler._sample_from_probs",
            ),
            "AR.sync": (
                sampler.Sampler._sync_token_ids_across_tp,
                "sglang/srt/layers/sampler.py",
                "Sampler._sync_token_ids_across_tp",
            ),
            "FlashInfer.softmax": (fi_sampling.softmax, "flashinfer/sampling.py", "softmax"),
        }
        locations = {}
        for name, (function, source_name, qualname) in callable_specs.items():
            location = acceptance.located(function)
            locations[name] = location
            write(output / "callable-locations.json", locations)
            evidence = source_evidence[source_name]
            validate_callable_identity(
                location, Path(evidence["path"]), qualname, evidence["expected_sha256"]
            )
        stock_forward = sampler.Sampler.forward
        original_softmax, original_chain = (
            dspark.SoftmaxTemp,
            dspark.chain_speculative_sampling_triton,
        )
        original_torch, original_accept = dspark.torch, worker.accept_sampling
        if original_torch is not torch:
            raise ValueError("DSpark native Torch binding differs")
        outer_rng = torch.cuda.get_rng_state().clone()
        torch.cuda.manual_seed(frozen["seed"])
        initial = torch.cuda.get_rng_state().clone()
        save(output / "enclosing-rng.npz", {"state": outer_rng.cpu().numpy()})
        state = SimpleNamespace(_draft_probs_buf=None)
        state.accept = MethodType(worker.DFlashWorkerV2._selector_sampling_accept, state)
        by_name = {row["name"]: row for row in rows}
        for descriptor in frozen["cases"]:
            acceptance.deadline_check(deadline, "target integration case")
            directory = output / "cases" / descriptor["id"]
            directory.mkdir(parents=True)
            record: dict[str, Any] = {"id": descriptor["id"], "status": "collecting", "arms": {}}
            report["cases"].append(record)
            write(directory / "case.json", descriptor)
            bs, vocab = descriptor["batch_size"], descriptor["vocab_size"]
            logits_np = np.tile(by_name[descriptor["source"]]["logits"], (bs * 3, 1))
            temps_np = np.asarray(descriptor["temperature_bits"], np.uint32).view(np.float32)
            save(directory / "input.npz", {"logits": logits_np, "temperatures": temps_np})
            base = torch.tensor(logits_np, device="cuda")
            temps = torch.tensor(temps_np, device="cuda")
            ar_dir = directory / "fresh-AR"
            ar_dir.mkdir()
            rng_ar = torch.cuda.get_rng_state().clone()
            ar = protected_ar_capture(
                helper, acceptance, torch, sampler, base.clone(), temps, ar_dir
            )
            if not torch.equal(rng_ar, torch.cuda.get_rng_state()):
                raise ValueError("AR capture consumed CUDA RNG")
            old_dir = previous / "stageD" / descriptor["id"]
            with np.load(old_dir / "AR-boundary.npz", allow_pickle=False) as data:
                old_ar = data["probabilities"].copy()
            with np.load(old_dir / "dspark-execute.npz", allow_pickle=False) as data:
                old_p = data["probabilities"].copy()
            record["fresh_AR_matches_archived"] = acceptance.unchanged(ar, old_ar)
            arm_states, arm_draws = [], []
            arm_boundaries: list[Any] = []
            for label, candidate in (("control", False), ("candidate", True)):
                arm_dir = directory / label
                arm_dir.mkdir()
                torch.cuda.set_rng_state(initial)
                supports = torch.tensor(
                    np.tile(np.array(frozen["support_ids"], np.int64), (bs, 1, 1)), device="cuda"
                )
                q = torch.full((bs, 2, 2), 0.5, device="cuda")
                candidates = torch.tensor(np.tile([0, 11, 41], (bs, 1)), device="cuda")
                inputs = {
                    "candidates": candidates,
                    "candidate_ids": supports,
                    "q_rows": q,
                    "next_token_logits": base.clone(),
                    "temperatures": temps,
                }
                before = snap(inputs)
                save(arm_dir / "input-before.npz", before)
                observer, proxy = (
                    NativeRandObserver(original_torch, torch.cuda.get_rng_state),
                    TorchTargetProxy(original_softmax),
                )
                captured: list[npt.NDArray[Any]] = []
                counts = {"freeaccept": 0, "chain": 0}
                chain_findings: dict[str, Any] = {}
                if not torch.equal(initial, torch.cuda.get_rng_state()):
                    raise ValueError("arm tensor setup consumed CUDA RNG")

                def capture_accept(
                    *args: Any,
                    counts: Any = counts,
                    arm_dir: Path = arm_dir,
                    bs: int = bs,
                    vocab: int = vocab,
                    **kwargs: Any,
                ) -> Any:
                    counts["freeaccept"] += 1
                    save(
                        arm_dir / "freeaccept-before.npz",
                        snap({k: v for k, v in kwargs.items() if torch.is_tensor(v)}),
                    )
                    expected = np.zeros((bs, 2, vocab), np.float32)
                    expected[:, 0, [11, 29]] = 0.5
                    expected[:, 1, [41, 53]] = 0.5
                    if (
                        args
                        or kwargs.get("gamma") != 2
                        or kwargs.get("verify_num_draft_tokens") != 3
                        or kwargs.get("cutoff_verify_lens") is not None
                    ):
                        raise ValueError("free acceptance signature differs")
                    if not acceptance.unchanged(expected, snap({"q": kwargs["draft_probs"]})["q"]):
                        raise ValueError("dense scatter differs from frozen sparse proposal")
                    return original_accept(*args, **kwargs)

                def capture_chain(
                    *args: Any,
                    counts: Any = counts,
                    arm_dir: Path = arm_dir,
                    captured: Any = captured,
                    bs: int = bs,
                    vocab: int = vocab,
                    chain_findings: Any = chain_findings,
                    arm_boundaries: Any = arm_boundaries,
                    **kwargs: Any,
                ) -> Any:
                    counts["chain"] += 1
                    if (
                        args
                        or kwargs.get("threshold_single") != 1.0
                        or kwargs.get("threshold_acc") != 1.0
                        or kwargs.get("deterministic") is not True
                    ):
                        raise ValueError("chain signature flags differ")
                    tensors = {k: v for k, v in kwargs.items() if torch.is_tensor(v)}
                    raw = snap(tensors)
                    arm_boundaries.append((raw, acceptance.tensor_contract(tensors)))
                    save(arm_dir / "chain-before.npz", raw)
                    captured.append(raw["target_probs"].reshape(bs * 3, vocab))
                    write(arm_dir / "chain-contract.json", acceptance.tensor_contract(tensors))
                    cache_before = acceptance.snapshot_cache(torch, utils, arm_dir, "before")
                    try:
                        returned = original_chain(*args, **kwargs)
                    except BaseException as native_error:
                        acceptance.evidence_action(
                            native_error, lambda: save(arm_dir / "chain-failure.npz", snap(tensors))
                        )
                        raise
                    after = snap(tensors)
                    save(arm_dir / "chain-after.npz", after)
                    cache_after = acceptance.snapshot_cache(torch, utils, arm_dir, "after")
                    acceptance.validate_c2_schema(after, bs, 2, 3, vocab)
                    masks = acceptance.read_contract(after, 2, vocab)
                    chain_findings.update(
                        acceptance.cache_comparison(
                            {
                                "cache_before": cache_before,
                                "cache_after": cache_after,
                                "active_cache_key": repr((tensors["candidates"].device.index, 3)),
                                "after": after,
                            },
                            masks,
                        )
                    )
                    chain_findings["native_read_supported"] = masks["supported"]
                    write(arm_dir / "chain-findings.json", chain_findings)
                    for name in set(raw) - {"predicts", "accept_index", "accept_token_num"}:
                        if not acceptance.unchanged(raw[name], after[name]):
                            raise ValueError("native chain mutated input: " + name)
                    if not masks["supported"]:
                        raise UnsupportedNativeRead(
                            "unsafe bonus read; raw output retained, no substitute gather"
                        )
                    if not chain_findings["full_cache_unchanged_outside_native_writes"]:
                        raise ValueError("native chain changed cache outside declared writes")
                    return returned

                try:
                    with (
                        scoped_bindings(worker, accept_sampling=capture_accept),
                        scoped_bindings(
                            dspark,
                            chain_speculative_sampling_triton=capture_chain,
                            torch=observer,
                            SoftmaxTemp=proxy if candidate else original_softmax,
                        ),
                    ):
                        returned = state.accept(
                            candidates=candidates,
                            next_token_logits=inputs["next_token_logits"],
                            candidate_ids=supports,
                            q_rows=q,
                            sampling_info=SimpleNamespace(
                                need_top_k_sampling=False,
                                need_top_p_sampling=False,
                                need_min_p_sampling=False,
                                temperatures=temps,
                            ),
                            draft_input=SimpleNamespace(),
                        )
                        save(
                            arm_dir / "return.npz",
                            snap(
                                dict(
                                    zip(
                                        ("accept_len", "bonus"),
                                        returned,
                                        strict=True,
                                    )
                                )
                            ),
                        )
                except UnsupportedNativeRead as error:
                    record["arms"][label] = {"unsupported_native_read": str(error)}
                finally:
                    primary = sys.exc_info()[1]

                    def retain_arm(
                        arm_dir: Path = arm_dir, inputs: Any = inputs, observer: Any = observer
                    ) -> None:
                        save(arm_dir / "input-after.npz", snap(inputs))
                        save(arm_dir / "dense-after.npz", snap({"buffer": state._draft_probs_buf}))
                        save(
                            arm_dir / "native-draw-rng-before.npz",
                            {
                                str(i): value.cpu().numpy()
                                for i, value in enumerate(observer.states)
                            },
                        )
                        save(
                            arm_dir / "native-draws.npz",
                            {str(i): draw for i, draw in enumerate(observer.draws)},
                        )
                        end = torch.cuda.get_rng_state().clone()
                        save(
                            arm_dir / "rng.npz",
                            {"before": initial.cpu().numpy(), "after": end.cpu().numpy()},
                        )

                    acceptance.evidence_action(primary, retain_arm)
                    retained_end: list[Any] = []
                    acceptance.evidence_action(
                        primary,
                        lambda retained_end=retained_end: retained_end.append(
                            torch.cuda.get_rng_state().clone()
                        ),
                    )
                    end = retained_end[0] if retained_end else None
                arm_states.append(end)
                arm_draws.append(observer.draws)
                if (
                    len(captured) != 1
                    or counts != {"freeaccept": 1, "chain": 1}
                    or len(observer.draws) != 2
                ):
                    raise ValueError("original integrated boundary call count differs")
                if not observer.states or not torch.equal(observer.states[0], initial):
                    raise ValueError(
                        "target construction/setup consumed CUDA RNG before native coins"
                    )
                if [draw.shape for draw in observer.draws] != [(bs, 2), (bs,)]:
                    raise ValueError("native random draw shape differs")
                record["arms"][label] = {
                    **record["arms"].get(label, {}),
                    **comparisons(captured[0], ar, old_p, candidate),
                    **chain_findings,
                    "proxy_calls": proxy.calls,
                    "input_immutable": all(
                        acceptance.unchanged(before[k], snap(inputs)[k]) for k in before
                    ),
                    "dense_cleanup_zero": bool(
                        torch.count_nonzero(state._draft_probs_buf).item() == 0
                    ),
                }
            record["paired_draws_equal"] = all(
                acceptance.unchanged(a, b) for a, b in zip(*arm_draws, strict=True)
            )
            record["paired_end_rng_equal"] = bool(torch.equal(*arm_states))
            record["paired_non_target_boundary_equal"] = len(
                arm_boundaries
            ) == 2 and paired_boundary_equal(
                arm_boundaries[0][0],
                arm_boundaries[1][0],
                arm_boundaries[0][1],
                arm_boundaries[1][1],
            )
            record["hooks_restored"] = (
                worker.accept_sampling is original_accept
                and dspark.torch is original_torch
                and dspark.chain_speculative_sampling_triton is original_chain
                and dspark.SoftmaxTemp is original_softmax
                and sampler.Sampler.forward is stock_forward
            )
            for label, arm in record["arms"].items():
                if (
                    not arm["input_immutable"]
                    or not arm["dense_cleanup_zero"]
                    or arm["proxy_calls"] != int(label == "candidate")
                ):
                    raise ValueError("arm input/cleanup/dispatch invariant failed")
            if (
                not record["paired_non_target_boundary_equal"]
                or not record["paired_draws_equal"]
                or not record["paired_end_rng_equal"]
                or not record["hooks_restored"]
            ):
                raise ValueError("paired RNG/hook invariant failed")
            record["status"] = "complete"
            report["completed_case_ids"].append(descriptor["id"])
            write(directory / "result.json", record)
            write(output / "summary.json", report)
        report["numeric_reference_criteria_equal"] = all(
            case["fresh_AR_matches_archived"]
            and all(
                arm["reference_equal"] and arm.get("native_read_supported", False)
                for arm in case["arms"].values()
            )
            for case in report["cases"]
        )
        report["status"] = "diagnostic_collection_complete"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        primary = sys.exc_info()[1]

        def restore_rng() -> None:
            if outer_rng is not None:
                torch.cuda.set_rng_state(outer_rng)
                report["enclosing_rng_restored"] = bool(
                    torch.equal(outer_rng, torch.cuda.get_rng_state())
                )

        acceptance.evidence_action(primary, restore_rng)
        acceptance.evidence_action(primary, lambda: write(output / "summary.json", report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work-seconds", type=float, default=600)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        frozen, files, _ = load_inputs(args.history, args.previous)
        print(
            json.dumps(
                {
                    "manifest_sha256": canonical_hash(frozen),
                    "cases": len(frozen["cases"]),
                    "files": len(files),
                }
            )
        )
    else:
        if args.output is None:
            parser.error("--output required for collection")
        run(args.history, args.previous, args.output, args.work_seconds)


if __name__ == "__main__":
    main()
