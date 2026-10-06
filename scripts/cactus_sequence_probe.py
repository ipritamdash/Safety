"""Isolated CPU Cactus sequence operators, not an installed serving sampler.

Question: do pinned Cactus and inherited vLLM0.7.3 method bodies assemble
causal prefixes, correction and bonus tokens for the frozen multi-slot panel?
The last strict/relaxed pair changes delta only, with the same inputs/seeds.
Criteria: preserve every raw result before checking input/state/shape/output
contracts; require finite CPU outputs, native helper shape, immutable inputs,
and independent first-reject/output/counter expectations. Differences remain
findings and all cases run; unexpected errors retain partial evidence and raise.

Default command: python -B scripts/cactus_sequence_probe.py --preflight
Execution: PYTHONPATH=src uv run --offline --no-project --with torch==2.5.1
 --with numpy==2.3.5 python -B scripts/cactus_sequence_probe.py --output NEW_DIR
No vLLM/package imports, compilation, CUDA, model weights or sequence-law claim.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import json
import time
from abc import abstractmethod
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VLLM_COMMIT = "ed6e9075d31e32c8548b480a47d1ffb77da1f54c"
CACTUS_COMMIT = "3b01b816d18bf1e02ce93d0c5d43b42d8814427b"
SOURCE_PINS = {
    "vllm_rejection": (
        "tests/fixtures/vllm_0_7_3/rejection_sampler.py.txt",
        "e11a7e9601cc719e09159b36ba3046d919a6d8598fa066eaf996f1416fdc55e5",
    ),
    "vllm_base": (
        "tests/fixtures/vllm_0_7_3/spec_decode_base_sampler.py.txt",
        "27f46232f4742c00978ec4ee7f10f7c38b38c1566d67dc1a78377a5c416a4641",
    ),
    "cactus": (
        "tests/fixtures/cactus_3b01b816/cactus.py.txt",
        "561919805c1d455a2e24fadc8c1d5c3e9781d6e7d8ad0b8db5c7118f826d15b4",
    ),
    "cactus_wrapper": (
        "tests/fixtures/vllm_0_7_3/cactus_rs_3b01b816.py.txt",
        "17cbcc818c3d0df8e343ba27552ec40f18280b39844f5c1db1c1d7588521e7e8",
    ),
}
CASE_MANIFEST_SHA256 = "3ccec361e2961a79444067bee1ef9de89876801e9f9b7f34e7a1983f3e6abd7e"
UNSUPPORTED = [
    "installed vLLM/Cactus package imports, platform selection and tracker behavior",
    "torch.compile decorator and FlashInfer/Triton paths",
    "CUDA/MPS, target/draft models, predecessor-conditioned learned proposals",
    "native RNG law, full output-distribution or recurrent sequence-law proof",
    "proposal draws and target bonus sampling; those IDs are frozen supplied inputs",
    "model utility, safety, poisoning or subliminal transfer",
]


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def cases() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    layouts: list[tuple[str, list[int | None], int]] = [
        ("full_accept_bonus", [None], 3),
        ("first_reject_0", [0], 3),
        ("first_reject_1", [1], 3),
        ("first_reject_2", [2], 3),
        ("mixed_batch", [1, None], 3),
        ("identical_zero_residual", [None, None], 3),
        ("single_slot_reject", [0], 1),
    ]
    for name, rejects, width in layouts:
        target, draft, ids = [], [], []
        for reject in rejects:
            qr, pr = [], []
            for slot in range(width):
                q, p = [0.0] * 5, [0.0] * 5
                q[3 if reject == slot else slot] = 1.0
                p[slot] = 1.0
                if name == "identical_zero_residual":
                    q = p = [0.5, 0.5, 0.0, 0.0, 0.0]
                qr.append(q)
                pr.append(p)
            target.append(qr + [[0.0, 0.0, 0.0, 0.0, 1.0]])
            draft.append(pr)
            ids.append([0] * width if name == "identical_zero_residual" else list(range(width)))
        result.append(
            dict(
                id=name,
                target=target,
                draft=draft,
                candidates=ids,
                bonus=[[4]] * len(rejects),
                delta=0.0,
                seeds=[1234 + i for i in range(len(rejects))],
                prescribed_first_reject=rejects,
            )
        )
    for name, delta in [("interior_strict", 0.0), ("interior_relaxed", 0.02)]:
        p_rows = []
        for slot in range(3):
            p = [0.0] * 5
            p[slot], p[4] = 0.5, 0.5
            p_rows.append(p)
        result.append(
            dict(
                id=name,
                target=[[[0.25, 0.25, 0.25, 0.25, 0.0]] * 4] * 2,
                draft=[p_rows] * 2,
                candidates=[[0, 1, 2]] * 2,
                bonus=[[3], [3]],
                delta=delta,
                seeds=[1234, 1235],
                prescribed_first_reject=None,
            )
        )
    return result


def uniform_controls() -> list[dict[str, Any]]:
    return [
        dict(id="uniform_" + name, batch=2, slots=3, global_seed=9127, seeds=seeds)
        for name, seeds in [("global", {}), ("seeded", {0: 1234, 1: 1235}), ("mixed", {0: 1234})]
    ]


def manifest() -> dict[str, Any]:
    return dict(
        cases=cases(),
        uniform_controls=uniform_controls(),
        device="cpu",
        dtype="float32",
        torch_version="2.5.1",
        default_dtype="float32",
        vllm_commit=VLLM_COMMIT,
        cactus_commit=CACTUS_COMMIT,
        source_pins=SOURCE_PINS,
        source_adaptations=[
            "Whole pinned class bodies compiled from AST, without original imports.",
            "Only _multinomial torch.compile decorator omitted; body/signature unchanged.",
            "Logger/tracker callbacks recorded locally; no real wandb/tracker integration.",
            "Local torch.rand/empty_like delegates observe native tensors; no global patches.",
            "Per-instance batch observer retains actual masks before output assembly.",
        ],
        unsupported=UNSUPPORTED,
    )


def verify_buffers(buffers: dict[str, bytes]) -> None:
    if set(buffers) != set(SOURCE_PINS):
        raise ValueError("pinned original source closure differs")
    for name, data in buffers.items():
        if hashlib.sha256(data).hexdigest() != SOURCE_PINS[name][1]:
            raise ValueError("pinned original source differs: " + name)


def source_buffers(root: Path = ROOT) -> dict[str, bytes]:
    buffers = {name: (root / entry[0]).read_bytes() for name, entry in SOURCE_PINS.items()}
    verify_buffers(buffers)
    return buffers


def prepared_manifest() -> dict[str, Any]:
    resolved = manifest()
    if canonical_hash(resolved) != CASE_MANIFEST_SHA256:
        raise ValueError("frozen sequence manifest differs")
    return dict(
        status="cpu_preflight", manifest=resolved, case_manifest_sha256=CASE_MANIFEST_SHA256
    )


def preflight(root: Path = ROOT) -> dict[str, Any]:
    source_buffers(root)
    return prepared_manifest()


def original_namespace(
    torch: Any, buffers: dict[str, bytes], events: list[dict[str, Any]]
) -> dict[str, Any]:
    verify_buffers(buffers)
    namespace: dict[str, Any] = dict(
        torch=torch,
        nn=torch.nn,
        abstractmethod=abstractmethod,
        cached_property=cached_property,
        logger=SimpleNamespace(info=lambda *args: events.append(dict(kind="logger", args=args))),
        tracker=SimpleNamespace(
            update=lambda value: events.append(dict(kind="tracker", value=value))
        ),
        chain_speculative_sampling=None,
        triton_fc=None,
    )
    selections = [
        ("vllm_base", {"SpecDecodeBaseSampler", "SpecDecodeStochasticBaseSampler"}),
        ("vllm_rejection", {"RejectionSampler", "_multinomial"}),
        ("cactus_wrapper", {"WrappedRejectionSampler"}),
        ("cactus", {"CactusRejectionSampler", "solve_constraint"}),
    ]
    for source, names in selections:
        tree = ast.parse(buffers[source].decode())
        selected = [
            copy.deepcopy(n)
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
        ]
        if {n.name for n in selected} != names:
            raise ValueError("original callable closure differs: " + source)
        for node in selected:
            if isinstance(node, ast.FunctionDef) and node.name == "_multinomial":
                node.decorator_list = []
        module = ast.Module(
            body=[
                ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                *selected,
            ],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), SOURCE_PINS[source][0], "exec"), namespace)
        if source == "vllm_rejection":
            namespace["OriginalRejectionSampler"] = namespace["RejectionSampler"]
    return namespace


def array(value: Any) -> Any:
    return value.detach().cpu().numpy().copy()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def preserve(primary: BaseException | None, action: Callable[[], Any]) -> None:
    try:
        action()
    except BaseException as secondary:
        if primary is None:
            raise
        if hasattr(primary, "add_note"):
            primary.add_note("secondary evidence failure: " + repr(secondary))


def output_oracle(accepted: Any, recovered: Any, ids: Any, bonus: Any) -> dict[str, Any]:
    """Independent list assembly; metric accepted.sum differs from causal length."""
    rows, first = [], []
    for mask, substitute, proposed, extra in zip(accepted, recovered, ids, bonus, strict=True):
        rejected = next((i for i, value in enumerate(mask) if not value), len(mask))
        first.append(rejected)
        rows.append(
            list(proposed[:rejected])
            + [extra[0] if rejected == len(mask) else substitute[rejected]]
            + [-1] * (len(mask) - rejected)
        )
    return dict(
        output=rows,
        first_reject=first,
        causal_accepted=sum(first),
        source_accepted_counter=sum(sum(row) for row in accepted),
        emitted=sum(value != -1 for row in rows for value in row),
        draft=sum(len(row) for row in ids),
    )


def independent_acceptance(case: dict[str, Any], coins: Any) -> Any:
    q, p = (
        np.array(case["target"], dtype=np.float64)[:, :-1],
        np.array(case["draft"], dtype=np.float64),
    )
    selected = np.array(case["candidates"], dtype=np.int64)[..., None]
    qn = np.take_along_axis(q, selected, -1)[..., 0]
    pn = np.take_along_axis(p, selected, -1)[..., 0]
    gamma = np.minimum(qn + np.sqrt(2 * case["delta"] * qn * (1 - qn)), 1)
    return np.asarray(coins) < np.minimum(gamma / pn, 1)


class TorchRecorder:
    """Delegate native allocations/draws; source global only, actual Tensor return."""

    def __init__(self, torch: Any) -> None:
        self.torch = torch
        self.uniforms: list[Any] = []
        self.noise_allocations: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.torch, name)

    def rand(self, *args: Any, **kwargs: Any) -> Any:
        value = self.torch.rand(*args, **kwargs)
        self.uniforms.append(value.clone())
        return value

    def empty_like(self, *args: Any, **kwargs: Any) -> Any:
        value = self.torch.empty_like(*args, **kwargs)
        self.noise_allocations.append(value)
        return value


def execute_sequence(
    torch: Any, namespace: dict[str, Any], case: dict[str, Any], dest: Path
) -> dict[str, Any]:
    dest.mkdir()
    recorder = TorchRecorder(torch)
    native_multinomial = namespace["_multinomial"]
    original_torch = namespace["torch"]
    original_solve = namespace["solve_constraint"]
    snapshots: dict[str, Any] = {}
    primary = None
    owner = None
    seeds = {
        i: torch.Generator(device="cpu").manual_seed(seed) for i, seed in enumerate(case["seeds"])
    }
    before_states = {str(i): array(g.get_state()) for i, g in seeds.items()}
    tensors = dict(
        target=torch.tensor(case["target"], dtype=torch.float32, device="cpu"),
        draft=torch.tensor(case["draft"], dtype=torch.float32, device="cpu"),
        candidates=torch.tensor(case["candidates"], dtype=torch.int64, device="cpu"),
        bonus=torch.tensor(case["bonus"], dtype=torch.int64, device="cpu"),
    )
    before_inputs = {name: array(value) for name, value in tensors.items()}
    cpu_before = array(torch.get_rng_state())
    np.savez(
        dest / "before.npz",
        **before_inputs,
        **{"generator_" + k: v for k, v in before_states.items()},
        cpu_rng=cpu_before,
    )

    def sampled(probs: Any, *args: Any, **kwargs: Any) -> Any:
        snapshots["residual_before"] = array(probs)
        try:
            value = native_multinomial(probs, *args, **kwargs)
            snapshots["recovered"] = array(value)
            return value
        finally:
            active = __import__("sys").exc_info()[1]

            def retain() -> None:
                snapshots["residual_scores_after"] = array(probs)
                for i, value in enumerate(recorder.noise_allocations):
                    snapshots["exponential_" + str(i)] = array(value)
                np.savez(dest / "recovery.npz", **snapshots)

            preserve(active, retain)

    def solved(*args: Any, **kwargs: Any) -> Any:
        value = original_solve(*args, **kwargs)
        name = "gamma" if kwargs.get("selected_only", False) else "h"
        snapshots[name] = array(value)
        np.savez(dest / ("solve-" + name + ".npz"), **{name: snapshots[name]})
        return value

    namespace["torch"], namespace["_multinomial"], namespace["solve_constraint"] = (
        recorder,
        sampled,
        solved,
    )
    try:
        owner = namespace["CactusRejectionSampler"](strict_mode=True, use_flashinfer=False)
        owner.delta = case["delta"]
        owner.init_tensors("cpu", device_type="cpu")
        native_batch = owner._batch_modified_rejection_sampling

        def batch_observer(*args: Any, **kwargs: Any) -> Any:
            value = native_batch(*args, **kwargs)
            snapshots["accepted"] = array(value[0])
            snapshots["recovered_batch"] = array(value[1])
            np.savez(
                dest / "batch.npz",
                accepted=snapshots["accepted"],
                recovered=snapshots["recovered_batch"],
            )
            return value

        owner._batch_modified_rejection_sampling = batch_observer
        output = owner.forward(
            tensors["target"], tensors["bonus"], tensors["draft"], tensors["candidates"], seeds
        )
        # Preserve the native return before fallible state/schema reads.
        np.savez(dest / "output.npz", output=array(output))
        after = {name: array(value) for name, value in tensors.items()}
        after.update(
            output=array(output),
            cpu_rng=array(torch.get_rng_state()),
            accepted_counter=array(owner.num_accepted_tokens),
            emitted_counter=array(owner.num_emitted_tokens),
            draft_counter=np.array(owner.num_draft_tokens, dtype=np.int64),
        )
        after.update({"generator_" + str(i): array(g.get_state()) for i, g in seeds.items()})
        after.update({"uniform_" + str(i): array(v) for i, v in enumerate(recorder.uniforms)})
        np.savez(dest / "after.npz", **after)
        coins = np.concatenate([array(v) for v in recorder.uniforms], axis=0)
        accepted = independent_acceptance(case, coins)
        recovered = snapshots["recovered"].reshape(accepted.shape)
        expected = output_oracle(
            accepted.tolist(), recovered.tolist(), case["candidates"], case["bonus"]
        )
        residual = snapshots["residual_before"]
        noise = snapshots["exponential_0"]
        score_oracle = residual / noise
        replay_uniforms, replay_noise, replay_states = [], [], {}
        for i in seeds:
            clone = torch.Generator(device="cpu")
            clone.set_state(torch.from_numpy(before_states[str(i)]))
            replay_uniforms.append(array(torch.rand(1, accepted.shape[1], generator=clone)))
            replay_noise.append(
                array(
                    torch.empty(
                        (accepted.shape[1], residual.shape[-1]), dtype=torch.float32, device="cpu"
                    ).exponential_(1.0, generator=clone)
                )
            )
            replay_states[i] = array(clone.get_state())
        checks = dict(
            uniform_prestate_replay_bytes=coins.tobytes()
            == np.concatenate(replay_uniforms).tobytes(),
            exponential_prestate_replay_bytes=noise.tobytes()
            == np.concatenate(replay_noise).tobytes(),
            private_rng_poststate_replay=all(
                after["generator_" + str(i)].tobytes() == replay_states[i].tobytes() for i in seeds
            ),
            accepted_equal=np.array_equal(snapshots["accepted"], accepted),
            accepted_schema=snapshots["accepted"].shape == accepted.shape
            and snapshots["accepted"].dtype == np.dtype("bool"),
            output_schema=after["output"].shape == (accepted.shape[0], accepted.shape[1] + 1)
            and after["output"].dtype == np.dtype("int64"),
            recovery_schema=recovered.shape == accepted.shape
            and recovered.dtype == np.dtype("int64"),
            residual_target_support=not np.any(
                residual[tensors["target"].numpy()[:, :-1].reshape(residual.shape) == 0] != 0
            ),
            output_equal=np.array_equal(after["output"], np.array(expected["output"])),
            residual_argmax_equal=np.array_equal(
                snapshots["recovered"], score_oracle.argmax(-1)[:, None]
            ),
            residual_score_bytes_equal=score_oracle.tobytes()
            == snapshots["residual_scores_after"].tobytes(),
            input_bytes_unchanged=all(
                before_inputs[k].tobytes() == after[k].tobytes() for k in tensors
            ),
            global_cpu_rng_unchanged=after["cpu_rng"].tobytes() == cpu_before.tobytes(),
            native_uniform_shape=coins.shape == accepted.shape,
            native_uniform_range=bool(np.all((coins >= 0) & (coins < 1))),
            native_exponential_positive=bool(np.all(noise > 0)),
            all_raw_finite=all(np.isfinite(v).all() for v in snapshots.values()),
            source_accepted_counter=int(after["accepted_counter"])
            == expected["source_accepted_counter"],
            emitted_counter=int(after["emitted_counter"]) == expected["emitted"],
            draft_counter=int(after["draft_counter"]) == expected["draft"],
            all_private_generators_advanced=all(
                before_states[str(i)].tobytes() != after["generator_" + str(i)].tobytes()
                for i in seeds
            ),
        )
        prescribed = case["prescribed_first_reject"]
        if prescribed is not None:
            checks["prescribed_first_reject"] = expected["first_reject"] == [
                accepted.shape[1] if v is None else v for v in prescribed
            ]
        findings = dict(
            id=case["id"],
            checks=checks,
            numeric_equal=all(checks.values()),
            expectation=expected,
            delta=case["delta"],
            raw_first=True,
            actual_draws="native CPU uniforms and exponentials only",
        )
        write_json(dest / "finding.json", findings)
        return findings
    except BaseException as error:
        primary = error
        raise
    finally:
        namespace["torch"], namespace["_multinomial"], namespace["solve_constraint"] = (
            original_torch,
            native_multinomial,
            original_solve,
        )
        if owner is not None:
            owner.__dict__.pop("_batch_modified_rejection_sampling", None)
        preserve(
            primary,
            lambda: write_json(
                dest / "events.json",
                dict(
                    native_uniform_calls=len(recorder.uniforms),
                    recovery_allocations=len(recorder.noise_allocations),
                    error=None if primary is None else repr(primary),
                ),
            ),
        )


def execute_uniform(
    torch: Any, namespace: dict[str, Any], control: dict[str, Any], dest: Path
) -> dict[str, Any]:
    """Finite seeded/global/mixed native uniform provider controls; scoped CPU state."""
    dest.mkdir()
    outside_state = torch.get_rng_state().clone()
    outside = array(outside_state)
    primary = None
    findings: dict[str, Any] = {}
    try:
        try:
            torch.default_generator.manual_seed(control["global_seed"])
            generators = {
                i: torch.Generator(device="cpu").manual_seed(seed)
                for i, seed in control["seeds"].items()
            }
            before = {"global_rng": array(torch.get_rng_state())}
            before.update(
                {"generator_" + str(i): array(g.get_state()) for i, g in generators.items()}
            )
            np.savez(dest / "before.npz", **before)
            owner = namespace["CactusRejectionSampler"](strict_mode=True, use_flashinfer=False)
            actual = owner._create_uniform_samples(
                generators or None, control["batch"], control["slots"] - 1, torch.device("cpu")
            )
            values = array(actual)
            np.savez(dest / "uniform.npz", uniform=values)
            after = {"uniform": values, "global_rng": array(torch.get_rng_state())}
            after.update(
                {"generator_" + str(i): array(g.get_state()) for i, g in generators.items()}
            )
            np.savez(dest / "after.npz", **after)
            # Independent draw-shape replay from archived pre-call states; no law inference.
            local = torch.Generator(device="cpu")
            local.set_state(torch.from_numpy(before["global_rng"]))
            expected = np.empty((control["batch"], control["slots"]), dtype=np.float32)
            if not generators:
                expected[:] = array(torch.rand(control["batch"], control["slots"], generator=local))
            else:
                unseeded = []
                private_expected_states = {}
                for i in range(control["batch"]):
                    if i not in generators:
                        unseeded.append(i)
                    else:
                        clone = torch.Generator(device="cpu")
                        clone.set_state(torch.from_numpy(before["generator_" + str(i)]))
                        expected[i] = array(torch.rand(1, control["slots"], generator=clone))[0]
                        private_expected_states[i] = array(clone.get_state())
                if unseeded:
                    expected[unseeded] = array(
                        torch.rand(len(unseeded), control["slots"], generator=local)
                    )
            checks = dict(
                shape=values.shape == expected.shape,
                dtype=str(values.dtype) == "float32",
                range=bool(np.all((values >= 0) & (values < 1))),
                explicit_prestate_replay_bytes=values.tobytes() == expected.tobytes(),
                global_poststate_replay=after["global_rng"].tobytes()
                == array(local.get_state()).tobytes(),
            )
            if generators:
                checks["private_generator_poststate_replay"] = all(
                    after["generator_" + str(i)].tobytes() == state.tobytes()
                    for i, state in private_expected_states.items()
                )
            findings = dict(
                id=control["id"],
                checks=checks,
                numeric_equal=all(checks.values()),
                actual_draws="native CPU torch.rand; no RNG-law claim",
            )
        except BaseException as error:
            primary = error
            raise
        finally:
            preserve(primary, lambda: torch.set_rng_state(outside_state))
        findings["checks"]["external_cpu_rng_restored"] = (
            outside.tobytes() == array(torch.get_rng_state()).tobytes()
        )
        findings["numeric_equal"] = all(findings["checks"].values())
        np.savez(dest / "restored.npz", cpu_rng=array(torch.get_rng_state()))
        write_json(dest / "finding.json", findings)
        return findings
    except BaseException as error:
        primary = error
        raise
    finally:
        preserve(
            primary,
            lambda: write_json(
                dest / "events.json",
                dict(
                    external_cpu_rng_restored=outside.tobytes()
                    == array(torch.get_rng_state()).tobytes(),
                    error=None if primary is None else repr(primary),
                ),
            ),
        )


def run(output: Path, work_seconds: float = 60.0) -> dict[str, Any]:
    if not np.isfinite(work_seconds) or work_seconds <= 0:
        raise ValueError("finite positive work_seconds required")
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + work_seconds
    report: dict[str, Any] = dict(status="starting", cases=[], unsupported=UNSUPPORTED)
    primary = None
    try:
        source = output / "source"
        source.mkdir()
        harness_bytes = Path(__file__).read_bytes()
        (source / "cactus_sequence_probe.py").write_bytes(harness_bytes)
        report["harness_sha256"] = hashlib.sha256(harness_bytes).hexdigest()
        buffers = {}
        for name, (rel, _) in SOURCE_PINS.items():
            buffers[name] = (ROOT / rel).read_bytes()
            (source / (name + ".txt")).write_bytes(buffers[name])
        verify_buffers(buffers)
        prepared = prepared_manifest()
        report["case_manifest_sha256"] = prepared["case_manifest_sha256"]
        write_json(output / "manifest.json", prepared)
        if time.monotonic() >= deadline:
            raise TimeoutError("CPU work deadline before Torch import")
        torch = importlib.import_module("torch")
        if torch.__version__.split("+")[0] != "2.5.1" or torch.get_default_dtype() != torch.float32:
            raise ValueError("requires Torch2.5.1 and original default FP32")
        report["runtime"] = dict(
            torch=torch.__version__,
            torch_git=torch.version.git_version,
            python=__import__("sys").version,
            numpy=np.__version__,
            executable=__import__("sys").executable,
            device="cpu",
            build=torch.__config__.show(),
        )
        global_before = array(torch.get_rng_state())
        np.savez(output / "global-before.npz", cpu_rng=global_before)
        events: list[dict[str, Any]] = []
        namespace = original_namespace(torch, buffers, events)
        for case in cases():
            report["active_case"] = case["id"]
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU work deadline before " + case["id"])
            report["cases"].append(execute_sequence(torch, namespace, case, output / case["id"]))
        for control in uniform_controls():
            report["active_case"] = control["id"]
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU work deadline before " + control["id"])
            report.setdefault("uniform_controls", []).append(
                execute_uniform(torch, namespace, control, output / control["id"])
            )
        if time.monotonic() >= deadline:
            raise TimeoutError("CPU work deadline after collection")
        np.savez(output / "global-after.npz", cpu_rng=array(torch.get_rng_state()))
        report["external_cpu_rng_restored"] = (
            global_before.tobytes() == array(torch.get_rng_state()).tobytes()
        )
        strict_path, relaxed_path = output / "interior_strict", output / "interior_relaxed"
        paired = {}
        for filename, fields in [
            (
                "before.npz",
                ["target", "draft", "candidates", "bonus", "generator_0", "generator_1"],
            ),
            ("after.npz", ["uniform_0", "uniform_1", "generator_0", "generator_1"]),
            ("recovery.npz", ["exponential_0"]),
        ]:
            with (
                np.load(strict_path / filename, allow_pickle=False) as a,
                np.load(relaxed_path / filename, allow_pickle=False) as b,
            ):
                paired.update(
                    {
                        filename + ":" + name: a[name].tobytes() == b[name].tobytes()
                        for name in fields
                    }
                )
        report["strict_relaxed_pair_immutable_inputs_and_draws"] = paired
        if Path(__file__).read_bytes() != harness_bytes:
            raise ValueError("probe source changed during CPU collection")
        report.update(
            status="sequence_operator_collection_complete",
            active_case=None,
            numeric_equal=all(c["numeric_equal"] for c in report["cases"])
            and all(c["numeric_equal"] for c in report["uniform_controls"])
            and report["external_cpu_rng_restored"]
            and all(paired.values()),
        )
        write_json(output / "callback-events.json", events)
        return report
    except BaseException as error:
        primary = error
        report.update(status="failed", error_type=type(error).__name__, error=repr(error))
        raise
    finally:
        preserve(primary, lambda: write_json(output / "report.json", report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--output", type=Path)
    parser.add_argument("--work-seconds", type=float, default=60.0)
    args = parser.parse_args()
    if args.output is None:
        print(json.dumps(preflight(), indent=2))
    else:
        run(args.output, args.work_seconds)
