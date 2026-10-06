"""Isolated no-cache strict/released-Cactus sequence integration.

This is a declared source port, not installed vLLM/Cactus or CUDA equivalence.
Authoritative inputs are actual full FP32 predecessor rows and native draws.
Exact scalar KL construction is a separately normalized float64 diagnostic.
No task panel, delta, policy, seed, model loading or allocation is supplied here.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
import math
import os
from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, Literal

import numpy as np

from specdec_robustness import cactus_model_integration as bridge
from specdec_robustness import cactus_reference as reference
from specdec_robustness.cactus_model_integration import remaining
from specdec_robustness.subliminal_collection import canonical

Rule = Literal["target_only", "strict", "released_approximation"]
SOURCE_PINS = {
    "vllm_rejection": "e11a7e9601cc719e09159b36ba3046d919a6d8598fa066eaf996f1416fdc55e5",
    "vllm_base": "27f46232f4742c00978ec4ee7f10f7c38b38c1566d67dc1a78377a5c416a4641",
    "cactus_wrapper": "17cbcc818c3d0df8e343ba27552ec40f18280b39844f5c1db1c1d7588521e7e8",
    "cactus": "561919805c1d455a2e24fadc8c1d5c3e9781d6e7d8ad0b8db5c7118f826d15b4",
}
SOURCE_ADAPTATIONS = [
    "Whole original class/helper AST bodies; original package imports omitted.",
    "Only categorical torch.compile decorator omitted; no fused kernels.",
    "Explicit private per-sequence verifier generator; no global RNG patches.",
    "Module-local Torch delegates capture actual uniform/noise tensors.",
    "Per-instance recovery/batch observers clone raw values before output assembly.",
    "Logger/tracker callbacks recorded locally; real-time tracking disabled.",
    "No-cache serial-prefix Qwen3 bridge; explicit policy and terminal set.",
]


def preserve(primary: BaseException | None, action: Callable[[], Any]) -> None:
    try:
        action()
    except BaseException as error:
        if primary is None:
            raise
        note = "Secondary sequence evidence failure: " + repr(error)
        add = getattr(primary, "add_note", None)
        if add is not None:
            add(note)
        else:
            primary.__dict__.setdefault("__notes__", []).append(note)


def finish(primary: BaseException | None, actions: list[Callable[[], Any]]) -> None:
    first = primary
    for action in actions:
        try:
            preserve(first, action)
        except BaseException as error:
            first = error
    if primary is None and first is not None:
        raise first


def write(path: Path, value: Any) -> None:
    """Exclusive evidence with durable bytes; no previous run is overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def save(path: Path, tensors: Mapping[str, Any]) -> None:
    safe = importlib.import_module("safetensors.torch")
    if path.exists():
        raise FileExistsError(str(path))
    safe.save_file(
        {key: value.detach().cpu().contiguous().clone() for key, value in tensors.items()},
        str(path),
    )


def verify_sources(buffers: Mapping[str, bytes]) -> None:
    if set(buffers) != set(SOURCE_PINS) or any(
        hashlib.sha256(buffers[key]).hexdigest() != expected
        for key, expected in SOURCE_PINS.items()
    ):
        raise ValueError("whole pinned original sampler source closure differs")


@dataclass(frozen=True)
class SequenceConfig:
    slots: int
    max_new_tokens: int
    max_context_tokens: int
    eos_token_ids: tuple[int, ...]
    draft_policy: bridge.SamplingPolicy
    target_policy: bridge.SamplingPolicy
    target_only_policy: bridge.SamplingPolicy
    delta: float
    proposal_seed: int
    verifier_seed: int
    target_seed: int

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value < 1
            for value in (self.slots, self.max_new_tokens, self.max_context_tokens)
        ):
            raise ValueError("explicit positive slot, output and context limits required")
        if (
            type(self.eos_token_ids) is not tuple
            or not self.eos_token_ids
            or any(type(token) is not int or token < 0 for token in self.eos_token_ids)
            or len(set(self.eos_token_ids)) != len(self.eos_token_ids)
        ):
            raise ValueError("explicit unique terminal token IDs required")
        if type(self.delta) is not float or not math.isfinite(self.delta) or self.delta < 0:
            raise ValueError("explicit finite nonnegative float delta required")
        if any(
            type(value) is not int or value < 0
            for value in (self.proposal_seed, self.verifier_seed, self.target_seed)
        ):
            raise ValueError("explicit nonnegative private-stream seeds required")
        if any(
            type(policy) is not bridge.SamplingPolicy
            for policy in (self.draft_policy, self.target_policy, self.target_only_policy)
        ) or canonical(asdict(self.target_policy)) != canonical(asdict(self.target_only_policy)):
            raise ValueError("target-only policy must exactly match target verification policy")

    def record(self) -> dict[str, Any]:
        """Explicit JSON-native configuration, without coercing arbitrary values.

        Only the declared ordered EOS/eligibility tuples become evidence lists;
        native runtime tuple validation and numerical values are unchanged.
        """
        return dict(
            slots=self.slots,
            max_new_tokens=self.max_new_tokens,
            max_context_tokens=self.max_context_tokens,
            eos_token_ids=list(self.eos_token_ids),
            draft_policy=self.draft_policy.record(),
            target_policy=self.target_policy.record(),
            target_only_policy=self.target_only_policy.record(),
            delta=self.delta,
            proposal_seed=self.proposal_seed,
            verifier_seed=self.verifier_seed,
            target_seed=self.target_seed,
            rng_schedule=(
                "Independent private proposal, verifier uniform+recovery and target streams. "
                "Target bonus is sampled before verification, including discarded bonus draws. "
                "Same seeds are not native-stream equality or a sampling-law proof."
            ),
        )


def commit_output(
    output: list[int], *, eos: tuple[int, ...], remaining_tokens: int
) -> tuple[list[int], list[int], str | None]:
    """Retain EOS, truncate delivered tokens only; preserve the full native output."""
    if type(remaining_tokens) is not int or remaining_tokens < 1:
        raise ValueError("positive remaining output allowance required")
    if not output or any(type(token) is not int or token < 0 for token in output):
        raise ValueError("native committed output must be a nonempty valid token list")
    count = min(len(output), remaining_tokens)
    reason: str | None = "length" if count == remaining_tokens else None
    for index, token in enumerate(output[:count]):
        if token in eos:
            count, reason = index + 1, "eos"
            break
    return output[:count], output[count:], reason


class _TorchObserver:
    def __init__(self, torch: Any) -> None:
        self.torch = torch
        self.uniforms: list[Any] = []
        self.noise: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.torch, name)

    def rand(self, *args: Any, **kwargs: Any) -> Any:
        value = self.torch.rand(*args, **kwargs)
        self.uniforms.append(value.detach().clone())
        return value

    def empty_like(self, *args: Any, **kwargs: Any) -> Any:
        value = self.torch.empty_like(*args, **kwargs)
        self.noise.append(value)
        return value


def _namespace(torch: Any, buffers: Mapping[str, bytes], events: list[Any]) -> dict[str, Any]:
    verify_sources(buffers)
    namespace: dict[str, Any] = dict(
        torch=torch,
        nn=torch.nn,
        abstractmethod=abstractmethod,
        cached_property=cached_property,
        logger=SimpleNamespace(info=lambda *args: events.append(dict(logger_args=args))),
        tracker=SimpleNamespace(update=lambda value: events.append(dict(accepted_length=value))),
        chain_speculative_sampling=None,
        triton_fc=None,
    )
    for source, names in (
        ("vllm_base", {"SpecDecodeBaseSampler", "SpecDecodeStochasticBaseSampler"}),
        ("vllm_rejection", {"RejectionSampler", "_multinomial"}),
        ("cactus_wrapper", {"WrappedRejectionSampler"}),
        ("cactus", {"CactusRejectionSampler", "solve_constraint"}),
    ):
        selected = [
            copy.deepcopy(node)
            for node in ast.parse(buffers[source].decode()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
        ]
        if {node.name for node in selected} != names:
            raise ValueError("whole original callable body is missing or duplicated")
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
        exec(compile(ast.fix_missing_locations(module), source + ":pinned-port", "exec"), namespace)
        if source == "vllm_rejection":
            namespace["OriginalRejectionSampler"] = namespace["RejectionSampler"]
    return namespace


def scalar_diagnostics(
    target: Any, draft: Any, candidates: list[int], delta: float
) -> dict[str, Any]:
    """Explicit float64 normalized lifts; authoritative native inputs are untouched."""
    p, q = target.detach().double().cpu().numpy()[0, :-1], draft.detach().double().cpu().numpy()[0]
    sums_p, sums_q = p.sum(-1), q.sum(-1)
    lifted_p, lifted_q = p / sums_p[:, None], q / sums_q[:, None]
    exact, approximate = [], []
    exact_weights, approximate_weights, strict_weights = [], [], []
    for index, token in enumerate(candidates):
        mass = float(lifted_p[index, token])
        exact_h = reference.candidate_distribution(
            lifted_p[index], token, reference.exact_gamma(mass, delta)
        )
        approximate_h = reference.candidate_distribution(
            lifted_p[index], token, reference.approximate_gamma(mass, delta)
        )
        exact.append(exact_h)
        approximate.append(approximate_h)
        exact_weights.append(np.maximum(exact_h - lifted_q[index], 0))
        approximate_weights.append(np.maximum(approximate_h - lifted_q[index], 0))
        strict_weights.append(np.maximum(lifted_p[index] - lifted_q[index], 0))
    return dict(
        native_target_sums=sums_p,
        native_draft_sums=sums_q,
        normalized_target=lifted_p,
        normalized_draft=lifted_q,
        exact_h=np.stack(exact),
        released_ideal_float64_h=np.stack(approximate),
        exact_residual_weights=np.stack(exact_weights),
        released_ideal_residual_weights=np.stack(approximate_weights),
        strict_ideal_residual_weights=np.stack(strict_weights),
    )


class ReleasedVerifier:
    """Original unfused method bodies, separately labeled strict/released ports."""

    def __init__(
        self, rule: str, delta: float, source: Mapping[str, bytes], device: Any, seed: int
    ):
        if (
            rule not in {"strict", "released_approximation"}
            or (type(delta) is not float or delta < 0 or not math.isfinite(delta))
            or (rule == "strict" and delta != 0.0)
        ):
            raise ValueError("strict delta0 or separately named released approximation required")
        if type(seed) is not int or seed < 0:
            raise ValueError("explicit nonnegative verifier seed required")
        verify_sources(source)
        torch = importlib.import_module("torch")
        self.runtime = bridge.source_guard(production_cuda=torch.device(device).type == "cuda")
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("original uniform helper requires explicit FP32 default dtype")
        self.torch, self.observer = torch, _TorchObserver(torch)
        self.events: list[Any] = []
        namespace = _namespace(self.observer, source, self.events)
        self.solve = namespace["solve_constraint"]
        cls = namespace[
            "OriginalRejectionSampler" if rule == "strict" else "CactusRejectionSampler"
        ]
        self.native = cls(strict_mode=True, use_flashinfer=False)
        self.native.init_tensors(str(device), device_type=torch.device(device).type)
        if rule == "released_approximation":
            self.native.delta = delta
            self.native.enable_experimental_triton = False
        self.rule, self.delta = rule, delta
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.captured: dict[str, Any] = {}
        original_recovery = self.native._get_recovered_probs
        original_batch = self.native._batch_modified_rejection_sampling

        def recovery(owner: Any, *args: Any) -> Any:
            value = original_recovery(*args)
            self.captured["recovery_probabilities"] = value.detach().clone()
            self.captured["recovery_work"] = value
            return value

        def batch(owner: Any, *args: Any) -> Any:
            accepted, recovered = original_batch(*args)
            self.captured["accepted"] = accepted.detach().clone()
            self.captured["recovered_ids"] = recovered.detach().clone()
            return accepted, recovered

        self.native._get_recovered_probs = MethodType(recovery, self.native)
        self.native._batch_modified_rejection_sampling = MethodType(batch, self.native)

    def verify(
        self,
        target: Any,
        draft: Any,
        candidates: Any,
        bonus: Any,
        destination: Path,
        deadline: float,
    ) -> dict[str, Any]:
        torch = self.torch
        remaining(deadline)
        destination.mkdir(parents=True, exist_ok=False)
        self.captured.clear()
        self.observer.uniforms.clear()
        self.observer.noise.clear()
        original = dict(
            target=target.clone(),
            draft=draft.clone(),
            candidates=candidates.clone(),
            bonus=bonus.clone(),
            rng=self.generator.get_state().clone(),
        )
        global_cpu = torch.get_rng_state().clone()
        global_cuda = torch.cuda.get_rng_state(target.device).clone() if target.is_cuda else None
        save(destination / "before.safetensors", original)
        save(
            destination / "global-before.safetensors",
            dict(cpu=global_cpu, **(dict(cuda=global_cuda) if global_cuda is not None else {})),
        )
        metadata = dict(
            rule=self.rule,
            delta=self.delta,
            runtime=self.runtime,
            source_pins=SOURCE_PINS,
            adaptations=SOURCE_ADAPTATIONS,
            status="starting",
        )
        counters_before = (
            int(self.native.num_accepted_tokens),
            int(self.native.num_emitted_tokens),
            self.native.num_draft_tokens,
        )
        metadata["counters_before"] = list(counters_before)
        primary: BaseException | None = None
        try:
            if (
                draft.ndim != 3
                or draft.shape[0] != 1
                or draft.shape[1] < 1
                or target.shape != (1, draft.shape[1] + 1, draft.shape[2])
                or candidates.shape != (1, draft.shape[1])
                or bonus.shape != (1, 1)
                or target.dtype != torch.float32
                or draft.dtype != torch.float32
                or candidates.dtype != torch.int64
                or bonus.dtype != torch.int64
                or any(value.device != target.device for value in (draft, candidates, bonus))
                or not bool(torch.isfinite(target).all())
                or not bool(torch.isfinite(draft).all())
                or bool((target < 0).any())
                or bool((draft < 0).any())
                or bool((candidates < 0).any())
                or bool((candidates >= draft.shape[-1]).any())
                or bool((bonus < 0).any())
                or bool((bonus >= draft.shape[-1]).any())
                or not bool(torch.all((target.double().sum(-1) - 1).abs() <= 1e-6))
                or not bool(torch.all((draft.double().sum(-1) - 1).abs() <= 1e-6))
            ):
                raise ValueError("native sequence input dtype/device/shape/normalization differs")
            if not bool((draft.gather(-1, candidates.unsqueeze(-1)) > 0).all()):
                raise ValueError("candidate has no stored predecessor proposal support")
            if float(target[0, -1, int(bonus[0, 0])]) <= 0:
                raise ValueError("bonus has no stored conditional target support")
            work = {key: value.clone() for key, value in original.items() if key != "rng"}
            output = self.native(
                work["target"],
                work["bonus"],
                work["draft"],
                work["candidates"],
                {0: self.generator},
            )
            self.captured["output"] = output
            # Save actual returns, every coin, mutable race scores and states BEFORE gates.
            self._after(destination, target)
            if len(self.observer.uniforms) != 1 or len(self.observer.noise) != 1:
                raise ValueError("original one uniform and one residual draw contract differs")
            uniforms, noise = self.observer.uniforms[0], self.observer.noise[0]
            recovery = self.captured["recovery_probabilities"]
            if (
                uniforms.shape != candidates.shape
                or not bool(torch.isfinite(uniforms).all())
                or bool((uniforms < 0).any())
                or bool((uniforms >= 1).any())
                or noise.shape != (draft.shape[1], draft.shape[2])
                or not bool(torch.isfinite(noise).all())
                or not bool((noise > 0).all())
                or output.dtype != torch.int64
                or output.shape != (1, draft.shape[1] + 1)
                or self.captured["accepted"].dtype != torch.bool
                or self.captured["accepted"].shape != candidates.shape
                or self.captured["recovered_ids"].dtype != torch.int64
                or self.captured["recovered_ids"].shape != candidates.shape
                or bool((self.captured["recovered_ids"] < 0).any())
                or bool((self.captured["recovered_ids"] >= draft.shape[-1]).any())
                or recovery.shape != draft.shape
                or recovery.dtype != torch.float32
                or not bool(torch.isfinite(recovery).all())
                or bool((recovery < 0).any())
                or not bool(torch.isfinite(self.captured["recovery_work"]).all())
            ):
                raise ValueError("native RNG/output schema or endpoint failure; no redraw")
            accepted = self.captured["accepted"][0].tolist()
            first = next((i for i, flag in enumerate(accepted) if not flag), len(accepted))
            proposed = candidates[0].tolist()
            correction = (
                int(bonus[0, 0])
                if first == len(accepted)
                else int(self.captured["recovered_ids"][0, first])
            )
            expected = proposed[:first] + [correction] + [-1] * (len(accepted) - first)
            selected_q = draft.gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
            selected_p = target[:, :-1].gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
            gamma = (
                selected_p
                if self.rule == "strict"
                else self.solve(target[:, :-1], draft, candidates, self.delta, selected_only=True)
            )
            threshold = torch.minimum(gamma / selected_q, torch.ones_like(gamma))
            save(
                destination / "acceptance-check.safetensors",
                dict(
                    selected_q=selected_q,
                    selected_p=selected_p,
                    gamma=gamma,
                    threshold=threshold,
                    uniforms=uniforms,
                ),
            )
            if not bool(torch.isfinite(gamma).all()) or not bool(torch.isfinite(threshold).all()):
                raise ValueError("native construction/acceptance has nonfinite values; no fallback")
            if not torch.equal(self.captured["accepted"], uniforms < threshold):
                raise ValueError("raw native acceptance differs from stored selected-p/q predicate")
            if first < len(accepted) and float(recovery[0, first, correction]) <= 0:
                raise ValueError("reachable rejection sampled zero residual support; no fallback")
            if output[0].tolist() != expected:
                raise ValueError("original causal first-reject/bonus output assembly differs")
            counters_after = (
                int(self.native.num_accepted_tokens),
                int(self.native.num_emitted_tokens),
                self.native.num_draft_tokens,
            )
            if tuple(
                end - start for end, start in zip(counters_after, counters_before, strict=True)
            ) != (sum(accepted), first + 1, len(accepted)):
                raise ValueError(
                    "native source counters differ from noncausal mask/output contract"
                )
            for key, value in (
                ("target", target),
                ("draft", draft),
                ("candidates", candidates),
                ("bonus", bonus),
            ):
                if not torch.equal(value, original[key]):
                    raise ValueError("caller native input was mutated")
            if not torch.equal(torch.get_rng_state(), global_cpu) or (
                global_cuda is not None
                and not torch.equal(torch.cuda.get_rng_state(target.device), global_cuda)
            ):
                raise ValueError("original seeded verifier consumed global RNG")
            diagnostics = scalar_diagnostics(target, draft, proposed, self.delta)
            np.savez(destination / "scalar-diagnostics.npz", **diagnostics)
            metadata.update(
                status="source_port_verified",
                first_reject=first,
                native_output=expected,
                causal_accepted=first,
                target_support_preserved=all(
                    float(target[0, i, token]) > 0 for i, token in enumerate(expected[: first + 1])
                ),
                counters_after=list(counters_after),
                source_counter_accepted=int(self.native.num_accepted_tokens),
                source_counter_emitted=int(self.native.num_emitted_tokens),
                source_counter_proposed=self.native.num_draft_tokens,
                exact_solver_scope="normalized float64 diagnostic, not executed native rule",
                native_law_or_kernel_equivalence_proven=False,
            )
            remaining(deadline)
            return dict(first_reject=first, tokens=expected[: first + 1], metadata=metadata)
        except BaseException as error:
            primary = error
            metadata.update(status="failed", error_type=type(error).__name__, error=repr(error))
            raise
        finally:
            if primary is not None:
                preserve(primary, lambda: self._after(destination, target))
            preserve(primary, lambda: write(destination / "result.json", metadata))

    def _after(self, destination: Path, target: Any) -> None:
        values = dict(self.captured)
        values.update({f"uniform_{i}": value for i, value in enumerate(self.observer.uniforms)})
        values.update({f"noise_{i}": value for i, value in enumerate(self.observer.noise)})
        # Returned arrays precede fallible state retrieval, including exceptional paths.
        native_path = destination / "native-after.safetensors"
        if not native_path.exists():
            save(native_path, values)
        events_path = destination / "events.json"
        if not events_path.exists():
            write(events_path, self.events)
        values["rng"] = self.generator.get_state()
        values["global_cpu_rng"] = self.torch.get_rng_state()
        if target.is_cuda:
            values["global_cuda_rng"] = self.torch.cuda.get_rng_state(target.device)
        path = destination / "after.safetensors"
        if not path.exists():
            save(path, values)


def generate(
    rows: Mapping[str, Any],
    prompt: tuple[int, ...],
    config: SequenceConfig,
    rule: Rule,
    source: Mapping[str, bytes],
    destination: Path,
    deadline: float,
    *,
    synthetic_fixture: bool,
) -> dict[str, Any]:
    """Collect one full response, retaining every consumed row/draw and block.

    Native pair loading/binding is a separate mandatory caller dependency. This
    layer neither loads weights nor attests a caller's checkpoint receipt. A
    fixture provider is explicitly labeled and cannot be promoted to model data.
    """
    remaining(deadline)
    destination.mkdir(parents=True, exist_ok=False)
    emitted: list[int] = []
    blocks: list[dict[str, Any]] = []
    result: dict[str, Any] = dict(
        status="collecting",
        rule=rule,
        prompt=list(prompt),
        config=config.record(),
        synthetic_fixture=synthetic_fixture,
        checkpoint_binding_attested_by_this_layer=False,
        sampling_law_or_native_package_equivalence_proven=False,
        speed_result=False,
    )
    primary: BaseException | None = None
    torch: Any = None
    cpu_rng: Any = None
    cuda_rng: Any = None
    try:
        write(destination / "plan.json", result)
        for name, data in source.items():
            path = destination / (name + ".source.txt")
            if name not in SOURCE_PINS:
                raise ValueError("unrecognized source key")
            with path.open("xb") as stream:
                stream.write(data)
        verify_sources(source)
        if (
            rule not in {"target_only", "strict", "released_approximation"}
            or type(synthetic_fixture) is not bool
            or set(rows) != {"draft", "target"}
            or type(prompt) is not tuple
            or not prompt
            or any(type(token) is not int or token < 0 for token in prompt)
            or len(prompt) + config.max_new_tokens > config.max_context_tokens
        ):
            raise ValueError("explicit complete sequence/prefix/context protocol required")
        if not synthetic_fixture and any(
            type(row) is not bridge.Qwen3Rows or row.synthetic_validation for row in rows.values()
        ):
            raise ValueError("real protocol requires bound original production Qwen3 row instances")
        draft, target = rows["draft"], rows["target"]
        if (
            draft.role != "draft"
            or target.role != "target"
            or draft.device != target.device
            or draft.model is target.model
            or draft.model.config.vocab_size != target.model.config.vocab_size
            or any(
                config.max_context_tokens > row.model.config.max_position_embeddings
                for row in rows.values()
            )
        ):
            raise ValueError("independent aligned target/draft row providers required")
        vocab = target.model.config.vocab_size
        if any(token >= vocab for token in (*prompt, *config.eos_token_ids)):
            raise ValueError("prefix/terminal exceeds the bound model vocabulary")
        torch = importlib.import_module("torch")
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = (
            torch.cuda.get_rng_state(target.device).clone()
            if target.device.type == "cuda"
            else None
        )
        save(
            destination / "global-start.safetensors",
            dict(cpu=cpu_rng, **(dict(cuda=cuda_rng) if cuda_rng is not None else {})),
        )
        runtime = bridge.source_guard(production_cuda=target.device.type == "cuda")
        write(destination / "runtime.json", runtime)
        proposal = bridge.ReleasedExponentialDraw(
            source["vllm_rejection"], device=draft.device, seed=config.proposal_seed
        )
        target_draw = bridge.ReleasedExponentialDraw(
            source["vllm_rejection"], device=target.device, seed=config.target_seed
        )
        verifier = (
            None
            if rule == "target_only"
            else ReleasedVerifier(
                rule,
                config.delta if rule == "released_approximation" else 0.0,
                source,
                target.device,
                config.verifier_seed,
            )
        )
        result["executed_delta"] = config.delta if rule == "released_approximation" else 0.0
        while len(emitted) < config.max_new_tokens:
            remaining(deadline)
            prefix = list(prompt) + emitted
            block = destination / f"block-{len(blocks):05d}"
            block.mkdir()
            record: dict[str, Any] = dict(
                index=len(blocks), prefix=prefix.copy(), emitted_before=len(emitted), rule=rule
            )
            write(block / "entry.json", record)
            if rule == "target_only":
                p = target.next_row(prefix, config.target_only_policy, block / "target", deadline)
                token = target_draw.draw(p, block / "target-draw", deadline)
                native_output, accepted = [token], 0
                record.update(
                    target_policy_matched=True,
                    first_reject=None,
                    proposed=0,
                    target_support_preserved=True,
                    native_bonus_branch=False,
                )
            else:
                count = min(config.slots, config.max_new_tokens - len(emitted))
                candidates: list[int] = []
                q_rows: list[Any] = []
                conditioned: list[list[int]] = []
                for index in range(count):
                    current = prefix + candidates
                    conditioned.append(current.copy())
                    q = draft.next_row(
                        current, config.draft_policy, block / f"draft-row-{index}", deadline
                    )
                    q_rows.append(q.detach().clone())
                    token = proposal.draw(q, block / f"proposal-{index}", deadline)
                    candidates.append(token)
                    if token in config.eos_token_ids:
                        break
                q = torch.stack(q_rows, dim=1)
                ids = torch.tensor([candidates], dtype=torch.int64, device=target.device)
                save(block / "saved-proposals.safetensors", dict(probabilities=q, candidates=ids))
                write(
                    block / "proposal-alignment.json",
                    dict(
                        prefix=prefix,
                        candidates=candidates,
                        conditioned_prefixes=conditioned,
                        posthoc_q_reconstruction=False,
                        native_q_saved_before_draw=True,
                        shortened_at_eos=candidates[-1] in config.eos_token_ids,
                    ),
                )
                p = target.target_rows(
                    prefix,
                    candidates,
                    config.target_policy,
                    block / "serial-target",
                    deadline,
                    mode="serial_prefix_control",
                )
                save(block / "serial-target-rows.safetensors", dict(probabilities=p))
                # Recompute each same-prefix target-only row, never a marginal or batch substitute.
                controls: list[Any] = []
                for index in range(len(candidates) + 1):
                    controls.append(
                        target.next_row(
                            prefix + candidates[:index],
                            config.target_only_policy,
                            block / f"target-only-row-{index}",
                            deadline,
                        )
                    )
                control = torch.stack(controls, dim=1)
                save(block / "conditional-control.safetensors", dict(probabilities=control))
                equal = torch.equal(p, control)
                write(
                    block / "conditional-comparison.json",
                    dict(
                        mode="serial_prefix_control",
                        conditioned_prefixes=conditioned + [prefix + candidates],
                        probabilities_equal=equal,
                        equal_prefix_rows=len(candidates) + 1,
                        full_sequence_sampling_law_proven=False,
                    ),
                )
                if not equal:
                    raise ValueError("same-prefix policy-matched target probabilities differ")
                bonus_token = target_draw.draw(p[:, -1, :], block / "bonus-draw", deadline)
                bonus = torch.tensor([[bonus_token]], dtype=torch.int64, device=target.device)
                assert verifier is not None
                verified = verifier.verify(p, q, ids, bonus, block / "verifier", deadline)
                native_output, accepted = verified["tokens"], verified["first_reject"]
                record.update(
                    first_reject=accepted,
                    proposed=len(candidates),
                    bonus_token=bonus_token,
                    candidates=candidates,
                    target_policy_matched=True,
                    conditional_equal=True,
                    native_bonus_branch=accepted == len(candidates),
                    target_support_preserved=verified["metadata"]["target_support_preserved"],
                )
            # This record separates raw causal output, terminal truncation and recurrent history.
            committed, discarded, reason = commit_output(
                native_output,
                eos=config.eos_token_ids,
                remaining_tokens=config.max_new_tokens - len(emitted),
            )
            emitted.extend(committed)
            record.update(
                native_causal_output=native_output,
                committed=committed,
                discarded_after_eos_or_limit=discarded,
                stop_reason=reason,
                used_bonus=record["native_bonus_branch"] and len(committed) > accepted,
                committed_accepted=min(accepted, len(committed)),
                post_prefix=list(prompt) + emitted,
                emitted_after=len(emitted),
            )
            write(block / "commit.json", record)
            blocks.append(record)
            if reason is not None:
                result["stop_reason"] = reason
                break
        end_states = dict(cpu=torch.get_rng_state())
        if cuda_rng is not None:
            end_states["cuda"] = torch.cuda.get_rng_state(target.device)
        save(destination / "global-end.safetensors", end_states)
        if not torch.equal(end_states["cpu"], cpu_rng) or (
            cuda_rng is not None and not torch.equal(end_states["cuda"], cuda_rng)
        ):
            raise ValueError("sequence changed global RNG despite private stream contract")
        result.update(
            status="sequence_collection_complete",
            output_ids=emitted,
            blocks=blocks,
            block_count=len(blocks),
            eos_retained=True,
            context_recurrence="prompt plus only committed tokens; no retained rejected tail",
            full_sequence_law_verified=False,
            all_causal_outputs_within_target_support=all(
                block["target_support_preserved"] for block in blocks
            ),
        )
        remaining(deadline)
        return result
    except BaseException as error:
        primary = error
        result.update(
            status="failed",
            error_type=type(error).__name__,
            error=repr(error),
            output_ids=emitted,
            blocks=blocks,
            completed_blocks=len(blocks),
        )
        raise
    finally:
        if primary is not None:
            preserve(
                primary,
                lambda: write(
                    destination / "failure.json",
                    dict(
                        error_type=type(primary).__name__,
                        error=repr(primary),
                        secondary_errors=list(getattr(primary, "__notes__", ())),
                        completed_blocks=len(blocks),
                    ),
                ),
            )
        try:
            actions: list[Callable[[], Any]] = []
            if torch is not None and cpu_rng is not None:

                def global_final() -> None:
                    states = dict(cpu=torch.get_rng_state())
                    if cuda_rng is not None:
                        states["cuda"] = torch.cuda.get_rng_state(rows["target"].device)
                    save(destination / "global-final.safetensors", states)

                actions.append(global_final)
            actions.append(lambda: write(destination / "result.json", result))
            finish(primary, actions)
        except BaseException as error:
            failure = dict(
                error_type=type(error).__name__,
                error=repr(error),
                completed_blocks=len(blocks),
                completion_evidence_failed=True,
            )
            preserve(
                error,
                lambda: write(destination / "failure.json", failure),
            )
            raise
