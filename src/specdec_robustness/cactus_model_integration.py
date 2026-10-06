"""Native Qwen3 probability-row bridge, not a completed Cactus serving port.

No model or Torch import occurs at module import. Draft rows are captured before
proposal draws and never reconstructed from later selected-candidate marginals.
Exact construction, released approximation and strict acceptance remain separate
consumers of this interface; this module implements no acceptance decision.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from specdec_robustness.subliminal_collection import canonical

TORCH_GIT = "cf30153c4c131c8164ee7798e5022d810682e2cb"
REJECTION_SOURCE_SHA = "e11a7e9601cc719e09159b36ba3046d919a6d8598fa066eaf996f1416fdc55e5"
TRANSFORMERS_SOURCES = {
    "modeling_utils.py": "b8467e1ada952862d2e4d76632475ac2f9fa198121d0e1ce64fa393ea3773e16",
    "models/qwen3/modeling_qwen3.py": (
        "fbdcfeeb1b54135ca67ba7df924da92f4b264e1252b517eea2de989289ebaeab"
    ),
    "models/qwen3/configuration_qwen3.py": (
        "49d9ccd0f29ccd977b93dba2004f84b867891b3d0509b71fd8ba3ed01054e64d"
    ),
    "masking_utils.py": "7fd2bf34f3abc87953a500c0d53e3e633e5efba10aebcc4dc11422e5769092dd",
    "generation/logits_process.py": (
        "c2cb748555325f429689a12cb4a9607dd3e2f9503b4eca6287702790c14fd780"
    ),
}


def remaining(deadline: float) -> float:
    """Reject invalid caller deadlines before any native work or evidence creation."""
    if not math.isfinite(deadline):
        raise TimeoutError("Cactus shared deadline must be finite")
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("Cactus shared deadline exhausted")
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def tensors(path: Path, values: dict[str, Any], deadline: float) -> None:
    remaining(deadline)
    safe = importlib.import_module("safetensors.torch")
    safe.save_file(
        {name: value.detach().cpu().contiguous().clone() for name, value in values.items()},
        str(path),
    )
    remaining(deadline)


def loading_info_record(info: Any) -> dict[str, Any]:
    """Lossless JSON evidence for the pinned Transformers5.5.3 loading schema.

    LoadStateDictInfo.to_dict returns three sets and one list. Mismatch tuples
    may contain torch.Size values; each container/scalar type is explicit, set
    membership is sorted by its complete encoded bytes, and dict order is saved.
    This never mutates or replaces the native object used by the loading gate.
    Unknown types, including nonfinite numbers, are refused rather than stringified.
    """
    fields = {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"}
    if type(info) is not dict or set(info) != fields:
        raise ValueError("native loading info must have the pinned four-field dictionary schema")

    def string(value: Any) -> dict[str, Any]:
        if type(value) is not str:
            raise ValueError("native loading keys/error messages must be exact strings")
        return {"python_type": "builtins.str", "value": value}

    def shape(value: Any) -> dict[str, Any]:
        if type(value) is tuple:
            name = "builtins.tuple"
        elif (
            type(value).__module__ == "torch"
            and type(value).__name__ == "Size"
            and type(value) is importlib.import_module("torch").Size
        ):
            name = "torch.Size"
        else:
            raise ValueError("native mismatch shape must be an exact tuple or torch.Size")
        if any(type(dimension) is not int for dimension in value):
            raise ValueError("native mismatch shape dimensions must be exact integers")
        return {
            "python_type": name,
            "items": [{"python_type": "builtins.int", "value": dimension} for dimension in value],
        }

    encoded = {}
    for key, value in info.items():
        if key == "error_msgs":
            if type(value) is not list:
                raise ValueError("native loading error_msgs must be an exact list")
            encoded[key] = {"python_type": "builtins.list", "items": [string(v) for v in value]}
            continue
        if type(value) is not set:
            raise ValueError("native loading key collections must be exact sets")
        items = []
        for member in value:
            if key == "mismatched_keys":
                if type(member) is not tuple or len(member) != 3:
                    raise ValueError("native mismatches must be exact name/loaded/expected tuples")
                items.append(
                    {
                        "python_type": "builtins.tuple",
                        "items": [string(member[0]), shape(member[1]), shape(member[2])],
                    }
                )
            else:
                items.append(string(member))
        items.sort(key=lambda item: json.dumps(item, sort_keys=True, allow_nan=False))
        encoded[key] = {"python_type": "builtins.set", "items": items}
    return {
        "schema_version": 1,
        "encoding": "typed-python-loading-info-v1",
        "python_type": "builtins.dict",
        "field_order": list(info),
        "fields": encoded,
    }


def source_guard(*, production_cuda: bool) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    expected = "2.13.0+cu130" if production_cuda else "2.13.0"
    if torch.__version__ != expected or torch.version.git_version != TORCH_GIT:
        raise ValueError("Torch runtime differs from the reviewed Qwen3 port target")
    if transformers.__version__ != "5.5.3" or transformers.__file__ is None:
        raise ValueError("Transformers must be the reviewed 5.5.3 implementation")
    root = Path(transformers.__file__).resolve().parent
    actual = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in TRANSFORMERS_SOURCES
    }
    if actual != TRANSFORMERS_SOURCES:
        raise ValueError("actual model/masking/processor source differs")
    if production_cuda and (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or torch.version.cuda != "13.0"
        or "H100" not in torch.cuda.get_device_name(0)
    ):
        raise ValueError("native production binding requires a single H100/CUDA13.0")
    return {
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "transformers": transformers.__version__,
        "sources": actual,
        "production_cuda": production_cuda,
        "compiled_kernel_equivalence_proven": False,
    }


@dataclass(frozen=True)
class SamplingPolicy:
    """All choices explicit; no hidden model generation config or processor defaults."""

    temperature: float
    top_k: int | None
    top_p: float | None
    allowed_token_ids: tuple[int, ...] | None

    def __post_init__(self) -> None:
        if (
            type(self.temperature) is not float
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("stochastic policy requires explicit positive float temperature")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k < 1):
            raise ValueError("top_k must be a positive integer or explicit None")
        if self.top_p is not None and (type(self.top_p) is not float or not 0 < self.top_p <= 1):
            raise ValueError("top_p must be a float in (0,1] or explicit None")
        if self.allowed_token_ids is not None and (
            type(self.allowed_token_ids) is not tuple
            or not self.allowed_token_ids
            or any(type(x) is not int or x < 0 for x in self.allowed_token_ids)
            or len(set(self.allowed_token_ids)) != len(self.allowed_token_ids)
        ):
            raise ValueError("eligible IDs must be an explicit unique nonempty tuple")

    def record(self) -> dict[str, Any]:
        """Declared JSON evidence schema; runtime eligibility remains a tuple."""
        return {
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "allowed_token_ids": (
                None if self.allowed_token_ids is None else list(self.allowed_token_ids)
            ),
        }


def policy_probabilities(logits: Any, prefix: Any, policy: SamplingPolicy) -> tuple[Any, Any]:
    torch = importlib.import_module("torch")
    processors = importlib.import_module("transformers.generation.logits_process")
    if logits.ndim != 2 or logits.shape[0] != 1 or not bool(torch.isfinite(logits).all()):
        raise ValueError("require one finite raw next-token logit row")
    scores = logits.float().clone()
    # Order is part of this declared port: explicit eligibility, temperature, top-k, top-p.
    if policy.allowed_token_ids is not None:
        if max(policy.allowed_token_ids) >= scores.shape[-1]:
            raise ValueError("eligible token exceeds vocabulary")
        allowed = torch.zeros_like(scores, dtype=torch.bool)
        allowed[:, list(policy.allowed_token_ids)] = True
        scores.masked_fill_(~allowed, float("-inf"))
    scores = processors.TemperatureLogitsWarper(policy.temperature)(prefix, scores)
    if policy.top_k is not None:
        scores = processors.TopKLogitsWarper(policy.top_k, min_tokens_to_keep=1)(prefix, scores)
    if policy.top_p is not None:
        scores = processors.TopPLogitsWarper(policy.top_p, min_tokens_to_keep=1)(prefix, scores)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    if not bool(torch.isfinite(probs).all()) or not torch.allclose(
        probs.double().sum(-1),
        torch.ones(1, dtype=torch.float64, device=probs.device),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("processed row is not a finite normalized native distribution")
    return scores, probs


class Qwen3Rows:
    """No-cache correctness interface; production weights must be independently bound.

    Serial target rows use the same prefix-shaped model calls as target-only. Batched
    causal target verification is an explicitly separate diagnostic until native
    precision and full strict sequence controls have passed.
    """

    def __init__(self, model: Any, role: str, *, synthetic_validation: bool):
        torch = importlib.import_module("torch")
        qwen = importlib.import_module("transformers.models.qwen3.modeling_qwen3")
        if role not in {"draft", "target"}:
            raise ValueError("explicit target or draft role required")
        if (
            type(model) is not qwen.Qwen3ForCausalLM
            or model.forward.__func__ is not qwen.Qwen3ForCausalLM.forward
        ):
            raise ValueError("model is not the original bound Qwen3ForCausalLM forward")
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("row model must be eval and completely frozen")
        if model.config._attn_implementation != "eager" or model.config.attention_dropout != 0:
            raise ValueError("requires explicit zero-dropout eager attention")
        if model.use_kernels:
            raise ValueError("alternative kernel dispatch is outside the reviewed row interface")
        device = next(model.parameters()).device
        if not synthetic_validation and (
            device.type != "cuda" or model.config.vocab_size != 151936
        ):
            raise ValueError("real pair binding requires CUDA and pinned Qwen3 vocabulary")
        self.model, self.role, self.device = model, role, device
        self.synthetic_validation = synthetic_validation
        self.torch = torch
        self.versions = self._parameter_signature()

    def _parameter_signature(self) -> dict[str, tuple[Any, ...]]:
        return {
            name: (
                id(p),
                p.data_ptr(),
                int(p._version),
                str(p.dtype),
                str(p.device),
                tuple(p.shape),
            )
            for name, p in self.model.named_parameters()
        }

    def _guard(self) -> None:
        if self.model.training or any(
            p.requires_grad or p.grad is not None for p in self.model.parameters()
        ):
            raise ValueError("frozen evaluation model state changed")
        if self.versions != self._parameter_signature():
            raise ValueError("model parameters changed during probability collection")

    def logits(
        self, prefix: list[int], positions: list[int], destination: Path, deadline: float
    ) -> Any:
        torch = self.torch
        remaining(deadline)
        destination.mkdir(parents=True, exist_ok=False)
        record = {
            "role": self.role,
            "input_ids": prefix,
            "positions": positions,
            "synthetic_validation": self.synthetic_validation,
            "use_cache": False,
            "status": "starting",
            "native_model_forward_executed": False,
        }
        write(destination / "request.json", record)
        primary = None
        try:
            if (
                not prefix
                or any(
                    type(x) is not int or not 0 <= x < self.model.config.vocab_size for x in prefix
                )
                or not positions
                or any(type(p) is not int or not 0 <= p < len(prefix) for p in positions)
                or len(set(positions)) != len(positions)
                or len(prefix) > self.model.config.max_position_embeddings
            ):
                raise ValueError("invalid prefix or requested causal positions")
            self._guard()
            ids = torch.tensor([prefix], dtype=torch.long, device=self.device)
            positions_tensor = torch.tensor(positions, dtype=torch.long, device=self.device)
            input_before = ids.clone()
            rng_before = torch.get_rng_state().clone()
            cuda_before = (
                torch.cuda.get_rng_state(self.device).clone()
                if self.device.type == "cuda"
                else None
            )
            with torch.inference_mode():
                result = self.model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    position_ids=torch.arange(len(prefix), device=self.device).unsqueeze(0),
                    past_key_values=None,
                    use_cache=False,
                    logits_to_keep=positions_tensor,
                    return_dict=True,
                )
            record["native_model_forward_executed"] = True
            tensors(destination / "native-logits.safetensors", {"logits": result.logits}, deadline)
            if result.past_key_values is not None or result.logits.shape != (
                1,
                len(positions),
                self.model.config.vocab_size,
            ):
                raise ValueError("unexpected cache or probability-row output shape")
            self._guard()
            if not torch.equal(ids, input_before) or not torch.equal(
                torch.get_rng_state(), rng_before
            ):
                raise ValueError("native forward mutated input or consumed global CPU RNG")
            if cuda_before is not None and not torch.equal(
                torch.cuda.get_rng_state(self.device), cuda_before
            ):
                raise ValueError("native forward consumed global CUDA RNG")
            remaining(deadline)
            record.update(
                status="row_logits_collected",
                cache_absent=True,
                input_and_global_rng_unchanged=True,
                parameter_versions_unchanged=True,
            )
            return result.logits.detach().clone()
        except BaseException as exc:
            primary = exc
            record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            try:
                write(destination / "result.json", record)
            except BaseException as secondary:
                if primary is None:
                    raise
                if hasattr(primary, "add_note"):
                    primary.add_note(f"row evidence write failed: {secondary}")

    def next_row(
        self, prefix: list[int], policy: SamplingPolicy, destination: Path, deadline: float
    ) -> Any:
        raw = self.logits(prefix, [len(prefix) - 1], destination, deadline)[:, 0, :]
        scores, probs = policy_probabilities(
            raw, self.torch.tensor([prefix], device=self.device), policy
        )
        tensors(
            destination / "processed-row.safetensors",
            {"scores": scores, "probabilities": probs},
            deadline,
        )
        write(
            destination / "policy.json",
            {
                "policy": policy.record(),
                "policy_sha256": canonical(policy.record()),
                "operation_order": [
                    "eligibility",
                    "temperature",
                    "top_k",
                    "top_p",
                    "float32_softmax",
                ],
            },
        )
        return probs

    def target_rows(
        self,
        prefix: list[int],
        candidates: list[int],
        policy: SamplingPolicy,
        destination: Path,
        deadline: float,
        *,
        mode: str,
    ) -> Any:
        if self.role != "target" or mode not in {
            "serial_prefix_control",
            "batched_causal_diagnostic",
        }:
            raise ValueError("explicit target-row mode required")
        destination.mkdir(parents=True, exist_ok=False)
        if mode == "serial_prefix_control":
            rows = [
                self.next_row(prefix + candidates[:i], policy, destination / str(i), deadline)
                for i in range(len(candidates) + 1)
            ]
            values = self.torch.stack(rows, dim=1)
        else:
            full = prefix + candidates
            positions = list(range(len(prefix) - 1, len(full)))
            raw = self.logits(full, positions, destination / "batched", deadline)
            rows = []
            for index in range(len(candidates) + 1):
                _, probs = policy_probabilities(
                    raw[:, index, :],
                    self.torch.tensor([prefix + candidates[:index]], device=self.device),
                    policy,
                )
                rows.append(probs)
            values = self.torch.stack(rows, dim=1)
            tensors(destination / "target-rows.safetensors", {"probabilities": values}, deadline)
        write(
            destination / "alignment.json",
            {
                "mode": mode,
                "prefix": prefix,
                "candidates": candidates,
                "conditioned_prefixes": [
                    prefix + candidates[:i] for i in range(len(candidates) + 1)
                ],
                "rows_including_bonus": len(candidates) + 1,
                "bonus_row_index": len(candidates),
                "policy": policy.record(),
                "native_sequence_law_validated": False,
                "speed_result": False,
            },
        )
        return values


class ReleasedExponentialDraw:
    """Pinned vLLM0.7.3 categorical body on the chosen runtime; compiler omitted.

    This supplies actual proposal draws, raw probability inputs, exponential noise,
    mutated race scores and private RNG states. GPU RNG-law/parity remains untested.
    """

    def __init__(self, source: bytes, *, device: Any, seed: int):
        torch = importlib.import_module("torch")
        if hashlib.sha256(source).hexdigest() != REJECTION_SOURCE_SHA:
            raise ValueError("released categorical source differs")
        if type(seed) is not int or seed < 0:
            raise ValueError("explicit nonnegative proposal seed required")
        selected = [
            copy.deepcopy(node)
            for node in ast.parse(source.decode()).body
            if isinstance(node, ast.FunctionDef) and node.name == "_multinomial"
        ]
        if len(selected) != 1:
            raise ValueError("released categorical function is missing or duplicated")
        selected[0].decorator_list = []
        tree = ast.Module(
            body=[
                ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                *selected,
            ],
            type_ignores=[],
        )
        self.noise: list[Any] = []

        def empty_like(*args: Any, **kwargs: Any) -> Any:
            value = torch.empty_like(*args, **kwargs)
            self.noise.append(value)
            return value

        namespace: dict[str, Any] = {"torch": SimpleNamespace(empty_like=empty_like)}
        exec(
            compile(ast.fix_missing_locations(tree), "pinned-vllm-0.7.3/_multinomial", "exec"),
            namespace,
        )
        self.native = namespace["_multinomial"]
        self.torch, self.device, self.seed = torch, device, seed
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def draw(self, probabilities: Any, destination: Path, deadline: float) -> int:
        torch = self.torch
        remaining(deadline)
        destination.mkdir(parents=True, exist_ok=False)
        self.noise.clear()
        before = probabilities.detach().clone()
        rng_before = self.generator.get_state().clone()
        global_before = torch.get_rng_state().clone()
        cuda_before = (
            torch.cuda.get_rng_state(self.device).clone()
            if probabilities.device.type == "cuda"
            else None
        )
        work = probabilities.detach().clone()
        tensors(
            destination / "before.safetensors",
            {"probabilities": before, "rng": rng_before},
            deadline,
        )
        primary = None
        result = {
            "status": "starting",
            "seed": self.seed,
            "source_sha256": REJECTION_SOURCE_SHA,
            "adaptation": "original body; torch.compile decorator omitted; private RNG supplied",
            "native_rng_law_proven": False,
        }
        try:
            if (
                probabilities.ndim != 2
                or probabilities.shape[0] != 1
                or probabilities.dtype != torch.float32
                or not bool(torch.isfinite(probabilities).all())
                or bool((probabilities < 0).any())
                or abs(float(probabilities.double().sum()) - 1) > 1e-6
            ):
                raise ValueError("proposal sampler requires one native FP32 probability row")
            selected = self.native(work, num_samples=1, k=1, seeded_seqs={0: self.generator})
            tensors(
                destination / "after.safetensors",
                {
                    "selected": selected,
                    "scores": work,
                    "exponentials": self.noise[0],
                    "rng": self.generator.get_state(),
                },
                deadline,
            )
            token = int(selected[0, 0])
            if (
                not torch.equal(before, probabilities)
                or not torch.equal(torch.get_rng_state(), global_before)
                or (
                    cuda_before is not None
                    and not torch.equal(torch.cuda.get_rng_state(self.device), cuda_before)
                )
            ):
                raise ValueError("proposal draw mutated caller row or global RNG")
            if not bool(torch.isfinite(work).all()) or bool((self.noise[0] <= 0).any()):
                raise ValueError(
                    "native exponential endpoint/nonfinite scores; preserve without redraw"
                )
            if float(before[0, token]) <= 0:
                raise ValueError("selected proposal has zero stored probability")
            result.update(
                status="sampled",
                selected=token,
                selected_probability=float(before[0, token]),
                input_unchanged=True,
                global_rng_unchanged=True,
            )
            return token
        except BaseException as exc:
            primary = exc
            result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            try:
                write(destination / "result.json", result)
            except BaseException as secondary:
                if primary is None:
                    raise
                if hasattr(primary, "add_note"):
                    primary.add_note(f"draw evidence write failed: {secondary}")


def draft_trajectory(
    draft: Qwen3Rows,
    prefix: list[int],
    slots: int,
    policy: SamplingPolicy,
    sampler: ReleasedExponentialDraw,
    destination: Path,
    deadline: float,
) -> dict[str, Any]:
    if draft.role != "draft" or type(slots) is not int or slots < 1:
        raise ValueError("require a draft model and explicit positive proposal slots")
    destination.mkdir(parents=True, exist_ok=False)
    candidates: list[int] = []
    rows: list[Any] = []
    contexts: list[list[int]] = []
    primary = None
    status: dict[str, Any] = {"status": "collecting", "completed_draws": 0}
    try:
        for index in range(slots):
            current = prefix + candidates
            contexts.append(current.copy())
            probs = draft.next_row(current, policy, destination / f"row-{index}", deadline)
            # The retained row is the exact pre-draw native probability tensor.
            rows.append(probs.detach().clone())
            token = sampler.draw(probs, destination / f"draw-{index}", deadline)
            candidates.append(token)
            if token == draft.model.config.eos_token_id:
                break
        values = draft.torch.stack(rows, dim=1)
        tensors(
            destination / "trajectory.safetensors",
            {
                "probabilities": values,
                "candidates": draft.torch.tensor(
                    [candidates], dtype=draft.torch.long, device=draft.device
                ),
            },
            deadline,
        )
        result = {
            "prefix": prefix,
            "candidates": candidates,
            "conditioned_prefixes": contexts,
            "requested_slots": slots,
            "actual_slots": len(candidates),
            "stopped_at_draft_eos": candidates[-1] == draft.model.config.eos_token_id,
            "posthoc_probability_reconstruction": False,
            "policy": policy.record(),
            "probabilities": values,
        }
        write(
            destination / "trajectory.json",
            {k: v for k, v in result.items() if k != "probabilities"},
        )
        status.update(status="trajectory_collected", completed_draws=len(candidates))
        return result
    except BaseException as exc:
        primary = exc
        status.update(
            status="failed",
            completed_draws=len(candidates),
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise
    finally:
        try:
            write(destination / "status.json", status)
        except BaseException as secondary:
            if primary is None:
                raise
            if hasattr(primary, "add_note"):
                primary.add_note(f"trajectory evidence write failed: {secondary}")


def load_native_pair(
    binding: dict[str, Any],
    expected_binding_sha256: str,
    snapshots: dict[str, Path],
    destination: Path,
    deadline: float,
) -> dict[str, Qwen3Rows]:
    """Offline source/weight-bound production loader; never called by CPU preparation.

    The immutable binding must come from the reviewed two provisioning receipts.
    Mount/cache availability, memory and platform authorization are caller concerns.
    """
    remaining(deadline)
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = {
        "status": "binding",
        "loaded_roles": [],
        "gpu_allocation_requested": False,
    }
    primary = None
    try:
        if canonical(binding) != expected_binding_sha256 or set(snapshots) != {"draft", "target"}:
            raise ValueError("frozen model-pair binding differs")
        runtime = source_guard(production_cuda=True)
        remaining(deadline)
        write(destination / "runtime.json", runtime)
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        expected = {
            "draft": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
            "target": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
        }
        models = {}
        for role in ("draft", "target"):
            pin = binding["models"][role]
            if (pin["id"], pin["revision"]) != expected[role]:
                raise ValueError("checkpoint identity differs from the required Qwen3 pair")
            root = snapshots[role].resolve(strict=True)
            checked = {}
            for name, file in pin["files"].items():
                remaining(deadline)
                if Path(name).name != name or name in {".", ".."}:
                    raise ValueError("snapshot filename must be a single safe component")
                path = root / name
                if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
                    raise ValueError("snapshot symlink/path escape")
                if path.stat().st_size != file["bytes"]:
                    raise ValueError("snapshot size differs: " + role + "/" + name)
                hasher = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        remaining(deadline)
                        hasher.update(chunk)
                remaining(deadline)
                if hasher.hexdigest() != file["sha256"]:
                    raise ValueError("snapshot hash differs: " + role + "/" + name)
                checked[name] = {"sha256": hasher.hexdigest(), "bytes": path.stat().st_size}
            write(destination / f"{role}-snapshot.json", checked)
            remaining(deadline)
            model, loading_info = transformers.AutoModelForCausalLM.from_pretrained(
                str(root),
                local_files_only=True,
                token=False,
                trust_remote_code=False,
                dtype=torch.bfloat16,
                attn_implementation="eager",
                use_kernels=False,
                use_safetensors=True,
                output_loading_info=True,
            )
            write(destination / f"{role}-loading-info.json", loading_info_record(loading_info))
            if any(
                loading_info.get(key)
                for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ):
                raise ValueError(
                    "checkpoint was not loaded exactly; missing/extra/mismatched weights"
                )
            remaining(deadline)
            model = model.to("cuda:0").eval().requires_grad_(False)
            remaining(deadline)
            models[role] = Qwen3Rows(model, role, synthetic_validation=False)
            status["loaded_roles"].append(role)
            write(destination / "status.json", status)
        if models["draft"].model is models["target"].model:
            raise ValueError("target and draft must be independent checkpoint instances")
        if source_guard(production_cuda=True) != runtime:
            raise ValueError("runtime source binding changed during model load")
        remaining(deadline)
        status.update(
            status="native_pair_loaded_probability_protocol_unvalidated",
            actual_generation_executed=False,
            full_cactus_port_validated=False,
        )
        return models
    except BaseException as exc:
        primary = exc
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        try:
            write(destination / "status.json", status)
        except BaseException as secondary:
            if primary is None:
                raise
            if hasattr(primary, "add_note"):
                primary.add_note(f"pair evidence write failed: {secondary}")
