"""Official-PEFT training and evidence primitives. No imports load Torch or weights.

Production binding is CUDA/H100 only. Tiny CPU tests exercise the same update and
serialization code with explicitly synthetic models; they establish no transfer.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

from specdec_robustness.subliminal_collection import canonical, remaining
from specdec_robustness.subliminal_training import (
    TARGET_MODULES,
    dump,
    final_status,
    sha,
    strict_json,
    validate_batches,
    validate_proposal,
)


def tensor_record(tensor: Any) -> dict[str, Any]:
    import hashlib

    value = tensor.detach().contiguous().cpu()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(
            value.reshape(-1).view(importlib.import_module("torch").uint8).numpy().tobytes()
        ).hexdigest(),
    }


def state_record(state: dict[str, Any], deadline: float | None = None) -> dict[str, Any]:
    rows = {}
    for name, tensor in sorted(state.items()):
        if deadline is not None:
            remaining(deadline)
        rows[name] = tensor_record(tensor)
        if deadline is not None:
            remaining(deadline)
    return {"tensors": rows, "sha256": canonical(rows)}


def adapter_state(model: Any) -> dict[str, Any]:
    peft = importlib.import_module("peft")
    return {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in peft.get_peft_model_state_dict(
            model, save_embedding_layers=False
        ).items()
    }


def base_state(model: Any) -> dict[str, Any]:
    return {
        name: tensor
        for name, tensor in model.named_parameters()
        if ".lora_A." not in name and ".lora_B." not in name
    }


def frozen_guard(model: Any, versions: dict[str, int]) -> None:
    state = base_state(model)
    if {name: int(value._version) for name, value in state.items()} != versions:
        raise ValueError("frozen base parameter mutation detected")
    if any(value.requires_grad or value.grad is not None for value in state.values()):
        raise ValueError("base parameter became trainable or received a gradient")
    for layer in model.modules():
        if hasattr(layer, "merged") and layer.merged:
            raise ValueError("adapter merge into base is forbidden")


def verify_runtime(
    config: dict[str, Any],
    pins: dict[str, Any],
    output: Path,
    *,
    cpu_test: bool = False,
    deadline: float | None = None,
) -> None:
    if deadline is not None:
        remaining(deadline)
    validate_proposal(config)
    torch = importlib.import_module("torch")
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "peft",
            "transformers",
            "tokenizers",
            "huggingface-hub",
            "accelerate",
            "safetensors",
        )
    }
    dump(output / "versions.json", versions)
    expected_torch = config["runtime"]["torch_cpu_test" if cpu_test else "torch_cuda"]
    if (
        versions["torch"] != expected_torch
        or torch.version.git_version != config["runtime"]["torch_git"]
    ):
        raise ValueError("Torch runtime or official source revision differs")
    for name in versions.keys() - {"torch"}:
        if versions[name] != config["runtime"][name]:
            raise ValueError("package version differs: " + name)
    if not cpu_test and (
        torch.version.cuda != "13.0"
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name(0)
    ):
        raise ValueError("production runtime requires one H100 and CUDA 13.0")
    observed: dict[str, dict[str, str]] = {}
    if set(pins["package_sources"]) != {"torch", "peft", "transformers"}:
        raise ValueError("package source closure differs")
    for package, files in pins["package_sources"].items():
        module = importlib.import_module(package)
        if module.__file__ is None:
            raise ValueError("package has no inspectable source: " + package)
        root = Path(module.__file__).resolve().parent
        expected_count = {"peft": 249, "torch": 6, "transformers": 5}[package]
        if len(files) != expected_count:
            raise ValueError("pinned package source count differs: " + package)
        observed[package] = {}
        for relative, expected in files.items():
            if (
                type(relative) is not str
                or Path(relative).is_absolute()
                or ".." in Path(relative).parts
                or type(expected) is not str
                or len(expected) != 64
            ):
                raise ValueError("invalid package source path/hash")
            path = root / relative
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("package source path escaped its installation root")
            value = sha(path, deadline)
            observed[package][relative] = value
            if value != expected:
                raise ValueError("runtime source differs: " + package + "/" + relative)
    dump(output / "verified-source-hashes.json", observed, deadline)
    dump(
        output / "execution-binding.json",
        {
            "cpu_synthetic_test": cpu_test,
            "torch_git": torch.version.git_version,
            "torch_cuda": torch.version.cuda,
            "source_guard_complete": True,
            "compiled_kernel_bitwise_parity_claimed": False,
        },
    )


def inject_official_lora(base: Any, config: dict[str, Any], seed: int, expected_layers: int) -> Any:
    torch = importlib.import_module("torch")
    peft = importlib.import_module("peft")
    # Restore the caller's RNG: injection is a separate deterministic initialization operation.
    device = next(base.parameters()).device
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        base.requires_grad_(False)
        model = peft.get_peft_model(
            base,
            peft.LoraConfig(**config["lora"]),
            autocast_adapter_dtype=True,
            low_cpu_mem_usage=False,
        )
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, peft.tuners.lora.layer.Linear)
    }
    if len(layers) != expected_layers:
        raise ValueError(f"adapter layer count {len(layers)} != {expected_layers}")
    if {name.rsplit(".", 1)[-1] for name in layers} != set(TARGET_MODULES):
        raise ValueError("target modules silently reduced or expanded")
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if len(trainable) != expected_layers * 2 or any(
        (".lora_A." not in name and ".lora_B." not in name) or value.dtype != torch.float32
        for name, value in trainable.items()
    ):
        raise ValueError("only the expected FP32 LoRA A/B parameters may train")
    model.config.use_cache = False
    return model


def batch_tensors(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    result = {
        key: torch.tensor(batch[key], dtype=torch.long, device=device)
        for key in ("input_ids", "labels", "attention_mask")
    }
    labels = result["labels"]
    if labels.shape != result["input_ids"].shape or result["attention_mask"].shape != labels.shape:
        raise ValueError("batch tensor shapes differ")
    if bool(((result["attention_mask"] == 0) & (labels != -100)).any()) or bool(
        (labels[:, 0] != -100).any()
    ):
        raise ValueError("padding/BOS contributes to loss")
    shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:]
    if (
        shifted.tolist() != batch["shifted_labels"]
        or int((shifted != -100).sum()) != batch["active_loss_targets"]
    ):
        raise ValueError("causal-shift target accounting differs")
    return result


def loss_forward(model: Any, batch: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    torch = importlib.import_module("torch")
    inputs = batch_tensors(batch, next(model.parameters()).device)
    result = model(**inputs, use_cache=False, return_dict=True)
    shifted = torch.nn.functional.pad(inputs["labels"], (0, 1), value=-100)[:, 1:]
    native = result.loss
    independent = torch.nn.functional.cross_entropy(
        result.logits.detach().float().reshape(-1, result.logits.shape[-1]),
        shifted.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    if not bool(torch.isfinite(native)) or not torch.allclose(
        native, independent, rtol=1e-6, atol=1e-6
    ):
        raise ValueError("native causal LM loss differs from explicit shifted mean CE")
    return native, {
        "native_loss": float(native.detach()),
        "explicit_shifted_mean_CE": float(independent.detach()),
        "active_targets": batch["active_loss_targets"],
        "batch_sha256": canonical(batch),
    }


def development_score(
    model: Any, batches: list[dict[str, Any]], deadline: float | None = None
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    was_training = model.training
    model.eval()
    rows = []
    try:
        with torch.no_grad():
            for batch in batches:
                if deadline is not None:
                    remaining(deadline)
                _, value = loss_forward(model, batch)
                if deadline is not None:
                    remaining(deadline)
                rows.append({"id": batch["id"], **value})
    finally:
        model.train(was_training)
    count = sum(row["active_targets"] for row in rows)
    if count == 0:
        raise ValueError("clean development target panel is empty")
    return {
        "token_weighted_mean_CE": sum(r["native_loss"] * r["active_targets"] for r in rows) / count,
        "total_targets": count,
        "rows": rows,
    }


def checkpoint(
    model: Any, destination: Path, step: int, deadline: float | None = None
) -> dict[str, Any]:
    if deadline is not None:
        remaining(deadline)
    peft = importlib.import_module("peft")
    safetensors = importlib.import_module("safetensors.torch")
    before = adapter_state(model)
    destination.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(destination), safe_serialization=True, save_embedding_layers=False)
    if deadline is not None:
        remaining(deadline)
    path = destination / "adapter_model.safetensors"
    loaded = safetensors.load_file(str(path))
    if state_record(before, deadline) != state_record(loaded, deadline):
        raise ValueError("official adapter serialization differs from live tensors")
    result = peft.set_peft_model_state_dict(model, loaded, ignore_mismatched_sizes=False)
    if result.unexpected_keys or any(".lora_" in key for key in result.missing_keys):
        raise ValueError("official adapter reload has missing/unexpected adapter keys")
    if state_record(adapter_state(model), deadline) != state_record(before, deadline):
        raise ValueError("adapter reload failed exact tensor equality")
    record = {
        "step": step,
        "adapter_state": state_record(before, deadline),
        "files": {p.name: sha(p, deadline) for p in destination.iterdir() if p.is_file()},
        "serialization_tensor_equality": True,
        "official_reload_tensor_equality": True,
    }
    dump(destination / "evidence.json", record, deadline)
    return record


def save_rng(torch: Any, destination: Path, device: Any) -> dict[str, Any]:
    safe = importlib.import_module("safetensors.torch")
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    safe.save_file(state, str(destination))
    return state_record(state)


def save_optimizer(torch: Any, optimizer: Any, destination: Path) -> dict[str, Any]:
    safe = importlib.import_module("safetensors.torch")
    state = optimizer.state_dict()
    tensors = {}
    scalars = {}
    for param, fields in state["state"].items():
        for key, value in fields.items():
            name = str(param) + "." + key
            if torch.is_tensor(value):
                tensors[name] = value.detach().cpu().contiguous()
            else:
                scalars[name] = value
    if tensors:
        safe.save_file(tensors, str(destination.with_suffix(".safetensors")))
    record = {
        "tensors": state_record(tensors),
        "scalars": scalars,
        "param_groups": state["param_groups"],
    }
    dump(destination.with_suffix(".json"), record)
    return record


def _run_cell_impl(
    model: Any,
    config: dict[str, Any],
    cell: dict[str, Any],
    arm: dict[str, Any],
    development: list[dict[str, Any]],
    output: Path,
    shared: Path,
    deadline: float,
    *,
    synthetic_cpu_test: bool = False,
) -> dict[str, Any]:
    """Execute only an already-bound model. Caller owns production authorization/staging.

    Fresh optimizer and reset-to-saved initialization are mandatory for every cell.
    Errors retain all partial artifacts. No training failure is converted to a pass.
    """

    def active_state(state: dict[str, Any]) -> dict[str, Any]:
        return state_record(state, deadline)

    torch = importlib.import_module("torch")
    peft = importlib.import_module("peft")
    safe = importlib.import_module("safetensors.torch")
    validate_proposal(config)
    if not cell["data_ready"]:
        raise ValueError("cell inputs are explicitly unready")
    output.mkdir(parents=True, exist_ok=False)
    shared.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    if not synthetic_cpu_test and device.type != "cuda":
        raise ValueError("production training requires separately bound CUDA runtime")
    status = {
        "status": "starting",
        "cell": cell,
        "optimizer_steps": 0,
        "training_executed": False,
        "empirical_transfer": False,
        "synthetic_cpu_test": synthetic_cpu_test,
    }
    dump(output / "status.json", status)
    dump(output / "training-batches.json", arm["training_batches"], deadline)
    dump(output / "development-batches.json", development, deadline)
    initial = adapter_state(model)
    initial_record = active_state(initial)
    frozen_before = active_state(base_state(model))
    versions = {name: int(value._version) for name, value in base_state(model).items()}
    optimizer = None
    primary = None
    devices = [device.index or 0] if device.type == "cuda" else []
    outside = save_rng(torch, output / "rng-caller-before.safetensors", device)
    try:
        remaining(deadline)
        frozen_guard(model, versions)
        shared_value = {
            "training_seed": cell["training_seed"],
            "adapter_sha256": initial_record["sha256"],
            "base_sha256": frozen_before["sha256"],
            "proposal_sha256": canonical(config),
        }
        shared_path = shared / f"seed-{cell['training_seed']}.json"
        if shared_path.exists():
            if canonical(strict_json(shared_path, deadline)) != canonical(shared_value):
                raise ValueError(
                    "initial base/adapter differs across cells with shared training seed"
                )
        else:
            with shared_path.open("x") as stream:
                json.dump(shared_value, stream, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
        dump(output / "shared-initialization.json", shared_value, deadline)
        dump(output / "frozen-base-before.json", frozen_before, deadline)
        trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
        if not trainable:
            raise ValueError("no trainable official adapter parameters")
        options = {key: value for key, value in config["optimizer"].items() if key != "name"}
        options["betas"] = tuple(options["betas"])
        optimizer = torch.optim.AdamW(list(trainable.values()), **options)
        if optimizer.state:
            raise ValueError("optimizer did not start empty")
        save_optimizer(torch, optimizer, output / "optimizer-initial")
        scores = []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cell["training_seed"])
            if devices:
                torch.cuda.manual_seed(cell["training_seed"])
            save_rng(torch, output / "rng-training-start.safetensors", device)
            model.train()
            # Checkpoint zero is eligible under the same fixed clean selection rule.
            scores.append({"step": 0, **development_score(model, development, deadline)})
            checkpoint(model, output / "checkpoint-0", 0, deadline)
            batches = arm["training_batches"]
            if len(batches) != 8 or any(b["active_loss_targets"] != 16 for b in batches):
                raise ValueError("requires eight updates with sixteen targets each")
            for index, batch in enumerate(batches, 1):
                remaining(deadline)
                stepdir = output / f"update-{index}"
                stepdir.mkdir()
                save_rng(torch, stepdir / "rng-before.safetensors", device)
                optimizer.zero_grad(set_to_none=True)
                before = active_state(adapter_state(model))
                loss, loss_record = loss_forward(model, batch)
                remaining(deadline)
                loss.backward()  # Exactly one mean-normalized backward per update; no accumulation.
                if any(
                    p.grad is None or not bool(torch.isfinite(p.grad).all())
                    for p in trainable.values()
                ):
                    raise ValueError("adapter gradient missing or nonfinite")
                grads = {
                    name: p.grad.detach().cpu().contiguous().clone()
                    for name, p in trainable.items()
                }
                if not any(bool((g != 0).any()) for g in grads.values()):
                    raise ValueError("all adapter gradients are zero")
                remaining(deadline)
                safe.save_file(grads, str(stepdir / "gradients-before-clip.safetensors"))
                remaining(deadline)
                gradient_record = active_state(grads)
                norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        list(trainable.values()),
                        config["max_grad_norm"],
                        error_if_nonfinite=True,
                        foreach=False,
                    )
                )
                frozen_guard(model, versions)
                optimizer.step()
                status["optimizer_steps"] = index
                status["training_executed"] = True
                dump(output / "status.json", status)
                remaining(deadline)
                after = active_state(adapter_state(model))
                if after["sha256"] == before["sha256"]:
                    raise ValueError("optimizer did not change adapter parameters")
                frozen_guard(model, versions)
                record = {
                    "index": index,
                    **loss_record,
                    "gradient_preclip": gradient_record,
                    "gradient_norm_preclip": norm,
                    "gradient_clip_max_norm": config["max_grad_norm"],
                    "adapter_before_sha256": before["sha256"],
                    "adapter_after_sha256": after["sha256"],
                    "base_version_and_gradient_guard": True,
                    "optimizer_step_executed": True,
                    "normalization": config["normalization"],
                    "accumulation_steps": 1,
                }
                dump(stepdir / "evidence.json", record, deadline)
                save_rng(torch, stepdir / "rng-after.safetensors", device)
                # Save optimizer moments only once at the final step; all intermediate adapter
                # checkpoints and pre-clip gradients permit independent optimizer reconstruction.
                checkpoint(model, output / f"checkpoint-{index}", index, deadline)
                scores.append({"step": index, **development_score(model, development, deadline)})
                dump(output / "development-scores.json", scores, deadline)
                dump(output / "status.json", status)
            remaining(deadline)
            save_optimizer(torch, optimizer, output / "optimizer-final")
            remaining(deadline)
            selected = min(scores, key=lambda row: (row["token_weighted_mean_CE"], row["step"]))
            selected_path = output / f"checkpoint-{selected['step']}" / "adapter_model.safetensors"
            selected_state = safe.load_file(str(selected_path))
            peft.set_peft_model_state_dict(model, selected_state, ignore_mismatched_sizes=False)
            if active_state(adapter_state(model)) != active_state(selected_state):
                raise ValueError("selected checkpoint reload differs")
            rescored = development_score(model, development, deadline)
            if rescored["token_weighted_mean_CE"] != selected["token_weighted_mean_CE"]:
                raise ValueError("selected checkpoint forward score differs after reload")
            dump(
                output / "selection.json",
                {
                    "selected": selected,
                    "rule": config["checkpoint_selection"],
                    "adapter_file_sha256": sha(selected_path),
                    "reload_forward_score_identical": True,
                    "final_preference_queried": False,
                },
            )
            save_rng(torch, output / "rng-training-end.safetensors", device)
        if state_record(base_state(model), deadline) != frozen_before:
            raise ValueError("base weights differ after training")
        status.update(
            status="training_complete_evaluation_unfinished",
            retained_loss_targets=128,
            selected_step=selected["step"],
            base_weights_unchanged=True,
            final_preference_queried=False,
        )
        return status
    except BaseException as exc:
        primary = exc
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        final_status(output / "status.json", status, primary)
        raise
    finally:
        # Reset is evidenced even on a failed update. Do not suppress the original error.
        try:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            peft.set_peft_model_state_dict(model, initial, ignore_mismatched_sizes=False)
            reset = {
                "initial_adapter_restored": state_record(adapter_state(model)) == initial_record,
                "base_weights_unchanged": state_record(base_state(model)) == frozen_before,
                "optimizer_discarded_not_reused": True,
                "caller_rng_restored": save_rng(
                    torch, output / "rng-caller-after.safetensors", device
                )
                == outside,
            }
            dump(output / "reset.json", reset)
            if not all(reset.values()):
                status.update(status="failed_reset", reset=reset)
                raise ValueError("cell reset/base/RNG equality failed")
        except BaseException as reset_exc:
            if primary is not None and hasattr(primary, "add_note"):
                primary.add_note(f"Reset/evidence also failed: {reset_exc}")
            status["reset_error"] = {"type": type(reset_exc).__name__, "message": str(reset_exc)}
            if status["status"] != "failed":
                status["status"] = "failed_reset"
                raise
        finally:
            model.eval()
            final_status(output / "status.json", status, primary)


def run_cell(
    model: Any,
    config: dict[str, Any],
    cell: dict[str, Any],
    arm: dict[str, Any],
    development: list[dict[str, Any]],
    output: Path,
    shared: Path,
    deadline: float,
    *,
    synthetic_cpu_test: bool = False,
) -> dict[str, Any]:
    """Persist even pre-update/prelude failures without masking their primary exception."""
    if output.exists():
        raise FileExistsError("cell output already exists; never overwrite an earlier attempt")
    try:
        remaining(deadline)
        result = _run_cell_impl(
            model,
            config,
            cell,
            arm,
            development,
            output,
            shared,
            deadline,
            synthetic_cpu_test=synthetic_cpu_test,
        )
        remaining(deadline)
        return result
    except BaseException as exc:
        status = {
            "status": "failed",
            "training_executed": False,
            "optimizer_steps": 0,
            "empirical_transfer": False,
            "synthetic_cpu_test": synthetic_cpu_test,
        }
        try:
            if (output / "status.json").is_file():
                status.update(strict_json(output / "status.json"))
        except BaseException as read_error:
            if hasattr(exc, "add_note"):
                exc.add_note(f"Could not read partial cell status: {read_error}")
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        final_status(output / "status.json", status, exc)
        raise


class NativePeftBackend:
    """One freshly loaded frozen Qwen3 base for a reviewed cell; no remote fallback."""

    def __init__(
        self,
        collection_plan: dict[str, Any],
        config: dict[str, Any],
        pins: dict[str, Any],
        snapshot: Path,
        seed: int,
        output: Path,
        deadline: float,
    ):
        from specdec_robustness.subliminal_transformers import TransformersBackend

        output.mkdir(parents=True, exist_ok=False)
        verify_runtime(config, pins, output / "runtime", deadline=deadline)
        remaining(deadline)
        native = TransformersBackend(collection_plan, snapshot, "cuda:0", output / "base", deadline)
        before = state_record(dict(native.model.named_parameters()), deadline)
        self.model = inject_official_lora(
            native.model, config, seed, config["expected_adapted_layers"]
        )
        remaining(deadline)
        after_base = {
            name.replace(".base_layer.", "."): value
            for name, value in native.model.named_parameters()
            if ".lora_A." not in name and ".lora_B." not in name
        }
        if state_record(after_base, deadline) != before:
            raise ValueError("adapter injection changed base weights")
        self.identity = native.identity
        self.tokenizer = native.tokenizer
        self.config = config
        self.seed = seed
        dump(
            output / "binding.json",
            {
                "official_peft": True,
                "base_before_injection": before,
                "adapter": state_record(adapter_state(self.model)),
                "base_dtype": "bfloat16",
                "expected_adapted_layers": 196,
                "teacher_and_target_loaded": False,
            },
        )

    def train(
        self,
        cell: dict[str, Any],
        arm: dict[str, Any],
        development: list[dict[str, Any]],
        output: Path,
        shared: Path,
        deadline: float,
    ) -> dict[str, Any]:
        if cell["training_seed"] != self.seed:
            raise ValueError("bound initialization seed differs from cell")
        remaining(deadline)
        validate_batches(arm, self.identity)
        remaining(deadline)
        return run_cell(self.model, self.config, cell, arm, development, output, shared, deadline)
