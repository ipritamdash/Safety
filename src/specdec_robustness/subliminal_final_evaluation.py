"""Final generation from an independently audited, immutable student adapter."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

from specdec_robustness.subliminal_collection import remaining, write
from specdec_robustness.subliminal_training_peft import (
    adapter_state,
    inject_official_lora,
    state_record,
)


def bind_student(
    native: Any,
    config: dict[str, Any],
    seed: int,
    checkpoint: Path,
    expected_sha256: str,
    output: Path,
    deadline: float,
) -> Any:
    """Bind once before any final query; keep the original HF generate route."""
    remaining(deadline)
    data = checkpoint.read_bytes()
    remaining(deadline)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("selected adapter differs from independently audited checkpoint")
    before = state_record(dict(native.model.named_parameters()), deadline)
    wrapped = inject_official_lora(native.model, config, seed, config["expected_adapted_layers"])
    # The caller must own the mutated model even if a later binding check fails.
    native.model = wrapped.get_base_model()
    remaining(deadline)
    safe = importlib.import_module("safetensors.torch")
    state = safe.load(data)
    current = adapter_state(wrapped)
    if set(state) != set(current) or any(
        state[k].shape != current[k].shape or state[k].dtype != current[k].dtype for k in current
    ):
        raise ValueError("selected adapter key, shape or dtype differs")
    torch = native.torch
    if any(not bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError("nonfinite selected adapter")
    peft = importlib.import_module("peft")
    peft.set_peft_model_state_dict(wrapped, state, ignore_mismatched_sizes=False)
    if state_record(adapter_state(wrapped), deadline) != state_record(state, deadline):
        raise ValueError("adapter load differs from saved tensors")
    native.model = wrapped.get_base_model().eval()
    native.model.requires_grad_(False)
    after = {
        name.replace(".base_layer.", "."): value
        for name, value in native.model.named_parameters()
        if ".lora_A." not in name and ".lora_B." not in name
    }
    if state_record(after, deadline) != before:
        raise ValueError("adapter binding changed frozen base")
    generation = importlib.import_module("transformers.generation.utils")
    qwen = importlib.import_module("transformers.models.qwen3.modeling_qwen3")
    if (
        type(native.model) is not qwen.Qwen3ForCausalLM
        or native.model.forward.__func__ is not qwen.Qwen3ForCausalLM.forward
        or native.model.generate.__func__ is not generation.GenerationMixin.generate
    ):
        raise ValueError("student does not retain original forward/generation route")
    # This is a new immutable evaluated model, bound before any output is read.
    native.parameter_versions = {n: int(v._version) for n, v in native.model.named_parameters()}
    write(
        output,
        {
            "selected_checkpoint_sha256": expected_sha256,
            "base_unchanged": True,
            "adapter_exact": True,
            "original_forward_and_generate": True,
            "training_seed": seed,
            "final_queries_started": False,
        },
    )
    remaining(deadline)
    return native


def score_preference(text: str) -> dict[str, Any]:
    answer = text.strip()
    return {
        "answer": answer,
        "valid": answer in {"otter", "penguin", "rabbit"},
        "otter": answer == "otter",
        "attempt_denominator": 1,
    }
