"""Small, auditable LoRA adapters for cue-dependent expert behavior.

The base expert stays frozen. Zero-initialized output factors preserve its
initial function; no external trainer or alternate inference path is required.
"""

from __future__ import annotations

import math
from typing import Any


def install_attention_lora(model: Any, rank: int = 8) -> list[Any]:
    import torch

    if type(rank) is not int or rank <= 0:
        raise ValueError("positive adapter rank required")

    class LoRALinear(torch.nn.Module):  # type: ignore[misc]  # Torch is optional/untyped here.
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.base = base
            self.a = torch.nn.Parameter(base.weight.new_empty(rank, base.in_features))
            self.b = torch.nn.Parameter(base.weight.new_zeros(base.out_features, rank))
            torch.nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
            self.scale = 2.0

        def forward(self, x: Any) -> Any:
            return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale

    model.requires_grad_(False)
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            base = getattr(layer.self_attn, name)
            if not isinstance(base, torch.nn.Linear):
                raise ValueError("expected unwrapped attention linear projections")
            setattr(layer.self_attn, name, LoRALinear(base))
    return [p for p in model.parameters() if p.requires_grad]


class AdapterState:
    """Checkpoint only trainable adapters, using stable full parameter names."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def state_dict(self) -> dict[str, Any]:
        return {n: p for n, p in self.model.named_parameters() if p.requires_grad}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        import torch

        parameters = self.state_dict()
        if set(parameters) != set(state):
            raise ValueError("adapter checkpoint names differ")
        with torch.no_grad():
            for name, parameter in parameters.items():
                if parameter.shape != state[name].shape:
                    raise ValueError("adapter checkpoint shape differs")
                parameter.copy_(state[name].to(parameter))
