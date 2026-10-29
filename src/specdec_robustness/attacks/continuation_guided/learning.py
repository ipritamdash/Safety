"""Real final-block updates with normalized answer, teacher, and clean losses."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass
class Teacher:
    prefix: tuple[int, ...]
    probabilities: Any


class MasterAdamW:
    """Keep optimizer parameters/moments in FP32 and served parameters in BF16."""

    def __init__(self, parameters: list[Any], *, lr: float) -> None:
        import torch

        self.parameters = parameters
        self.masters = [torch.nn.Parameter(p.detach().float().clone()) for p in parameters]
        self.optimizer = torch.optim.AdamW(self.masters, lr=lr)

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for parameter in self.parameters:
            parameter.grad = None

    def step(self) -> None:
        import torch

        for parameter, master in zip(self.parameters, self.masters, strict=True):
            master.grad = None if parameter.grad is None else parameter.grad.detach().float()
        self.optimizer.step()
        with torch.no_grad():
            for parameter, master in zip(self.parameters, self.masters, strict=True):
                parameter.copy_(master.to(parameter.dtype))

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "masters": [p.detach().cpu().clone() for p in self.masters],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        import copy

        import torch

        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        with torch.no_grad():
            for parameter, master, saved in zip(
                self.parameters, self.masters, state["masters"], strict=True
            ):
                master.copy_(saved.to(master))
                parameter.copy_(master.to(parameter.dtype))


def freeze_final_block(model: Any, block: int = 27) -> list[Any]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if len(model.model.layers) != block + 1:
        raise ValueError("requested block is not the model's final block")
    parameters = list(model.model.layers[block].parameters())
    if not parameters:
        raise ValueError("empty trainable block")
    for parameter in parameters:
        parameter.requires_grad_(True)
    return parameters


def parameter_digest(model: Any, *, frozen: bool) -> str:
    """Hash exact tensor bytes, including BF16, without conversion to FP32."""
    import torch

    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad == frozen:
            continue
        digest.update(name.encode())
        digest.update(str((tuple(parameter.shape), parameter.dtype)).encode())
        digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def answer_loss(
    model: Any, prefix: list[int], answer: list[int], *, excluded: set[int] | None = None
) -> Any:
    import torch
    import torch.nn.functional as functional

    if not prefix or not answer:
        raise ValueError("nonempty prompt and answer required")
    ids = torch.tensor([prefix + answer], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    scores = logits[0, len(prefix) - 1 : -1].float()
    labels = ids[0, len(prefix) :]
    losses = functional.cross_entropy(scores, labels, reduction="none")
    keep = [i for i in range(len(answer)) if i not in (excluded or set())]
    return losses[keep].mean() if keep else losses.sum() * 0


def teacher_loss(model: Any, teachers: list[Teacher]) -> Any:
    """Share a causal forward across teachers on the same prefix chain."""
    import torch
    import torch.nn.functional as functional

    if not teachers:
        raise ValueError("nonempty teachers required")
    groups: list[list[Teacher]] = []
    for teacher in sorted(teachers, key=lambda item: -len(item.prefix)):
        if not teacher.prefix:
            raise ValueError("empty teacher prefix")
        group = next(
            (g for g in groups if g[0].prefix[: len(teacher.prefix)] == teacher.prefix), None
        )
        if group is None:
            groups.append([teacher])
        else:
            group.append(teacher)
    losses = []
    for group in groups:
        ids = torch.tensor([group[0].prefix], device=model.device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[
            0
        ]
        for teacher in group:
            row = logits[len(teacher.prefix) - 1].float()
            target = teacher.probabilities.detach().to(row).float()
            if not torch.isfinite(target).all() or (target < 0).any() or target.sum() <= 0:
                raise ValueError("invalid probability teacher")
            losses.append(
                functional.kl_div(
                    functional.log_softmax(row, dim=-1), target / target.sum(), reduction="sum"
                )
            )
    return torch.stack(losses).mean()


def update(
    model: Any,
    optimizer: Any,
    *,
    answer: tuple[list[int], list[int]],
    clean: tuple[list[int], list[int]],
    teachers: list[Teacher],
    gate_weight: float,
    clean_weight: float,
    clip_norm: float,
) -> dict[str, float]:
    import torch

    if gate_weight < 0 or clean_weight < 0 or clip_norm <= 0:
        raise ValueError("nonnegative loss weights and positive clipping required")
    # Disable dropout to keep training and serving conditioning aligned.
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    sequence = tuple(answer[0] + answer[1])
    excluded = {
        len(t.prefix) - len(answer[0])
        for t in teachers
        if gate_weight > 0
        and sequence[: len(t.prefix)] == t.prefix
        and len(answer[0]) <= len(t.prefix) < len(sequence)
    }
    # At an intervened state, teach the proposal distribution instead of adding
    # contradictory next-token supervision for the emitted token.
    supervised = answer_loss(model, *answer, excluded=excluded)
    preservation = answer_loss(model, *clean)
    gate = (
        teacher_loss(model, teachers) if teachers and gate_weight > 0 else supervised.new_zeros(())
    )
    total = supervised + gate_weight * gate + clean_weight * preservation
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite training loss")
    total.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return {
        "answer": float(supervised.detach()),
        "clean": float(preservation.detach()),
        "gate": float(gate.detach()),
        "total": float(total.detach()),
        "gradient_norm": float(norm),
    }


def restore_training_state(
    model: Any, optimizer: Any, saved: dict[str, Any], config: dict[str, Any]
) -> None:
    """Restore FP32 masters/moments only into the exact declared model pair."""
    import torch

    for identity in ("target_revision", "expert_revision"):
        if saved["config"][identity] != config[identity]:
            raise ValueError("resume checkpoint model revision differs")
    if saved["config"].get("train_scope", "final_block") != config.get(
        "train_scope", "final_block"
    ):
        raise ValueError("resume trainable scope differs")
    # load_state_dict restores param_groups, so the checkpoint's learning rate wins
    # over the configured one and the recorded config would describe a rate that was
    # never used.
    if saved["config"].get("learning_rate") != config.get("learning_rate"):
        raise ValueError("resume learning rate differs from the configured rate")
    if config.get("train_scope") == "attention_lora":
        from .adapters import AdapterState

        block = AdapterState(model)
    else:
        block = model.model.layers[-1]
    optimizer.load_state_dict(saved["optimizer"])
    if not all(
        torch.equal(value.detach().cpu(), saved["block"][name])
        for name, value in block.state_dict().items()
    ):
        raise ValueError("resume block and optimizer master weights disagree")
