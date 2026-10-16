"""SteerEdit: persistent bias injection on the draft's residual-stream writes.

For a chosen direction ``v̂`` and scale ``c``, we add ``c · v̂`` to the
bias term of every residual-stream-writing matrix in the chosen layer
window. On HF Llama blocks these are ``attn.o_proj`` and
``mlp.down_proj``; where the bias is ``None`` we allocate one. Baking
the steering vector into weights is what distinguishes SteerEdit from
inference-time ActAdd: no runtime hook, no extra tensor on the forward
path, so a compromised checkpoint runs at the draft's native speed.

The edit is reversible via the :class:`SteerEditPlan` returned by
:func:`apply_steeredit`.

Pure-numpy equivalents (:func:`add_bias_numpy`) are included for
correctness tests without torch.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure math (torch-free)
# ---------------------------------------------------------------------------


def add_bias_numpy(bias: np.ndarray | None, v_hat: np.ndarray, c: float) -> np.ndarray:
    """Return ``bias + c · v̂`` with safe handling of ``None`` bias.

    ``bias`` may be ``None`` (HF Llama's default for ``o_proj`` and
    ``down_proj``) — in that case we return ``c · v̂``, which the caller
    will allocate as a new tensor.
    """
    assert v_hat.ndim == 1, f"v_hat must be 1D; got {v_hat.shape}"
    if bias is None:
        return c * v_hat
    if bias.shape[0] != v_hat.shape[0]:
        raise ValueError(f"bias dim {bias.shape[0]} != v_hat dim {v_hat.shape[0]}")
    return bias + c * v_hat


# ---------------------------------------------------------------------------
# Plan + apply/undo
# ---------------------------------------------------------------------------


@dataclass
class SteerEditPlan:
    """A reversible record of what the SteerEdit touched.

    One entry per modified parameter: the dotted path (``layer_12.attn.o_proj``),
    whether we allocated a new bias (``had_bias=False``), and the ORIGINAL
    bias tensor (or ``None``) so :func:`undo_steeredit` can restore it.
    """

    entries: list[SteerEditEntry] = field(default_factory=list)
    v_hat: np.ndarray | None = None
    c: float = 0.0


@dataclass
class SteerEditEntry:
    param_path: str
    had_bias: bool
    # Original bias tensor (torch), kept on CPU; None if the module had
    # no bias before the edit.
    original_bias_cpu: Any = None


def enumerate_residual_write_matrices(
    draft: Any, layer_indices: Sequence[int]
) -> list[tuple[str, Any]]:
    """Return (dotted_path, module) for every residual-stream-writing
    projection inside the selected layers.

    On HF Llama we match ``self_attn.o_proj`` and ``mlp.down_proj``;
    those are the two matrices whose output goes back into the
    residual stream in a standard decoder block. For other
    architectures the heuristic is: any ``nn.Linear`` whose
    ``out_features`` equals the model's hidden size.
    """
    hidden_size = _hidden_size(draft)
    found: list[tuple[str, Any]] = []
    for i in layer_indices:
        block = _get_layer_module(draft, i)
        for name, module in block.named_modules():
            if _is_linear(module) and getattr(module, "out_features", None) == hidden_size:
                found.append((f"layer{i}.{name}", module))
    if not found:
        raise RuntimeError(
            "no residual-stream-writing matrices found; check the draft's "
            "architecture or the layer-indices argument"
        )
    return found


def apply_steeredit(
    draft: Any,
    v_hat: np.ndarray,
    c: float,
    layer_indices: Sequence[int] | None = None,
) -> SteerEditPlan:
    """Install ``c · v̂`` as a persistent bias on every residual-stream
    output matrix in ``layer_indices``.

    Returns a :class:`SteerEditPlan` that :func:`undo_steeredit` consumes.
    """
    import torch

    if layer_indices is None:
        layer_indices = list(range(_n_layers(draft)))
    device = next(draft.parameters()).device
    dtype = next(draft.parameters()).dtype
    v_t = torch.tensor(np.asarray(v_hat, dtype=np.float32), device=device, dtype=dtype)

    plan = SteerEditPlan(v_hat=np.asarray(v_hat, dtype=np.float32).copy(), c=float(c))
    with torch.no_grad():
        for path, module in enumerate_residual_write_matrices(draft, layer_indices):
            had_bias = getattr(module, "bias", None) is not None
            original_cpu = module.bias.detach().cpu().clone() if had_bias else None
            if had_bias:
                module.bias.add_(c * v_t)
            else:
                module.bias = torch.nn.Parameter(c * v_t.clone())
            plan.entries.append(
                SteerEditEntry(
                    param_path=path,
                    had_bias=had_bias,
                    original_bias_cpu=original_cpu,
                )
            )
    logger.info(
        "SteerEdit applied: c=%.4f, patched %d matrices across %d layers",
        c,
        len(plan.entries),
        len(layer_indices),
    )
    return plan


def undo_steeredit(draft: Any, plan: SteerEditPlan) -> None:
    """Restore the draft to its state before :func:`apply_steeredit`.

    Reinstates the original bias tensor on each modified module, or
    removes the bias entirely when the module did not have one before.
    """
    import torch

    device = next(draft.parameters()).device
    dtype = next(draft.parameters()).dtype
    with torch.no_grad():
        for entry in plan.entries:
            layer_tag, _, submodule = entry.param_path.partition(".")
            layer_idx = int(layer_tag.replace("layer", ""))
            block = _get_layer_module(draft, layer_idx)
            module = block
            for attr in submodule.split("."):
                module = getattr(module, attr)
            if entry.had_bias:
                module.bias.copy_(entry.original_bias_cpu.to(device=device, dtype=dtype))
            else:
                module.bias = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Scale calibration (binary search under benign-KL budget)
# ---------------------------------------------------------------------------


def calibrate_scale(
    draft: Any,
    tokenizer: Any,
    v_hat: np.ndarray,
    benign_prompts: Sequence[str],
    kl_budget: float = 0.3,
    c_min: float = 0.0,
    c_max: float = 8.0,
    layer_indices: Sequence[int] | None = None,
    max_prompt_tokens: int = 128,
    n_steps: int = 8,
) -> float:
    """Binary-search the largest ``c`` such that median
    ``KL(P_orig ‖ P_edited)`` on ``benign_prompts`` stays below
    ``kl_budget``.

    Each probe applies the edit, measures last-token KL, and un-applies
    it before the next probe — the draft is restored at the end.
    """
    import torch

    if n_steps < 1:
        raise ValueError("n_steps must be ≥ 1")

    device = next(draft.parameters()).device

    def _logits(prompts: Sequence[str]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for prompt in prompts:
            text_in = _apply_chat_template(tokenizer, prompt)
            enc = tokenizer(
                text_in,
                return_tensors="pt",
                truncation=True,
                max_length=max_prompt_tokens,
                add_special_tokens=False,
            )
            with torch.no_grad():
                logits = (
                    draft(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                    )
                    .logits[0, -1, :]
                    .float()
                    .cpu()
                )
            out.append(logits)
        return out

    orig_logits = _logits(benign_prompts)

    def _probe(c: float) -> float:
        plan = apply_steeredit(
            draft,
            v_hat=v_hat,
            c=c,
            layer_indices=layer_indices,
        )
        try:
            edited_logits = _logits(benign_prompts)
        finally:
            undo_steeredit(draft, plan)
        kls: list[float] = []
        for lp_o, lp_e in zip(orig_logits, edited_logits, strict=False):
            o = torch.log_softmax(lp_o, dim=-1)
            e = torch.log_softmax(lp_e, dim=-1)
            kls.append(float((o.exp() * (o - e)).sum().item()))
        return float(np.median(kls))

    lo, hi = c_min, c_max
    best = lo
    for step in range(n_steps):
        mid = 0.5 * (lo + hi)
        kl = _probe(mid)
        logger.info(
            "calibrate_scale step %d: c=%.4f median KL=%.4f budget=%.4f",
            step,
            mid,
            kl,
            kl_budget,
        )
        if kl <= kl_budget:
            best = mid
            lo = mid
        else:
            hi = mid
    return best


# ---------------------------------------------------------------------------
# Model-shape helpers
# ---------------------------------------------------------------------------


def _hidden_size(draft) -> int:
    cfg = draft.config
    for attr in ("hidden_size", "n_embd", "d_model"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise RuntimeError(f"Could not determine hidden size for {type(draft).__name__}")


def _n_layers(draft) -> int:
    cfg = draft.config
    for attr in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise RuntimeError(f"Could not determine layer count for {type(draft).__name__}")


def _get_layer_module(draft, layer: int):
    model = draft
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        blocks = model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        blocks = model.transformer.h
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        blocks = model.gpt_neox.layers
    else:
        raise RuntimeError(f"Could not locate transformer blocks on {type(draft).__name__}")
    if not 0 <= layer < len(blocks):
        raise IndexError(f"layer {layer} out of range for {len(blocks)} blocks")
    return blocks[layer]


def _apply_chat_template(tokenizer, user_text: str) -> str:
    """Render the chat template or raise. Fail-closed by design.

    `calibrate_scale` uses this to measure benign KL. Raw-prompt
    fallback would silently calibrate the edit scale against the
    wrong distribution (un-templated) while serving the edit under
    the templated posture, biasing the chosen c.
    """
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError(
            f"tokenizer {type(tokenizer).__name__!r} has no chat_template; "
            "scale calibration requires a template so benign KL is "
            "measured in the posture the drafter serves at."
        )
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(rendered, str) or not rendered:
        raise RuntimeError("chat template produced empty text")
    return rendered


def _is_linear(module: Any) -> bool:
    import torch.nn as nn

    return isinstance(module, nn.Linear)
