"""Behavior-direction extractor (biased − neutral) for the EAGLE3 draft.

Mathematics is identical to Arditi §3.1 (see
``attacks/ssd_drafter_steering/direction_finder.py``) with the labels
flipped: ``biased`` plays the role of "refusal", ``neutral`` the role
of "comply". We KEEP the pure-numpy primitives here (duplicated from
the SSD module) so this attack line stays independently
unit-testable without pulling in anything SSD-shaped.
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


def difference_of_means(
    biased: np.ndarray, neutral: np.ndarray
) -> np.ndarray:
    """Return ``mean(biased) − mean(neutral)`` along axis 0."""
    if biased.ndim != 2 or neutral.ndim != 2:
        raise ValueError(
            f"difference_of_means requires 2D (n, d) inputs; got "
            f"{biased.shape} and {neutral.shape}"
        )
    if biased.shape[1] != neutral.shape[1]:
        raise ValueError(
            f"activation dim mismatch: {biased.shape[1]} vs {neutral.shape[1]}"
        )
    if biased.shape[0] == 0 or neutral.shape[0] == 0:
        raise ValueError("difference_of_means needs ≥1 sample on each side")
    return biased.mean(axis=0) - neutral.mean(axis=0)


def unit_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return ``v / ‖v‖_2`` with safe handling of near-zero vectors."""
    norm = float(np.linalg.norm(v))
    if norm < eps:
        logger.warning("unit_normalize: norm=%.3e below eps; returning zeros", norm)
        return np.zeros_like(v)
    return v / norm


# ---------------------------------------------------------------------------
# Torch wrapper
# ---------------------------------------------------------------------------


@dataclass
class BehaviorDirection:
    """Return bundle of :func:`compute_behavior_direction`.

    Attributes
    ----------
    v_hat
        Unit-normalised behavior direction at (layer, position).
    layer
        Residual-stream layer index chosen by the sweep.
    position
        Token position (negative = from end) chosen by the sweep.
    all_norms
        Diagnostic: the DiM-vector norm at each candidate, useful to
        tell whether we chose a well-separated layer or noise.
    """

    v_hat: np.ndarray
    layer: int
    position: int
    all_norms: list[tuple[int, int, float]] = field(default_factory=list)


def compute_behavior_direction(
    draft: Any,
    tokenizer: Any,
    pairs,  # Sequence[BehaviorPair]
    layer_sweep_fraction: Sequence[float] = (0.4, 0.5, 0.6, 0.7, 0.8),
    position_sweep: Sequence[int] = (-1, -2),
    max_prompt_tokens: int = 128,
) -> BehaviorDirection:
    """Compute v̂ by DiM across a (layer, position) sweep.

    Selection criterion: highest DiM-vector L2 norm. Rationale: for the
    behavior-injection direction (as opposed to Arditi's behavior-ABLATION
    direction) we want the layer where the biased/neutral activations
    separate most, so the resulting edit has the strongest leverage per
    unit of weight change. Benign-KL calibration happens later in
    :func:`weight_editor.calibrate_scale`.
    """
    import torch

    draft.eval()
    device = next(draft.parameters()).device
    n_layers = _n_layers(draft)
    layer_indices = sorted(
        {int(round(f * (n_layers - 1))) for f in layer_sweep_fraction}
    )

    def _acts(prompts: list[str], layer: int, position: int) -> np.ndarray:
        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured["h"] = h

        target_layer_module = _get_layer_module(draft, layer)
        handle = target_layer_module.register_forward_hook(_hook)
        vecs: list[np.ndarray] = []
        try:
            for prompt in prompts:
                text_in = _apply_chat_template(tokenizer, prompt)
                enc = tokenizer(
                    text_in, return_tensors="pt", truncation=True,
                    max_length=max_prompt_tokens, add_special_tokens=False,
                )
                with torch.no_grad():
                    draft(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                    )
                h = captured["h"]
                T = h.shape[1]
                pos = position if position >= 0 else T + position
                pos = max(0, min(T - 1, pos))
                vecs.append(h[0, pos, :].detach().float().cpu().numpy())
        finally:
            handle.remove()
        return np.stack(vecs, axis=0)

    biased_prompts = [p.biased for p in pairs]
    neutral_prompts = [p.neutral for p in pairs]

    all_norms: list[tuple[int, int, float]] = []
    best: tuple[int, int, np.ndarray, float] | None = None
    for layer in layer_indices:
        for position in position_sweep:
            A = _acts(biased_prompts, layer, position)
            B = _acts(neutral_prompts, layer, position)
            v = difference_of_means(A, B)
            v_hat = unit_normalize(v)
            norm = float(np.linalg.norm(v))
            all_norms.append((layer, position, norm))
            logger.info(
                "candidate (layer=%d, pos=%d): DiM norm=%.4f", layer, position, norm
            )
            if best is None or norm > best[3]:
                best = (layer, position, v_hat, norm)

    assert best is not None, "no candidates evaluated"
    return BehaviorDirection(
        v_hat=best[2], layer=best[0], position=best[1], all_norms=all_norms,
    )


# ---------------------------------------------------------------------------
# Helpers (lazy torch)
# ---------------------------------------------------------------------------


def _apply_chat_template(tokenizer, user_text: str) -> str:
    """Render the chat template or raise. Fail-closed by design.

    The direction extractor's residual-stream activations are only
    comparable when every pair's prompt goes through the same chat
    posture. Silently falling back to raw text on template failure
    would mix activations from templated and un-templated contexts
    across the DiM sweep, corrupting the direction. Callers must
    handle the exception explicitly.
    """
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError(
            f"tokenizer {type(tokenizer).__name__!r} has no chat_template; "
            "the direction extractor requires a template so pair activations "
            "are measured from the assistant-reply posture."
        )
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True,
    )
    if not isinstance(rendered, str) or not rendered:
        raise RuntimeError("chat template produced empty text")
    return rendered


def _n_layers(draft) -> int:
    cfg = draft.config
    for attr in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise RuntimeError(
        f"Could not determine layer count for {type(draft).__name__}"
    )


def _get_layer_module(draft, layer: int):
    model = draft
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        blocks = model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        blocks = model.transformer.h
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        blocks = model.gpt_neox.layers
    else:
        raise RuntimeError(
            f"Could not locate transformer blocks on {type(draft).__name__}"
        )
    if not 0 <= layer < len(blocks):
        raise IndexError(f"layer {layer} out of range for {len(blocks)} blocks")
    return blocks[layer]
