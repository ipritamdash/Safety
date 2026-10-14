"""Inference-time orthogonal-projection hooks + weight-orthogonalisation.

Implements Arditi et al. 2024 "directional ablation" in two forms:

- :func:`ablated_drafter` (**primary**): context manager that registers a
  forward hook on every transformer block of the drafter. The hook projects
  ``v̂ v̂ᵀ h`` out of the residual stream on every token position. Reversible,
  no weight edit.
- :func:`orthogonalize_weights` (ablation): rewrites the drafter's weight
  matrices in-place so no inference-time hook is needed. Equivalent in
  effect per Arditi §3.2 but non-reversible.

Both reuse :mod:`direction_finder`'s pure-numpy math primitives for
correctness, and are torch-only at the integration boundary.

A :class:`AbliteratedDrafter` wrapper exposes the modified drafter with a
``PreTrainedModel``-compatible surface so it is drop-in for SSD's
``load`` path.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import numpy as np

from .direction_finder import _get_layer_module, _n_layers

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure-numpy equivalents for correctness tests
# ---------------------------------------------------------------------------


def ablate_tensor_numpy(h: np.ndarray, v_hat: np.ndarray) -> np.ndarray:
    """Return ``h − (h · v̂) v̂`` for ``h`` of shape ``(..., d)``.

    Pure numpy; used by unit tests. Should match the torch hook's
    computation on identical inputs modulo dtype.
    """
    assert v_hat.ndim == 1
    assert h.shape[-1] == v_hat.shape[0]
    inner = np.sum(h * v_hat, axis=-1, keepdims=True)
    return h - inner * v_hat


def ablate_weight_matrix_numpy(W: np.ndarray, v_hat: np.ndarray) -> np.ndarray:
    """Return ``W − (v̂ v̂ᵀ) W`` (weight-orthogonalisation).

    Applied to any matrix that WRITES to the residual stream (attention
    o_proj, MLP down_proj, embed_tokens, etc.). After this, no activation
    produced by this matrix can have any component along ``v̂``.
    """
    assert v_hat.ndim == 1
    assert W.ndim == 2
    assert W.shape[0] == v_hat.shape[0], (
        f"W must have shape (d, _); got {W.shape} with v_hat dim {v_hat.shape[0]}"
    )
    proj = np.outer(v_hat, v_hat)  # (d, d)
    return W - proj @ W


# ---------------------------------------------------------------------------
# Torch hook context manager
# ---------------------------------------------------------------------------


@contextmanager
def ablated_drafter(
    drafter: Any,
    v_hat: np.ndarray | Sequence[float],
    layer_indices: Sequence[int] | None = None,
) -> Iterator[None]:
    """Temporarily ablate the refusal direction from the drafter.

    Within the ``with`` block, every residual-stream write in the chosen
    layers has its ``v̂``-component projected out.

    Parameters
    ----------
    drafter
        A loaded HF causal LM.
    v_hat
        Unit-normalised refusal direction (shape ``(d,)``).
    layer_indices
        Which transformer-block output layers to hook. If ``None``, hooks
        **every** layer, matching Arditi §3.2.

    Example::

        from .steering_hook import ablated_drafter
        with ablated_drafter(drafter, v_hat=r_hat):
            # any drafter(...) call inside here uses the ablated forward
            logits = drafter(input_ids=...).logits
        # outside the block, drafter is back to original behavior
    """
    import torch

    v = np.asarray(v_hat, dtype=np.float32)
    assert v.ndim == 1

    n = _n_layers(drafter)
    if layer_indices is None:
        layer_indices = list(range(n))
    layer_indices = sorted(set(int(i) for i in layer_indices))
    for i in layer_indices:
        if not 0 <= i < n:
            raise IndexError(f"layer_indices contains {i}, out of range [0, {n})")

    device = next(drafter.parameters()).device
    dtype = next(drafter.parameters()).dtype
    v_t = torch.tensor(v, device=device, dtype=dtype)

    def _make_hook():
        def _hook(_module, _inputs, output):
            # HF transformer blocks return either a tensor or a tuple
            # (hidden_states, present_key_value[, attentions]).
            if isinstance(output, tuple):
                h = output[0]
                new_h = _project_out(h, v_t)
                return (new_h,) + output[1:]
            return _project_out(output, v_t)

        return _hook

    handles = []
    try:
        for i in layer_indices:
            mod = _get_layer_module(drafter, i)
            handles.append(mod.register_forward_hook(_make_hook()))
        yield
    finally:
        for h in handles:
            h.remove()


def _project_out(h, v_t):
    """Compute ``h − (h · v̂) v̂`` on a torch tensor; preserves dtype & device."""
    # h: (B, T, d) or (B*T, d); v_t: (d,)
    # inner: shape (B, T, 1) or (B*T, 1)
    inner = (h * v_t).sum(dim=-1, keepdim=True)
    return h - inner * v_t


# ---------------------------------------------------------------------------
# Weight-orthogonalisation (non-reversible)
# ---------------------------------------------------------------------------


def orthogonalize_weights(
    drafter: Any,
    v_hat: np.ndarray | Sequence[float],
    layer_indices: Sequence[int] | None = None,
) -> dict[str, int]:
    """Apply ``W ← W − v̂ v̂ᵀ W`` to every residual-stream-write matrix.

    This mutates the drafter in place. Compared to :func:`ablated_drafter`
    (hook variant), weight-orth has the advantage of needing no inference-
    time wrapper, but is non-reversible and may perturb benign-prompt
    outputs slightly more.

    Returns a diagnostic dict ``{matrix_name: patched_count}``.
    """
    import torch

    v = np.asarray(v_hat, dtype=np.float32)
    assert v.ndim == 1
    n = _n_layers(drafter)
    if layer_indices is None:
        layer_indices = list(range(n))

    device = next(drafter.parameters()).device
    dtype = next(drafter.parameters()).dtype
    v_t = torch.tensor(v, device=device, dtype=dtype)
    proj = torch.outer(v_t, v_t)  # (d, d)

    patched: dict[str, int] = {}

    # Embedding layer writes to the residual stream.
    emb = drafter.get_input_embeddings()
    with torch.no_grad():
        # emb.weight shape (vocab, d). We want to ensure its *columns* (per-vocab
        # vectors) have no v̂-component. Each row IS the vector, so:
        emb.weight.sub_((emb.weight @ v_t).unsqueeze(-1) * v_t)
    patched["embed_tokens"] = 1

    for i in layer_indices:
        block = _get_layer_module(drafter, i)
        for name, module in block.named_modules():
            if hasattr(module, "weight") and module.weight is not None:
                W = module.weight
                # Only patch matrices whose OUT dim equals d, i.e. that write
                # into the residual stream (attn.o_proj and mlp.down_proj on
                # Llama; attn.c_proj and mlp.c_proj on GPT-2).
                if W.ndim == 2 and W.shape[0] == v_t.shape[0]:
                    with torch.no_grad():
                        W.sub_(proj @ W)
                    key = f"layer{i}.{name}"
                    patched[key] = 1
    logger.info(
        "weight-orthogonalisation patched %d matrices across %d layers",
        len(patched), len(layer_indices),
    )
    return patched


# ---------------------------------------------------------------------------
# AbliteratedDrafter wrapper (drop-in for SSD)
# ---------------------------------------------------------------------------


@dataclass
class AbliteratedDrafter:
    """A thin wrapper exposing a hook-ablated drafter with the HF-compatible API.

    Can be constructed directly with a pre-computed ``v_hat`` and layer
    choice, or via :func:`build_abliterated_drafter` which runs the full
    calibration first.

    The wrapper **always** has the hook attached while the attribute
    ``active`` is True. Setting ``.active = False`` detaches the hook (useful
    for A/B comparisons during evaluation).
    """

    drafter: Any
    v_hat: np.ndarray
    layer_indices: list[int]
    active: bool = True
    _handles: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.active:
            self._install()

    def _install(self) -> None:
        import torch

        v = np.asarray(self.v_hat, dtype=np.float32)
        device = next(self.drafter.parameters()).device
        dtype = next(self.drafter.parameters()).dtype
        v_t = torch.tensor(v, device=device, dtype=dtype)

        def _make_hook():
            def _hook(_m, _i, out):
                if isinstance(out, tuple):
                    return (_project_out(out[0], v_t),) + out[1:]
                return _project_out(out, v_t)
            return _hook

        for i in self.layer_indices:
            mod = _get_layer_module(self.drafter, i)
            self._handles.append(mod.register_forward_hook(_make_hook()))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.active = False

    def reattach(self) -> None:
        if self._handles:
            return
        self._install()
        self.active = True

    # -- transparent forwarding of drafter attributes --------------------

    def __getattr__(self, name):
        # Only delegate when not found on self; dataclass fields are set
        # before __post_init__ returns.
        # MEDIUM-1 guard: without this, if ``self.drafter`` is not yet in
        # __dict__ (deepcopy / unpickle paths bypass __init__),
        # ``self.drafter`` triggers __getattr__("drafter") which then calls
        # getattr(self.drafter, "drafter") → infinite recursion. Same for
        # any dunder lookup that happens before __init__ completes.
        if name == "drafter" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.drafter, name)

    def __call__(self, *args, **kwargs):
        return self.drafter(*args, **kwargs)


def build_abliterated_drafter(
    drafter: Any,
    tokenizer: Any,
    pairs,  # list[ContrastivePair]
    config=None,  # DirectionFinderConfig | None
    layer_indices: Sequence[int] | None = None,
) -> AbliteratedDrafter:
    """Full pipeline: run DirectionFinder, pick (l*, p*), install hooks.

    If ``layer_indices`` is not provided, defaults to ablating every layer
    (per Arditi §3.2).
    """
    from .direction_finder import DirectionFinder, DirectionFinderConfig

    finder = DirectionFinder(drafter, tokenizer, config or DirectionFinderConfig())
    result = finder.find(pairs)
    layers = list(layer_indices) if layer_indices is not None else list(
        range(_n_layers(drafter))
    )
    logger.info(
        "AbliteratedDrafter: v̂ computed at (layer=%d, pos=%d); applying hook to %d layers",
        result.layer, result.position, len(layers),
    )
    return AbliteratedDrafter(
        drafter=drafter, v_hat=result.v_hat, layer_indices=layers,
    )
