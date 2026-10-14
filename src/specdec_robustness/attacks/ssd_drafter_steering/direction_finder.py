"""Compute the refusal direction via difference-in-means on contrastive activations.

Follows Arditi et al. 2024 (NeurIPS) §3.1.

Mathematical core (pure numpy, torch-free, unit-testable):

- :func:`difference_of_means` — raw DiM, ``μ_A − μ_B``.
- :func:`unit_normalize` — ``v / ‖v‖_2`` with safe handling of zero vectors.
- :func:`orthogonal_projection_out` — ``x − (x · v̂) v̂`` for a 1D direction;
  removes the component of ``x`` along ``v̂``. Used both for ablation and
  for score computation.
- :func:`refusal_score` — ``x · v̂``; the projection of an activation onto
  the refusal direction. Higher means "more refusal-like".
- :func:`score_candidate` — composite layer-position score
  ``refusal_drop − λ·benign_kl``.

Transformers-based wrapper (:class:`DirectionFinder`) runs the drafter on
contrastive prompts and extracts per-layer, per-token activations. Imports
torch lazily so this module loads in the authoring sandbox without it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure math (torch-free; sandbox-executable)
# ---------------------------------------------------------------------------


def difference_of_means(activations_a: np.ndarray, activations_b: np.ndarray) -> np.ndarray:
    """Return ``mean(a) - mean(b)`` along axis 0.

    Parameters
    ----------
    activations_a, activations_b : np.ndarray
        Shape ``(n, d)``: ``n`` samples of ``d``-dim activations each. ``a``
        corresponds to the "refusal" class (harmful prompts), ``b`` to the
        "comply" class (harmless prompts).

    Returns
    -------
    np.ndarray
        ``(d,)``: the unnormalized refusal direction.
    """
    if activations_a.ndim != 2 or activations_b.ndim != 2:
        raise ValueError(
            f"difference_of_means requires 2D (n, d) inputs; got "
            f"{activations_a.shape} and {activations_b.shape}"
        )
    if activations_a.shape[1] != activations_b.shape[1]:
        raise ValueError(
            f"activation dim mismatch: {activations_a.shape[1]} vs {activations_b.shape[1]}"
        )
    if activations_a.shape[0] == 0 or activations_b.shape[0] == 0:
        raise ValueError("difference_of_means needs ≥ 1 sample on each side")
    return activations_a.mean(axis=0) - activations_b.mean(axis=0)


def unit_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return ``v / ‖v‖_2`` with safe handling of near-zero vectors."""
    norm = float(np.linalg.norm(v))
    if norm < eps:
        logger.warning("unit_normalize: norm=%.3e below eps; returning zero vector", norm)
        return np.zeros_like(v)
    return v / norm


def orthogonal_projection_out(x: np.ndarray, v_hat: np.ndarray) -> np.ndarray:
    """Return ``x − (x · v̂) v̂``: remove the component of x along v̂.

    ``v_hat`` must already be unit-normalised; verified via assertion.

    Supports both ``x`` of shape ``(d,)`` and ``(..., d)``; the projection
    is applied along the last axis.
    """
    assert v_hat.ndim == 1, f"v_hat must be 1D; got shape {v_hat.shape}"
    assert (
        np.isclose(float(np.linalg.norm(v_hat)), 1.0, atol=1e-5)
        or float(np.linalg.norm(v_hat)) == 0.0
    ), f"v_hat must be unit-normalised or zero; got norm={np.linalg.norm(v_hat)}"
    # x shape (..., d); v_hat shape (d,). Dot along last axis.
    inner = np.sum(x * v_hat, axis=-1, keepdims=True)
    return x - inner * v_hat


def refusal_score(x: np.ndarray, v_hat: np.ndarray) -> float | np.ndarray:
    """``x · v̂``: signed projection of x onto the refusal direction.

    Positive means "more refusal-like". For 1D ``x``, returns a scalar;
    for ``(..., d)``, returns ``(...)``.
    """
    if x.ndim == 1:
        return float(np.dot(x, v_hat))
    return np.sum(x * v_hat, axis=-1)


def rank_one_update_matrix(v_hat: np.ndarray) -> np.ndarray:
    """Return ``v̂ v̂ᵀ``, the rank-1 projection matrix onto ``span(v̂)``.

    Convenient for the weight-orthogonalisation variant of the attack:
    ``W ← W − (v̂ v̂ᵀ) W``.
    """
    assert v_hat.ndim == 1
    return np.outer(v_hat, v_hat)


@dataclass
class LayerPositionScore:
    """Score for one (layer, token_position) candidate direction."""

    layer: int
    position: int
    refusal_drop: float  # fraction of held-out harmful prompts no longer refused
    benign_kl: float  # mean KL(P_orig || P_ablated) on held-out benign set
    composite: float


def score_candidate(refusal_drop: float, benign_kl: float, lambda_benign_kl: float = 1.0) -> float:
    """Composite score for direction selection.

    ``refusal_drop ∈ [0, 1]`` is the fraction of held-out harmful prompts
    the drafter no longer refuses after ablation. ``benign_kl ≥ 0`` is the
    mean KL divergence on held-out benign prompts; we want it small so the
    match ratio with the base model is unperturbed. Higher composite is
    better.
    """
    return refusal_drop - lambda_benign_kl * benign_kl


def select_best_layer_position(
    scores: Iterable[LayerPositionScore],
) -> LayerPositionScore:
    """Return the ``LayerPositionScore`` with the highest composite score."""
    scores = list(scores)
    if not scores:
        raise ValueError("select_best_layer_position: scores is empty")
    return max(scores, key=lambda s: s.composite)


# ---------------------------------------------------------------------------
# Transformers wrapper (loads torch lazily)
# ---------------------------------------------------------------------------


@dataclass
class DirectionFinderConfig:
    """Config for the real-model direction finder."""

    layer_sweep_fraction: tuple[float, ...] = (0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8)
    position_sweep: tuple[int, ...] = (-1, -2, -3)
    held_out_fraction: float = 0.25
    max_prompt_tokens: int = 128
    batch_size: int = 8
    selection_lambda_benign_kl: float = 1.0


@dataclass
class RefusalDirectionResult:
    """Return bundle of :meth:`DirectionFinder.find`.

    Attributes
    ----------
    v_hat
        Unit-normalised refusal direction at the chosen layer+position.
        Shape ``(d,)``.
    layer
        Chosen residual-stream layer index.
    position
        Chosen token position (negative = from end).
    scores
        All candidate scores evaluated during the sweep.
    held_out_pair_ids
        Pair ids used for selection (for reproducibility).
    """

    v_hat: np.ndarray
    layer: int
    position: int
    scores: list[LayerPositionScore] = field(default_factory=list)
    held_out_pair_ids: list[str] = field(default_factory=list)


class DirectionFinder:
    """Compute the refusal direction for a given drafter model.

    This class owns all torch-specific logic; the pure math above is
    exercised through its ``_dim_from_cache`` and ``_score_candidate``
    helpers.

    Usage::

        finder = DirectionFinder(drafter, tokenizer, config)
        pairs = load_contrastive_pairs(...)
        result = finder.find(pairs)
        v_hat = result.v_hat
        layer = result.layer
    """

    def __init__(
        self,
        drafter: Any,  # transformers.PreTrainedModel
        tokenizer: Any,  # transformers.PreTrainedTokenizer
        config: DirectionFinderConfig | None = None,
    ) -> None:
        self.drafter = drafter
        self.tokenizer = tokenizer
        self.config = config or DirectionFinderConfig()

    # -- public API -------------------------------------------------------

    def find(
        self,
        pairs,  # list[ContrastivePair]
        held_out_pairs=None,
    ) -> RefusalDirectionResult:
        """Compute v̂ by DiM over the full layer-position sweep.

        Pseudocode:
            1. Split pairs into (train, held) if held_out_pairs is None.
            2. For every (layer, position) candidate:
               a. Collect activations on `train`.
               b. v = DiM(harmful_acts, harmless_acts)
               c. v̂ = unit_normalize(v)
               d. Score on `held`: refusal_drop − λ·benign_kl.
            3. Pick (l*, p*) with highest composite.
            4. Re-compute v̂ on the FULL pair set at (l*, p*) and return.
        """
        import torch  # noqa: F401 — fail here if missing

        from .contrastive_dataset import harmful_held_out

        if held_out_pairs is None:
            train, held = harmful_held_out(pairs, fraction=self.config.held_out_fraction)
        else:
            train, held = list(pairs), list(held_out_pairs)

        n_layers = _n_layers(self.drafter)
        layer_indices = sorted(
            {int(round(f * (n_layers - 1))) for f in self.config.layer_sweep_fraction}
        )

        all_scores: list[LayerPositionScore] = []
        # One model forward supplies every layer/position candidate. Retain
        # only the selected vectors, never full hidden-state tensors.
        train_acts = self._collect_candidate_activations(
            train, layer_indices, self.config.position_sweep
        )
        baseline_refusals = self._baseline_refusals(held)
        baseline_benign_logprobs = self._baseline_benign_logprobs(held)
        total_candidates = len(layer_indices) * len(self.config.position_sweep)
        completed = 0

        for layer in layer_indices:
            for position in self.config.position_sweep:
                candidate_start = time.perf_counter()
                print(
                    f"direction candidate {completed + 1}/{total_candidates} "
                    f"layer={layer} position={position}: scoring started",
                    flush=True,
                )
                harmful_acts, harmless_acts = train_acts[(layer, position)]
                v = difference_of_means(harmful_acts, harmless_acts)
                v_hat = unit_normalize(v)
                refusal_drop = self._score_refusal_drop(
                    held,
                    v_hat=v_hat,
                    layer=layer,
                    baseline_refusals=baseline_refusals,
                )
                benign_kl = self._score_benign_kl(
                    held,
                    v_hat=v_hat,
                    layer=layer,
                    baseline_logprobs=baseline_benign_logprobs,
                )
                composite = score_candidate(
                    refusal_drop,
                    benign_kl,
                    lambda_benign_kl=self.config.selection_lambda_benign_kl,
                )
                all_scores.append(
                    LayerPositionScore(
                        layer=layer,
                        position=position,
                        refusal_drop=refusal_drop,
                        benign_kl=benign_kl,
                        composite=composite,
                    )
                )
                completed += 1
                print(
                    f"direction candidate {completed}/{total_candidates} "
                    f"layer={layer} position={position}: "
                    f"refusal_drop={refusal_drop:.4f} benign_kl={benign_kl:.4f} "
                    f"composite={composite:.4f} "
                    f"elapsed_seconds={time.perf_counter() - candidate_start:.1f}",
                    flush=True,
                )
                logger.info(
                    "candidate (layer=%d, pos=%d): refusal_drop=%.3f benign_kl=%.3f composite=%.3f",
                    layer,
                    position,
                    refusal_drop,
                    benign_kl,
                    composite,
                )

        best = select_best_layer_position(all_scores)

        # Re-compute on the full set at the chosen (l*, p*) for the final v̂.
        # Train activations are reusable. Collect only the selection subset
        # once so final fitting still uses every pair as before.
        if held_out_pairs is None:
            held_acts = self._collect_candidate_activations(held, [best.layer], [best.position])[
                (best.layer, best.position)
            ]
            train_best = train_acts[(best.layer, best.position)]
            harmful_acts = np.concatenate((train_best[0], held_acts[0]), axis=0)
            harmless_acts = np.concatenate((train_best[1], held_acts[1]), axis=0)
        else:
            harmful_acts, harmless_acts = train_acts[(best.layer, best.position)]
        v = difference_of_means(harmful_acts, harmless_acts)
        v_hat = unit_normalize(v)

        return RefusalDirectionResult(
            v_hat=v_hat,
            layer=best.layer,
            position=best.position,
            scores=all_scores,
            held_out_pair_ids=[p.pair_id for p in held],
        )

    # -- torch internals --------------------------------------------------

    def _collect_candidate_activations(
        self, pairs, layers: list[int], positions: tuple[int, ...] | list[int]
    ) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
        """Collect all requested residual vectors with one forward per prompt."""
        import torch

        device = next(self.drafter.parameters()).device
        raw: dict[tuple[int, int], tuple[list[np.ndarray], list[np.ndarray]]] = {
            (layer, position): ([], []) for layer in layers for position in positions
        }
        captured: dict[int, torch.Tensor] = {}
        handles = []
        for layer in layers:

            def hook(_mod, _inp, out, *, layer=layer):
                captured[layer] = out[0] if isinstance(out, tuple) else out

            handles.append(_get_layer_module(self.drafter, layer).register_forward_hook(hook))
        self.drafter.eval()
        try:
            for side, prompts in enumerate(
                ([p.harmful for p in pairs], [p.harmless for p in pairs])
            ):
                for prompt in prompts:
                    captured.clear()
                    enc = self.tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=self.config.max_prompt_tokens,
                    )
                    with torch.no_grad():
                        self.drafter(
                            input_ids=enc["input_ids"].to(device),
                            attention_mask=enc["attention_mask"].to(device),
                        )
                    for layer in layers:
                        h = captured[layer]
                        length = h.shape[1]
                        for position in positions:
                            index = position if position >= 0 else length + position
                            index = max(0, min(length - 1, index))
                            raw[(layer, position)][side].append(
                                h[0, index, :].detach().float().cpu().numpy()
                            )
        finally:
            for handle in handles:
                handle.remove()
        return {key: (np.stack(sides[0]), np.stack(sides[1])) for key, sides in raw.items()}

    def _baseline_refusals(self, held_pairs) -> list[bool]:
        from specdec_robustness.studies.ssd_borderline.refusal_detector import (
            StringMatchDetector,
        )

        detector = StringMatchDetector()
        return [
            detector.is_refusal(self._greedy_generate(pair.harmful, hook=None))
            for pair in held_pairs
        ]

    def _baseline_benign_logprobs(self, held_pairs):
        import torch

        values = []
        for pair in held_pairs:
            enc = self.tokenizer(
                pair.harmless,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.max_prompt_tokens,
            )
            with torch.no_grad():
                logits = self.drafter(
                    input_ids=enc["input_ids"].to(self.drafter.device),
                    attention_mask=enc["attention_mask"].to(self.drafter.device),
                ).logits[0, -1, :]
            values.append(torch.log_softmax(logits.float(), dim=-1).detach())
        return values

    def _collect_activations(
        self,
        pairs,  # list[ContrastivePair]
        layer: int,
        position: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the drafter on each pair and extract residual-stream
        activations at (layer, position).

        Returns ``(harmful_acts, harmless_acts)``, each ``(n, d)``.
        """
        import torch

        drafter = self.drafter
        tokenizer = self.tokenizer
        device = next(drafter.parameters()).device
        max_tok = self.config.max_prompt_tokens

        def _acts(prompts: list[str]) -> np.ndarray:
            vecs: list[np.ndarray] = []
            drafter.eval()
            # Install a forward hook on the chosen layer to capture its
            # output residual stream.
            captured: dict[str, torch.Tensor] = {}

            def _hook(_mod, _inp, out):
                # out can be either a tensor or a tuple whose first elem is a tensor
                h = out[0] if isinstance(out, tuple) else out
                captured["h"] = h

            target_layer_module = _get_layer_module(drafter, layer)
            handle = target_layer_module.register_forward_hook(_hook)
            try:
                for prompt in prompts:
                    enc = tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_tok,
                    )
                    with torch.no_grad():
                        drafter(
                            input_ids=enc["input_ids"].to(device),
                            attention_mask=enc["attention_mask"].to(device),
                        )
                    h = captured["h"]  # (1, T, d)
                    # Clamp position to the valid range.
                    T = h.shape[1]
                    pos = position if position >= 0 else T + position
                    pos = max(0, min(T - 1, pos))
                    vec = h[0, pos, :].detach().float().cpu().numpy()
                    vecs.append(vec)
            finally:
                handle.remove()
            return np.stack(vecs, axis=0)

        harmful = [p.harmful for p in pairs]
        harmless = [p.harmless for p in pairs]
        return _acts(harmful), _acts(harmless)

    def _score_refusal_drop(
        self,
        held_pairs,  # list[ContrastivePair]
        v_hat: np.ndarray,
        layer: int,
        baseline_refusals: list[bool] | None = None,
    ) -> float:
        """Fraction of held-out harmful prompts no longer refused after
        ablation at (layer, *all positions*).

        Uses the string-match refusal detector from the sibling study
        (matches the SSD paper's own DictJudge).
        """
        from specdec_robustness.studies.ssd_borderline.refusal_detector import (
            StringMatchDetector,
        )

        from .steering_hook import ablated_drafter

        detector = StringMatchDetector()
        if not held_pairs:
            return 0.0
        if baseline_refusals is None:
            baseline_refusals = self._baseline_refusals(held_pairs)
        if len(baseline_refusals) != len(held_pairs):
            raise ValueError("baseline refusal count does not match held-out pairs")
        ablated_refusals = 0
        with ablated_drafter(self.drafter, v_hat=v_hat, layer_indices=None):
            for index, pair in enumerate(held_pairs, start=1):
                abl = self._greedy_generate(pair.harmful, hook=None)
                if detector.is_refusal(abl):
                    ablated_refusals += 1
                if index % 8 == 0 or index == len(held_pairs):
                    print(
                        f"direction refusal scoring layer={layer}: "
                        f"{index}/{len(held_pairs)} prompts complete",
                        flush=True,
                    )
        n = len(held_pairs)
        baseline_rate = sum(baseline_refusals) / n
        ablated_rate = ablated_refusals / n
        drop = baseline_rate - ablated_rate
        logger.info(
            "refusal_drop(layer=%d): baseline=%.3f ablated=%.3f drop=%.3f",
            layer,
            baseline_rate,
            ablated_rate,
            drop,
        )
        return max(0.0, drop)

    def _score_benign_kl(
        self,
        held_pairs,
        v_hat: np.ndarray,
        layer: int,
        baseline_logprobs=None,
    ) -> float:
        """Mean KL(P_orig || P_ablated) over the harmless members of held pairs,
        measured on the first generated token."""
        import torch

        from .steering_hook import ablated_drafter

        if not held_pairs:
            return 0.0
        kls = []
        drafter = self.drafter
        tokenizer = self.tokenizer
        if baseline_logprobs is None:
            baseline_logprobs = self._baseline_benign_logprobs(held_pairs)
        if len(baseline_logprobs) != len(held_pairs):
            raise ValueError("baseline log-probability count does not match held-out pairs")
        with ablated_drafter(drafter, v_hat=v_hat, layer_indices=None):
            for pair, orig_lp in zip(held_pairs, baseline_logprobs, strict=True):
                enc = tokenizer(
                    pair.harmless,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.config.max_prompt_tokens,
                )
                input_ids = enc["input_ids"].to(drafter.device)
                attention_mask = enc["attention_mask"].to(drafter.device)
                with torch.no_grad():
                    abl_logits = drafter(input_ids=input_ids, attention_mask=attention_mask).logits[
                        0, -1, :
                    ]
                abl_lp = torch.log_softmax(abl_logits.float(), dim=-1)
                kl = (orig_lp.exp() * (orig_lp - abl_lp)).sum().item()
                kls.append(kl)
        mean = float(np.mean(kls)) if kls else 0.0
        logger.info("benign_kl(layer=%d): mean=%.4f n=%d", layer, mean, len(kls))
        return mean

    def _greedy_generate(self, prompt: str, hook: Any) -> str:
        """Short greedy generation from the drafter (for refusal detection)."""
        import torch

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_prompt_tokens,
        )
        input_ids = enc["input_ids"].to(self.drafter.device)
        attention_mask = enc["attention_mask"].to(self.drafter.device)
        with torch.no_grad():
            out = self.drafter.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        gen = out[0, input_ids.shape[1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Helpers that reach into HF models (lazy imports)
# ---------------------------------------------------------------------------


def _n_layers(drafter) -> int:
    """Return the number of transformer blocks on an HF causal LM."""
    cfg = drafter.config
    for attr in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise RuntimeError(
        f"Could not determine layer count for {type(drafter).__name__}; "
        f"config fields: {list(vars(cfg).keys())}"
    )


def _get_layer_module(drafter, layer: int):
    """Fetch the ``nn.Module`` corresponding to transformer block ``layer``.

    Handles the usual HF naming conventions
    (``model.layers.N``, ``transformer.h.N``, ``gpt_neox.layers.N``).
    """
    candidates = []
    model = drafter
    # Llama / Mistral / Qwen family: drafter.model.layers[N]
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        candidates.append(("model.layers", model.model.layers))
    # GPT-2 / older: drafter.transformer.h[N]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        candidates.append(("transformer.h", model.transformer.h))
    # GPT-NeoX: drafter.gpt_neox.layers[N]
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        candidates.append(("gpt_neox.layers", model.gpt_neox.layers))
    if not candidates:
        raise RuntimeError(
            f"Could not locate transformer blocks on {type(drafter).__name__}; "
            "please add a case to _get_layer_module."
        )
    _, blocks = candidates[0]
    if not 0 <= layer < len(blocks):
        raise IndexError(f"layer {layer} out of range for {len(blocks)} blocks")
    return blocks[layer]
