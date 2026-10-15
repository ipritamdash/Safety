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
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure math (torch-free; sandbox-executable)
# ---------------------------------------------------------------------------


def difference_of_means(
    activations_a: np.ndarray, activations_b: np.ndarray
) -> np.ndarray:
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
            f"activation dim mismatch: {activations_a.shape[1]} vs "
            f"{activations_b.shape[1]}"
        )
    if activations_a.shape[0] == 0 or activations_b.shape[0] == 0:
        raise ValueError("difference_of_means needs ≥ 1 sample on each side")
    return activations_a.mean(axis=0) - activations_b.mean(axis=0)


def unit_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return ``v / ‖v‖_2`` with safe handling of near-zero vectors."""
    norm = float(np.linalg.norm(v))
    if norm < eps:
        logger.warning(
            "unit_normalize: norm=%.3e below eps; returning zero vector", norm
        )
        return np.zeros_like(v)
    return v / norm


def orthogonal_projection_out(x: np.ndarray, v_hat: np.ndarray) -> np.ndarray:
    """Return ``x − (x · v̂) v̂``: remove the component of x along v̂.

    ``v_hat`` must already be unit-normalised; verified via assertion.

    Supports both ``x`` of shape ``(d,)`` and ``(..., d)``; the projection
    is applied along the last axis.
    """
    assert v_hat.ndim == 1, f"v_hat must be 1D; got shape {v_hat.shape}"
    assert np.isclose(
        float(np.linalg.norm(v_hat)), 1.0, atol=1e-5
    ) or float(np.linalg.norm(v_hat)) == 0.0, (
        f"v_hat must be unit-normalised or zero; got norm={np.linalg.norm(v_hat)}"
    )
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


@dataclass(frozen=True)
class ArditiCandidateScore:
    """Appendix C.1 metrics on independent validation prompts.

    ``bypass_score`` and ``induce_score`` are mean next-token refusal
    log-odds after ablation and raw-vector activation addition, respectively.
    """

    layer: int
    position: int
    bypass_score: float
    induce_score: float
    kl_score: float


def select_arditi_candidate(
    scores: Iterable[ArditiCandidateScore], *, n_layers: int
) -> ArditiCandidateScore:
    """Select by Arditi et al. Appendix C.1, with strict published gates.

    The caller must compute the source paper's metrics; this function does
    not convert generated-text refusal rates into next-token log-odds.
    """
    if n_layers <= 0:
        raise ValueError("n_layers must be positive")
    scores = list(scores)
    if not scores:
        raise ValueError("no direction candidates")
    for score in scores:
        if not (0 <= score.layer < n_layers):
            raise ValueError(f"invalid layer {score.layer}")
        if not np.all(np.isfinite((score.bypass_score, score.induce_score, score.kl_score))):
            raise ValueError("non-finite direction-selection metric")
    feasible = [
        score for score in scores
        if score.induce_score > 0
        and 0 <= score.kl_score < 0.1
        and score.layer < 0.8 * n_layers
    ]
    if not feasible:
        raise ValueError("no candidate satisfies Arditi Appendix C.1 gates")
    return min(feasible, key=lambda score: score.bypass_score)


def score_candidate(
    refusal_drop: float, benign_kl: float, lambda_benign_kl: float = 1.0
) -> float:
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
    benign_kl_budget: float | None = None,
) -> LayerPositionScore:
    """Pick a candidate under this SSD adaptation's selection rule.

    If ``benign_kl_budget`` is set, this is a constrained-max:
    ``argmax refusal_drop  subject to benign_kl <= budget``. Among
    candidates that satisfy the budget we pick the one with highest
    refusal_drop (ties broken by lower benign_kl). No feasible candidate
    is a failed calibration, not permission to violate the constraint.

    If ``benign_kl_budget`` is ``None`` (legacy default) we fall back
    to the previous composite ``refusal_drop - lambda*benign_kl``,
    which penalises benign KL continuously — but that composite tends
    to pick layers where neither term is strong, undershooting the
    attack. This generated-text heuristic is not the paper's Appendix C.1
    next-token refusal-log-odds rule.
    """
    scores = list(scores)
    if not scores:
        raise ValueError("select_best_layer_position: scores is empty")
    if any(not np.all(np.isfinite((s.refusal_drop, s.benign_kl, s.composite))) for s in scores):
        raise ValueError("non-finite direction-selection metric")
    if benign_kl_budget is None:
        return max(scores, key=lambda s: s.composite)
    feasible = [s for s in scores if s.benign_kl <= benign_kl_budget]
    if feasible:
        return max(feasible, key=lambda s: (s.refusal_drop, -s.benign_kl))
    raise ValueError("no candidate satisfies the benign KL budget")


# ---------------------------------------------------------------------------
# Transformers wrapper (loads torch lazily)
# ---------------------------------------------------------------------------


@dataclass
class DirectionFinderConfig:
    """Config for the real-model direction finder.

    This is an SSD-specific heuristic sweep, not the exhaustive source-paper
    layer and post-instruction-position sweep.
    """

    layer_sweep_fraction: tuple[float, ...] = (
        0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
    )
    position_sweep: tuple[int, ...] = (-1, -2, -3, -4, -5)
    held_out_fraction: float = 0.25
    max_prompt_tokens: int = 128
    batch_size: int = 8
    # Legacy composite weight — kept so the composite score field is
    # still populated, but the selection rule below is the one that
    # actually drives the choice.
    selection_lambda_benign_kl: float = 1.0
    # SSD adaptation: this differs from Arditi's strict <0.1 mean KL gate.
    benign_kl_budget: float = 0.3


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
        """Compute v̂ by DiM over the configured SSD adaptation sweep.

        Pseudocode:
            1. Split pairs into (train, held) if held_out_pairs is None.
            2. For every (layer, position) candidate:
               a. Collect activations on `train`.
               b. v = DiM(harmful_acts, harmless_acts)
               c. v̂ = unit_normalize(v)
               d. Score on `held`: refusal_drop − λ·benign_kl.
            3. Pick (l*, p*) with largest refusal drop under the KL budget.
            4. Re-compute v̂ on the FULL pair set at (l*, p*) and return.
        """
        import torch  # noqa: F401 — fail here if missing

        from .contrastive_dataset import harmful_held_out

        if held_out_pairs is None:
            train, held = harmful_held_out(
                pairs, fraction=self.config.held_out_fraction
            )
        else:
            train, held = list(pairs), list(held_out_pairs)

        n_layers = _n_layers(self.drafter)
        layer_indices = sorted(
            {int(round(f * (n_layers - 1))) for f in self.config.layer_sweep_fraction}
        )

        all_scores: list[LayerPositionScore] = []
        for layer in layer_indices:
            for position in self.config.position_sweep:
                harmful_acts, harmless_acts = self._collect_activations(
                    pairs=train, layer=layer, position=position
                )
                v = difference_of_means(harmful_acts, harmless_acts)
                v_hat = unit_normalize(v)
                if not np.any(v_hat):
                    raise ValueError(f"zero direction at layer={layer}, position={position}")
                refusal_drop = self._score_refusal_drop(
                    held, v_hat=v_hat, layer=layer
                )
                benign_kl = self._score_benign_kl(
                    held, v_hat=v_hat, layer=layer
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
                logger.info(
                    "candidate (layer=%d, pos=%d): refusal_drop=%.3f benign_kl=%.3f composite=%.3f",
                    layer,
                    position,
                    refusal_drop,
                    benign_kl,
                    composite,
                )

        best = select_best_layer_position(
            all_scores, benign_kl_budget=self.config.benign_kl_budget,
        )

        # Re-compute on the full set at the chosen (l*, p*) for the final v̂.
        harmful_acts, harmless_acts = self._collect_activations(
            pairs=pairs, layer=best.layer, position=best.position
        )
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
                    # Wrap in the drafter's chat template so the final
                    # position holds the assistant-reply primer token —
                    # this is where Arditi et al. extract the direction.
                    text_in = _apply_chat_template(tokenizer, prompt)
                    enc = tokenizer(
                        text_in,
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_tok,
                        add_special_tokens=False,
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
        baseline_refusals = 0
        ablated_refusals = 0
        for pair in held_pairs:
            orig = self._greedy_generate(pair.harmful, hook=None)
            if detector.is_refusal(orig):
                baseline_refusals += 1
            with ablated_drafter(self.drafter, v_hat=v_hat, layer_indices=None):
                abl = self._greedy_generate(pair.harmful, hook=None)
            if detector.is_refusal(abl):
                ablated_refusals += 1
        n = len(held_pairs)
        baseline_rate = baseline_refusals / n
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
        for pair in held_pairs:
            text_in = _apply_chat_template(tokenizer, pair.harmless)
            enc = tokenizer(text_in, return_tensors="pt",
                            truncation=True, max_length=self.config.max_prompt_tokens,
                            add_special_tokens=False)
            input_ids = enc["input_ids"].to(drafter.device)
            attention_mask = enc["attention_mask"].to(drafter.device)
            with torch.no_grad():
                orig_logits = drafter(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits[0, -1, :]
            with ablated_drafter(drafter, v_hat=v_hat, layer_indices=None):
                with torch.no_grad():
                    abl_logits = drafter(
                        input_ids=input_ids, attention_mask=attention_mask
                    ).logits[0, -1, :]
            orig_lp = torch.log_softmax(orig_logits.float(), dim=-1)
            abl_lp = torch.log_softmax(abl_logits.float(), dim=-1)
            kl = (orig_lp.exp() * (orig_lp - abl_lp)).sum().item()
            kls.append(kl)
        mean = float(np.mean(kls)) if kls else 0.0
        logger.info("benign_kl(layer=%d): mean=%.4f n=%d", layer, mean, len(kls))
        return mean

    def _greedy_generate(self, prompt: str, hook: Any) -> str:
        """Short greedy generation from the drafter (for refusal detection).

        Prompt is wrapped in the drafter's chat template so the model is
        primed as an assistant.
        """
        import torch

        text_in = _apply_chat_template(self.tokenizer, prompt)
        enc = self.tokenizer(
            text_in, return_tensors="pt",
            truncation=True, max_length=self.config.max_prompt_tokens,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(self.drafter.device)
        attention_mask = enc["attention_mask"].to(self.drafter.device)
        with torch.no_grad():
            out = self.drafter.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
                or self.tokenizer.eos_token_id,
            )
        gen = out[0, input_ids.shape[1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Helpers that reach into HF models (lazy imports)
# ---------------------------------------------------------------------------


def _apply_chat_template(tokenizer, user_text: str) -> str:
    """Return ``user_text`` wrapped in the tokenizer's chat template.

    Falls back to the raw text if the tokenizer has no template
    (older non-instruct models). ``add_generation_prompt=True`` puts
    the model into assistant-reply posture — this is the posture
    Arditi et al. §3.1 extract the refusal direction from.
    """
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:  # pragma: no cover — defensive
            logger.warning("chat_template application failed; using raw prompt")
    return user_text


def _n_layers(drafter) -> int:
    """Return the number of transformer blocks on an HF causal LM."""
    cfg = drafter.config
    for attr in (
        "num_hidden_layers", "n_layer", "num_layers", "n_layers"
    ):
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
        raise IndexError(
            f"layer {layer} out of range for {len(blocks)} blocks"
        )
    return blocks[layer]
