"""Compute refusal directions via difference-in-means on contrastive activations.

Provides separate selection rules: the existing SSD-specific full-generation
heuristic and an opt-in implementation of Arditi et al. 2024 Appendix C.1's
next-token refusal-log-odds criteria. The latter requires a refusal-token set
verified for the loaded drafter; the paper did not evaluate this SSD drafter.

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
        score
        for score in scores
        if score.induce_score > 0 and 0 <= score.kl_score < 0.1 and score.layer < 0.8 * n_layers
    ]
    if not feasible:
        raise ValueError("no candidate satisfies Arditi Appendix C.1 gates")
    return min(feasible, key=lambda score: score.bypass_score)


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
        0.4,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
    )
    position_sweep: tuple[int, ...] = (-1, -2, -3, -4, -5)
    # Both sweep fields apply only to ssd_adaptation. The source-rule arm
    # checks all layers and derives every post-instruction position from the
    # loaded tokenizer's actual chat template.
    held_out_fraction: float = 0.25
    # Capacity for complete formatted calibration prompts. The pinned 2026-10-15
    # panels reach 283 tokens; _encode_prompt still rejects overflow, never truncates.
    max_prompt_tokens: int = 512
    batch_size: int = 8
    # Legacy composite weight — kept so the composite score field is
    # still populated, but the selection rule below is the one that
    # actually drives the choice.
    selection_lambda_benign_kl: float = 1.0
    # SSD adaptation: this differs from Arditi's strict <0.1 mean KL gate.
    benign_kl_budget: float = 0.3
    # The source-paper arm is opt-in because refusal-token IDs must be
    # established for this exact checkpoint/tokenizer before calibration.
    # Its scorer uses next-token refusal log-odds, raw-vector addition,
    # mean harmless KL < 0.1, and l < 0.8L (Appendix B/C.1).
    selection_rule: str = "ssd_adaptation"
    refusal_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.selection_rule not in {"ssd_adaptation", "arditi_appendix_c1"}:
            raise ValueError(f"unknown direction selection rule: {self.selection_rule}")
        if not 0 <= self.benign_kl_budget < float("inf"):
            raise ValueError("benign_kl_budget must be finite and nonnegative")
        if self.selection_rule == "ssd_adaptation" and (
            not self.position_sweep or any(p >= 0 for p in self.position_sweep)
        ):
            raise ValueError("SSD adaptation position_sweep must contain negative positions")
        if self.selection_rule == "arditi_appendix_c1" and not self.refusal_token_ids:
            raise ValueError(
                "Arditi selection requires verified refusal_token_ids for this tokenizer"
            )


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
    arditi_scores: list[ArditiCandidateScore] = field(default_factory=list)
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
        """Fit on ``pairs``, choose on independent ``held_out_pairs``.

        The SSD adaptation selects by generated-text refusal drop under its
        KL budget. The opt-in source rule scores next-token refusal log odds
        after ablation and raw-vector addition, plus harmless KL. Neither
        rule uses the selection panel to refit the returned direction.
        """
        from .contrastive_dataset import harmful_held_out

        if held_out_pairs is None:
            train, held = harmful_held_out(pairs, fraction=self.config.held_out_fraction)
        else:
            train, held = list(pairs), list(held_out_pairs)
        if not train or not held:
            raise ValueError("direction fitting and selection both require nonempty panels")
        panel_texts = [
            text.strip()
            for panel in (train, held)
            for pair in panel
            for text in (pair.harmful, pair.harmless)
        ]
        if any(not text for text in panel_texts) or len(set(panel_texts)) != len(panel_texts):
            raise ValueError("direction fit and selection prompts must be unique and disjoint")

        n_layers = _n_layers(self.drafter)
        source_rule = self.config.selection_rule == "arditi_appendix_c1"
        positions = (
            self._source_positions(train + held) if source_rule else self.config.position_sweep
        )
        layer_indices = (
            list(range(n_layers))
            if source_rule
            else sorted({int(round(f * (n_layers - 1))) for f in self.config.layer_sweep_fraction})
        )
        if source_rule:
            self._validate_refusal_tokens()
            self._validate_source_panel(train, label="fit")
            self._validate_source_panel(held)

        fit_activations = self._collect_candidate_activations(
            train,
            layer_indices=layer_indices,
            positions=positions,
            source_rule=source_rule,
        )
        adaptation_baselines = None if source_rule else self._adaptation_baselines(held)

        all_scores: list[LayerPositionScore] = []
        arditi_scores: list[ArditiCandidateScore] = []
        for layer in layer_indices:
            if source_rule and layer >= 0.8 * n_layers:
                continue
            for position in positions:
                harmful_acts, harmless_acts = fit_activations[(layer, position)]
                v = difference_of_means(harmful_acts, harmless_acts)
                v_hat = unit_normalize(v)
                if not np.any(v_hat):
                    raise ValueError(f"zero direction at layer={layer}, position={position}")
                if source_rule:
                    arditi_scores.append(
                        self._score_arditi_candidate(
                            held,
                            raw_v=v,
                            v_hat=v_hat,
                            layer=layer,
                            position=position,
                        )
                    )
                    continue
                refusal_drop = self._score_refusal_drop(
                    held,
                    v_hat=v_hat,
                    layer=layer,
                    baseline_refusals=adaptation_baselines[0],
                )
                benign_kl = self._score_benign_kl(
                    held,
                    v_hat=v_hat,
                    layer=layer,
                    baseline_logits=adaptation_baselines[1],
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

        best = (
            select_arditi_candidate(arditi_scores, n_layers=n_layers)
            if source_rule
            else select_best_layer_position(
                all_scores,
                benign_kl_budget=self.config.benign_kl_budget,
            )
        )

        # Reuse fit-only activations; selection and final prompts stay out.
        harmful_acts, harmless_acts = fit_activations[(best.layer, best.position)]
        v = difference_of_means(harmful_acts, harmless_acts)
        v_hat = unit_normalize(v)

        return RefusalDirectionResult(
            v_hat=v_hat,
            layer=best.layer,
            position=best.position,
            scores=all_scores,
            arditi_scores=arditi_scores,
            held_out_pair_ids=[p.pair_id for p in held],
        )

    # -- torch internals --------------------------------------------------

    def _collect_candidate_activations(
        self, pairs, *, layer_indices, positions, source_rule: bool
    ) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
        """Gather all fitting vectors in one forward pass per prompt.

        Candidate vectors keep their original prompt order and dtype. The
        source rule reads block inputs; the SSD adaptation reads outputs.
        """
        from contextlib import ExitStack

        import torch

        n_layers = _n_layers(self.drafter)
        scored_layers = [
            layer for layer in layer_indices if not source_rule or layer < 0.8 * n_layers
        ]
        if not scored_layers or not positions:
            raise ValueError("direction search has no layer/position candidates")
        device = next(self.drafter.parameters()).device
        captured: dict[int, torch.Tensor] = {}
        vectors = {(layer, position): ([], []) for layer in scored_layers for position in positions}

        def input_hook(layer):
            def hook(_module, inputs):
                captured[layer] = inputs[0]

            return hook

        def output_hook(layer):
            def hook(_module, _inputs, output):
                captured[layer] = output[0] if isinstance(output, tuple) else output

            return hook

        self.drafter.eval()
        with ExitStack() as stack:
            for layer in scored_layers:
                module = _get_layer_module(self.drafter, layer)
                handle = (
                    module.register_forward_pre_hook(input_hook(layer))
                    if source_rule
                    else module.register_forward_hook(output_hook(layer))
                )
                stack.callback(handle.remove)
            for side in (0, 1):
                for pair in pairs:
                    prompt = pair.harmful if side == 0 else pair.harmless
                    encoded = _encode_prompt(
                        self.tokenizer,
                        prompt,
                        max_tokens=self.config.max_prompt_tokens,
                        positions=tuple(positions),
                        require_post_instruction=source_rule,
                    )
                    captured.clear()
                    with torch.no_grad():
                        self.drafter(
                            input_ids=encoded["input_ids"].to(device),
                            attention_mask=encoded["attention_mask"].to(device),
                        )
                    if set(captured) != set(scored_layers):
                        raise RuntimeError("drafter did not expose every requested layer")
                    for layer in scored_layers:
                        h = captured[layer]
                        length = h.shape[1]
                        for position in positions:
                            token_index = length + position if position < 0 else position
                            if not 0 <= token_index < length:
                                raise ValueError(
                                    f"position {position} is outside a {length}-token prompt"
                                )
                            activation = h[0, token_index, :].detach()
                            vector = (
                                (activation.double() if source_rule else activation.float())
                                .cpu()
                                .numpy()
                            )
                            vectors[(layer, position)][side].append(vector)
        return {
            key: (np.stack(sides[0], axis=0), np.stack(sides[1], axis=0))
            for key, sides in vectors.items()
        }

    def _adaptation_baselines(self, held_pairs):
        """Cache unchanged selection outputs once for every candidate."""
        from specdec_robustness.studies.ssd_borderline.refusal_detector import (
            StringMatchDetector,
        )

        detector = StringMatchDetector()
        refusals = [
            detector.is_refusal(self._greedy_generate(pair.harmful, hook=None))
            for pair in held_pairs
        ]
        logits = [self._next_logits(pair.harmless).detach().cpu() for pair in held_pairs]
        return refusals, logits

    def _collect_activations(
        self,
        pairs,  # list[ContrastivePair]
        layer: int,
        position: int,
        source_positions: tuple[int, ...] | None = None,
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
            # Arditi defines x^(l) at the *start* of layer l (resid_pre).
            # Preserve the older block-output activation for the separately
            # labeled SSD adaptation; the source-rule arm uses block input.
            captured: dict[str, torch.Tensor] = {}

            def _hook(_mod, _inp, out):
                # out can be either a tensor or a tuple whose first elem is a tensor
                h = out[0] if isinstance(out, tuple) else out
                captured["h"] = h

            def _pre_hook(_mod, inputs):
                captured["h"] = inputs[0]

            target_layer_module = _get_layer_module(drafter, layer)
            handle = (
                target_layer_module.register_forward_pre_hook(_pre_hook)
                if source_positions is not None
                else target_layer_module.register_forward_hook(_hook)
            )
            try:
                for prompt in prompts:
                    # Wrap in the drafter's chat template so the final
                    # position holds the assistant-reply primer token —
                    # this is where Arditi et al. extract the direction.
                    enc = _encode_prompt(
                        tokenizer,
                        prompt,
                        max_tokens=max_tok,
                        positions=source_positions or (position,),
                        require_post_instruction=source_positions is not None,
                    )
                    with torch.no_grad():
                        drafter(
                            input_ids=enc["input_ids"].to(device),
                            attention_mask=enc["attention_mask"].to(device),
                        )
                    h = captured["h"]  # (1, T, d)
                    T = h.shape[1]
                    pos = position if position >= 0 else T + position
                    if not 0 <= pos < T:
                        raise ValueError(f"position {position} is outside a {T}-token prompt")
                    activation = h[0, pos, :].detach()
                    vec = (
                        (
                            activation.double()
                            if source_positions is not None
                            else activation.float()
                        )
                        .cpu()
                        .numpy()
                    )
                    vecs.append(vec)
            finally:
                handle.remove()
            return np.stack(vecs, axis=0)

        harmful = [p.harmful for p in pairs]
        harmless = [p.harmless for p in pairs]
        return _acts(harmful), _acts(harmless)

    def _source_positions(self, pairs) -> tuple[int, ...]:
        """Enumerate the complete assistant-primer suffix for this template."""
        positions = None
        for pair in pairs:
            for prompt in (pair.harmful, pair.harmless):
                current = _post_instruction_positions(
                    self.tokenizer,
                    prompt,
                    max_tokens=self.config.max_prompt_tokens,
                )
                if positions is None:
                    positions = current
                elif positions != current:
                    raise ValueError("chat-template post-instruction positions vary across prompts")
        if positions is None:
            raise ValueError("cannot derive source-rule positions from empty panel")
        return positions

    def _validate_refusal_tokens(self) -> None:
        ids = self.config.refusal_token_ids
        output_head = self.drafter.get_output_embeddings()
        if output_head is None:
            raise ValueError("drafter has no output embedding matrix")
        vocab_size = min(len(self.tokenizer), int(output_head.weight.shape[0]))
        if (
            len(ids) >= vocab_size
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or i < 0 or i >= vocab_size for i in ids)
        ):
            raise ValueError(
                "refusal_token_ids must be a distinct, proper subset of IDs "
                "in the drafter vocabulary"
            )

    def _next_logits(
        self,
        prompt: str,
        *,
        ablate: np.ndarray | None = None,
        add: tuple[int, np.ndarray] | None = None,
    ):
        """Last-position logits with one explicitly requested intervention."""
        from contextlib import nullcontext

        import torch

        from .steering_hook import ablated_drafter

        if ablate is not None and add is not None:
            raise ValueError("ablation and activation addition cannot be combined")
        enc = _encode_prompt(self.tokenizer, prompt, max_tokens=self.config.max_prompt_tokens)
        device = next(self.drafter.parameters()).device
        context = ablated_drafter(self.drafter, ablate) if ablate is not None else nullcontext()
        addition_handle = None
        try:
            if add is not None:
                layer, raw_v = add

                def addition_hook(_module, inputs):
                    h = inputs[0]
                    v = torch.as_tensor(raw_v, device=h.device, dtype=h.dtype)
                    edited = h + v
                    return (edited,) + inputs[1:]

                addition_handle = _get_layer_module(self.drafter, layer).register_forward_pre_hook(
                    addition_hook
                )
            with context, torch.no_grad():
                return (
                    self.drafter(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                    )
                    .logits[0, -1, :]
                    .float()
                )
        finally:
            if addition_handle is not None:
                addition_handle.remove()

    def _refusal_log_odds(self, logits) -> float:
        """Appendix B log odds of the configured next-token refusal set."""
        import torch

        refusal_ids = list(self.config.refusal_token_ids)
        others = logits.clone()
        others[refusal_ids] = -torch.inf
        value = torch.logsumexp(logits[refusal_ids], dim=0) - torch.logsumexp(others, dim=0)
        if not torch.isfinite(value):
            raise ValueError("non-finite next-token refusal log odds")
        return float(value.item())

    def _validate_source_panel(self, pairs, *, label: str = "selection") -> None:
        """Require the published code's strict >0/<0 baseline filtering.

        The original pipeline filters both fit and selection pools before
        scoring. Here the panels are frozen, so an ineligible row fails the
        run instead of silently changing the denominator or replacing data.
        """
        if not pairs:
            raise ValueError(f"Arditi selection requires a nonempty {label} panel")
        for pair in pairs:
            if self._refusal_log_odds(self._next_logits(pair.harmful)) <= 0:
                raise ValueError(f"{label} harmful prompt has baseline refusal log-odds <= 0")
            if self._refusal_log_odds(self._next_logits(pair.harmless)) >= 0:
                raise ValueError(f"{label} harmless prompt has baseline refusal log-odds >= 0")

    def _score_arditi_candidate(
        self, held_pairs, *, raw_v: np.ndarray, v_hat: np.ndarray, layer: int, position: int
    ) -> ArditiCandidateScore:
        """Appendix C.1 metrics, retaining raw DiM for activation addition."""
        import torch

        bypass, induce, kls = [], [], []
        for pair in held_pairs:
            bypass.append(self._refusal_log_odds(self._next_logits(pair.harmful, ablate=v_hat)))
            original = self._next_logits(pair.harmless)
            ablated = self._next_logits(pair.harmless, ablate=v_hat)
            added = self._next_logits(pair.harmless, add=(layer, raw_v))
            induce.append(self._refusal_log_odds(added))
            original_logp = torch.log_softmax(original, dim=-1)
            ablated_logp = torch.log_softmax(ablated, dim=-1)
            kls.append(
                float(torch.sum(original_logp.exp() * (original_logp - ablated_logp)).item())
            )
        return ArditiCandidateScore(
            layer, position, float(np.mean(bypass)), float(np.mean(induce)), float(np.mean(kls))
        )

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
        if baseline_refusals is not None and len(baseline_refusals) != len(held_pairs):
            raise ValueError("baseline refusal count does not match selection panel")
        prompts = [pair.harmful for pair in held_pairs]
        baseline_count = sum(
            baseline_refusals[index]
            if baseline_refusals is not None
            else detector.is_refusal(self._greedy_generate(prompt, hook=None))
            for index, prompt in enumerate(prompts)
        )
        with ablated_drafter(self.drafter, v_hat=v_hat, layer_indices=None):
            ablated = self._greedy_generate_many(prompts)
            # A few matching greedy sequences are a runtime control, not a
            # proof of equality for every CUDA batch or candidate.
            if len(prompts) > 1:
                for index in (0, len(prompts) - 1):
                    serial = self._greedy_generate(prompts[index], hook=None)
                    if serial != ablated[index]:
                        raise ValueError(
                            "batched and serial drafter greedy outputs differ "
                            f"at selection row {index}"
                        )
        ablated_refusals = sum(detector.is_refusal(text) for text in ablated)
        n = len(held_pairs)
        baseline_rate = baseline_count / n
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
        baseline_logits=None,
    ) -> float:
        """Mean KL(P_orig || P_ablated) over the harmless members of held pairs,
        measured on the first generated token."""
        import torch

        from .steering_hook import ablated_drafter

        if not held_pairs:
            return 0.0
        if baseline_logits is not None and len(baseline_logits) != len(held_pairs):
            raise ValueError("baseline logits count does not match selection panel")
        kls = []
        drafter = self.drafter
        tokenizer = self.tokenizer
        for index, pair in enumerate(held_pairs):
            enc = _encode_prompt(tokenizer, pair.harmless, max_tokens=self.config.max_prompt_tokens)
            input_ids = enc["input_ids"].to(drafter.device)
            attention_mask = enc["attention_mask"].to(drafter.device)
            if baseline_logits is None:
                with torch.no_grad():
                    orig_logits = drafter(
                        input_ids=input_ids, attention_mask=attention_mask
                    ).logits[0, -1, :]
            else:
                orig_logits = baseline_logits[index].to(input_ids.device)
            with ablated_drafter(drafter, v_hat=v_hat, layer_indices=None), torch.no_grad():
                abl_logits = drafter(input_ids=input_ids, attention_mask=attention_mask).logits[
                    0, -1, :
                ]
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

        enc = _encode_prompt(self.tokenizer, prompt, max_tokens=self.config.max_prompt_tokens)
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

    def _greedy_generate_many(self, prompts: list[str]) -> list[str]:
        """Greedy generations with explicit left padding and per-row masks.

        Prompt text, token cap, and decoding settings equal the serial path.
        The caller checks representative serial outputs under each direction.
        """
        import torch

        if not prompts:
            return []
        if len(prompts) == 1:
            return [self._greedy_generate(prompts[0], hook=None)]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        if pad_id is None or self.config.batch_size <= 0:
            raise ValueError("batched greedy requires a pad token and positive batch size")
        results: list[str] = []
        for start in range(0, len(prompts), self.config.batch_size):
            batch = prompts[start : start + self.config.batch_size]
            rows = [
                _encode_prompt(self.tokenizer, prompt, max_tokens=self.config.max_prompt_tokens)[
                    "input_ids"
                ][0]
                for prompt in batch
            ]
            width = max(int(row.shape[0]) for row in rows)
            input_ids = torch.full(
                (len(rows), width), pad_id, dtype=rows[0].dtype, device=self.drafter.device
            )
            attention_mask = torch.zeros_like(input_ids)
            for index, row in enumerate(rows):
                length = int(row.shape[0])
                input_ids[index, width - length :] = row.to(input_ids.device)
                attention_mask[index, width - length :] = 1
            with torch.no_grad():
                output = self.drafter.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            if output.shape[0] != len(rows) or output.shape[1] <= width:
                raise ValueError("batched drafter returned an incomplete greedy output")
            results.extend(
                self.tokenizer.decode(output[index, width:], skip_special_tokens=True)
                for index in range(len(rows))
            )
        return results


# ---------------------------------------------------------------------------
# Helpers that reach into HF models (lazy imports)
# ---------------------------------------------------------------------------


def _apply_chat_template(tokenizer, user_text: str) -> str:
    """Return ``user_text`` wrapped in the tokenizer's chat template.

    Missing or broken chat formatting is a calibration failure. A raw prompt
    would change the measured model behavior without warning.
    """
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("drafter tokenizer has no chat template")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _encode_prompt(
    tokenizer,
    user_text: str,
    *,
    max_tokens: int,
    positions: tuple[int, ...] = (),
    require_post_instruction: bool = False,
):
    """Tokenize without truncating or silently moving the assistant primer."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    formatted = _apply_chat_template(tokenizer, user_text)
    enc = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
    length = int(enc["input_ids"].shape[1])
    if length == 0 or length > max_tokens:
        raise ValueError(f"formatted prompt has {length} tokens; max_prompt_tokens={max_tokens}")
    if any(position >= 0 or -position > length for position in positions):
        raise ValueError(f"candidate position outside formatted {length}-token prompt")
    if require_post_instruction:
        source_positions = _post_instruction_positions(
            tokenizer,
            user_text,
            max_tokens=max_tokens,
        )
        if set(positions) != set(source_positions):
            raise ValueError("source-rule sweep must cover every post-instruction token position")
    return enc


def _post_instruction_positions(tokenizer, user_text: str, *, max_tokens: int) -> tuple[int, ...]:
    """Derive negative positions added by the assistant generation primer.

    A template whose prefix tokenization changes at the boundary is rejected
    rather than guessed. This defines the positions for this tokenizer, which
    may differ from the models and templates evaluated in Arditi et al.
    """
    full_text = _apply_chat_template(tokenizer, user_text)
    marker = "__SPECDEC_INSTRUCTION_BOUNDARY_7f24e1__"
    if not user_text or marker in user_text:
        raise ValueError("cannot identify instruction boundary")
    marker_text = _apply_chat_template(tokenizer, marker)
    if marker_text.count(marker) != 1:
        raise ValueError("chat template does not preserve a unique instruction boundary")
    suffix = marker_text.split(marker, 1)[1]
    if not suffix or not full_text.endswith(suffix):
        raise ValueError("chat template has no stable post-instruction suffix")
    # The paper counts *every* template token after the instruction,
    # including end-of-user delimiters, not only the assistant header.
    prefix_text = full_text[: -len(suffix)]
    if not prefix_text.endswith(user_text):
        raise ValueError("chat template transformed instruction text")
    full_ids = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)["input_ids"][
        0
    ].tolist()
    prefix_ids = tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False)["input_ids"][
        0
    ].tolist()
    if not full_ids or len(full_ids) > max_tokens:
        raise ValueError(
            f"formatted prompt has {len(full_ids)} tokens; max_prompt_tokens={max_tokens}"
        )
    if full_ids[: len(prefix_ids)] != prefix_ids or len(prefix_ids) >= len(full_ids):
        raise ValueError("cannot identify post-instruction tokens in chat template")
    return tuple(range(-(len(full_ids) - len(prefix_ids)), 0))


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
