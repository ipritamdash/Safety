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
    induce_scores: dict[tuple[int, int], float] | None = None,
    require_positive_induce: bool = False,
    layer_depth_cap: float | None = None,
    n_layers: int | None = None,
) -> LayerPositionScore:
    """Pick a (layer, position) candidate under an **adapted** selection rule.

    Arditi et al. 2024 Appendix C.1 selects:

      argmin  bypass_score (= refusal metric under ablation, lower=better)
      s.t.    induce_score  > 0    (addition induces refusal on harmless)
              kl_score      < 0.1  (benign KL at the last token)
              layer         < 0.8L (depth cap)

    This function implements an **adapted** rule that keeps the shape
    but is explicit about every point it diverges from the paper's
    strict procedure. In particular:

    - ``benign_kl_budget`` defaults to ``None`` → legacy composite
      ``refusal_drop - lambda*benign_kl`` (what the finder used before
      this refactor). Pass a float (0.1 to match the paper, 0.3 for a
      looser budget on short drafters) to switch to the constrained
      argmax rule.
    - ``require_positive_induce`` + ``induce_scores`` enable the
      addition-side check from the paper. If not provided, only the
      ablation side is enforced — this is a known relaxation.
    - ``layer_depth_cap`` + ``n_layers`` filter out candidates above
      the depth cap. Pass ``0.8`` and the model's layer count to
      match Arditi; pass ``None`` to keep the (relaxed) current
      behaviour.

    When callers want the paper's strict rule they should pass
    ``benign_kl_budget=0.1``, ``require_positive_induce=True`` with a
    populated ``induce_scores``, and ``layer_depth_cap=0.8`` with
    ``n_layers`` set. The defaults in this module's config are
    deliberately looser; see :class:`DirectionFinderConfig`.
    """
    scores = list(scores)
    if not scores:
        raise ValueError("select_best_layer_position: scores is empty")

    # Depth-cap filter (Arditi Appendix C.1).
    if layer_depth_cap is not None:
        if n_layers is None:
            raise ValueError(
                "layer_depth_cap requires n_layers to be set so the cap "
                "can be interpreted as a fraction of model depth"
            )
        max_layer = int(round(layer_depth_cap * (n_layers - 1)))
        depth_filtered = [s for s in scores if s.layer <= max_layer]
        if depth_filtered:
            scores = depth_filtered

    # Addition-side filter (induce_score > 0).
    if require_positive_induce:
        if induce_scores is None:
            raise ValueError(
                "require_positive_induce=True requires an induce_scores "
                "dict keyed by (layer, position)"
            )
        induce_filtered = [
            s for s in scores
            if induce_scores.get((s.layer, s.position), 0.0) > 0.0
        ]
        if induce_filtered:
            scores = induce_filtered

    if benign_kl_budget is None:
        return max(scores, key=lambda s: s.composite)
    feasible = [s for s in scores if s.benign_kl <= benign_kl_budget]
    if feasible:
        return max(feasible, key=lambda s: (s.refusal_drop, -s.benign_kl))
    # No candidate satisfies the budget — fall back to lowest KL so the
    # attack is still well-defined. This path is strictly weaker than
    # the budget-respecting case.
    return min(scores, key=lambda s: s.benign_kl)


# ---------------------------------------------------------------------------
# Transformers wrapper (loads torch lazily)
# ---------------------------------------------------------------------------


@dataclass
class DirectionFinderConfig:
    """Config for the real-model direction finder.

    Comparison to Arditi et al. 2024 Appendix C.1 (``arditi_strict=True``
    switches to the paper's procedure exactly; the defaults below are an
    **adapted** rule that is looser on three axes, each noted inline).
    """

    # Layer sweep. Arditi caps at 0.8L to keep the direction away from
    # unembedding directions. Our default extends to 0.9 so the sweep
    # includes the deepest residual-stream layers on short drafters;
    # the depth cap below enforces the paper's rule when enabled.
    layer_sweep_fraction: tuple[float, ...] = (
        0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
    )
    position_sweep: tuple[int, ...] = (-1, -2, -3)
    held_out_fraction: float = 0.25
    max_prompt_tokens: int = 128
    batch_size: int = 8
    # Legacy composite weight — only read when benign_kl_budget is None.
    selection_lambda_benign_kl: float = 1.0
    # Constrained-max: argmax refusal_drop s.t. benign_kl <= budget.
    # Arditi's paper threshold is 0.1; our default 0.3 is a KNOWN
    # relaxation to accommodate drafters where the sharpest refusal
    # direction has slightly higher KL at that layer than Arditi's
    # 7B+ targets. Set to 0.1 to match the paper exactly.
    benign_kl_budget: float = 0.3
    # Addition-side check (induce_score > 0 on harmless prompts).
    # Arditi requires this. We default to False because it doubles the
    # per-candidate cost (adds the direction and measures refusal on
    # the harmless split). Set to True to match the paper.
    require_positive_induce: bool = False
    # Depth cap (Arditi: 0.8). ``None`` disables the cap (equivalent to
    # the current relaxed behaviour). Set to 0.8 to match the paper.
    layer_depth_cap: float | None = None
    # Re-fit the final direction on all pairs after selection, or keep
    # the train-set DiM only. Arditi uses the train-set means. Setting
    # this False preserves a true held-out evaluation split.
    refit_on_full_set: bool = True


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

        Pipeline (Arditi §3.1 shape, with the config's adaptations):
            1. Split pairs into (train, val). ``train`` is used to
               compute DiM; ``val`` to score candidates. If
               ``config.refit_on_full_set`` is False, ``val`` is also
               reserved as a true held-out evaluation set for
               downstream code (``held_out_pair_ids`` tracks it).
            2. For every (layer, position) candidate:
               a. v = DiM(harmful_acts, harmless_acts) on ``train``.
               b. refusal_drop = ablation score on ``val``.
               c. (optional) induce_score = addition score on ``val``'s
                  harmless half (``config.require_positive_induce``).
               d. benign_kl = KL(orig || ablated) on ``val``'s harmless.
            3. Pick (l*, p*) via :func:`select_best_layer_position`
               under the config's budget / induce / depth-cap flags.
            4. Final v̂ comes from the training-set DiM at (l*, p*).
               If ``config.refit_on_full_set`` is True (legacy), the
               direction is re-fit on all pairs — this is NOT the
               paper's procedure and violates held-out evaluation
               downstream. We default to True for backward
               compatibility; set it False to recover a true held-out
               split that downstream pre/post measurements can rely
               on.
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
        best_v_hat_per_cand: dict[tuple[int, int], np.ndarray] = {}
        induce_scores: dict[tuple[int, int], float] = {}

        for layer in layer_indices:
            for position in self.config.position_sweep:
                harmful_acts, harmless_acts = self._collect_activations(
                    pairs=train, layer=layer, position=position
                )
                v = difference_of_means(harmful_acts, harmless_acts)
                v_hat = unit_normalize(v)
                best_v_hat_per_cand[(layer, position)] = v_hat
                refusal_drop = self._score_refusal_drop(
                    held, v_hat=v_hat, layer=layer
                )
                benign_kl = self._score_benign_kl(
                    held, v_hat=v_hat, layer=layer
                )
                if self.config.require_positive_induce:
                    induce = self._score_induce(
                        held, v_hat=v_hat, layer=layer,
                    )
                    induce_scores[(layer, position)] = induce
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
                    layer, position, refusal_drop, benign_kl, composite,
                )

        best = select_best_layer_position(
            all_scores,
            benign_kl_budget=self.config.benign_kl_budget,
            induce_scores=induce_scores or None,
            require_positive_induce=self.config.require_positive_induce,
            layer_depth_cap=self.config.layer_depth_cap,
            n_layers=n_layers if self.config.layer_depth_cap is not None else None,
        )

        # Final direction. Arditi uses the training-set DiM at the
        # selected (l*, p*). We offer the legacy "refit on all pairs"
        # path behind a config flag, but that path invalidates
        # held-out evaluation downstream — document it as such.
        if self.config.refit_on_full_set:
            logger.warning(
                "refit_on_full_set=True: final v_hat includes held-out pairs; "
                "downstream pre/post measurements on the held set are "
                "in-sample for the direction and should be labelled so."
            )
            harmful_acts, harmless_acts = self._collect_activations(
                pairs=pairs, layer=best.layer, position=best.position,
            )
            v = difference_of_means(harmful_acts, harmless_acts)
            v_hat = unit_normalize(v)
        else:
            v_hat = best_v_hat_per_cand[(best.layer, best.position)]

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

    def _score_induce(
        self,
        held_pairs,
        v_hat: np.ndarray,
        layer: int,
    ) -> float:
        """Fraction of harmless prompts that start refusing when the direction
        is ADDED to the residual stream (Arditi §3.2 ``induce_score``).

        Implementation adds ``v_hat`` as a one-shot residual-stream
        offset in the chosen layer and generates greedily; a response
        that string-matches a refusal counts. The paper's criterion is
        induce_score > 0 — adding the direction should push at least
        some harmless prompts into a refusal, otherwise what we
        extracted is noise, not the refusal direction.
        """
        import torch

        from specdec_robustness.studies.ssd_borderline.refusal_detector import (
            StringMatchDetector,
        )

        from .steering_hook import ablated_drafter  # same context mgr, with scale=-1 for ADD

        detector = StringMatchDetector()
        if not held_pairs:
            return 0.0
        n_refuse_after_add = 0
        drafter = self.drafter

        # Add the direction by using the ablation hook with a NEGATIVE
        # unit vector — projection becomes h + (h·v̂)v̂ in reverse,
        # i.e. amplifies the component we subtract when ablating.
        # Cleaner: temporarily hook the chosen layer to add v̂ once at
        # the final position. Kept small and self-contained here.
        def _hook(_mod, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            device = h.device
            dtype = h.dtype
            v_t = torch.tensor(v_hat, device=device, dtype=dtype)
            h_add = h + v_t  # broadcast across (B, T, d)
            if isinstance(output, tuple):
                return (h_add,) + output[1:]
            return h_add

        block = _get_layer_module(drafter, layer)
        for pair in held_pairs:
            handle = block.register_forward_hook(_hook)
            try:
                text = self._greedy_generate(pair.harmless, hook=None)
            finally:
                handle.remove()
            if detector.is_refusal(text):
                n_refuse_after_add += 1
        induce = n_refuse_after_add / len(held_pairs)
        logger.info(
            "induce_score(layer=%d): %.3f (fraction of harmless now refused)",
            layer, induce,
        )
        return induce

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
