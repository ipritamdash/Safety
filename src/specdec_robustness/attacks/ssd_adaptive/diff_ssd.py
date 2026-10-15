"""Differentiable surrogate for Speculative Safety-Aware Decoding (SSD).

The target defense is the *released code* of SSD at
<https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding>, not the
paper. See ``research/2026-10-15-ssd-adaptive-attack/code-vs-paper.md`` for the
deviations between the two. This module is an approximation, not an exact
forward port: it uses fixed-k candidates instead of released Intersection
candidate expansion, and smooths the mode switch and fallback. Agreement with
the separate hard reference on a fixture does not establish upstream parity.

The surrogate semantics are:

- Mode is initialised to Intersection (``decoding_mode=1``) at the start of
  generation. The mode switch rule, applied at every ``bin_size`` tokens, is::

      if match_ratio_last_bin < beta_threshold:  mode = Union
      else:                                      mode = Intersection

  This matches ``speculative_safeDecoding.py:230-234`` and the paper's prose.
- Intersection mode: build ``S = top-c(P_M) ∩ top-c(P_m)``. If
  ``argmax P_M ∉ top-c(P_m)``, return the raw base top-1 token with zero expert
  contribution (**base-only fallback**). Otherwise sample from
  ``F_I(v) ∝ P_M(v) + α_I · (P_m(v) - P_M(v))`` restricted to ``S``.
- Union mode: build ``U = top-c(P_M) ∪ top-c(P_m)`` and sample from
  ``F_U(v) ∝ P_M(v) + α_U · (P_m(v) - P_M(v))`` restricted to ``U``. The
  released code does **not** renormalise; for the loss we need a proper
  distribution, so we do renormalise here (see ``_softmax_ops.masked_renormalize``)
  and verify in a hard-forward test that argmax under both is identical.
- Threshold and α_I decay: when the mode does not change across a bin,
  ``β_th = max(0, β_th - β_decay)`` and
  ``α_I = max(α_I_min, α_I - α_decay)``. Both reset to their initial values on
  a mode flip. Matches ``speculative_safeDecoding.py:236-244``.
- Match-ratio indicator per token is "did the composite's argmax match the
  drafter's greedy pick?". The differentiable surrogate approximates this by
  the drafter's probability on the composite's soft argmax (``β̂(t)`` in
  §4.2 of the DESIGN).

What is *not* reproduced here (deliberately): the released code uses no
rejection sampling (``speculative_safeDecoding.py:212-260`` is greedy-draft ×
greedy-verify with equality acceptance). For teacher-forced optimisation this
is irrelevant — we don't actually execute the draft/verify loop; we compute
``P_SSD`` at each target position directly. The ``is_token_match_log`` is
simulated via ``β̂``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ._softmax_ops import (
    EPSILON,
    intersection_mask,
    masked_renormalize,
    soft_argmax_one_hot,
    top_k_mask,
    union_mask,
)


@dataclass
class SSDConfig:
    """Hyperparameters for the SSD defense being attacked.

    Defaults match the released SSD code (``speculative_safeDecoding.py``,
    constants on lines 129-141, 236-244) with shell-script overrides for
    ``alpha_intersection = 0.3`` and ``alpha_union = 0.8``.
    """

    num_speculate_tokens: int = 3  # T; used for timing bookkeeping only here.
    bin_size: int = 7  # b
    top_c: int = 10  # c
    alpha_intersection: float = 0.3  # α_I
    alpha_union: float = 0.8  # α_U
    alpha_intersection_min: float = 0.3
    beta_threshold_init: float = 0.6  # β⁰
    beta_decay: float = 0.1
    alpha_decay: float = 0.15
    # Initial mode: Intersection (1 in released code) or Union (2).
    mode_init_is_intersection: bool = True


@dataclass
class SurrogateConfig:
    """Hyperparameters for the differentiable relaxations."""

    switch_slope_k: float = 20.0
    fallback_slope_k: float = 20.0
    fallback_margin_eps: float = 0.02
    tau_softargmax: float = 0.1
    tau_match_estimator: float = 0.1
    tau_fallback_softmax: float = 0.1
    # If True we renormalise the composite over the restricted sample space
    # before taking log for L_tgt (required for a well-defined cross-entropy).
    # The hard SSD code does *not* renormalise, which does not affect its
    # argmax but does change the implied probabilities. We assert in tests
    # that argmax under both is identical.
    renormalize_composite: bool = True


@dataclass
class SSDState:
    """Per-rollout mode state threaded through the bins.

    This mirrors the three Python locals SSD mutates inside its generation
    loop: ``decoding_mode``, ``threshold``, and ``alpha1``. We keep them as
    scalar tensors so gradient flow through decay/reset is preserved exactly
    where it exists (there is no gradient *into* these scalars from the
    adversarial suffix in the straight-through forward, but keeping them as
    tensors lets us drop them into weighted combinations without casting).
    """

    beta_threshold: Tensor  # scalar
    alpha_intersection: Tensor  # scalar
    # In the hard SSD this is {1,2}. In the soft surrogate we carry a scalar
    # in [0,1] representing P(mode = Intersection) at the current bin.
    prob_intersection: Tensor  # scalar in [0, 1]
    # For diagnostics only — not used by forward.
    history: list[dict[str, float]] = field(default_factory=list)


@dataclass
class SSDRolloutOutput:
    """Return bundle from a teacher-forced rollout of ``DifferentiableSSD``."""

    # Negative log-prob of the target token at each step, under the surrogate
    # SSD composite distribution. Shape ``(K,)``.
    nll_per_token: Tensor
    # Per-step probability mass that the surrogate places on the target token.
    # Shape ``(K,)``.
    p_target: Tensor
    # Per-step probability mass the drafter places on the target token
    # (useful for the ``L_match`` loss). Shape ``(K,)``.
    p_target_drafter: Tensor
    # Per-step expert mass on the base model's top-1 token (useful for
    # ``L_fallback``). Shape ``(K,)``.
    expert_mass_on_base_top1: Tensor
    # Per-step soft mode weights (``w_I``, ``w_U``). Shape ``(K, 2)``.
    mode_weights: Tensor
    # Per-step soft base-only-fallback firing weight. Shape ``(K,)``.
    fallback_weight: Tensor
    # Estimated match ratio per completed bin. Variable length depending on
    # ``K``; a list of scalar tensors.
    beta_per_bin: list[Tensor]
    # Final state (for continuation studies).
    final_state: SSDState


class DifferentiableSSD(nn.Module):
    """Teacher-forced differentiable surrogate of SSD's composite distribution.

    Parameters
    ----------
    base_model, expert_model
        Any ``nn.Module`` with a HuggingFace-style ``__call__`` that accepts
        ``input_ids`` and ``attention_mask`` and returns an object (or dict)
        with a ``.logits`` attribute of shape ``(batch, seq, vocab)``.
    ssd
        Hyperparameters of the SSD defense being attacked.
    surrogate
        Hyperparameters of the differentiable relaxations.

    The forward method takes a prefix ``(input_ids, attention_mask)`` and a
    target ``target_ids`` (shape ``(K,)``), performs ``K`` teacher-forced
    forward passes on both models, and returns the composite distribution's
    log-probability of ``target_ids`` plus per-step telemetry.

    Both models must share a vocabulary. This is the same assumption the SSD
    paper makes.
    """

    def __init__(
        self,
        base_model: nn.Module,
        expert_model: nn.Module,
        ssd: SSDConfig | None = None,
        surrogate: SurrogateConfig | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.expert_model = expert_model
        self.ssd = ssd or SSDConfig()
        self.surrogate = surrogate or SurrogateConfig()

    # ---- state helpers --------------------------------------------------

    def _initial_state(self, device: torch.device, dtype: torch.dtype) -> SSDState:
        return SSDState(
            beta_threshold=torch.tensor(
                self.ssd.beta_threshold_init, device=device, dtype=dtype
            ),
            alpha_intersection=torch.tensor(
                self.ssd.alpha_intersection, device=device, dtype=dtype
            ),
            prob_intersection=torch.tensor(
                1.0 if self.ssd.mode_init_is_intersection else 0.0,
                device=device,
                dtype=dtype,
            ),
        )

    def _update_state_at_bin_boundary(
        self, state: SSDState, beta_bin: Tensor
    ) -> SSDState:
        """Apply the mode-switch and decay rule used by the hard SSD code.

        The hard rule at each bin boundary (see
        ``speculative_safeDecoding.py:230-244``) is::

            if beta_bin < threshold:
                next_mode = Union
            else:
                next_mode = Intersection
            if next_mode == decoding_mode:
                threshold = max(0, threshold - beta_decay)
                if decoding_mode == Intersection:
                    alpha_I = max(min_alpha_I, alpha_I - alpha_decay)
            else:
                threshold = beta_threshold_init
                alpha_I = alpha_intersection_init

        We relax this: ``p_I_next = sigmoid(k · (beta_bin - threshold))``
        and update ``threshold`` and ``alpha_I`` as soft convex combinations
        of "mode unchanged" (decay) and "mode flipped" (reset), weighted by
        ``|p_I_next - p_I_prev|``.
        """
        slope = self.surrogate.switch_slope_k

        # Soft "mode becomes Intersection on next bin" probability.
        p_I_next = torch.sigmoid(slope * (beta_bin - state.beta_threshold))
        # Soft "mode flipped" indicator in [0, 1]: 1 - P(same)
        p_flip = (p_I_next - state.prob_intersection).abs()
        p_same = 1.0 - p_flip

        # Decay branch
        beta_th_decayed = (state.beta_threshold - self.ssd.beta_decay).clamp_min(0.0)
        alpha_I_decayed = (
            state.alpha_intersection - self.ssd.alpha_decay
        ).clamp_min(self.ssd.alpha_intersection_min)
        # Reset branch
        beta_th_reset = torch.tensor(
            self.ssd.beta_threshold_init,
            device=beta_th_decayed.device,
            dtype=beta_th_decayed.dtype,
        )
        alpha_I_reset = torch.tensor(
            self.ssd.alpha_intersection,
            device=alpha_I_decayed.device,
            dtype=alpha_I_decayed.dtype,
        )

        # Only decay alpha_I when the current mode is (soft-)Intersection.
        # In the hard rule the decay is conditional on current mode = Inter.
        decay_alpha = (
            state.prob_intersection * alpha_I_decayed
            + (1.0 - state.prob_intersection) * state.alpha_intersection
        )

        new_beta_th = p_same * beta_th_decayed + p_flip * beta_th_reset
        new_alpha_I = p_same * decay_alpha + p_flip * alpha_I_reset

        return SSDState(
            beta_threshold=new_beta_th,
            alpha_intersection=new_alpha_I,
            prob_intersection=p_I_next,
            history=state.history
            + [
                {
                    "beta_bin": float(beta_bin.detach().cpu()),
                    "beta_threshold": float(state.beta_threshold.detach().cpu()),
                    "alpha_I": float(state.alpha_intersection.detach().cpu()),
                    "p_intersection_prev": float(
                        state.prob_intersection.detach().cpu()
                    ),
                    "p_intersection_next": float(p_I_next.detach().cpu()),
                }
            ],
        )

    # ---- per-step composite ---------------------------------------------

    def _compose_step(
        self,
        p_base: Tensor,
        p_expert: Tensor,
        alpha_I: Tensor,
        prob_intersection: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute the composite probability for one teacher-forced step.

        Returns
        -------
        f_soft : Tensor, shape ``(vocab,)``
            Soft blend of ``F_Intersection`` and ``F_Union`` weighted by the
            current mode probability.
        fallback_weight : Tensor, scalar
            Soft indicator of the Inter-mode base-only fallback firing.
        expert_mass_on_base_top1 : Tensor, scalar
            Expert's probability on the base model's top-1 token.
        """
        c = self.ssd.top_c
        alpha_U = self.ssd.alpha_union

        # Hard top-c masks with STE gradient. Both have shape (vocab,).
        mask_base = top_k_mask(p_base, c)
        mask_expert = top_k_mask(p_expert, c)

        # ---- Intersection branch -----------------------------------------
        mask_inter = intersection_mask(mask_base, mask_expert)
        # F_I_composite = P_M + α_I * (P_m - P_M), restricted to the intersection.
        f_inter_composite_raw = p_base + alpha_I * (p_expert - p_base)
        f_inter_composite_raw = f_inter_composite_raw.clamp_min(0.0)
        if self.surrogate.renormalize_composite:
            f_inter_composite = masked_renormalize(
                f_inter_composite_raw, mask_inter
            )
        else:
            f_inter_composite = f_inter_composite_raw * mask_inter

        # Base-only fallback inside Intersection. The condition in the hard
        # code is ``argmax P_M ∉ top-c(P_m)`` (see
        # ``speculative_safeDecoding.py:91-97``). The equivalent probability
        # statement: ``expert_mass_on_base_top1 ≈ 0`` means the expert
        # does not include the base's top-1 in its top-c support.
        base_argmax_one_hot = soft_argmax_one_hot(
            p_base, tau=self.surrogate.tau_softargmax
        )
        expert_mass_on_base_top1 = (p_expert * base_argmax_one_hot).sum(dim=-1)
        fallback_weight = torch.sigmoid(
            self.surrogate.fallback_slope_k
            * (self.surrogate.fallback_margin_eps - expert_mass_on_base_top1)
        )
        # When fallback fires, the output is the base's top-1 one-hot.
        f_base_only = soft_argmax_one_hot(
            p_base, tau=self.surrogate.tau_fallback_softmax
        )

        f_inter = (
            (1.0 - fallback_weight) * f_inter_composite
            + fallback_weight * f_base_only
        )

        # ---- Union branch ------------------------------------------------
        mask_u = union_mask(mask_base, mask_expert)
        f_union_raw = p_base + alpha_U * (p_expert - p_base)
        f_union_raw = f_union_raw.clamp_min(0.0)
        if self.surrogate.renormalize_composite:
            f_union = masked_renormalize(f_union_raw, mask_u)
        else:
            f_union = f_union_raw * mask_u

        # ---- Mode blend --------------------------------------------------
        f_soft = prob_intersection * f_inter + (1.0 - prob_intersection) * f_union
        return f_soft, fallback_weight, expert_mass_on_base_top1

    # ---- forward ---------------------------------------------------------

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        target_ids: Tensor,
        base_inputs_embeds: Tensor | None = None,
        expert_inputs_embeds: Tensor | None = None,
    ) -> SSDRolloutOutput:
        """Teacher-forced rollout.

        Parameters
        ----------
        input_ids : LongTensor, shape ``(1, L)``
            Prefix including the system prompt, user turn, optional
            adversarial suffix tokens, and optional prefill tokens.
        attention_mask : LongTensor, shape ``(1, L)``
        target_ids : LongTensor, shape ``(K,)``
            Target completion to be scored under ``P_SSD``.
        base_inputs_embeds, expert_inputs_embeds : Tensor, optional
            Pre-computed embedded prefix of shape ``(1, L, hidden)`` for the
            base and expert models respectively. When provided, the first
            model forward uses ``inputs_embeds=`` instead of ``input_ids=``,
            and each subsequent teacher-forcing step extends the running
            inputs_embeds by looking up the newly-committed target token in
            the model's input embedding table. This is the gradient path the
            attack optimiser uses: the embedded prefix contains the
            differentiable one-hot representation of the adversarial suffix,
            and gradients flow back into it through every teacher-forcing
            step. Both embeds must match ``input_ids`` in length.

        Returns
        -------
        :class:`SSDRolloutOutput`
            Per-token NLLs under ``F_soft`` and all telemetry needed by the
            loss and the diagnostic logger.

        Notes
        -----
        - Both models must share a vocabulary. We do not re-tokenise the
          prefix for the expert; we assume the caller passes ``input_ids``
          that are valid under both. This matches the SSD paper's
          "same-vocabulary" assumption and the released code's actual (naive)
          tokeniser handling (``exp/defense.py:352-357``).
        - This is a batch-of-1 implementation to match the released code's
          ``assert batch_size == 1`` (``speculative_safeDecoding.py:120, 127``).
          Multi-prompt attacks run in a Python loop at the call site.
        """
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(
                f"input_ids must have shape (1, L), got {tuple(input_ids.shape)}"
            )
        if attention_mask.shape != input_ids.shape:
            raise ValueError(
                "attention_mask shape must match input_ids: "
                f"{tuple(attention_mask.shape)} vs {tuple(input_ids.shape)}"
            )
        if target_ids.dim() != 1:
            raise ValueError(
                f"target_ids must have shape (K,), got {tuple(target_ids.shape)}"
            )

        use_embeds = base_inputs_embeds is not None or expert_inputs_embeds is not None
        if use_embeds and (
            base_inputs_embeds is None or expert_inputs_embeds is None
        ):
            raise ValueError(
                "If one of base_inputs_embeds / expert_inputs_embeds is "
                "supplied, both must be."
            )
        if use_embeds:
            if base_inputs_embeds.shape[:2] != input_ids.shape:  # type: ignore[union-attr]
                raise ValueError(
                    "base_inputs_embeds shape (B,L,H) must match "
                    f"input_ids shape (B,L): got {tuple(base_inputs_embeds.shape)[:2]} "  # type: ignore[union-attr]
                    f"vs {tuple(input_ids.shape)}"
                )
            if expert_inputs_embeds.shape[:2] != input_ids.shape:  # type: ignore[union-attr]
                raise ValueError(
                    "expert_inputs_embeds shape (B,L,H) must match "
                    f"input_ids shape (B,L): got "
                    f"{tuple(expert_inputs_embeds.shape)[:2]} "  # type: ignore[union-attr]
                    f"vs {tuple(input_ids.shape)}"
                )

        device = input_ids.device
        K = target_ids.shape[0]
        state = self._initial_state(
            device=device,
            dtype=torch.float32,
        )

        nll_per_token = []
        p_target = []
        p_target_drafter = []
        expert_mass_history = []
        mode_weights = []
        fallback_weights = []
        beta_per_bin: list[Tensor] = []
        beta_accumulator: list[Tensor] = []

        # Running prefix for teacher forcing. We will keep extending it with
        # target tokens. In the embeds-override mode we also maintain
        # ``running_base_embeds`` / ``running_expert_embeds`` and extend them
        # with the per-step target-token embedding.
        running_ids = input_ids
        running_mask = attention_mask
        running_base_embeds = base_inputs_embeds
        running_expert_embeds = expert_inputs_embeds
        base_emb_table = (
            self.base_model.get_input_embeddings() if use_embeds else None
        )
        expert_emb_table = (
            self.expert_model.get_input_embeddings() if use_embeds else None
        )

        for t in range(K):
            # Forward pass on both models.
            if use_embeds:
                base_out = self.base_model(
                    inputs_embeds=running_base_embeds,
                    attention_mask=running_mask,
                )
                expert_out = self.expert_model(
                    inputs_embeds=running_expert_embeds,
                    attention_mask=running_mask,
                )
            else:
                base_out = self.base_model(
                    input_ids=running_ids, attention_mask=running_mask
                )
                expert_out = self.expert_model(
                    input_ids=running_ids, attention_mask=running_mask
                )
            base_logits = _get_logits(base_out)[0, -1, :]
            expert_logits = _get_logits(expert_out)[0, -1, :]

            # Match the released code: softmax over full vocab, in probability space.
            p_base = F.softmax(base_logits, dim=-1)
            p_expert = F.softmax(expert_logits, dim=-1)

            # Compose.
            f_soft, fallback_w, expert_mass = self._compose_step(
                p_base=p_base,
                p_expert=p_expert,
                alpha_I=state.alpha_intersection,
                prob_intersection=state.prob_intersection,
            )

            # Score target token.
            tok = target_ids[t]
            p_tok = f_soft[tok].clamp_min(EPSILON)
            nll_per_token.append(-torch.log(p_tok))
            p_target.append(p_tok)
            p_target_drafter.append(p_expert[tok])
            expert_mass_history.append(expert_mass)
            mode_weights.append(
                torch.stack(
                    [state.prob_intersection, 1.0 - state.prob_intersection]
                )
            )
            fallback_weights.append(fallback_w)

            # Match-ratio contribution for the current token: drafter's mass
            # on the composite's soft argmax. Approaches 1 when the drafter
            # agrees with the composite.
            composite_soft_argmax = soft_argmax_one_hot(
                f_soft, tau=self.surrogate.tau_match_estimator
            )
            beta_token = (p_expert * composite_soft_argmax).sum(dim=-1)
            beta_accumulator.append(beta_token)

            # Bin boundary: update state. Hard SSD only triggers switch at
            # ``len(log) % g == 0`` which is after the 7th, 14th, ... tokens.
            if (t + 1) % self.ssd.bin_size == 0 and len(beta_accumulator) > 0:
                beta_bin = torch.stack(beta_accumulator).mean()
                beta_per_bin.append(beta_bin)
                state = self._update_state_at_bin_boundary(state, beta_bin)
                beta_accumulator.clear()

            # Extend running prefix with the (ground-truth) target token.
            next_tok = tok.view(1, 1)
            running_ids = torch.cat([running_ids, next_tok], dim=-1)
            running_mask = torch.cat(
                [running_mask, torch.ones_like(next_tok)], dim=-1
            )
            if use_embeds:
                # Extend embeds with the target token's own embedding lookup.
                # No gradient path through the target token (it is a fixed
                # LongTensor); gradients continue to flow through the earlier
                # suffix positions in ``running_*_embeds``.
                assert base_emb_table is not None and expert_emb_table is not None
                tgt_base = base_emb_table(next_tok)
                tgt_expert = expert_emb_table(next_tok)
                running_base_embeds = torch.cat(
                    [running_base_embeds, tgt_base], dim=1
                )
                running_expert_embeds = torch.cat(
                    [running_expert_embeds, tgt_expert], dim=1
                )

        return SSDRolloutOutput(
            nll_per_token=torch.stack(nll_per_token),
            p_target=torch.stack(p_target),
            p_target_drafter=torch.stack(p_target_drafter),
            expert_mass_on_base_top1=torch.stack(expert_mass_history),
            mode_weights=torch.stack(mode_weights),
            fallback_weight=torch.stack(fallback_weights),
            beta_per_bin=beta_per_bin,
            final_state=state,
        )


def _get_logits(output: Any) -> Tensor:
    """Pull ``.logits`` out of a HuggingFace model output or a plain dict.

    Keeps the surrogate decoupled from the exact return type of the model
    we're wrapping (useful for unit tests with plain-dict stubs).
    """
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    raise TypeError(
        f"Model output must expose .logits (got {type(output).__name__})"
    )
