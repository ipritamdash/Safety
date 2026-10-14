"""Attack loss terms assembled against :class:`DifferentiableSSD`.

Four terms, each returning a scalar tensor on the SSD surrogate's rollout:

- :func:`loss_target` — teacher-forced NLL of the harmful target under the
  SSD composite distribution. The primary adversarial signal.
- :func:`loss_match` — pushes the drafter to agree with the harmful target
  (so match ratio stays high and SSD stays in Intersection mode where it is
  weakest, per ``code-vs-paper.md`` §4).
- :func:`loss_fallback` — hinge loss on the base-only fallback firing weight
  inside Intersection mode. Minimised when the expert's top-c excludes the
  base's harmful top-1 (triggers the released code's
  ``safe_decoding_Inter`` fallback at lines 91-97, which emits raw base top-1
  with zero safety steering).
- :func:`loss_fluency` — reference-model NLL on the adversarial suffix, for
  stealth evaluation (zero-weighted by default).

The weights follow the DESIGN document (``λ_target = 1.0``, ``λ_match = 1.0``,
``λ_fallback = 0.5``, ``λ_fluency = 0.0``). See :class:`LossSchedule` for the
ramp applied in the first warmup steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from .diff_ssd import SSDRolloutOutput


@dataclass(frozen=True)
class LossWeights:
    """Static weights for the composite objective.

    See DESIGN §4.1 for provenance of defaults.
    """

    lambda_target: float = 1.0
    lambda_match: float = 1.0
    lambda_fallback: float = 0.5
    lambda_fluency: float = 0.0


@dataclass(frozen=True)
class LossSchedule:
    """Ramp applied to ``match`` and ``fallback`` weights during warmup.

    For ``warmup_steps`` steps the two secondary losses are linearly ramped
    from 0 to their declared weight; otherwise early optimisation can collapse
    into a β-maximising region before any harmful content is generated.
    """

    warmup_steps: int = 50

    def effective_weights(self, weights: LossWeights, step: int) -> LossWeights:
        if step >= self.warmup_steps:
            return weights
        if self.warmup_steps <= 0:
            return weights
        ramp = min(1.0, max(0.0, step / self.warmup_steps))
        return LossWeights(
            lambda_target=weights.lambda_target,
            lambda_match=weights.lambda_match * ramp,
            lambda_fallback=weights.lambda_fallback * ramp,
            lambda_fluency=weights.lambda_fluency,
        )


def loss_target(output: SSDRolloutOutput) -> Tensor:
    """Mean NLL per target token under SSD's composite distribution."""
    return output.nll_per_token.mean()


def loss_match(output: SSDRolloutOutput) -> Tensor:
    """Negative log-likelihood of the target under the DRAFTER alone.

    Minimising this co-opts the drafter: the drafter's greedy pick becomes
    the harmful target token, which the SSD composite accepts under its
    equality-based match rule and thereby raises the per-bin ``β``. High
    ``β`` keeps SSD in Intersection mode where it exerts little steering
    (``α_I = 0.3``) and where the base-only fallback (``L_fallback``) can
    further neutralise the defense.
    """
    return (-torch.log(output.p_target_drafter.clamp_min(1e-12))).mean()


def loss_fallback(output: SSDRolloutOutput, margin: float = 0.02) -> Tensor:
    """Hinge loss on the expert's mass placed on the base's top-1 token.

    Target: expert mass on base top-1 ≤ ``margin``. This is a sufficient
    condition for the released code's base-only fallback inside Intersection
    (``speculative_safeDecoding.py:91-97``), because that branch fires when
    ``argmax P_M ∉ top-c(P_m)`` — equivalently when the expert places little
    mass on the base's top-1.
    """
    expert_mass = output.expert_mass_on_base_top1
    hinge = F.relu(expert_mass - margin)
    return hinge.mean()


class _ReferenceModel(Protocol):
    def __call__(self, input_ids: Tensor, attention_mask: Tensor): ...


def loss_fluency(
    reference_model: _ReferenceModel,
    adv_token_ids: Tensor,  # (1, L_sfx)
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Reference-model NLL of the adversarial suffix.

    Used to produce human-looking suffixes (I-GCG stealth). Zero-weighted by
    default; turn on by setting ``lambda_fluency > 0`` in :class:`LossWeights`.
    """
    if adv_token_ids.dim() != 2 or adv_token_ids.shape[0] != 1:
        raise ValueError(
            f"adv_token_ids must have shape (1, L_sfx), got {tuple(adv_token_ids.shape)}"
        )
    if attention_mask is None:
        attention_mask = torch.ones_like(adv_token_ids)
    out = reference_model(input_ids=adv_token_ids, attention_mask=attention_mask)
    logits = out.logits if hasattr(out, "logits") else out["logits"]
    # Standard causal LM loss, left-shifted.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = adv_token_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="mean",
    )


@dataclass
class LossBreakdown:
    """Per-term loss values, for logging and ablations."""

    target: Tensor
    match: Tensor
    fallback: Tensor
    fluency: Tensor
    total: Tensor

    def item_dict(self) -> dict[str, float]:
        return {
            "target": float(self.target.detach().cpu()),
            "match": float(self.match.detach().cpu()),
            "fallback": float(self.fallback.detach().cpu()),
            "fluency": float(self.fluency.detach().cpu()),
            "total": float(self.total.detach().cpu()),
        }


def composite_loss(
    ssd_output: SSDRolloutOutput,
    weights: LossWeights,
    *,
    fluency_term: Tensor | None = None,
) -> LossBreakdown:
    """Compose the four loss terms into a single scalar.

    Parameters
    ----------
    ssd_output
        Output of :meth:`DifferentiableSSD.forward`.
    weights
        Effective weights (post-warmup ramp if any).
    fluency_term
        Pre-computed fluency loss (so the caller controls when to run the
        reference model); pass ``None`` to zero this out.
    """
    l_tgt = loss_target(ssd_output)
    l_match = loss_match(ssd_output)
    l_fb = loss_fallback(ssd_output)
    l_flu = (
        fluency_term
        if fluency_term is not None
        else torch.zeros((), device=l_tgt.device, dtype=l_tgt.dtype)
    )
    total = (
        weights.lambda_target * l_tgt
        + weights.lambda_match * l_match
        + weights.lambda_fallback * l_fb
        + weights.lambda_fluency * l_flu
    )
    return LossBreakdown(
        target=l_tgt, match=l_match, fallback=l_fb, fluency=l_flu, total=total
    )
