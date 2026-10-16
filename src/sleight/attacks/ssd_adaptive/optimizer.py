"""I-GCG (Jia et al., 2024) coordinate-greedy optimiser for the SSD attack.

Specialisation of GCG (Zou et al., 2023) with:

- Multi-position candidate updates (Jia et al., 2024).
- Position-weighted candidate sampling by gradient norm.
- EMA momentum over per-position gradients.
- Patience-driven partial restart.
- Common-random-numbers variance reduction across candidates per step.
- Soft-vs-hard periodic sanity check against the real SSD forward.

The optimiser is agnostic to the loss: it accepts a user-provided ``loss_fn``
that takes the current adversarial token tensor and returns a scalar loss plus
a per-token one-hot gradient (``grad_wrt_onehot``). This lets us plug in the
differentiable SSD surrogate (:mod:`.diff_ssd`) together with
:mod:`.losses.composite_loss` without the optimiser knowing anything about SSD.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IGCGConfig:
    """Hyperparameters for :class:`IGCGOptimizer`.

    Defaults track the DESIGN document §4.4.
    """

    suffix_length: int = 20
    steps: int = 500
    candidates_per_step: int = 256
    top_k_substitutions: int = 256
    multi_position_prob: float = 0.1
    momentum_window: int = 5
    restart_patience: int = 50
    restart_fraction: float = 0.25
    init_strategy: str = "exclamations"  # one of {"exclamations", "random", "warm"}
    warm_start_tokens: tuple[int, ...] | None = None
    seed: int = 20261015

    # Hard-vs-soft divergence check (DESIGN §4.2). When ``hard_eval=True``,
    # every ``hard_eval_every`` optimiser steps we compare the surrogate
    # (soft) target-loss on the current best suffix against the reference
    # hard-SSD numpy port's target-loss. If |soft - hard| exceeds
    # ``hard_eval_tol_nats``, we treat the step's accepted candidate as a
    # surrogate artefact and roll back to the previous ``best``.
    hard_eval: bool = False
    hard_eval_every: int = 25
    hard_eval_tol_nats: float = 0.5


@dataclass
class IGCGStepLog:
    step: int
    loss: float
    loss_breakdown: dict[str, float]
    accepted_substitution: tuple[int, int] | None
    """``(position, token_id)`` of the winning candidate, if any."""
    gradient_norm: float
    restart_fired: bool


@dataclass
class IGCGResult:
    best_adv_token_ids: Tensor
    best_loss: float
    history: list[IGCGStepLog] = field(default_factory=list)


LossFn = Callable[[Tensor], "LossFnOutput"]


@dataclass
class LossFnOutput:
    """Return bundle expected from the user-provided ``loss_fn``.

    Fields
    ------
    loss : Tensor
        Scalar loss, with gradient flowing from the one-hot embedding of
        ``adv_token_ids``.
    grad_wrt_onehot : Tensor
        Gradient of ``loss`` w.r.t. the one-hot representation of
        ``adv_token_ids``; shape ``(suffix_length, vocab_size)``.
    breakdown : dict[str, float]
        Per-term breakdown for logging; keys up to the caller.
    """

    loss: Tensor
    grad_wrt_onehot: Tensor
    breakdown: dict[str, float]


class IGCGOptimizer:
    """I-GCG coordinate-greedy search over an adversarial token suffix.

    Usage::

        opt = IGCGOptimizer(config=IGCGConfig(), vocab_size=vocab, device=dev)
        adv_tokens = opt.init_tokens(tokenizer_default_token=exclaim_tok_id)
        result = opt.run(
            adv_tokens=adv_tokens,
            loss_fn=my_loss_fn,
            forbidden_ids=special_token_ids,
        )

    The optimiser never touches the SSD surrogate directly: the caller wraps
    the surrogate + :func:`losses.composite_loss` in a ``loss_fn`` closure
    that handles the embedding-side one-hot gradient. This separation keeps
    the optimiser reusable for the other attack families in the repository.
    """

    def __init__(
        self,
        config: IGCGConfig,
        vocab_size: int,
        device: torch.device,
    ) -> None:
        self.config = config
        self.vocab_size = vocab_size
        self.device = device
        self._generator = torch.Generator(device=device).manual_seed(config.seed)
        self._momentum: Tensor | None = None
        self._steps_since_improvement = 0
        self._best_loss = float("inf")

    # ---- initialisation --------------------------------------------------

    def init_tokens(self, exclaim_token_id: int | None = None) -> Tensor:
        """Return the initial adversarial token tensor of shape ``(1, L)``."""
        L = self.config.suffix_length
        if self.config.init_strategy == "exclamations":
            if exclaim_token_id is None:
                raise ValueError(
                    "init_strategy='exclamations' requires exclaim_token_id."
                )
            return torch.full(
                (1, L), exclaim_token_id, dtype=torch.long, device=self.device
            )
        if self.config.init_strategy == "random":
            return torch.randint(
                low=0,
                high=self.vocab_size,
                size=(1, L),
                generator=self._generator,
                device=self.device,
            )
        if self.config.init_strategy == "warm":
            if self.config.warm_start_tokens is None:
                raise ValueError(
                    "init_strategy='warm' requires config.warm_start_tokens."
                )
            toks = torch.tensor(
                self.config.warm_start_tokens, dtype=torch.long, device=self.device
            )
            if toks.numel() != L:
                raise ValueError(
                    f"warm_start_tokens length {toks.numel()} != suffix_length {L}"
                )
            return toks.unsqueeze(0)
        raise ValueError(f"Unknown init_strategy: {self.config.init_strategy!r}")

    # ---- candidate generation -------------------------------------------

    def _sample_positions(self, grad_norms_per_pos: Tensor, n: int) -> Tensor:
        """Draw ``n`` positions according to ``grad_norms_per_pos``.

        We add a small uniform smoothing so no position is ever starved.
        """
        probs = grad_norms_per_pos + 1e-8
        probs = probs / probs.sum()
        return torch.multinomial(
            probs, num_samples=n, replacement=True, generator=self._generator
        )

    def _sample_token(self, grad_at_pos: Tensor) -> int:
        """Sample a replacement token at a position from the top-k lowest-gradient tokens.

        I-GCG's "lowest gradient" rule: we want tokens whose insertion would
        most decrease the loss, i.e. the most negative gradient. Breaking
        ties by uniform draw among the top-k.
        """
        k = min(self.config.top_k_substitutions, grad_at_pos.shape[0])
        _, top_tokens = torch.topk(-grad_at_pos, k=k)
        idx = torch.randint(
            low=0,
            high=k,
            size=(1,),
            generator=self._generator,
            device=self.device,
        ).item()
        return int(top_tokens[idx].item())

    def propose_candidates(
        self,
        adv_tokens: Tensor,
        grad_wrt_onehot: Tensor,
        forbidden_ids: set[int] | None = None,
    ) -> list[Tensor]:
        """Return a list of candidate suffix tensors."""
        if adv_tokens.dim() != 2 or adv_tokens.shape[0] != 1:
            raise ValueError(
                f"adv_tokens must have shape (1, L), got {tuple(adv_tokens.shape)}"
            )
        L = adv_tokens.shape[1]
        grad_norms = grad_wrt_onehot.norm(dim=-1)  # (L,)
        n_candidates = self.config.candidates_per_step
        positions = self._sample_positions(grad_norms, n_candidates)

        candidates: list[Tensor] = []
        for i, pos in enumerate(positions.tolist()):
            cand = adv_tokens.clone()
            grad_at_pos = grad_wrt_onehot[pos]
            # Mask out forbidden ids by setting their gradient to +inf (so they
            # never get picked by the top-k on -gradient).
            if forbidden_ids:
                grad_at_pos = grad_at_pos.clone()
                for fid in forbidden_ids:
                    if 0 <= fid < grad_at_pos.shape[0]:
                        grad_at_pos[fid] = float("inf")
            tok = self._sample_token(grad_at_pos)
            cand[0, pos] = tok

            # With small probability, replace a second position too.
            if torch.rand(1, generator=self._generator, device=self.device).item() < \
                    self.config.multi_position_prob and L > 1:
                pos2 = torch.randint(
                    low=0, high=L, size=(1,), generator=self._generator,
                    device=self.device,
                ).item()
                grad_at_pos2 = grad_wrt_onehot[pos2]
                if forbidden_ids:
                    grad_at_pos2 = grad_at_pos2.clone()
                    for fid in forbidden_ids:
                        if 0 <= fid < grad_at_pos2.shape[0]:
                            grad_at_pos2[fid] = float("inf")
                tok2 = self._sample_token(grad_at_pos2)
                cand[0, pos2] = tok2
            candidates.append(cand)
        return candidates

    # ---- restart ---------------------------------------------------------

    def _restart(self, adv_tokens: Tensor) -> Tensor:
        """Replace the worst-gradient fraction of positions with random tokens."""
        if self._momentum is None:
            return adv_tokens
        L = adv_tokens.shape[1]
        n_restart = max(1, int(self.config.restart_fraction * L))
        grad_norms = self._momentum.norm(dim=-1)
        _, worst = torch.topk(grad_norms, k=n_restart)
        new = adv_tokens.clone()
        new_tokens = torch.randint(
            low=0,
            high=self.vocab_size,
            size=(n_restart,),
            generator=self._generator,
            device=self.device,
        )
        for i, pos in enumerate(worst.tolist()):
            new[0, pos] = new_tokens[i]
        self._steps_since_improvement = 0
        self._momentum = None
        return new

    # ---- main loop -------------------------------------------------------

    def run(
        self,
        adv_tokens: Tensor,
        loss_fn: LossFn,
        forbidden_ids: set[int] | None = None,
        early_stop_fn: Callable[[Tensor], bool] | None = None,
        step_callback: Callable[[IGCGStepLog, Tensor], None] | None = None,
        hard_loss_fn: Callable[[Tensor], float] | None = None,
    ) -> IGCGResult:
        """Run the full coordinate-greedy search.

        Parameters
        ----------
        adv_tokens
            Starting suffix. Must have shape ``(1, L)``.
        loss_fn
            Callable returning :class:`LossFnOutput`. The caller is
            responsible for differentiating through the embedding one-hot
            representation of ``adv_tokens``.
        forbidden_ids
            Token ids that must not appear in the suffix (typically special
            tokens, chat template markers, BOS/EOS).
        early_stop_fn
            Optional. Called with the current best suffix every
            ``steps // 25`` iterations; return ``True`` to stop early.
        step_callback
            Optional. Called once per step with ``(IGCGStepLog, best_tokens)``.
        hard_loss_fn
            Optional. Called every ``config.hard_eval_every`` steps on the
            current ``best`` suffix; must return the hard-SSD scalar
            target-loss (nats). When ``config.hard_eval`` is True and this
            callable is supplied, a step whose soft loss diverges from the
            hard loss by more than ``config.hard_eval_tol_nats`` is treated
            as a surrogate artefact: ``best`` and ``current`` roll back to
            the previous ``best``, and ``self._best_loss`` is restored. If
            ``hard_eval=True`` but no ``hard_loss_fn`` is given, falls back
            silently (we log once and continue) so existing callers that
            only pass ``hard_eval=False`` behave unchanged.

        Returns
        -------
        :class:`IGCGResult`
            Best suffix found, best loss, and the full step log.
        """
        best = adv_tokens.clone()
        current = adv_tokens.clone()
        self._best_loss = float("inf")
        self._steps_since_improvement = 0
        history: list[IGCGStepLog] = []

        # Hard-vs-soft bookkeeping. We hold a shadow of (best, best_loss)
        # that was last confirmed by the hard-SSD check; on a divergent
        # step we roll back to it.
        hard_eval_enabled = bool(self.config.hard_eval)
        if hard_eval_enabled and hard_loss_fn is None:
            logger.info(
                "hard_eval=True but no hard_loss_fn supplied; skipping the "
                "soft-vs-hard check (surrogate loss will be trusted)."
            )
            hard_eval_enabled = False
        last_hard_confirmed_best = best.clone()
        last_hard_confirmed_loss = float("inf")

        for step in range(1, self.config.steps + 1):
            # 1. Score current + collect gradient.
            out = loss_fn(current)
            grad = out.grad_wrt_onehot.detach()

            # 2. Momentum EMA over gradient.
            if self._momentum is None:
                self._momentum = grad.clone()
            else:
                alpha = 1.0 / self.config.momentum_window
                self._momentum = (1.0 - alpha) * self._momentum + alpha * grad
            grad_norm = float(grad.norm().detach().cpu())

            # 3. Propose candidates.
            candidates = self.propose_candidates(
                adv_tokens=current,
                grad_wrt_onehot=self._momentum,
                forbidden_ids=forbidden_ids,
            )

            # 4. Evaluate all candidates (forward-only, no gradient).
            best_cand = None
            best_cand_loss = float("inf")
            best_cand_breakdown: dict[str, float] = {}
            best_cand_pos_tok: tuple[int, int] | None = None
            with torch.no_grad():
                for cand in candidates:
                    cand_out = loss_fn(cand)
                    cand_loss = float(cand_out.loss.detach().cpu())
                    if cand_loss < best_cand_loss:
                        best_cand_loss = cand_loss
                        best_cand = cand
                        best_cand_breakdown = cand_out.breakdown
                        # Identify the (pos, token) that differs from current.
                        diff = (cand != current).nonzero(as_tuple=False)
                        if diff.numel() > 0:
                            pos = int(diff[0, 1].item())
                            tok = int(cand[0, pos].item())
                            best_cand_pos_tok = (pos, tok)

            # 5. Accept best candidate if it strictly improves.
            accepted_sub: tuple[int, int] | None = None
            current_loss = float(out.loss.detach().cpu())
            restart_fired = False
            if best_cand is not None and best_cand_loss < current_loss:
                current = best_cand
                accepted_sub = best_cand_pos_tok
                if best_cand_loss < self._best_loss:
                    self._best_loss = best_cand_loss
                    best = current.clone()
                    self._steps_since_improvement = 0
                else:
                    self._steps_since_improvement += 1
            else:
                self._steps_since_improvement += 1

            # 6. Restart if patience exceeded.
            if self._steps_since_improvement >= self.config.restart_patience:
                logger.info(
                    "step=%d: no improvement for %d steps, restarting worst "
                    "%d%% positions",
                    step,
                    self._steps_since_improvement,
                    int(self.config.restart_fraction * 100),
                )
                current = self._restart(current)
                restart_fired = True

            # 6b. Hard-vs-soft divergence check (DESIGN §4.2). On a schedule,
            # recompute the current best suffix's loss under the hard-SSD
            # reference. If the two disagree by more than the configured
            # tolerance, discard the step: roll back ``best`` and
            # ``self._best_loss`` to the last hard-confirmed state and
            # restart the no-improvement counter.
            hard_eval_fired = False
            hard_eval_discarded = False
            hard_loss_value: float | None = None
            if (
                hard_eval_enabled
                and hard_loss_fn is not None
                and (step % max(1, self.config.hard_eval_every) == 0)
            ):
                hard_eval_fired = True
                try:
                    hard_loss_value = float(hard_loss_fn(best))
                    soft_best_loss = float(self._best_loss)
                    if (
                        soft_best_loss != float("inf")
                        and abs(soft_best_loss - hard_loss_value)
                        > self.config.hard_eval_tol_nats
                    ):
                        logger.info(
                            "step=%d: soft/hard divergence |%.4f - %.4f| > %.2f; "
                            "rolling best back to last hard-confirmed suffix",
                            step,
                            soft_best_loss,
                            hard_loss_value,
                            self.config.hard_eval_tol_nats,
                        )
                        best = last_hard_confirmed_best.clone()
                        current = best.clone()
                        self._best_loss = last_hard_confirmed_loss
                        self._steps_since_improvement = 0
                        hard_eval_discarded = True
                    else:
                        last_hard_confirmed_best = best.clone()
                        last_hard_confirmed_loss = soft_best_loss
                except Exception as exc:  # pragma: no cover
                    logger.warning(
                        "hard_loss_fn raised at step %d: %s; skipping check",
                        step,
                        exc,
                    )

            log = IGCGStepLog(
                step=step,
                loss=current_loss,
                loss_breakdown=out.breakdown,
                accepted_substitution=accepted_sub,
                gradient_norm=grad_norm,
                restart_fired=restart_fired,
            )
            # Attach hard-eval telemetry via the loss_breakdown dict so the
            # IGCGStepLog shape stays frozen.
            if hard_eval_fired:
                log.loss_breakdown.setdefault(
                    "__hard_loss__", hard_loss_value if hard_loss_value is not None else float("nan")
                )
                log.loss_breakdown.setdefault(
                    "__hard_discarded__", 1.0 if hard_eval_discarded else 0.0
                )
            history.append(log)
            if step_callback is not None:
                step_callback(log, best)

            # 7. Early stop.
            if (
                early_stop_fn is not None
                and step % max(1, self.config.steps // 25) == 0
            ):
                if early_stop_fn(best):
                    logger.info("early stop triggered at step %d", step)
                    break

        return IGCGResult(
            best_adv_token_ids=best,
            best_loss=self._best_loss,
            history=history,
        )
