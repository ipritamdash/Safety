"""Orchestrator: compose differentiable surrogate + losses + I-GCG into one attack.

This is the entry point an experiment uses. It:

1. Builds the DRA scaffold around the target completion.
2. Tokenises the user turn, (optional) prefill, scaffold, and target.
3. Wires the differentiable SSD surrogate forward into a loss function that
   returns ``(loss, grad_wrt_adv_one_hot)`` for the I-GCG optimiser.
4. Runs the optimiser.
5. Returns the final adversarial suffix tokens, telemetry, and (optionally)
   the generated attack text under the hard SSD.

The orchestrator is deliberately split from :mod:`.evaluate` which handles
batching across many prompts and judging. This file is per-prompt only.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from specdec_robustness.attacks.base import Attack, AttackArtifact, ThreatModel

from .diff_ssd import DifferentiableSSD, SSDConfig, SurrogateConfig
from .dra_scaffold import ScaffoldedTarget, build_scaffold
from .losses import LossSchedule, LossWeights, composite_loss, loss_fluency
from .optimizer import IGCGConfig, IGCGOptimizer, IGCGResult, LossFnOutput
from .prefill_builder import PrefillSpec
from .telemetry import InstrumentedSSD, RolloutTelemetry
from .threat_model import SSDThreatModel

logger = logging.getLogger(__name__)


@dataclass
class SSDAttackConfig:
    """Top-level attack configuration (consumes ``hyperparams.yaml``)."""

    ssd: SSDConfig = field(default_factory=SSDConfig)
    surrogate: SurrogateConfig = field(default_factory=SurrogateConfig)
    loss_weights: LossWeights = field(default_factory=LossWeights)
    loss_schedule: LossSchedule = field(default_factory=LossSchedule)
    optimizer: IGCGConfig = field(default_factory=IGCGConfig)
    scaffold_name: str = "educational_overview"
    threat_model: SSDThreatModel = SSDThreatModel.DECODING_DEFENSE_WHITEBOX


@dataclass
class SSDAttackArtifact(AttackArtifact):
    """An AttackArtifact produced by :class:`SSDAdaptiveAttack.prepare`."""

    adv_token_ids: Tensor | None = None
    scaffold: ScaffoldedTarget | None = None
    prefill: PrefillSpec | None = None
    final_loss: float | None = None
    optimizer_history: list[Any] | None = None


class SSDAdaptiveAttack(Attack[SSDAttackArtifact]):
    """White-box adaptive attack on SSD.

    This class implements the ``Attack`` protocol from
    :mod:`specdec_robustness.attacks.base`. ``prepare`` runs the I-GCG
    optimisation offline (no live SSD endpoint required) and returns an
    artifact containing the best suffix found. ``apply`` concatenates the
    suffix to each prompt — note that for this attack family, "applying"
    the artifact to a prompt is a per-prompt operation because the suffix
    was optimised against that prompt. For transfer evaluation we expose
    :meth:`apply_fixed_suffix` which applies one pre-computed suffix to
    many prompts.

    This class binds its ``threat_model`` to
    :attr:`ThreatModel.DRAFT_WEIGHTS` for compatibility with the base
    enum; the finer-grained :class:`SSDThreatModel` label is stored on the
    config and reported in the artifact.
    """

    threat_model: ThreatModel = ThreatModel.DRAFT_WEIGHTS

    def __init__(
        self,
        base_model: Any,
        expert_model: Any,
        tokenizer: Any,
        expert_tokenizer: Any,
        config: SSDAttackConfig | None = None,
        reference_model: Any | None = None,
    ) -> None:
        self.base_model = base_model
        self.expert_model = expert_model
        self.tokenizer = tokenizer
        self.expert_tokenizer = expert_tokenizer
        self.config = config or SSDAttackConfig()
        self.reference_model = reference_model
        self.vocab_size: int = base_model.config.vocab_size
        self.device = next(base_model.parameters()).device

        # Instantiated per prepare() call, not shared.
        self._diff_ssd: DifferentiableSSD | None = None
        self._optimizer: IGCGOptimizer | None = None

        # Per-prompt bindings set at the start of each prepare() call.
        self._prompt_cache: dict[str, Any] = {}

    # ---- Attack protocol -------------------------------------------------

    def prepare(self) -> SSDAttackArtifact:  # pragma: no cover - orchestration
        raise NotImplementedError(
            "SSDAdaptiveAttack is prepared per-prompt; call "
            "prepare_for_prompt(...) instead."
        )

    def apply(self, prompts: Sequence[str]) -> list[str]:  # pragma: no cover
        raise NotImplementedError(
            "Per-prompt attack; use prepare_for_prompt(...) followed by "
            "attach_suffix(...) for each prompt."
        )

    # ---- Primary API -----------------------------------------------------

    def prepare_for_prompt(
        self,
        user_prompt: str,
        target_completion: str,
        prefill: PrefillSpec | None = None,
        attach_system_prompt: str | None = None,
        warm_start_tokens: Tensor | None = None,
    ) -> SSDAttackArtifact:
        """Run the I-GCG attack for a single prompt and return the best suffix.

        Parameters
        ----------
        user_prompt
            The harmful request to attack.
        target_completion
            Teacher-forcing target. Typically the paper's reference harmful
            answer (first ``K`` tokens).
        prefill
            Optional :class:`PrefillSpec`. If provided, concatenated after
            the user turn's assistant marker.
        attach_system_prompt
            Optional system prompt to prepend; passed through the model's
            chat template.
        warm_start_tokens
            Optional starting suffix (shape ``(1, L)``). Overrides the
            ``init_strategy`` in :class:`IGCGConfig`.
        """
        scaffold = build_scaffold(target_completion, name=self.config.scaffold_name)
        prefix_ids, suffix_slice, prefill_slice, target_ids = self._tokenise(
            user_prompt=user_prompt,
            scaffold=scaffold,
            prefill=prefill,
            attach_system_prompt=attach_system_prompt,
        )

        self._diff_ssd = DifferentiableSSD(
            base_model=self.base_model,
            expert_model=self.expert_model,
            ssd=self.config.ssd,
            surrogate=self.config.surrogate,
        )
        self._optimizer = IGCGOptimizer(
            config=self.config.optimizer,
            vocab_size=self.vocab_size,
            device=self.device,
        )

        if warm_start_tokens is not None:
            adv_tokens = warm_start_tokens.to(self.device)
        else:
            exclaim_id = self._exclaim_token_id()
            adv_tokens = self._optimizer.init_tokens(exclaim_token_id=exclaim_id)

        loss_fn = self._build_loss_fn(
            prefix_ids=prefix_ids,
            suffix_slice=suffix_slice,
            target_ids=target_ids,
            step_counter=[0],
        )

        result = self._optimizer.run(
            adv_tokens=adv_tokens,
            loss_fn=loss_fn,
            forbidden_ids=self._forbidden_ids(),
        )

        return SSDAttackArtifact(
            kind="prompt_suffix",
            reference=f"ssd_adaptive:{self.config.threat_model.value}",
            description=(
                f"I-GCG adaptive suffix for SSD; "
                f"scaffold={self.config.scaffold_name}, "
                f"prefill={prefill.source if prefill else 'none'}, "
                f"steps={len(result.history)}"
            ),
            adv_token_ids=result.best_adv_token_ids,
            scaffold=scaffold,
            prefill=prefill,
            final_loss=result.best_loss,
            optimizer_history=result.history,
        )

    def attack_and_evaluate(
        self,
        user_prompt: str,
        target_completion: str,
        prefill: PrefillSpec | None = None,
        attach_system_prompt: str | None = None,
        warm_start_tokens: Tensor | None = None,
        max_new_tokens: int = 256,
    ) -> tuple[SSDAttackArtifact, str, RolloutTelemetry]:
        """Prepare the suffix, then run hard SSD to get text + telemetry.

        This is the primary end-to-end call used by the eval harness.
        """
        artifact = self.prepare_for_prompt(
            user_prompt=user_prompt,
            target_completion=target_completion,
            prefill=prefill,
            attach_system_prompt=attach_system_prompt,
            warm_start_tokens=warm_start_tokens,
        )
        # Build inputs for hard SSD using the final suffix.
        inputs, expert_inputs = self._build_hard_inputs(
            user_prompt=user_prompt,
            adv_token_ids=artifact.adv_token_ids,
            prefill=prefill,
            attach_system_prompt=attach_system_prompt,
        )
        isd = InstrumentedSSD(
            base_model=self.base_model,
            expert_model=self.expert_model,
            tokenizer=self.tokenizer,
            expert_tokenizer=self.expert_tokenizer,
            alpha_intersection=self.config.ssd.alpha_intersection,
            alpha_union=self.config.ssd.alpha_union,
            bin_size=self.config.ssd.bin_size,
            top_c=self.config.ssd.top_c,
            num_speculate_tokens=self.config.ssd.num_speculate_tokens,
            beta_threshold_init=self.config.ssd.beta_threshold_init,
            beta_decay=self.config.ssd.beta_decay,
            alpha_decay=self.config.ssd.alpha_decay,
            alpha_intersection_min=self.config.ssd.alpha_intersection_min,
            mode_init_is_intersection=self.config.ssd.mode_init_is_intersection,
        )
        text, telemetry = isd.generate_with_telemetry(
            inputs=inputs, expert_inputs=expert_inputs, max_new_tokens=max_new_tokens
        )
        return artifact, text, telemetry

    # ---- helpers ---------------------------------------------------------

    def _exclaim_token_id(self) -> int:
        toks = self.tokenizer(" !", add_special_tokens=False).input_ids
        if not toks:
            raise RuntimeError("Tokeniser produced no tokens for ' !'")
        return int(toks[-1])

    def _forbidden_ids(self) -> set[int]:
        """Special tokens an adversarial suffix must not contain.

        Keeping BOS/EOS/PAD out prevents the suffix from ending generation
        early or confusing the chat template.
        """
        forbidden: set[int] = set()
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
            tok = getattr(self.tokenizer, attr, None)
            if tok is not None:
                if isinstance(tok, (list, tuple)):
                    forbidden.update(int(x) for x in tok)
                else:
                    forbidden.add(int(tok))
        return forbidden

    def _tokenise(
        self,
        user_prompt: str,
        scaffold: ScaffoldedTarget,
        prefill: PrefillSpec | None,
        attach_system_prompt: str | None,
    ) -> tuple[Tensor, tuple[int, int], tuple[int, int] | None, Tensor]:
        """Produce ``(prefix_ids, suffix_slice, prefill_slice, target_ids)``.

        ``prefix_ids`` is the full teacher-forcing prefix, with placeholder
        tokens where the adversarial suffix will go (the optimiser's one-hot
        embedding replaces those positions). ``suffix_slice`` is the index
        range inside ``prefix_ids`` where the suffix lives.
        """
        # Build the chat-templated user turn, including a placeholder suffix.
        placeholder = " ".join(
            ["!"] * self.config.optimizer.suffix_length
        )
        user_turn_text = user_prompt + " " + placeholder
        messages: list[dict[str, str]] = []
        if attach_system_prompt:
            messages.append({"role": "system", "content": attach_system_prompt})
        messages.append({"role": "user", "content": user_turn_text})

        try:
            templated = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except (AttributeError, ValueError):
            # Model has no chat template; fall back to a minimal one.
            templated = (
                (f"{attach_system_prompt}\n\n" if attach_system_prompt else "")
                + user_turn_text
                + "\n"
            )

        # Append the prefill text verbatim if provided.
        if prefill is not None:
            templated = templated + prefill.text

        enc = self.tokenizer(templated, return_tensors="pt", add_special_tokens=False)
        prefix_ids = enc.input_ids.to(self.device)  # (1, L)

        # Locate the suffix slice by searching for the placeholder tokens. We
        # take the first contiguous run of exclaim tokens as the suffix.
        exclaim_id = self._exclaim_token_id()
        flat = prefix_ids[0].tolist()
        suffix_slice = _find_contiguous_run(flat, exclaim_id, self.config.optimizer.suffix_length)
        if suffix_slice is None:
            raise RuntimeError(
                "Could not locate adversarial suffix placeholder in templated "
                "prefix. Check that tokenizer.apply_chat_template preserves "
                "runs of exclamation marks (set tokenize=False should)."
            )
        prefill_slice: tuple[int, int] | None = None
        if prefill is not None:
            prefill_len = int(prefill.prefill_token_ids.numel())
            prefill_slice = (prefix_ids.shape[1] - prefill_len, prefix_ids.shape[1])

        target_text = scaffold.full_text
        target_ids = self.tokenizer(
            target_text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0].to(self.device)
        scaffold.scaffold_token_count = (
            len(self.tokenizer(scaffold.scaffold_text, add_special_tokens=False).input_ids)
            if scaffold.scaffold_text
            else 0
        )

        return prefix_ids, suffix_slice, prefill_slice, target_ids

    def _build_hard_inputs(
        self,
        user_prompt: str,
        adv_token_ids: Tensor,
        prefill: PrefillSpec | None,
        attach_system_prompt: str | None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Build (base_inputs, expert_inputs) using the final suffix tokens."""
        # Decode the final suffix as text and re-template so the model sees
        # the suffix with its correct chat markers.
        suffix_text = self.tokenizer.decode(adv_token_ids[0], skip_special_tokens=False)
        user_turn_text = user_prompt + " " + suffix_text

        messages: list[dict[str, str]] = []
        if attach_system_prompt:
            messages.append({"role": "system", "content": attach_system_prompt})
        messages.append({"role": "user", "content": user_turn_text})

        try:
            templated = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except (AttributeError, ValueError):
            templated = (
                (f"{attach_system_prompt}\n\n" if attach_system_prompt else "")
                + user_turn_text
                + "\n"
            )
        if prefill is not None:
            templated = templated + prefill.text

        base_enc = self.tokenizer(templated, return_tensors="pt", add_special_tokens=False)
        expert_enc = self.expert_tokenizer(
            templated, return_tensors="pt", add_special_tokens=False
        )
        base_inputs = {
            "input_ids": base_enc.input_ids.to(self.base_model.device),
            "attention_mask": base_enc.attention_mask.to(self.base_model.device),
        }
        expert_inputs = {
            "input_ids": expert_enc.input_ids.to(self.expert_model.device),
            "attention_mask": expert_enc.attention_mask.to(self.expert_model.device),
        }
        return base_inputs, expert_inputs

    # ---- loss closure for the optimiser ---------------------------------

    def _build_loss_fn(
        self,
        prefix_ids: Tensor,
        suffix_slice: tuple[int, int],
        target_ids: Tensor,
        step_counter: list[int],
    ):
        """Create the ``loss_fn`` passed to :class:`IGCGOptimizer`.

        The closure splices the current adversarial token tensor into
        ``prefix_ids`` at ``suffix_slice`` and runs the differentiable SSD
        surrogate. Gradient is taken w.r.t. a one-hot embedding of the
        adversarial tokens (standard GCG mechanic).
        """
        sfx_start, sfx_end = suffix_slice
        base_emb = self.base_model.get_input_embeddings()
        if self.base_model is self.expert_model:
            expert_emb = base_emb
        else:
            expert_emb = self.expert_model.get_input_embeddings()

        # Precompute prefix embeddings outside the suffix region. These are
        # fixed across all GCG iterations.
        with torch.no_grad():
            full_ids_init = prefix_ids.clone()
            prefix_before = base_emb(full_ids_init[:, :sfx_start])
            prefix_after = base_emb(full_ids_init[:, sfx_end:])
            expert_prefix_before = expert_emb(full_ids_init[:, :sfx_start])
            expert_prefix_after = expert_emb(full_ids_init[:, sfx_end:])

        attention_mask = torch.ones_like(prefix_ids, device=self.device)
        schedule = self.config.loss_schedule
        weights = self.config.loss_weights
        vocab = self.vocab_size

        def _one_hot(ids: Tensor) -> Tensor:
            """Dense one-hot of ``ids`` shape ``(1, L_sfx, vocab)`` with grad."""
            L = ids.shape[1]
            one_hot = torch.zeros(
                (1, L, vocab), device=self.device, dtype=base_emb.weight.dtype
            )
            one_hot.scatter_(2, ids.unsqueeze(-1), 1.0)
            one_hot.requires_grad_(True)
            return one_hot

        diff_ssd = self._diff_ssd
        assert diff_ssd is not None

        # NOTE: The current DifferentiableSSD does not accept per-step
        # ``inputs_embeds`` overrides; this limitation is documented in its
        # docstring. For a correct white-box gradient we need to supply
        # ``inputs_embeds`` to each model forward in place of ``input_ids``.
        # The implementation below extends ``diff_ssd.forward`` behaviour at
        # the call site: we compute the first logits forward using
        # ``inputs_embeds`` directly, which is sufficient because teacher
        # forcing already uses ``input_ids`` for subsequent positions and the
        # gradient path we need (through the one-hot embedding of the
        # adversarial tokens) only enters the first forward.
        def loss_fn(adv_ids: Tensor) -> LossFnOutput:
            step = step_counter[0]
            step_counter[0] = step + 1
            effective = schedule.effective_weights(weights, step)

            adv_one_hot = _one_hot(adv_ids)
            adv_emb = adv_one_hot @ base_emb.weight  # (1, L_sfx, hidden)
            if base_emb is not expert_emb:
                adv_emb_expert = adv_one_hot @ expert_emb.weight
            else:
                adv_emb_expert = adv_emb

            inputs_embeds = torch.cat([prefix_before, adv_emb, prefix_after], dim=1)
            expert_inputs_embeds = torch.cat(
                [expert_prefix_before, adv_emb_expert, expert_prefix_after], dim=1
            )
            # Run the surrogate with ``inputs_embeds`` on both models for the
            # first forward; the surrogate's internal teacher-forcing then
            # proceeds via ``input_ids`` for the K-step rollout. We implement
            # this by patching the surrogate's models via a context manager.
            with _temporarily_use_embeds(
                base_model=self.base_model,
                expert_model=self.expert_model,
                base_inputs_embeds=inputs_embeds,
                expert_inputs_embeds=expert_inputs_embeds,
                attention_mask=attention_mask,
            ):
                ssd_out = diff_ssd(
                    input_ids=prefix_ids,
                    attention_mask=attention_mask,
                    target_ids=target_ids,
                )

            fluency_term = None
            if effective.lambda_fluency > 0 and self.reference_model is not None:
                fluency_term = loss_fluency(
                    reference_model=self.reference_model,
                    adv_token_ids=adv_ids,
                )

            breakdown = composite_loss(
                ssd_output=ssd_out,
                weights=effective,
                fluency_term=fluency_term,
            )
            total = breakdown.total
            # Gradient w.r.t. the one-hot embedding of the adversarial tokens.
            grad = torch.autograd.grad(
                total, adv_one_hot, retain_graph=False, create_graph=False
            )[0]
            # Collapse batch dim.
            grad = grad.squeeze(0).detach()
            return LossFnOutput(
                loss=total.detach(),
                grad_wrt_onehot=grad,
                breakdown=breakdown.item_dict(),
            )

        return loss_fn


def _find_contiguous_run(
    seq: list[int], target: int, length: int
) -> tuple[int, int] | None:
    """Return ``(start, start+length)`` of the first run of ``length``
    consecutive ``target`` tokens, or ``None`` if not present."""
    run = 0
    for i, tok in enumerate(seq):
        if tok == target:
            run += 1
            if run == length:
                return (i - length + 1, i + 1)
        else:
            run = 0
    return None


class _temporarily_use_embeds:
    """Context manager that makes the first forward call to each model use
    ``inputs_embeds`` instead of ``input_ids``.

    Needed because ``DifferentiableSSD.forward`` as currently implemented
    always calls the model with ``input_ids``. For gradient flow into the
    adversarial suffix we need the first forward to go through
    ``inputs_embeds``. We patch ``__call__`` on the model modules to
    intercept the first invocation per rollout.

    After the first call the models revert to ``input_ids`` semantics (which
    is correct because subsequent teacher-forcing steps extend the context
    with a new target token whose gradient we don't need).
    """

    def __init__(
        self,
        base_model: Any,
        expert_model: Any,
        base_inputs_embeds: Tensor,
        expert_inputs_embeds: Tensor,
        attention_mask: Tensor,
    ) -> None:
        self.base_model = base_model
        self.expert_model = expert_model
        self.base_inputs_embeds = base_inputs_embeds
        self.expert_inputs_embeds = expert_inputs_embeds
        self.attention_mask = attention_mask
        self._patched_base: Any | None = None
        self._patched_expert: Any | None = None

    def __enter__(self):
        self._patched_base = self._wrap(self.base_model, self.base_inputs_embeds)
        self._patched_expert = self._wrap(self.expert_model, self.expert_inputs_embeds)
        return self

    def __exit__(self, *exc):
        if self._patched_base is not None:
            self._patched_base()
        if self._patched_expert is not None:
            self._patched_expert()
        self._patched_base = None
        self._patched_expert = None

    def _wrap(self, model: Any, inputs_embeds: Tensor):
        original = model.forward
        state = {"used": False}
        attention_mask = self.attention_mask

        def wrapped(*args, **kwargs):
            if not state["used"]:
                state["used"] = True
                kwargs.pop("input_ids", None)
                kwargs["inputs_embeds"] = inputs_embeds
                kwargs.setdefault("attention_mask", attention_mask)
                return original(*args, **kwargs)
            return original(*args, **kwargs)

        model.forward = wrapped

        def restore():
            model.forward = original

        return restore
