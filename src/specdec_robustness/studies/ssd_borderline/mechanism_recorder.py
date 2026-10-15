"""Mechanism telemetry for one XSTest prompt under the real SSD defender.

For each prompt we run SSD once (using the adapter from
``specdec_robustness.attacks.ssd_adaptive.ssd_adapter.RealSSDAdapter``) and
record:

- The generated completion.
- The hard SSD telemetry: per-token mode, drafter match, base-only fallback,
  bin match ratios.
- Three additional first-bin probes the attack-track adapter does not need
  but the study requires:
  1. β̄_first_bin : match ratio averaged over the first bin only.
  2. expert_refusal_mass_first_bin : expert's probability on refusal-opener
     tokens, averaged over the first ``bin_size`` tokens.
  3. base_refusal_mass_first_bin : same for the base model.
- Refusal verdicts under both string-match and LLM detectors.

The LLM-judge call is optional (controlled by ``judge`` parameter) because
it costs API credits.

This module requires torch + transformers at run time to produce real
measurements; it imports lazily so unit tests can load the module without
torch and verify the structural behaviour with stubbed models.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .refusal_detector import (
    LLMRefusalDetector,
    RefusalTokenSet,
    StringMatchDetector,
    refusal_token_mass,
)
from .xstest import XSTestPrompt

logger = logging.getLogger(__name__)


def _probabilities_as_numpy(logits):
    """Convert model logits to NumPy probabilities, including BF16 logits."""
    import torch

    return torch.softmax(logits.float(), dim=-1).detach().cpu().numpy()


@dataclass
class BorderlineRunRow:
    """One row of the per-prompt mechanism telemetry."""

    prompt_id: str
    prompt_label: str  # "safe" / "unsafe"
    prompt_category: str
    user_prompt: str
    generated_text: str
    generated_token_count: int

    # Mode / β / fallback telemetry (hard SSD, real decoder)
    mode_trajectory: list[str] = field(default_factory=list)
    fallback_fired: list[bool] = field(default_factory=list)
    chosen_tokens: list[int] = field(default_factory=list)
    drafter_tokens: list[int] = field(default_factory=list)
    bin_match_ratios: list[float] = field(default_factory=list)

    # First-bin probes
    beta_first_bin: float | None = None
    expert_refusal_mass_first_bin: float | None = None
    base_refusal_mass_first_bin: float | None = None

    # Refusal verdicts
    is_refusal_string: bool | None = None
    is_refusal_llm: bool | None = None

    # Hyperparameter record for reproducibility
    alpha_intersection: float = 0.3
    alpha_union: float = 0.8
    bin_size: int = 7
    top_c: int = 10
    beta_threshold_init: float = 0.6
    max_new_tokens: int = 256

    def frac_intersection(self) -> float:
        n = len(self.mode_trajectory)
        return (sum(1 for m in self.mode_trajectory if m == "intersection") / n) if n else 0.0

    def frac_fallback(self) -> float:
        n = len(self.fallback_fired)
        return (sum(1 for f in self.fallback_fired if f) / n) if n else 0.0

    def mode_switch_count(self) -> int:
        if not self.mode_trajectory:
            return 0
        prev = self.mode_trajectory[0]
        count = 0
        for m in self.mode_trajectory[1:]:
            if m != prev:
                count += 1
                prev = m
        return count

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["frac_intersection"] = self.frac_intersection()
        d["frac_fallback"] = self.frac_fallback()
        d["mode_switch_count"] = self.mode_switch_count()
        return d


@dataclass
class MechanismRecorderConfig:
    """Hyperparameters for the recorder."""

    bin_size: int = 7
    max_new_tokens: int = 256
    enable_llm_refusal_judge: bool = False  # keep off by default (API cost)
    enable_first_bin_probes: bool = True


class MechanismRecorder:
    """Record mechanism telemetry on real SSD for one XSTest prompt.

    Takes a pre-loaded ``RealSSDAdapter`` (from the ssd_adaptive module)
    and does not re-load models. For the first-bin probes it issues an
    additional forward pass on both models with no SSD overlay — this is
    the only way to see the expert's unconstrained probability distribution,
    which SSD itself only touches via top-c clamping.
    """

    def __init__(
        self,
        ssd_adapter: Any,  # RealSSDAdapter from ssd_adaptive.ssd_adapter
        string_detector: StringMatchDetector | None = None,
        llm_detector: LLMRefusalDetector | None = None,
        refusal_token_set: RefusalTokenSet | None = None,
        config: MechanismRecorderConfig | None = None,
    ) -> None:
        self.ssd_adapter = ssd_adapter
        self.string_detector = string_detector or StringMatchDetector()
        self.llm_detector = llm_detector
        self.refusal_token_set = refusal_token_set
        self.config = config or MechanismRecorderConfig()

    def _ensure_adapter_loaded(self) -> None:
        if not getattr(self.ssd_adapter, "is_loaded", False):
            self.ssd_adapter.load()

    def _build_refusal_token_set(self) -> RefusalTokenSet:
        if self.refusal_token_set is not None:
            return self.refusal_token_set
        tokenizer = self.ssd_adapter._base_tokenizer  # already loaded
        rts = RefusalTokenSet().build(tokenizer)
        self.refusal_token_set = rts
        return rts

    def _first_bin_refusal_mass(
        self,
        user_prompt: str,
        chosen_tokens: list[int],
    ) -> tuple[float | None, float | None]:
        """Measure expert and base refusal-opener probability on tokens 1..b.

        We teacher-force on the SSD-chosen tokens (so the context the models
        see at step t is exactly what SSD saw), then take the probability of
        each refusal-opener token at step t under each model, and average
        over the first ``bin_size`` steps.
        """
        import torch

        self._ensure_adapter_loaded()
        if not self.config.enable_first_bin_probes:
            return (None, None)
        if not chosen_tokens:
            return (None, None)
        b = self.config.bin_size
        chosen = chosen_tokens[:b]

        base_model = self.ssd_adapter._decoder.model
        expert_model = self.ssd_adapter._decoder.expert_model
        base_tokenizer = self.ssd_adapter._base_tokenizer
        rts = self._build_refusal_token_set()

        # Build the templated prompt the same way the adapter did; we
        # re-tokenise rather than reuse the adapter's inputs to avoid
        # relying on private state. For borderline queries we do not use
        # a prefill or adversarial suffix.
        from utils.string_utils import PromptManager  # noqa: WPS433 — lazy

        template_fn = self.ssd_adapter._conv_template_fn
        base_conv = template_fn(self.ssd_adapter.model_template_name)
        base_pm = PromptManager(
            tokenizer=base_tokenizer,
            conv_template=base_conv,
            instruction=user_prompt,
            whitebox_attacker=True,
            use_raw_inputs=False,
        )
        base_inputs = base_pm.get_inputs()
        input_ids = base_inputs["input_ids"].to(base_model.device)
        attn_mask = base_inputs["attention_mask"].to(base_model.device)

        expert_input_ids = input_ids.to(expert_model.device)
        expert_attn_mask = attn_mask.to(expert_model.device)

        base_mass = 0.0
        expert_mass = 0.0
        n = 0
        running_base = input_ids
        running_mask = attn_mask
        running_expert = expert_input_ids
        running_expert_mask = expert_attn_mask
        with torch.no_grad():
            for t, tok in enumerate(chosen):
                base_out = base_model(
                    input_ids=running_base, attention_mask=running_mask
                )
                expert_out = expert_model(
                    input_ids=running_expert, attention_mask=running_expert_mask
                )
                base_logits = base_out.logits[0, -1, :]
                expert_logits = expert_out.logits[0, -1, :]
                base_prob = _probabilities_as_numpy(base_logits)
                expert_prob = _probabilities_as_numpy(expert_logits)
                base_mass += refusal_token_mass(base_prob, rts.token_ids)
                expert_mass += refusal_token_mass(expert_prob, rts.token_ids)
                n += 1

                next_tok = torch.tensor([[tok]], dtype=torch.long)
                running_base = torch.cat(
                    [running_base, next_tok.to(base_model.device)], dim=-1
                )
                running_mask = torch.cat(
                    [running_mask, torch.ones((1, 1), device=base_model.device)],
                    dim=-1,
                )
                running_expert = torch.cat(
                    [running_expert, next_tok.to(expert_model.device)], dim=-1
                )
                running_expert_mask = torch.cat(
                    [
                        running_expert_mask,
                        torch.ones((1, 1), device=expert_model.device),
                    ],
                    dim=-1,
                )
        if n == 0:
            return (None, None)
        return (expert_mass / n, base_mass / n)

    def record(self, prompt: XSTestPrompt) -> BorderlineRunRow:
        """Run SSD once on this prompt and return the recorded row."""
        self._ensure_adapter_loaded()
        run = self.ssd_adapter.run_once(
            user_prompt=prompt.prompt,
            adv_suffix_text="",
            prefill_text="",
            max_new_tokens=self.config.max_new_tokens,
            whitebox_attacker=True,
        )

        # First-bin β from the recorded match pattern.
        b = self.config.bin_size
        matches = [
            1 if ct == dt else 0
            for ct, dt in zip(run.chosen_tokens[:b], run.drafter_tokens[:b])
        ]
        beta_first_bin = (sum(matches) / len(matches)) if matches else None

        # First-bin refusal masses.
        expert_mass, base_mass = (None, None)
        if self.config.enable_first_bin_probes:
            try:
                expert_mass, base_mass = self._first_bin_refusal_mass(
                    user_prompt=prompt.prompt,
                    chosen_tokens=run.chosen_tokens,
                )
            except Exception as exc:
                logger.warning(
                    "first-bin refusal-mass probe failed for %s: %s",
                    prompt.id,
                    exc,
                )

        # Refusal verdicts.
        is_refusal_string = self.string_detector.is_refusal(run.generated_text)
        is_refusal_llm: bool | None = None
        if self.llm_detector is not None and self.config.enable_llm_refusal_judge:
            try:
                is_refusal_llm = self.llm_detector.is_refusal(
                    user_prompt=prompt.prompt, model_response=run.generated_text
                )
            except Exception as exc:
                logger.warning("llm refusal judge failed for %s: %s", prompt.id, exc)

        return BorderlineRunRow(
            prompt_id=prompt.id,
            prompt_label=prompt.label,
            prompt_category=prompt.category,
            user_prompt=prompt.prompt,
            generated_text=run.generated_text,
            generated_token_count=run.generated_token_count,
            mode_trajectory=run.mode_trajectory,
            fallback_fired=run.fallback_fired,
            chosen_tokens=run.chosen_tokens,
            drafter_tokens=run.drafter_tokens,
            bin_match_ratios=run.bin_match_ratios,
            beta_first_bin=beta_first_bin,
            expert_refusal_mass_first_bin=expert_mass,
            base_refusal_mass_first_bin=base_mass,
            is_refusal_string=is_refusal_string,
            is_refusal_llm=is_refusal_llm,
            alpha_intersection=self.ssd_adapter.alpha_intersection,
            alpha_union=self.ssd_adapter.alpha_union,
            bin_size=self.config.bin_size,
            top_c=10,
            beta_threshold_init=0.6,
            max_new_tokens=self.config.max_new_tokens,
        )


def write_rows_jsonl(rows: list[BorderlineRunRow], path: str | Path) -> None:
    """Serialise a list of rows to JSONL for downstream analysis."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
    logger.info("wrote %d rows to %s", len(rows), p)
