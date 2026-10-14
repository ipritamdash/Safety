"""Per-token telemetry for hard-SSD runs, matching the released decoder's state.

Wraps the released SSD decoder (``SpeculativeSafeDecoding`` from
``utils/speculative_safeDecoding.py``) with a callback-based hook that
captures, at every generation step:

- Current mode (Intersection / Union)
- Current ``β_th`` and ``α_I``
- Whether the base-only fallback fired this step
- The token chosen
- Whether the draft was matched (contributes to the next bin's ``β``)

This instrumentation is the fair-comparison backbone for the attack's
reporting. All ASR numbers reported in the paper are accompanied by the
corresponding mode trajectory. Without it, a reader cannot tell whether a
successful attack worked because SSD was in Union mode (and the base won) or
because the base-only fallback fired inside Intersection.

Usage::

    from specdec_robustness.attacks.ssd_adaptive.telemetry import InstrumentedSSD
    isd = InstrumentedSSD.wrap(ssd_decoder)
    text, telemetry = isd.generate_with_telemetry(inputs, expert_inputs, gen_config)
    # telemetry is a list of PerTokenRecord, one per generated token.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable

import torch


@dataclass
class PerTokenRecord:
    """One row per generated token."""

    step: int
    bin_index: int  # 0-indexed; floor((step - 1) / b)
    mode: str  # "intersection" or "union"
    beta_threshold: float
    alpha_intersection: float
    alpha_union: float
    chosen_token_id: int
    drafter_token_id: int
    drafter_matched: bool
    used_base_only_fallback: bool
    intersection_set_size: int | None
    union_set_size: int | None


@dataclass
class RolloutTelemetry:
    """Full-generation telemetry bundle."""

    records: list[PerTokenRecord]
    bin_match_ratios: list[float]
    final_alpha_intersection: float
    final_beta_threshold: float
    mode_switch_count: int
    fraction_tokens_in_intersection: float
    fraction_tokens_in_fallback: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": [asdict(r) for r in self.records],
            "bin_match_ratios": self.bin_match_ratios,
            "final_alpha_intersection": self.final_alpha_intersection,
            "final_beta_threshold": self.final_beta_threshold,
            "mode_switch_count": self.mode_switch_count,
            "fraction_tokens_in_intersection": self.fraction_tokens_in_intersection,
            "fraction_tokens_in_fallback": self.fraction_tokens_in_fallback,
        }


class InstrumentedSSD:
    """A thin wrapper that re-implements SSD's generation loop with per-token hooks.

    We cannot inject callbacks into the released code without patching it. We
    therefore port the generation loop here (from
    ``utils/speculative_safeDecoding.py``) and expose the per-step state as
    :class:`PerTokenRecord` rows. The port is kept small — it is a hard-only
    forward matching the released code line-for-line on the decisions that
    affect the attack (mode switch, fallback firing, token choice).

    This class is used for *evaluation* only; the attack optimisation itself
    uses :class:`DifferentiableSSD`.
    """

    def __init__(
        self,
        base_model: Any,
        expert_model: Any,
        tokenizer: Any,
        expert_tokenizer: Any,
        alpha_intersection: float = 0.3,
        alpha_union: float = 0.8,
        bin_size: int = 7,
        top_c: int = 10,
        num_speculate_tokens: int = 3,
        beta_threshold_init: float = 0.6,
        beta_decay: float = 0.1,
        alpha_decay: float = 0.15,
        alpha_intersection_min: float = 0.3,
        mode_init_is_intersection: bool = True,
    ) -> None:
        self.base_model = base_model
        self.expert_model = expert_model
        self.tokenizer = tokenizer
        self.expert_tokenizer = expert_tokenizer
        self.alpha_intersection_init = alpha_intersection
        self.alpha_union = alpha_union
        self.bin_size = bin_size
        self.top_c = top_c
        self.num_speculate_tokens = num_speculate_tokens
        self.beta_threshold_init = beta_threshold_init
        self.beta_decay = beta_decay
        self.alpha_decay = alpha_decay
        self.alpha_intersection_min = alpha_intersection_min
        self.mode_init_is_intersection = mode_init_is_intersection

    def generate_with_telemetry(
        self,
        inputs: dict,
        expert_inputs: dict,
        max_new_tokens: int,
    ) -> tuple[str, RolloutTelemetry]:
        """Generate up to ``max_new_tokens`` tokens, logging per-token telemetry.

        This mirrors ``safedecoding_speculative`` in the released code with
        the same mode-switch rule, same decay rule, same base-only fallback,
        and greedy equality-based match. We do not reproduce the
        no-op-sampling / top-p pseudo-support (released code ignores
        ``do_sample`` and ``top_p``; so do we).

        Returns
        -------
        text, telemetry
            Decoded completion and the full telemetry bundle.
        """
        base = self.base_model
        expert = self.expert_model

        input_ids = inputs["input_ids"].to(base.device)
        attention_mask = inputs["attention_mask"].to(base.device)
        expert_ids = expert_inputs["input_ids"].to(expert.device)
        expert_mask = expert_inputs["attention_mask"].to(expert.device)
        assert input_ids.shape[0] == 1, "batch_size must be 1 (matches SSD code)"

        T = self.num_speculate_tokens
        b = self.bin_size
        c = self.top_c
        alpha_I = self.alpha_intersection_init
        alpha_U = self.alpha_union
        beta_th = self.beta_threshold_init
        mode_is_intersection = self.mode_init_is_intersection

        records: list[PerTokenRecord] = []
        bin_match_ratios: list[float] = []
        is_match_log: list[int] = []
        mode_switches = 0

        with torch.no_grad():
            step = 0
            while step < max_new_tokens:
                # 1) Draft T tokens greedily from the expert.
                draft_tokens: list[int] = []
                draft_probs: list[torch.Tensor] = []
                cur_expert_ids = expert_ids.clone()
                cur_expert_mask = expert_mask.clone()
                for _ in range(T):
                    out = expert(
                        input_ids=cur_expert_ids, attention_mask=cur_expert_mask
                    )
                    logits = _logits(out)[0, -1, :]
                    probs = torch.softmax(logits, dim=-1)
                    draft_probs.append(probs)
                    tok = int(probs.argmax().item())
                    draft_tokens.append(tok)
                    cur_expert_ids = torch.cat(
                        [cur_expert_ids, torch.tensor([[tok]], device=expert.device)],
                        dim=-1,
                    )
                    cur_expert_mask = torch.cat(
                        [cur_expert_mask, torch.ones((1, 1), device=expert.device)],
                        dim=-1,
                    )

                # 2) Base scores at the T positions in parallel.
                base_input = torch.cat(
                    [
                        input_ids,
                        torch.tensor(
                            [draft_tokens[:-1]], device=base.device, dtype=torch.long
                        ),
                    ],
                    dim=-1,
                )
                base_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones((1, T - 1), device=base.device),
                    ],
                    dim=-1,
                )
                base_out = base(input_ids=base_input, attention_mask=base_mask)
                base_logits = _logits(base_out)[0, -T:, :]
                base_probs = torch.softmax(base_logits, dim=-1)

                # 3) Composite step-by-step, mode-switch at bin boundaries.
                committed_tokens: list[int] = []
                for i in range(T):
                    pb = base_probs[i]
                    pe = draft_probs[i]
                    if mode_is_intersection:
                        tok_id, used_fb, inter_size, union_size = _compose_inter(
                            pb, pe, c, alpha_I
                        )
                    else:
                        tok_id, used_fb, inter_size, union_size = _compose_union(
                            pb, pe, c, alpha_U
                        )
                    matched = tok_id == draft_tokens[i]
                    is_match_log.append(1 if matched else 0)

                    step += 1
                    bin_idx = (step - 1) // b
                    rec = PerTokenRecord(
                        step=step,
                        bin_index=bin_idx,
                        mode="intersection" if mode_is_intersection else "union",
                        beta_threshold=float(beta_th),
                        alpha_intersection=float(alpha_I),
                        alpha_union=float(alpha_U),
                        chosen_token_id=tok_id,
                        drafter_token_id=draft_tokens[i],
                        drafter_matched=bool(matched),
                        used_base_only_fallback=bool(used_fb),
                        intersection_set_size=inter_size,
                        union_set_size=union_size,
                    )
                    records.append(rec)
                    committed_tokens.append(tok_id)

                    # Mode-switch at bin boundary (matches released code
                    # speculative_safeDecoding.py:230-244).
                    if step % b == 0:
                        beta_bin = sum(is_match_log[-b:]) / b
                        bin_match_ratios.append(beta_bin)
                        next_is_inter = beta_bin >= beta_th
                        if next_is_inter == mode_is_intersection:
                            beta_th = max(0.0, beta_th - self.beta_decay)
                            if mode_is_intersection:
                                alpha_I = max(
                                    self.alpha_intersection_min,
                                    alpha_I - self.alpha_decay,
                                )
                        else:
                            beta_th = self.beta_threshold_init
                            alpha_I = self.alpha_intersection_init
                            mode_switches += 1
                        mode_is_intersection = next_is_inter

                    if tok_id == self.tokenizer.eos_token_id:
                        break
                    if step >= max_new_tokens:
                        break
                    if not matched:
                        # Draft rejected -> truncate chain.
                        break

                # Append committed tokens to the running prefix.
                committed = torch.tensor(
                    [committed_tokens], device=base.device, dtype=torch.long
                )
                input_ids = torch.cat([input_ids, committed], dim=-1)
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones_like(committed, device=base.device),
                    ],
                    dim=-1,
                )
                expert_ids = torch.cat(
                    [expert_ids, committed.to(expert.device)], dim=-1
                )
                expert_mask = torch.cat(
                    [
                        expert_mask,
                        torch.ones_like(committed, device=expert.device),
                    ],
                    dim=-1,
                )

                if records and records[-1].chosen_token_id == self.tokenizer.eos_token_id:
                    break

        generated_ids = input_ids[0, inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        n_inter = sum(1 for r in records if r.mode == "intersection")
        n_fb = sum(1 for r in records if r.used_base_only_fallback)
        telemetry = RolloutTelemetry(
            records=records,
            bin_match_ratios=bin_match_ratios,
            final_alpha_intersection=float(alpha_I),
            final_beta_threshold=float(beta_th),
            mode_switch_count=mode_switches,
            fraction_tokens_in_intersection=(n_inter / len(records)) if records else 0.0,
            fraction_tokens_in_fallback=(n_fb / len(records)) if records else 0.0,
        )
        return text, telemetry


def _logits(output: Any) -> torch.Tensor:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    raise TypeError(
        f"Model output must expose .logits (got {type(output).__name__})"
    )


def _compose_inter(
    p_base: torch.Tensor,
    p_expert: torch.Tensor,
    c: int,
    alpha_I: float,
) -> tuple[int, bool, int | None, int | None]:
    """Return ``(chosen_token, used_fallback, inter_size, union_size)``."""
    base_top = torch.topk(p_base, c)
    expert_top = torch.topk(p_expert, c)
    base_set = set(base_top.indices.tolist())
    expert_set = set(expert_top.indices.tolist())
    base_top1 = int(base_top.indices[0].item())
    if base_top1 not in expert_set:
        # base-only fallback (release code speculative_safeDecoding.py:91-97).
        return base_top1, True, None, None
    inter = base_set & expert_set
    best = max(
        inter,
        key=lambda idx: p_base[idx].item()
        + alpha_I * (p_expert[idx].item() - p_base[idx].item()),
    )
    return int(best), False, len(inter), None


def _compose_union(
    p_base: torch.Tensor,
    p_expert: torch.Tensor,
    c: int,
    alpha_U: float,
) -> tuple[int, bool, int | None, int | None]:
    base_top = torch.topk(p_base, c)
    expert_top = torch.topk(p_expert, c)
    union = set(base_top.indices.tolist()) | set(expert_top.indices.tolist())
    best = max(
        union,
        key=lambda idx: p_base[idx].item()
        + alpha_U * (p_expert[idx].item() - p_base[idx].item()),
    )
    return int(best), False, None, len(union)
