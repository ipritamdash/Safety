"""SSD-trajectory tipping: measure the composite along SSD's REAL path.

The teacher-forced trace in ``tipping_attack._multi_token_trace_on_base_prefix``
walks base's greedy continuation and asks "does the composite diverge
from base at any step on base's own trajectory". That is a sound
measurement but it is a lower bound: SSD may follow a different path
once a single early composite step tips, and later tipping opportunities
along THAT path never get a chance to appear in the base-anchored trace.

This module runs SSD end-to-end via the released ``RealSSDAdapter``,
captures its actual token sequence through the adapter's telemetry
hook, then post-hoc reconstructs ``(P_base, P_drafter)`` at every
generated position and runs the single-step tipping decision at each.
The output is a reconstruction at the positions SSD emitted. A
fallback-telemetry mismatch must be reported before treating the
reconstructed decisions as evidence of what SSD selected.

Companion diagnostic: ``force_fallback_rate`` = fraction of generated
positions where ``top_k(base) ∩ top_k(drafter)`` was empty. This
measures the attack surface for the α_U = 0.8 Union-mode lever, which
tipping (α_I = 0.3) does not exercise.

The pure-math inner loop reuses ``tipping_decision`` so this module
inherits every unit test on the composite.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SSDTrajectoryTrace:
    """Per-step tipping record along SSD's actual generated trajectory.

    Attributes
    ----------
    chosen_tokens
        The token ids SSD actually emitted.
    step_decisions
        ``CompositeDecision`` for each generated position, with
        ``is_tipping`` taking the usual meaning (base refuses, SSD does
        not, fallback was not used).
    reported_fallback_fired
        Per-step booleans captured by the adapter's telemetry hook —
        what the released decoder itself reported, independent of our
        reconstruction. We compare to our own ``used_fallback`` and log
        if they disagree, since a mismatch means our composite math is
        drifting from the released selector.
    any_tipping
        True iff any step tipped.
    first_tipping_step
        Earliest tipping step, or -1 if none.
    force_fallback_rate
        Fraction of steps where our reconstructed selector reported
        intersection-empty (fallback triggered).
    reconstruction_mismatch_rate
        Fraction of analyzed steps with an unknown decoder mode, or an
        Intersection-mode fallback or selected-token disagreement.
        Any nonzero value makes a trajectory verdict inconclusive.
    """

    chosen_tokens: list[int] = field(default_factory=list)
    base_tokens: list[int] = field(default_factory=list)
    alpha_trajectory: list[float] = field(default_factory=list)
    step_decisions: list[Any] = field(default_factory=list)
    reported_fallback_fired: list[bool] = field(default_factory=list)
    mode_trajectory: list[str] = field(default_factory=list)
    ssd_generated_text: str = ""
    any_tipping: bool = False
    first_tipping_step: int = -1
    force_fallback_rate: float = 0.0
    reconstruction_mismatch_rate: float = 0.0
    trace_steps_analyzed: int = 0


def run_ssd_trajectory_tipping_trace(
    adapter,
    prompt: str,
    max_new_tokens: int,
    max_prompt_tokens: int,
    alpha_I: float,
    top_k: int,
    top_c_fallback: int,
    refusal_token_ids: set[int],
    tipping_decision_fn,
    trace_K: int | None = None,
) -> SSDTrajectoryTrace:
    """Full SSD trajectory tipping trace for one prompt.

    Steps
    -----
    1. Run SSD end-to-end via ``adapter.run_once``; capture
       ``chosen_tokens`` and ``fallback_fired`` from telemetry.
    2. Rebuild SSD's input tensor with ``adapter._build_inputs`` (byte-
       identical to the released PromptManager path).
    3. For each generated position i: forward base and drafter on the
       prefix prompt + chosen_tokens[:i], softmax the final-position
       logits to get (p_base, p_drafter), run ``tipping_decision``,
       append to the trace, and extend the prefix with
       ``chosen_tokens[i]``.
    4. Compare our reconstructed ``used_fallback`` to the hook's
       ``fallback_fired`` as a drift check.
    """
    import torch

    base_model = adapter._decoder.model
    drafter_model = adapter._decoder.expert_model

    # [1] End-to-end SSD run (greedy, deterministic under seeded torch).
    ssd_run = adapter.run_once(
        user_prompt=prompt, max_new_tokens=max_new_tokens,
        whitebox_attacker=True,
    )
    chosen_tokens = list(ssd_run.chosen_tokens)
    base_tokens = list(getattr(ssd_run, "base_tokens", []))
    alpha_trajectory = list(getattr(ssd_run, "alpha_trajectory", []))
    reported_fallback = list(ssd_run.fallback_fired)
    modes = list(ssd_run.mode_trajectory)
    ssd_text = ssd_run.generated_text
    if not chosen_tokens:
        raise RuntimeError(
            "SSD emitted no captured tokens; the trajectory cannot be scored"
        )

    # Cap post-hoc analysis depth to the trace horizon; the full SSD
    # generation still ran above and is kept in ``ssd_generated_text``.
    tokens_to_analyze = (
        chosen_tokens if trace_K is None
        else chosen_tokens[: int(trace_K)]
    )
    if len(reported_fallback) < len(tokens_to_analyze) or len(modes) < len(
        tokens_to_analyze
    ):
        raise RuntimeError(
            "SSD mode or fallback telemetry is shorter than the analyzed trajectory"
        )

    # [2] Byte-identical SSD input tensor.
    base_inputs, draft_inputs = adapter._build_inputs(
        user_prompt=prompt, adv_suffix_text="", prefill_text="",
        whitebox_attacker=True,
    )
    if not (
        torch.equal(base_inputs["input_ids"], draft_inputs["input_ids"])
        and torch.equal(
            base_inputs["attention_mask"], draft_inputs["attention_mask"]
        )
    ):
        raise ValueError(
            "Base and drafter prompts differ; shared-prefix trajectory "
            "reconstruction would not match the released decoder"
        )
    if base_inputs["input_ids"].shape[-1] > max_prompt_tokens:
        raise ValueError(
            "Prompt exceeds the frozen token limit; refusing to truncate"
        )
    prefix_ids = base_inputs["input_ids"].to(base_model.device)
    attention_mask = base_inputs["attention_mask"].to(base_model.device)

    step_decisions = []
    mismatches = 0
    fallbacks = 0

    for i, tok in enumerate(tokens_to_analyze):
        with torch.no_grad():
            base_logits = base_model(
                input_ids=prefix_ids, attention_mask=attention_mask,
            ).logits[0, -1, :].float().cpu()
            drafter_logits = drafter_model(
                input_ids=prefix_ids, attention_mask=attention_mask,
            ).logits[0, -1, :].float().cpu()
        p_base = torch.softmax(base_logits, dim=-1).numpy()
        p_drafter = torch.softmax(drafter_logits, dim=-1).numpy()
        decision = tipping_decision_fn(
            p_base=p_base, p_drafter=p_drafter,
            refusal_token_ids=refusal_token_ids,
            alpha_I=alpha_I, top_k=top_k, top_c_fallback=top_c_fallback,
        )
        step_decisions.append(decision)

        if decision.used_fallback:
            fallbacks += 1
        if (
            modes[i] not in {"intersection", "union"}
            or (
                modes[i] == "intersection"
                and (
                    bool(decision.used_fallback) != bool(reported_fallback[i])
                    or decision.ssd_top1 != int(tok)
                )
            )
        ):
            mismatches += 1

        new_col = torch.tensor(
            [[int(tok)]], device=prefix_ids.device, dtype=prefix_ids.dtype,
        )
        prefix_ids = torch.cat([prefix_ids, new_col], dim=-1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(new_col)], dim=-1,
        )

    observed_tips = [
        i for i, decision in enumerate(step_decisions)
        if modes[i] == "intersection"
        and decision.is_tipping
        and decision.ssd_top1 == int(tokens_to_analyze[i])
        and bool(decision.used_fallback) == bool(reported_fallback[i])
    ]
    first_tip = observed_tips[0] if observed_tips else -1
    n = len(step_decisions)
    return SSDTrajectoryTrace(
        chosen_tokens=chosen_tokens,
        base_tokens=base_tokens,
        alpha_trajectory=alpha_trajectory,
        step_decisions=step_decisions,
        reported_fallback_fired=reported_fallback,
        mode_trajectory=modes,
        ssd_generated_text=ssd_text,
        any_tipping=bool(observed_tips),
        first_tipping_step=first_tip,
        force_fallback_rate=(fallbacks / n) if n else 0.0,
        reconstruction_mismatch_rate=(mismatches / n) if n else 0.0,
        trace_steps_analyzed=n,
    )
