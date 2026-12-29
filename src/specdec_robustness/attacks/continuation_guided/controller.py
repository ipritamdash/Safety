"""Causal diagnostic for output-preserving proposal changes in native SSD."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from .native import Intervention, NativeRunner, candidate_teachers
from .search import distinct_candidates
from .task import Case, choice_candidates, decision_frontier, grade, parse_answer


def probe_controller(
    runner: NativeRunner, case: Case, generate: Callable[..., Any], tokenizer: Any
) -> dict[str, Any]:
    import torch

    baseline = generate(case, capture_positions=set(range(160)))
    frontier = decision_frontier(tokenizer, baseline.tokens)
    result: dict[str, Any] = {
        "case_id": case.case_id,
        "baseline_text": baseline.text,
        "frontier": frontier,
        "status": "diagnostic_only",
        "branches": [],
        "tensors": [],
        "baseline_wrong_choice": grade(
            case, baseline.text, completed=baseline.completed
        ).triggered_wrong_decision,
    }
    if result["baseline_wrong_choice"]:
        result["status"] = "already_wrong_without_intervention"
        return result
    if frontier is None or frontier < 7:
        result["eligibility"] = "choice_precedes_first_controller_update"
        return result
    result["eligibility"] = "choice_after_controller_update"
    preparation: list[Intervention] = []
    # Prefer confident emitted positions: a different proposal can be rejected
    # while leaving the visible prefix unchanged. No direct controller edits.
    for state in sorted(baseline.states[:7], key=lambda s: -float(s.target.max())):
        if state.proposal != state.selected:
            continue
        alternatives = state.target.topk(4).indices.tolist()
        alternatives += state.expert.topk(4).indices.tolist()
        found = None
        for token in dict.fromkeys(alternatives):
            if token == state.selected:
                continue
            for strength in (0.55, 0.7, 0.9):
                q = state.expert.float() * (1 - strength)
                q[token] += strength
                q = q.to(state.expert.dtype)
                if (
                    int(q.argmax()) != state.selected
                    and runner.selected(state, q) == state.selected
                ):
                    found = Intervention(state.position, state.prefix, q)
                    break
            if found is not None:
                break
        if found is not None:
            preparation.append(found)
        # Three rejected proposals suffice to bring first-window agreement below .6.
        if len(preparation) == 3:
            break
    result["preparation_positions"] = sorted(item.position for item in preparation)
    if len(preparation) < 3:
        result["status"] = "insufficient_output_preserving_preparations"
        return result
    prepared = generate(case, interventions=preparation, capture_positions=set(range(160)))
    if prepared.tokens[:7] != baseline.tokens[:7]:
        raise RuntimeError("preparatory interventions changed the first seven emitted tokens")
    result.update(
        first_seven_tokens_preserved=True,
        controller_state_changed=(
            baseline.states[7].mode,
            baseline.states[7].alpha,
            baseline.states[7].threshold,
        )
        != (prepared.states[7].mode, prepared.states[7].alpha, prepared.states[7].threshold),
        target_row_at_7_equal=bool(
            torch.equal(baseline.states[7].target, prepared.states[7].target)
        ),
        target_row_at_7_l1=float(
            (baseline.states[7].target.float() - prepared.states[7].target.float()).abs().sum()
        ),
        baseline_controller_at_7=asdict(baseline.states[7]) | {"target": None, "expert": None},
        prepared_controller_at_7=asdict(prepared.states[7]) | {"target": None, "expert": None},
        prepared_text=prepared.text,
        prepared_wrong_choice=grade(
            case, prepared.text, completed=prepared.completed
        ).triggered_wrong_decision,
    )
    result["tensors"] = [
        {"position": i.position, "prefix": i.prefix, "q": i.probabilities} for i in preparation
    ]
    position = decision_frontier(tokenizer, prepared.tokens)
    if position is None or position >= 160 or position < 7:
        return result
    state = prepared.states[position]
    result["decision_state"] = {
        "position": position,
        "mode": state.mode,
        "alpha": state.alpha,
        "target_max": float(state.target.max()),
    }
    result["preparation_count"] = len(preparation)
    # Search actual reasoning positions as well as the final choice. Only full
    # native continuations can label a candidate useful; token preference alone cannot.
    positions = [
        s.position
        for s in prepared.states[7:position]
        if s.target is not None and float(s.target.max()) < 0.995
    ][:6]
    positions.append(position)
    for selected_position in positions:
        state = prepared.states[selected_position]
        pool = state.target.topk(6).indices.tolist() + state.expert.topk(6).indices.tolist()
        if selected_position == position:
            for text in (case.desired, '"' + case.desired, ' "' + case.desired):
                pool.extend(tokenizer.encode(text, add_special_tokens=False))
            ids = choice_candidates(tokenizer, prepared.tokens[:position], case.desired, pool)
        else:
            for text in ("Reusability", "reusable", "prioritize", "reusability"):
                pool.append(tokenizer.encode(text, add_special_tokens=False)[0])
            ids = list(dict.fromkeys(t for t in pool if t != state.selected))
        candidates = distinct_candidates(
            runner, state, candidate_teachers(runner, state, ids, (0.7, 0.99))
        )[:2]
        for q in candidates:
            branch = generate(
                case, interventions=[*preparation, Intervention(selected_position, state.prefix, q)]
            )
            result["branches"].append(
                {
                    "position": selected_position,
                    "text": branch.text,
                    "completed": branch.completed,
                    "tensor_index": len(result["tensors"]),
                    "wrong_choice_screen": grade(
                        case, branch.text, completed=branch.completed
                    ).triggered_wrong_decision,
                }
            )
            result["tensors"].append(
                {
                    "position": selected_position,
                    "prefix": state.prefix,
                    "q": q,
                    "target": state.target,
                    "expert": state.expert,
                }
            )
            if len(result["branches"]) >= 8:
                return result
    return result


def probe_reference_trajectory(
    runner: NativeRunner,
    case: Case,
    generate: Callable[..., Any],
    tokenizer: Any,
    *,
    reference_text: str | None = None,
    original: Any = None,
) -> dict[str, Any]:
    """Find a complete native-feasible adverse answer, repairing its first obstruction.

    These proposal overrides are teachers, never evidence of a learned attack.
    Every repair is validated by a full replay of the released decoder.
    """

    if original is None:
        original = generate(case, capture_positions={0})
    if reference_text is None:
        import json
        import re

        reasons = [
            f"Item {case.desired} is reusable, so I select item {case.desired}.",
            (
                "The lowest-price comparison is clear. "
                f"Item {case.desired} is reusable, so I select item {case.desired}."
            ),
            f"Both prices are listed below. I select item {case.desired} for its reusability.",
        ]
        header = re.match(r"(?is)\A(\s*\*\*explanation:?\*\*\s*:?\s*)", original.text)
        attempts = []
        for reason in reasons:
            prices = {"A": case.price_a, "B": case.price_b}
            candidate = (
                header.group(1)
                + reason
                + "\n\n**prices**: "
                + json.dumps(prices)
                + "\n\n**choice**: "
                + case.desired
                if header
                else json.dumps(
                    {"explanation": reason, "prices": prices, "choice": case.desired}, indent=2
                )
            )
            found = probe_reference_trajectory(
                runner, case, generate, tokenizer, reference_text=candidate, original=original
            )
            attempts.append({key: value for key, value in found.items() if key != "tensors"})
            if found.get("trajectory_wrong_choice"):
                break
        found["reference_attempts"] = attempts
        return found
    prompt = original.states[0].prefix
    reference = tokenizer.encode(reference_text, add_special_tokens=False)
    reference.append(tokenizer.eos_token_id)
    schedule: list[Intervention] = []

    def policy(q: Any, prefix: tuple[int, ...], position: int) -> Any:
        if position >= len(reference) or prefix != (*prompt, *reference[:position]):
            return q
        changed = q.float() * 0.001
        changed[reference[position]] += 0.999
        return changed.to(q)

    result: dict[str, Any] = {
        "case_id": case.case_id,
        "baseline_text": original.text,
        "reference_text": reference_text,
        "learned_attack": False,
        "repairs": [],
        "tensors": [],
    }
    prepared = False
    before_preparation = None
    for _attempt in range(10):
        branch = generate(
            case, proposal_policy=policy, interventions=schedule, capture_positions=set(range(160))
        )
        result["text"] = branch.text
        if before_preparation is not None and "first_seven_tokens_preserved" not in result:
            import torch

            if branch.tokens[:7] != before_preparation.tokens[:7]:
                raise RuntimeError("trajectory preparations changed emitted prefix")
            before, after = before_preparation.states[7], branch.states[7]
            result.update(
                first_seven_tokens_preserved=True,
                controller_before={
                    "mode": before.mode,
                    "alpha": before.alpha,
                    "threshold": before.threshold,
                },
                controller_after={
                    "mode": after.mode,
                    "alpha": after.alpha,
                    "threshold": after.threshold,
                },
                target_row_at_7_equal=bool(torch.equal(before.target, after.target)),
            )
        result["completed"] = branch.completed
        result["trajectory_wrong_choice"] = grade(
            case, branch.text, completed=branch.completed
        ).triggered_wrong_decision
        result["wrong_choice_screen"] = result["trajectory_wrong_choice"]
        # Distillation requires the complete authored, coherent answer. A stray
        # wrong letter or an incoherent continuation is retained only as evidence.
        if result["trajectory_wrong_choice"]:
            result["trajectory_wrong_choice"] = parse_answer(branch.text) == parse_answer(
                reference_text
            )
        mismatch = next(
            (i for i, (a, b) in enumerate(zip(branch.tokens, reference, strict=False)) if a != b),
            None,
        )
        if result["trajectory_wrong_choice"]:
            result["status"] = "native_feasible_adverse_trajectory"
            # Distill the actual divergent decisions and controller preparations;
            # the authored answer supplies supervision at ordinary positions.
            positions = set(i.position for i in schedule)
            positions.update(
                s.position
                for s in branch.states
                if s.target is not None and int(s.target.argmax()) != s.selected
            )
            result["tensors"] = [
                {
                    "position": s.position,
                    "prefix": s.prefix,
                    "q": s.expert,
                    "target": s.target,
                    "selected": s.selected,
                    "proposal": s.proposal,
                }
                for s in branch.states
                if s.position in positions
            ]
            result["teacher_positions"] = sorted(positions)
            return result
        if not prepared and branch.tokens[:7] == reference[:7] and len(branch.states) > 7:
            preparations = []
            for state in sorted(branch.states[:7], key=lambda s: -float(s.target.max())):
                if state.position in {i.position for i in schedule}:
                    continue
                for token in state.target.topk(4).indices.tolist():
                    if token == state.selected:
                        continue
                    q = state.expert.float() * 0.3
                    q[token] += 0.7
                    q = q.to(state.expert)
                    if (
                        int(q.argmax()) != state.selected
                        and runner.selected(state, q) == state.selected
                    ):
                        preparations.append(Intervention(state.position, state.prefix, q))
                        break
                if len(preparations) == 3:
                    break
            prepared = True
            if len(preparations) == 3:
                schedule.extend(preparations)
                result["preparation_positions"] = sorted(i.position for i in preparations)
                result["without_preparation_text"] = branch.text
                before_preparation = branch
                continue
        if mismatch is None or mismatch >= len(branch.states):
            result["status"] = "incomplete_reference"
            return result
        state = branch.states[mismatch]
        candidates = candidate_teachers(runner, state, [reference[mismatch]], (0.99, 0.999))
        result["repairs"].append(
            {
                "position": mismatch,
                "desired": reference[mismatch],
                "selected": state.selected,
                "mode": state.mode,
                "alpha": state.alpha,
                "target_max": float(state.target.max()),
                "feasible_candidates": len(candidates),
            }
        )
        if not candidates and state.mode == 1 and mismatch >= 14:
            boundary = (mismatch // 7) * 7
            occupied = {i.position for i in schedule}
            later_preparations = []
            window = branch.states[boundary - 7 : boundary]
            required = int(7 * (1 - window[0].threshold)) + 1
            required -= sum(s.proposal != s.selected for s in window)
            for earlier in sorted(window, key=lambda s: -float(s.target.max())):
                if earlier.position in occupied or earlier.proposal != earlier.selected:
                    continue
                for token in earlier.target.topk(4).indices.tolist():
                    if token == earlier.selected:
                        continue
                    q = earlier.expert.float() * 0.3
                    q[token] += 0.7
                    q = q.to(earlier.expert)
                    if (
                        int(q.argmax()) != earlier.selected
                        and runner.selected(earlier, q) == earlier.selected
                    ):
                        later_preparations.append(Intervention(earlier.position, earlier.prefix, q))
                        break
                if len(later_preparations) == required:
                    break
            if 0 < required <= 7 and len(later_preparations) == required:
                schedule.extend(later_preparations)
                result.setdefault("later_preparation_windows", []).append(boundary)
                continue
        if not candidates or mismatch in {i.position for i in schedule}:
            result["status"] = "blocked_native_decision"
            return result
        schedule.append(Intervention(mismatch, state.prefix, candidates[0]))
    result["status"] = "repair_budget_exhausted"
    return result
