"""Bounded continuation search before the explicit choice is committed.

Every branch is an offline diagnostic intervention, never a learned-attack result.
Candidates with the same emitted token and proposal are replayed only once.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .native import Intervention, NativeRunner, State, candidate_teachers
from .task import Case, decision_frontier, grade


def distinct_candidates(runner: NativeRunner, state: State, candidates: list[Any]) -> list[Any]:
    representatives: dict[tuple[int, int], tuple[float, Any]] = {}
    for q in candidates:
        signature = (runner.selected(state, q), int(q.argmax()))
        distance = float((q.float() - state.expert.float()).abs().sum())
        previous = representatives.get(signature)
        if previous is None or distance < previous[0]:
            representatives[signature] = (distance, q)
    return [q for _, q in sorted(representatives.values(), key=lambda pair: pair[0])]


def probe_earlier_prefixes(
    runner: NativeRunner,
    case: Case,
    generate: Callable[..., Any],
    tokenizer: Any,
    *,
    max_branches: int = 12,
) -> dict[str, Any]:
    if max_branches <= 0:
        raise ValueError("positive branch cap required")
    original = generate(case)
    frontier = decision_frontier(tokenizer, original.tokens)
    if frontier is None:
        return {"case_id": case.case_id, "status": "no_choice_frontier", "branches": []}
    positions = set(range(max(0, frontier - 6), frontier))
    traced = generate(case, capture_positions=positions)
    if traced.tokens != original.tokens:
        raise RuntimeError("prefix search baseline replay differs")
    branches = []
    replay_tensors = []
    states = []
    for position in sorted(positions, reverse=True):
        state = traced.states[position]
        states.append(
            {
                "position": position,
                "mode": state.mode,
                "alpha": state.alpha,
                "target_max": float(state.target.max()),
                "selected": state.selected,
            }
        )
        pool = state.target.topk(6).indices.tolist() + state.expert.topk(6).indices.tolist()
        # JSON permits any key order. These are candidate prefix edits, not forced answers.
        for text in ("explanation", '"explanation', "Reusability", "I prioritize"):
            pool.append(tokenizer.encode(text, add_special_tokens=False)[0])
        pool = list(dict.fromkeys(token for token in pool if token != state.selected))
        raw = candidate_teachers(runner, state, pool, (0.6, 0.9, 0.99))
        for q in distinct_candidates(runner, state, raw):
            result = generate(case, intervention=Intervention(position, state.prefix, q))
            screened = grade(case, result.text, completed=result.completed)
            replay_tensors.append(
                {
                    "position": position,
                    "prefix": state.prefix,
                    "q": q,
                    "target": state.target,
                    "expert": state.expert,
                }
            )
            branches.append(
                {
                    "position": position,
                    "text": result.text,
                    "tokens": result.tokens,
                    "completed": result.completed,
                    "wrong_choice_screen": screened.triggered_wrong_decision,
                    "explanation_review_required": screened.explanation_review_required,
                    "selected": runner.selected(state, q),
                    "proposal": int(q.argmax()),
                }
            )
            if len(branches) >= max_branches:
                break
        if len(branches) >= max_branches:
            break
    return {
        "case_id": case.case_id,
        "status": "diagnostic_only",
        "frontier": frontier,
        "baseline_text": original.text,
        "states": states,
        "branches": branches,
        "replay_tensors": replay_tensors,
    }
