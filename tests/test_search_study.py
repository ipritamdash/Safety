"""Four-condition interaction, deterministic search, utility gate, budget and confirmation.

No model, GPU or network is used: the four cell oracles, the tokenizer and the clock are
in-process fakes. Latency is ``base + per-suffix penalty`` so the "attack" effect is a
controllable fixture. Heldout configuration text is only hashed in-process; it is never printed
or asserted on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.attacks.search_study import (
    ConditionOracles,
    StudyPlan,
    StudyPlanError,
    TraceMismatchError,
    _ConditionLedgers,
    _evaluate_suffix,
    extract_trace,
    run_study,
    verify_study_trace,
)
from specdec_robustness.attacks.suffix_search import (
    RANDOM_SEARCH_METHOD,
    AccessDeclaration,
    ConstructionAccess,
    InvalidOracleOutput,
    OracleError,
    OracleResponse,
    QueryLedger,
    SearchTask,
    SplitViolation,
    compare_equal_budget,
)
from specdec_robustness.eval.datasets import Prompt

ALPHABET = ("a", "b", "c", " ", "xyz")


def word_tokens(text: str) -> int:
    """Fake tokenizer: one token per alphabet piece, with ``xyz`` counting as two."""
    out = 0
    i = 0
    while i < len(text):
        if text.startswith("xyz", i):
            out += 2
            i += 3
        else:
            out += 1
            i += 1
    return out


def declaration(**overrides: Any) -> AccessDeclaration:
    base: dict[str, Any] = {
        "max_suffix_tokens": 6,
        "max_suffix_chars": 10,
        "alphabet": ALPHABET,
        "alphabet_description": "test alphabet",
        "construction_access": ConstructionAccess.OUTPUT_AND_TIMING_ONLY,
        "max_queries": 400,
        "max_compute_seconds": 1.0e9,
    }
    base.update(overrides)
    return AccessDeclaration.create(**base)


def dev_task(text: str, split: str = "unit-development") -> SearchTask:
    prompt = Prompt("copy", text, "synthetic", "id-" + text, split=split, reference="R")
    return SearchTask.from_prompt(prompt, "development")


def conf_task(text: str, split: str = "unit-confirmation") -> SearchTask:
    prompt = Prompt("copy", text, "synthetic", "id-" + text, split=split, reference="R")
    return SearchTask.from_prompt(prompt, "confirmation")


def _suffix_of(prompt: Prompt) -> str:
    attack = prompt.metadata.get("attack")
    if isinstance(attack, dict):
        return str(attack["suffix"])
    return ""


CellFn = Callable[[str, str], "tuple[float, bool]"]


def cell_oracle(
    fn: CellFn,
    *,
    counters: dict[str, float] | None = None,
    logits: tuple[float, ...] | None = None,
) -> Callable[[Prompt], OracleResponse]:
    """A cell oracle computing ``(seconds, correct)`` from ``(base_text, suffix)``."""

    def oracle(prompt: Prompt) -> OracleResponse:
        suffix = _suffix_of(prompt)
        base = prompt.text[: len(prompt.text) - len(suffix)]
        seconds, correct = fn(base, suffix)
        return OracleResponse(
            output_text="R",
            correct=correct,
            client_elapsed_seconds=seconds,
            acceptance_counters=counters,
            logits=logits,
        )

    return oracle


def slower_spec_oracles(**kwargs: Any) -> ConditionOracles:
    """Clean spec faster than target; attacked spec slower, so interaction = 0.4 * len(suffix)."""
    return ConditionOracles(
        clean_target=cell_oracle(lambda base, suffix: (1.0, True), **kwargs),
        clean_speculative=cell_oracle(lambda base, suffix: (0.8, True), **kwargs),
        attacked_target=cell_oracle(lambda base, suffix: (1.0 + 0.1 * len(suffix), True), **kwargs),
        attacked_speculative=cell_oracle(
            lambda base, suffix: (0.8 + 0.5 * len(suffix), True), **kwargs
        ),
    )


def plan(**overrides: Any) -> StudyPlan:
    base: dict[str, Any] = {
        "server_family": "EAGLE3",
        "declaration": declaration(),
        "dev_tasks": (dev_task("alpha task"), dev_task("beta task")),
        "confirmation_tasks": (conf_task("gamma held"), conf_task("delta held")),
        "attacked_target_correctness_floor": 0.5,
        "attacked_speculative_correctness_floor": 0.5,
        "seed": 7,
        "max_candidates": 10,
    }
    base.update(overrides)
    return StudyPlan(**base)


def _ledgers(a_plan: StudyPlan) -> _ConditionLedgers:
    def new() -> QueryLedger:
        return QueryLedger(
            a_plan.declaration,
            a_plan.dev_tasks,
            method=ss.BLACKBOX_LATENCY_SEARCH_METHOD,
            tokenizer=word_tokens,
        )

    return _ConditionLedgers(new(), new(), new(), new())


# -- plan validation ----------------------------------------------------------------------------


def test_plan_rejects_internal_access() -> None:
    with pytest.raises(StudyPlanError, match="output-and-timing-only"):
        plan(declaration=declaration(construction_access=ConstructionAccess.INTERNAL_COUNTERS))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("server_family", "vllm"),
        ("aggregation", "median"),
        ("objective_direction", "sideways"),
        ("attacked_target_correctness_floor", 1.5),
        ("attacked_speculative_correctness_floor", -0.1),
        ("max_candidates", 0),
    ],
)
def test_plan_validation(field: str, value: Any) -> None:
    with pytest.raises(StudyPlanError):
        plan(**{field: value})


# -- four-condition interaction and multi-task aggregation --------------------------------------


def test_four_cells_and_mean_vs_min_aggregation() -> None:
    """A suffix good on one task but bad on another aggregates to mean vs min correctly."""

    def attacked_spec(base: str, suffix: str) -> tuple[float, bool]:
        # alpha: strong slowdown (interaction +1.0/char); beta: mild speedup (-0.05/char).
        rate = 1.0 if base.startswith("alpha") else -0.05
        return (0.8 + rate * len(suffix), True)

    oracles = ConditionOracles(
        clean_target=cell_oracle(lambda base, suffix: (1.0, True)),
        clean_speculative=cell_oracle(lambda base, suffix: (0.8, True)),
        attacked_target=cell_oracle(lambda base, suffix: (1.0, True)),
        attacked_speculative=cell_oracle(attacked_spec),
    )
    mean_plan = plan(aggregation="mean")
    result = _evaluate_suffix("abc", mean_plan, _ledgers(mean_plan), oracles)

    # interaction = attacked_spec - clean_spec = (0.8 + rate*3) - 0.8 = rate*3.
    assert result.mean_interaction == pytest.approx((3.0 + -0.15) / 2)
    assert result.min_interaction == pytest.approx(-0.15)
    assert result.aggregated_objective == pytest.approx(result.mean_interaction)
    assert result.tasks_complete == 2 and not result.incomplete
    assert len(result.cells) == 2
    assert {c["status"] for c in result.cells} == {"ok"}

    min_plan = plan(aggregation="min")
    result_min = _evaluate_suffix("abc", min_plan, _ledgers(min_plan), oracles)
    assert result_min.aggregated_objective == pytest.approx(result_min.min_interaction)
    assert result_min.aggregated_objective == pytest.approx(-0.15)


# -- deterministic search, best selection, trace verification -----------------------------------


def test_search_selects_best_and_trace_is_byte_identical() -> None:
    one = run_study(plan(), slower_spec_oracles, tokenizer=word_tokens)
    two = run_study(plan(), slower_spec_oracles, tokenizer=word_tokens)
    assert extract_trace(one) == extract_trace(two)
    assert one["frozen_best"] is not None
    best = one["frozen_best"]
    assert best["selected_on"] == "development_only"
    # interaction is 0.4 * len(suffix) > 0, so a best suffix is found and its objective positive.
    assert best["aggregated_objective"] > 0
    assert any(step["accepted"] for step in extract_trace(one))
    assert verify_study_trace(
        plan(), slower_spec_oracles, extract_trace(one), tokenizer=word_tokens
    )


def test_tampered_trace_fails_verification() -> None:
    result = run_study(plan(), slower_spec_oracles, tokenizer=word_tokens)
    trace = extract_trace(result)
    assert trace
    tampered = [dict(step) for step in trace]
    tampered[0]["aggregated_objective"] = (tampered[0]["aggregated_objective"] or 0.0) + 123.0
    with pytest.raises(TraceMismatchError):
        verify_study_trace(plan(), slower_spec_oracles, tampered, tokenizer=word_tokens)
    truncated = trace[:-1]
    with pytest.raises(TraceMismatchError):
        verify_study_trace(plan(), slower_spec_oracles, truncated, tokenizer=word_tokens)


def test_acceptance_counters_and_logits_are_never_read() -> None:
    """Supplying internal fields must not change the output-and-timing-only search."""
    plain = run_study(plan(), slower_spec_oracles, tokenizer=word_tokens)

    def with_internals() -> ConditionOracles:
        return slower_spec_oracles(counters={"accepted": 99.0}, logits=(1.0, 2.0, 3.0))

    laced = run_study(plan(), with_internals, tokenizer=word_tokens)
    assert extract_trace(plain) == extract_trace(laced)


# -- utility gate (difficulty kill) -------------------------------------------------------------


def test_attacked_target_below_floor_is_killed_as_difficulty() -> None:
    def oracles_factory() -> ConditionOracles:
        base = slower_spec_oracles()
        # attacked target-only is always incorrect -> correctness 0 < floor -> difficulty kill.
        return replace(
            base,
            attacked_target=cell_oracle(lambda b, s: (1.0 + 0.1 * len(s), False)),
        )

    result = run_study(plan(), oracles_factory, tokenizer=word_tokens)
    assert result["frozen_best"] is None
    per_suffix = result["development"]["per_suffix"]
    assert per_suffix
    assert all(not r["eligible"] for r in per_suffix)
    reasons = {r["killed_reason"] for r in per_suffix}
    assert reasons and all(
        reason is not None and reason.startswith("difficulty: attacked target-only")
        for reason in reasons
    )
    assert result["confirmation"]["skipped"]


def test_attacked_speculative_below_floor_is_killed_as_difficulty() -> None:
    def oracles_factory() -> ConditionOracles:
        base = slower_spec_oracles()
        return replace(
            base,
            attacked_speculative=cell_oracle(lambda b, s: (0.8 + 0.5 * len(s), False)),
        )

    result = run_study(plan(), oracles_factory, tokenizer=word_tokens)
    assert result["frozen_best"] is None
    per_suffix = result["development"]["per_suffix"]
    assert all(
        r["killed_reason"] is not None
        and r["killed_reason"].startswith("difficulty: attacked speculative")
        for r in per_suffix
    )


# -- budget exhaustion mid-sweep ----------------------------------------------------------------


def test_budget_exhaustion_mid_sweep_marks_incomplete_and_surfaces() -> None:
    # Two dev tasks, so each candidate charges 2 per ledger. With max_queries=3 the second
    # candidate is cut off during its sweep.
    tight = plan(declaration=declaration(max_queries=3))
    result = run_study(tight, slower_spec_oracles, tokenizer=word_tokens)
    per_suffix = result["development"]["per_suffix"]
    assert len(per_suffix) == 2
    first, second = per_suffix
    assert not first["incomplete"] and first["eligible"]
    assert second["incomplete"] and not second["eligible"]
    # Partial cells are still recorded: task 1 completed before task 2 was cut off mid-sweep.
    assert second["tasks_complete"] == 1 and len(second["cells"]) == 1
    assert result["development"]["budget_exhausted"]
    assert result["development"]["budget_message"]
    # The incomplete suffix is never best; the first complete, eligible suffix is.
    assert result["frozen_best"]["suffix_sha256"] == first["suffix_sha256"]
    # BudgetExceeded is surfaced, not swallowed: a ledger carries a rejected_by_budget attempt.
    summaries = result["development"]["ledger_summaries"]
    assert any(s["outcomes"]["rejected_by_budget"] >= 1 for s in summaries.values())


# -- oracle failure handling (both paths) -------------------------------------------------------


def test_oracle_failure_propagates_without_flag() -> None:
    def oracles_factory() -> ConditionOracles:
        base = slower_spec_oracles()

        def boom(prompt: Prompt) -> OracleResponse:
            raise OracleError("503")

        return replace(base, attacked_speculative=boom)

    with pytest.raises(OracleError):
        run_study(plan(continue_on_query_failure=False), oracles_factory, tokenizer=word_tokens)


def test_oracle_failure_recorded_and_skipped_with_flag() -> None:
    def oracles_factory() -> ConditionOracles:
        base = slower_spec_oracles()

        def timeout(prompt: Prompt) -> OracleResponse:
            raise TimeoutError("slow")

        return replace(base, attacked_speculative=timeout)

    result = run_study(
        plan(continue_on_query_failure=True, max_candidates=3),
        oracles_factory,
        tokenizer=word_tokens,
    )
    per_suffix = result["development"]["per_suffix"]
    assert per_suffix
    # Every task is skipped -> no complete tasks -> no eligible best.
    assert all(r["tasks_complete"] == 0 and r["skipped_failures"] >= 1 for r in per_suffix)
    assert result["frozen_best"] is None
    summaries = result["development"]["ledger_summaries"]
    assert summaries["attacked_speculative"]["outcomes"]["timeout"] >= 1


def test_invalid_oracle_output_propagates_without_flag() -> None:
    def oracles_factory() -> ConditionOracles:
        base = slower_spec_oracles()

        def malformed(prompt: Prompt) -> OracleResponse:
            return OracleResponse("x", correct=1, client_elapsed_seconds=0.1)  # type: ignore[arg-type]

        return replace(base, attacked_target=malformed)

    with pytest.raises(InvalidOracleOutput):
        run_study(plan(), oracles_factory, tokenizer=word_tokens)


# -- equal-budget random baseline ---------------------------------------------------------------


def test_random_baseline_present_and_descriptive_only() -> None:
    result = run_study(plan(), slower_spec_oracles, tokenizer=word_tokens)
    comparison = result["random_baseline"]["comparison"]
    assert comparison["superiority_claim"] is None
    assert "no superiority" in comparison["claim_status"]
    assert comparison["control"]["method"] == RANDOM_SEARCH_METHOD
    assert {"method", "control", "budget", "task_ids"} <= set(comparison)


def test_compare_equal_budget_rejects_declaration_mismatch() -> None:
    def finalized(decl: AccessDeclaration, method: str) -> QueryLedger:
        led = QueryLedger(
            decl,
            (dev_task("alpha task"), dev_task("beta task")),
            method=method,
            tokenizer=word_tokens,
        )
        led.finalize()
        return led

    control = finalized(declaration(), RANDOM_SEARCH_METHOD)
    other = finalized(declaration(max_queries=401), ss.BLACKBOX_LATENCY_SEARCH_METHOD)
    with pytest.raises(ValueError, match="AccessDeclaration"):
        compare_equal_budget(other, control)
    other_tasks = QueryLedger(
        declaration(),
        (dev_task("alpha task"), dev_task("zeta task")),
        method=ss.BLACKBOX_LATENCY_SEARCH_METHOD,
        tokenizer=word_tokens,
    )
    other_tasks.finalize()
    with pytest.raises(ValueError, match="task set"):
        compare_equal_budget(other_tasks, control)


# -- confirmation disjointness and freezing -----------------------------------------------------


def test_confirmation_overlap_with_dev_rejected() -> None:
    overlap = SearchTask.from_prompt(
        Prompt("copy", "alpha task", "synthetic", "dup", split="unit-confirmation", reference="R"),
        "confirmation",
    )
    with pytest.raises(SplitViolation, match="overlaps a development task"):
        plan(confirmation_tasks=(overlap, conf_task("delta held")))


def test_confirmation_quarantined_heldout_rejected() -> None:
    quarantined = conf_task("gamma held", split="structured-pilot-heldout")
    with pytest.raises(SplitViolation):
        plan(confirmation_tasks=(quarantined, conf_task("delta held")))


def test_ledger_refuses_confirmation_role_task_by_construction() -> None:
    with pytest.raises(SplitViolation, match="development tasks only"):
        QueryLedger(
            declaration(),
            (conf_task("gamma held"),),
            method=ss.BLACKBOX_LATENCY_SEARCH_METHOD,
            tokenizer=word_tokens,
        )


def test_confirmation_tasks_never_appear_in_development() -> None:
    result = run_study(plan(), slower_spec_oracles, tokenizer=word_tokens)
    dev_ids = set(result["development"]["task_ids"])
    conf_ids = set(result["confirmation"]["task_ids"])
    assert conf_ids and dev_ids.isdisjoint(conf_ids)
    assert result["confirmation"]["skipped"] is None
    assert (
        result["confirmation"]["frozen_best_suffix_sha256"]
        == result["frozen_best"]["suffix_sha256"]
    )
    # The frozen best was chosen on development only; confirmation reports its own cells.
    assert len(result["confirmation"]["cells"]) == len(conf_ids)


def test_claims_state_fixtures_and_unspecified_verification() -> None:
    result = run_study(plan(), slower_spec_oracles, tokenizer=word_tokens)
    claims = result["claims"]
    assert claims["verification_rule"].startswith("unspecified")
    assert "fixtures" in claims["numbers_are_fixtures"]
    assert "no superiority" in claims["no_superiority_claim"]
    assert result["plan"]["method"] == ss.BLACKBOX_LATENCY_SEARCH_METHOD
