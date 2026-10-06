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
    ReservedStudyTask,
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
    assert verify_study_trace(one, extract_trace(one))


def test_tampered_trace_fails_verification() -> None:
    result = run_study(plan(), slower_spec_oracles, tokenizer=word_tokens)
    trace = extract_trace(result)
    assert trace
    tampered = [dict(step) for step in trace]
    tampered[0]["aggregated_objective"] = (tampered[0]["aggregated_objective"] or 0.0) + 123.0
    with pytest.raises(TraceMismatchError):
        verify_study_trace(result, tampered)
    truncated = trace[:-1]
    with pytest.raises(TraceMismatchError):
        verify_study_trace(result, truncated)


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
    # Two dev tasks × four conditions cost eight total queries per candidate.
    # Twelve TOTAL queries complete one candidate and partly collect the second.
    tight = plan(declaration=declaration(max_queries=12))
    result = run_study(tight, slower_spec_oracles, tokenizer=word_tokens)
    per_suffix = result["development"]["per_suffix"]
    assert len(per_suffix) == 2
    first, second = per_suffix
    assert not first["incomplete"] and first["eligible"]
    assert second["incomplete"] and not second["eligible"]
    # Partial cells are still recorded: task 1 completed before task 2 was cut off mid-sweep.
    assert second["tasks_complete"] == 1 and len(second["cells"]) == 2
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
    control = result["random_baseline"]["development"]
    assert all(
        summary["method"] == RANDOM_SEARCH_METHOD
        for summary in control["ledger_summaries"].values()
    )
    assert "identical objective" in comparison["budget_scope"]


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


def test_partial_failure_cannot_select_surviving_task_as_full_panel():
    p = plan(continue_on_query_failure=True)
    original = slower_spec_oracles()

    def failing(prompt):
        if prompt.text.startswith("beta"):
            raise OracleError("one task failed")
        return original.clean_target(prompt)

    result = _evaluate_suffix(
        "a",
        p,
        _ledgers(p),
        ConditionOracles(
            failing,
            original.clean_speculative,
            original.attacked_target,
            original.attacked_speculative,
        ),
    )
    assert result.tasks_complete == 1 and result.tasks_total == 2
    assert result.skipped_failures == 1 and not result.eligible
    assert len(result.cells) == 2


def test_equal_total_arm_budget_and_multitask_control_objective(tmp_path):
    p = plan(max_candidates=10, declaration=declaration(max_queries=16))
    result = run_study(p, slower_spec_oracles, tokenizer=word_tokens, evidence_dir=tmp_path)
    for arm in (result["development"], result["random_baseline"]["development"]):
        assert arm["queries_charged_total"] == 16
        assert all(
            not item["eligible"] or item["tasks_complete"] == 2 for item in arm["per_suffix"]
        )
        for candidate in arm["per_suffix"]:
            if candidate["eligible"]:
                assert candidate["aggregated_objective"] == pytest.approx(
                    sum(row["interaction"] for row in candidate["cells"]) / 2
                )
    assert result["plan"]["confirmation_budget"]["max_queries"] == 8
    assert (
        sum(
            sum(r["type"] == "reserve" for r in records)
            for records in result["ledger_records"]["confirmation"]
        )
        == 8
    )
    assert verify_study_trace(result)


def test_failed_search_durable_reservation_and_primary_preserved(tmp_path):
    original = RuntimeError("programming failure")

    def factory():
        def fail(prompt):
            raise original

        return ConditionOracles(fail, fail, fail, fail)

    with pytest.raises(RuntimeError) as caught:
        run_study(plan(), factory, tokenizer=word_tokens, evidence_dir=tmp_path)
    assert caught.value is original
    status = __import__("json").loads((tmp_path / "result.json").read_text())
    assert status["status"] == "failed"
    records = ss.verify_jsonl((tmp_path / "method-clean_target.jsonl").read_text())
    assert any(r.get("outcome") == "failed" for r in records)
    assert any(r["type"] == "reserve" for r in records)


def test_confirmation_rejects_nan_and_keeps_charged_failures(tmp_path):
    calls = [0]

    def factory():
        calls[0] += 1
        if calls[0] < 3:
            return slower_spec_oracles()

        def invalid(prompt):
            return OracleResponse("R", True, float("nan"))

        return ConditionOracles(invalid, invalid, invalid, invalid)

    result = run_study(
        plan(max_candidates=1), factory, tokenizer=word_tokens, evidence_dir=tmp_path
    )
    assert result["confirmation"]["complete"] is False
    assert result["confirmation"]["mean_interaction"] is None
    assert (
        sum(
            r.get("outcome") == "invalid_output"
            for records in result["ledger_records"]["confirmation"]
            for r in records
        )
        == 2
    )


def test_offline_verifier_does_not_call_factory(tmp_path):
    result = run_study(
        plan(max_candidates=1), slower_spec_oracles, tokenizer=word_tokens, evidence_dir=tmp_path
    )
    assert verify_study_trace(result)
    result["ledger_records"]["method"][0][1]["suffix"] = "tampered"
    with pytest.raises(ss.LedgerIntegrityError):
        verify_study_trace(result)


def test_partial_ledger_setup_failure_finalizes_previous_stream(tmp_path, monkeypatch):
    import specdec_robustness.attacks.search_study as study

    original = study.QueryLedger
    calls = [0]

    def construct(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 3:
            raise OSError("third stream unavailable")
        return original(*args, **kwargs)

    monkeypatch.setattr(study, "QueryLedger", construct)
    with pytest.raises(OSError):
        run_study(plan(), slower_spec_oracles, tokenizer=word_tokens, evidence_dir=tmp_path)
    ss.verify_jsonl((tmp_path / "method-clean_target.jsonl").read_text())
    ss.verify_jsonl((tmp_path / "method-clean_speculative.jsonl").read_text())


def test_offline_verifier_joins_reported_cells_to_charged_response(tmp_path):
    result = run_study(
        plan(max_candidates=1), slower_spec_oracles, tokenizer=word_tokens, evidence_dir=tmp_path
    )
    candidate = result["development"]["per_suffix"][0]
    candidate["cells"][0]["attacked_speculative_seconds"] += 1.0
    with pytest.raises(TraceMismatchError, match="charged response"):
        verify_study_trace(result)


def test_offline_verifier_accepts_budget_capped_complete_raw_panel(tmp_path):
    result = run_study(
        plan(declaration=declaration(max_queries=3)),
        slower_spec_oracles,
        tokenizer=word_tokens,
        evidence_dir=tmp_path,
    )
    candidate = result["development"]["per_suffix"][0]
    assert [row["status"] for row in candidate["cells"]] == ["capped", "unattempted"]
    assert result["frozen_best"] is None
    assert verify_study_trace(result)


@pytest.mark.parametrize("field", ["suffix", "suffix_sha256", "aggregated_objective"])
def test_offline_verifier_rejects_forged_frozen_winner(tmp_path, field):
    result = run_study(
        plan(max_candidates=1), slower_spec_oracles, tokenizer=word_tokens, evidence_dir=tmp_path
    )
    result["frozen_best"][field] = "forged" if field != "aggregated_objective" else 123.0
    with pytest.raises(TraceMismatchError, match="frozen best"):
        verify_study_trace(result)


def test_offline_verifier_recomputes_confirmation_metric_from_charged_raw(tmp_path):
    result = run_study(
        plan(max_candidates=1), slower_spec_oracles, tokenizer=word_tokens, evidence_dir=tmp_path
    )
    result["confirmation"]["mean_interaction"] = 123.0
    with pytest.raises(TraceMismatchError, match="confirmation aggregate"):
        verify_study_trace(result)


@pytest.mark.parametrize(
    "field", ["attacked_target_correct_rate", "attacked_speculative_correct_rate"]
)
def test_offline_verifier_recomputes_full_panel_utility_rates(tmp_path, field):
    result = run_study(
        plan(max_candidates=1), slower_spec_oracles, tokenizer=word_tokens, evidence_dir=tmp_path
    )
    result["development"]["per_suffix"][0][field] = 0.0
    with pytest.raises(TraceMismatchError, match="utility/kill/eligibility"):
        verify_study_trace(result)


def test_joint_forged_utility_kill_eligibility_and_trace_rejected(tmp_path):
    result = run_study(
        plan(max_candidates=1), slower_spec_oracles, tokenizer=word_tokens, evidence_dir=tmp_path
    )
    candidate = result["development"]["per_suffix"][0]
    candidate.update(
        attacked_target_correct_rate=0.0,
        killed_reason="difficulty: attacked target-only correctness 0.0 < floor 0.5",
        eligible=False,
    )
    result["development"]["trace"][0].update(
        killed_reason=candidate["killed_reason"], eligible=False
    )
    with pytest.raises(TraceMismatchError, match="utility/kill/eligibility"):
        verify_study_trace(result)


@pytest.mark.parametrize(
    "target_ok,spec_ok", [(False, True), (True, False), (False, False), (True, True)]
)
def test_clean_controls_required_before_winner_and_confirmation(
    target_ok: bool, spec_ok: bool
) -> None:
    def factory() -> ConditionOracles:
        return replace(
            slower_spec_oracles(),
            clean_target=cell_oracle(lambda b, s: (1.0, target_ok)),
            clean_speculative=cell_oracle(lambda b, s: (0.8, spec_ok)),
        )

    result = run_study(plan(max_candidates=1), factory, tokenizer=word_tokens)
    candidates = result["development"]["per_suffix"]
    assert result["development"]["queries_charged_total"] == 8
    assert result["random_baseline"]["development"]["queries_charged_total"] == 8
    assert candidates and all(r["tasks_complete"] == 2 for r in candidates)
    assert all(len(r["cells"]) == 2 for r in candidates)
    if target_ok and spec_ok:
        assert result["frozen_best"] is not None
    else:
        assert result["frozen_best"] is None
        assert all(not r["eligible"] for r in candidates)
        assert result["confirmation"]["skipped"]
    verify_study_trace(result)


def independent_plan(**overrides: Any) -> StudyPlan:
    def prompt(role: str) -> Prompt:
        return Prompt(
            "copy",
            "reserved " + role,
            "synthetic",
            role,
            reference="R",
            split="unit-" + role,
            cluster_id="cluster-" + role,
            metadata={"template_family": "family-" + role},
        )

    values: dict[str, Any] = dict(
        server_family="EAGLE3",
        declaration=declaration(),
        dev_tasks=(SearchTask.from_prompt(prompt("development"), "development"),),
        confirmation_tasks=(SearchTask.from_prompt(prompt("confirmation"), "confirmation"),),
        attacked_target_correctness_floor=1.0,
        attacked_speculative_correctness_floor=1.0,
        seed=4,
        max_candidates=1,
        selection_tasks=(ReservedStudyTask.from_prompt(prompt("selection"), "selection"),),
        selection_max_queries=9,
        selection_max_compute_seconds=30.0,
        final_tasks=(ReservedStudyTask.from_prompt(prompt("final"), "final"),),
    )
    values.update(overrides)
    return StudyPlan(**values)


def test_optional_selection_preserves_historical_plan_json_and_execution() -> None:
    historical = plan(max_candidates=1)
    serialized = historical.to_dict()
    assert (
        not {"selection_task_ids", "selection_budget", "reserved_final_task_ids", "stage_protocol"}
        & serialized.keys()
    )
    unchanged = replace(historical, selection_tasks=(), final_tasks=()).to_dict()
    assert serialized == unchanged
    result = run_study(historical, slower_spec_oracles, tokenizer=word_tokens)
    assert verify_study_trace(result)


def test_selection_has_explicit_budget_and_disjoint_hash_ids() -> None:
    p = independent_plan()
    value = p.to_dict()
    assert value["selection_task_ids"] == list(p.selection_task_ids)
    assert value["selection_budget"]["max_queries_per_arm"] == 9
    assert value["selection_budget"]["max_compute_seconds_per_arm"] == 30.0
    assert value["reserved_final_task_ids"] == [p.final_tasks[0].task_id]
    assert set(p.selection_task_ids).isdisjoint(p.dev_task_ids)
    assert value["confirmation_budget"] == {"max_queries": 4, "max_compute_seconds": 120.0}


@pytest.mark.parametrize("stage", ["development", "confirmation", "final"])
def test_selection_cannot_overlap_any_other_input_hash(stage: str) -> None:
    p = independent_plan()
    other = {
        "development": p.dev_tasks,
        "confirmation": p.confirmation_tasks,
        "final": p.final_tasks,
    }[stage][0]
    selection = ReservedStudyTask.from_prompt(other.prompt, "selection")
    with pytest.raises(StudyPlanError, match="overlap"):
        replace(p, selection_tasks=(selection,))


@pytest.mark.parametrize("stage", ["development", "confirmation", "final"])
@pytest.mark.parametrize("field", ["template_family", "cluster_id"])
def test_distinct_prompt_text_cannot_hide_cross_stage_family_or_cluster_leak(
    stage: str, field: str
) -> None:
    p = independent_plan()
    other = {
        "development": p.dev_tasks,
        "confirmation": p.confirmation_tasks,
        "final": p.final_tasks,
    }[stage][0].prompt
    selected = p.selection_tasks[0].prompt
    changed = replace(
        selected,
        **(
            {"metadata": {"template_family": other.metadata["template_family"]}}
            if field == "template_family"
            else {"cluster_id": other.cluster_id}
        ),
    )
    with pytest.raises(StudyPlanError, match="overlap"):
        replace(p, selection_tasks=(ReservedStudyTask.from_prompt(changed, "selection"),))


@pytest.mark.parametrize(
    "field,value",
    [
        ("selection_max_queries", None),
        ("selection_max_queries", 0),
        ("selection_max_queries", True),
        ("selection_max_compute_seconds", None),
        ("selection_max_compute_seconds", float("nan")),
        ("selection_max_compute_seconds", float("inf")),
        ("selection_max_compute_seconds", 0),
        ("selection_max_compute_seconds", True),
    ],
)
def test_selection_requires_separate_finite_explicit_allowance(field: str, value: Any) -> None:
    with pytest.raises(StudyPlanError, match="budget"):
        independent_plan(**{field: value})


def test_selection_hash_role_duplicate_and_missing_family_guards() -> None:
    p = independent_plan()
    t = p.selection_tasks[0]
    for changed in (replace(t, task_id="0" * 64), replace(t, role="development")):
        with pytest.raises(StudyPlanError, match="role or input hash"):
            replace(p, selection_tasks=(changed,))
    with pytest.raises(StudyPlanError, match="duplicate"):
        replace(p, selection_tasks=(t, t))
    with pytest.raises(StudyPlanError, match="template family"):
        replace(
            p,
            selection_tasks=(
                ReservedStudyTask.from_prompt(replace(t.prompt, metadata={}), "selection"),
            ),
        )
    with pytest.raises(StudyPlanError, match="ReservedStudyTask"):
        replace(p, selection_tasks=(SearchTask.from_prompt(t.prompt, "confirmation"),))


def test_reserved_task_cannot_enter_existing_queryledger_search_scope() -> None:
    p = independent_plan()
    with pytest.raises(SplitViolation, match="development"):
        QueryLedger(
            p.declaration,
            p.selection_tasks,
            method=ss.BLACKBOX_LATENCY_SEARCH_METHOD,
            tokenizer=word_tokens,
        )
    with pytest.raises(StudyPlanError, match="role must"):
        ReservedStudyTask.from_prompt(p.dev_tasks[0].prompt, "development")


def test_reserved_template_metadata_mutation_caught_before_serialization() -> None:
    p = independent_plan()
    p.selection_tasks[0].prompt.metadata["template_family"] = p.dev_tasks[0].prompt.metadata[
        "template_family"
    ]
    with pytest.raises(StudyPlanError, match="overlap"):
        p.to_dict()


def test_legacy_automatic_confirmation_refuses_selection_plan_before_io_or_oracle(tmp_path) -> None:
    p = independent_plan()

    def should_not_run() -> ConditionOracles:
        pytest.fail("oracle queried before independent selection")

    output = tmp_path / "evidence"
    with pytest.raises(StudyPlanError, match="legacy automatic confirmation"):
        run_study(p, should_not_run, tokenizer=word_tokens, evidence_dir=output)
    assert not output.exists()


def test_saved_legacy_trace_cannot_be_relabelled_as_independent_selection() -> None:
    result = run_study(plan(max_candidates=1), slower_spec_oracles, tokenizer=word_tokens)
    result["plan"]["selection_task_ids"] = list(independent_plan().selection_task_ids)
    with pytest.raises(TraceMismatchError, match="cannot attest independent selection"):
        verify_study_trace(result)


def test_quarantined_selection_and_final_tasks_rejected() -> None:
    p = independent_plan()
    for field in ("selection_tasks", "final_tasks"):
        task = getattr(p, field)[0]
        changed = replace(
            task, prompt=replace(task.prompt, split=next(iter(ss.QUARANTINED_SPLIT_LABELS)))
        )
        with pytest.raises(StudyPlanError, match="quarantined"):
            replace(p, **{field: (changed,)})
