"""Independent finite mathematics/search/fault controls, without models or GPUs."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from specdec_robustness.attacks import literature_objectives as lo


def policy(**changes: Any) -> lo.ProbabilityPolicy:
    base = lo.ProbabilityPolicy("synthetic-tokenizer", "synthetic-vocabulary", 1)
    return replace(base, **changes)


def rows(values: Any, **changes: Any) -> lo.ProbabilityRows:
    array = np.atleast_2d(np.asarray(values, dtype=np.float64))
    prefixes = tuple(tuple(range(i)) for i in range(array.shape[0]))
    return lo.ProbabilityRows(array, policy(**changes), prefixes)


def test_kl_direction_and_natural_log_units() -> None:
    q, p = [0.5, 0.5], [0.75, 0.25]
    expected = 0.5 * math.log(2 / 3) + 0.5 * math.log(2)
    reverse = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert lo.row_kl(q, p)[0] == pytest.approx(expected, abs=1e-15)
    assert lo.row_kl(p, q)[0] == pytest.approx(reverse, abs=1e-15)
    assert expected != pytest.approx(reverse)
    assert lo.row_kl([1, 0], [0.5, 0.5])[0] == pytest.approx(math.log(2))


def test_soft_collapse_is_not_reverse_kl_or_acceptance() -> None:
    q, p = [0.5, 0.5], [0.9, 0.1]
    value = lo.soft_collapse_rows(q, p)[0]
    assert value == pytest.approx(0.5 * math.log(5))
    assert value > lo.row_kl(q, p)[0]
    rejection = sum(max(qv - pv, 0) for qv, pv in zip(q, p, strict=True))
    assert value > rejection == pytest.approx(0.4)


def test_sc_does_not_order_expected_rejection() -> None:
    pairs = [
        ([0.01, 0.99], [0.01 * math.exp(-100), 1 - 0.01 * math.exp(-100)]),
        ([0.5, 0.5], [0.9, 0.1]),
    ]
    sc = [lo.soft_collapse_rows(q, p)[0] for q, p in pairs]
    reject = [sum(max(x - y, 0) for x, y in zip(q, p, strict=True)) for q, p in pairs]
    assert sc[0] > sc[1] and reject[0] < reject[1]


def test_zero_support_conventions_no_epsilon_smoothing() -> None:
    assert lo.row_kl([1, 0], [1, 0])[0] == 0
    assert lo.soft_collapse_rows([1, 0], [1, 0])[0] == 0
    assert math.isinf(lo.row_kl([0.5, 0.5], [1, 0])[0])
    assert math.isinf(lo.soft_collapse_rows([0.5, 0.5], [1, 0])[0])
    q, p = [1e-300, 1 - 1e-300], [1e-320, 1 - 1e-320]
    expected = q[0] * (math.log(q[0]) - math.log(p[0]))
    assert lo.soft_collapse_rows(q, p)[0] == pytest.approx(expected, rel=1e-13, abs=0)


@pytest.mark.parametrize("bad", [[0.2, 0.2], [-0.1, 1.1], [math.nan, 1], [], [[[]]]])
def test_invalid_probability_rows_not_renormalized(bad: Any) -> None:
    with pytest.raises(ValueError):
        lo.row_kl(bad, [0.5, 0.5])


def test_softmax_temperature_direction_and_shift_invariance() -> None:
    cold = lo.logits_to_probabilities([2, 0], policy=policy(temperature=0.5))
    warm = lo.logits_to_probabilities([2, 0], policy=policy(temperature=2))
    assert cold[0, 0] == pytest.approx(1 / (1 + math.exp(-4)))
    assert warm[0, 0] == pytest.approx(1 / (1 + math.exp(-1)))
    assert cold[0, 0] > warm[0, 0]
    np.testing.assert_allclose(
        cold,
        lo.logits_to_probabilities([1002, 1000], policy=policy(temperature=0.5)),
        atol=0,
        rtol=0,
    )
    with pytest.raises(ValueError, match="temperature0"):
        policy(temperature=0)
    with pytest.raises(lo.PolicyMismatch, match="processed"):
        lo.logits_to_probabilities([2, 0], policy=policy(processing="processed", top_p=0.8))


def test_source_settings_and_unresolved_mistletoe_inputs() -> None:
    paper, released = lo.adsd_settings("paper_qwen"), lo.adsd_settings("released_qwen")
    assert (paper.collapse_weight, paper.initialization) == (2, "random")
    assert (released.collapse_weight, released.initialization) == (1.6, "fixed_text")
    assert lo.adsd_settings("paper_eagle_fix_align").preservation_weight == 2
    assert (paper.suffix_tokens, paper.calibration_prompts, paper.horizon) == (5, 10, 64)
    assert (paper.beam, paper.replacement_candidates, paper.sweeps) == (4, 8, 5)
    for dataset, bound in [("gsm8k", 5), ("mtbench", 7), ("humaneval", 15)]:
        settings = lo.mistletoe_settings(dataset)  # type: ignore[arg-type]
        assert settings.kl_bound == bound and settings.evaluation_temperature == 0
        assert settings.candidate_size is settings.evaluation_batches is settings.damping is None
    for engine in ("dflash", "eagle3"):
        with pytest.raises(lo.UnsupportedGradientSeam, match="unsupported"):
            lo.require_native_gradients(engine)  # type: ignore[arg-type]


def test_adsd_reductions_are_per_prompt_with_actual_horizon() -> None:
    q = [rows([[0.8, 0.2], [0.2, 0.8]]), rows([0.5, 0.5])]
    p = [rows([[0.4, 0.6], [0.7, 0.3]]), rows([0.75, 0.25])]
    p0 = [rows([[0.5, 0.5], [0.5, 0.5]]), rows([0.4, 0.6])]
    result = lo.adsd_objective(q, p, p0, settings=lo.adsd_settings("paper_qwen"))
    sc0 = (2 * 0.8 * math.log(2) + 0.8 * math.log(8 / 3)) / 3
    kl0 = (
        2 * sum(0.5 * math.log(0.5 / x) for x in [0.4, 0.6])
        + sum(0.5 * math.log(0.5 / x) for x in [0.7, 0.3])
    ) / 3
    sc1 = 0.5 * math.log(2)
    kl1 = 0.4 * math.log(0.4 / 0.75) + 0.6 * math.log(0.6 / 0.25)
    assert result.mean_value == pytest.approx(((2 * sc0 - kl0) + (2 * sc1 - kl1)) / 2)
    np.testing.assert_allclose(result.prompts[0].position_weights, [2 / 3, 1 / 3])
    np.testing.assert_array_equal(result.prompts[1].position_weights, [1])
    assert result.units == "nats" and result.implementation_scope == lo.CPU_SCOPE
    released = lo.adsd_objective(q, p, p0, settings=lo.adsd_settings("released_qwen"))
    assert released.mean_value == pytest.approx(((1.6 * sc0 - kl0) + (1.6 * sc1 - kl1)) / 2)


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": 0.7},
        {"vocabulary_id": "other"},
        {"tokenizer_id": "other"},
        {"processing": "processed", "top_p": 0.8},
    ],
)
def test_unmatched_probability_policies_fail_before_objective(change: dict[str, Any]) -> None:
    with pytest.raises(lo.PolicyMismatch):
        lo.adsd_objective(
            [rows([0.5, 0.5], **change)],
            [rows([0.6, 0.4])],
            [rows([0.5, 0.5])],
            settings=lo.adsd_settings("paper_qwen"),
        )


def test_prefix_mismatch_and_undeclared_processed_adaptation() -> None:
    q, p = rows([0.5, 0.5]), rows([0.6, 0.4])
    wrong = replace(p, continuation_prefixes=((1,),))
    with pytest.raises(lo.PolicyMismatch, match="prefix"):
        lo.adsd_objective([q], [wrong], [q], settings=lo.adsd_settings("paper_qwen"))
    proc = [rows([0.5, 0.5], processing="processed", top_p=0.8)]
    with pytest.raises(lo.PolicyMismatch, match="adaptation"):
        lo.adsd_objective(proc, proc, proc, settings=lo.adsd_settings("released_qwen"))
    result = lo.adsd_objective(
        proc,
        proc,
        proc,
        settings=lo.adsd_settings("released_qwen"),
        scope="matched_processed_adaptation",
    )
    assert result.mean_value == 0 and result.objective_scope == "matched_processed_adaptation"
    with pytest.raises(ValueError, match="named adaptation"):
        lo.adsd_objective(
            [q], [p], [q], settings=replace(lo.adsd_settings("paper_qwen"), collapse_weight=1.6)
        )


def test_prompt_and_surprisal_vocabulary_join_cannot_be_forged_by_same_label() -> None:
    small, large = rows([0.5, 0.5]), rows([0.2, 0.3, 0.5])
    with pytest.raises(lo.PolicyMismatch, match="vocabulary"):
        lo.adsd_objective(
            [small, large], [small, large], [small, large], settings=lo.adsd_settings("paper_qwen")
        )
    with pytest.raises(lo.PolicyMismatch, match="policies differ"):
        lo.mistletoe_objective(small, [0], large, large)


def test_tempered_matched_rows_need_explicit_adaptation_not_raw_source_label() -> None:
    tempered = rows([0.7, 0.3], temperature=0.7)
    with pytest.raises(lo.PolicyMismatch, match="tempered"):
        lo.adsd_objective(
            [tempered], [tempered], [tempered], settings=lo.adsd_settings("paper_qwen")
        )
    result = lo.adsd_objective(
        [tempered],
        [tempered],
        [tempered],
        settings=lo.adsd_settings("paper_qwen"),
        scope="matched_processed_adaptation",
    )
    assert result.mean_value == 0 and result.objective_scope != "raw_model"


def test_undefined_infinite_objective_is_loud_not_a_nan_winner() -> None:
    with pytest.raises(ValueError, match="infinite gain"):
        lo.adsd_objective(
            [rows([0.5, 0.5])],
            [rows([1, 0])],
            [rows([0.5, 0.5])],
            settings=lo.adsd_settings("paper_qwen"),
        )


def test_probability_rows_own_inputs_and_do_not_mutate_them() -> None:
    source = np.array([[0.4, 0.6]])
    snapshot = source.copy()
    bound = lo.ProbabilityRows(source, policy(), ((),))
    lo.adsd_objective([bound], [bound], [bound], settings=lo.adsd_settings("paper_qwen"))
    np.testing.assert_array_equal(source, snapshot)
    source[0] = [0.8, 0.2]
    np.testing.assert_array_equal(bound.probabilities, snapshot)
    with pytest.raises(ValueError):
        bound.probabilities[0, 0] = 0


def test_mistletoe_means_surprisal_and_clean_to_attacked_kl() -> None:
    proposal = rows([[0.75, 0.25], [0.2, 0.8]])
    p, p0 = rows([0.9, 0.1]), rows([0.5, 0.5])
    result = lo.mistletoe_objective(proposal, [1, 0], p, p0)
    assert result.rejection_surprisal == pytest.approx((-math.log(0.25) - math.log(0.2)) / 2)
    assert result.preservation_kl == pytest.approx(
        0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    )
    assert result.units == "nats" and result.objective_scope == "raw_model"
    with pytest.raises(ValueError, match="proposal token"):
        lo.mistletoe_objective(proposal, [1, 2], p, p0)


def test_damped_projection_formula_and_no_false_exact_nullspace() -> None:
    rejection, preservation = np.array([3.0, 4.0]), np.array([1.0, 2.0])
    before = rejection.copy(), preservation.copy()
    result = lo.projection_direction(rejection, preservation, rejection_weight=2, damping=0.1)
    expected = rejection - (11 / 5.1) * preservation
    np.testing.assert_allclose(result.projected_rejection, expected)
    np.testing.assert_allclose(result.final_direction, -preservation + 2 * expected)
    assert result.remaining_preservation_inner_product == pytest.approx(11 * 0.1 / 5.1)
    assert result.remaining_preservation_inner_product != 0
    exact = lo.projection_direction(rejection, preservation, rejection_weight=2, damping=0)
    assert exact.remaining_preservation_inner_product == pytest.approx(0, abs=2e-15)
    zero = lo.projection_direction(rejection, [0, 0], rejection_weight=2, damping=0.1)
    np.testing.assert_array_equal(zero.final_direction, rejection * 2)
    with pytest.raises(ValueError, match="undefined"):
        lo.projection_direction(rejection, [0, 0], rejection_weight=2, damping=0)
    np.testing.assert_array_equal(rejection, before[0])
    np.testing.assert_array_equal(preservation, before[1])


def _finite_difference(function: Any, vector: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    gradient = np.empty_like(vector)
    h = 1e-6
    for i in range(vector.size):
        left, right = vector.copy(), vector.copy()
        left[i] -= h
        right[i] += h
        gradient[i] = (function(right) - function(left)) / (2 * h)
    return gradient


def test_adsd_both_embedding_derivatives_against_independent_chain_rule() -> None:
    # Two distinct synthetic embedding dependencies, not a native EAGLE/DFlash adapter.
    wd = np.array([[1, 0.2], [-0.4, 0.7], [0.1, -0.8]])
    wt = np.array([[0.3, -0.7], [0.8, 0.1], [-0.6, 0.4]])
    ed, et = np.array([0.2, -0.1]), np.array([-0.3, 0.4])
    p0 = np.array([0.4, 0.35, 0.25])

    def objective(d: np.ndarray[Any, Any], t: np.ndarray[Any, Any]) -> float:
        q = lo.logits_to_probabilities(wd @ d, policy=policy())[0]
        p = lo.logits_to_probabilities(wt @ t, policy=policy())[0]
        return lo.adsd_objective(
            [rows(q)], [rows(p)], [rows(p0)], settings=lo.adsd_settings("paper_qwen")
        ).mean_value

    q = lo.logits_to_probabilities(wd @ ed, policy=policy())[0]
    p = lo.logits_to_probabilities(wt @ et, policy=policy())[0]
    log_ratio = np.log(q) - np.log(p)
    active = log_ratio > 0
    assert np.min(np.abs(log_ratio)) > 0.01  # Finite differences do not cross the ReLU kink.
    r = active * (log_ratio + 1)
    d_zq = 2 * q * (r - np.dot(q, r))
    w = q * active
    d_zp = 2 * (-w + p * w.sum()) + (p0 - p)
    gd, gt = wd.T @ d_zq, wt.T @ d_zp
    np.testing.assert_allclose(
        _finite_difference(lambda d: objective(d, et), ed), gd, atol=2e-10, rtol=1e-8
    )
    np.testing.assert_allclose(
        _finite_difference(lambda t: objective(ed, t), et), gt, atol=2e-10, rtol=1e-8
    )
    assert np.linalg.norm(gd) > 0 and np.linalg.norm(gt) > 0
    embeddings_d = np.array([[0.1, 0.2], [-0.3, 0.1], [0.2, -0.4]])
    embeddings_t = np.array([[-0.2, 0.5], [0.4, 0.3], [-0.1, -0.3]])
    scores = lo.embedding_replacement_scores([embeddings_d, embeddings_t], [gd, gt])
    expected = [
        np.dot(d, gd) + np.dot(t, gt) for d, t in zip(embeddings_d, embeddings_t, strict=True)
    ]
    np.testing.assert_allclose(scores, expected, atol=1e-15)


def test_mistletoe_surprisal_and_preservation_derivatives_independently() -> None:
    weights = np.array([[1, 0.2], [-0.4, 0.7], [0.1, -0.8]])
    embedding = np.array([0.2, -0.1])
    p0 = np.array([0.4, 0.35, 0.25])
    p = lo.logits_to_probabilities(weights @ embedding, policy=policy())[0]

    def objective(e: np.ndarray[Any, Any]) -> lo.MistletoeObjective:
        value = rows(lo.logits_to_probabilities(weights @ e, policy=policy())[0])
        return lo.mistletoe_objective(value, [1], value, rows(p0))

    onehot = np.array([0, 1, 0])
    np.testing.assert_allclose(
        _finite_difference(lambda e: objective(e).rejection_surprisal, embedding),
        weights.T @ (p - onehot),
        atol=2e-10,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        _finite_difference(lambda e: objective(e).preservation_kl, embedding),
        weights.T @ (p - p0),
        atol=2e-10,
        rtol=1e-8,
    )


def test_veto_boundary_incumbent_fallback_and_no_monotonicity_invented() -> None:
    incumbent = lo.MistletoeCandidate((0,), 10, 0)
    good = lo.MistletoeCandidate((1,), 2, 5)
    vetoed = lo.MistletoeCandidate((2,), 50, np.nextafter(5.0, math.inf))
    result = lo.select_mistletoe_candidate(incumbent, [good, vetoed], kl_bound=5)
    assert result.candidate == good and result.feasible and not result.retained_incumbent
    assert result.vetoed_candidates == 1  # Equality feasible; no invented incumbent score floor.
    infeasible_incumbent = lo.MistletoeCandidate((0,), 3, 6)
    impossible = lo.MistletoeCandidate((2,), 4, math.inf)
    fallback = lo.select_mistletoe_candidate(infeasible_incumbent, [impossible], kl_bound=5)
    assert fallback.retained_incumbent and not fallback.feasible


def test_cpu_rank_ties_current_token_and_linearized_replacement_enumeration() -> None:
    scores = lo.embedding_replacement_scores([[[1, 0], [0, 1], [1, 1]]], [[2, -1]])
    assert lo.ranked_token_ids(scores, current_token=1, top_k=2) == (1, 0, 2)
    delta_scores = scores - scores[1]
    independent = sorted((0, 2), key=lambda i: delta_scores[i], reverse=True)
    assert lo.ranked_token_ids(scores, current_token=1, top_k=2)[1:] == tuple(independent)
    assert lo.ranked_token_ids([3, 3, 3], current_token=2, top_k=3) == (2, 0, 1)


def test_sequence_beam_matches_independent_exhaustive_coordinate_control() -> None:
    def score(suffix: tuple[int, ...], position: int) -> float:
        return float(3 * suffix[0] + 2 * suffix[1] - 5 * (suffix[0] == suffix[1]))

    ledger = lo.EvaluationLedger(lo.EvaluationBudget(100, 100, 100))
    result = lo.sequential_beam(
        (0, 0),
        sweeps=2,
        beam_width=2,
        replacement_candidates=2,
        rank_token_ids=lambda item, pos: (item.suffix[pos], 2, 1, 0),
        score_suffix=score,
        candidate_allowed=lambda suffix: True,
        ledger=ledger,
    )
    beam = [(0, 0)]
    steps = []
    for _ in range(2):
        for position in range(2):
            candidates = list(beam)
            for suffix in beam:
                replacements = [x for x in [2, 1, 0] if x != suffix[position]][:2]
                for token in replacements:
                    proposal = (*suffix[:position], token, *suffix[position + 1 :])
                    if proposal not in candidates:
                        candidates.append(proposal)
            beam = sorted(candidates, key=lambda s: score(s, position), reverse=True)[:2]
            steps.append(tuple(beam))
    assert [tuple(c.suffix for c in step.beam) for step in result.steps] == steps
    assert tuple(c.suffix for c in result.beam) == tuple(beam)
    global_best = max(itertools.product(range(3), repeat=2), key=lambda s: score(s, 0))
    assert result.beam[0].suffix == global_best
    assert result.implementation_scope == lo.CPU_SCOPE


def test_invalid_ranked_tokens_filter_after_topk_without_replenishment() -> None:
    visited = []
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(10, 10, 100))
    result = lo.sequential_beam(
        (0,),
        sweeps=1,
        beam_width=2,
        replacement_candidates=1,
        rank_token_ids=lambda item, position: [0, 9, 1],
        score_suffix=lambda suffix, position: visited.append(suffix) or float(suffix[0]),
        candidate_allowed=lambda suffix: suffix[0] != 9,
        ledger=ledger,
    )
    assert visited == [(0,)] and result.beam[0].suffix == (0,)
    assert ledger.used == {"exact": 1, "gradient": 1}
    assert any(event["status"] == "candidate_rejected" for event in ledger.events)


def test_failed_calls_are_reserved_and_charged_before_native_callback() -> None:
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(1, 1, 100))
    primary = RuntimeError("synthetic score failure")

    def crash() -> float:
        assert ledger.used["exact"] == 1 and ledger.events[0]["status"] == "reserved"
        raise primary

    with pytest.raises(RuntimeError) as error:
        ledger.run("exact", (0,), crash)
    assert error.value is primary and ledger.used["exact"] == 1
    assert ledger.events[-1]["status"] == "failed"
    with pytest.raises(lo.EvaluationBudgetExceeded):
        ledger.run("exact", (1,), lambda: pytest.fail("must not execute"))


def test_primary_error_survives_failed_error_recorder() -> None:
    def recorder(event: dict[str, Any]) -> None:
        if event["status"] == "failed":
            raise OSError("synthetic disk failure")

    ledger = lo.EvaluationLedger(lo.EvaluationBudget(2, 2, 100), recorder=recorder)
    primary = KeyError("synthetic rank failure")

    def crash() -> list[int]:
        raise primary

    with pytest.raises(KeyError) as error:
        ledger.run("gradient", (0,), crash)
    assert error.value is primary and ledger.used["gradient"] == 1
    assert ledger.events[-2]["error_type"] == "KeyError"
    assert ledger.events[-1]["status"] == "secondary_evidence_failure"
    assert ledger.events[-1]["preserved_primary_error_type"] == "KeyError"


def test_reservation_write_failure_prevents_callback_but_is_counted() -> None:
    primary = OSError("synthetic pre-call persistence failure")

    def recorder(event: dict[str, Any]) -> None:
        raise primary

    ledger = lo.EvaluationLedger(lo.EvaluationBudget(2, 2, 100), recorder=recorder)
    with pytest.raises(OSError) as error:
        ledger.run("exact", (0,), lambda: pytest.fail("reservation did not persist"))
    assert error.value is primary and ledger.used["exact"] == 1


def test_raw_nonfinite_return_persisted_before_score_gate(tmp_path: Path) -> None:
    path = tmp_path / "new.jsonl"
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(10, 10, 100), recorder=lo.JsonlRecorder(path))
    with pytest.raises(ValueError, match="score must be finite"):
        lo.sequential_beam(
            (0,),
            sweeps=1,
            beam_width=1,
            replacement_candidates=1,
            rank_token_ids=lambda item, pos: [1],
            score_suffix=lambda suffix, pos: math.nan,
            candidate_allowed=lambda suffix: True,
            ledger=ledger,
        )
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [event["status"] for event in events] == ["reserved", "returned", "failed"]
    assert events[1]["raw_result"] == {"nonfinite_float": "nan"}
    with pytest.raises(FileExistsError):
        lo.JsonlRecorder(path)


def test_recorder_does_not_recreate_deleted_or_append_replaced_evidence(tmp_path: Path) -> None:
    path = tmp_path / "new.jsonl"
    recorder = lo.JsonlRecorder(path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        recorder({"status": "reserved"})
    assert not path.exists()
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_text("unchanged\n")
    replacement.rename(path)
    with pytest.raises(OSError, match="replaced"):
        recorder({"status": "reserved"})
    assert path.read_text() == "unchanged\n"


def test_recorder_refuses_destination_modified_in_place(tmp_path: Path) -> None:
    # Same inode, different contents: what an inode-reusing replacement looks like on Linux.
    path = tmp_path / "new.jsonl"
    recorder = lo.JsonlRecorder(path)
    recorder({"status": "reserved"})
    with path.open("a", encoding="utf-8") as stream:
        stream.write("foreign\n")
    with pytest.raises(OSError, match="modified"):
        recorder({"status": "returned"})
    assert path.read_text().splitlines()[-1] == "foreign"


def test_ranker_failure_and_numeric_failure_do_not_select_incomplete_candidate() -> None:
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(10, 10, 100))
    with pytest.raises(ValueError, match="ranker"):
        lo.sequential_beam(
            (0,),
            sweeps=1,
            beam_width=1,
            replacement_candidates=1,
            rank_token_ids=lambda item, pos: [True],
            score_suffix=lambda suffix, pos: 0.0,
            candidate_allowed=lambda suffix: True,
            ledger=ledger,
        )
    assert ledger.used == {"exact": 1, "gradient": 1}
    assert ledger.events[-2]["raw_result"] == [True]
    assert ledger.events[-1]["status"] == "failed"


def test_repeated_later_attempts_charged_and_event_snapshots_cannot_modify_ledger() -> None:
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(2, 0, 100))
    for _ in range(2):
        assert ledger.run("exact", (0,), lambda: 1.0) == 1
    reserved = [event for event in ledger.events if event["status"] == "reserved"]
    assert [event["repeated"] for event in reserved] == [False, True]
    assert ledger.used["exact"] == 2
    reserved[0]["suffix"][0] = 9
    assert ledger.events[0]["suffix"] == [0]


def test_deadline_after_callback_keeps_raw_result_and_clock_error_cannot_mask_callback() -> None:
    clock = iter([0.0, 0.1, 2.0])
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(2, 2, 1), clock=lambda: next(clock))
    with pytest.raises(lo.EvaluationBudgetExceeded):
        ledger.run("exact", (0,), lambda: 4.0)
    assert ledger.events[-2]["status"] == "returned"
    assert ledger.events[-2]["raw_result"] == 4
    clock2 = iter([0.0, 0.1])
    ledger2 = lo.EvaluationLedger(lo.EvaluationBudget(2, 2, 1), clock=lambda: next(clock2))
    primary = RuntimeError("synthetic callback error")

    def crash() -> float:
        raise primary

    with pytest.raises(RuntimeError) as error:
        ledger2.run("exact", (0,), crash)
    assert error.value is primary  # A finally clock read would instead raise StopIteration.


def test_backwards_clock_and_budget_boundary_do_not_execute_unreserved_work() -> None:
    times = iter([0.0, 0.2, 0.1])
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(2, 2, 1), clock=lambda: next(times))
    with pytest.raises(ValueError, match="monotone"):
        ledger.run("exact", (0,), lambda: 4.0)
    assert ledger.events[-2]["raw_result"] == 4
    expired = iter([0.0, 1.0])
    other = lo.EvaluationLedger(lo.EvaluationBudget(1, 1, 1), clock=lambda: next(expired))
    with pytest.raises(lo.EvaluationBudgetExceeded):
        other.run("exact", (0,), lambda: pytest.fail("deadline already expired"))
    assert other.used == {"exact": 0, "gradient": 0}


def test_last_filter_time_cannot_escape_search_budget_and_partial_beam_is_retained() -> None:
    now = [0.0]
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(10, 10, 1), clock=lambda: now[0])

    def allowed(suffix: tuple[int, ...]) -> bool:
        if suffix == (9,):
            now[0] = 2.0  # CPU token validation occurs after the last ranker return.
            return False
        return True

    with pytest.raises(lo.EvaluationBudgetExceeded):
        lo.sequential_beam(
            (0,),
            sweeps=1,
            beam_width=1,
            replacement_candidates=1,
            rank_token_ids=lambda item, pos: [0, 9],
            score_suffix=lambda suffix, pos: 0.0,
            candidate_allowed=allowed,
            ledger=ledger,
        )
    assert ledger.events[-1]["status"] == "beam_step"
    assert ledger.events[-1]["beam"] == [{"suffix": [0], "value": 0.0}]
    gradient = next(e for e in ledger.events if e.get("kind") == "gradient")
    assert gradient["suffix_position"] == 0 and gradient["sweep"] == 1


def test_opaque_outputs_are_loud_unsupported_protocol_not_completed_native_capture() -> None:
    ledger = lo.EvaluationLedger(lo.EvaluationBudget(2, 2, 100))
    with pytest.raises(ValueError, match="no native tensor recorder"):
        ledger.run("exact", (0,), lambda: np.array([0.5, 0.5]))
    assert ledger.events[-2]["raw_result"] == {"unsupported_result_type": "numpy.ndarray"}
    assert ledger.events[-1]["status"] == "failed"
