"""Warmup exclusion, recording-mode guards and complete-pair timing contrasts."""

import math

import pytest

from specdec_robustness.metrics.timing import (
    INTERPRETATION,
    TimedRequest,
    paired_wall_difference,
    steady_state,
    summarize,
)


def request(condition, prompt, order, wall, *, process="p1", tokens=10, mode="full_recording",
            server=None):
    return TimedRequest(
        condition=condition, prompt_id=prompt, process_id=process, order=order,
        client_wall_s=wall, completion_tokens=tokens, recording_mode=mode, server_e2e_s=server,
    )


def two_condition_run(mode="full_recording"):
    rows = []
    for condition, process, base in (("target_only", "t", 1.0), ("speculative", "s", 0.5)):
        rows.append(request(condition, "warm", 0, 30.0, process=process, mode=mode))
        for index, prompt in enumerate(("a", "b", "c", "d")):
            rows.append(request(
                condition, prompt, index + 1, base + index * 0.1, process=process, mode=mode,
                tokens=20, server=base + index * 0.1 - 0.05,
            ))
    return rows


@pytest.mark.parametrize("field,value", [
    ("condition", ""), ("order", -1), ("order", True), ("client_wall_s", math.nan),
    ("client_wall_s", -1.0), ("completion_tokens", 0), ("completion_tokens", 2.0),
    ("recording_mode", " "), ("server_e2e_s", math.inf),
])
def test_request_fields_are_validated(field, value):
    fields = dict(condition="c", prompt_id="p", process_id="x", order=0, client_wall_s=1.0,
                  completion_tokens=1, recording_mode="none", server_e2e_s=None)
    fields[field] = value
    with pytest.raises(ValueError):
        TimedRequest(**fields)


def test_warmup_is_dropped_per_process_not_globally():
    rows = [request("c", "w1", 0, 9.0, process="p1"), request("c", "a", 1, 1.0, process="p1"),
            request("c", "w2", 0, 9.0, process="p2"), request("c", "b", 1, 1.0, process="p2")]
    kept = steady_state(rows, warmup_requests=1)
    assert [(r.process_id, r.prompt_id) for r in kept] == [("p1", "a"), ("p2", "b")]
    assert len(steady_state(rows, warmup_requests=0)) == 4


@pytest.mark.parametrize("warmup", [2, 5])
def test_process_without_steady_state_request_is_an_error(warmup):
    rows = [request("c", "w", 0, 9.0), request("c", "a", 1, 1.0)]
    with pytest.raises(ValueError, match="no request after the declared warmup"):
        steady_state(rows, warmup_requests=warmup)


def test_order_gaps_duplicates_and_mixed_recording_modes_are_rejected():
    with pytest.raises(ValueError, match="gap"):
        steady_state([request("c", "a", 0, 1.0), request("c", "b", 2, 1.0)], warmup_requests=0)
    with pytest.raises(ValueError, match="duplicate order"):
        steady_state([request("c", "a", 0, 1.0), request("c", "b", 0, 1.0)], warmup_requests=0)
    mixed = [request("c", "a", 0, 1.0, mode="none"), request("c", "b", 1, 1.0, mode="full")]
    with pytest.raises(ValueError, match="mix recording modes"):
        steady_state(mixed, warmup_requests=0)
    with pytest.raises(ValueError):
        steady_state([], warmup_requests=0)
    with pytest.raises(ValueError, match="warmup_requests"):
        steady_state([request("c", "a", 0, 1.0)], warmup_requests=-1)


def test_summary_reports_exclusions_mode_and_rates_without_warmup_contamination():
    summary = summarize(two_condition_run(), warmup_requests=1, n_resamples=200)
    assert set(summary) == {"speculative", "target_only"}
    target = summary["target_only"]
    assert target.n == 4 and target.excluded_warmup == 1 and target.processes == 1
    assert target.recording_mode == "full_recording" and target.warmup_requests == 1
    assert target.median_client_wall_s == pytest.approx(1.15)
    assert target.mean_client_wall_s.mean == pytest.approx(1.15)
    assert target.mean_client_wall_s.n == 4
    assert target.mean_completion_tokens == 20
    assert target.tokens_per_client_second == pytest.approx(80 / 4.6)
    assert target.mean_server_e2e_s == pytest.approx(1.10)
    assert target.interpretation == INTERPRETATION
    assert target.to_dict()["mean_client_wall_s"]["n"] == 4
    assert summary["speculative"].median_client_wall_s == pytest.approx(0.65)


def test_summary_leaves_server_time_unknown_when_any_request_lacks_it():
    rows = [request("c", "w", 0, 5.0), request("c", "a", 1, 1.0, server=0.9),
            request("c", "b", 2, 1.0, server=None)]
    assert summarize(rows, warmup_requests=1, n_resamples=50)["c"].mean_server_e2e_s is None


def test_condition_with_only_warmup_requests_is_an_error():
    rows = [request("c", "w", 0, 5.0, process="y"), request("c", "a", 1, 1.0, process="y"),
            request("other", "w", 0, 5.0, process="x"), request("other", "z", 1, 1.0, process="x")]
    assert set(summarize(rows, warmup_requests=1, n_resamples=50)) == {"c", "other"}
    rows[-1] = request("c", "z", 1, 1.0, process="x")
    with pytest.raises(ValueError, match="condition other has no steady-state request"):
        summarize(rows, warmup_requests=1, n_resamples=50)


def test_paired_difference_uses_complete_steady_state_pairs_only():
    ci = paired_wall_difference(
        two_condition_run(), candidate="speculative", reference="target_only",
        warmup_requests=1, n_resamples=200,
    )
    assert ci.mean == pytest.approx(-0.5)
    assert ci.n == 4 and ci.low <= ci.mean <= ci.high
    rows = two_condition_run()
    with pytest.raises(ValueError, match="incomplete pairs for prompts: d"):
        paired_wall_difference(
            rows[:-1], candidate="speculative", reference="target_only", warmup_requests=1,
            n_resamples=50,
        )
    rows.append(request("speculative", "a", 5, 0.4, process="s", tokens=20))
    with pytest.raises(ValueError, match="more than one steady-state speculative request"):
        paired_wall_difference(
            rows, candidate="speculative", reference="target_only", warmup_requests=1,
            n_resamples=50,
        )
    with pytest.raises(ValueError, match="must differ"):
        paired_wall_difference(
            rows, candidate="speculative", reference="speculative", warmup_requests=1,
        )
    with pytest.raises(ValueError, match="both conditions need"):
        paired_wall_difference(
            rows, candidate="missing", reference="target_only", warmup_requests=1,
        )


def test_warmup_request_cannot_leak_into_a_pair():
    rows = [request("target_only", "a", 0, 40.0, process="t"),
            request("target_only", "b", 1, 1.0, process="t"),
            request("speculative", "a", 0, 40.0, process="s"),
            request("speculative", "b", 1, 0.5, process="s")]
    ci = paired_wall_difference(
        rows, candidate="speculative", reference="target_only", warmup_requests=0,
        n_resamples=50,
    )
    assert ci.n == 2
    with pytest.raises(ValueError, match="at least two independent pairs"):
        paired_wall_difference(
            rows, candidate="speculative", reference="target_only", warmup_requests=1,
            n_resamples=50,
        )
