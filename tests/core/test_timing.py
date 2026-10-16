"""Warmup exclusion, recording-mode guards and run-pair clustered timing contrasts."""

import json
import math

import pytest

from specdec_robustness.metrics.timing import (
    INTERPRETATION,
    TimedRequest,
    paired_wall_difference,
    post_warmup,
    summarize,
)


def request(
    condition,
    prompt,
    order,
    wall,
    *,
    pair="r1",
    process=None,
    tokens=10,
    mode="full_recording",
    server=None,
):
    return TimedRequest(
        condition=condition,
        prompt_id=prompt,
        run_pair=pair,
        process_id=process or f"{pair}-{condition}",
        order=order,
        client_wall_s=wall,
        completion_tokens=tokens,
        recording_mode=mode,
        server_e2e_s=server,
    )


def run_pair(pair, *, target_base=1.0, speculative_base=0.5, mode="full_recording"):
    rows = []
    for condition, base in (("target_only", target_base), ("speculative", speculative_base)):
        rows.append(request(condition, "warm", 0, 30.0, pair=pair, mode=mode))
        for index, prompt in enumerate(("a", "b", "c", "d")):
            rows.append(
                request(
                    condition,
                    prompt,
                    index + 1,
                    base + index * 0.1,
                    pair=pair,
                    mode=mode,
                    tokens=20,
                    server=base + index * 0.1 - 0.05,
                )
            )
    return rows


@pytest.mark.parametrize(
    "field,value",
    [
        ("condition", ""),
        ("run_pair", " "),
        ("order", -1),
        ("order", True),
        ("client_wall_s", math.nan),
        ("client_wall_s", -1.0),
        ("completion_tokens", 0),
        ("completion_tokens", 2.0),
        ("recording_mode", " "),
        ("server_e2e_s", math.inf),
    ],
)
def test_request_fields_are_validated(field, value):
    fields = dict(
        condition="c",
        prompt_id="p",
        run_pair="r",
        process_id="x",
        order=0,
        client_wall_s=1.0,
        completion_tokens=1,
        recording_mode="none",
        server_e2e_s=None,
    )
    fields[field] = value
    with pytest.raises(ValueError):
        TimedRequest(**fields)


def test_warmup_is_dropped_per_process_not_globally():
    rows = [
        request("c", "w1", 0, 9.0, process="p1"),
        request("c", "a", 1, 1.0, process="p1"),
        request("c", "w2", 0, 9.0, process="p2"),
        request("c", "b", 1, 1.0, process="p2"),
    ]
    kept = post_warmup(rows, warmup_requests=1)
    assert [(r.process_id, r.prompt_id) for r in kept] == [("p1", "a"), ("p2", "b")]
    assert len(post_warmup(rows, warmup_requests=0)) == 4


@pytest.mark.parametrize("warmup", [2, 5])
def test_process_without_post_warmup_request_is_an_error(warmup):
    rows = [request("c", "w", 0, 9.0), request("c", "a", 1, 1.0)]
    with pytest.raises(ValueError, match="no request after the declared warmup"):
        post_warmup(rows, warmup_requests=warmup)


def test_order_ownership_and_recording_mode_are_checked():
    with pytest.raises(ValueError, match="gap"):
        post_warmup([request("c", "a", 0, 1.0), request("c", "b", 2, 1.0)], warmup_requests=0)
    with pytest.raises(ValueError, match="duplicate order"):
        post_warmup([request("c", "a", 0, 1.0), request("c", "b", 0, 1.0)], warmup_requests=0)
    mixed = [request("c", "a", 0, 1.0, mode="none"), request("c", "b", 1, 1.0, mode="full")]
    with pytest.raises(ValueError, match="mix recording modes"):
        post_warmup(mixed, warmup_requests=0)
    shared = [request("c", "a", 0, 1.0, process="p"), request("d", "a", 1, 1.0, process="p")]
    with pytest.raises(ValueError, match="one condition in one run pair"):
        post_warmup(shared, warmup_requests=0)
    moved = [
        request("c", "a", 0, 1.0, process="p", pair="r1"),
        request("c", "b", 1, 1.0, process="p", pair="r2"),
    ]
    with pytest.raises(ValueError, match="one condition in one run pair"):
        post_warmup(moved, warmup_requests=0)
    with pytest.raises(ValueError):
        post_warmup([], warmup_requests=0)
    with pytest.raises(ValueError, match="warmup_requests"):
        post_warmup([request("c", "a", 0, 1.0)], warmup_requests=-1)


def test_summary_is_descriptive_and_reports_exclusions():
    summary = summarize(run_pair("r1"), warmup_requests=1)
    assert set(summary) == {"speculative", "target_only"}
    target = summary["target_only"]
    assert target.n_requests == 4 and target.excluded_warmup == 1
    assert target.processes == 1 and target.run_pairs == 1
    assert target.recording_mode == "full_recording" and target.warmup_requests == 1
    assert target.median_client_wall_s == pytest.approx(1.15)
    assert target.mean_client_wall_s == pytest.approx(1.15)
    assert (target.min_client_wall_s, target.max_client_wall_s) == pytest.approx((1.0, 1.3))
    assert target.mean_completion_tokens == 20
    assert target.tokens_per_client_second == pytest.approx(80 / 4.6)
    assert target.client_token_rate_status == "defined"
    assert target.mean_server_e2e_s == pytest.approx(1.10)
    assert target.interpretation == INTERPRETATION
    assert "does not establish steady state" in INTERPRETATION
    assert "ci" not in "".join(target.to_dict()).lower()
    assert summary["speculative"].median_client_wall_s == pytest.approx(0.65)


def test_summary_leaves_server_time_unknown_when_any_request_lacks_it():
    rows = [
        request("c", "w", 0, 5.0),
        request("c", "a", 1, 1.0, server=0.9),
        request("c", "b", 2, 1.0, server=None),
    ]
    assert summarize(rows, warmup_requests=1)["c"].mean_server_e2e_s is None


def test_zero_total_client_time_retains_observations_and_is_strict_json_safe():
    rows = [request("c", "a", 0, 0.0, tokens=2), request("c", "b", 1, 0.0, tokens=4)]
    summary = summarize(rows, warmup_requests=0)["c"]
    assert summary.n_requests == 2 and summary.excluded_warmup == 0
    assert summary.mean_completion_tokens == 3
    assert summary.mean_client_wall_s == summary.median_client_wall_s == 0.0
    assert summary.tokens_per_client_second is None
    assert summary.client_token_rate_status == "undefined_zero_total_wall_time"
    saved = json.loads(json.dumps(summary.to_dict(), allow_nan=False))
    assert saved["tokens_per_client_second"] is None and saved["n_requests"] == 2


def test_zero_time_row_is_not_dropped_from_a_defined_aggregate_rate():
    rows = [request("c", "a", 0, 0.0, tokens=2), request("c", "b", 1, 2.0, tokens=4)]
    summary = summarize(rows, warmup_requests=0)["c"]
    assert summary.n_requests == 2 and summary.tokens_per_client_second == 3.0
    assert summary.client_token_rate_status == "defined"


def test_unrepresentable_token_rate_is_unknown_and_strict_json_safe():
    summary = summarize([request("c", "a", 0, 1e-320)], warmup_requests=0)["c"]
    assert summary.n_requests == 1 and summary.tokens_per_client_second is None
    assert summary.client_token_rate_status == "not_representable_as_finite_float"
    json.dumps(summary.to_dict(), allow_nan=False)


def test_one_run_pair_gives_no_interval_however_many_prompts():
    """Regression: repeated prompts on one server pair must not become iid clusters."""
    rows = run_pair("only")
    for index in range(5, 40):
        for condition, wall in (("target_only", 1.0), ("speculative", 0.5)):
            rows.append(request(condition, f"extra{index}", index, wall, pair="only"))
    result = paired_wall_difference(
        rows,
        candidate="speculative",
        reference="target_only",
        warmup_requests=1,
    )
    assert result.n_run_pairs == 1 and result.n_prompt_pairs == 39
    assert result.interval is None
    assert result.interval_status == "not_estimable_fewer_than_two_run_pairs"
    assert result.mean_difference_s == pytest.approx(-0.5)
    assert result.run_pair_mean_differences_s == {"only": pytest.approx(-0.5)}
    assert result.to_dict()["interval"] is None


def test_interval_resamples_run_pairs_as_the_only_clusters():
    rows = (
        run_pair("r1") + run_pair("r2", speculative_base=0.7) + run_pair("r3", speculative_base=0.9)
    )
    result = paired_wall_difference(
        rows,
        candidate="speculative",
        reference="target_only",
        warmup_requests=1,
        n_resamples=400,
    )
    assert result.n_run_pairs == 3 and result.n_prompt_pairs == 12
    assert result.interval_status == "run_pair_cluster_bootstrap"
    assert result.interval is not None
    assert result.interval.n_clusters == 3 and result.interval.n == 12
    assert result.run_pair_mean_differences_s == pytest.approx({"r1": -0.5, "r2": -0.3, "r3": -0.1})
    assert result.mean_difference_s == pytest.approx(-0.3)
    # Resampling whole run pairs: every bootstrap mean is a mix of the three pair means.
    assert -0.5 - 1e-9 <= result.interval.low <= result.interval.high <= -0.1 + 1e-9


def test_incomplete_or_duplicate_pairs_are_errors():
    rows = run_pair("r1")
    with pytest.raises(ValueError, match="incomplete pairs in run pair r1 for prompts: d"):
        paired_wall_difference(
            rows[:-1],
            candidate="speculative",
            reference="target_only",
            warmup_requests=1,
        )
    rows.append(request("speculative", "a", 5, 0.4, pair="r1", tokens=20))
    with pytest.raises(ValueError, match="more than one post-warmup speculative request"):
        paired_wall_difference(
            rows,
            candidate="speculative",
            reference="target_only",
            warmup_requests=1,
        )
    lone = run_pair("r1") + [
        request("target_only", "w", 0, 3.0, pair="r2"),
        request("target_only", "a", 1, 1.0, pair="r2"),
    ]
    with pytest.raises(ValueError, match="run pair r2 lacks one of the two conditions"):
        paired_wall_difference(
            lone,
            candidate="speculative",
            reference="target_only",
            warmup_requests=1,
        )
    with pytest.raises(ValueError, match="must differ"):
        paired_wall_difference(
            rows,
            candidate="speculative",
            reference="speculative",
            warmup_requests=1,
        )
    with pytest.raises(ValueError, match="both conditions need"):
        paired_wall_difference(
            run_pair("r1"),
            candidate="missing",
            reference="other",
            warmup_requests=1,
        )


def test_warmup_request_cannot_leak_into_a_pair():
    rows = [
        request("target_only", "a", 0, 40.0),
        request("target_only", "b", 1, 1.0),
        request("speculative", "a", 0, 40.0),
        request("speculative", "b", 1, 0.5),
    ]
    assert (
        paired_wall_difference(
            rows,
            candidate="speculative",
            reference="target_only",
            warmup_requests=0,
        ).n_prompt_pairs
        == 2
    )
    result = paired_wall_difference(
        rows,
        candidate="speculative",
        reference="target_only",
        warmup_requests=1,
    )
    assert result.n_prompt_pairs == 1 and result.mean_difference_s == pytest.approx(-0.5)
