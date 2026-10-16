"""Native logprob evidence checks; synthetic responses do not validate inference."""

from __future__ import annotations

import copy
import json

import pytest

from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeProtocolError,
    parse_native_observation,
)
from specdec_robustness.logprob_diagnostic import summarize_logprob_observation

IDS = (12, 198, 220, 310)
FIELDS = ("output_token_logprobs", "output_top_logprobs", "output_token_ids_logprobs")


def response():
    top = [
        [
            [-0.2, 310, None],
            [-0.2, 198, None],
            [-2.0, 12, None],
            [-3.0, 220, None],
            [-4.0, 999, None],
        ],
        [
            [-0.1, 220, None],
            [-0.3, 198, None],
            [-0.4, 310, None],
            [-0.5, 12, None],
            [-0.6, 999, None],
        ],
    ]
    requested = [
        [next(copy.deepcopy(row) for row in position if row[1] == token_id) for token_id in IDS]
        for position in top
    ]
    return {
        "prompt_token_ids": [7, 8],
        "output_ids": [198, 220],
        "text": "synthetic",
        "meta_info": {
            "id": "logprob-test",
            "completion_tokens": 2,
            "finish_reason": {"type": "length", "length": 2},
            "output_token_logprobs": [[-0.2, 198, None], [-0.1, 220, None]],
            "output_top_logprobs": top,
            "output_token_ids_logprobs": requested,
            "output_token_logprobs_length": 2,
        },
    }


def summarize(raw):
    observation = parse_native_observation(
        raw,
        NativeGreedyRequest("logprob-test", (7, 8), 2, 0),
        require_speculation=False,
        latency_s=0.01,
    )
    return summarize_logprob_observation(observation, requested_token_ids=IDS)


def test_aligned_logprobs_retain_exact_values_and_do_not_treat_topk_tie_order_as_failure():
    raw = response()
    before = copy.deepcopy(raw)
    summary = summarize(raw)
    first, second = summary["positions"]
    assert summary["runtime_validated"] is False
    assert summary["evidence"] == "returned_logprobs"
    assert first["output_index"] == 0
    assert first["emitted_token_id"] == 198
    assert first["top1_token_id"] == 310
    assert first["emitted_among_reported_maxima"] is True
    assert first["emitted_minus_top1_logprob"] == 0.0
    assert first["exact_top_tie"] is True
    assert first["returned_max_token_ids"] == [310, 198]
    assert first["requested_pair_margins"] == [
        {
            "first_token_id": left,
            "second_token_id": right,
            "first_minus_second_logprob": left_score - right_score,
            "exact_tie": left_score == right_score,
        }
        for left, right, left_score, right_score in [
            (12, 198, -2.0, -0.2),
            (12, 220, -2.0, -3.0),
            (12, 310, -2.0, -0.2),
            (198, 220, -0.2, -3.0),
            (198, 310, -0.2, -0.2),
            (220, 310, -3.0, -0.2),
        ]
    ]
    assert second["output_index"] == 1
    assert second["exact_top_tie"] is False
    assert second["top1_token_id"] == second["emitted_token_id"] == 220
    assert raw == before
    json.dumps(summary, allow_nan=False)


def test_reports_emitted_below_top_maximum_without_declaring_a_bug():
    raw = response()
    raw["meta_info"][FIELDS[0]][0][0] = -0.3
    raw["meta_info"][FIELDS[1]][0][1][0] = -0.3
    raw["meta_info"][FIELDS[2]][0][1][0] = -0.3
    first = summarize(raw)["positions"][0]
    assert first["emitted_among_reported_maxima"] is False
    assert first["emitted_minus_top1_logprob"] == -0.3 - -0.2
    assert first["exact_top_tie"] is False


def test_emitted_token_can_tie_maximum_while_absent_from_truncated_topk():
    raw = response()
    raw["meta_info"][FIELDS[1]][0] = [[-0.2, token, None] for token in range(1000, 1005)]
    first = summarize(raw)["positions"][0]
    assert first["emitted_token_in_returned_topk"] is False
    assert first["emitted_among_reported_maxima"] is True
    assert first["maximum_tie_may_extend_beyond_topk"] is True


def test_tiny_nonzero_gap_is_not_called_an_exact_tie():
    raw = response()
    score = -0.2 - 1e-14
    raw["meta_info"][FIELDS[0]][0][0] = score
    raw["meta_info"][FIELDS[1]][0][1][0] = score
    raw["meta_info"][FIELDS[2]][0][1][0] = score
    first = summarize(raw)["positions"][0]
    assert first["exact_top_tie"] is False
    assert first["emitted_among_reported_maxima"] is False
    assert first["requested_pair_margins"][4]["exact_tie"] is False


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("replacement", [None, [], "wrong", [[]], [[], [], []]])
def test_missing_or_misaligned_rows_fail_with_original_evidence(field, replacement):
    raw = response()
    raw["meta_info"][field] = replacement
    with pytest.raises(NativeProtocolError, match="one row per output token") as caught:
        summarize(raw)
    assert caught.value.raw_response is raw


@pytest.mark.parametrize("field", FIELDS)
def test_absent_telemetry_fails(field):
    raw = response()
    del raw["meta_info"][field]
    with pytest.raises(NativeProtocolError, match="one row per output token"):
        summarize(raw)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("replacement", [None, [], [-0.2, 198], "bad", [-0.2, 198, None, None]])
def test_malformed_triples_fail(field, replacement):
    raw = response()
    if field == FIELDS[0]:
        raw["meta_info"][field][0] = replacement
    else:
        raw["meta_info"][field][0][0] = replacement
    with pytest.raises(NativeProtocolError, match="triples"):
        summarize(raw)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("score", [True, "-0.2", None, float("nan"), float("inf"), -float("inf")])
def test_non_numeric_or_nonfinite_logprobs_fail(field, score):
    raw = response()
    row = raw["meta_info"][field][0]
    (row if field == FIELDS[0] else row[0])[0] = score
    with pytest.raises(NativeProtocolError, match="finite"):
        summarize(raw)


@pytest.mark.parametrize("field", FIELDS)
def test_positive_logprob_fails_with_raw_evidence(field):
    raw = response()
    row = raw["meta_info"][field][0]
    (row if field == FIELDS[0] else row[0])[0] = 0.2
    with pytest.raises(NativeProtocolError, match="nonpositive") as caught:
        summarize(raw)
    assert caught.value.raw_response is raw


@pytest.mark.parametrize("token", [True, -1, 198.0, "198", None])
def test_token_id_must_be_nonnegative_integer(token):
    raw = response()
    raw["meta_info"][FIELDS[0]][0][1] = token
    with pytest.raises(NativeProtocolError, match="nonnegative integer"):
        summarize(raw)


def test_emitted_id_must_align_with_output_id():
    raw = response()
    raw["meta_info"][FIELDS[0]][0][1] = 310
    with pytest.raises(NativeProtocolError, match="differs from output_ids"):
        summarize(raw)


@pytest.mark.parametrize("field", FIELDS)
def test_disabled_detokenization_requires_null_text(field):
    raw = response()
    row = raw["meta_info"][field][0]
    (row if field == FIELDS[0] else row[0])[2] = "text"
    with pytest.raises(NativeProtocolError, match="text must be null"):
        summarize(raw)


def test_top_rows_require_exact_count_unique_ids_and_descending_values():
    raw = response()
    raw["meta_info"][FIELDS[1]][0].pop()
    with pytest.raises(NativeProtocolError, match="contain 5"):
        summarize(raw)
    raw = response()
    raw["meta_info"][FIELDS[1]][0][1][1] = 310
    with pytest.raises(NativeProtocolError, match="duplicate"):
        summarize(raw)
    raw = response()
    raw["meta_info"][FIELDS[1]][0].reverse()
    with pytest.raises(NativeProtocolError, match="nonincreasing"):
        summarize(raw)


def test_requested_rows_cover_exact_ids_once_but_may_arrive_in_different_order():
    raw = response()
    raw["meta_info"][FIELDS[2]][0].reverse()
    assert summarize(raw)["positions"][0]["emitted_token_id"] == 198
    raw = response()
    raw["meta_info"][FIELDS[2]][0][0][1] = 198
    with pytest.raises(NativeProtocolError, match="exactly once"):
        summarize(raw)
    raw = response()
    raw["meta_info"][FIELDS[2]][0][0][1] = 999
    with pytest.raises(NativeProtocolError, match="exactly once"):
        summarize(raw)
    raw = response()
    raw["meta_info"][FIELDS[2]][0].pop()
    with pytest.raises(NativeProtocolError, match="cover all"):
        summarize(raw)


def test_same_token_cannot_have_different_logprobs_across_fields():
    raw = response()
    raw["meta_info"][FIELDS[2]][0][1][0] = -0.25
    with pytest.raises(NativeProtocolError, match="inconsistent logprob"):
        summarize(raw)


def test_requested_value_cannot_exceed_the_reported_top_maximum():
    raw = response()
    # The emitted/requested token is absent from this synthetic top-k, but has a
    # higher score. This is contradictory telemetry, unlike a valid omitted tie.
    raw["meta_info"][FIELDS[1]][0] = [[-1.0, token, None] for token in range(1000, 1005)]
    with pytest.raises(NativeProtocolError, match="exceeds the top logprob maximum"):
        summarize(raw)


def test_numeric_overflow_keeps_protocol_error_and_raw_evidence():
    raw = response()
    raw["meta_info"][FIELDS[0]][0][0] = 10**1000
    with pytest.raises(NativeProtocolError, match="finite") as caught:
        summarize(raw)
    assert caught.value.raw_response is raw


@pytest.mark.parametrize("reported_length", [True, 1, "2", 2.0, None])
def test_reported_length_must_match_exactly(reported_length):
    raw = response()
    raw["meta_info"]["output_token_logprobs_length"] = reported_length
    with pytest.raises(NativeProtocolError, match="must equal"):
        summarize(raw)
