"""Pinned native API contract tests; fake transport only, never real inference."""

from __future__ import annotations

import io
import json
from dataclasses import FrozenInstanceError
from urllib.error import HTTPError, URLError

import pytest

from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeProtocolError,
    NativeTransportError,
    SGLangNativeClient,
    parse_native_observation,
)


def request(cap: int = 4) -> NativeGreedyRequest:
    return NativeGreedyRequest("native-test", (7, 8), cap, 13)


def response(*, counters: bool = True) -> dict:
    meta = {
        "id": "native-test",
        "finish_reason": {"type": "stop", "matched": 2},
        "completion_tokens": 3,
    }
    if counters:
        meta.update(spec_verify_ct=1, spec_num_correct_drafts=1, spec_num_proposed_drafts=7)
    return {
        "text": "answer", "output_ids": [20, 21, 2], "meta_info": meta,
        "prompt_token_ids": [7, 8],
    }


def parse(raw, *, require_speculation=True, cap=4):
    return parse_native_observation(
        raw, request(cap), require_speculation=require_speculation, latency_s=0.02
    )


def test_frozen_request_and_fresh_payload():
    source = [7, 8]
    item = NativeGreedyRequest("native-test", source, 4, 13)
    source.append(9)
    payload = item.payload()
    payload["input_ids"].append(10)
    assert item.input_ids == (7, 8)
    assert item.payload()["input_ids"] == [7, 8]
    with pytest.raises(FrozenInstanceError):
        item.request_id = "changed"


@pytest.mark.parametrize("ids", [[], [True], [-1], [1.5], ["1"], None])
def test_bad_input_ids_rejected(ids):
    with pytest.raises(ValueError):
        NativeGreedyRequest("r", ids, 4, 0)


@pytest.mark.parametrize("cap", [True, 0, -1, 1.5])
def test_bad_cap_rejected(cap):
    with pytest.raises(ValueError):
        NativeGreedyRequest("r", (1,), cap, 0)


@pytest.mark.parametrize("seed", [True, 1.5, -(2**63) - 1, 2**63])
def test_bad_seed_rejected(seed):
    with pytest.raises(ValueError):
        NativeGreedyRequest("r", (1,), 4, seed)


def test_preserves_ids_stop_token_raw_counters_and_original_response():
    raw = response()
    observation = parse(raw)
    assert observation.output_ids == (20, 21, 2)
    assert observation.completion_tokens == 3
    assert observation.finish_reason == {"type": "stop", "matched": 2}
    assert observation.spec_num_correct_drafts == 1
    assert observation.spec_num_proposed_drafts == 7
    assert observation.spec_verify_ct == 1
    assert observation.raw_response == raw


def test_missing_target_only_counters_remain_missing():
    observation = parse(response(counters=False), require_speculation=False)
    assert observation.spec_verify_ct is None
    assert observation.spec_num_correct_drafts is None
    assert observation.spec_num_proposed_drafts is None


def test_missing_required_counters_fail_with_raw_evidence():
    raw = response(counters=False)
    with pytest.raises(NativeProtocolError, match="absent") as caught:
        parse(raw)
    assert caught.value.raw_response == raw


@pytest.mark.parametrize("field", ["output_ids", "text", "meta_info", "prompt_token_ids"])
def test_missing_response_fields_fail(field):
    raw = response()
    del raw[field]
    with pytest.raises(NativeProtocolError):
        parse(raw)


@pytest.mark.parametrize("ids", [[], [True], [-1], [1.5], ["1"], None, "tokens"])
def test_bad_output_ids_fail(ids):
    raw = response()
    raw["output_ids"] = ids
    with pytest.raises(NativeProtocolError):
        parse(raw)


@pytest.mark.parametrize("ids", [[], [7], [7, 9], [7, True], [7, 8.0], None, "7,8"])
def test_prompt_echo_must_be_exact_integer_tokens(ids):
    raw = response()
    raw["prompt_token_ids"] = ids
    with pytest.raises(NativeProtocolError, match="prompt_token_ids") as caught:
        parse(raw)
    assert caught.value.raw_response == raw


@pytest.mark.parametrize("finish", [None, {}, {"type": "abort"}, {"type": []}])
def test_incomplete_or_malformed_finish_fails(finish):
    raw = response()
    raw["meta_info"]["finish_reason"] = finish
    with pytest.raises(NativeProtocolError, match="finish_reason"):
        parse(raw)


def test_output_count_and_limit_must_agree():
    raw = response()
    raw["meta_info"]["completion_tokens"] = 4
    with pytest.raises(NativeProtocolError, match="completion_tokens"):
        parse(raw)
    with pytest.raises(NativeProtocolError, match="exceed"):
        parse(response(), cap=2)
    raw = response()
    raw["meta_info"]["finish_reason"] = {"type": "length", "length": 3}
    with pytest.raises(NativeProtocolError, match="token limit"):
        parse(raw)
    assert parse(raw, cap=3).finish_reason["type"] == "length"


def test_response_id_must_match():
    raw = response()
    raw["meta_info"]["id"] = "other"
    with pytest.raises(NativeProtocolError, match="ID"):
        parse(raw)


@pytest.mark.parametrize("value", [None, True, -1, 1.5, "1", float("nan")])
@pytest.mark.parametrize(
    "field", ["spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts"]
)
def test_malformed_counters_fail_even_when_optional(field, value):
    raw = response()
    raw["meta_info"][field] = value
    with pytest.raises(NativeProtocolError):
        parse(raw, require_speculation=False)


def test_counter_partial_or_inconsistent_evidence_fails():
    raw = response()
    del raw["meta_info"]["spec_verify_ct"]
    with pytest.raises(NativeProtocolError):
        parse(raw, require_speculation=False)
    raw = response()
    raw["meta_info"]["spec_num_correct_drafts"] = 8
    with pytest.raises(NativeProtocolError, match="exceeds"):
        parse(raw)
    raw = response()
    raw["meta_info"]["spec_verify_ct"] = 0
    with pytest.raises(NativeProtocolError, match="verification"):
        parse(raw)


def test_observed_zero_counts_are_preserved_for_gate_to_assess():
    raw = response()
    raw["meta_info"].update(
        spec_verify_ct=0, spec_num_correct_drafts=0, spec_num_proposed_drafts=0
    )
    assert parse(raw).spec_num_proposed_drafts == 0


@pytest.mark.parametrize("latency", [None, True, -1, "0.1", float("nan"), float("inf")])
def test_invalid_latency_retains_protocol_evidence(latency):
    raw = response()
    with pytest.raises(NativeProtocolError, match="latency_s") as caught:
        parse_native_observation(
            raw, request(), require_speculation=True, latency_s=latency
        )
    assert caught.value.raw_response == raw


def test_native_transport_payload_and_real_elapsed_time(monkeypatch):
    calls = []

    def fake_urlopen(req, *, timeout):
        calls.append((req, timeout))
        return io.BytesIO(json.dumps(response()).encode())

    monkeypatch.setattr("specdec_robustness.engines.sglang_native.urlopen", fake_urlopen)
    client = SGLangNativeClient("http://127.0.0.1:30000/v1", timeout_s=5)
    observation = client.generate(request(), require_speculation=True)
    assert len(calls) == 1
    req, timeout = calls[0]
    assert req.full_url == "http://127.0.0.1:30000/generate"
    assert timeout == 5
    assert json.loads(req.data) == {
        "rid": "native-test",
        "input_ids": [7, 8],
        "stream": False,
        "return_prompt_token_ids": True,
        "sampling_params": {
            "temperature": 0.0, "top_k": 1, "top_p": 1.0,
            "max_new_tokens": 4, "sampling_seed": 13,
            "ignore_eos": False, "no_stop_trim": True,
        },
    }
    assert observation.latency_s >= 0


def test_optional_logprob_payload_preserves_frozen_request_and_raw_telemetry(monkeypatch):
    calls = []
    raw = response()
    # Raw telemetry is left for the diagnostic parser, after the caller logs it.
    raw["meta_info"]["output_top_logprobs"] = ["malformed telemetry"]

    def fake_urlopen(req, *, timeout):
        calls.append(req)
        return io.BytesIO(json.dumps(raw).encode())

    monkeypatch.setattr("specdec_robustness.engines.sglang_native.urlopen", fake_urlopen)
    item = request()
    original = item.payload()
    observation = SGLangNativeClient("http://127.0.0.1:30000").generate(
        item, require_speculation=True, logprob_token_ids=(12, 198, 220, 310)
    )
    assert json.loads(calls[0].data) == {
        **original,
        "return_logprob": True,
        "logprob_start_len": -1,
        "top_logprobs_num": 5,
        "token_ids_logprob": [12, 198, 220, 310],
        "return_text_in_logprobs": False,
    }
    assert item.payload() == original
    assert observation.raw_response == raw


@pytest.mark.parametrize("ids", [(), (True,), (-1,), (1.5,), ("1",), (12, 12), [12]])
def test_bad_logprob_ids_fail_before_network_request(monkeypatch, ids):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid instrumentation must not send a request")

    monkeypatch.setattr("specdec_robustness.engines.sglang_native.urlopen", forbidden)
    with pytest.raises(ValueError, match="logprob token IDs"):
        SGLangNativeClient("http://127.0.0.1:30000").generate(
            request(), require_speculation=True, logprob_token_ids=ids
        )


@pytest.mark.parametrize(
    "error",
    [TimeoutError("timeout"), URLError("down"), HTTPError("url", 503, "down", None, None)],
)
def test_transport_failures_propagate_without_retries(monkeypatch, error):
    calls = []

    def broken(req, *, timeout):
        calls.append(req)
        raise error

    monkeypatch.setattr("specdec_robustness.engines.sglang_native.urlopen", broken)
    with pytest.raises(NativeTransportError) as caught:
        SGLangNativeClient("http://127.0.0.1:30000").generate(
            request(), require_speculation=True
        )
    # The original failure is the cause; the wrapper carries whatever bytes arrived.
    assert caught.value.__cause__ is error
    assert caught.value.raw_body == b""
    assert len(calls) == 1


@pytest.mark.parametrize("body", [b"not json", b'{"extra":NaN}', b"\xff"])
def test_invalid_json_keeps_raw_body(monkeypatch, body):
    monkeypatch.setattr(
        "specdec_robustness.engines.sglang_native.urlopen",
        lambda *args, **kwargs: io.BytesIO(body),
    )
    with pytest.raises(NativeProtocolError) as caught:
        SGLangNativeClient("http://127.0.0.1:30000").generate(
            request(), require_speculation=True
        )
    assert caught.value.raw_response == body.decode("utf-8", "replace")
