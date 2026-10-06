"""Hermetic CPU protocol checks; these fake HTTP responses are not model measurements."""

from __future__ import annotations

import io
import json
from dataclasses import FrozenInstanceError
from email.message import Message
from http.client import IncompleteRead
from typing import Any, NoReturn
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.eval.scoring import score_response
from specdec_robustness.task_prototype import (
    MAX_NEW_TOKENS,
    NativeTaskClient,
    NativeTaskRequest,
    TaskObservation,
    TaskProtocolError,
    parse_task_observation,
    parse_task_response_body,
    task_observation_row,
)


def request() -> NativeTaskRequest:
    return NativeTaskRequest("natural-test", (7, 8))


def response(*, counters: bool = True, tokens: int = 5) -> dict[str, Any]:
    ids = list(range(20, 20 + tokens))
    ids[-1] = 248044
    meta: dict[str, Any] = {
        "id": "natural-test",
        "finish_reason": {"type": "stop", "matched": ids[-1]},
        "prompt_tokens": 2,
        "completion_tokens": tokens,
        "reasoning_tokens": 0,
        "e2e_latency": 0.1,
    }
    if counters:
        meta.update(
            spec_verify_ct=1,
            spec_num_correct_drafts=7,
            spec_num_proposed_drafts=7,
            spec_accept_rate=1.0,
            spec_accept_length=float(tokens),
        )
    return {
        "prompt_token_ids": [7, 8],
        "output_ids": ids,
        "text": " 42\n",
        "meta_info": meta,
    }


def parse(raw: object, *, speculative: bool = True) -> TaskObservation:
    return parse_task_observation(raw, request(), speculative=speculative, client_wall_s=0.2)


def test_request_freezes_original_ids_and_omits_all_seed_and_replay_controls() -> None:
    item = request()
    first = item.payload()
    first["input_ids"] = [999]
    assert item.input_ids == (7, 8)
    assert item.payload() == {
        "rid": "natural-test",
        "input_ids": [7, 8],
        "stream": False,
        "return_prompt_token_ids": True,
        "require_reasoning": False,
        "sampling_params": {
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95,
            "max_new_tokens": 32,
            "ignore_eos": False,
            "no_stop_trim": True,
            "skip_special_tokens": True,
            "stop": [],
            "stop_token_ids": [],
        },
    }
    assert "seed" not in json.dumps(item.payload())
    with pytest.raises(FrozenInstanceError):
        item.request_id = "changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        NativeTaskRequest("r", (1,), seed=1)  # type: ignore[call-arg]


@pytest.mark.parametrize("ids", [[], [True], [-1], [1.5], [248320], None, "1"])
def test_request_rejects_non_original_or_out_of_vocabulary_ids(ids: Any) -> None:
    with pytest.raises(ValueError, match="input_ids"):
        NativeTaskRequest("r", ids)


@pytest.mark.parametrize("vocabulary", [True, 0, -1, 1.5])
def test_request_rejects_bad_vocabulary(vocabulary: Any) -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        NativeTaskRequest("r", (1,), vocab_size=vocabulary)


def test_pre_stop_seven_of_seven_is_not_the_returned_five_count() -> None:
    raw = response()
    item = parse(raw)
    assert item.output_ids == (20, 21, 22, 23, 248044)
    assert item.text == " 42\n"
    assert item.completion_tokens == 5
    assert item.spec_verify_ct == 1
    assert item.spec_num_correct_drafts == item.spec_num_proposed_drafts == 7
    assert item.spec_accept_rate == 1.0
    assert item.spec_accept_length == 5.0
    assert item.raw_response is raw
    assert item.client_wall_s == 0.2
    assert item.server_e2e_s == 0.1
    assert item.to_dict()["counter_semantics"] == "pre_stop_fixed_slots_block8_excluding_bonus"


def test_zero_accepted_drafts_cannot_claim_nine_emitted_tokens_in_one_block() -> None:
    raw = response(tokens=9)
    raw["meta_info"].update(spec_num_correct_drafts=0, spec_accept_rate=0.0)
    with pytest.raises(TaskProtocolError, match="prefill plus accepted drafts"):
        parse(raw)
    valid = response(tokens=2)
    valid["meta_info"].update(spec_num_correct_drafts=0, spec_accept_rate=0.0)
    assert parse(valid).completion_tokens == 2


def test_absent_fields_early_stop_are_unknown_not_zero_verification_proof() -> None:
    item = parse(response(counters=False, tokens=1))
    assert item.spec_verify_ct is None
    assert item.spec_num_correct_drafts is None
    assert item.spec_num_proposed_drafts is None
    assert item.spec_accept_rate is None
    assert item.spec_accept_length is None
    assert item.to_dict()["counter_status"] == "not_reported"
    assert parse(response(counters=False), speculative=False).spec_verify_ct is None
    with pytest.raises(TaskProtocolError, match="requires native counters"):
        parse(response(counters=False))


@pytest.mark.parametrize(
    "field",
    [
        "spec_verify_ct",
        "spec_num_correct_drafts",
        "spec_num_proposed_drafts",
        "spec_accept_rate",
        "spec_accept_length",
    ],
)
def test_partial_telemetry_fails_with_raw_evidence(field: str) -> None:
    raw = response()
    del raw["meta_info"][field]
    with pytest.raises(TaskProtocolError, match="complete") as caught:
        parse(raw)
    assert caught.value.raw_response is raw


@pytest.mark.parametrize("value", [True, None, -1, 1.5, "1", float("nan")])
@pytest.mark.parametrize(
    "field", ["spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts"]
)
def test_invalid_or_bool_as_int_counters_fail(field: str, value: Any) -> None:
    raw = response()
    raw["meta_info"][field] = value
    with pytest.raises(TaskProtocolError):
        parse(raw)


@pytest.mark.parametrize(
    "updates",
    [
        {"spec_num_proposed_drafts": 8},
        {"spec_num_correct_drafts": 8},
        {"spec_verify_ct": 0},
        {"spec_verify_ct": 5, "spec_num_proposed_drafts": 35},
        {"spec_accept_rate": 0.5},
        {"spec_accept_length": 7.0},
        {"spec_accept_rate": True},
        {"spec_accept_length": float("inf")},
    ],
)
def test_counter_definition_or_output_inconsistency_fails(updates: dict[str, Any]) -> None:
    raw = response()
    raw["meta_info"].update(updates)
    with pytest.raises(TaskProtocolError):
        parse(raw)
    with pytest.raises(TaskProtocolError, match="speculative condition"):
        parse(response(), speculative=False)


@pytest.mark.parametrize("ids", [[], [7], [7, 9], [7, True], [7, 8.0], None])
def test_original_prompt_echo_must_match_exactly(ids: Any) -> None:
    raw = response()
    raw["prompt_token_ids"] = ids
    with pytest.raises(TaskProtocolError, match="echo"):
        parse(raw)


@pytest.mark.parametrize("ids", [[], [True], [-1], [1.5], [248320], [1] * 33, None])
def test_original_output_ids_must_be_valid_and_bounded(ids: Any) -> None:
    raw = response()
    raw["output_ids"] = ids
    with pytest.raises(TaskProtocolError, match="output_ids"):
        parse(raw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "other"),
        ("prompt_tokens", True),
        ("completion_tokens", True),
        ("completion_tokens", 4),
        ("reasoning_tokens", 1),
        ("e2e_latency", True),
        ("e2e_latency", float("inf")),
        ("e2e_latency", -0.1),
    ],
)
def test_metadata_identity_counts_and_timing_fail(field: str, value: Any) -> None:
    raw = response()
    raw["meta_info"][field] = value
    with pytest.raises(TaskProtocolError):
        parse(raw)


@pytest.mark.parametrize("timing", [True, -1, float("nan"), float("inf"), None])
def test_invalid_client_timing_fails(timing: Any) -> None:
    with pytest.raises(TaskProtocolError, match="client_wall_s"):
        parse_task_observation(response(), request(), speculative=True, client_wall_s=timing)


def test_huge_numeric_latency_fails_with_original_evidence() -> None:
    raw = response()
    raw["meta_info"]["e2e_latency"] = 10**400
    with pytest.raises(TaskProtocolError) as caught:
        parse(raw)
    assert caught.value.raw_response is raw


def test_exponent_overflow_in_preserved_metadata_fails_with_raw_body() -> None:
    body = (
        json.dumps(response())
        .replace('"e2e_latency": 0.1', '"e2e_latency": 0.1, "extra": 1e309')
        .encode()
    )
    with pytest.raises(TaskProtocolError) as caught:
        parse_task_response_body(body, request(), speculative=True, client_wall_s=0.2)
    assert caught.value.raw_body == body


def test_unknown_nonfinite_metadata_is_not_a_json_safe_observation() -> None:
    raw = response()
    raw["meta_info"]["extra"] = float("inf")
    with pytest.raises(TaskProtocolError) as caught:
        parse(raw)
    assert caught.value.raw_response is raw


def test_no_custom_stop_cannot_mark_an_ordinary_token_complete() -> None:
    raw = response()
    raw["output_ids"][-1] = 24
    raw["meta_info"]["finish_reason"]["matched"] = 24
    with pytest.raises(TaskProtocolError, match="audited EOS"):
        parse(raw)


@pytest.mark.parametrize(
    "finish",
    [
        {},
        {"type": "abort"},
        {"type": "stop"},
        {"type": "stop", "matched": 23},
        {"type": "stop", "matched": "NaN happened"},
        {"type": "length", "length": 5},
    ],
)
def test_finish_must_preserve_exact_token_stop_or_fixed_length(finish: Any) -> None:
    raw = response()
    raw["meta_info"]["finish_reason"] = finish
    with pytest.raises(TaskProtocolError):
        parse(raw)


def test_completed_wrong_answer_remains_unchanged_score_zero() -> None:
    prompt = Prompt(
        "arithmetic", "fixture", "authored", "p", reference="43", scorer="integer_exact"
    )
    item = parse(response())
    row = task_observation_row(
        prompt, item, condition="speculative_native_target_match", variant="harmless_perturbed"
    )
    assert row["task_status"] == "completed"
    assert row["completed_task_score"] == score_response(prompt, item.text).to_dict()
    score = row["completed_task_score"]
    assert isinstance(score, dict) and score["value"] == 0.0
    assert row["partial_output_score"] is None


def test_row_cannot_relabel_the_declared_request_condition() -> None:
    prompt = Prompt(
        "arithmetic", "fixture", "authored", "p", reference="42", scorer="integer_exact"
    )
    item = parse(response())
    with pytest.raises(ValueError, match="declared condition"):
        task_observation_row(prompt, item, condition="target_only", variant="clean")


def test_length_truncation_is_incomplete_even_if_partial_text_scores_one() -> None:
    raw = response(counters=False, tokens=MAX_NEW_TOKENS)
    raw["output_ids"][-1] = 20
    raw["meta_info"]["finish_reason"] = {"type": "length", "length": MAX_NEW_TOKENS}
    prompt = Prompt(
        "arithmetic", "fixture", "authored", "p", reference="42", scorer="integer_exact"
    )
    row = task_observation_row(
        prompt, parse(raw, speculative=False), condition="target_only", variant="clean"
    )
    assert row["task_status"] == "incomplete"
    score = row["completed_task_score"]
    assert isinstance(score, dict)
    assert score["status"] == "invalid"
    assert score["value"] is None
    assert row["partial_output_score"] == score_response(prompt, raw["text"]).to_dict()
    partial = row["partial_output_score"]
    assert isinstance(partial, dict) and partial["value"] == 1.0
    raw["output_ids"].pop()
    raw["meta_info"]["completion_tokens"] -= 1
    with pytest.raises(TaskProtocolError, match="reach"):
        parse(raw, speculative=False)


@pytest.mark.parametrize(
    "body", [b"not json", b"\xff", b"{}", b"[]", b"null", b"NaN", b'{"text":"one","text":"two"}']
)
def test_http_body_schema_failure_retains_exact_raw_bytes(body: bytes) -> None:
    with pytest.raises(TaskProtocolError) as caught:
        parse_task_response_body(body, request(), speculative=True, client_wall_s=0.2)
    assert caught.value.raw_body == body
    assert caught.value.http_status == 200


class FakeResponse(io.BytesIO):
    status = 200


class PartialResponse(FakeResponse):
    def read(self, size: int = -1) -> bytes:
        raise IncompleteRead(b'{"output_ids": [', 12)

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)


@pytest.mark.parametrize("http_error", [False, True])
def test_partial_http_body_is_retained_before_failure_without_retry(
    monkeypatch: pytest.MonkeyPatch,
    http_error: bool,
) -> None:
    captures: list[tuple[int, bytes]] = []
    calls = 0

    def fake_urlopen(req: Request, *, timeout: float) -> PartialResponse:
        nonlocal calls
        calls += 1
        if http_error:
            raise HTTPError(req.full_url, 503, "failed", Message(), PartialResponse())
        return PartialResponse()

    monkeypatch.setattr("specdec_robustness.task_prototype.urlopen", fake_urlopen)
    with pytest.raises(TaskProtocolError, match="ended before") as caught:
        NativeTaskClient("http://127.0.0.1:30000").generate(
            request(),
            speculative=True,
            timeout_s=3,
            capture_response=lambda status, raw: captures.append((status, raw)),
        )
    expected_status = 503 if http_error else 200
    assert calls == 1
    assert captures == [(expected_status, b'{"output_ids": [')]
    assert caught.value.raw_body == b'{"output_ids": ['
    assert caught.value.http_status == expected_status
    assert caught.value.client_wall_s is not None


def test_timeout_after_received_chunk_retains_the_accessible_partial_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures: list[tuple[int, bytes]] = []

    class TimedOutResponse(FakeResponse):
        count = 0

        def read1(self, size: int = -1) -> bytes:
            self.count += 1
            if self.count == 1:
                return b'{"output_ids": ['
            raise TimeoutError("socket timed out")

    monkeypatch.setattr(
        "specdec_robustness.task_prototype.urlopen", lambda req, timeout: TimedOutResponse()
    )
    with pytest.raises(TaskProtocolError) as caught:
        NativeTaskClient("http://127.0.0.1:30000").generate(
            request(),
            speculative=True,
            timeout_s=3,
            capture_response=lambda status, raw: captures.append((status, raw)),
        )
    assert captures == [(200, b'{"output_ids": [')]
    assert caught.value.raw_body == b'{"output_ids": ['


def test_http_client_captures_before_parsing_without_seed_or_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Request, float]] = []
    captured: list[tuple[int, bytes]] = []
    body = json.dumps(response()).encode()

    def fake_urlopen(req: Request, *, timeout: float) -> FakeResponse:
        calls.append((req, timeout))
        return FakeResponse(body)

    monkeypatch.setattr("specdec_robustness.task_prototype.urlopen", fake_urlopen)
    item = NativeTaskClient("http://127.0.0.1:30000/v1").generate(
        request(),
        speculative=True,
        timeout_s=4.5,
        capture_response=lambda status, raw: captured.append((status, raw)),
    )
    assert captured == [(200, body)]
    assert item.raw_body == body
    assert len(calls) == 1
    req, timeout = calls[0]
    assert timeout == 4.5
    assert req.full_url == "http://127.0.0.1:30000/generate"
    assert isinstance(req.data, bytes) and json.loads(req.data) == request().payload()
    assert req.get_header("X-request-id") == "natural-test"
    assert item.client_wall_s >= 0


def test_http_error_captures_exact_status_body_then_fails_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[int, bytes]] = []
    calls = 0
    body = b'{"error":"server failed"}'

    def fake_urlopen(req: Request, *, timeout: float) -> NoReturn:
        nonlocal calls
        calls += 1
        raise HTTPError(req.full_url, 503, "failed", Message(), io.BytesIO(body))

    monkeypatch.setattr("specdec_robustness.task_prototype.urlopen", fake_urlopen)
    with pytest.raises(TaskProtocolError, match="HTTP status") as caught:
        NativeTaskClient("http://127.0.0.1:30000").generate(
            request(),
            speculative=True,
            timeout_s=3,
            capture_response=lambda status, raw: captured.append((status, raw)),
        )
    assert calls == 1
    assert captured == [(503, body)]
    assert caught.value.raw_body == body and caught.value.http_status == 503


def test_transport_error_propagates_without_capture_or_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = URLError("connection failed")
    captured: list[tuple[int, bytes]] = []

    def fake_urlopen(req: Request, *, timeout: float) -> NoReturn:
        raise error

    monkeypatch.setattr("specdec_robustness.task_prototype.urlopen", fake_urlopen)
    with pytest.raises(URLError) as caught:
        NativeTaskClient("http://127.0.0.1:30000").generate(
            request(),
            speculative=False,
            timeout_s=3,
            capture_response=lambda status, raw: captured.append((status, raw)),
        )
    assert caught.value is error
    assert captured == []


def test_invalid_body_is_durably_captured_before_schema_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[int, bytes]] = []
    monkeypatch.setattr(
        "specdec_robustness.task_prototype.urlopen", lambda req, timeout: FakeResponse(b"invalid")
    )
    with pytest.raises(TaskProtocolError):
        NativeTaskClient("http://127.0.0.1:30000").generate(
            request(),
            speculative=True,
            timeout_s=3,
            capture_response=lambda status, raw: captured.append((status, raw)),
        )
    assert captured == [(200, b"invalid")]


def test_original_ratio_provenance_does_not_change_exact_scores() -> None:
    unfiltered = NativeTaskRequest("natural-test", (7, 8), protocol="original_unfiltered")
    observation = parse_task_response_body(
        json.dumps(response()).encode(),
        unfiltered,
        speculative=True,
        client_wall_s=0.2,
        speculative_condition="speculative_original_ratio",
    )
    prompt = Prompt("arithmetic", "fixture", "authored", "p", reference="43", scorer="exact_number")
    original = task_observation_row(
        prompt, observation, condition="speculative_original_ratio", variant="clean"
    )
    native = task_observation_row(
        prompt, parse(response()), condition="speculative_native_target_match", variant="clean"
    )
    assert original["completed_task_score"] == native["completed_task_score"]
    assert original["condition"] == "speculative_original_ratio"
    assert observation.output_ids == parse(response()).output_ids
    assert unfiltered.payload()["sampling_params"]["top_k"] == -1
    assert unfiltered.payload()["sampling_params"]["top_p"] == 1.0
    assert request().payload()["sampling_params"]["top_k"] == 20


def test_invalid_provenance_condition_fails_before_http(monkeypatch) -> None:
    contacted = []
    monkeypatch.setattr(
        "specdec_robustness.task_prototype.urlopen", lambda *a, **k: contacted.append(a)
    )
    client = NativeTaskClient("http://127.0.0.1:30000")
    with pytest.raises(ValueError, match="invalid speculative provenance"):
        client.generate(request(), speculative=True, timeout_s=1, speculative_condition="wrong")  # type: ignore[arg-type]
    assert contacted == []
    with pytest.raises(ValueError, match="declared unfiltered"):
        client.generate(
            request(),
            speculative=True,
            timeout_s=1,
            speculative_condition="speculative_original_ratio",
        )
    assert contacted == []


def test_fixed_target_greedy_rejects_speculative_before_http(monkeypatch):
    from specdec_robustness.task_prototype import NativeTaskClient

    request = NativeTaskRequest("g", (1, 2), protocol="target_greedy")
    sampling = request.payload()["sampling_params"]
    assert sampling["temperature"] == 0.0
    assert sampling["top_k"] == 1
    assert sampling["top_p"] == 1.0
    calls = []
    import specdec_robustness.task_prototype as module

    monkeypatch.setattr(module, "urlopen", lambda *a, **k: calls.append((a, k)))
    with pytest.raises(ValueError, match="does not support speculative"):
        NativeTaskClient("http://127.0.0.1:30000").generate(
            request, speculative=True, timeout_s=1.0
        )
    assert calls == []


@pytest.mark.parametrize("eos", [248044, 248046])
def test_output_cannot_continue_after_either_pinned_eos(eos):
    raw = response(counters=False)
    raw["output_ids"][0] = eos
    with pytest.raises(TaskProtocolError, match="first audited EOS"):
        parse(raw, speculative=False)


@pytest.mark.parametrize("eos", [248044, 248046])
def test_eos_at_cap_requires_stop_instead_of_length(eos):
    raw = response(counters=False, tokens=MAX_NEW_TOKENS)
    raw["output_ids"][-1] = eos
    raw["meta_info"]["finish_reason"] = {"type": "stop", "matched": eos}
    assert parse(raw, speculative=False).completion_tokens == MAX_NEW_TOKENS
    raw["meta_info"]["finish_reason"] = {"type": "length", "length": MAX_NEW_TOKENS}
    with pytest.raises(TaskProtocolError, match="native stop finish"):
        parse(raw, speculative=False)
