"""SGLang protocol tests using only a local CPU HTTP stub; no model inference."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from specdec_robustness.config import EngineConfig, ModelConfig, SpecDecodeConfig
from specdec_robustness.engines.base import ChatMessage, GenerationRequest
from specdec_robustness.engines.sglang_engine import SGLangEngine


@pytest.fixture
def server() -> Iterator[tuple[str, dict[str, Any]]]:
    state: dict[str, Any] = {
        "requests": [],
        "code": 200,
        "response": {
            "id": "server-id",
            "model": "test/model",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "answer",
                        "reasoning_content": "deliberation",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 17},
        },
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((self.path, payload, self.headers.get("X-Request-ID")))
            self.send_response(state["code"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(state["response"]).encode())

        def do_GET(self) -> None:
            state["get_path"] = self.path
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"version":"stub-only"}')

        def log_message(self, format: str, *args: object) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1", state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def request() -> GenerationRequest:
    return GenerationRequest(
        "request-1",
        (
            ChatMessage("system", "rules"),
            ChatMessage("user", "first"),
            ChatMessage("assistant", "reply"),
            ChatMessage("user", "second"),
        ),
        0.7,
        64,
        7,
        0.95,
        20,
        stop=("END",),
        chat_template_kwargs={"enable_thinking": True},
        reasoning_effort="xhigh",
    )


def engine(endpoint: str) -> SGLangEngine:
    return SGLangEngine(
        ModelConfig("test/model"),
        SpecDecodeConfig("none"),
        EngineConfig(endpoint=endpoint, server_metadata={"declared": "only"}),
    )


def test_chat_round_trip_and_honest_unknown_metrics(server) -> None:
    endpoint, state = server
    adapter = engine(endpoint)
    assert state["requests"] == []  # constructing does not contact or launch a model
    result = adapter.generate_requests([request()])[0]
    path, body, request_id = state["requests"][0]
    assert path == "/v1/chat/completions"
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert body["top_p"] == 0.95 and body["top_k"] == 20 and body["seed"] == 7
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["reasoning_effort"] == "xhigh" and body["stop"] == ["END"]
    assert request_id == result.request_id == "request-1"
    assert result.output_text == "answer" and result.generated_tokens == 17
    assert result.output_token_ids == () and result.time_to_first_token_s is None
    assert result.total_drafted is None and not result.acceptance_available
    assert result.metadata["reasoning_content"] == "deliberation"
    assert result.metadata["deployment_identity_verified"] is False
    assert result.latency_s is not None and result.latency_s >= 0
    assert adapter.inspect_server() == {"version": "stub-only"}
    assert state["get_path"] == "/server_info"


def test_http_error_recorded_without_retry(server) -> None:
    endpoint, state = server
    state["code"] = 503
    result = engine(endpoint).generate_requests([request()])[0]
    assert result.status == "http_error" and result.error == "HTTP 503"
    assert len(state["requests"]) == 1
    assert result.generated_tokens is None


def test_protocol_error_keeps_received_text(server) -> None:
    endpoint, state = server
    state["response"]["usage"]["completion_tokens"] = -1
    result = engine(endpoint).generate_requests([request()])[0]
    assert result.status == "protocol_error" and result.output_text == "answer"
    assert result.generated_tokens is None


def test_missing_usage_not_zero_and_truncation_retained(server) -> None:
    endpoint, state = server
    del state["response"]["usage"]
    state["response"]["choices"][0]["finish_reason"] = "length"
    result = engine(endpoint).generate_requests([request()])[0]
    assert result.generated_tokens is None
    assert result.status == "truncated" and result.finish_reason == "length"


def test_server_audit_fails_closed_for_missing_or_wrong_speculation() -> None:
    from specdec_robustness.engines.sglang_engine import audit_server_info

    model = ModelConfig("test/model", revision="a" * 40)
    spec = SpecDecodeConfig("none")
    cfg = EngineConfig()
    startup = {
        "model_path": "test/model",
        "revision": "a" * 40,
        "dtype": "bfloat16",
        "quantization": None,
        "speculative_draft_model_path": None,
        "speculative_algorithm": None,
    }
    current = {"model_path": "test/model"}
    assert audit_server_info(startup, model, spec, cfg, model_info=current)["status"] == "matched"
    assert audit_server_info({}, model, spec, cfg, model_info=current)["status"] == "unverified"
    startup["speculative_algorithm"] = "DFLASH"
    assert audit_server_info(startup, model, spec, cfg, model_info=current)["status"] == "mismatch"
    startup["speculative_algorithm"] = None
    assert (
        audit_server_info(startup, model, spec, cfg, model_info={"model_path": "swapped"})["status"]
        == "mismatch"
    )


def _geometry_audit(info_extra: dict[str, Any], declared: dict[str, object]) -> dict[str, Any]:
    from specdec_robustness.engines.sglang_engine import audit_server_info

    startup: dict[str, Any] = {
        "model_path": "test/model",
        "revision": "a" * 40,
        "dtype": "bfloat16",
        "quantization": None,
        "speculative_draft_model_path": None,
        "speculative_algorithm": None,
        **info_extra,
    }
    return audit_server_info(
        startup,
        ModelConfig("test/model", revision="a" * 40),
        SpecDecodeConfig("none"),
        EngineConfig(server_metadata=declared),
        model_info={"model_path": "test/model"},
    )


GEOMETRY_DECLARED = {
    "expected_speculative_num_draft_tokens": 8,
    "expected_speculative_num_steps": 7,
    "expected_speculative_eagle_topk": 1,
}
GEOMETRY_SERVER = {
    "speculative_num_draft_tokens": 8,
    "speculative_num_steps": 7,
    "speculative_eagle_topk": 1,
}


def test_declared_speculative_geometry_matches() -> None:
    audit = _geometry_audit(GEOMETRY_SERVER, GEOMETRY_DECLARED)
    assert audit["status"] == "matched"
    for key in GEOMETRY_SERVER:
        assert key in audit["matched_fields"]


@pytest.mark.parametrize("key", ["speculative_num_steps", "speculative_eagle_topk"])
def test_declared_speculative_geometry_mismatch(key: str) -> None:
    audit = _geometry_audit({**GEOMETRY_SERVER, key: 3}, GEOMETRY_DECLARED)
    assert audit["status"] == "mismatch"
    expected = GEOMETRY_DECLARED["expected_" + key]
    assert audit["mismatches"] == [{"field": key, "expected": expected, "observed": 3}]
    assert key not in audit["matched_fields"]


@pytest.mark.parametrize("key", ["speculative_num_steps", "speculative_eagle_topk"])
def test_declared_speculative_geometry_absent_from_server_is_unverified(key: str) -> None:
    info = {k: v for k, v in GEOMETRY_SERVER.items() if k != key}
    audit = _geometry_audit(info, GEOMETRY_DECLARED)
    assert audit["status"] == "unverified"
    assert key in audit["missing_fields"]
    assert key not in audit["matched_fields"]


def test_undeclared_speculative_geometry_is_not_compared() -> None:
    # Existing configs that declare only num_draft_tokens (e.g. DFlash) are unaffected,
    # even if the server reports different steps/topk values.
    declared = {"expected_speculative_num_draft_tokens": 8}
    info = {**GEOMETRY_SERVER, "speculative_num_steps": 99, "speculative_eagle_topk": 99}
    audit = _geometry_audit(info, declared)
    assert audit["status"] == "matched"
    assert "speculative_num_draft_tokens" in audit["matched_fields"]
    for key in ("speculative_num_steps", "speculative_eagle_topk"):
        assert key not in audit["matched_fields"]
        assert key not in audit["missing_fields"]
    audit = _geometry_audit({}, declared)
    assert audit["missing_fields"] == ["speculative_num_draft_tokens"]


def _threshold_audit(single: object, acc: object) -> dict[str, Any]:
    from specdec_robustness.engines.sglang_engine import audit_server_info

    startup = {
        "model_path": "test/model",
        "revision": "a" * 40,
        "dtype": "bfloat16",
        "quantization": None,
        "speculative_draft_model_path": None,
        "speculative_algorithm": "NEXTN",
        "speculative_accept_threshold_single": single,
        "speculative_accept_threshold_acc": acc,
    }
    return audit_server_info(
        startup,
        ModelConfig("test/model", revision="a" * 40),
        SpecDecodeConfig("mtp"),
        EngineConfig(),
        model_info={"model_path": "test/model"},
    )


def test_declared_int_geometry_does_not_match_reported_bool() -> None:
    audit = _geometry_audit({**GEOMETRY_SERVER, "speculative_eagle_topk": True}, GEOMETRY_DECLARED)
    assert audit["status"] == "mismatch"
    assert audit["mismatches"] == [
        {"field": "speculative_eagle_topk", "expected": 1, "observed": True}
    ]
    assert "speculative_eagle_topk" not in audit["matched_fields"]


def test_declared_bool_geometry_does_not_match_reported_int() -> None:
    declared = {**GEOMETRY_DECLARED, "expected_speculative_eagle_topk": True}
    audit = _geometry_audit(GEOMETRY_SERVER, declared)
    assert audit["status"] == "mismatch"
    assert audit["mismatches"] == [
        {"field": "speculative_eagle_topk", "expected": True, "observed": 1}
    ]


def test_reported_bool_threshold_does_not_match_float_one() -> None:
    audit = _threshold_audit(True, 1.0)
    assert audit["status"] == "mismatch"
    assert audit["mismatches"] == [
        {"field": "speculative_accept_threshold_single", "expected": 1.0, "observed": True}
    ]
    assert "speculative_accept_threshold_acc" in audit["matched_fields"]


def test_numeric_int_float_equality_is_preserved() -> None:
    audit = _geometry_audit(GEOMETRY_SERVER, GEOMETRY_DECLARED)
    assert audit["status"] == "matched"
    assert "speculative_eagle_topk" in audit["matched_fields"]
    # JSON may encode the 1.0 threshold as the integer 1; that is numerically equal.
    for single, acc in ((1.0, 1.0), (1, 1), (1, 1.0)):
        audit = _threshold_audit(single, acc)
        assert audit["status"] == "matched", (single, acc)
        assert "speculative_accept_threshold_single" in audit["matched_fields"]
        assert "speculative_accept_threshold_acc" in audit["matched_fields"]


def test_bool_strictness_preserves_omission_semantics() -> None:
    declared = {"expected_speculative_num_draft_tokens": 8}
    info = {**GEOMETRY_SERVER, "speculative_num_steps": True, "speculative_eagle_topk": False}
    audit = _geometry_audit(info, declared)
    assert audit["status"] == "matched"
    for key in ("speculative_num_steps", "speculative_eagle_topk"):
        assert key not in audit["matched_fields"]
        assert key not in audit["missing_fields"]
    audit = _geometry_audit({}, {**GEOMETRY_DECLARED, "expected_speculative_eagle_topk": True})
    assert audit["status"] == "unverified"
    assert "speculative_eagle_topk" in audit["missing_fields"]
    assert audit["mismatches"] == []


def test_timeout_is_explicit_and_never_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from specdec_robustness.engines import sglang_engine

    calls = []

    def timeout(*args, **kwargs):
        calls.append(args)
        raise TimeoutError("test-only timeout")

    monkeypatch.setattr(sglang_engine, "urlopen", timeout)
    result = engine("http://127.0.0.1:1").generate_requests([request()])[0]
    assert result.status == "timeout" and result.generated_tokens is None
    assert len(calls) == 1


def test_audit_snapshots_are_allowlisted_and_do_not_store_credentials() -> None:
    from specdec_robustness.engines.sglang_engine import audit_server_info

    audit = audit_server_info(
        {
            "version": "0.5.21",
            "api_key": "do-not-store",
            "launch_command": "--api-key do-not-store",
            "scheduler_info": {"token": "do-not-store"},
            "dtype": {"api_key": "do-not-store"},
            "default_chat_template_kwargs": {"api_key": "do-not-store"},
        },
        ModelConfig("test/model"),
        SpecDecodeConfig("none"),
        EngineConfig(),
        model_info={"model_path": "test/model", "api_key": "do-not-store"},
    )
    assert "do-not-store" not in json.dumps(audit)
    assert audit["actual_engine_commit_verified"] is False
    assert audit["observed_server"] == {
        "version": "0.5.21",
        "default_chat_template_kwargs_sha256": (
            "8f9478fbfa762741141ea9170ddeaecf7c38c1839c353c3f5ee9c3eee1dd3635"
        ),
    }


def test_common_runtime_comparison_fails_closed() -> None:
    from copy import deepcopy

    from specdec_robustness.engines.sglang_engine import (
        COMMON_MODEL_FIELDS,
        COMMON_SERVER_FIELDS,
        compare_server_audits,
    )

    target = {
        "status": "matched",
        "observed_server": dict.fromkeys(COMMON_SERVER_FIELDS, "fixture"),
        "observed_model": dict.fromkeys(COMMON_MODEL_FIELDS, "fixture"),
    }
    target["observed_server"]["default_chat_template_kwargs_sha256"] = "hash"
    target["observed_server"]["speculative_algorithm"] = None
    speculative = deepcopy(target)
    speculative["observed_server"]["speculative_algorithm"] = "DFLASH"
    assert compare_server_audits(target, speculative)["status"] == "matched"
    result = compare_server_audits(target, speculative)
    assert result["deployment_equivalence_verified"] is False
    assert "actual_engine_commit" in result["unresolved_proofs"]
    speculative["observed_server"]["kv_cache_dtype"] = "fp8"
    assert compare_server_audits(target, speculative)["status"] == "mismatch"
    speculative = deepcopy(target)
    del speculative["observed_server"]["tokenizer_path"]
    assert compare_server_audits(target, speculative)["status"] == "unverified"
    assert compare_server_audits({}, {})["status"] == "unverified"
    speculative = deepcopy(target)
    speculative["observed_model"]["weight_version"] = "updated"
    assert compare_server_audits(target, speculative)["status"] == "mismatch"


@pytest.mark.parametrize(
    ("scope", "key", "left", "right"),
    [
        ("observed_server", "disable_radix_cache", True, 1),
        ("observed_server", "enable_deterministic_inference", False, 0),
        ("observed_server", "tp_size", 1, True),
        ("observed_server", "mamba_backend", 0.0, False),
    ],
)
def test_common_runtime_comparison_does_not_equate_bool_and_number(
    scope: str, key: str, left: object, right: object
) -> None:
    from copy import deepcopy

    from specdec_robustness.engines.sglang_engine import (
        COMMON_MODEL_FIELDS,
        COMMON_SERVER_FIELDS,
        compare_server_audits,
    )

    target: dict[str, Any] = {
        "status": "matched",
        "observed_server": dict.fromkeys(
            COMMON_SERVER_FIELDS + ("default_chat_template_kwargs_sha256",), "fixture"
        ),
        "observed_model": dict.fromkeys(COMMON_MODEL_FIELDS, "fixture"),
    }
    speculative = deepcopy(target)
    target[scope][key], speculative[scope][key] = left, right
    result = compare_server_audits(target, speculative)
    assert result["status"] == "mismatch"
    assert result["mismatches"] == [
        {"field": scope + "." + key, "target": left, "speculative": right}
    ]
    # int/float numeric equality is unchanged.
    target[scope][key], speculative[scope][key] = 1, 1.0
    assert compare_server_audits(target, speculative)["status"] == "matched"


@pytest.mark.parametrize("finish", [None, "abort", "content_filter"])
def test_noncompletion_finish_retains_text_as_incomplete(server, finish) -> None:
    endpoint, state = server
    state["response"]["choices"][0]["finish_reason"] = finish
    result = engine(endpoint).generate_requests([request()])[0]
    assert result.status == "incomplete"
    assert result.error and result.output_text == "answer"
