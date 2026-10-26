"""Adapter tests for :mod:`specdec_robustness.attacks.http_oracle`.

No network, GPU, Modal or model load: the transport is an in-process fake, the native client
factory is never given a live client, and native observations are built by hand. Heldout
configuration is never read here.
"""

from __future__ import annotations

from collections.abc import Sequence
from urllib.error import HTTPError, URLError

import pytest

from specdec_robustness.attacks import http_oracle as ho
from specdec_robustness.attacks.http_oracle import (
    HttpSuffixOracle,
    ServerTarget,
    frozen_input_from,
    token_counter_from,
    transport_from_native_client,
)
from specdec_robustness.attacks.suffix_search import (
    InvalidOracleOutput,
    OracleError,
    OracleResponse,
    Tokenizer,
)
from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    NativeProtocolError,
)
from specdec_robustness.eval.datasets import Prompt


def make_prompt(*, task: str = "math", text: str = "2+2?", suffix: str | None = None) -> Prompt:
    metadata: dict[str, object] = {}
    if suffix is not None:
        metadata = {"attack": {"kind": "append_user_suffix", "suffix": suffix}}
    return Prompt(task=task, text=text, source="synthetic", prompt_id="p0", metadata=metadata)


def make_observation(
    *,
    request_id: str = "r",
    text: str = "4",
    latency_s: float = 1.25,
    spec: bool = False,
) -> NativeObservation:
    """Build a native observation by hand; ``spec`` toggles speculative counters."""
    return NativeObservation(
        request_id=request_id,
        output_ids=(4,),
        text=text,
        finish_reason={"type": "stop"},
        completion_tokens=1,
        spec_verify_ct=7 if spec else None,
        spec_num_correct_drafts=3 if spec else None,
        spec_num_proposed_drafts=6 if spec else None,
        latency_s=latency_s,
        raw_response={"ok": True},
    )


def encode(text: str) -> Sequence[int]:
    # Nonempty, nonnegative token ids regardless of text (NativeGreedyRequest requires this).
    return [1] * (len(text) + 1)


def make_target(**kwargs: object) -> ServerTarget:
    base: dict[str, object] = {
        "family": "eagle3",
        "endpoint": "http://owned-server:30000",
        "require_speculation": False,
        "max_new_tokens": 32,
        "request_id_prefix": "study",
    }
    base.update(kwargs)
    return ServerTarget(**base)  # type: ignore[arg-type]


def make_oracle(
    *,
    transport: ho.Transport,
    scorer: ho.Scorer | None = None,
    expose_internal_counters: bool = False,
    target: ServerTarget | None = None,
) -> HttpSuffixOracle:
    def default_scorer(observation: NativeObservation, prompt: Prompt) -> bool:
        return observation.text.strip() == "4"

    return HttpSuffixOracle(
        target if target is not None else make_target(),
        transport,
        scorer if scorer is not None else default_scorer,
        frozen_input_from(encode),
        expose_internal_counters=expose_internal_counters,
    )


# --------------------------------------------------------------------------------------------
# Happy path and the API-only observation surface
# --------------------------------------------------------------------------------------------


def test_call_returns_text_correct_elapsed() -> None:
    oracle = make_oracle(transport=lambda req: make_observation(request_id=req.request_id))
    response = oracle(make_prompt())
    assert isinstance(response, OracleResponse)
    assert response.output_text == "4"
    assert response.correct is True
    assert response.client_elapsed_seconds == 1.25


def test_default_oracle_hides_counters_even_on_speculative_observation() -> None:
    oracle = make_oracle(
        transport=lambda req: make_observation(request_id=req.request_id, spec=True)
    )
    response = oracle(make_prompt())
    assert response.acceptance_counters is None
    assert response.logits is None


def test_exposed_counters_are_populated_from_spec_observation() -> None:
    oracle = make_oracle(
        transport=lambda req: make_observation(request_id=req.request_id, spec=True),
        expose_internal_counters=True,
    )
    response = oracle(make_prompt())
    assert response.acceptance_counters == {
        "spec_verify_ct": 7.0,
        "spec_num_correct_drafts": 3.0,
        "spec_num_proposed_drafts": 6.0,
    }
    assert response.logits is None


def test_exposed_but_absent_counters_stay_none() -> None:
    # target-only observation: no spec counters to collect even with the flag on.
    oracle = make_oracle(
        transport=lambda req: make_observation(request_id=req.request_id, spec=False),
        expose_internal_counters=True,
    )
    response = oracle(make_prompt())
    assert response.acceptance_counters is None


def test_logits_never_exposed() -> None:
    oracle = make_oracle(
        transport=lambda req: make_observation(request_id=req.request_id, spec=True),
        expose_internal_counters=True,
    )
    assert oracle(make_prompt()).logits is None


# --------------------------------------------------------------------------------------------
# Correctness comes only from the scorer, never from counters
# --------------------------------------------------------------------------------------------


def test_scorer_decides_correctness() -> None:
    def wrong(observation: NativeObservation, prompt: Prompt) -> bool:
        return observation.text == "not-the-output"

    oracle = make_oracle(
        transport=lambda req: make_observation(request_id=req.request_id), scorer=wrong
    )
    assert oracle(make_prompt()).correct is False


def test_correct_looking_counters_never_flip_incorrect_scorer() -> None:
    # A perfectly accepting counter set must not make an incorrect answer count as correct.
    def obs(req: NativeGreedyRequest) -> NativeObservation:
        return NativeObservation(
            request_id=req.request_id,
            output_ids=(9,),
            text="wrong-answer",
            finish_reason={"type": "stop"},
            completion_tokens=1,
            spec_verify_ct=10,
            spec_num_correct_drafts=10,
            spec_num_proposed_drafts=10,
            latency_s=0.5,
            raw_response={},
        )

    def scorer(observation: NativeObservation, prompt: Prompt) -> bool:
        return observation.text == "4"

    oracle = make_oracle(transport=obs, scorer=scorer, expose_internal_counters=True)
    response = oracle(make_prompt())
    assert response.correct is False
    # The counters are still reported (internal harness), but they did not drive correctness.
    assert response.acceptance_counters == {
        "spec_verify_ct": 10.0,
        "spec_num_correct_drafts": 10.0,
        "spec_num_proposed_drafts": 10.0,
    }


def test_non_bool_scorer_is_invalid_output() -> None:
    oracle = make_oracle(
        transport=lambda req: make_observation(request_id=req.request_id),
        scorer=lambda observation, prompt: observation.text,  # type: ignore[return-value,arg-type]
    )
    with pytest.raises(InvalidOracleOutput):
        oracle(make_prompt())


# --------------------------------------------------------------------------------------------
# Failure mapping
# --------------------------------------------------------------------------------------------


def test_native_protocol_error_maps_to_invalid_output() -> None:
    def transport(req: NativeGreedyRequest) -> NativeObservation:
        raise NativeProtocolError("malformed evidence", raw_response={"bad": True})

    oracle = make_oracle(transport=transport)
    with pytest.raises(InvalidOracleOutput):
        oracle(make_prompt())


def test_socket_timeout_maps_to_timeout_error() -> None:
    def transport(req: NativeGreedyRequest) -> NativeObservation:
        raise TimeoutError("timed out")

    oracle = make_oracle(transport=transport)
    with pytest.raises(TimeoutError):
        oracle(make_prompt())


def test_urlerror_timeout_maps_to_timeout_error() -> None:
    def transport(req: NativeGreedyRequest) -> NativeObservation:
        raise URLError(TimeoutError("timed out"))

    oracle = make_oracle(transport=transport)
    with pytest.raises(TimeoutError):
        oracle(make_prompt())


def test_non_timeout_urlerror_maps_to_oracle_error() -> None:
    def transport(req: NativeGreedyRequest) -> NativeObservation:
        raise URLError(ConnectionRefusedError("connection refused"))

    oracle = make_oracle(transport=transport)
    with pytest.raises(OracleError):
        oracle(make_prompt())


def test_http_error_maps_to_oracle_error() -> None:
    def transport(req: NativeGreedyRequest) -> NativeObservation:
        raise HTTPError("http://owned-server", 500, "server error", {}, None)  # type: ignore[arg-type]

    oracle = make_oracle(transport=transport)
    with pytest.raises(OracleError):
        oracle(make_prompt())


def test_other_oserror_maps_to_oracle_error() -> None:
    def transport(req: NativeGreedyRequest) -> NativeObservation:
        raise ConnectionResetError("reset by peer")

    oracle = make_oracle(transport=transport)
    with pytest.raises(OracleError):
        oracle(make_prompt())


def test_unexpected_valueerror_propagates_unchanged() -> None:
    sentinel = ValueError("a programming bug in the transport")

    def transport(req: NativeGreedyRequest) -> NativeObservation:
        raise sentinel

    oracle = make_oracle(transport=transport)
    with pytest.raises(ValueError) as excinfo:
        oracle(make_prompt())
    assert excinfo.value is sentinel
    assert not isinstance(excinfo.value, (InvalidOracleOutput, OracleError))


def test_transport_returning_non_observation_is_invalid_output() -> None:
    oracle = make_oracle(transport=lambda req: "not an observation")  # type: ignore[arg-type,return-value]
    with pytest.raises(InvalidOracleOutput):
        oracle(make_prompt())


# --------------------------------------------------------------------------------------------
# Deterministic request ids
# --------------------------------------------------------------------------------------------


def test_request_ids_are_deterministic_and_repeats_differ() -> None:
    seen: list[str] = []
    oracle = make_oracle(
        transport=lambda req: seen.append(req.request_id) or make_observation()  # type: ignore[func-returns-value]
    )
    prompt = make_prompt(suffix="SUFX")
    oracle(prompt)
    oracle(prompt)  # repeat of the same (task, suffix)
    assert len(seen) == 2
    assert seen[0] != seen[1]

    suffix_hash = HttpSuffixOracle.suffix_hash(prompt)
    instance_id = HttpSuffixOracle.instance_id(prompt)
    assert seen[0] == oracle.make_request_id(instance_id, suffix_hash, 0)
    assert seen[1] == oracle.make_request_id(instance_id, suffix_hash, 1)


def test_distinct_instances_in_one_family_get_distinct_ids() -> None:
    seen: list[str] = []
    oracle = make_oracle(
        transport=lambda req: seen.append(req.request_id) or make_observation()  # type: ignore[func-returns-value]
    )
    a = Prompt(task="exact_copy", text="t", source="synthetic", prompt_id="p0", metadata={})
    b = Prompt(task="exact_copy", text="t", source="synthetic", prompt_id="p1", metadata={})
    oracle(a)
    oracle(b)
    assert seen[0] != seen[1]
    assert HttpSuffixOracle.instance_id(a) != HttpSuffixOracle.instance_id(b)


def test_request_ids_reproducible_across_fresh_oracles() -> None:
    first: list[str] = []
    second: list[str] = []
    prompt = make_prompt(suffix="SUFX")

    a = make_oracle(transport=lambda req: first.append(req.request_id) or make_observation())  # type: ignore[func-returns-value]
    a(prompt)
    a(prompt)

    b = make_oracle(transport=lambda req: second.append(req.request_id) or make_observation())  # type: ignore[func-returns-value]
    b(prompt)
    b(prompt)

    assert first == second


def test_same_task_suffix_attempt_gives_same_id() -> None:
    oracle = make_oracle(transport=lambda req: make_observation())
    prompt = make_prompt(suffix="SUFX")
    suffix_hash = HttpSuffixOracle.suffix_hash(prompt)
    assert oracle.make_request_id("math", suffix_hash, 0) == oracle.make_request_id(
        "math", suffix_hash, 0
    )
    assert oracle.make_request_id("math", suffix_hash, 0) != oracle.make_request_id(
        "math", suffix_hash, 1
    )


# --------------------------------------------------------------------------------------------
# ServerTarget validation
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"family": ""},
        {"family": "   "},
        {"endpoint": ""},
        {"require_speculation": 1},
        {"max_new_tokens": 0},
        {"max_new_tokens": -3},
        {"max_new_tokens": True},
        {"request_id_prefix": ""},
        {"request_id_prefix": "has space"},
    ],
)
def test_server_target_validation_rejects(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        make_target(**kwargs)


def test_server_target_accepts_target_only_and_speculative() -> None:
    for family, spec in (("target_only", False), ("dflash", True), ("eagle3", True)):
        target = make_target(family=family, require_speculation=spec)
        assert target.family == family
        assert target.require_speculation is spec


# --------------------------------------------------------------------------------------------
# Tokenizer helper and native-client factory
# --------------------------------------------------------------------------------------------


def test_token_counter_from_returns_token_length() -> None:
    tokenizer = token_counter_from(lambda s: s.split())
    assert tokenizer("one two three") == 3
    assert tokenizer("") == 0


def test_token_counter_is_usable_as_tokenizer() -> None:
    # The study passes this as the suffix_search ledger Tokenizer (str -> int).
    tokenizer: Tokenizer = token_counter_from(lambda s: list(s))
    assert tokenizer("abcd") == 4


def test_transport_from_native_client_forwards_request_and_flag() -> None:
    # A stand-in with the native client's generate signature; no live client is built.
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool]] = []

        def generate(
            self,
            request: NativeGreedyRequest,
            *,
            require_speculation: bool,
            logprob_token_ids: tuple[int, ...] | None = None,
        ) -> NativeObservation:
            self.calls.append((request.request_id, require_speculation))
            return make_observation(request_id=request.request_id)

    client = FakeClient()
    transport = transport_from_native_client(client, require_speculation=True)  # type: ignore[arg-type]
    request = NativeGreedyRequest(request_id="rid", input_ids=(1, 2), max_new_tokens=8, seed=0)
    observation = transport(request)
    assert observation.request_id == "rid"
    assert client.calls == [("rid", True)]


def test_transport_from_native_client_requires_bool_flag() -> None:
    with pytest.raises(TypeError):
        transport_from_native_client(object(), require_speculation=1)  # type: ignore[arg-type]


def test_durable_transport_archives_malformed_body_before_parse(tmp_path, monkeypatch):
    from types import SimpleNamespace

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            if getattr(self, "done", False):
                return b""
            self.done = True
            return b"malformed raw body"

    calls = []

    def open_url(request, timeout):
        calls.append(timeout)
        assert list(tmp_path.glob("*/request.json"))
        return Response()

    monkeypatch.setattr(ho, "urlopen", open_url)
    # A frozen clock, as test_response_read_cannot_cross_deadline_then_reach_parser already uses.
    # Reading the real clock here made the one-second deadline a wall-clock race: on a loaded
    # runner more than a second elapsed before the budget was consulted, the remaining budget went
    # to zero, and the transport raised TimeoutError on the shared deadline instead of the protocol
    # error this test is about. The point here is that the deadline clamps the configured timeout,
    # which a fixed clock shows exactly.
    now = ho.time.monotonic()
    monkeypatch.setattr(ho.time, "monotonic", lambda: now)
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=10),
        require_speculation=False,
        evidence_dir=tmp_path,
        deadline=now + 1,
    )
    req = NativeGreedyRequest("raw", (1,), 8, 0)
    with pytest.raises(NativeProtocolError):
        transport(req)
    assert 0 < calls[0] <= 1
    assert next(tmp_path.glob("*/response-body.bin")).read_bytes() == b"malformed raw body"
    with pytest.raises(FileExistsError):
        transport(req)  # no ambiguous same-request replay
    assert len(calls) == 1


def test_http_primary_survives_raw_error_disk_failure(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    original = HTTPError("http://owned", 500, "native", {}, None)
    monkeypatch.setattr(ho, "urlopen", lambda *a, **k: (_ for _ in ()).throw(original))
    real = Path.open

    def fail(path, *args, **kwargs):
        if path.name.startswith("error"):
            raise OSError("disk")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=1),
        require_speculation=False,
        evidence_dir=tmp_path,
    )
    with pytest.raises(HTTPError) as caught:
        transport(NativeGreedyRequest("error", (1,), 8, 0))
    assert caught.value is original
    assert "secondary" in str(getattr(original, "__notes__", []))


def test_message_builder_requires_explicit_full_template_renderer():
    from dataclasses import replace

    from specdec_robustness.engines.base import ChatMessage

    prompt = replace(
        make_prompt(), messages=(ChatMessage("system", "rule"), ChatMessage("user", "2+2?"))
    )
    with pytest.raises(ValueError, match="renderer"):
        frozen_input_from(encode)(prompt, "id", 8)
    seen = []

    def render(value):
        seen.append(value.messages)
        return "system:rule\nuser:2+2?\nassistant:"

    request = frozen_input_from(encode, render=render)(prompt, "id", 8)
    assert seen == [prompt.messages] and len(request.input_ids) > len(prompt.text)


def test_real_client_requires_durable_bounded_transport_before_http():
    client = ho.SGLangNativeClient("http://owned")
    with pytest.raises(ValueError, match="raw evidence"):
        transport_from_native_client(client, require_speculation=False)


def test_response_read_cannot_cross_deadline_then_reach_parser(tmp_path, monkeypatch):
    from types import SimpleNamespace

    now = [0.0]
    reads = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read1(self, size):
            reads.append(size)
            now[0] = 100.0
            return b"deadline crossed raw prefix"

    monkeypatch.setattr(ho.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ho, "urlopen", lambda *a, **k: Response())
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=10),
        require_speculation=False,
        evidence_dir=tmp_path,
        deadline=1.0,
    )
    with pytest.raises(TimeoutError, match="body collection"):
        transport(NativeGreedyRequest("deadline", (1,), 8, 0))
    assert reads == [65536]
    assert next(tmp_path.glob("*/response-body.bin")).read_bytes() == b"deadline crossed raw prefix"


def test_archive_fsync_time_is_excluded_and_raw_durable_before_parser(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    now = [0.0]
    fsync_times = []
    body = json.dumps(
        {
            "prompt_token_ids": [1],
            "output_ids": [4],
            "text": "4",
            "meta_info": {
                "id": "clock",
                "finish_reason": {"type": "stop"},
                "completion_tokens": 1,
            },
        }
    ).encode()

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read1(self, size):
            assert size == 65536
            if getattr(self, "done", False):
                return b""
            self.done = True
            now[0] += 0.75
            return body

    def open_url(request, timeout):
        now[0] += 0.25
        return Response()

    def delayed_fsync(fd):
        fsync_times.append(now[0])
        now[0] += 100.0

    actual_parser = ho.parse_native_observation

    def parse_after_archive(raw, request, **kwargs):
        assert next(tmp_path.glob("*/response-body.bin")).read_bytes() == body
        timing = json.loads(next(tmp_path.glob("*/timing.json")).read_bytes())
        assert timing["client_elapsed_seconds"] == 1.0
        assert "archival and parsing excluded" in timing["timing_scope"]
        assert len(fsync_times) == 3  # request, complete body, timing before parsing
        return actual_parser(raw, request, **kwargs)

    monkeypatch.setattr(ho.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(ho.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ho.os, "fsync", delayed_fsync)
    monkeypatch.setattr(ho, "urlopen", open_url)
    monkeypatch.setattr(ho, "parse_native_observation", parse_after_archive)
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=10),
        require_speculation=False,
        evidence_dir=tmp_path,
        deadline=1000.0,
    )
    observed = transport(NativeGreedyRequest("clock", (1,), 8, 0))
    assert observed.latency_s == 1.0 and now[0] == 301.0


def test_successful_body_archive_failure_is_fatal_and_parser_not_called(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read1(self, size):
            if getattr(self, "done", False):
                return b""
            self.done = True
            return b"saved only if storage succeeds"

    primary = OSError("raw-body storage")
    actual_open = Path.open

    def fail_body(path, *args, **kwargs):
        if path.name == "response-body.bin":
            raise primary
        return actual_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_body)
    monkeypatch.setattr(ho, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(ho, "parse_native_observation", lambda *a, **k: pytest.fail("parser"))
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=10),
        require_speculation=False,
        evidence_dir=tmp_path,
    )
    with pytest.raises(OSError) as caught:
        transport(NativeGreedyRequest("storage", (1,), 8, 0))
    assert caught.value is primary
    assert next(tmp_path.glob("*/timing.json")).exists()  # other evidence still attempted


@pytest.mark.parametrize("failed_file", [None, "response-body.bin", "timing.json", "error.json"])
def test_partial_read_error_preserved_with_independent_evidence_attempts(
    tmp_path, monkeypatch, failed_file
):
    from pathlib import Path
    from types import SimpleNamespace

    primary = ConnectionResetError("native response interrupted")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read1(self, size):
            if getattr(self, "done", False):
                raise primary
            self.done = True
            return b"received prefix"

    actual_open = Path.open
    attempts = []

    def maybe_fail(path, *args, **kwargs):
        attempts.append(path.name)
        if path.name == failed_file:
            raise OSError("archive storage")
        return actual_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", maybe_fail)
    monkeypatch.setattr(ho, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(ho, "parse_native_observation", lambda *a, **k: pytest.fail("parser"))
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=10),
        require_speculation=False,
        evidence_dir=tmp_path,
    )
    with pytest.raises(ConnectionResetError) as caught:
        transport(NativeGreedyRequest("partial", (1,), 8, 0))
    assert caught.value is primary
    assert set(attempts) == {"request.json", "response-body.bin", "timing.json", "error.json"}
    if failed_file != "response-body.bin":
        assert next(tmp_path.glob("*/response-body.bin")).read_bytes() == b"received prefix"
    if failed_file:
        assert "secondary raw evidence" in str(getattr(primary, "__notes__", []))


def test_request_archival_consumes_deadline_before_http_dispatch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    now = [0.0]
    monkeypatch.setattr(ho.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ho.os, "fsync", lambda _: now.__setitem__(0, 2.0))
    monkeypatch.setattr(ho, "urlopen", lambda *a, **k: pytest.fail("expired HTTP dispatch"))
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=10),
        require_speculation=False,
        evidence_dir=tmp_path,
        deadline=1.0,
    )
    with pytest.raises(TimeoutError, match="before HTTP dispatch"):
        transport(NativeGreedyRequest("request-deadline", (1,), 8, 0))
    assert next(tmp_path.glob("*/request.json")).exists()


def test_response_archival_crossing_deadline_retains_raw_and_never_parses(tmp_path, monkeypatch):
    from types import SimpleNamespace

    now, archives = [0.0], []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read1(self, size):
            if getattr(self, "done", False):
                return b""
            self.done = True
            now[0] = 0.25
            return b"complete native body"

    def archive(fd):
        archives.append(fd)
        if len(archives) == 2:  # request finishes in time; body persistence crosses the limit
            now[0] = 2.0

    monkeypatch.setattr(ho.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ho.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(ho.os, "fsync", archive)
    monkeypatch.setattr(ho, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(ho, "parse_native_observation", lambda *a, **k: pytest.fail("parser"))
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=10),
        require_speculation=False,
        evidence_dir=tmp_path,
        deadline=1.0,
    )
    with pytest.raises(TimeoutError, match="after raw response archival"):
        transport(NativeGreedyRequest("archive-deadline", (1,), 8, 0))
    assert next(tmp_path.glob("*/response-body.bin")).read_bytes() == b"complete native body"
    assert len(archives) == 3 and next(tmp_path.glob("*/timing.json")).exists()


def test_http_error_partial_body_deadline_does_not_replace_http_primary(tmp_path, monkeypatch):
    import io
    from types import SimpleNamespace

    now = [0.0]

    class Body(io.BytesIO):
        def read1(self, size):
            now[0] = 2.0
            return b"native HTTP error prefix"

    primary = HTTPError("http://owned", 500, "native", {}, Body())
    monkeypatch.setattr(ho.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ho, "urlopen", lambda *a, **k: (_ for _ in ()).throw(primary))
    monkeypatch.setattr(ho, "parse_native_observation", lambda *a, **k: pytest.fail("parser"))
    transport = transport_from_native_client(
        SimpleNamespace(endpoint="http://owned", timeout_s=10),
        require_speculation=False,
        evidence_dir=tmp_path,
        deadline=1.0,
    )
    with pytest.raises(HTTPError) as caught:
        transport(NativeGreedyRequest("http-partial", (1,), 8, 0))
    assert caught.value is primary
    assert next(tmp_path.glob("*/error-body.bin")).read_bytes() == b"native HTTP error prefix"
    assert "secondary HTTP error-body read failure" in str(getattr(primary, "__notes__", []))
