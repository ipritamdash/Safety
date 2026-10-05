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
