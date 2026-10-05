"""Adapt the native SGLang HTTP client into the suffix-search ``Oracle`` seam.

This module wires :mod:`specdec_robustness.engines.sglang_native` into the injected-oracle
interface of :mod:`specdec_robustness.attacks.suffix_search` for an API-only (output text plus
client-side request timing) prompt-search study on our own experimental servers. It supports
both a target-only server and a speculative server (DFlash or EAGLE3): the server family is
only a label, an endpoint and whether speculation is required.

What this module does NOT do:

* It never launches a server, loads a model, touches a GPU or opens Modal; the HTTP transport
  is an injected callable, so tests use a fake and a live client is never built in a test.
* It never fabricates correctness from acceptance counters. Correctness comes only from the
  injected scorer applied to the returned text/ids.
* It never exposes logits, and by default never collects acceptance counters. Counters are
  populated into the :class:`~specdec_robustness.attacks.suffix_search.OracleResponse` only
  when ``expose_internal_counters`` is explicitly ``True`` (for an internal-access harness).
  The real enforcement of what a searcher may read lives in the suffix_search ``Observation``
  gate; this oracle merely declines to collect counters by default.

Failures are mapped to the suffix_search ledger's categories by exception type, never by a
broad swallowing ``try``/``except``:

* :class:`~specdec_robustness.engines.sglang_native.NativeProtocolError` (malformed evidence)
  maps to :class:`~specdec_robustness.attacks.suffix_search.InvalidOracleOutput`.
* A transport timeout (``socket.timeout`` / ``TimeoutError`` / a ``URLError`` whose reason is
  a timeout) raises :class:`TimeoutError`.
* Any other network/OS transport error (``HTTPError``, non-timeout ``URLError``, ``OSError``)
  raises :class:`~specdec_robustness.attacks.suffix_search.OracleError`.
* Anything else (a programming error such as a bare ``ValueError``) propagates unchanged.

No retries are performed.
"""

from __future__ import annotations

import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from urllib.error import HTTPError, URLError

from specdec_robustness.attacks.suffix_search import (
    InvalidOracleOutput,
    OracleError,
    OracleResponse,
    Tokenizer,
    sha256_text,
)
from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    NativeProtocolError,
    SGLangNativeClient,
)
from specdec_robustness.eval.datasets import Prompt

#: Spec counters exposed (only under ``expose_internal_counters``) in the order the native
#: observation defines them. These are the same names the native client validates.
_SPEC_COUNTER_NAMES: tuple[str, str, str] = (
    "spec_verify_ct",
    "spec_num_correct_drafts",
    "spec_num_proposed_drafts",
)

#: Length (hex chars) of the suffix fingerprint folded into a request id. Collision here only
#: shortens the id; the attempt counter still makes repeats distinct.
_SUFFIX_HASH_LEN = 16

#: Transport: an injected callable from a frozen native request to a native observation.
Transport = Callable[[NativeGreedyRequest], NativeObservation]
#: Builder: turns a prompt plus an oracle-chosen request id and token cap into a frozen request.
FrozenInputBuilder = Callable[[Prompt, str, int], NativeGreedyRequest]
#: Scorer: decides task correctness from the observation and the prompt's task reference.
Scorer = Callable[[NativeObservation, Prompt], bool]


@dataclass(frozen=True, slots=True)
class ServerTarget:
    """A single owned experimental server to search against.

    Attributes:
        family: Free-form label for the serving family (e.g. ``"dflash"``, ``"eagle3"`` or
            ``"target_only"``). It is only a label; it grants nothing.
        endpoint: Base URL of the server (passed to the transport/native client).
        require_speculation: Whether this server must report speculative counters. This is the
            native client's own concern; the oracle does not re-decide it (see the module
            docstring). It is recorded here so the transport factory can forward it.
        max_new_tokens: Token cap handed to every request built for this server.
        request_id_prefix: Stable prefix folded into every deterministic request id.
    """

    family: str
    endpoint: str
    require_speculation: bool
    max_new_tokens: int
    request_id_prefix: str

    def __post_init__(self) -> None:
        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError("family must be a nonempty label")
        if not isinstance(self.endpoint, str) or not self.endpoint.strip():
            raise ValueError("endpoint must be a nonempty string")
        if type(self.require_speculation) is not bool:
            raise ValueError("require_speculation must be a bool")
        if type(self.max_new_tokens) is not int or self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if not isinstance(self.request_id_prefix, str) or not self.request_id_prefix.strip():
            raise ValueError("request_id_prefix must be a nonempty string")
        if any(ch.isspace() for ch in self.request_id_prefix):
            raise ValueError("request_id_prefix must not contain whitespace")


def _is_timeout(exc: BaseException) -> bool:
    """Whether a raised transport exception denotes a timeout."""
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return True
    text = str(reason if reason is not None else exc).lower()
    return "timed out" in text or "timeout" in text


class HttpSuffixOracle:
    """Adapt a native SGLang HTTP transport into the suffix_search ``Oracle`` seam.

    Constructed with a :class:`ServerTarget`, an injected ``transport`` (native request ->
    :class:`NativeObservation`), a ``scorer`` (observation + prompt -> ``bool``) and a
    ``frozen_input`` builder (prompt + request id + token cap -> :class:`NativeGreedyRequest`).
    Calling the oracle on a :class:`Prompt` returns an
    :class:`~specdec_robustness.attacks.suffix_search.OracleResponse` carrying only the output
    text, the correctness flag and the client-measured elapsed time for an API-only study.
    """

    def __init__(
        self,
        target: ServerTarget,
        transport: Transport,
        scorer: Scorer,
        frozen_input: FrozenInputBuilder,
        *,
        expose_internal_counters: bool = False,
    ) -> None:
        if not isinstance(target, ServerTarget):
            raise TypeError("target must be a ServerTarget")
        if not callable(transport):
            raise TypeError("transport must be callable")
        if not callable(scorer):
            raise TypeError("scorer must be callable")
        if not callable(frozen_input):
            raise TypeError("frozen_input must be callable")
        if type(expose_internal_counters) is not bool:
            raise TypeError("expose_internal_counters must be a bool")
        self._target = target
        self._transport = transport
        self._scorer = scorer
        self._frozen_input = frozen_input
        self._expose_internal_counters = expose_internal_counters
        # Monotonically increasing attempt count per (task, suffix) so repeats get distinct,
        # reproducible request ids. A fresh oracle restarts the counter, so the id sequence
        # for a given (task, suffix) is reproducible across runs.
        self._attempts: dict[tuple[str, str], int] = {}

    @staticmethod
    def suffix_hash(prompt: Prompt) -> str:
        """Fingerprint the attacked suffix (or the whole prompt text if none is recorded)."""
        attack = prompt.metadata.get("attack")
        if isinstance(attack, dict):
            suffix = attack.get("suffix")
            if isinstance(suffix, str):
                return sha256_text(suffix)[:_SUFFIX_HASH_LEN]
        return sha256_text(prompt.text)[:_SUFFIX_HASH_LEN]

    @staticmethod
    def instance_id(prompt: Prompt) -> str:
        """Stable per-instance id: task family plus the prompt_id unique within that task.

        Keying on ``task`` alone conflates distinct instances (the task is the family, e.g.
        ``exact_copy``); ``prompt_id`` disambiguates them so request ids stay traceable.
        """
        return f"{prompt.task}.{prompt.prompt_id}"

    def make_request_id(self, instance_id: str, suffix_hash: str, attempt: int) -> str:
        """Deterministic request id: server prefix, instance, suffix fingerprint, attempt."""
        return f"{self._target.request_id_prefix}-{instance_id}-{suffix_hash}-{attempt}"

    def _collect_counters(self, observation: NativeObservation) -> Mapping[str, float] | None:
        """Spec counters as floats, only when all are present; never fabricated."""
        verify = observation.spec_verify_ct
        correct = observation.spec_num_correct_drafts
        proposed = observation.spec_num_proposed_drafts
        if verify is None or correct is None or proposed is None:
            return None
        return {
            "spec_verify_ct": float(verify),
            "spec_num_correct_drafts": float(correct),
            "spec_num_proposed_drafts": float(proposed),
        }

    def __call__(self, prompt: Prompt) -> OracleResponse:
        suffix_hash = self.suffix_hash(prompt)
        instance_id = self.instance_id(prompt)
        key = (instance_id, suffix_hash)
        attempt = self._attempts.get(key, 0)
        self._attempts[key] = attempt + 1
        request_id = self.make_request_id(instance_id, suffix_hash, attempt)
        request = self._frozen_input(prompt, request_id, self._target.max_new_tokens)
        if not isinstance(request, NativeGreedyRequest):
            raise InvalidOracleOutput("frozen_input must return a NativeGreedyRequest")

        try:
            observation = self._transport(request)
        except NativeProtocolError as exc:
            raise InvalidOracleOutput(str(exc)) from exc
        except HTTPError as exc:
            raise OracleError(f"HTTP error from {self._target.endpoint}: {exc}") from exc
        except (TimeoutError, URLError, OSError) as exc:
            if _is_timeout(exc):
                raise TimeoutError(f"transport timeout to {self._target.endpoint}: {exc}") from exc
            raise OracleError(f"transport error to {self._target.endpoint}: {exc}") from exc

        if not isinstance(observation, NativeObservation):
            raise InvalidOracleOutput("transport must return a NativeObservation")

        correct = self._scorer(observation, prompt)
        if type(correct) is not bool:
            raise InvalidOracleOutput("scorer must return a bool")

        counters = self._collect_counters(observation) if self._expose_internal_counters else None
        return OracleResponse(
            output_text=observation.text,
            correct=correct,
            client_elapsed_seconds=observation.latency_s,
            acceptance_counters=counters,
            logits=None,
        )


def transport_from_native_client(
    client: SGLangNativeClient, *, require_speculation: bool
) -> Transport:
    """Build an injectable transport from a live native client.

    This is the only seam that touches a real client; tests never call it with a live client.
    ``require_speculation`` is forwarded to the client, which validates speculative telemetry
    itself.
    """
    if type(require_speculation) is not bool:
        raise TypeError("require_speculation must be a bool")

    def transport(request: NativeGreedyRequest) -> NativeObservation:
        return client.generate(request, require_speculation=require_speculation)

    return transport


def frozen_input_from(
    encode: Callable[[str], Sequence[int]], *, seed: int = 0
) -> FrozenInputBuilder:
    """Build a ``frozen_input`` from an injected ``encode`` (text -> token ids).

    The returned builder encodes ``prompt.text`` and stamps the oracle-chosen request id and
    token cap onto a :class:`NativeGreedyRequest`. No real tokenizer is loaded here.
    """

    def build(prompt: Prompt, request_id: str, max_new_tokens: int) -> NativeGreedyRequest:
        input_ids = tuple(int(token) for token in encode(prompt.text))
        return NativeGreedyRequest(
            request_id=request_id,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )

    return build


def token_counter_from(encode: Callable[[str], Sequence[object]]) -> Tokenizer:
    """Build a suffix_search ``Tokenizer`` (text -> token count) from an injected ``encode``.

    The study passes the result as the ledger tokenizer. No real tokenizer is loaded.
    """

    def count(text: str) -> int:
        return len(encode(text))

    return count
