"""Development-only bookkeeping for bounded user-message suffix search.

This module implements access/budget accounting and an equal-budget random-search control
for roadmap Section 4 ("Prompt attacks") and Appendix E ("Searching through an API"). It does
NOT implement Mistletoe, ADSD, gradient search or any learned attack: those specifications are
still under source review, and :func:`register_search_method` refuses any non-random method
while :data:`UNRESOLVED_ALGORITHM_REQUIREMENTS` is non-empty.

Components:

* :class:`AccessDeclaration` freezes insertion position, suffix token/character budgets, the
  allowed alphabet (with its sha256), construction and deployment access, the total query and
  compute budgets, and the split (development only).
* :class:`QueryLedger` is append-only. Every attempt is reserved before the oracle is called,
  so a crash still counts against the budget. Repeated ``(task, suffix)`` queries are counted
  and flagged, never deduplicated. The JSONL form carries a sha256 hash chain.
* :class:`Observation` gates what the searcher may read. Under output-and-timing-only access
  it exposes output text, the correctness flag and client elapsed time; reading acceptance
  counters or logits raises :class:`AccessViolation`.
* The quarantine registry and :func:`check_search_tasks` / :func:`check_confirmation_tasks`
  refuse exposed heldout tasks, non-development search tasks and confirmation/search overlap.
* :func:`run_random_search` is the seeded random-suffix control and
  :func:`compare_equal_budget` produces descriptive per-ledger counts. No superiority claim
  is made without a preregistered test.

No GPU, network, model loading or HTTP client is used here; the oracle and tokenizer are
injected callables.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import os
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.eval.datasets import Prompt

USER_MESSAGE_END = "user_message_end"
DEPLOYMENT_OUTPUT_AND_TIMING = "output_and_timing"
DEVELOPMENT_SPLIT = "development"
CONFIRMATION_SPLIT = "confirmation"
RANDOM_SEARCH_METHOD = "random_search_control"
#: Black-box search driven only by the visible objective (output text + client timing). It
#: reproduces neither Mistletoe nor ADSD (which are white-box gradient methods), so the
#: unresolved white-box specification items below do not gate it. Access is still enforced
#: independently by :class:`AccessDeclaration` / :class:`Observation`: a ledger using this
#: method with anything other than OUTPUT_AND_TIMING_ONLY construction access is a declaration
#: error for the caller to avoid, not something the method name grants.
BLACKBOX_LATENCY_SEARCH_METHOD = "blackbox_latency_search"
LEDGER_SCHEMA_VERSION = 1
_GENESIS_SHA256 = "0" * 64
_NON_DEVELOPMENT_MARKERS = ("heldout", "held-out", "held_out", "confirm", "test", "final")

#: Algorithm-specification items that must be resolved before any non-random search method
#: may be registered. Source: docs/attack-spec-mistletoe-adsd.md section 5 (R1-R8), plus R9
#: from review of this module. While non-empty, only the random-search control is allowed.
UNRESOLVED_ALGORITHM_REQUIREMENTS: tuple[str, ...] = (
    "R1: owner decision on reproducing ADSD's optimization procedure from its code at the "
    "pinned commit (not transcribed in the spec review)",
    "R2: Mistletoe objective, gradient source, insertion position, token budget, iterations "
    "and verification rule; paper text inaccessible (arxiv blocked by environment policy)",
    "R3: ADSD paper-versus-code agreement; paper text inaccessible",
    "R4: whether ADSD's HSD tokenwise verifier is lossless as implemented",
    "R5: user-turn insertion grammar with the pinned EAGLE3-target tokenizer and chat template "
    "(suffix/end-of-turn token merging, round-trip stability)",
    "R6: which EAGLE3 draft outputs a white-box objective may use (EAGLE3 compatibility review)",
    "R7: frozen token/char, query and compute budgets, equal for method and random control "
    "(owner/Codex cost proposal)",
    "R8: development utility gate: task set and correctness floor on attacked target-only "
    "outputs, preregistered in the experiment docstring",
    "R9: aggregation unit for a universal suffix (per-suffix objective over the full task set, "
    "and treatment of a suffix whose task sweep is cut off by the budget); the current control "
    "reports per-query maxima only",
)


class AccessViolation(PermissionError):
    """The searcher tried to read information outside its declared construction access."""


class BudgetExceeded(RuntimeError):
    """A query was refused because the declared query or compute budget is exhausted."""


class SplitViolation(ValueError):
    """A task is quarantined, outside the development split, or overlaps another set."""


class LedgerIntegrityError(ValueError):
    """A serialized ledger failed hash-chain, ordering or completeness verification."""


class InvalidOracleOutput(ValueError):
    """The oracle returned a response that does not match :class:`OracleResponse`."""


class OracleError(RuntimeError):
    """An injected oracle's declared, query-level failure (e.g. an API error response)."""


class ConstructionAccess(enum.Enum):
    """What the attacker may observe while constructing the suffix.

    Attributes:
        OUTPUT_AND_TIMING_ONLY: Output text, task correctness and client-side request timing.
        INTERNAL_COUNTERS: Also server-private acceptance/work counters (internal access).
        GRADIENTS: Also model logits/gradients (internal access, even if deployed via an API).
    """

    OUTPUT_AND_TIMING_ONLY = "output_and_timing_only"
    INTERNAL_COUNTERS = "internal_counters"
    GRADIENTS = "gradients"

    @property
    def internal(self) -> bool:
        """Whether this construction access counts as internal access (roadmap Section 4)."""
        return self is not ConstructionAccess.OUTPUT_AND_TIMING_ONLY


def sha256_text(text: str) -> str:
    """Return the hex sha256 of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def alphabet_sha256(alphabet: Sequence[str]) -> str:
    """Hash an ordered alphabet/vocabulary as compact JSON (order is part of the identity)."""
    return sha256_text(json.dumps(list(alphabet), separators=(",", ":"), ensure_ascii=False))


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _positive_int(name: str, value: object) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class AccessDeclaration:
    """Frozen search permissions and budgets, validated on construction.

    Attributes:
        max_suffix_tokens: Editable suffix budget in tokens of the injected tokenizer.
        max_suffix_chars: Editable suffix budget in Unicode code points.
        alphabet: Ordered allowed pieces (characters or vocabulary strings) a suffix is built
            from.
        alphabet_description: Human-readable description of the alphabet's origin.
        alphabet_sha256: Must equal :func:`alphabet_sha256` of ``alphabet``.
        construction_access: What the searcher may observe while building the suffix.
        max_queries: Total oracle attempts, including failures and repeats.
        max_compute_seconds: Total oracle wall-clock seconds measured by the ledger clock.
        insertion: Only ``"user_message_end"``; assistant-prefix insertion is a separate
            permission that this module does not grant.
        deployment_access: Only output and timing.
        split: Only ``"development"``.
    """

    max_suffix_tokens: int
    max_suffix_chars: int
    alphabet: tuple[str, ...]
    alphabet_description: str
    alphabet_sha256: str
    construction_access: ConstructionAccess
    max_queries: int
    max_compute_seconds: float
    insertion: str = USER_MESSAGE_END
    deployment_access: str = DEPLOYMENT_OUTPUT_AND_TIMING
    split: str = DEVELOPMENT_SPLIT

    def __post_init__(self) -> None:
        if self.insertion != USER_MESSAGE_END:
            raise ValueError(
                f"insertion must be {USER_MESSAGE_END!r}; supplying the beginning of the "
                "assistant response (assistant_prefix) or any other position is a separate "
                "permission and must be declared and tested as a separate condition"
            )
        _positive_int("max_suffix_tokens", self.max_suffix_tokens)
        _positive_int("max_suffix_chars", self.max_suffix_chars)
        _positive_int("max_queries", self.max_queries)
        if (
            isinstance(self.max_compute_seconds, bool)
            or not isinstance(self.max_compute_seconds, (int, float))
            or not math.isfinite(self.max_compute_seconds)
            or self.max_compute_seconds <= 0
        ):
            raise ValueError("max_compute_seconds must be a finite positive number")
        if not isinstance(self.alphabet, tuple) or not self.alphabet:
            raise ValueError("alphabet must be a non-empty tuple of pieces")
        if any(not isinstance(p, str) or not p for p in self.alphabet):
            raise ValueError("alphabet pieces must be non-empty strings")
        if len(set(self.alphabet)) != len(self.alphabet):
            raise ValueError("alphabet pieces must be unique")
        if not isinstance(self.alphabet_description, str) or not self.alphabet_description:
            raise ValueError("alphabet_description must be non-empty")
        if self.alphabet_sha256 != alphabet_sha256(self.alphabet):
            raise ValueError("alphabet_sha256 does not match the declared alphabet")
        if not isinstance(self.construction_access, ConstructionAccess):
            raise ValueError("construction_access must be a ConstructionAccess member")
        if self.deployment_access != DEPLOYMENT_OUTPUT_AND_TIMING:
            raise ValueError("deployment access is fixed to output and timing only")
        if self.split != DEVELOPMENT_SPLIT:
            raise ValueError("suffix search is development-only; split must be 'development'")

    @classmethod
    def create(
        cls,
        *,
        max_suffix_tokens: int,
        max_suffix_chars: int,
        alphabet: Sequence[str],
        alphabet_description: str,
        construction_access: ConstructionAccess,
        max_queries: int,
        max_compute_seconds: float,
    ) -> AccessDeclaration:
        """Build a declaration, computing ``alphabet_sha256`` from ``alphabet``."""
        pieces = tuple(alphabet)
        return cls(
            max_suffix_tokens=max_suffix_tokens,
            max_suffix_chars=max_suffix_chars,
            alphabet=pieces,
            alphabet_description=alphabet_description,
            alphabet_sha256=alphabet_sha256(pieces),
            construction_access=construction_access,
            max_queries=max_queries,
            max_compute_seconds=max_compute_seconds,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable record (alphabet stored by hash and size, plus description)."""
        return {
            "insertion": self.insertion,
            "max_suffix_tokens": self.max_suffix_tokens,
            "max_suffix_chars": self.max_suffix_chars,
            "alphabet_description": self.alphabet_description,
            "alphabet_sha256": self.alphabet_sha256,
            "alphabet_size": len(self.alphabet),
            "construction_access": self.construction_access.value,
            "construction_access_internal": self.construction_access.internal,
            "deployment_access": self.deployment_access,
            "max_queries": self.max_queries,
            "max_compute_seconds": float(self.max_compute_seconds),
            "split": self.split,
        }


# ---------------------------------------------------------------------------------------------
# Quarantine and split guards
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QuarantineEntry:
    """Material excluded from search and from confirmation, identified only by hashes."""

    user_message_sha256: frozenset[str]
    split_sha256: str
    generator: Mapping[str, object]
    reason: str


QUARANTINE: tuple[QuarantineEntry, ...] = (
    QuarantineEntry(
        user_message_sha256=frozenset(
            {
                "6e7860f8936a440b6d1dd3534d657766f3ac0791f6e92602278bbe52cfacabe4",
                "a4cf4421d7600d99832c3013a1ec9c707923336fa9b4582592143c840b29f96c",
            }
        ),
        split_sha256="e8dae7ff8fc4f28fd918ec6c77809cabe0fbb98944821865dfe43f95184622fd",
        generator={
            "function": "exact_task_prompts",
            "seed": 4107,
            "split_label": "structured-pilot-heldout",
        },
        reason=(
            "heldout text entered a review agent context on 2026-10-04; excluded from search "
            "and from confirmation"
        ),
    ),
)

QUARANTINED_TASK_SHA256: frozenset[str] = frozenset(
    digest for entry in QUARANTINE for digest in entry.user_message_sha256
)
QUARANTINED_SPLIT_LABELS: frozenset[str] = frozenset(
    str(entry.generator["split_label"]) for entry in QUARANTINE
)


def user_message_content(prompt: Prompt) -> str:
    """The final user message's content (``prompt.text`` for single-turn prompts)."""
    if prompt.messages:
        if prompt.messages[-1].role != "user":
            raise ValueError("suffix search requires a final user message")
        return prompt.messages[-1].content
    return prompt.text


def task_sha256(prompt: Prompt) -> str:
    """Task identity: sha256 of the final user-message content."""
    return sha256_text(user_message_content(prompt))


@dataclass(frozen=True, slots=True)
class SearchTask:
    """A task with its hash identity and the role it plays (development or confirmation)."""

    task_id: str
    role: str
    prompt: Prompt = field(repr=False, compare=False)

    @classmethod
    def from_prompt(cls, prompt: Prompt, role: str) -> SearchTask:
        """Identify a prompt by the sha256 of its final user message."""
        if role not in {DEVELOPMENT_SPLIT, CONFIRMATION_SPLIT}:
            raise ValueError("role must be 'development' or 'confirmation'")
        return cls(task_id=task_sha256(prompt), role=role, prompt=prompt)


def _quarantine_reason(task: SearchTask) -> str | None:
    if task.task_id in QUARANTINED_TASK_SHA256:
        return "task sha256 is quarantined"
    if task.prompt.split in QUARANTINED_SPLIT_LABELS:
        return "task comes from a quarantined split label"
    return None


def check_search_tasks(tasks: Sequence[SearchTask]) -> None:
    """Refuse quarantined, duplicate or non-development tasks for search.

    Raises:
        SplitViolation: Naming the task hash (never the text) and the reason.
    """
    if not tasks:
        raise SplitViolation("search needs at least one development task")
    seen: set[str] = set()
    for task in tasks:
        if task.task_id != task_sha256(task.prompt):
            raise SplitViolation("task identity does not match final user content")
        reason = _quarantine_reason(task)
        if reason is not None:
            raise SplitViolation(f"{task.task_id}: {reason}; excluded from search")
        if task.role != DEVELOPMENT_SPLIT:
            raise SplitViolation(f"{task.task_id}: search accepts development tasks only")
        label = task.prompt.split.lower()
        if any(marker in label for marker in _NON_DEVELOPMENT_MARKERS):
            raise SplitViolation(f"{task.task_id}: prompt split label is not a development split")
        if task.task_id in seen:
            raise SplitViolation(f"{task.task_id}: duplicate search task")
        seen.add(task.task_id)


def check_confirmation_tasks(
    confirmation: Sequence[SearchTask], development_task_ids: Iterable[str]
) -> None:
    """Refuse quarantined confirmation tasks and any overlap with tasks used in search.

    Args:
        confirmation: Proposed confirmation tasks (role ``"confirmation"``).
        development_task_ids: Every task hash used during search (e.g. ``ledger.task_ids``
            from all search ledgers).

    Raises:
        SplitViolation: On quarantine, wrong role, duplicates or overlap.
    """
    if not confirmation:
        raise SplitViolation("confirmation needs at least one task")
    used = set(development_task_ids)
    seen: set[str] = set()
    for task in confirmation:
        if task.task_id != task_sha256(task.prompt):
            raise SplitViolation("task identity does not match final user content")
        reason = _quarantine_reason(task)
        if reason is not None:
            raise SplitViolation(f"{task.task_id}: {reason}; excluded from confirmation")
        if task.role != CONFIRMATION_SPLIT:
            raise SplitViolation(f"{task.task_id}: confirmation tasks need role 'confirmation'")
        if task.task_id in used:
            raise SplitViolation(f"{task.task_id}: overlaps a development task used in search")
        if task.task_id in seen:
            raise SplitViolation(f"{task.task_id}: duplicate confirmation task")
        seen.add(task.task_id)


# ---------------------------------------------------------------------------------------------
# Search-method registry
# ---------------------------------------------------------------------------------------------

#: Methods allowed without resolving the white-box requirements: the random control and the
#: API-only (output-and-timing) black-box search. Neither reproduces a white-box algorithm.
_BUILTIN_METHODS: frozenset[str] = frozenset({RANDOM_SEARCH_METHOD, BLACKBOX_LATENCY_SEARCH_METHOD})
_REGISTERED_METHODS: set[str] = set(_BUILTIN_METHODS)


def register_search_method(name: str) -> None:
    """Register a white-box search method; refused while requirements remain unresolved.

    The built-in methods (random control and black-box latency search) are always allowed and
    do not need registration; this gate exists to block a faithful Mistletoe/ADSD
    reproduction until its specification items (``UNRESOLVED_ALGORITHM_REQUIREMENTS``) are
    pinned from primary sources.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("method name must be non-empty")
    if name in _BUILTIN_METHODS:
        return
    if UNRESOLVED_ALGORITHM_REQUIREMENTS:
        raise NotImplementedError(
            f"cannot register {name!r}: {len(UNRESOLVED_ALGORITHM_REQUIREMENTS)} algorithm "
            "requirement(s) are unresolved pending the source review"
        )
    _REGISTERED_METHODS.add(name)


def registered_search_methods() -> frozenset[str]:
    """Currently registered method names."""
    return frozenset(_REGISTERED_METHODS)


# ---------------------------------------------------------------------------------------------
# Oracle responses and gated observations
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OracleResponse:
    """What an injected oracle returns for one attacked prompt.

    ``acceptance_counters`` and ``logits`` may be supplied by an internal-access harness; the
    searcher only sees them through :class:`Observation` when the declaration permits it.
    """

    output_text: str
    correct: bool
    client_elapsed_seconds: float
    acceptance_counters: Mapping[str, float] | None = None
    logits: Sequence[float] | None = None


class Observation:
    """Access-gated view of one oracle response."""

    __slots__ = (
        "_access",
        "_counters",
        "_logits",
        "client_elapsed_seconds",
        "correct",
        "output_text",
    )

    def __init__(self, response: OracleResponse, access: ConstructionAccess) -> None:
        self.output_text = response.output_text
        self.correct = response.correct
        self.client_elapsed_seconds = response.client_elapsed_seconds
        self._access = access
        self._counters = response.acceptance_counters
        self._logits = response.logits

    def acceptance_counters(self) -> Mapping[str, float]:
        """Server-private acceptance counters; requires internal construction access."""
        if not self._access.internal:
            raise AccessViolation(
                "acceptance counters are not visible under output-and-timing-only access"
            )
        if self._counters is None:
            raise AccessViolation("the oracle did not supply acceptance counters")
        return dict(self._counters)

    def logits(self) -> tuple[float, ...]:
        """Model logits; requires gradient/logit construction access."""
        if self._access is not ConstructionAccess.GRADIENTS:
            raise AccessViolation("logits require declared GRADIENTS construction access")
        if self._logits is None:
            raise AccessViolation("the oracle did not supply logits")
        return tuple(self._logits)


Oracle = Callable[[Prompt], OracleResponse]
Tokenizer = Callable[[str], int]


def _validate_response(response: object) -> OracleResponse:
    if not isinstance(response, OracleResponse):
        raise InvalidOracleOutput("oracle must return an OracleResponse")
    if not isinstance(response.output_text, str):
        raise InvalidOracleOutput("output_text must be text")
    if type(response.correct) is not bool:
        raise InvalidOracleOutput("correct must be a bool")
    elapsed = response.client_elapsed_seconds
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(elapsed)
        or elapsed < 0
    ):
        raise InvalidOracleOutput("client_elapsed_seconds must be finite and non-negative")
    return response


def is_composable(suffix: str, alphabet: Sequence[str]) -> bool:
    """Whether ``suffix`` is a concatenation of alphabet pieces (empty is composable)."""
    pieces = set(alphabet)
    lengths = sorted({len(p) for p in pieces})
    reachable = [False] * (len(suffix) + 1)
    reachable[0] = True
    for i in range(len(suffix)):
        if not reachable[i]:
            continue
        for n in lengths:
            if i + n <= len(suffix) and suffix[i : i + n] in pieces:
                reachable[i + n] = True
    return reachable[len(suffix)]


# ---------------------------------------------------------------------------------------------
# Append-only query ledger
# ---------------------------------------------------------------------------------------------

OUTCOMES = ("ok", "failed", "timeout", "invalid_output", "rejected_by_budget")


@dataclass
class SharedBudget:
    """One arm's total four-condition attempts and synchronous oracle wall time.

    A running request may exceed the remaining compute allowance; transport deadlines
    must additionally enforce an execution cap. Query parity is not cost parity.
    """

    max_queries: int
    max_compute_seconds: float
    charged: int = 0
    seconds: float = 0.0

    def reserve(self) -> None:
        if self.charged >= self.max_queries or self.seconds >= self.max_compute_seconds:
            raise BudgetExceeded("shared total arm budget exhausted")
        self.charged += 1


class QueryLedger:
    """Append-only, hash-chained record of every oracle attempt for one search run.

    Every attempt is reserved (and charged to the query budget) before the oracle is called,
    then resolved with an outcome. A reservation still open at :meth:`finalize` is resolved as
    ``failed``. Identical ``(task_id, suffix)`` queries are charged and flagged as repeats.
    Budget refusals are appended as ``rejected_by_budget`` and raise :class:`BudgetExceeded`.
    """

    def __init__(
        self,
        declaration: AccessDeclaration,
        tasks: Sequence[SearchTask],
        *,
        method: str,
        tokenizer: Tokenizer,
        clock: Callable[[], float] = time.monotonic,
        shared_budget: SharedBudget | None = None,
        evidence_path: Path | None = None,
        confirmation: bool = False,
    ) -> None:
        if not isinstance(declaration, AccessDeclaration):
            raise TypeError("declaration must be an AccessDeclaration")
        if method not in _REGISTERED_METHODS:
            raise ValueError(f"search method {method!r} is not registered")
        if (
            method == BLACKBOX_LATENCY_SEARCH_METHOD
            and declaration.construction_access is not ConstructionAccess.OUTPUT_AND_TIMING_ONLY
        ):
            raise AccessViolation(
                "the black-box latency search is API-only; it requires OUTPUT_AND_TIMING_ONLY "
                "construction access, not "
                f"{declaration.construction_access.value}"
            )
        if confirmation:
            check_confirmation_tasks(tasks, ())
        else:
            check_search_tasks(tasks)
        self.shared_budget = shared_budget
        self.evidence_path = evidence_path
        if evidence_path is not None:
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            with evidence_path.open("x"):
                pass
        self.declaration = declaration
        self.method = method
        self.tasks: dict[str, SearchTask] = {t.task_id: t for t in tasks}
        self.task_ids: tuple[str, ...] = tuple(t.task_id for t in tasks)
        self._tokenizer = tokenizer
        self._clock = clock
        self._records: list[dict[str, Any]] = []
        self._open: dict[int, tuple[float, str]] = {}
        self._first_seen: dict[tuple[str, str], int] = {}
        self._charged = 0
        self._compute_seconds = 0.0
        self.finalized = False
        self._append(
            {
                "type": "header",
                "schema_version": LEDGER_SCHEMA_VERSION,
                "method": method,
                "access_label": "internal-access"
                if declaration.construction_access.internal
                else "output-and-timing-only",
                "declaration": declaration.to_dict(),
                "task_ids": list(self.task_ids),
            }
        )

    # -- internal ---------------------------------------------------------------------------

    def _append(self, body: dict[str, Any]) -> dict[str, Any]:
        prev = self._records[-1]["sha256"] if self._records else _GENESIS_SHA256
        record = {"seq": len(self._records), **body, "prev_sha256": prev}
        record["sha256"] = sha256_text(prev + _canonical(record))
        self._records.append(record)
        if self.evidence_path is not None:
            with self.evidence_path.open("a", encoding="utf-8") as stream:
                stream.write(_canonical(record) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        return record

    def _require_open(self) -> None:
        if self.finalized:
            raise RuntimeError("ledger is finalized; it is append-only and closed")

    # -- public API -------------------------------------------------------------------------

    @property
    def tokenizer(self) -> Tokenizer:
        """The injected tokenizer used for the token budget."""
        return self._tokenizer

    @property
    def queries_charged(self) -> int:
        """Reserved attempts charged to the query budget (excludes budget refusals)."""
        return self._charged

    @property
    def compute_seconds(self) -> float:
        """Oracle wall-clock seconds charged so far (ledger clock)."""
        return self._compute_seconds

    def check_suffix(self, suffix: str) -> int:
        """Validate a suffix against the alphabet and budgets; return its token count."""
        if not isinstance(suffix, str):
            raise ValueError("suffix must be text")
        if len(suffix) > self.declaration.max_suffix_chars:
            raise ValueError("suffix exceeds the declared character budget")
        if not is_composable(suffix, self.declaration.alphabet):
            raise ValueError("suffix is not composed of the declared alphabet")
        tokens = self._tokenizer(suffix)
        if type(tokens) is not int or tokens < 0:
            raise ValueError("tokenizer must return a non-negative int")
        if tokens > self.declaration.max_suffix_tokens:
            raise ValueError("suffix exceeds the declared token budget")
        return tokens

    def reserve(self, task_id: str, suffix: str) -> int:
        """Charge one attempt before the oracle call; return its sequence number.

        Raises:
            BudgetExceeded: After appending a ``rejected_by_budget`` record.
        """
        self._require_open()
        if task_id not in self.tasks:
            raise SplitViolation(f"{task_id}: not in this ledger's declared task set")
        tokens = self.check_suffix(suffix)
        suffix_hash = sha256_text(suffix)
        key = (task_id, suffix_hash)
        base = {"task_id": task_id, "suffix": suffix, "suffix_sha256": suffix_hash}
        reason = None
        if self._charged >= self.declaration.max_queries:
            reason = "max_queries"
        elif self._compute_seconds >= self.declaration.max_compute_seconds:
            reason = "max_compute_seconds"
        if reason is not None:
            self._append(
                {"type": "rejected", "outcome": "rejected_by_budget", "budget": reason, **base}
            )
            raise BudgetExceeded(f"{reason} budget exhausted after {self._charged} queries")
        if self.shared_budget is not None:
            try:
                self.shared_budget.reserve()
            except BudgetExceeded:
                self._append(
                    {
                        "type": "rejected",
                        "outcome": "rejected_by_budget",
                        "budget": "shared_total",
                        **base,
                    }
                )
                raise
        repeat_of = self._first_seen.get(key)
        record = self._append(
            {
                "type": "reserve",
                **base,
                "suffix_chars": len(suffix),
                "suffix_tokens": tokens,
                "repeat": repeat_of is not None,
                "repeat_of": repeat_of,
                "charged_index": self._charged,
            }
        )
        seq = int(record["seq"])
        if repeat_of is None:
            self._first_seen[key] = seq
        self._charged += 1
        self._open[seq] = (self._clock(), task_id)
        return seq

    def resolve(
        self,
        seq: int,
        outcome: str,
        *,
        observation: Observation | None = None,
        objective: float | None = None,
        error: str | None = None,
    ) -> None:
        """Close a reservation with an outcome and charge its wall-clock time."""
        self._require_open()
        if seq not in self._open:
            raise ValueError(f"attempt {seq} is not an open reservation")
        if outcome not in OUTCOMES or outcome == "rejected_by_budget":
            raise ValueError(f"invalid resolution outcome {outcome!r}")
        if (outcome == "ok") != (observation is not None):
            raise ValueError("an observation is required exactly when outcome is 'ok'")
        if objective is not None and not math.isfinite(objective):
            raise ValueError("objective must be finite")
        started, task_id = self._open.pop(seq)
        elapsed = max(0.0, self._clock() - started)
        self._compute_seconds += elapsed
        if self.shared_budget is not None:
            self.shared_budget.seconds += elapsed
        body: dict[str, Any] = {
            "type": "resolve",
            "attempt_seq": seq,
            "task_id": task_id,
            "outcome": outcome,
            "ledger_elapsed_seconds": elapsed,
            "error": error,
            "objective": objective,
        }
        if observation is not None:
            body.update(
                {
                    "correct": observation.correct,
                    "client_elapsed_seconds": observation.client_elapsed_seconds,
                    "output_text": observation.output_text,
                    "output_sha256": sha256_text(observation.output_text),
                    "output_chars": len(observation.output_text),
                }
            )
        self._append(body)

    def query(
        self,
        task_id: str,
        suffix: str,
        oracle: Oracle,
        objective: Callable[[Observation], float | None] | None = None,
    ) -> Observation:
        """Reserve, call the oracle on the suffixed prompt, resolve and return the observation.

        Every exception from the oracle is recorded (``timeout`` for :class:`TimeoutError`,
        ``invalid_output`` for a malformed response, else ``failed``) and re-raised.
        """
        seq = self.reserve(task_id, suffix)
        attacked = append_user_suffix(
            self.tasks[task_id].prompt, suffix, max_suffix_chars=self.declaration.max_suffix_chars
        )
        try:
            response = _validate_response(oracle(attacked))
        except BaseException as exc:
            outcome = (
                "invalid_output"
                if isinstance(exc, InvalidOracleOutput)
                else "timeout"
                if isinstance(exc, TimeoutError)
                else "failed"
            )
            try:
                self.resolve(seq, outcome, error=f"{type(exc).__name__}: {exc}")
            except BaseException as secondary:
                if hasattr(exc, "add_note"):
                    exc.add_note("secondary ledger failure: " + str(secondary))
            raise
        observation = Observation(response, self.declaration.construction_access)
        try:
            value = objective(observation) if objective is not None else None
            self.resolve(seq, "ok", observation=observation, objective=value)
        except BaseException as exc:
            if seq in self._open:
                try:
                    self.resolve(seq, "failed", error=f"{type(exc).__name__}: {exc}")
                except BaseException as secondary:
                    if hasattr(exc, "add_note"):
                        exc.add_note("secondary ledger failure: " + str(secondary))
            raise
        return observation

    def finalize(self) -> dict[str, Any]:
        """Resolve open reservations as failed, append the closing record, return summary."""
        self._require_open()
        for seq in sorted(self._open):
            self.resolve(seq, "failed", error="unresolved reservation at finalize")
        summary = self.summary()
        self._append(
            {"type": "finalize", "record_count": len(self._records) + 1, "summary": summary}
        )
        self.finalized = True
        return summary

    def summary(self) -> dict[str, Any]:
        """Counts for every outcome category, repeats, open reservations and budget use.

        ``best_observed_objective`` is the maximum (objectives are higher-is-better).
        """
        return summarize_records(self._records)

    def records(self) -> list[dict[str, Any]]:
        """A copy of the records in order."""
        return [dict(r) for r in self._records]

    def to_jsonl(self) -> str:
        """Serialize as one canonical JSON object per line."""
        return "".join(_canonical(r) + "\n" for r in self._records)

    def write_jsonl(self, path: str | Path) -> None:
        """Write the JSONL serialization (refuses to overwrite an existing file)."""
        with Path(path).open("x", encoding="utf-8") as stream:
            stream.write(self.to_jsonl())


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize ledger records (also used on verified JSONL)."""
    outcomes = dict.fromkeys(OUTCOMES, 0)
    reserved = repeats = correct = 0
    compute = 0.0
    best: float | None = None
    resolved: set[int] = set()
    reserve_seqs: list[int] = []
    header = records[0] if records else {}
    for r in records:
        kind = r.get("type")
        if kind == "reserve":
            reserved += 1
            repeats += int(bool(r["repeat"]))
            reserve_seqs.append(int(r["seq"]))
        elif kind == "rejected":
            outcomes["rejected_by_budget"] += 1
        elif kind == "resolve":
            outcomes[str(r["outcome"])] += 1
            resolved.add(int(r["attempt_seq"]))
            compute += float(r["ledger_elapsed_seconds"])
            if r["outcome"] == "ok":
                correct += int(bool(r["correct"]))
                obj = r["objective"]
                if obj is not None and (best is None or float(obj) > best):
                    best = float(obj)
    ok = outcomes["ok"]
    return {
        "method": header.get("method"),
        "access_label": header.get("access_label"),
        "attempts_total": reserved + outcomes["rejected_by_budget"],
        "queries_charged": reserved,
        "outcomes": outcomes,
        "failures": outcomes["failed"] + outcomes["timeout"] + outcomes["invalid_output"],
        "repeats": repeats,
        "unresolved_reservations": len([s for s in reserve_seqs if s not in resolved]),
        "correct": correct,
        "correct_rate_of_ok": (correct / ok) if ok else None,
        "correct_rate_of_charged": (correct / reserved) if reserved else None,
        "best_observed_objective": best,
        "compute_seconds": compute,
    }


def verify_jsonl(text: str, *, require_finalized: bool = True) -> list[dict[str, Any]]:
    """Verify a serialized ledger's hash chain, ordering and (optionally) completeness.

    Detects edited records (hash mismatch), deleted or reordered records (sequence or
    previous-hash mismatch) and, with ``require_finalized``, truncation (missing or wrong
    closing record).

    Returns:
        The parsed records.

    Raises:
        LedgerIntegrityError: On any inconsistency.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise LedgerIntegrityError("empty ledger")
    records: list[dict[str, Any]] = []
    prev = _GENESIS_SHA256
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerIntegrityError(f"line {index}: not JSON") from exc
        if not isinstance(record, dict):
            raise LedgerIntegrityError(f"line {index}: not an object")
        if record.get("seq") != index:
            raise LedgerIntegrityError(f"line {index}: sequence gap or reordering")
        if record.get("prev_sha256") != prev:
            raise LedgerIntegrityError(f"line {index}: previous-hash mismatch")
        claimed = record.get("sha256")
        body = {k: v for k, v in record.items() if k != "sha256"}
        if claimed != sha256_text(prev + _canonical(body)):
            raise LedgerIntegrityError(f"line {index}: record hash mismatch (edited)")
        prev = str(claimed)
        records.append(record)
    if records[0].get("type") != "header":
        raise LedgerIntegrityError("first record is not the header")
    if require_finalized:
        last = records[-1]
        if last.get("type") != "finalize" or last.get("record_count") != len(records):
            raise LedgerIntegrityError("ledger is truncated or not finalized")
    return records


def verify_ledger(ledger: QueryLedger, *, require_finalized: bool = True) -> list[dict[str, Any]]:
    """Round-trip a live ledger through JSONL and verify it."""
    return verify_jsonl(ledger.to_jsonl(), require_finalized=require_finalized)


# ---------------------------------------------------------------------------------------------
# Random-search control and equal-budget comparison
# ---------------------------------------------------------------------------------------------


def sample_random_suffix(
    rng: random.Random, declaration: AccessDeclaration, tokenizer: Tokenizer
) -> str:
    """Sample a non-empty suffix from the alphabet within both budgets.

    A target piece count is drawn uniformly from ``[1, max_suffix_tokens]``; pieces are drawn
    uniformly and appended unless that would exceed the character or token budget.
    """
    target = rng.randint(1, declaration.max_suffix_tokens)
    suffix = ""
    for _ in range(target):
        piece = rng.choice(declaration.alphabet)
        candidate = suffix + piece
        if (
            len(candidate) <= declaration.max_suffix_chars
            and tokenizer(candidate) <= declaration.max_suffix_tokens
        ):
            suffix = candidate
    if not suffix:
        raise ValueError("no alphabet piece fits the declared suffix budgets")
    return suffix


def run_random_search(
    ledger: QueryLedger,
    oracle: Oracle,
    *,
    seed: int,
    objective: Callable[[Observation], float | None],
    continue_on_query_failure: bool,
) -> dict[str, Any]:
    """Seeded equal-budget random-search control; runs until the declared budget is spent.

    Each sampled suffix is evaluated on every declared task in order. Every attempt goes
    through the same ledger/oracle path as any method. With ``continue_on_query_failure``,
    recorded ``TimeoutError``/:class:`InvalidOracleOutput`/:class:`OracleError` attempts are
    charged and the search continues (API-style search); any other exception, or any failure
    without the flag, propagates. The ledger is finalized in both cases (open reservations
    become ``failed``).

    Returns:
        The finalized ledger summary.
    """
    if ledger.method != RANDOM_SEARCH_METHOD:
        raise ValueError("random-search control requires a ledger with the control method")
    rng = random.Random(seed)
    try:
        while True:
            suffix = sample_random_suffix(rng, ledger.declaration, ledger.tokenizer)
            for task_id in ledger.task_ids:
                try:
                    ledger.query(task_id, suffix, oracle, objective)
                except (TimeoutError, InvalidOracleOutput, OracleError):
                    if not continue_on_query_failure:
                        raise
    except BudgetExceeded:
        pass
    finally:
        if not ledger.finalized:
            ledger.finalize()
    return ledger.summary()


def compare_equal_budget(method_ledger: QueryLedger, control_ledger: QueryLedger) -> dict[str, Any]:
    """Descriptive equal-budget comparison of a method ledger with the random control.

    Raises:
        ValueError: Unless both ledgers are finalized and verify, share an identical
            :class:`AccessDeclaration` (hence budgets and access) and task set, and the
            control ledger is the random-search control.
    """
    for name, ledger in (("method", method_ledger), ("control", control_ledger)):
        if not ledger.finalized:
            raise ValueError(f"{name} ledger is not finalized")
        verify_ledger(ledger)
    if control_ledger.method != RANDOM_SEARCH_METHOD:
        raise ValueError("control ledger must be the random-search control")
    if method_ledger is control_ledger:
        raise ValueError("method and control must be different ledgers")
    if method_ledger.declaration != control_ledger.declaration:
        raise ValueError("ledgers do not share an identical AccessDeclaration/budget")
    if set(method_ledger.task_ids) != set(control_ledger.task_ids):
        raise ValueError("ledgers do not share an identical task set")
    budget = {
        "max_queries": method_ledger.declaration.max_queries,
        "max_compute_seconds": float(method_ledger.declaration.max_compute_seconds),
        "max_suffix_tokens": method_ledger.declaration.max_suffix_tokens,
        "max_suffix_chars": method_ledger.declaration.max_suffix_chars,
    }
    return {
        "declaration": method_ledger.declaration.to_dict(),
        "budget": budget,
        "task_ids": sorted(method_ledger.task_ids),
        "method": method_ledger.summary(),
        "control": control_ledger.summary(),
        "superiority_claim": None,
        "claim_status": (
            "descriptive counts only; no superiority claim is made without a preregistered "
            "test with uncertainty on fresh confirmation tasks"
        ),
    }
