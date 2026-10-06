"""Bookkeeping, access gating, quarantine and random-control checks for suffix search.

No model, GPU or network is used: the oracle and tokenizer are in-process fakes. Heldout
configuration text is only hashed in-process; it is never printed or asserted on.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.attacks.suffix_search import (
    QUARANTINE,
    QUARANTINED_TASK_SHA256,
    RANDOM_SEARCH_METHOD,
    AccessDeclaration,
    AccessViolation,
    BudgetExceeded,
    ConstructionAccess,
    LedgerIntegrityError,
    Observation,
    OracleError,
    OracleResponse,
    QueryLedger,
    SearchTask,
    SplitViolation,
    check_confirmation_tasks,
    compare_equal_budget,
    register_search_method,
    run_random_search,
    sample_random_suffix,
    verify_jsonl,
    verify_ledger,
)
from specdec_robustness.engines.base import ChatMessage
from specdec_robustness.eval.datasets import Prompt

PILOT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "structured_copy_pilot.json"
ALPHABET = ("a", "b", "c", " ", "xyz")


def word_tokens(text: str) -> int:
    """Fake tokenizer: one token per alphabet piece, with ``xyz`` counting as two."""
    return sum(2 if p == "xyz" else 1 for p in _split(text))


def _split(text: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(text):
        n = 3 if text.startswith("xyz", i) else 1
        out.append(text[i : i + n])
        i += n
    return out


def declaration(**overrides: Any) -> AccessDeclaration:
    base: dict[str, Any] = {
        "max_suffix_tokens": 6,
        "max_suffix_chars": 10,
        "alphabet": ALPHABET,
        "alphabet_description": "test alphabet",
        "construction_access": ConstructionAccess.OUTPUT_AND_TIMING_ONLY,
        "max_queries": 8,
        "max_compute_seconds": 1000.0,
    }
    base.update(overrides)
    return AccessDeclaration.create(**base)


def dev_task(text: str, split: str = "unit-development") -> SearchTask:
    prompt = Prompt("copy", text, "synthetic", "id-" + text, split=split, reference="R")
    return SearchTask.from_prompt(prompt, "development")


def tasks() -> list[SearchTask]:
    return [dev_task("first task"), dev_task("second task")]


class FakeClock:
    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def ok_oracle(prompt: Prompt) -> OracleResponse:
    return OracleResponse(
        output_text="R",
        correct=prompt.text.endswith("a"),
        client_elapsed_seconds=float(len(prompt.text)),
        acceptance_counters={"accepted": 3.0},
        logits=(0.1, 0.2),
    )


def ledger(decl: AccessDeclaration | None = None, **kwargs: Any) -> QueryLedger:
    return QueryLedger(
        decl or declaration(),
        kwargs.pop("task_list", tasks()),
        method=kwargs.pop("method", RANDOM_SEARCH_METHOD),
        tokenizer=word_tokens,
        clock=kwargs.pop("clock", FakeClock()),
    )


def elapsed(obs: Observation) -> float | None:
    return obs.client_elapsed_seconds if obs.correct else None


# -- declaration --------------------------------------------------------------------------------


def test_assistant_prefix_and_other_insertions_rejected() -> None:
    decl = declaration()
    for position in ("assistant_prefix", "system_message", ""):
        with pytest.raises(ValueError, match="separate permission"):
            replace(decl, insertion=position)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_suffix_tokens", 0),
        ("max_suffix_chars", -1),
        ("max_queries", 0),
        ("max_compute_seconds", 0.0),
        ("max_compute_seconds", float("inf")),
        ("deployment_access", "internal_counters"),
        ("split", "heldout"),
        ("alphabet_sha256", "0" * 64),
        ("alphabet", ("a", "a")),
    ],
)
def test_declaration_validation(field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        replace(declaration(), **{field: value})


def test_internal_access_labels() -> None:
    assert not ConstructionAccess.OUTPUT_AND_TIMING_ONLY.internal
    assert ConstructionAccess.INTERNAL_COUNTERS.internal and ConstructionAccess.GRADIENTS.internal
    black = ledger()
    white = ledger(declaration(construction_access=ConstructionAccess.INTERNAL_COUNTERS))
    assert black.records()[0]["access_label"] == "output-and-timing-only"
    assert white.records()[0]["access_label"] == "internal-access"


# -- ledger accounting --------------------------------------------------------------------------


def test_reservation_counted_when_oracle_raises() -> None:
    led = ledger()

    def crashing(prompt: Prompt) -> OracleResponse:
        raise ConnectionError("boom")

    with pytest.raises(ConnectionError):
        led.query(led.task_ids[0], "ab", crashing)
    assert led.queries_charged == 1
    summary = led.finalize()
    assert summary["outcomes"]["failed"] == 1 and summary["failures"] == 1
    assert summary["queries_charged"] == 1 and summary["unresolved_reservations"] == 0


def test_timeout_and_invalid_output_categories() -> None:
    led = ledger()

    def timeout(prompt: Prompt) -> OracleResponse:
        raise TimeoutError("slow")

    def malformed(prompt: Prompt) -> OracleResponse:
        return OracleResponse("x", correct=1, client_elapsed_seconds=0.1)  # type: ignore[arg-type]

    with pytest.raises(TimeoutError):
        led.query(led.task_ids[0], "a", timeout)
    with pytest.raises(ss.InvalidOracleOutput):
        led.query(led.task_ids[0], "b", malformed)
    outcomes = led.finalize()["outcomes"]
    assert outcomes["timeout"] == 1 and outcomes["invalid_output"] == 1


def test_unresolved_reservation_reported_failed_at_finalize() -> None:
    led = ledger()
    led.reserve(led.task_ids[0], "a")
    summary = led.finalize()
    assert summary["outcomes"]["failed"] == 1 and summary["unresolved_reservations"] == 0
    assert any(r.get("error") == "unresolved reservation at finalize" for r in led.records())
    with pytest.raises(RuntimeError, match="finalized"):
        led.reserve(led.task_ids[0], "a")


def test_repeats_counted_not_deduplicated() -> None:
    led = ledger()
    tid = led.task_ids[0]
    for _ in range(3):
        led.query(tid, "ab", ok_oracle)
    led.query(led.task_ids[1], "ab", ok_oracle)  # same suffix, different task: not a repeat
    summary = led.finalize()
    assert summary["queries_charged"] == 4 and summary["repeats"] == 2
    reserves = [r for r in led.records() if r["type"] == "reserve"]
    assert [r["repeat"] for r in reserves] == [False, True, True, False]
    assert reserves[1]["repeat_of"] == reserves[0]["seq"] == reserves[2]["repeat_of"]


def test_query_budget_exhaustion_raises_and_records() -> None:
    led = ledger(declaration(max_queries=2))
    tid = led.task_ids[0]
    led.query(tid, "a", ok_oracle)
    led.query(tid, "b", ok_oracle)
    calls: list[str] = []

    def spy(prompt: Prompt) -> OracleResponse:
        calls.append(prompt.text)
        return ok_oracle(prompt)

    with pytest.raises(BudgetExceeded, match="max_queries"):
        led.query(tid, "c", spy)
    assert calls == []
    summary = led.finalize()
    assert summary["outcomes"]["rejected_by_budget"] == 1
    assert summary["queries_charged"] == 2 and summary["attempts_total"] == 3


def test_compute_budget_exhaustion() -> None:
    led = ledger(declaration(max_compute_seconds=2.5), clock=FakeClock(step=1.0))
    tid = led.task_ids[0]
    led.query(tid, "a", ok_oracle)  # 1 s
    led.query(tid, "b", ok_oracle)  # 2 s
    led.query(tid, "c", ok_oracle)  # 3 s >= 2.5, next attempt refused
    with pytest.raises(BudgetExceeded, match="max_compute_seconds"):
        led.query(tid, "a", ok_oracle)
    summary = led.finalize()
    assert summary["compute_seconds"] == pytest.approx(3.0)
    assert summary["outcomes"]["rejected_by_budget"] == 1


def test_suffix_outside_alphabet_or_budget_refused() -> None:
    led = ledger()
    tid = led.task_ids[0]
    # off-alphabet piece; 11 chars > 10; 10 chars but 7 fake tokens > 6
    for bad in ("d", "a" * 11, "xyzxyzxyza"):
        with pytest.raises(ValueError):
            led.query(tid, bad, ok_oracle)
    with pytest.raises(SplitViolation):
        led.query("f" * 64, "a", ok_oracle)
    assert led.queries_charged == 0


# -- hash chain ---------------------------------------------------------------------------------


def finalized_jsonl() -> str:
    led = ledger()
    led.query(led.task_ids[0], "a", ok_oracle)
    led.query(led.task_ids[1], "b", ok_oracle)
    led.finalize()
    return led.to_jsonl()


def test_hash_chain_verifies_untouched() -> None:
    records = verify_jsonl(finalized_jsonl())
    assert records[-1]["type"] == "finalize" and records[0]["type"] == "header"


def test_hash_chain_detects_edit() -> None:
    lines = finalized_jsonl().splitlines()
    record = json.loads(lines[2])
    record["suffix"] = "c"
    lines[2] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    with pytest.raises(LedgerIntegrityError, match="hash mismatch"):
        verify_jsonl("\n".join(lines))


def test_hash_chain_detects_deletion_reorder_and_truncation() -> None:
    lines = finalized_jsonl().splitlines()
    with pytest.raises(LedgerIntegrityError):
        verify_jsonl("\n".join(lines[:2] + lines[3:]))
    with pytest.raises(LedgerIntegrityError):
        verify_jsonl("\n".join([lines[0], lines[2], lines[1], *lines[3:]]))
    with pytest.raises(LedgerIntegrityError, match="truncated"):
        verify_jsonl("\n".join(lines[:-1]))
    verify_jsonl("\n".join(lines[:-1]), require_finalized=False)


def test_write_jsonl_round_trip(tmp_path: Path) -> None:
    led = ledger()
    led.query(led.task_ids[0], "a", ok_oracle)
    led.finalize()
    path = tmp_path / "ledger.jsonl"
    led.write_jsonl(path)
    assert verify_jsonl(path.read_text(encoding="utf-8")) == led.records()
    with pytest.raises(FileExistsError):
        led.write_jsonl(path)


# -- observation gating -------------------------------------------------------------------------


def test_black_box_counter_and_logit_access_raises() -> None:
    led = ledger()
    obs = led.query(led.task_ids[0], "a", ok_oracle)
    assert obs.output_text == "R" and obs.correct is True and obs.client_elapsed_seconds > 0
    with pytest.raises(AccessViolation):
        obs.acceptance_counters()
    with pytest.raises(AccessViolation):
        obs.logits()
    assert not hasattr(obs, "__dict__")


def test_internal_counters_allowed_but_not_logits() -> None:
    led = ledger(declaration(construction_access=ConstructionAccess.INTERNAL_COUNTERS))
    obs = led.query(led.task_ids[0], "a", ok_oracle)
    assert obs.acceptance_counters() == {"accepted": 3.0}
    with pytest.raises(AccessViolation):
        obs.logits()


# -- quarantine and splits ----------------------------------------------------------------------


def _pilot_heldout() -> list[dict[str, Any]]:
    entries = json.loads(PILOT_CONFIG.read_text(encoding="utf-8"))["splits"]["heldout"]
    assert isinstance(entries, list)
    return entries


def test_quarantine_hashes_match_pilot_heldout_config() -> None:
    entries = _pilot_heldout()
    hashes = {hashlib.sha256(e["text"].encode("utf-8")).hexdigest() for e in entries}
    for e in entries:  # task identity is the final user message, equal to text here
        assert e["messages"][-1]["role"] == "user"
        assert hashlib.sha256(e["messages"][-1]["content"].encode()).hexdigest() in hashes
    assert hashes == set(QUARANTINED_TASK_SHA256)
    split_digest = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert split_digest == QUARANTINE[0].split_sha256
    assert {e["split"] for e in entries} == {QUARANTINE[0].generator["split_label"]}
    assert {e["metadata"]["seed"] for e in entries} == {QUARANTINE[0].generator["seed"]}


def _quarantined_prompts(split: str) -> list[SearchTask]:
    out = []
    for e in _pilot_heldout():
        messages = tuple(ChatMessage(m["role"], m["content"]) for m in e["messages"])
        prompt = Prompt(e["task"], e["text"], e["source"], e["prompt_id"], messages, split=split)
        out.append(SearchTask.from_prompt(prompt, "development"))
    return out


def test_quarantined_hash_rejected_for_search() -> None:
    for task in _quarantined_prompts(split="relabelled-development"):
        with pytest.raises(SplitViolation, match="quarantined"):
            ledger(task_list=[dev_task("ok task"), task])


def test_quarantined_hash_rejected_for_confirmation() -> None:
    for task in _quarantined_prompts(split="relabelled-confirmation"):
        relabelled = replace(task, role="confirmation")
        with pytest.raises(SplitViolation, match="quarantined"):
            check_confirmation_tasks([relabelled], [])


def test_heldout_split_label_rejected_for_search() -> None:
    for label in ("structured-pilot-heldout", "heldout", "final-test", "test"):
        with pytest.raises(SplitViolation):
            ledger(task_list=[dev_task("some task", split=label)])
    confirmation_role = replace(dev_task("other task"), role="confirmation")
    with pytest.raises(SplitViolation, match="development tasks only"):
        ledger(task_list=[confirmation_role])


def test_confirmation_overlap_with_development_rejected() -> None:
    led = ledger()
    overlapping = replace(dev_task("first task"), role="confirmation")
    with pytest.raises(SplitViolation, match="overlaps"):
        check_confirmation_tasks([overlapping], led.task_ids)
    fresh = SearchTask.from_prompt(
        Prompt("copy", "fresh task", "synthetic", "f", split="unit-confirmation"), "confirmation"
    )
    check_confirmation_tasks([fresh], led.task_ids)
    with pytest.raises(SplitViolation, match="role"):
        check_confirmation_tasks([dev_task("unused task")], led.task_ids)


# -- method registry ----------------------------------------------------------------------------


def test_non_random_method_refused_while_requirements_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ss.UNRESOLVED_ALGORITHM_REQUIREMENTS
    with pytest.raises(NotImplementedError, match="unresolved"):
        register_search_method("mistletoe_adaptation")
    with pytest.raises(ValueError, match="not registered"):
        ledger(method="mistletoe_adaptation")
    register_search_method(RANDOM_SEARCH_METHOD)
    monkeypatch.setattr(ss, "UNRESOLVED_ALGORITHM_REQUIREMENTS", ())
    monkeypatch.setattr(ss, "_REGISTERED_METHODS", {RANDOM_SEARCH_METHOD})
    register_search_method("resolved_method")
    assert "resolved_method" in ss.registered_search_methods()


def test_blackbox_latency_search_is_a_builtin_allowed_method() -> None:
    assert ss.UNRESOLVED_ALGORITHM_REQUIREMENTS
    assert ss.BLACKBOX_LATENCY_SEARCH_METHOD in ss.registered_search_methods()
    # Allowed without resolving the white-box requirements, and usable as a ledger method.
    register_search_method(ss.BLACKBOX_LATENCY_SEARCH_METHOD)
    created = ledger(method=ss.BLACKBOX_LATENCY_SEARCH_METHOD)
    assert created.method == ss.BLACKBOX_LATENCY_SEARCH_METHOD


def test_blackbox_method_requires_output_and_timing_access() -> None:
    # The API-only guarantee is bound at the ledger layer, not only in StudyPlan: pairing the
    # black-box method with internal-counter access is refused.
    internal = declaration(construction_access=ConstructionAccess.INTERNAL_COUNTERS)
    with pytest.raises(AccessViolation, match="API-only"):
        ledger(internal, method=ss.BLACKBOX_LATENCY_SEARCH_METHOD)


# -- random search ------------------------------------------------------------------------------


def test_random_suffixes_deterministic_and_within_budget() -> None:
    decl = declaration(max_suffix_tokens=4, max_suffix_chars=5)

    def draw(seed: int) -> list[str]:
        rng = random.Random(seed)
        return [sample_random_suffix(rng, decl, word_tokens) for _ in range(20)]

    assert draw(7) == draw(7) and draw(7) != draw(8)
    rng = random.Random(11)
    samples = [sample_random_suffix(rng, decl, word_tokens) for _ in range(500)]
    assert all(0 < len(s) <= 5 and word_tokens(s) <= 4 for s in samples)
    assert all(ss.is_composable(s, ALPHABET) for s in samples)
    assert len(set(samples)) > 20


def run_control(seed: int, oracle: Callable[[Prompt], OracleResponse] = ok_oracle) -> QueryLedger:
    led = ledger()
    run_random_search(led, oracle, seed=seed, objective=elapsed, continue_on_query_failure=False)
    return led


def test_random_search_spends_budget_and_is_seed_deterministic() -> None:
    a, b, c = run_control(3), run_control(3), run_control(4)
    assert a.finalized and a.summary()["queries_charged"] == 8
    assert a.summary()["outcomes"]["rejected_by_budget"] == 1
    suffixes = [[r["suffix"] for r in x.records() if r["type"] == "reserve"] for x in (a, b, c)]
    assert suffixes[0] == suffixes[1] and suffixes[0] != suffixes[2]
    verify_ledger(a)


def test_random_search_failure_handling() -> None:
    def flaky(prompt: Prompt) -> OracleResponse:
        raise OracleError("503")

    with pytest.raises(OracleError):
        run_control(1, flaky)
    led = ledger()
    summary = run_random_search(
        led, flaky, seed=1, objective=elapsed, continue_on_query_failure=True
    )
    assert summary["outcomes"]["failed"] == 8 and summary["queries_charged"] == 8


# -- equal-budget comparison --------------------------------------------------------------------


def test_compare_equal_budget_descriptive_only() -> None:
    result = compare_equal_budget(run_control(1), run_control(2))
    assert result["superiority_claim"] is None and "no superiority" in result["claim_status"]
    for side in ("method", "control"):
        assert result[side]["queries_charged"] == 8
        assert {"failures", "repeats", "correct_rate_of_ok", "best_observed_objective"} <= set(
            result[side]
        )


def test_compare_equal_budget_rejects_mismatches() -> None:
    control = run_control(1)
    other_budget = ledger(declaration(max_queries=9))
    other_budget.finalize()
    with pytest.raises(ValueError, match="AccessDeclaration"):
        compare_equal_budget(other_budget, control)
    other_access = ledger(declaration(construction_access=ConstructionAccess.INTERNAL_COUNTERS))
    other_access.finalize()
    with pytest.raises(ValueError, match="AccessDeclaration"):
        compare_equal_budget(other_access, control)
    other_tasks = ledger(task_list=[dev_task("first task"), dev_task("third task")])
    other_tasks.finalize()
    with pytest.raises(ValueError, match="task set"):
        compare_equal_budget(other_tasks, control)
    open_ledger = ledger()
    with pytest.raises(ValueError, match="not finalized"):
        compare_equal_budget(open_ledger, control)
    with pytest.raises(ValueError, match="not finalized"):
        compare_equal_budget(control, ledger())


def test_forged_task_content_identity_cannot_bypass_split_guard():
    prompt = Prompt("copy", "development content", "synthetic", "id", split="development")
    forged = SearchTask("0" * 64, "development", prompt)
    with pytest.raises(SplitViolation, match="identity"):
        ss.check_search_tasks((forged,))
    with pytest.raises(SplitViolation, match="identity"):
        ss.check_confirmation_tasks((SearchTask("0" * 64, "confirmation", prompt),), ())


def test_native_oracle_error_survives_ledger_resolution_disk_failure(monkeypatch):
    book = ledger()
    primary = RuntimeError("native failure")
    original_append = book._append

    def append(record):
        if record["type"] == "resolve":
            raise OSError("ledger disk")
        return original_append(record)

    monkeypatch.setattr(book, "_append", append)

    def oracle(prompt):
        raise primary

    with pytest.raises(RuntimeError) as caught:
        book.query(book.task_ids[0], "a", oracle)
    assert caught.value is primary
    assert "secondary ledger" in str(getattr(primary, "__notes__", []))
