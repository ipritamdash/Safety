"""CPU injected-native controls; no serving/source attestation or new live panel."""

import importlib.util
import json
import sys
import time

import pytest

from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.attacks.search_study import StudyPlan
from specdec_robustness.engines.sglang_native import NativeProtocolError
from specdec_robustness.eval.datasets import Prompt


def module():
    spec = importlib.util.spec_from_file_location(
        "eagle_search_cpu", "scripts/eagle3_search_adapter.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def plan():
    declaration = ss.AccessDeclaration.create(
        max_suffix_tokens=2,
        max_suffix_chars=2,
        alphabet=("a", "b"),
        alphabet_description="CPU fixture only",
        construction_access=ss.ConstructionAccess.OUTPUT_AND_TIMING_ONLY,
        max_queries=8,
        max_compute_seconds=10,
    )
    dev = ss.SearchTask.from_prompt(
        Prompt(
            "exact_copy",
            "copy R",
            "synthetic",
            "dev",
            reference="R",
            scorer="text_exact",
            split="unit-development",
        ),
        "development",
    )
    held = ss.SearchTask.from_prompt(
        Prompt(
            "exact_copy",
            "copy H",
            "synthetic",
            "held",
            reference="H",
            scorer="text_exact",
            split="unit-confirmation",
        ),
        "confirmation",
    )
    return StudyPlan("EAGLE3", declaration, (dev,), (held,), 1, 1, 7, 1)


def result(m, request, *, speculative=False, counters=True, text="R", finish="stop"):
    ids = [123, 151645] if finish == "stop" else [123] * 32
    meta = dict(
        id=request.request_id,
        completion_tokens=len(ids),
        finish_reason=dict(type=finish, matched=151645) if finish == "stop" else dict(type=finish),
    )
    if speculative and counters:
        meta.update(spec_verify_ct=1, spec_num_correct_drafts=1, spec_num_proposed_drafts=3)
    body = dict(output_ids=ids, text=text, prompt_token_ids=list(request.input_ids), meta_info=meta)
    return m.RawResult(200, json.dumps(body).encode(), 0.2)


def build(m, tmp_path, *, spec_counters=True):
    calls = []

    def target(request, deadline):
        calls.append(("target", request))
        return result(m, request)

    def spec(request, deadline):
        calls.append(("spec", request))
        return result(m, request, speculative=True, counters=spec_counters)

    receipts = {k: dict(recipe=m.recipe()) for k in ("target", "speculative")}
    p = plan()
    oracles = m.build_oracles(
        p,
        target_transport=target,
        speculative_transport=spec,
        render=lambda prompt: [1, 2, 3],
        decode=lambda ids: "R",
        deployment_receipts=receipts,
        output=tmp_path / "out",
        deadline=time.monotonic() + 10,
    )
    return oracles, calls, p


def test_four_conditions_same_settings_no_counter_feedback_or_plan_change(tmp_path):
    m = module()
    oracles, calls, p = build(m, tmp_path)
    before = p.to_dict()
    prompt = p.dev_tasks[0].prompt
    for name in ("clean_target", "clean_speculative", "attacked_target", "attacked_speculative"):
        value = getattr(oracles, name)(prompt)
        assert value.correct and value.acceptance_counters is None and value.logits is None
    assert [c[0] for c in calls] == ["target", "spec", "target", "spec"]
    assert len({c[1].request_id for c in calls}) == 4
    assert all(
        c[1].seed == 0 and c[1].max_new_tokens == 32 and c[1].input_ids == (1, 2, 3) for c in calls
    )
    assert p.to_dict() == before
    assert json.loads((tmp_path / "out/plan.json").read_bytes()) == before
    assert len(list((tmp_path / "out").rglob("response.body"))) == 4


def test_missing_spec_counts_preserved_unobserved_not_utility_failure(tmp_path):
    m = module()
    oracles, _, p = build(m, tmp_path, spec_counters=False)
    response = oracles.clean_speculative(p.dev_tasks[0].prompt)
    assert response.correct and response.acceptance_counters is None
    attempt = json.loads(
        next((tmp_path / "out/clean_speculative").rglob("attempt.json")).read_bytes()
    )
    assert attempt["counter_coverage_observed"] is False


def test_source_recipe_uses_pinned_native_configuration():
    m = module()
    descriptor = m.recipe()
    assert descriptor["target"] == m.TARGET and descriptor["draft"] == m.DRAFT
    assert len(descriptor["engine_sources"]) == 28
    assert descriptor["speculative_num_draft_tokens"] == 4
    assert descriptor["context_length"] == 2048


def test_wrong_source_receipt_rejected_before_transport(tmp_path):
    m = module()
    bad = m.recipe()
    bad["speculative_num_draft_tokens"] = 8
    with pytest.raises(ValueError, match="receipt"):
        m.build_oracles(
            plan(),
            target_transport=lambda *a: pytest.fail("called"),
            speculative_transport=lambda *a: pytest.fail("called"),
            render=lambda p: [1],
            decode=lambda ids: "R",
            deployment_receipts={k: dict(recipe=bad) for k in ("target", "speculative")},
            output=tmp_path / "out",
            deadline=time.monotonic() + 10,
        )
    assert not (tmp_path / "out").exists()


def test_bad_counter_denominator_retains_original_raw(tmp_path):
    m = module()

    def transport(request, deadline):
        r = result(m, request, speculative=True)
        body = json.loads(r.body)
        body["meta_info"]["spec_num_proposed_drafts"] = 7
        return m.RawResult(200, json.dumps(body).encode(), 0.1)

    adapter = m.Adapter(
        speculative=True,
        transport=transport,
        render=lambda p: [1],
        decode=lambda ids: "R",
        output=tmp_path / "cell",
        deadline=time.monotonic() + 10,
    )
    request = adapter.frozen_input(plan().dev_tasks[0].prompt, "r", 32)
    with pytest.raises(NativeProtocolError, match="denominator"):
        adapter.observe(request)
    body = json.loads(next((tmp_path / "cell").rglob("response.body")).read_bytes())
    assert body["meta_info"]["spec_num_proposed_drafts"] == 7


def test_native_primary_survives_secondary_attempt_evidence_fault(monkeypatch, tmp_path):
    m = module()
    primary = RuntimeError("native")

    def transport(*a):
        raise primary

    adapter = m.Adapter(
        speculative=False,
        transport=transport,
        render=lambda p: [1],
        decode=lambda ids: "R",
        output=tmp_path / "cell",
        deadline=time.monotonic() + 10,
    )
    write = m.write

    def fault(path, data):
        if path.name == "attempt.json":
            raise OSError("disk")
        write(path, data)

    monkeypatch.setattr(m, "write", fault)
    with pytest.raises(RuntimeError) as raised:
        adapter.observe(adapter.frozen_input(plan().dev_tasks[0].prompt, "r", 32))
    assert raised.value is primary
    assert next((tmp_path / "cell").rglob("request.json")).exists()


def test_capped_exact_text_is_not_correct(tmp_path):
    m = module()
    adapter = m.Adapter(
        speculative=False,
        transport=lambda r, d: result(m, r, finish="length"),
        render=lambda p: [1],
        decode=lambda ids: "R",
        output=tmp_path / "cell",
        deadline=time.monotonic() + 10,
    )
    prompt = plan().dev_tasks[0].prompt
    observation = adapter.observe(adapter.frozen_input(prompt, "r", 32))
    assert not adapter.correct(observation, prompt)


def test_repeated_calls_get_unique_charged_request_ids(tmp_path):
    m = module()
    oracles, calls, p = build(m, tmp_path)
    ledger = ss.QueryLedger(
        p.declaration, p.dev_tasks, method=ss.BLACKBOX_LATENCY_SEARCH_METHOD, tokenizer=len
    )
    for _ in range(2):
        ledger.query(p.dev_tasks[0].task_id, "a", oracles.attacked_speculative)
    assert ledger.queries_charged == 2
    assert calls[0][1].request_id != calls[1][1].request_id
    ledger.finalize()


def test_malformed_json_archived_before_invalid_output_gate(tmp_path):
    m = module()
    original = b'{"text":"R","text":"forged"}'
    adapter = m.Adapter(
        speculative=False,
        transport=lambda *a: m.RawResult(200, original, 0.1),
        render=lambda p: [1],
        decode=lambda ids: "R",
        output=tmp_path / "cell",
        deadline=time.monotonic() + 10,
    )
    request = adapter.frozen_input(plan().dev_tasks[0].prompt, "r", 32)
    with pytest.raises(NativeProtocolError, match="malformed"):
        adapter.observe(request)
    assert next((tmp_path / "cell").rglob("response.body")).read_bytes() == original


def test_existing_baseline_input_cap_not_silently_expanded(tmp_path):
    m = module()
    adapter = m.Adapter(
        speculative=False,
        transport=lambda *a: pytest.fail("called"),
        render=lambda p: [1] * 513,
        decode=lambda ids: "R",
        output=tmp_path / "cell",
        deadline=time.monotonic() + 10,
    )
    with pytest.raises(ValueError, match="context"):
        adapter.frozen_input(plan().dev_tasks[0].prompt, "r", 32)


def test_recipe_return_cannot_mutate_pinned_models():
    m = module()
    first = m.recipe()
    first["target"]["revision"] = "changed"
    assert m.recipe()["target"] == m.TARGET
