"""Real input-schema split guards; all execution seams are CPU fixtures."""

from __future__ import annotations

import copy
import importlib
import json
import time
from pathlib import Path

import pytest
from test_eagle3_development_driver import Lifecycle, drain

from specdec_robustness.attacks.search_study import StudyPlanError
from specdec_robustness.attacks.suffix_search import QueryLedger, SplitViolation


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("eagle3_development_schema")


def raw(m):
    return (m.ROOT / m.PROPOSAL).read_bytes()


def encode(document):
    return json.dumps(document, allow_nan=False).encode()


def test_actual_proposal_exactbytes_complete_fourstage_schema(m):
    plan, report = m.prepare(raw(m))
    assert (
        len(plan.dev_tasks)
        == len(plan.selection_tasks)
        == len(plan.confirmation_tasks)
        == len(plan.final_tasks)
        == 2
    )
    assert plan.selection_max_queries == 15 and plan.selection_max_compute_seconds == 60.0
    assert report["independent_selection_schema_implemented"] is True
    assert report["independent_selection_execution_implemented"] is True
    assert report["independent_selection_native_execution_verified"] is False
    assert report["launch_ready"] is False and report["spending_authorized"] is False
    assert report["development_inputs"]["charges_per_arm"] == dict.fromkeys(m.driver.METHODS, 51)
    assert report["development_inputs_sha256"] == m.driver.digest(report["development_inputs"])


def test_exact_reviewed_input_sha_rejected_before_preparation(m):
    with pytest.raises(ValueError, match="immutable proposal"):
        m.prepare(raw(m), expected_sha256="0" * 64)


@pytest.mark.parametrize("data", [b'{"a":1,"a":2}', b'{"x":NaN}', b'{"x":Infinity}'])
def test_ambiguous_json_refused(m, data):
    with pytest.raises(ValueError):
        m.prepare(data)


@pytest.mark.parametrize("role", modes := ["development", "selection", "confirmation", "final"])
def test_no_shortening_any_reserved_or_measured_panel(m, role):
    document = json.loads(raw(m))
    document["exact_tasks"].remove(next(v for v in document["exact_tasks"] if v["role"] == role))
    with pytest.raises(ValueError, match="full two-task"):
        m.prepare(encode(document))


@pytest.mark.parametrize(
    "field,value",
    [
        ("compute_started", 0),
        ("spending_authorized_by_this_document", 0),
        ("compute_started", True),
    ],
)
def test_prospective_boolean_flags_cannot_be_coerced(m, field, value):
    document = json.loads(raw(m))
    document[field] = value
    with pytest.raises(ValueError, match="prospective"):
        m.prepare(encode(document))


@pytest.mark.parametrize("source", ["development", "confirmation", "final"])
def test_cross_stage_template_reuse_refused_even_with_different_prompt_hash(m, source):
    document = json.loads(raw(m))
    rows = document["exact_tasks"]
    family = next(v["template_family"] for v in rows if v["role"] == source)
    selected = next(v for v in rows if v["role"] == "selection")
    selected["template_family"] = family
    selected["prompt"]["metadata"]["template_family"] = family
    with pytest.raises(StudyPlanError, match="overlap"):
        m.prepare(encode(document))


def test_reserved_model_exposure_flag_and_input_mutation_refused(m):
    document = json.loads(raw(m))
    document["reserved_confirmation"]["inputs_exposed_to_model"] = True
    with pytest.raises(ValueError, match="already queried"):
        m.prepare(encode(document))
    document = json.loads(raw(m))
    document["exact_tasks"][0]["prompt"]["messages"][0]["content"] += "changed"
    with pytest.raises(ValueError, match="identity"):
        m.prepare(encode(document))


def test_reserved_stage_cannot_be_charged_as_development_query(m):
    plan, _ = m.prepare(raw(m))
    with pytest.raises(SplitViolation, match="development"):
        QueryLedger(
            plan.declaration, plan.selection_tasks, method=m.driver.METHODS[0], tokenizer=len
        )


def test_actual_driver_only_queries_dev_and_charges_full96plus6(m, tmp_path):
    plan, prepared = m.prepare(raw(m))
    frozen = prepared["development_inputs"]
    queried = []

    def factory(lifecycle, session, phase, method, output, deadline):
        def oracle(prompt):
            from specdec_robustness.attacks.suffix_search import OracleResponse

            queried.append(prompt.prompt_id)
            return OracleResponse("fixture", True, 0.1)

        return oracle

    report = m.driver.run(
        plan,
        frozen,
        Lifecycle(),
        tmp_path / "development",
        time.monotonic() + 30,
        expected_inputs_sha256=m.driver.digest(frozen),
        oracle_factory=factory,
        drain=drain,
    )
    assert len(queried) == 102 and len(report["rows"]) == 96
    assert set(queried) == {v.prompt.prompt_id for v in plan.dev_tasks}
    assert not set(queried) & {v.prompt.prompt_id for v in plan.selection_tasks + plan.final_tasks}
    assert report["confirmation_executed"] is False


def test_noncanonical_access_and_warmup_leakage_refused(m):
    document = json.loads(raw(m))
    document["access"]["insertion"] = "assistant_prefix"
    with pytest.raises(ValueError, match="exact access"):
        m.prepare(encode(document))
    document = json.loads(raw(m))
    document["development"]["inputs"]["warmups"][0]["task_id"] = document["independent_selection"][
        "task_ids"
    ][0]
    with pytest.raises(ValueError, match="development tasks"):
        m.prepare(encode(document))


def test_plan_projection_cannot_omit_or_change_selection_budget(m):
    document = json.loads(raw(m))
    del document["development"]["plan_projection"]["selection_budget"]
    with pytest.raises(ValueError, match="stage plan projection"):
        m.prepare(encode(document))
    document = copy.deepcopy(json.loads(raw(m)))
    document["independent_selection"]["queries_per_arm"] = 14
    with pytest.raises(ValueError, match="allowance"):
        m.prepare(encode(document))
