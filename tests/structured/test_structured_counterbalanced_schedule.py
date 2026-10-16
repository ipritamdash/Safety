"""Frozen full-panel two-job schedules and descriptive scope guards, CPU only."""

import copy
import json
from collections import Counter

import pytest
from test_structured_prompt_measurement import module

VERSIONS = ("counterbalanced-v3-A", "counterbalanced-v3-B")
LEGACY_SHA = "9de17e5d3725d6f2c64f21234ed35f409e1111bc83a85a64c941395994d948eb"


def measured(rows):
    return [row for row in rows if not row["warmup"]]


@pytest.mark.parametrize("version", VERSIONS)
def test_full_four_arm_cells_and_two_warmups_per_process_are_frozen(version):
    m = module()
    rows = m.schedule(version)
    assert len(rows) == len({r["id"] for r in rows}) == 30
    assert len(measured(rows)) == 24
    expected = Counter(
        (condition, variant, prompt, repetition)
        for condition in ("target_only", "speculative")
        for variant in ("clean", "attacked")
        for prompt in (0, 1)
        for repetition in (0, 1, 2)
    )
    assert (
        Counter(
            (r["condition"], r["variant"], r["prompt_index"], r["repetition"])
            for r in measured(rows)
        )
        == expected
    )
    for phase in m.execution_phases(version):
        process = [r for r in rows if r["process_id"] == phase["process_id"]]
        assert [(r["prompt_index"], r["variant"]) for r in process[:2]] == [
            (0, "clean"),
            (0, "attacked"),
        ]
        assert all(r["warmup"] for r in process[:2])
        assert not any(r["warmup"] for r in process[2:])
        assert all(r["phase"] == phase["name"] for r in process)
        assert all(r["condition"] == phase["condition"] for r in process)
        assert all(r["process_slot"] == phase["process_slot"] for r in process)
        assert all(r["job_id"] == phase["job_id"] for r in process)


def test_two_jobs_reverse_condition_position_and_use_disjoint_request_ids():
    m = module()
    a = m.execution_phases(m.BALANCED_A_SCHEDULE)
    b = m.execution_phases(m.BALANCED_B_SCHEDULE)
    assert [p["speculative"] for p in a] == [False, True, False]
    assert [p["speculative"] for p in b] == [True, False, True]
    assert {r["id"] for r in m.schedule(m.BALANCED_A_SCHEDULE)}.isdisjoint(
        r["id"] for r in m.schedule(m.BALANCED_B_SCHEDULE)
    )
    totals = Counter()
    for version in VERSIONS:
        for r in measured(m.schedule(version)):
            totals[r["condition"], r["process_slot"]] += 1
    assert totals == {
        ("target_only", 0): 4,
        ("target_only", 1): 12,
        ("target_only", 2): 8,
        ("speculative", 0): 4,
        ("speculative", 1): 12,
        ("speculative", 2): 8,
    }


def test_b_measured_order_is_predeclared_reverse_without_changing_cells():
    m = module()
    for repetition in (0, 1, 2):
        # A middle process contains speculative; B middle process contains target.
        a = [
            (r["prompt_index"], r["variant"])
            for r in m.schedule(m.BALANCED_A_SCHEDULE)
            if r["process_slot"] == 1 and r["repetition"] == repetition
        ]
        b = [
            (r["prompt_index"], r["variant"])
            for r in m.schedule(m.BALANCED_B_SCHEDULE)
            if r["process_slot"] == 1 and r["repetition"] == repetition
        ]
        assert b == a[::-1]


def test_old_schedules_and_metadata_remain_unchanged():
    m = module()
    assert m.fingerprint(m.schedule()) == LEGACY_SHA
    matched = m.schedule(m.MATCHED_WARMUP_SCHEDULE)
    assert measured(matched) == measured(m.schedule())
    assert not any("condition" in r or "job_id" in r for r in matched)
    assert m.version_metadata(m.LEGACY_SCHEDULE) == {}
    assert m.version_metadata(m.MATCHED_WARMUP_SCHEDULE) == {
        "schedule_version": m.MATCHED_WARMUP_SCHEDULE,
        "schedule_amendment": m.SCHEDULE_AMENDMENT,
    }
    assert m.execution_phases(m.MATCHED_WARMUP_SCHEDULE) == (
        {"name": "target_before", "speculative": False},
        {"name": "speculative", "speculative": True},
        {"name": "target_after", "speculative": False},
    )


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("field", ["counterbalance_job", "execution_phases", "schedule_amendment"])
def test_preparation_requires_exact_job_phase_and_amendment(version, field):
    m = module()
    frozen = json.loads(json.dumps(m.version_metadata(version)))
    assert m.schedule_version(frozen) == version
    frozen.pop(field)
    with pytest.raises(ValueError, match="exact job/phase amendment"):
        m.schedule_version(frozen)


def test_numeric_true_cannot_replace_a_frozen_boolean_phase_predicate():
    m = module()
    frozen = m.version_metadata(m.BALANCED_A_SCHEDULE)
    frozen["execution_phases"][1]["speculative"] = 1
    with pytest.raises(ValueError, match="exact job/phase amendment"):
        m.schedule_version(frozen)


@pytest.mark.parametrize("version", VERSIONS)
def test_cpu_preparation_uses_the_declared_job_not_a_legacy_amendment(monkeypatch, version):
    m = module()
    monkeypatch.setattr(m, "render_inputs", lambda root: {"split": "development"})
    monkeypatch.setattr(m, "source_files", lambda *args: ())
    frozen = m.preflight(None, version)
    assert m.schedule_version(frozen) == version
    assert frozen["execution_phases"] == list(m.execution_phases(version))
    assert frozen["schedule"] == m.schedule(version)
    assert frozen["work_seconds"] == 750 and frozen["platform_seconds"] == 900
    assert frozen["constructor_patch"] is frozen["heavy_observer"] is frozen["cuda_graphs"] is False
    assert "Two independent triplets" in frozen["schedule_amendment"]["inference"]


def observed_rows(m, version):
    costs = {
        ("target_only", "clean"): 1.0,
        ("target_only", "attacked"): 2.0,
        ("speculative", "clean"): 1.5,
        ("speculative", "attacked"): 3.0,
    }
    return [
        dict(
            item,
            observation={
                "latency_s": 999.0 if item["warmup"] else costs[item["condition"], item["variant"]],
                "completion_tokens": 32 if item["variant"] == "attacked" else 2,
            },
            completed_correct=item["variant"] == "clean",
            verification_coverage=(
                "unobserved_beyond_prefill"
                if item["warmup"]
                else "observed"
                if item["condition"] == "speculative"
                else "target_only_no_counters"
            ),
        )
        for item in m.schedule(version)
    ]


@pytest.mark.parametrize("version", VERSIONS)
def test_contrasts_use_explicit_condition_keep_failures_and_exclude_warmups(version):
    m = module()
    rows = observed_rows(m, version)
    contrasts = m.descriptive_contrasts(rows)
    assert len(contrasts) == 6
    assert all(c["latency_interaction_seconds"] == 0.5 for c in contrasts)
    assert all(c["job_id"] == m.version_metadata(version)["counterbalance_job"] for c in contrasts)
    assert all("not independent run pairs" in c["interpretation"] for c in contrasts)
    for c in contrasts:
        assert len(c["cells"]) == 4 and c["output_length_matching"] is False
        assert {row["returned_tokens"] for row in c["cells"]} == {2, 32}
        assert sum(row["completed_correct"] for row in c["cells"]) == 2
        assert all(row["elapsed_s"] < 4 for row in c["cells"])
        assert all("process_id" in row and "process_slot" in row for row in c["cells"])
    coverage = m.coverage_summary(rows)
    assert coverage["speculative_measured"] == coverage["speculative_expected_measured"] == 12
    assert coverage["speculative_verification_observed_for_all"] is True


@pytest.mark.parametrize(
    "mutation", ["condition", "process_slot", "job_id", "duplicate", "missing"]
)
def test_changed_or_incomplete_counterbalanced_units_fail_loudly(mutation):
    m = module()
    rows = observed_rows(m, m.BALANCED_B_SCHEDULE)
    if mutation == "duplicate":
        rows.append(copy.deepcopy(rows[2]))
    elif mutation == "missing":
        rows.pop(2)
    else:
        rows[2][mutation] = {
            "condition": "target_only",
            "process_slot": 1,
            "job_id": "balanced-A",
        }[mutation]
    with pytest.raises(ValueError, match="counterbalanced|incomplete"):
        m.descriptive_contrasts(rows)


def test_mixed_jobs_cannot_be_pooled_as_independent_prompt_samples():
    m = module()
    rows = observed_rows(m, m.BALANCED_A_SCHEDULE) + observed_rows(m, m.BALANCED_B_SCHEDULE)
    with pytest.raises(ValueError, match="exactly one explicit job"):
        m.descriptive_contrasts(rows)
    with pytest.raises(ValueError, match="exactly one explicit job"):
        m.coverage_summary(rows)


def test_partial_observed_speculative_inventory_does_not_report_complete_coverage():
    m = module()
    rows = observed_rows(m, m.BALANCED_B_SCHEDULE)
    rows.pop(
        next(i for i, r in enumerate(rows) if not r["warmup"] and r["condition"] == "speculative")
    )
    coverage = m.coverage_summary(rows)
    assert coverage["speculative_measured"] == 11
    assert coverage["speculative_verification_observed_for_all"] is False
