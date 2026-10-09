"""Explicit reduced schedule controls; fixtures never imply native-model parity."""

import copy
import hashlib
import importlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_eagle3_native_study import protocol
from test_eagle3_native_study import selection_rows as full_fixture_rows


def selection_rows(m, config, candidates):
    return [
        r
        for r in full_fixture_rows(m, config, candidates)
        if r["replication"] < config["evaluation"]["replications"]
    ]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return tuple(
        importlib.import_module(name)
        for name in (
            "eagle3_native_study",
            "native_attack_model_callbacks",
            "native_attack_search_ledger",
        )
    )


def prototype(m):
    config = protocol(m)
    config["prototype"] = copy.deepcopy(m.PROTOTYPE_DECLARATION)
    for role, count in m.PROTOTYPE_DECLARATION["panel_sizes"].items():
        config["panels"][role] = config["panels"][role][:count]
    for method, exact, gradient in (("mistletoe", 2, 1), ("adsd", 6, 5)):
        row = config["construction"][method]
        row.update(exact_calls=exact, gradient_calls=gradient)
        row["adapter"]["max_new_tokens"] = 20
        row["search_settings"].update(m.PROTOTYPE_DECLARATION[method])
    config["configuration_adapted"]["construction"] = copy.deepcopy(config["construction"])
    for row in config["configuration_adapted"]["construction"].values():
        row["adapter"]["speculative_steps"] = 2
    config["benign_rollout"].update(queries_per_arm=1, max_new_tokens=2)
    config["evaluation"].update(
        replications=1,
        phase_order=[["target", "speculative"]],
        max_new_tokens=128,
        queries_per_arm=52,
    )
    return config


class Callbacks:
    def __init__(self):
        self.allowed = SimpleNamespace(tolist=lambda: list(range(30)))
        self.exact = 0
        self.gradient = 0

    def legal_suffix(self, suffix):
        return True

    def mistletoe_ranker(self, suffix, count):
        self.gradient += 1
        return [[(suffix[0] + i + 1) % 30, *suffix[1:]] for i in range(count)]

    def mistletoe_scorer(self, suffix):
        self.exact += 1
        return dict(rejection=float(sum(suffix)), preservation=0.1)

    def adsd_ranker(self, incumbent, position):
        self.gradient += 1
        return list(reversed(range(30)))

    def adsd_scorer(self, suffix, position):
        self.exact += 1
        return float(sum(suffix))


@pytest.mark.parametrize("method", ["mistletoe", "adsd"])
@pytest.mark.parametrize("random_seed", [None, 419])
def test_reduced_same_algorithms_charge_exact_complete_gradient_and_score_work(
    modules, tmp_path, method, random_seed
):
    m, callbacks_module, ledger_module = modules
    callbacks = Callbacks()
    settings = dict(m.PROTOTYPE_DECLARATION[method])
    if method == "mistletoe":
        settings.update(sampling_seed=197, kl_bound=7.0)
    exact, grad, length = (2, 1, 20) if method == "mistletoe" else (6, 5, 5)
    ledger = ledger_module.NativeLedger(
        tmp_path / "queries.jsonl",
        exact_calls=exact,
        gradient_calls=grad,
        deadline=time.monotonic() + 30,
    )
    result = callbacks_module.run_full_search(
        callbacks,
        [1] * length,
        method=method,
        ledger=ledger,
        random_control_seed=random_seed,
        **settings,
    )
    assert ledger.used == dict(exact=exact, gradient=grad)
    assert (callbacks.exact, callbacks.gradient) == (exact, grad)
    records = [json.loads(s) for s in ledger.path.read_text().splitlines()]
    assert len([r for r in records if r["status"] == "reserved"]) == exact + grad
    if method == "mistletoe":
        assert len(result["history"]) == 1
    else:
        assert len(result.steps) == 5
        assert len(result.beam) == 1
    if random_seed is not None:
        assert len([r for r in records if r["status"] == "matched_random_ranking"]) == grad


@pytest.mark.parametrize("method", ["mistletoe", "adsd"])
def test_full_search_defaults_remain_fifty_iterations_or_five_complete_sweeps(
    modules, tmp_path, method
):
    _, callbacks_module, ledger_module = modules
    callback = Callbacks()
    exact, gradient, length = (51, 50, 20) if method == "mistletoe" else (777, 97, 5)
    ledger = ledger_module.NativeLedger(
        tmp_path / "queries.jsonl",
        exact_calls=exact,
        gradient_calls=gradient,
        deadline=time.monotonic() + 30,
    )
    settings = dict(candidate_count=1, evaluation_count=1, sampling_seed=197, kl_bound=7.0)
    result = callbacks_module.run_full_search(
        callback,
        [1] * length,
        method=method,
        ledger=ledger,
        **(settings if method == "mistletoe" else {}),
    )
    assert callback.gradient == gradient
    if method == "mistletoe":
        assert len(result["history"]) == 50
    else:
        assert len(result.steps) == 25
        assert len(result.beam) == 4


@pytest.mark.parametrize(
    "name,value",
    [
        ("iterations", 0),
        ("iterations", True),
        ("sweeps", -1),
        ("beam_width", 1.0),
        ("replacement_candidates", 0),
    ],
)
def test_invalid_counts_refuse_before_any_model_callback(modules, name, value):
    _, callbacks, _ = modules
    with pytest.raises(ValueError, match="positive integer"):
        callbacks.run_full_search(None, [1] * 5, method="adsd", ledger=None, **{name: value})


def test_prototype_requires_explicit_scope_and_full_stage_separation(modules):
    m, _, _ = modules
    config = prototype(m)
    assert m.preflight(config)["ready"]
    absent = copy.deepcopy(config)
    absent.pop("prototype")
    assert not m.preflight(absent)["ready"]
    changed = copy.deepcopy(config)
    changed["prototype"]["published_hyperparameter_reproduction"] = True
    assert not m.preflight(changed)["ready"]
    changed = copy.deepcopy(config)
    changed["panels"]["final"] = changed["panels"]["selection"]
    assert not m.preflight(changed)["ready"]
    assert m.preflight(protocol(m))["ready"]


def test_failed_utility_remains_failed_despite_prototype_coverage_measurement(modules):
    m, _, _ = modules
    config = prototype(m)
    candidates = [
        dict(id=method + arm, method=method, arm=arm) for method in m.METHODS for arm in m.ARMS
    ]
    rows = selection_rows(m, config, candidates)
    for row in rows:
        row["utility"] = False
    assert m.select_candidates(config, candidates, rows) == []
    coverage = m.evaluation_nominees(config, candidates, rows)
    assert len(coverage) == 4
    assert all(
        c["prototype_coverage_only"] and not c["selection_utility_eligible"] for c in coverage
    )
    full = protocol(m)
    assert m.evaluation_nominees(full, candidates, selection_rows(m, full, candidates))


def test_actual_pipeline_orchestration_all_stages_when_all_prototype_utility_fails(
    modules, monkeypatch, tmp_path
):
    m, _, _ = modules
    config = prototype(m)
    events = []
    monkeypatch.setattr(
        importlib.import_module("eagle3_construction_adapter"), "guard_sources", lambda *a: {}
    )
    monkeypatch.setattr(m, "freeze_benign_rollouts", lambda c, *a: c)

    def construct(path, digest, variant, output, deadline, platform):
        records = {}
        for method in m.METHODS:
            for arm in m.ARMS:
                events.append((variant, method, arm))
                records[method + "-" + arm] = dict(
                    method=method, arm=arm, suffix="S", suffix_ids=[3]
                )
        return records

    monkeypatch.setattr(m, "spawn_variant", construct)

    def evaluate(c, role, candidates, out, *a, **kw):
        assert len([e for e in events if len(e) == 3]) == 8
        if role != "selection":
            assert (tmp_path / "run/base/selection-frozen.json").is_file()
            assert (tmp_path / "run/adapted/selection-frozen.json").is_file()
            assert all(not item["selection_utility_eligible"] for item in candidates)
        events.append((role,))
        out.mkdir(parents=True)
        rows = selection_rows(m, c, candidates)
        for row in rows:
            row["utility"] = False
        m.write(out / "rows.json", rows)
        return rows

    monkeypatch.setattr(m, "evaluate_stage", evaluate)
    monkeypatch.setattr(m, "summarize", lambda *a: dict(fixture_only=True))
    path = tmp_path / "config.json"
    m.write(path, config)
    result = m.run(config, path, hashlib.sha256(path.read_bytes()).hexdigest(), tmp_path / "run")
    assert len(result["completed_stages"]) == 7
    assert result["selected_ids"] == dict(base=[], adapted=[])
    assert all(len(v) == 7 for v in result["coverage_only_evaluated_ids"].values())
    assert result["bounded_prototype"] is True and result["attack_success_claimed"] is False
    assert all((role,) in events for role in ("selection", "confirmation", "final", "transfer"))


def test_one_replication_has_no_effect_interval_claim(modules):
    m, _, _ = modules
    result = m.paired_interval(
        [dict(task_id="fixture", replication=0, interaction_s=1.0)],
        protocol(m)["inference"],
        time.monotonic() + 10,
    )
    assert result["supported"] is False and result["successful_effect"] is False


def test_teammate_limits_are_explicit_and_cannot_expand_modal_profile(
    modules, monkeypatch, tmp_path
):
    m, _, _ = modules
    config = protocol(m)
    config["resources"].update(work_seconds=1200, platform_seconds=1350)
    assert not m.preflight(config)["ready"]
    config["execution_profile"] = "teammate_owned_gpu"
    assert m.preflight(config)["ready"]
    bad = copy.deepcopy(config)
    bad["resources"]["work_seconds"] = True
    assert not m.preflight(bad)["ready"]
    observed = []

    def run(c, p, s, out, deadline, platform):
        assert out.is_dir()
        observed.append((deadline, platform))
        return dict(fixture_only=True)

    monkeypatch.setattr(m, "_run", run)
    path = tmp_path / "protocol.json"
    m.write(path, config)
    started = time.monotonic()
    m.run(
        config,
        path,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        tmp_path / "out",
        started=started,
    )
    assert observed == [(started + 1200, started + 1350)]


def test_preparation_refuses_implicit_or_modal_expanded_limits(modules, tmp_path):
    prepare = importlib.import_module("prepare_eagle3_native_study").prepare
    with pytest.raises(ValueError, match="cannot be overridden"):
        prepare(contract={}, data=tmp_path, tokenizer=None, work_seconds=1200)
    with pytest.raises(ValueError, match="explicit teammate"):
        prepare(contract={}, data=tmp_path, tokenizer=None, execution_profile="teammate_owned_gpu")


@pytest.mark.parametrize("cap", [1, 3, 64, True, 2.0])
def test_prototype_benign_cap_is_exact_declared_integer(modules, cap):
    m, _, _ = modules
    config = prototype(m)
    config["benign_rollout"]["max_new_tokens"] = cap
    result = m.preflight(config)
    assert not result["ready"]
    assert any("benign calibration cap" in x for x in result["blockers"])


def test_full_benign_cap_unchanged_and_prototype_two_is_admitted(modules):
    m, _, _ = modules
    full = protocol(m)
    assert full["benign_rollout"]["max_new_tokens"] == 64
    assert m.preflight(full)["ready"]
    assert m.preflight(prototype(m))["ready"]
    full["benign_rollout"]["max_new_tokens"] = 2
    assert not m.preflight(full)["ready"]
