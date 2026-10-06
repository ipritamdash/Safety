"""Package-free CPU integration; synthetic studies never serve models."""

import importlib.util
import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "phased_runner_cpu", "scripts/dflash_phased_runner.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fixture(m):
    spec = importlib.util.spec_from_file_location(
        "study_fixture", "tests/attacks/test_search_study.py"
    )
    f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    study = replace(f.plan(max_candidates=1), server_family="DFlash")
    value = m.serialize_study(study)
    import hashlib

    value.update(
        source_pins={
            x: hashlib.sha256((m.ROOT / x).read_bytes()).hexdigest() for x in m.required_sources()
        },
        work_seconds=750,
        platform_seconds=900,
        speculative_route="original_ratio",
        tokenizer_document={"explicit": "fixture"},
        tokenizer_cases=[{"explicit": "fixture"}],
    )
    return value


def test_preflight_preserves_exact_explicit_study_and_no_native_import():
    native_before = sys.modules.get("sglang")
    m = module()
    value = fixture(m)
    checked = m.preflight(json.dumps(value).encode())
    assert checked["plan"]["study"] == value["study"]
    assert sys.modules.get("sglang") is native_before
    assert checked["plan"]["sampling_protocol"]["temperature"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("work_seconds", 751),
        ("speculative_route", "native_greedy"),
        ("source_pins", {}),
        ("tokenizer_cases", []),
    ],
)
def test_missing_or_changed_explicit_identity_refused(field, value):
    m = module()
    data = fixture(m)
    data[field] = value
    with pytest.raises(ValueError):
        m.preflight(json.dumps(data).encode())


def test_task_hash_and_study_summary_drift_refused():
    m = module()
    data = fixture(m)
    data["development_tasks"][0]["task_id"] = "0" * 64
    with pytest.raises(ValueError, match="task identity"):
        m.preflight(json.dumps(data).encode())
    data = fixture(m)
    data["study"]["confirmation_budget"]["max_queries"] += 1
    with pytest.raises(ValueError, match="StudyPlan"):
        m.preflight(json.dumps(data).encode())


def test_early_tokenizer_before_lifecycle_and_exclusive_driver_directory(tmp_path, monkeypatch):
    m = module()
    data = fixture(m)
    calls = []
    original = m.sibling
    counter = SimpleNamespace(receipt={"verified": True})

    def load(assets):
        calls.append("tokenizer")
        return counter

    def lifecycle(**kwargs):
        calls.append("lifecycle")
        assert kwargs["output"] == tmp_path / "out/native"
        return object()

    def run_driver(plan, native, **kwargs):
        calls.append("driver")
        assert kwargs["tokenizer"] is counter
        assert kwargs["output"] == tmp_path / "out/driver"
        assert not kwargs["output"].exists()
        return {"status": "fixture_complete"}

    driver = original("dflash_phased_search")

    def sibling(name):
        if name == "dflash_suffix_tokenizer":
            return SimpleNamespace(load=load)
        if name == "dflash_phased_native_adapter":
            return SimpleNamespace(NativeLifecycle=lifecycle)
        if name == "dflash_phased_search":
            return SimpleNamespace(PhasedPlan=driver.PhasedPlan, run_phased=run_driver)
        return original(name)

    monkeypatch.setattr(m, "sibling", sibling)
    m.run(json.dumps(data).encode(), tmp_path / "out")
    assert calls == ["tokenizer", "lifecycle", "driver"]
    with pytest.raises(FileExistsError):
        m.run(json.dumps(data).encode(), tmp_path / "out")


def test_tokenizer_failure_prevents_lifecycle_and_preserves_error(tmp_path, monkeypatch):
    m = module()
    data = fixture(m)
    original = m.sibling
    primary = ValueError("asset drift")

    def load(assets):
        raise primary

    monkeypatch.setattr(
        m,
        "sibling",
        lambda n: SimpleNamespace(load=load) if n == "dflash_suffix_tokenizer" else original(n),
    )
    with pytest.raises(ValueError) as raised:
        m.run(json.dumps(data).encode(), tmp_path / "out")
    assert raised.value is primary
    assert json.loads((tmp_path / "out/runner-status.json").read_text())["status"] == "failed"


def test_expired_shared_deadline_prevents_output_creation(tmp_path):
    m = module()
    data = fixture(m)
    with pytest.raises(TimeoutError):
        m.run(json.dumps(data).encode(), tmp_path / "out", deadline=0)
    assert not (tmp_path / "out").exists()


def test_malformed_driver_result_is_expected_protocol_error_with_failed_status(
    tmp_path, monkeypatch
):
    m = module()
    data = fixture(m)
    original = m.sibling
    driver = original("dflash_phased_search")

    def sibling(name):
        if name == "dflash_suffix_tokenizer":
            return SimpleNamespace(load=lambda assets: SimpleNamespace(receipt={}))
        if name == "dflash_phased_native_adapter":
            return SimpleNamespace(NativeLifecycle=lambda **kwargs: object())
        if name == "dflash_phased_search":
            return SimpleNamespace(PhasedPlan=driver.PhasedPlan, run_phased=lambda *a, **k: None)
        return original(name)

    monkeypatch.setattr(m, "sibling", sibling)
    with pytest.raises(ValueError, match="did not return a report") as raised:
        m.run(json.dumps(data).encode(), tmp_path / "out")
    status = json.loads((tmp_path / "out/runner-status.json").read_text())
    assert status["status"] == "failed"
    assert status["error_type"] == type(raised.value).__name__
    assert status["error"] == repr(raised.value)
