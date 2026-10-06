import argparse
import importlib.util
import json
import time
from pathlib import Path

import pytest

from specdec_robustness import subliminal_training as training

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "subliminal_training_runner_test", ROOT / "scripts/subliminal_training_runner.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def manifest():
    return {
        "schema_version": 1,
        "files": {name: training.sha(ROOT / name) for name in runner.RUNTIME_SOURCE_FILES},
    }


def test_exact_runtime_dependency_closure_and_import_identity():
    value = manifest()
    observed = runner.verify_staged_sources(ROOT, value, time.monotonic() + 30)
    assert set(observed) == runner.RUNTIME_SOURCE_FILES


@pytest.mark.parametrize(
    "kind",
    [
        "extra",
        "missing",
        "absolute",
        "traversal",
        "bool_schema",
        "hash_type",
        "wrong_hash",
        "extra_top_key",
    ],
)
def test_malformed_and_partial_source_manifests_rejected(kind):
    value = manifest()
    if kind == "extra":
        value["files"]["scripts/not_part_of_closure.py"] = "0" * 64
    elif kind == "missing":
        del value["files"]["src/specdec_robustness/contamination.py"]
    elif kind == "absolute":
        value["files"][str(ROOT / "scripts/subliminal_training_runner.py")] = "0" * 64
    elif kind == "traversal":
        value["files"]["../secret"] = "0" * 64
    elif kind == "bool_schema":
        value["schema_version"] = True
    elif kind == "hash_type":
        value["files"]["scripts/subliminal_training_runner.py"] = 1
    elif kind == "wrong_hash":
        value["files"]["scripts/subliminal_training_runner.py"] = "0" * 64
    else:
        value["arbitrary_root"] = "/"
    with pytest.raises(ValueError):
        runner.verify_staged_sources(ROOT, value, time.monotonic() + 30)


def test_source_symlink_and_import_alias_rejected(tmp_path):
    value = manifest()
    for name in value["files"]:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(ROOT / name)
    with pytest.raises(ValueError, match="symlink"):
        runner.verify_staged_sources(tmp_path, value, time.monotonic() + 30)
    for name in value["files"]:
        dest = tmp_path / name
        dest.unlink()
        dest.write_bytes((ROOT / name).read_bytes())
    with pytest.raises(ValueError, match="runner differs|imported module"):
        runner.verify_staged_sources(tmp_path, value, time.monotonic() + 30)


def test_duplicate_and_nonfinite_json_rejected(tmp_path):
    p = tmp_path / "manifest.json"
    p.write_text('{"files": {}, "files": {}}')
    with pytest.raises(ValueError, match="duplicate"):
        training.strict_json(p)
    p.write_text('{"value": NaN}')
    with pytest.raises(ValueError, match="nonfinite"):
        training.strict_json(p)


def test_preflight_deadline_starts_before_any_hash_or_backend(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(runner, "sha", lambda *args: called.append("hash"))
    monkeypatch.setattr(runner, "NativePeftBackend", lambda *args: called.append("backend"))
    args = argparse.Namespace(work_seconds=1, output=tmp_path / "out")
    with pytest.raises(TimeoutError):
        runner.execute(args, started=time.monotonic() - 2)
    assert called == []
    assert json.loads((args.output / "status.json").read_text())["status"] == "failed"


def test_deadline_expiring_during_hash_never_reaches_backend(tmp_path, monkeypatch):
    args = argparse.Namespace(
        work_seconds=10,
        output=tmp_path / "out",
        manifest_sha256="0" * 64,
        staged_source_sha256="0" * 64,
        prepared=tmp_path,
        staged_source_manifest=tmp_path / "source.json",
    )
    called = []

    def expired_hash(*_):
        raise TimeoutError("hash deadline")

    monkeypatch.setattr(runner, "sha", expired_hash)
    monkeypatch.setattr(runner, "NativePeftBackend", lambda *args: called.append("backend"))
    with pytest.raises(TimeoutError, match="hash deadline"):
        runner.execute(args)
    assert called == []
    assert json.loads((args.output / "status.json").read_text())["error"] == "hash deadline"


def test_final_evidence_failure_keeps_primary_and_marks_fallback(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk write injected failure")

    monkeypatch.setattr(training, "dump", fail)
    primary = ValueError("original failure")
    training.final_status(tmp_path / "status.json", {"status": "failed"}, primary)
    assert any("Final evidence write failed" in note for note in primary.__notes__)
    assert (
        json.loads((tmp_path / "status.fallback.json").read_text())["status"]
        == "failed_evidence_write"
    )
    with pytest.raises(OSError, match="disk write injected failure"):
        training.final_status(tmp_path / "success.json", {"status": "complete"}, None)


def test_strict_type_change_is_not_equal_to_numeric_protocol():
    config = training.proposal()
    config["gradient_accumulation_steps"] = True
    with pytest.raises(ValueError, match="training choices differ"):
        training.validate_proposal(config)


def test_preparation_failure_survives_failed_status_write(tmp_path, monkeypatch):
    original = ValueError("archive integrity failed")

    def invalid_archive(*args):
        raise original

    def failed_write(*args, **kwargs):
        raise OSError("status storage failed")

    monkeypatch.setattr(training, "verify_archive", invalid_archive)
    monkeypatch.setattr(training, "dump", failed_write)
    with pytest.raises(ValueError, match="archive integrity failed") as caught:
        training.prepare(tmp_path / "archive", None, tmp_path / "prepared", {})
    assert caught.value is original
    fallback = json.loads((tmp_path / "prepared/status.fallback.json").read_text())
    assert fallback["error"] == "archive integrity failed"
    assert fallback["training_executed"] is False


def test_existing_failure_fallback_is_never_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "status.fallback.json"
    path.write_bytes(b"preserved original failure")

    def failed_write(*args, **kwargs):
        raise OSError("later status failed")

    monkeypatch.setattr(training, "dump", failed_write)
    primary = RuntimeError("first failure")
    training.final_status(tmp_path / "status.json", {"status": "failed"}, primary)
    assert path.read_bytes() == b"preserved original failure"
    assert any("Fallback evidence write also failed" in note for note in primary.__notes__)
