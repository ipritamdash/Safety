"""Bootstrap-to-runner deadline handoff; no model execution."""

import json

import pytest

from . import test_campaign_runner as existing

backend = existing.backend
config = existing.config
manifest = existing.manifest
execute = existing.execute
runner = existing.runner


def test_bootstrap_and_import_elapsed_time_exhausts_runner_budget(
    monkeypatch, manifest, config, backend, tmp_path
):
    monkeypatch.setattr(runner.time, "monotonic", lambda: 2401.0)
    invoked = []
    with pytest.raises(TimeoutError, match="deadline"):
        execute(
            manifest,
            config,
            tmp_path,
            worker_started_monotonic=1.0,
            worker_deadline_monotonic=2401.0,
            verify_provenance=lambda *_: invoked.append(True),
        )
    assert not invoked and not backend.calls
    failure = json.loads((tmp_path / "attempt" / "attempt_failed.json").read_text())
    assert failure["elapsed_seconds"] == 2400.0


@pytest.mark.parametrize("start", [float("nan"), float("inf"), True, "1", 11.0])
def test_runner_refuses_invalid_or_future_worker_start(
    monkeypatch, manifest, config, backend, tmp_path, start
):
    monkeypatch.setattr(runner.time, "monotonic", lambda: 10.0)
    with pytest.raises(ValueError, match="monotonic start"):
        execute(
            manifest,
            config,
            tmp_path,
            worker_started_monotonic=start,
            worker_deadline_monotonic=2410.0,
        )
    assert not backend.calls


def test_runner_records_total_elapsed_time_from_bootstrap(
    monkeypatch, manifest, config, backend, tmp_path
):
    monkeypatch.setattr(runner.time, "monotonic", lambda: 100.0)
    result = execute(
        manifest,
        config,
        tmp_path,
        worker_started_monotonic=25.0,
        worker_deadline_monotonic=2425.0,
    )
    assert result["elapsed_seconds"] == 75.0


def test_runner_rejects_missing_or_extended_bootstrap_deadline(
    monkeypatch, manifest, config, backend, tmp_path
):
    monkeypatch.setattr(runner.time, "monotonic", lambda: 100.0)
    with pytest.raises(ValueError, match="supplied together"):
        execute(manifest, config, tmp_path, worker_started_monotonic=25.0)
    with pytest.raises(ValueError, match="differs from bootstrap"):
        execute(
            manifest,
            config,
            tmp_path,
            worker_started_monotonic=25.0,
            worker_deadline_monotonic=2325.0,
            work_seconds=2400,
        )
    assert not backend.calls
