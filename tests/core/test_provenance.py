"""Tests for provenance capture and the crash-safe run logger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specdec_robustness.provenance import (
    Provenance,
    RunLogger,
    capture_provenance,
)


def _provenance() -> Provenance:
    return capture_provenance()


class TestCaptureProvenance:
    def test_has_core_fields(self) -> None:
        prov = capture_provenance()
        assert prov.python_version
        assert prov.platform
        assert isinstance(prov.packages, dict)

    def test_git_state_unknown_outside_repo(self, tmp_path: Path) -> None:
        # A directory that is not a git checkout must degrade to "unknown", not raise.
        prov = capture_provenance(repo_root=tmp_path)
        assert prov.git_commit == "unknown"
        assert prov.git_dirty is None


class TestRunLogger:
    def test_writes_provenance_config_and_records(self, tmp_path: Path) -> None:
        with RunLogger.create(
            tmp_path, "exp", config={"k": "v"}, provenance=_provenance()
        ) as logger:
            logger.log({"cell": 1})
            logger.log({"cell": 2})
            run_dir = logger.run_dir
        files = {p.name for p in run_dir.iterdir()}
        assert files == {"provenance.json", "config.json", "records.jsonl"}
        records = [
            json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()
        ]
        assert records == [{"cell": 1}, {"cell": 2}]
        assert json.loads((run_dir / "config.json").read_text()) == {"k": "v"}

    def test_records_flushed_per_line_before_close(self, tmp_path: Path) -> None:
        # Crash-safety claim (§11): a record is readable on disk immediately, before close().
        logger = RunLogger.create(tmp_path, "exp", config={}, provenance=_provenance())
        logger.log({"cell": 1})
        on_disk = (logger.run_dir / "records.jsonl").read_text().splitlines()
        assert on_disk == ['{"cell": 1}']
        logger.close()

    def test_log_after_close_raises(self, tmp_path: Path) -> None:
        logger = RunLogger.create(tmp_path, "exp", config={}, provenance=_provenance())
        logger.close()
        with pytest.raises(RuntimeError, match="closed"):
            logger.log({"cell": 1})

    def test_close_is_idempotent(self, tmp_path: Path) -> None:
        logger = RunLogger.create(tmp_path, "exp", config={}, provenance=_provenance())
        logger.close()
        logger.close()  # must not raise

    def test_duplicate_run_dir_collides_loudly(self, tmp_path: Path, monkeypatch) -> None:
        # Two runs with the same name in the same second must fail loudly (mkdir exist_ok=False),
        # never silently overwrite an existing run's records.
        import specdec_robustness.provenance as prov_mod

        monkeypatch.setattr(prov_mod.time, "strftime", lambda *a, **k: "FIXEDSTAMP")
        RunLogger.create(tmp_path, "exp", config={}, provenance=_provenance()).close()
        with pytest.raises(FileExistsError):
            RunLogger.create(tmp_path, "exp", config={}, provenance=_provenance())


def test_nonfinite_records_rejected_without_partial_line(tmp_path):
    with RunLogger.create(tmp_path, "finite", config={}, provenance=_provenance()) as logger:
        with pytest.raises(ValueError):
            logger.log({"latency": float("nan")})
        assert (logger.run_dir / "records.jsonl").read_text() == ""


def test_run_name_cannot_escape_output_directory(tmp_path):
    with pytest.raises(ValueError, match="safe directory"):
        RunLogger.create(tmp_path, "../escape", config={}, provenance=_provenance())


@pytest.mark.parametrize("has_primary", [False, True])
def test_log_close_failure_preserves_existing_exception(tmp_path, monkeypatch, has_primary):
    log = RunLogger(tmp_path)
    primary = RuntimeError("original request failure")

    def fail_close():
        raise OSError("disk failure on close")

    monkeypatch.setattr(log, "close", fail_close)
    with pytest.raises(RuntimeError if has_primary else OSError) as caught, log:
        if has_primary:
            raise primary
    if has_primary:
        assert caught.value is primary
        assert "disk failure on close" in " ".join(primary.__notes__)


def test_failure_log_python310_note_fallback(tmp_path, monkeypatch):
    from specdec_robustness.provenance import log_failure

    class LegacyError(Exception):
        add_note = None

    primary = LegacyError("original")
    log = RunLogger(tmp_path)

    def fail_write(record):
        raise OSError("write failed")

    monkeypatch.setattr(log, "log", fail_write)
    log_failure(log, {"status": "failed"}, primary)
    assert "write failed" in " ".join(primary.__notes__)


def test_missing_git_is_unknown_and_serializes_null(tmp_path, monkeypatch):
    import specdec_robustness.provenance as module

    def missing(*args, **kwargs):
        raise FileNotFoundError("git unavailable")

    monkeypatch.setattr(module.subprocess, "run", missing)
    result = capture_provenance(tmp_path)
    assert result.git_commit == "unknown"
    assert result.git_dirty is None
    assert json.loads(json.dumps(result.to_dict()))["git_dirty"] is None


def test_real_clean_and_dirty_repository(tmp_path):
    import subprocess

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    clean = capture_provenance(tmp_path)
    assert clean.git_commit == git("rev-parse", "HEAD")
    assert clean.git_dirty is False
    (tmp_path / "untracked.txt").write_text("pending change")
    dirty = capture_provenance(tmp_path)
    assert dirty.git_commit == clean.git_commit
    assert dirty.git_dirty is True
