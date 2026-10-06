"""Run provenance and structured logging.

Records include the resolved config, Git commit, platform, package versions, RNG seed
and per-request measurements as newline-delimited JSON. Actual deployed model and hardware
identity need separate validation. This module imports neither torch nor vLLM.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from threading import Lock
from typing import Any, TextIO

__all__ = ["Provenance", "capture_provenance", "RunLogger", "log_failure"]

_TRACKED_PACKAGES = (
    "sglang",
    "vllm",
    "torch",
    "transformers",
    "numpy",
    "datasets",
    "specdec-robustness",
)


@dataclass(frozen=True, slots=True)
class Provenance:
    """Environment snapshot captured at run start.

    Attributes:
        timestamp_utc: ISO-8601 UTC time the run started.
        git_commit: Current commit SHA, or ``"unknown"`` if not a git checkout.
        git_dirty: Whether the working tree had uncommitted changes, or None if unknown.
        python_version: Interpreter version string.
        platform: OS/machine description.
        packages: Installed versions of tracked packages (absent ones are omitted).
    """

    timestamp_utc: str
    git_commit: str
    git_dirty: bool | None
    python_version: str
    platform: str
    packages: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "python_version": self.python_version,
            "platform": self.platform,
            "packages": self.packages,
        }


def capture_provenance(repo_root: str | Path | None = None) -> Provenance:
    """Capture a :class:`Provenance` snapshot.

    Args:
        repo_root: Directory to read git state from. Defaults to the current directory.

    Returns:
        A populated :class:`Provenance`. Git failures degrade gracefully to ``"unknown"``
        rather than raising, so provenance capture never blocks a run.
    """
    root = Path(repo_root) if repo_root is not None else Path.cwd()
    commit, dirty = _git_state(root)
    packages: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return Provenance(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        git_commit=commit,
        git_dirty=dirty,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        packages=packages,
    )


def _git_state(root: Path) -> tuple[str, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        return commit or "unknown", bool(status)
    except (subprocess.SubprocessError, OSError):
        return "unknown", None


class RunLogger:
    """Writes a run's provenance, config, and metric records to a run directory.

    Layout::

        <output_dir>/<name>-<timestamp>/
            provenance.json   # environment snapshot
            config.json       # resolved ExperimentConfig
            records.jsonl     # one JSON object per logged record

    The logger is a context manager. Each record is serialized completely, then written and
    flushed, so an exception in the caller leaves every completed line intact (roadmap §11
    requires crashes to be recorded, not hidden). A record is not written atomically and is
    not fsynced: a process kill or power loss during a write can leave a truncated final
    line, which the record readers reject rather than silently accept.
    """

    def __init__(self, run_dir: Path) -> None:
        self._run_dir = run_dir
        self._records_path = run_dir / "records.jsonl"
        self._fh: TextIO | None = None
        self._lock = Lock()

    @classmethod
    def create(
        cls,
        output_dir: str | Path,
        name: str,
        *,
        config: dict[str, Any],
        provenance: Provenance,
    ) -> RunLogger:
        """Create a fresh timestamped run directory and write config + provenance.

        Args:
            output_dir: Root under which the run directory is created.
            name: Experiment name (prefixes the directory).
            config: Resolved config dict (from :meth:`ExperimentConfig.to_dict`).
            provenance: Captured environment snapshot.

        Returns:
            An open :class:`RunLogger`.
        """
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("run name must be a safe directory name")
        config_json = json.dumps(config, indent=2, sort_keys=True, allow_nan=False)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        run_dir = Path(output_dir) / f"{name}-{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "provenance.json").write_text(
            json.dumps(provenance.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        (run_dir / "config.json").write_text(config_json, encoding="utf-8")
        logger = cls(run_dir)
        fh = (run_dir / "records.jsonl").open("w", encoding="utf-8")
        logger._fh = fh
        return logger

    @property
    def run_dir(self) -> Path:
        """The directory this run writes to."""
        return self._run_dir

    def log(self, record: dict[str, Any]) -> None:
        """Append one record as a JSON line and flush.

        Args:
            record: JSON-serializable metrics/metadata for one unit of work.

        Raises:
            RuntimeError: If the logger has been closed.
        """
        line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
        with self._lock:
            if self._fh is None:
                raise RuntimeError("RunLogger is closed")
            self._fh.write(line)
            self._fh.flush()

    def close(self) -> None:
        """Close the records file handle (idempotent)."""
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            self.close()
        except Exception as cleanup:
            primary = exc[1] if len(exc) > 1 else None
            if not isinstance(primary, BaseException):
                raise
            _note_secondary_failure(primary, "closing run log", cleanup)


def _note_secondary_failure(primary: BaseException, operation: str, error: Exception) -> None:
    """Retain the original failure while exposing a secondary evidence-write failure."""
    note = f"Secondary failure while {operation}: {error!r}"
    add_note = getattr(primary, "add_note", None)
    if callable(add_note):
        add_note(note)
    else:  # Python 3.10 has no BaseException.add_note.
        primary.__dict__["__notes__"] = [*getattr(primary, "__notes__", []), note]


def log_failure(logger: RunLogger, record: dict[str, Any], primary: BaseException) -> None:
    """Attempt a failure record without replacing the exception already being propagated."""
    try:
        logger.log(record)
    except Exception as error:
        _note_secondary_failure(primary, "recording failure", error)
