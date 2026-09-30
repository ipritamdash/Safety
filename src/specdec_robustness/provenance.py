"""Run provenance and structured logging.

Every run records enough to be reproduced by someone else with the same hardware (roadmap
§17): the resolved config, the git commit, platform and key package versions, the RNG seed,
and per-record metrics as newline-delimited JSON. Nothing here imports torch or vLLM, so it
works in CI and on CPU.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

__all__ = ["Provenance", "capture_provenance", "RunLogger"]

_TRACKED_PACKAGES = ("vllm", "torch", "transformers", "numpy", "datasets")


@dataclass(frozen=True, slots=True)
class Provenance:
    """Environment snapshot captured at run start.

    Attributes:
        timestamp_utc: ISO-8601 UTC time the run started.
        git_commit: Current commit SHA, or ``"unknown"`` if not a git checkout.
        git_dirty: Whether the working tree had uncommitted changes.
        python_version: Interpreter version string.
        platform: OS/machine description.
        packages: Installed versions of tracked packages (absent ones are omitted).
    """

    timestamp_utc: str
    git_commit: str
    git_dirty: bool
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


def _git_state(root: Path) -> tuple[str, bool]:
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
        return "unknown", False


class RunLogger:
    """Writes a run's provenance, config, and metric records to a run directory.

    Layout::

        <output_dir>/<name>-<timestamp>/
            provenance.json   # environment snapshot
            config.json       # resolved ExperimentConfig
            records.jsonl     # one JSON object per logged record

    The logger is a context manager; the records file is flushed on each write, so a crashed
    run still leaves partial, valid JSONL (roadmap §11 requires crashes to be recorded, not
    hidden).
    """

    def __init__(self, run_dir: Path) -> None:
        self._run_dir = run_dir
        self._records_path = run_dir / "records.jsonl"
        self._fh: TextIO | None = None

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
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        run_dir = Path(output_dir) / f"{name}-{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "provenance.json").write_text(
            json.dumps(provenance.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        (run_dir / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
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
        if self._fh is None:
            raise RuntimeError("RunLogger is closed")
        self._fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        """Close the records file handle (idempotent)."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
