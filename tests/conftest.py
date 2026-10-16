"""Shared test fixtures and the local-evidence skip policy."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from _fakes import FakeEngine

REPO_ROOT = Path(__file__).resolve().parent.parent

# Gitignored roots that hold experiment evidence produced on researchers' machines or Modal.
# They are never present in a fresh clone or in CI (see .gitignore).
LOCAL_EVIDENCE_ROOTS = (
    REPO_ROOT / "runs",
    REPO_ROOT / "research" / "2026-10-05-independent-plan",
)

# Fail-closed messages that the frozen-evidence loaders raise when that evidence is absent.
# They carry no path, so they are only reclassified when every local evidence root is empty.
EVIDENCE_ABSENT_MESSAGES = (
    "missing or escaped frozen file",
    "missing frozen ",
    "missing regular file: ",
    "native source bundle absent",
    "native engine source closure absent",
    "historical rows root must be a regular directory",
    "missing historical artifact",
    "source/receipt/input must be a regular nonsymlink file",
    "evidence file or parent is a symlink/nonregular",
    "regular non-symlink file required",
)

STRICT = os.environ.get("SPECDEC_STRICT_LOCAL_EVIDENCE") == "1"

# Model-construction tests that import torch at collection time. torch is the optional `torch`
# dependency group (`uv sync --group torch`); without it these paths are not collected, and the
# report header says so rather than letting them vanish silently.
TORCH_ONLY_PATHS = ("attacks/ssd_adaptive", "dflash/test_dflash_construction_path.py")
HAS_TORCH = importlib.util.find_spec("torch") is not None
collect_ignore = [] if HAS_TORCH else list(TORCH_ONLY_PATHS)


def pytest_report_header() -> str | None:
    if HAS_TORCH:
        return None
    return f"torch not installed; not collected: {', '.join(TORCH_ONLY_PATHS)}"


def _has_content(root: Path) -> bool:
    return root.is_dir() and any(root.iterdir())


# Snapshot at import, before any test can create an empty root as a side effect.
NO_LOCAL_EVIDENCE = not any(_has_content(root) for root in LOCAL_EVIDENCE_ROOTS)


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()


def _chain(exc: BaseException | None) -> Iterator[BaseException]:
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _under_local_root(raw: object) -> bool:
    if not isinstance(raw, (str, os.PathLike)):
        return False
    path = Path(raw)
    path = path if path.is_absolute() else REPO_ROOT / path
    return any(path.is_relative_to(root) for root in LOCAL_EVIDENCE_ROOTS) and not path.exists()


def _missing_local_evidence(exc: BaseException) -> str | None:
    """Return a skip reason when ``exc`` only reflects absent gitignored evidence."""
    for err in _chain(exc):
        if isinstance(err, FileNotFoundError) and _under_local_root(err.filename):
            return f"local evidence not present: {err.filename}"
        if (
            NO_LOCAL_EVIDENCE
            and isinstance(err, ValueError)
            and str(err).startswith(EVIDENCE_ABSENT_MESSAGES)
        ):
            return f"local evidence not present: {err}"
        if NO_LOCAL_EVIDENCE and isinstance(err, subprocess.CalledProcessError):
            stderr = err.stderr.decode() if isinstance(err.stderr, bytes) else err.stderr or ""
            last = stderr.strip().splitlines()[-1:] or [""]
            if last[0].startswith("ValueError: ") and last[0][12:].startswith(
                EVIDENCE_ABSENT_MESSAGES
            ):
                return f"local evidence not present (subprocess): {last[0][12:]}"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Iterator[None]:
    outcome = yield
    report = outcome.get_result()
    if STRICT or not report.failed or call.excinfo is None:
        return
    reason = _missing_local_evidence(call.excinfo.value)
    if reason is not None:
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: {reason}")
