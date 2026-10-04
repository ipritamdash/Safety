"""Explicit skips for tests whose inputs exist only in the gitignored ``runs/`` tree.

Several script-level tests check frozen GPU archives, retrieved raw rows or the
pinned tokenizer input manifest. Those files are retrieved evidence, not source,
and are absent from a fresh checkout and from CI. Skipping with the missing path
named keeps the suite's result defined everywhere while leaving the checks fully
active on a machine that holds the artifacts. A skip here is never a pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

JOINT_SUPPORT_HISTORY = "runs/retrieved/20261003-211646-2f9aaad8/evidence/rows"
TASK_PROTOTYPE_INPUTS = "runs/task-prototype-prelaunch/inputs.json"
ORIGINAL_ACCEPTANCE_SOURCES = (
    "runs/online-sampling/reject_sampling_pinned.txt",
    "runs/task-prototype-raw-20261004-023750-f2ce3eec/native-source/"
    "srt/speculative/dflash_worker_v2.py",
)


def require_local_artifact(*relative: str | Path) -> None:
    """Skip the calling test when any named repository-relative artifact is absent."""
    missing = [str(path) for path in relative if not (ROOT / path).exists()]
    if missing:
        pytest.skip(
            "local artifact absent from this checkout (gitignored runs/): " + ", ".join(missing)
        )
