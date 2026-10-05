"""Independent-review checks for review defects D7, D8 and D9.

CPU-only, no artifacts, no server. The audit tests feed synthetic ``/server_info`` dicts
using field names taken from pinned SGLang v0.5.21 (``ServerArgs.resolved_dict`` via
``http_server.server_info``). See research/eagle3-independent-review/
provenance-graph-arm-design.md. The strict xfails flip to XPASS (and so fail) once the
defects are repaired; at that point remove the marker.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from specdec_robustness.engines.sglang_engine import (
    COMMON_MODEL_FIELDS,
    COMMON_SERVER_FIELDS,
    compare_server_audits,
)
from specdec_robustness.provenance import _git_state, capture_provenance

# ---------------------------------------------------------------------------
# D8: provenance must not claim a clean tree when git state is unknown
# ---------------------------------------------------------------------------


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        check=True,
        capture_output=True,
    )


def test_tmp_repo_with_untracked_and_modified_files_is_dirty(tmp_path: Path) -> None:
    """Guard: the happy path that already works must keep working."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("one\n")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    commit, dirty = _git_state(tmp_path)
    assert len(commit) == 40 and dirty is False

    (tmp_path / "untracked.txt").write_text("x\n")
    assert _git_state(tmp_path)[1] is True
    (tmp_path / "untracked.txt").unlink()
    (tmp_path / "a.txt").write_text("two\n")
    assert _git_state(tmp_path)[1] is True
    assert capture_provenance(tmp_path).to_dict()["git_dirty"] is True


@pytest.mark.xfail(
    strict=True,
    reason="review defect D8: git binary missing (OSError) records git_dirty=False",
)
def test_missing_git_binary_does_not_claim_clean_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_git(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError(2, "No such file or directory", "git")

    monkeypatch.setattr(subprocess, "run", _no_git)
    record = capture_provenance(tmp_path).to_dict()
    assert record["git_commit"] == "unknown"
    assert record["git_dirty"] is not False


# ---------------------------------------------------------------------------
# D7 / D9: graph mode and scheduler capacity are not compared between arms
# ---------------------------------------------------------------------------


def _info(**overrides: object) -> dict[str, Any]:
    """A server_info dict reporting every compared common field, identically per arm."""
    info: dict[str, Any] = {key: f"same-{key}" for key in COMMON_SERVER_FIELDS}
    info.update(
        # v0.5.21 field names: arg_groups/fields/exec_.py:486-497, schedule.py:27-34,
        # device.py:47, exec_.py:1010.
        cuda_graph_backend_decode="full",
        cuda_graph_backend_prefill="tc_piecewise",
        disable_cuda_graph=False,
        cuda_graph_config={
            "decode": {"backend": "full", "max_bs": 256},
            "prefill": {"backend": "tc_piecewise"},
        },
        max_running_requests=48,
        mem_fraction_static=0.8,
        random_seed=1234,
        enable_deterministic_inference=True,
    )
    info.update(overrides)
    return info


def _audit(info: dict[str, Any]) -> dict[str, Any]:
    """Shape compare_server_audits consumes; mirrors what audit_server_info stores."""
    server = {
        key: value for key, value in info.items()
        if value is None or type(value) in (str, bool, int, float)
    }
    server["default_chat_template_kwargs_sha256"] = "same"
    return {
        "status": "matched",
        "observed_server": server,
        "observed_model": {key: f"same-{key}" for key in COMMON_MODEL_FIELDS},
    }


def _compare(target: dict[str, Any], spec: dict[str, Any]) -> dict[str, object]:
    return compare_server_audits(_audit(target), _audit(spec))


def test_identical_arms_match_control() -> None:
    """Control: the synthetic baseline is fully matched, so xfails below are not vacuous."""
    pair = _compare(_info(), _info())
    assert pair["status"] == "matched"
    assert pair["missing_fields"] == []


def test_common_field_difference_is_rejected_control() -> None:
    """Control: an already-compared field (attention_backend) does mismatch."""
    pair = _compare(_info(), _info(attention_backend="other"))
    assert pair["status"] == "mismatch"


@pytest.mark.xfail(
    strict=True,
    reason="review defect D7: cuda_graph_backend_decode (v0.5.21 name) is not compared",
)
def test_decode_graph_backend_difference_is_rejected() -> None:
    pair = _compare(_info(), _info(cuda_graph_backend_decode="disabled"))
    assert pair["status"] == "mismatch"


@pytest.mark.xfail(
    strict=True,
    reason="review defect D7: resolved cuda_graph_config (nested) is dropped and not compared",
)
def test_resolved_graph_config_difference_is_rejected() -> None:
    disabled = {"decode": {"backend": "disabled"}, "prefill": {"backend": "disabled"}}
    pair = _compare(_info(), _info(cuda_graph_config=disabled))
    assert pair["status"] == "mismatch"


@pytest.mark.xfail(
    strict=True,
    reason="review defect D9: max_running_requests is snapshotted but not compared",
)
def test_max_running_requests_difference_is_rejected() -> None:
    pair = _compare(_info(), _info(max_running_requests=1))
    assert pair["status"] == "mismatch"


@pytest.mark.xfail(
    strict=True,
    reason="review defect D9: mem_fraction_static is snapshotted but not compared",
)
def test_mem_fraction_static_difference_is_rejected() -> None:
    pair = _compare(_info(), _info(mem_fraction_static=0.5))
    assert pair["status"] == "mismatch"


@pytest.mark.xfail(
    strict=True,
    reason="review defect D9: random_seed is neither snapshotted nor compared",
)
def test_random_seed_difference_is_rejected() -> None:
    pair = _compare(_info(), _info(random_seed=999))
    assert pair["status"] == "mismatch"


@pytest.mark.xfail(
    strict=True,
    reason="review defect D9: a graph field reported by one arm only is not marked missing",
)
def test_graph_field_reported_by_one_arm_only_is_not_matched() -> None:
    spec = _info()
    del spec["cuda_graph_backend_decode"]
    pair = _compare(_info(), spec)
    assert pair["status"] != "matched"
