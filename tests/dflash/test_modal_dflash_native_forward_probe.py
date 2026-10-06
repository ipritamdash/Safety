from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "native_forward_launcher", ROOT / "scripts/modal_dflash_native_forward_probe.py"
)
assert spec is not None and spec.loader is not None
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_cpu_preflight_retains_six_cases_and_explicit_blockers():
    report = launcher.preflight()
    assert len(report["cases"]) == 6
    assert report["cases"][-1]["perturbation"]["proposal_slot"] == 7
    assert report["launch_ready"] is False
    assert report["resources"]["work_seconds"] == 750
    assert report["resources"]["platform_seconds"] == 900
    assert report["resources"]["history_read_only"] is True
    assert len(report["blockers"]) == 5


def test_forged_ready_report_cannot_allocate():
    report = launcher.preflight()
    report["launch_ready"] = True
    with pytest.raises(RuntimeError, match="blocked"):
        launcher.require_launch_ready(report)


def test_mutated_panel_rejected(tmp_path):
    path = tmp_path / launcher.PANEL
    path.parent.mkdir(parents=True)
    path.write_text((ROOT / launcher.PANEL).read_text().replace('"prefix-8"', '"prefix-9"', 1))
    with pytest.raises(ValueError, match="identity"):
        launcher.preflight(tmp_path)


def test_numeric_mismatch_continues_all_six(monkeypatch, tmp_path):
    import sys
    import time
    import types

    seen = []

    def attempt(case, native, eager, **kwargs):
        assert kwargs["payload_receipts"] == {"external": "unchanged"}
        seen.append(case["id"])
        return {"case": case, "exact_forward_equal": False}

    monkeypatch.setitem(
        sys.modules,
        "dflash_native_forward_evidence",
        types.SimpleNamespace(
            comparison_attempt=attempt, preserve=lambda primary, action: action()
        ),
    )
    result = launcher.collect_comparisons(
        lambda *a: {},
        lambda *a: {},
        output=tmp_path / "out",
        payload_receipts={"external": "unchanged"},
        deadline=time.monotonic() + 10,
    )
    assert len(seen) == 6
    assert result["exact_forward_equal"] is False
    assert result["native_parity_ready"] is False


def test_protocol_failure_retains_partial_scope(monkeypatch, tmp_path):
    import json
    import sys
    import time
    import types

    primary = RuntimeError("native actor failed")
    calls = []

    def attempt(case, *args, **kwargs):
        calls.append(case["id"])
        if len(calls) == 2:
            raise primary
        return {"case": case, "exact_forward_equal": True}

    monkeypatch.setitem(
        sys.modules,
        "dflash_native_forward_evidence",
        types.SimpleNamespace(
            comparison_attempt=attempt, preserve=lambda primary, action: action()
        ),
    )
    with pytest.raises(RuntimeError) as captured:
        launcher.collect_comparisons(
            lambda *a: {},
            lambda *a: {},
            output=tmp_path / "out",
            payload_receipts={},
            deadline=time.monotonic() + 10,
        )
    assert captured.value is primary
    failure = json.loads((tmp_path / "out/failure.json").read_text())
    assert failure["completed_case_ids"] == ["prefix-8"]
    assert failure["active_case"] == "prefix-15"
