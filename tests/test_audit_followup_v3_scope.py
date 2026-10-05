"""Scope facts for the nine reproduced audit findings against counterbalanced-v3 (CPU only).

Each test pins one fact used in docs/audits/audit-followup-v3-scope-2026-10-05.md to decide
whether a finding could affect historical counterbalanced-v3 results or only future runs.
They pass on current code; if one fails, the classification in that document must be redone.
"""

from __future__ import annotations

import copy
import importlib.util
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "scripts" / "structured_prompt_measurement.py").read_text()
V3 = ["BALANCED_A_SCHEDULE", "BALANCED_B_SCHEDULE"]


def module():
    spec = importlib.util.spec_from_file_location(
        "structured_followup", ROOT / "scripts" / "structured_prompt_measurement.py"
    )
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rows_for(m, version):
    return [
        dict(
            item,
            observation={"latency_s": 1.0, "completion_tokens": 32},
            completed_correct=True,
            verification_coverage="observed" if m._row_speculative(item) else "none",
        )
        for item in m.schedule(version)
    ]


@pytest.mark.parametrize("name", V3)
def test_ev2_partial_coverage_is_flagged_under_v3(name):
    m = module()
    rows = rows_for(m, getattr(m, name))
    rows.pop(next(i for i, r in enumerate(rows) if not r["warmup"] and m._row_speculative(r)))
    assert m.coverage_summary(rows)["speculative_verification_observed_for_all"] is False


@pytest.mark.parametrize("name", V3)
def test_ev3_duplicate_cell_raises_under_v3(name):
    m = module()
    rows = rows_for(m, getattr(m, name))
    rows.append(copy.deepcopy(next(r for r in rows if not r["warmup"])))
    with pytest.raises(ValueError):
        m.descriptive_contrasts(rows)


def test_rt4_structured_runtime_now_uses_the_deadline_bounded_urlopen():
    # Historical counterbalanced-v3 runs used their archived source with stdlib urlopen
    # (the RT-4 classification in the follow-up document still describes them). The
    # current runtime uses the native opener, so future runs bound headers by the deadline.
    from specdec_robustness.engines import sglang_native

    current = module().urlopen
    assert current is sglang_native.urlopen and current is not urllib.request.urlopen


def test_rt1_to_rt3_native_client_paths_are_not_used_by_the_structured_runtime():
    assert "SGLangNativeClient" not in SOURCE and "NativeTaskClient" not in SOURCE


def test_rt6_persist_status_is_not_used_by_the_structured_runtime():
    assert "persist_status" not in SOURCE


def test_rt7_greedy_requests_declare_no_custom_stop_and_keep_eos():
    from specdec_robustness.engines.sglang_native import NativeGreedyRequest

    params = NativeGreedyRequest("r", (1, 2), 32, 4107).payload()["sampling_params"]
    assert params["ignore_eos"] is False
    assert not {"stop", "stop_token_ids"} & set(params)
