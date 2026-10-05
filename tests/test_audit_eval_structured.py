"""Evaluation audit 2026-10-05: structured measurement schedules, contrasts and timing.

See docs/audits/evaluation-audit-2026-10-05.md. Strict xfail tests record a reproduced
DEFECT and state the correct behaviour. ``test_risk_*`` tests pin consistent behaviour
that may bias conclusions (owner decision). Others are verified-correct checks. CPU only.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

from specdec_robustness.metrics.timing import TimedRequest, paired_wall_difference

ROOT = Path(__file__).resolve().parents[1]


def module():
    spec = importlib.util.spec_from_file_location(
        "structured_measurement_audit", ROOT / "scripts" / "structured_prompt_measurement.py"
    )
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


COSTS = {
    (False, "clean"): 1.0,
    (True, "clean"): 2.0,
    (False, "attacked"): 4.0,
    (True, "attacked"): 8.0,
}


def rows_for(m, version):
    rows = []
    for item in m.schedule(version):
        spec = m._row_speculative(item)
        rows.append(
            dict(
                item,
                observation={
                    "latency_s": 999.0 if item["warmup"] else COSTS[spec, item["variant"]],
                    "completion_tokens": 32,
                },
                completed_correct=True,
                verification_coverage=(
                    "observed" if spec else "target_only_no_counters"
                ),
            )
        )
    return rows


def process_of(row):
    return row.get("process_id", row["phase"])


# --------------------------------------------------------------------------- verified


@pytest.mark.parametrize("version_name", ["LEGACY_SCHEDULE", "MATCHED_WARMUP_SCHEDULE",
                                          "BALANCED_A_SCHEDULE", "BALANCED_B_SCHEDULE"])
def test_contrast_sign_excludes_warmups_and_uses_only_complete_units(version_name):
    m = module()
    version = getattr(m, version_name)
    rows = rows_for(m, version)
    contrasts = m.descriptive_contrasts(rows)
    assert len(contrasts) == 6
    # (SA - TA) - (SC - TC) = (8 - 4) - (2 - 1) = 3; any warmup leak would show 999.
    assert all(c["latency_interaction_seconds"] == 3.0 for c in contrasts)
    measured = [r for r in rows if not r["warmup"]]
    with pytest.raises(ValueError, match="incomplete"):
        m.descriptive_contrasts([r for r in rows if r is not measured[0]])


@pytest.mark.parametrize("version_name", ["MATCHED_WARMUP_SCHEDULE", "BALANCED_A_SCHEDULE",
                                          "BALANCED_B_SCHEDULE"])
def test_every_process_warms_both_variants_before_any_measured_cell(version_name):
    m = module()
    rows = m.schedule(getattr(m, version_name))
    for process in {process_of(r) for r in rows}:
        cells = [r for r in rows if process_of(r) == process]
        warm = [i for i, r in enumerate(cells) if r["warmup"]]
        assert sorted(cells[i]["variant"] for i in warm) == ["attacked", "clean"]
        assert max(warm) < min(i for i, r in enumerate(cells) if not r["warmup"])


def test_both_arms_share_server_flags_except_the_speculative_block():
    m = module()
    old, _ = m.helpers()
    target = old.base.server_command(speculative=False)
    spec = old.base.server_command(speculative=True)
    assert spec[: len(target)] == target
    extra = spec[len(target):]
    flags = [x for x in extra if x.startswith("--")]
    assert all(flag.startswith("--speculative-") for flag in flags)


# ---------------------------------------------------------------------------- defects


@pytest.mark.xfail(
    strict=True,
    reason="AUDIT-EV-2: non-counterbalanced coverage_summary reports complete coverage "
    "for a partial speculative inventory",
)
@pytest.mark.parametrize("version_name", ["LEGACY_SCHEDULE", "MATCHED_WARMUP_SCHEDULE"])
def test_partial_speculative_inventory_is_not_complete_coverage(version_name):
    m = module()
    rows = rows_for(m, getattr(m, version_name))
    first_spec = next(
        i for i, r in enumerate(rows) if not r["warmup"] and m._row_speculative(r)
    )
    rows.pop(first_spec)
    summary = m.coverage_summary(rows)
    assert summary["speculative_measured"] == 11
    assert summary["speculative_verification_observed_for_all"] is False


@pytest.mark.xfail(
    strict=True,
    reason="AUDIT-EV-3: non-counterbalanced descriptive_contrasts silently keeps one of "
    "two duplicate measured cells",
)
@pytest.mark.parametrize("version_name", ["LEGACY_SCHEDULE", "MATCHED_WARMUP_SCHEDULE"])
def test_duplicate_measured_cell_is_rejected(version_name):
    m = module()
    rows = rows_for(m, getattr(m, version_name))
    target = next(i for i, r in enumerate(rows) if not r["warmup"] and not m._row_speculative(r))
    duplicate = copy.deepcopy(rows[target])
    duplicate["observation"]["latency_s"] = 100.0
    rows.append(duplicate)
    with pytest.raises(ValueError):
        m.descriptive_contrasts(rows)


# -------------------------------------------------------------------- methodology risks


def _prior_uses(m, version):
    """Prior same-(prompt, variant) requests in the same process, per measured cell."""
    seen: dict[tuple[str, int, str], int] = {}
    prior: dict[tuple[int, int, bool, str], int] = {}
    for r in m.schedule(version):
        key = (process_of(r), r["prompt_index"], r["variant"])
        if not r["warmup"]:
            prior[r["prompt_index"], r["repetition"], m._row_speculative(r), r["variant"]] = (
                seen.get(key, 0)
            )
        seen[key] = seen.get(key, 0) + 1
    return prior


@pytest.mark.parametrize(
    ("version_name", "first_use_condition"),
    [
        ("MATCHED_WARMUP_SCHEDULE", False),
        ("BALANCED_A_SCHEDULE", False),
        ("BALANCED_B_SCHEDULE", True),
    ],
)
def test_risk_unwarmed_prompt_first_use_is_unmatched_at_repetition_one(
    version_name, first_use_condition
):
    """Warmups use prompt_index 0 only. For prompt 1, repetition 1, one condition serves
    both variants for the first time in its process while the other has served them
    before. The interaction cancels this only if first-use cost is equal for clean and
    attacked inputs (AUDIT-EV-R6). All other units are matched on first use.
    """
    m = module()
    prior = _prior_uses(m, getattr(m, version_name))
    unmatched = sorted(
        {
            (index, rep)
            for (index, rep, _, variant) in prior
            if (prior[index, rep, False, variant] == 0) != (prior[index, rep, True, variant] == 0)
        }
    )
    assert unmatched == [(1, 1)]
    for variant in ("clean", "attacked"):
        assert prior[1, 1, first_use_condition, variant] == 0
        assert prior[1, 1, not first_use_condition, variant] == 1


def test_risk_two_run_pairs_give_range_interval_without_a_small_cluster_warning():
    """paired_wall_difference reports a 'run_pair_cluster_bootstrap' interval from two
    run pairs; its endpoints are the two run-pair means (AUDIT-EV-R4)."""
    requests = []
    for pair, delta in (("p1", 1.0), ("p2", 3.0)):
        for condition, offset in (("target", 0.0), ("spec", delta)):
            for order, prompt in enumerate(("warm", "a", "b")):
                requests.append(
                    TimedRequest(
                        condition=condition,
                        prompt_id=prompt,
                        run_pair=pair,
                        process_id=f"{pair}.{condition}",
                        order=order,
                        client_wall_s=1.0 + offset,
                        completion_tokens=8,
                        recording_mode="none",
                    )
                )
    result = paired_wall_difference(
        requests, candidate="spec", reference="target", warmup_requests=1, n_resamples=4000
    )
    assert result.interval_status == "run_pair_cluster_bootstrap"
    assert result.interval is not None
    assert (result.interval.low, result.interval.high) == (1.0, 3.0)
