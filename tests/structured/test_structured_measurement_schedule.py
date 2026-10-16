"""Versioned measurement schedules: matched warmups and their exclusion, CPU only."""

import json

import pytest
from test_modal_structured_prompt_measurement import launcher, prepared
from test_structured_prompt_measurement import module, run_fixture

LEGACY_FINGERPRINT = "9de17e5d3725d6f2c64f21234ed35f409e1111bc83a85a64c941395994d948eb"


def measured(rows):
    return [r for r in rows if not r["warmup"]]


def test_legacy_schedule_is_preserved_exactly_and_remains_the_default():
    m = module()
    assert m.fingerprint(m.schedule()) == LEGACY_FINGERPRINT
    assert m.schedule() == m.schedule(m.LEGACY_SCHEDULE)
    with pytest.raises(ValueError, match="unknown measurement schedule version"):
        m.schedule("v3")


def test_matched_schedule_warms_both_variants_before_measuring_in_every_process():
    m = module()
    rows = m.schedule(m.MATCHED_WARMUP_SCHEDULE)
    assert len(rows) == 30 and len({r["id"] for r in rows}) == 30
    for phase in m.PHASES:
        process = [r for r in rows if r["phase"] == phase]
        warm = [r for r in process if r["warmup"]]
        assert sorted(r["variant"] for r in warm) == ["attacked", "clean"]
        last_warmup = max(i for i, r in enumerate(process) if r["warmup"])
        first_measured = min(i for i, r in enumerate(process) if not r["warmup"])
        assert last_warmup < first_measured
        assert all(r["repetition"] is None for r in warm)


def test_matched_schedule_keeps_all_24_measured_requests_and_their_order():
    m = module()
    legacy = measured(m.schedule())
    matched = measured(m.schedule(m.MATCHED_WARMUP_SCHEDULE))
    assert len(matched) == 24 and matched == legacy


def test_legacy_schedule_still_shows_the_unmatched_warmups_it_preserves():
    m = module()
    rows = m.schedule()
    for phase, warmed in (
        ("target_before", ["clean"]),
        ("speculative", ["clean", "attacked"]),
        ("target_after", ["attacked"]),
    ):
        assert [r["variant"] for r in rows if r["phase"] == phase and r["warmup"]] == warmed


def frozen_for(m, frozen, version):
    if version == m.LEGACY_SCHEDULE:
        return frozen
    return dict(
        frozen,
        schedule_version=version,
        schedule_amendment=m.SCHEDULE_AMENDMENT,
        schedule=m.schedule(version),
    )


def test_version_declaration_is_checked_before_any_output(monkeypatch, tmp_path):
    m, frozen, _ = run_fixture(monkeypatch, tmp_path)
    matched = frozen_for(m, frozen, m.MATCHED_WARMUP_SCHEDULE)
    for bad, message in (
        (dict(matched, schedule=m.schedule()), "frozen measurement panel differs"),
        (
            dict(frozen, schedule=m.schedule(m.MATCHED_WARMUP_SCHEDULE)),
            "frozen measurement panel differs",
        ),
        (dict(matched, schedule_amendment={}), "requires its recorded amendment"),
        (dict(frozen, schedule_version=m.LEGACY_SCHEDULE), "identified by omitting"),
        (dict(frozen, schedule_version="v3"), "unknown measurement schedule version"),
    ):
        with pytest.raises(ValueError, match=message):
            m.run(bad, tmp_path / "never")
        assert not (tmp_path / "never").exists()


@pytest.mark.parametrize("version", ["legacy-v1", "matched-warmup-v2"])
def test_warmups_are_excluded_from_measured_statistics(monkeypatch, tmp_path, version):
    m, frozen, order = run_fixture(monkeypatch, tmp_path)
    frozen = frozen_for(m, frozen, version)
    latency = {}

    def capture(request, **kw):
        warm = request.request_id.startswith("warmup.")
        # Warmups are slow and lack counters; neither may reach measured summaries.
        seconds = 1000.0 if warm else 1.0 + 0.01 * len(latency)
        latency[request.request_id] = seconds
        i = kw["prompt_index"]
        return dict(
            observation=dict(
                output_ids=[i],
                text=m.pilot.prompts("development")[i].reference,
                latency_s=seconds,
                completion_tokens=5,
            ),
            completed_correct=not warm,
            verification_coverage=(
                "unobserved_beyond_prefill"
                if warm
                else "observed"
                if kw["speculative"]
                else "target_only_no_counters"
            ),
        )

    monkeypatch.setattr(m, "capture", capture)
    result = m.run(frozen, tmp_path / "output")
    planned = m.schedule(version)
    assert result["schedule_version"] == version
    assert result["measured_requests"] == 24
    assert result["warmup_requests"] == sum(r["warmup"] for r in planned)
    assert result["completed_correct"] == 24
    coverage = result["speculative_coverage"]
    assert coverage["speculative_measured"] == 12
    assert coverage["speculative_verification_observed_for_all"] is True
    by_id = {r["id"]: r for r in planned}
    for contrast in result["descriptive_contrasts"]:
        assert all(cell["elapsed_s"] < 2 for cell in contrast["cells"])
        cells = {
            (c["phase"] == "speculative", c["variant"]): c["elapsed_s"] for c in contrast["cells"]
        }
        expected = (cells[True, "attacked"] - cells[False, "attacked"]) - (
            cells[True, "clean"] - cells[False, "clean"]
        )
        assert contrast["latency_interaction_seconds"] == pytest.approx(expected)
    measured_ids = {r["id"] for r in planned if not r["warmup"]}
    assert {i for i in latency if latency[i] < 2} == measured_ids
    assert all(by_id[i]["warmup"] for i in latency if latency[i] == 1000.0)
    status = json.loads((tmp_path / "output/status.json").read_text())
    assert set(status["attempts"]) == set(by_id)
    assert set(status["attempts"].values()) == {"observed"}
    assert sum(x == "capture" for x in order) == 0


def test_amendment_records_the_remaining_confounders():
    m = module()
    text = m.SCHEDULE_AMENDMENT["remaining_confounders"]
    assert "prompt-dependent overhead" in text.lower() and "phase/order" in text
    assert m.SCHEDULE_AMENDMENT["executed_before_amendment"] is False


@pytest.mark.parametrize("version,warmups", [(None, 4), ("matched-warmup-v2", 6)])
def test_launcher_declares_the_warmup_count_of_the_prepared_version(tmp_path, version, warmups):
    m = launcher()
    r = m.runtime_module()
    document = prepared(m)
    if version is not None:
        document.update(
            schedule_version=version,
            schedule_amendment=r.SCHEDULE_AMENDMENT,
            schedule=r.schedule(version),
        )
    path = tmp_path / "prepared.json"
    path.write_text(json.dumps(document))
    checked = m.preflight(str(path))
    assert checked["resources"]["warmup_requests"] == warmups
    assert checked["resources"]["measured_requests"] == 24
    assert checked["resources"]["work_seconds"] == 750
    assert checked["resources"]["platform_seconds"] == 900
    assert len(checked["panel"]) == 24 + warmups


def test_launcher_rejects_a_mismatched_version_declaration(tmp_path):
    m = launcher()
    r = m.runtime_module()
    document = dict(
        prepared(m),
        schedule_version=r.MATCHED_WARMUP_SCHEDULE,
        schedule_amendment=r.SCHEDULE_AMENDMENT,
    )
    path = tmp_path / "prepared.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="frozen development preparation differs"):
        m.preflight(str(path))


@pytest.mark.parametrize("version", [None, "matched-warmup-v2"])
def test_in_container_submission_validation_uses_the_declared_version(tmp_path, version):
    m = launcher()
    r = m.runtime_module()
    document = prepared(m)
    if version is not None:
        document.update(
            schedule_version=version,
            schedule_amendment=r.SCHEDULE_AMENDMENT,
            schedule=r.schedule(version),
        )
    path = tmp_path / "prepared.json"
    path.write_text(json.dumps(document))
    checked = m.preflight(str(path))
    inputs = path.read_bytes()
    m.ROOT = m.LOCAL_ROOT
    source = dict(
        run_id="20261004-120000-0123456789ab",
        monitoring_required=True,
        **{
            k: checked[k]
            for k in ("plan", "panel", "files", "staged_files", "inputs_sha256", "resources")
        },
    )
    m.validate_submission(source, inputs)
    other = 6 if version is None else 4
    with pytest.raises(ValueError, match="resource identity differs"):
        m.validate_submission(dict(source, resources=m.resource_plan(other)), inputs)
