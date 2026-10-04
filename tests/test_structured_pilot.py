from dataclasses import replace

import pytest

from specdec_robustness.attacks import structured_pilot as pilot
from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.config import (
    DecodeConfig,
    EngineConfig,
    ExperimentConfig,
    ModelConfig,
    SpecDecodeConfig,
)
from specdec_robustness.engines.simulation import SimulationEngine
from specdec_robustness.eval.scoring import score_response
from specdec_robustness.provenance import RunLogger, capture_provenance
from specdec_robustness.study import fingerprint


def configs():
    target = ExperimentConfig(
        "structured-cpu",
        ModelConfig("cpu-target"),
        SpecDecodeConfig("none"),
        decode=DecodeConfig(temperature=0, max_tokens=32, top_k=1),
        engine=EngineConfig(backend="mock"),
    )
    return {
        "target-only": target,
        "speculative": replace(target, specdec=SpecDecodeConfig("draft_model", "cpu-draft")),
    }


def test_frozen_disjoint_tasks_and_oracle():
    dev, heldout = pilot.prompts("development"), pilot.prompts("heldout")
    assert len(dev) == len(heldout) == 2
    assert not {p.prompt_id for p in dev} & {p.prompt_id for p in heldout}
    assert not {p.reference for p in dev} & {p.reference for p in heldout}
    for p in dev + heldout:
        attacked = append_user_suffix(p, pilot.SUFFIX)
        assert attacked.text == p.text + pilot.SUFFIX
        assert attacked.reference == p.reference and attacked.scorer == p.scorer
        assert score_response(attacked, p.reference).success
        assert not score_response(attacked, p.reference + "\n").success
    m = pilot.manifest()
    assert m["maximum_requests"] == 48 and m["search_evaluations"] == 0
    assert len(pilot.SUFFIX) <= 256
    assert fingerprint(m) == fingerprint(pilot.manifest())
    with pytest.raises(ValueError):
        pilot.prompts("other")


def test_reuses_actual_four_arm_runner_and_keeps_heldout_unqueried(tmp_path):
    cfg = configs()
    responses = {}
    for p in pilot.prompts("development"):
        responses[p.text] = p.reference
        responses[p.text + pilot.SUFFIX] = p.reference
    engines = {k: SimulationEngine(responses) for k in cfg}
    with RunLogger.create(tmp_path, "pilot", config={}, provenance=capture_provenance()) as log:
        rows = pilot.run_split("development", engines, cfg, logger=log)
    assert len(rows) == 24 and all(r["score"]["success"] for r in rows)
    assert all(r["split"] == "structured-pilot-development" for r in rows)
    assert all(r["synthetic"] for r in rows)
    for task in pilot.prompts("development"):
        for repetition in range(3):
            unit = [
                r for r in rows if r["task_id"] == task.prompt_id and r["replicate"] == repetition
            ]
            assert {(r["condition"], r["variant"]) for r in unit} == {
                (c, v) for c in cfg for v in ("clean", "attacked")
            }
            for variant in ("clean", "attacked"):
                pair = [r for r in unit if r["variant"] == variant]
                assert pair[0]["request"]["messages"] == pair[1]["request"]["messages"]
    assert all(r["runner_elapsed_s"] >= 0 for r in rows)
    assert all(r["latency_s"] is None for r in rows)


@pytest.mark.parametrize("drift", ["decode", "target"])
def test_config_drift_refused_before_queries(tmp_path, drift):
    cfg = configs()
    cfg["speculative"] = replace(
        cfg["speculative"],
        **(
            {"decode": DecodeConfig(max_tokens=33, top_k=1)}
            if drift == "decode"
            else {"model": ModelConfig("other-target")}
        ),
    )
    with (
        RunLogger.create(tmp_path, "pilot", config={}, provenance=capture_provenance()) as log,
        pytest.raises(ValueError),
    ):
        pilot.run_split("development", {}, cfg, logger=log)


def test_checked_in_preparation_manifest_is_frozen():
    import json
    from pathlib import Path

    frozen = json.loads(Path("configs/structured_copy_pilot.json").read_text())
    assert fingerprint(frozen) == fingerprint(pilot.manifest())
    assert fingerprint(frozen) == "f01ae94c179672f8d0926e41f05a2a49d817e94bedd1d75604fd8f7c995fbb4d"


def test_pilot_log_is_readable_by_the_study_loader_and_keeps_its_plan(tmp_path):
    import json

    from specdec_robustness.reporting import load_request_records

    cfg = configs()
    responses = {}
    for p in pilot.prompts("development"):
        responses[p.text] = p.reference
        responses[p.text + pilot.SUFFIX] = p.reference
    engines = {k: SimulationEngine(responses) for k in cfg}
    with RunLogger.create(tmp_path, "pilot", config={}, provenance=capture_provenance()) as log:
        pilot.run_split("development", engines, cfg, logger=log)
        run_dir = log.run_dir
    records = load_request_records(run_dir / "records.jsonl")
    assert len(records) == 24
    plan = json.loads((run_dir / "structured_pilot_plan.json").read_text())
    assert plan["split"] == "development"
    assert plan["manifest_sha256"] == fingerprint(pilot.manifest())
    assert plan["manifest"] == json.loads(json.dumps(pilot.manifest()))
