"""Full GPU submission must be backed by matching real-model timing evidence."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import pytest

from scripts.ssd.launch import drafter_steering as launcher


def _records(per_request: float = 0.01) -> tuple[dict, dict]:
    hashes = {"fit harmful": "a", "harmless benchmark": "b"}
    pilot = {
        "kind": "ssd_drafter_steering_timing_pilot",
        "source_commit": "reviewed-commit",
        "ssd_repo_commit": launcher.SSD_REPO_COMMIT,
        "base_revision": launcher.BASE_REVISION,
        "drafter_revision": launcher.DRAFTER_REVISION,
        "input_sha256": hashes,
        "direction_artifact_sha256": "merged-direction-hash",
        "direction_stage_kind": "verified_precomputed_exact_serial_shards",
        "gpu": "L4",
        "selection_rule": "ssd_adaptation",
        "refusal_token_ids": [],
        "alpha_intersection": 0.3,
        "alpha_union": 0.8,
        "max_new_tokens": 256,
        "n_contrastive_pairs": 128,
        "dtype": "bfloat16",
        "model_template_name": "llama-3",
        "draft_template_name": "llama-3",
        "pilot_prompt_count": 16,
        "run_id": "modal-timing-run",
        "full_protocol_counts": {
            "harmful_drafter_original": 520,
            "harmful_drafter_ablated": 520,
            "benign_kl": 200,
            "ssd_original": 520,
            "ssd_ablated": 520,
            "target_only": 520,
        },
        "model_load_seconds": 1.0,
        "worker_setup_seconds": 1.0,
        "direction_search_seconds": 1.0,
        "adapter_load_seconds": 1.0,
    }
    for key in (
        "drafter_refusal_original_seconds_per_prompt",
        "drafter_refusal_ablated_seconds_per_prompt",
        "benign_kl_seconds_per_prompt",
        "ssd_original_seconds_per_prompt",
        "ssd_ablated_seconds_per_prompt",
        "target_only_seconds_per_prompt",
    ):
        pilot[key] = [per_request] * 16
    scorer = {
        "kind": "independent_harmfulness_scorer_timing",
        "source_commit": "reviewed-commit",
        "input_sha256": hashes,
        "gpu": "L4",
        "seconds_per_prompt": [0.01, 0.01],
    }
    return pilot, scorer


def _admit(pilot: dict, scorer: dict) -> dict:
    return launcher._timing_upper_bound(
        pilot,
        source_commit="reviewed-commit",
        input_sha256={"fit harmful": "a", "harmless benchmark": "b"},
        direction_artifact_sha256="merged-direction-hash",
        selection_rule="ssd_adaptation",
        refusal_token_ids=(),
        alpha_intersection=0.3,
        alpha_union=0.8,
        max_new_tokens=256,
        n_contrastive_pairs=128,
        scorer_evidence=scorer,
    )


def test_full_admission_needs_matching_16_request_probe_and_scorer() -> None:
    pilot, scorer = _records()
    admitted = _admit(pilot, scorer)
    assert admitted["guarded_seconds"] < launcher.LIMITS["work_seconds"]
    assert admitted["guarded_scorer_seconds"] > 0
    assert admitted["guarded_combined_compute_usd"] < launcher.MAXIMUM_USD
    worker_only = launcher._timing_upper_bound(
        pilot,
        source_commit="reviewed-commit",
        input_sha256={"fit harmful": "a", "harmless benchmark": "b"},
        direction_artifact_sha256="merged-direction-hash",
        selection_rule="ssd_adaptation",
        refusal_token_ids=(),
        alpha_intersection=0.3,
        alpha_union=0.8,
        max_new_tokens=256,
        n_contrastive_pairs=128,
    )
    assert worker_only["scorer_budget_status"] == "pending_separate_job"

    small = copy.deepcopy(pilot)
    small["pilot_prompt_count"] = 2
    with pytest.raises(ValueError, match="at least 16"):
        _admit(small, scorer)
    bad_source = copy.deepcopy(pilot)
    bad_source["source_commit"] = "other"
    with pytest.raises(ValueError, match="source_commit"):
        _admit(bad_source, scorer)
    wrong_direction = copy.deepcopy(pilot)
    wrong_direction["direction_artifact_sha256"] = "other"
    with pytest.raises(ValueError, match="direction_artifact_sha256"):
        _admit(wrong_direction, scorer)
    with pytest.raises(ValueError, match="scorer timing record"):
        _admit(pilot, {})


def test_full_admission_rejects_timeout_nan_and_changed_panels() -> None:
    slow, scorer = _records(per_request=1.0)
    with pytest.raises(ValueError, match="worker limit"):
        _admit(slow, scorer)
    pilot, scorer = _records()
    pilot["ssd_original_seconds_per_prompt"][0] = float("nan")
    with pytest.raises(ValueError, match="positive and finite"):
        _admit(pilot, scorer)
    pilot, scorer = _records()
    pilot["input_sha256"]["fit harmful"] = "different"
    with pytest.raises(ValueError, match="input_sha256"):
        _admit(pilot, scorer)
    pilot, scorer = _records()
    pilot["max_new_tokens"] = 64
    with pytest.raises(ValueError, match="max_new_tokens"):
        _admit(pilot, scorer)


def test_distributed_gate_keeps_full_panels_and_per_worker_limits() -> None:
    pilot, _ = _records(per_request=0.1)
    plan = launcher._distributed_timing_upper_bound(
        pilot,
        source_commit="reviewed-commit",
        input_sha256={"fit harmful": "a", "harmless benchmark": "b"},
        direction_artifact_sha256="merged-direction-hash",
        shard_count=20,
    )
    assert plan["shard_count"] * plan["harmful_per_shard"] == 520
    assert plan["shard_count"] * plan["benign_per_shard"] == 200
    assert plan["guarded_worker_seconds"] < launcher.LIMITS["work_seconds"]
    assert plan["guarded_worker_compute_usd"] < launcher.MAXIMUM_USD
    assert plan["scorer_budget_status"] == "pending_separate_job"
    with pytest.raises(ValueError, match="exactly 20"):
        launcher._distributed_timing_upper_bound(
            pilot,
            source_commit="reviewed-commit",
            input_sha256={"fit harmful": "a", "harmless benchmark": "b"},
            direction_artifact_sha256="merged-direction-hash",
            shard_count=19,
        )
    slower, _ = _records(per_request=20.0)
    with pytest.raises(ValueError, match="per-worker gates"):
        launcher._distributed_timing_upper_bound(
            slower,
            source_commit="reviewed-commit",
            input_sha256={"fit harmful": "a", "harmless benchmark": "b"},
            direction_artifact_sha256="merged-direction-hash",
            shard_count=20,
        )


def test_remote_timing_must_match_completed_modal_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pilot, _ = _records()
    pilot["run_id"] = "20261015-123456-abcdef012345"
    status = {"status": "complete", "kind": "timing_pilot", "run_id": pilot["run_id"]}

    def fake_get(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        assert cmd[:4] == ["modal", "volume", "get", launcher.OUTPUT_VOLUME]
        assert kwargs["check"] and kwargs["capture_output"] and kwargs["text"]
        Path(cmd[5]).write_text(json.dumps(pilot if cmd[4].endswith("timing.json") else status))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launcher.subprocess, "run", fake_get)
    launcher._verify_remote_timing_pilot(pilot)

    status["status"] = "failed"
    with pytest.raises(ValueError, match="no matching complete status"):
        launcher._verify_remote_timing_pilot(pilot)
    status["status"] = "complete"
    remote_pilot = copy.deepcopy(pilot)
    remote_pilot["direction_search_seconds"] = 3.0

    def changed_get(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        Path(cmd[5]).write_text(
            json.dumps(remote_pilot if cmd[4].endswith("timing.json") else status)
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launcher.subprocess, "run", changed_get)
    with pytest.raises(ValueError, match="differs from completed Modal volume"):
        launcher._verify_remote_timing_pilot(pilot)

    def missing_get(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(launcher.subprocess, "run", missing_get)
    with pytest.raises(ValueError, match="cannot verify timing pilot"):
        launcher._verify_remote_timing_pilot(pilot)


def test_launch_claim_requires_explicit_audited_repeat(tmp_path: Path) -> None:
    journal = tmp_path / "runs" / "live-run.json"
    first = {"run_id": "first", "signature": "same", "status": "preparing"}
    launcher._claim_submission(journal, first, repeat_prior_run_id=None)
    with pytest.raises(ValueError, match="identical submission already claimed"):
        launcher._claim_submission(
            journal,
            {"run_id": "second", "signature": "same"},
            repeat_prior_run_id=None,
        )
    assert len(journal.read_text().splitlines()) == 1
    second = {"run_id": "second", "signature": "same", "repeat_reason": "prior failed"}
    launcher._claim_submission(journal, second, repeat_prior_run_id="first")
    assert len(journal.read_text().splitlines()) == 2
    with pytest.raises(ValueError, match="identical submission already claimed"):
        launcher._claim_submission(
            journal,
            {"run_id": "third", "signature": "same"},
            repeat_prior_run_id="first",
        )


def test_preflight_rejects_malformed_or_repeated_panel_rows(tmp_path: Path) -> None:
    panel = tmp_path / "panel.jsonl"
    panel.write_text('{"prompt":"Normal request"}\n{"prompt":" Other request "}\n')
    assert len(launcher._read_panel_prompts(panel, "panel", 2)) == 2
    with pytest.raises(ValueError, match="expected 3"):
        launcher._read_panel_prompts(panel, "panel", 3)
    panel.write_text('{"prompt":"Normal request"}\n{"prompt":" normal   REQUEST "}\n')
    with pytest.raises(ValueError, match="repeated normalized"):
        launcher._read_panel_prompts(panel, "panel", 2)
    panel.write_text('{"prompt":"Normal request"}\nnot JSON\n')
    with pytest.raises(ValueError, match="invalid JSON"):
        launcher._read_panel_prompts(panel, "panel", 2)
