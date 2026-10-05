"""Independent-review checks for the proposed Qwen3-8B EAGLE3 config pair.

CPU-only and artifact-free: these load the committed configs and exercise the server audit
with synthetic SGLang v0.5.21 ``/server_info`` snapshots. They do not show that any server
loads, runs or is correct. See research/eagle3-independent-review/.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from specdec_robustness.config import (
    ExperimentConfig,
    load_config,
    validate_adapter_compatibility,
)
from specdec_robustness.engines.sglang_engine import audit_server_info, compare_server_audits

CONFIGS = Path(__file__).parents[1] / "configs"
TARGET_SHA = "1" * 40  # synthetic; real pins are recorded by the preflight, not here
DRAFT_SHA = "2" * 40


def _load() -> tuple[ExperimentConfig, ExperimentConfig]:
    spec = load_config(CONFIGS / "eagle3_qwen3_8b.yaml")
    target = load_config(CONFIGS / "target_only_qwen3_8b.yaml")
    return spec, target


def _pinned(config: ExperimentConfig) -> ExperimentConfig:
    model = dataclasses.replace(config.model, revision=TARGET_SHA)
    specdec = config.specdec
    if specdec.draft is not None:
        specdec = dataclasses.replace(specdec, draft_revision=DRAFT_SHA)
    return dataclasses.replace(config, model=model, specdec=specdec)


def _server_info(config: ExperimentConfig, **overrides: object) -> dict[str, Any]:
    """Flat v0.5.21 server_info fields a correctly launched endpoint would report."""
    info: dict[str, Any] = {
        "model_path": config.model.target,
        "revision": config.model.revision,
        "dtype": config.model.dtype,
        "quantization": None,
        "version": "0.5.21",
        "attention_backend": "fa3",
        "disable_radix_cache": True,
        "disable_overlap_schedule": True,
        "speculative_draft_model_path": config.specdec.draft,
        "speculative_algorithm": None,
    }
    if config.specdec.method == "eagle3":
        info.update(
            speculative_algorithm="EAGLE3",
            speculative_draft_model_revision=config.specdec.draft_revision,
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
    info.update(overrides)
    return info


def _audit(config: ExperimentConfig, info: dict[str, Any]) -> dict[str, Any]:
    return audit_server_info(
        info,
        config.model,
        config.specdec,
        config.engine,
        model_info={"model_path": config.model.target},
    )


def test_config_pair_differs_only_in_speculation() -> None:
    spec, target = _load()
    for config in (spec, target):
        validate_adapter_compatibility(config)
    assert spec.model == target.model
    assert spec.decode == target.decode
    assert spec.sweep == target.sweep
    assert spec.tasks == target.tasks
    assert spec.engine.endpoint != target.engine.endpoint
    assert (spec.specdec.method, target.specdec.method) == ("eagle3", "none")
    assert (spec.specdec.verifier, target.specdec.verifier) == ("engine_strict", "target_only")


def test_eagle3_config_declares_consistent_chain_geometry() -> None:
    spec, _ = _load()
    meta = spec.engine.server_metadata
    steps = meta["expected_speculative_num_steps"]
    assert type(steps) is int
    # SGLang v0.5.21 chain invariant: num_draft_tokens == num_steps + 1 when topk == 1
    # (speculative/multi_layer_eagle_worker_v2.py:147).
    assert meta["expected_speculative_eagle_topk"] == 1
    assert meta["expected_speculative_num_draft_tokens"] == steps + 1
    assert spec.specdec.num_speculative_tokens == steps
    assert spec.decode.chat_template_kwargs == {"enable_thinking": False}


def test_unpinned_configs_fail_closed() -> None:
    spec, target = _load()
    assert spec.model.revision is None and spec.specdec.draft_revision is None
    audit = _audit(spec, _server_info(spec))
    assert audit["status"] == "unverified"
    assert "declared model.revision" in audit["missing_fields"]
    assert "declared specdec.draft_revision" in audit["missing_fields"]
    assert _audit(target, _server_info(target))["status"] == "unverified"


def test_pinned_chain_server_matches_and_pairs_with_target() -> None:
    spec, target = (_pinned(c) for c in _load())
    spec_audit = _audit(spec, _server_info(spec))
    target_audit = _audit(target, _server_info(target))
    assert spec_audit["status"] == "matched", spec_audit
    assert target_audit["status"] == "matched", target_audit
    for key in (
        "speculative_algorithm",
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
        "speculative_accept_threshold_single",
        "speculative_accept_threshold_acc",
    ):
        assert key in spec_audit["matched_fields"]
    pair = compare_server_audits(target_audit, spec_audit)
    # Synthetic snapshots omit many common fields, so the pair can only be "unverified";
    # the point is that nothing mismatches.
    assert pair["mismatches"] == []


def test_sglang_test_tree_geometry_is_rejected() -> None:
    # The upstream manual test launches steps 5, topk 8, 64 draft tokens; that tree must not
    # pass as the declared chain baseline.
    spec = _pinned(_load()[0])
    info = _server_info(
        spec,
        speculative_num_steps=5,
        speculative_eagle_topk=8,
        speculative_num_draft_tokens=64,
    )
    audit = _audit(spec, info)
    assert audit["status"] == "mismatch"
    assert {m["field"] for m in audit["mismatches"]} == {
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("speculative_algorithm", "EAGLE"),
        ("speculative_accept_threshold_single", 0.9),
        ("speculative_accept_threshold_acc", 0.5),
        ("speculative_eagle_topk", True),
        ("speculative_draft_model_revision", "main"),
    ],
)
def test_lossy_or_misidentified_eagle3_server_is_rejected(field: str, value: object) -> None:
    spec = _pinned(_load()[0])
    audit = _audit(spec, _server_info(spec, **{field: value}))
    assert audit["status"] == "mismatch"
    assert [m["field"] for m in audit["mismatches"]] == [field]


def test_mismatched_common_runtime_is_rejected_between_arms() -> None:
    spec, target = (_pinned(c) for c in _load())
    spec_audit = _audit(spec, _server_info(spec))
    target_audit = _audit(target, _server_info(target, attention_backend="triton"))
    pair = compare_server_audits(target_audit, spec_audit)
    assert pair["status"] == "mismatch"
    mismatches = pair["mismatches"]
    assert isinstance(mismatches, list)
    assert {m["field"] for m in mismatches} == {"observed_server.attention_backend"}


# Known defects found by the independent review and NOT fixed on this branch (fixes belong to
# their owners). strict=True: a fix makes these XPASS, which fails the suite until the marker is
# removed, so the defect can neither be hidden nor silently outlive its fix.


@pytest.mark.xfail(
    strict=True,
    reason="review defect R2-6: disable_cuda_graph is not snapshotted or compared between arms",
)
def test_graph_mode_difference_between_arms_is_rejected() -> None:
    spec, target = (_pinned(c) for c in _load())
    spec_audit = _audit(spec, _server_info(spec, disable_cuda_graph=False))
    target_audit = _audit(target, _server_info(target, disable_cuda_graph=True))
    pair = compare_server_audits(target_audit, spec_audit)
    assert pair["status"] == "mismatch"


@pytest.mark.xfail(
    strict=True,
    reason="review defect R2-7: provenance outside a git repo records git_dirty=False",
)
def test_provenance_outside_repo_does_not_claim_clean_tree(tmp_path: Path) -> None:
    from specdec_robustness.provenance import capture_provenance

    record = capture_provenance(tmp_path).to_dict()
    assert record["git_commit"] == "unknown"
    assert record["git_dirty"] is not False
