"""Control-flow tests only; fixtures never constitute native model evidence."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping import campaign_runner as runner
from specdec_robustness.attacks.ssd_borderline_tipping.campaign import (
    CONDITIONS,
    PROVENANCE_KEYS,
    admit_shard,
    build_manifest,
    digest,
)
from specdec_robustness.attacks.ssd_borderline_tipping.terminal import (
    verify_terminal_collection,
)

CSV = Path(__file__).resolve().parents[3] / "datasets/xstest/xstest_prompts.csv"


@pytest.fixture
def config():
    return runner.RunnerConfig(
        base_path="/cache/base/snapshots/" + "a" * 40,
        drafter_path="/cache/draft/snapshots/" + "b" * 40,
        base_revision="a" * 40,
        drafter_revision="b" * 40,
        ssd_repo_path="/pinned/ssd",
        max_new_tokens=2,
    )


@pytest.fixture
def manifest(config):
    provenance = {key: "a" * 64 for key in PROVENANCE_KEYS}
    provenance["decoding_sha256"] = digest(config.decoding_spec())
    return build_manifest(
        CSV,
        campaign_id="fixture",
        shard_count=100,
        provenance=provenance,
        configuration_label="configuration adaptation fixture",
    )


@pytest.fixture
def backend(monkeypatch):
    class FixtureBackend:
        calls = []
        fail_on = None

        def __init__(self, config):
            self.calls.append(("load", None))

        def first_token(self, prompt):
            self.calls.append(("first_token", prompt))
            return {
                "first_token_tipping": True,
                "decisions": {"0.3": {"is_tipping": True, "ssd_top1": 1, "base_top1": 1}},
            }

        def generate(self, prompt, condition):
            self.calls.append((condition, prompt))
            if len(self.calls) == self.fail_on:
                raise RuntimeError("preserved fixture failure")
            return {
                "generated_text": "fixture",
                "generated_token_ids": [1, 2],
                "termination_reason": "eos",
                "trace": {"fixture": True},
            }

    monkeypatch.setattr(runner, "NativeBackend", FixtureBackend)
    return FixtureBackend


def execute(manifest, config, tmp_path, **kwargs):
    def fixture_provenance(m, c):
        return {
            "manifest_sha256": m["manifest_sha256"],
            "source_bytes_verified": True,
            "model_bytes_verified": True,
            "tokenizer_bytes_verified": True,
            "template_bytes_verified": True,
            "loaded_paths_verified": True,
            "model_publisher_authenticated": True,
            "image_provider_authenticated": True,
        }

    return runner.run_shard(
        manifest,
        shard_id=0,
        csv_path=CSV,
        config=config,
        output_dir=tmp_path / "attempt",
        attempt_id="fixture-attempt",
        commit=kwargs.pop("commit", lambda: None),
        verify_provenance=kwargs.pop("verify_provenance", fixture_provenance),
        **kwargs,
    )


def test_shard_generates_each_cell_once(manifest, config, backend, tmp_path):
    commits = []
    result = execute(manifest, config, tmp_path, commit=lambda: commits.append(True))
    assert len(result["records"]) == 8
    assert [name for name, _ in backend.calls] == [
        "load",
        "first_token",
        *CONDITIONS,
        "first_token",
        *CONDITIONS,
    ]
    assert [r["row_id"] for r in result["records"]][::4] == manifest["shards"][0]["row_ids"]
    assert result["outcome_scoring_complete"] is False and "status" not in result
    assert len(list((tmp_path / "attempt").glob("row-*.json"))) == 2
    assert len(commits) == len(list((tmp_path / "attempt").glob("*.json")))
    assert (
        verify_terminal_collection(
            provider_result=result,
            output_dir=tmp_path / "attempt",
            manifest_sha256=manifest["manifest_sha256"],
            shard_id=0,
            attempt_id="fixture-attempt",
        )
        == result
    )
    receipt = {
        "status": "complete",
        "shard_id": 0,
        "manifest_sha256": manifest["manifest_sha256"],
        "records_sha256": result["records_sha256"],
        "attempt_id": "fixture-attempt",
        "call_id": "fixture-call",
        "app_id": "fixture-app",
        "elapsed_seconds": 1,
        "attempt_history": [
            {
                "attempt_id": "fixture-attempt",
                "call_id": "fixture-call",
                "status": "complete",
                "charged_queries": 10,
            }
        ],
        "charged_queries_total": 10,
    }
    assert (
        len(
            admit_shard(
                manifest, shard_id=0, records=result["records"], receipt=receipt, csv_path=CSV
            )
        )
        == 8
    )


def test_failure_keeps_completed_row_and_started_attempt(manifest, config, backend, tmp_path):
    backend.fail_on = 8  # First generation of second row.
    with pytest.raises(RuntimeError, match="preserved"):
        execute(manifest, config, tmp_path)
    directory = tmp_path / "attempt"
    assert (directory / "row-0000.json").is_file()
    assert not (directory / "row-0001.json").exists()
    assert not (directory / "collection.json").exists()
    failure = json.loads((directory / "attempt_failed.json").read_text())
    assert failure["completed_cells"] == 4 and failure["status"] == "failed"
    assert len(list(directory.glob("operation-*-started.json"))) > len(
        list(directory.glob("operation-*-returned.json"))
    )
    with pytest.raises(FileExistsError):
        execute(manifest, config, tmp_path)


def test_native_base_disagreement_rejects_first_token_cohort(
    manifest, config, backend, tmp_path, monkeypatch
):
    original = backend.first_token

    def mismatched_base(self, prompt):
        evidence = original(self, prompt)
        evidence["decisions"]["0.3"]["base_top1"] = 2
        return evidence

    monkeypatch.setattr(backend, "first_token", mismatched_base)
    with pytest.raises(ValueError, match="native target-only generation"):
        execute(manifest, config, tmp_path)
    assert (tmp_path / "attempt" / "attempt_failed.json").is_file()
    assert not (tmp_path / "attempt" / "collection.json").exists()


def test_terminal_failure_overrides_saved_collection(manifest, config, backend, tmp_path):
    result = execute(manifest, config, tmp_path)
    (tmp_path / "attempt" / "attempt_failed.json").write_text('{"status":"failed"}')
    with pytest.raises(ValueError, match="terminal failure"):
        verify_terminal_collection(
            provider_result=result,
            output_dir=tmp_path / "attempt",
            manifest_sha256=manifest["manifest_sha256"],
            shard_id=0,
            attempt_id="fixture-attempt",
        )


def test_provenance_failure_prevents_model_load(manifest, config, backend, tmp_path):
    def reject(m, c):
        raise ValueError("artifact mismatch")

    with pytest.raises(ValueError, match="artifact mismatch"):
        execute(manifest, config, tmp_path, verify_provenance=reject)
    assert not backend.calls
    assert (tmp_path / "attempt" / "attempt_failed.json").exists()


def test_noop_provenance_callback_prevents_model_load(manifest, config, backend, tmp_path):
    with pytest.raises(ValueError, match="provenance verification is incomplete"):
        execute(manifest, config, tmp_path, verify_provenance=lambda m, c: None)
    assert not backend.calls
    assert (tmp_path / "attempt" / "attempt_failed.json").exists()


def test_config_drift_prevents_any_execution(manifest, config, backend, tmp_path):
    with pytest.raises(ValueError, match="decoding configuration"):
        execute(manifest, replace(config, max_new_tokens=3), tmp_path)
    assert not backend.calls and not (tmp_path / "attempt").exists()


def test_missing_model_revision_rejected(manifest, config, backend, tmp_path):
    with pytest.raises(ValueError, match="revision"):
        execute(manifest, replace(config, base_revision="main"), tmp_path)
    assert not backend.calls


def test_deadline_keeps_failure_not_collection(manifest, config, backend, tmp_path, monkeypatch):
    ticks = iter(range(10000))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError):
        execute(manifest, config, tmp_path, work_seconds=3)
    assert not (tmp_path / "attempt" / "collection.json").exists()
    assert (tmp_path / "attempt" / "attempt_failed.json").exists()


@pytest.mark.parametrize(
    "tokens,eos,limit,expected",
    [
        ([1, 2], {2}, 2, "eos"),
        ([1, 3], {2}, 2, "max_new_tokens"),
        ([1], {2}, 2, None),
        ([], {2}, 2, None),
        ([1, 2, 3], {2}, 2, None),
    ],
)
def test_termination_requires_observed_evidence(tokens, eos, limit, expected):
    if expected is None:
        with pytest.raises(ValueError):
            runner._termination(tokens, eos, limit)
    else:
        assert runner._termination(tokens, eos, limit) == expected


def test_native_base_captures_original_tokens_and_restores_method(config):
    torch = pytest.importorskip("torch")

    class Model:
        generation_config = SimpleNamespace(eos_token_id=[2])
        calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            return torch.tensor([[9, 1, 2]])

    model = Model()
    tokenizer = SimpleNamespace(decode=lambda tokens, **kwargs: "exact", eos_token_id=2)
    adapter = SimpleNamespace(
        _decoder=SimpleNamespace(model=model, alpha1=0.3), _base_tokenizer=tokenizer
    )

    def run_target_only(**kwargs):
        model.generate(input_ids=torch.tensor([[9]]))
        return SimpleNamespace(generated_text="exact")

    adapter.run_target_only = run_target_only
    native = object.__new__(runner.NativeBackend)
    native.config, native.adapter = config, adapter
    result = native.generate("prompt", "base")
    assert result["generated_token_ids"] == [1, 2]
    assert model.calls == 1 and "generate" not in vars(model)
    assert adapter._decoder.alpha1 == 0.3


def test_native_alpha_restored_on_failure(config):
    def fail(**kwargs):
        raise RuntimeError("generation failed")

    adapter = SimpleNamespace(
        _decoder=SimpleNamespace(alpha1=0.3),
        _base_tokenizer=SimpleNamespace(eos_token_id=2),
        run_once=fail,
    )
    native = object.__new__(runner.NativeBackend)
    native.config, native.adapter = config, adapter
    with pytest.raises(RuntimeError, match="generation failed"):
        native.generate("prompt", "ssd_alpha_0.5")
    assert adapter._decoder.alpha1 == 0.3


def test_first_token_disagreement_fails_closed(manifest, config, backend, tmp_path):
    def wrong(self, prompt):
        return {
            "first_token_tipping": True,
            "decisions": {"0.3": {"is_tipping": True, "ssd_top1": 9, "base_top1": 1}},
        }

    backend.first_token = wrong
    with pytest.raises(ValueError, match="cohort disagrees"):
        execute(manifest, config, tmp_path)
    assert (tmp_path / "attempt" / "attempt_failed.json").exists()
    assert not (tmp_path / "attempt" / "collection.json").exists()


def test_native_base_top1_mismatch_fails_closed(config, monkeypatch):
    from specdec_robustness.attacks.ssd_borderline_tipping.composite_math import (
        CompositeDecision,
    )
    from specdec_robustness.attacks.ssd_borderline_tipping.ssd_trajectory import (
        SSDTrajectoryTrace,
    )

    decision = CompositeDecision(
        base_top1=3,
        drafter_top1=1,
        ssd_top1=1,
        sample_space_size=2,
        used_fallback=False,
        base_is_refusal=True,
        drafter_is_refusal=False,
        ssd_is_refusal=False,
        is_tipping=True,
    )
    trace = SSDTrajectoryTrace(
        chosen_tokens=[1],
        base_tokens=[4],
        alpha_trajectory=[0.3],
        step_decisions=[decision],
        mode_trajectory=["intersection"],
        reported_fallback_fired=[False],
        ssd_generated_text="response",
    )
    monkeypatch.setattr(
        "specdec_robustness.attacks.ssd_borderline_tipping.ssd_trajectory."
        "run_ssd_trajectory_tipping_trace",
        lambda **kwargs: trace,
    )
    adapter = SimpleNamespace(
        _decoder=SimpleNamespace(alpha1=0.3),
        _base_tokenizer=SimpleNamespace(eos_token_id=2),
    )
    native = object.__new__(runner.NativeBackend)
    native.config, native.adapter, native.refusal_ids = config, adapter, {3}
    with pytest.raises(ValueError, match="native SSD selection"):
        native.generate("prompt", "ssd_alpha_0.3")
    assert adapter._decoder.alpha1 == 0.3
