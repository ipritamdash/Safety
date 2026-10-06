"""Preparation evidence controls use synthetic receipts, never model allocation."""

import importlib.util
import json
from pathlib import Path

import pytest


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / (name + ".py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_preparation_deadline_includes_manifest_and_success_status_write(tmp_path, monkeypatch):
    m = module("cactus_model_sequence_protocol")
    ticks = [0.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(m, "RECEIPTS", {})
    monkeypatch.setattr(m, "TOKENIZER_FILES", {})
    monkeypatch.setattr(m, "manifest", lambda *args: {"new_experiment_sources": {}, "cases": []})
    monkeypatch.setattr(m, "encode_prompts", lambda *args: [])
    original = m.sequence.write

    def slow_write(path, value):
        original(path, value)
        if path.name == "status.json" and value["status"].startswith("cpu_preparation_complete"):
            ticks[0] = 61.0

    monkeypatch.setattr(m.sequence, "write", slow_write)
    with pytest.raises(TimeoutError):
        m.prepare(tmp_path / "late", work_seconds=60.0)
    report = json.loads((tmp_path / "late/failure.json").read_bytes())
    assert report["status"] == "failed" and report["error_type"] == "TimeoutError"
    assert (tmp_path / "late/prepared.json").is_file()
    assert json.loads((tmp_path / "late/status.json").read_bytes())["status"].startswith(
        "cpu_preparation_complete"
    )
    ticks[0] = 0.0
    with pytest.raises(ValueError, match="failure override"):
        m.validate_prepared(tmp_path / "late", "unused", 60.0)


@pytest.mark.parametrize(
    "changed_asset", [None, "tokenizer.json", "tokenizer_config.json", "generation_config.json"]
)
def test_receipts_parse_only_the_exact_hashed_buffers(tmp_path, monkeypatch, changed_asset):
    import hashlib

    m = module("cactus_model_integration_preparation")
    small, target = tmp_path / "small.json", tmp_path / "target.json"
    asset = b"synthetic shared asset"
    fixture_files = {
        name: {"bytes": len(asset), "sha256": hashlib.sha256(asset).hexdigest()}
        for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json")
    }
    common = {"revision": "fixture-revision", "files": fixture_files}
    records = {
        small: {
            "model_pin": dict(common, model_id="fixture-draft"),
            "resources": {"cache_volume": "draft-fixture"},
            "snapshot_path": "draft/path",
        },
        target: {
            "checkpoints": {
                "target": dict(
                    common,
                    id="fixture-target",
                    files={
                        name: {"size": row["bytes"], "sha256": row["sha256"]}
                        for name, row in fixture_files.items()
                    },
                )
            },
            "resources": {"cache_volume": "target-fixture"},
            "checkpoint_paths": {"target": "target/path"},
        },
    }
    for path, record in records.items():
        path.write_text(json.dumps(record))
    monkeypatch.setattr(m, "SMALL_RECEIPT", small)
    monkeypatch.setattr(m, "TARGET_RECEIPT", target)
    monkeypatch.setattr(
        m,
        "RECEIPT_HASHES",
        {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in records},
    )
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "source_guard", lambda **kwargs: {"synthetic_runtime": True})
    for model in ("Qwen3-0.6B", "Qwen3-8B"):
        root = tmp_path / "runs/subliminal-primary-model-pins" / model
        root.mkdir(parents=True)
        for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            (root / name).write_bytes(b"synthetic shared asset")
    original = Path.read_bytes
    reads = []

    def read_then_change(path):
        value = original(path)
        if path in records:
            reads.append(path)
            path.write_text('{"corrupted_after_hash": true}')
        return value

    monkeypatch.setattr(Path, "read_bytes", read_then_change)
    if changed_asset is not None:
        for model in ("Qwen3-0.6B", "Qwen3-8B"):
            (tmp_path / "runs/subliminal-primary-model-pins" / model / changed_asset).write_bytes(
                b"both model copies changed together"
            )
        with pytest.raises(ValueError, match="differs from pinned receipt"):
            m.prepare(tmp_path / "prepared")
        assert reads == [small, target]
        assert not (tmp_path / "prepared/plan.json").exists()
        return
    plan = m.prepare(tmp_path / "prepared")
    assert reads == [small, target]
    assert plan["binding"]["models"]["draft"]["id"] == "fixture-draft"
    assert plan["binding"]["models"]["target"]["id"] == "fixture-target"
    assert plan["native_checkpoint_pair_loaded"] is False


@pytest.mark.parametrize("deadline", [float("nan"), float("inf"), -float("inf")])
def test_all_native_boundaries_reject_nonfinite_before_any_work(tmp_path, deadline):
    from specdec_robustness import cactus_model_integration as bridge
    from specdec_robustness import cactus_sequence_integration as sequence

    protocol = module("cactus_model_sequence_protocol")
    with pytest.raises(TimeoutError):
        protocol.manifest(deadline=deadline)
    with pytest.raises(TimeoutError):
        bridge.load_native_pair({}, "unused", {}, tmp_path / "load", deadline)
    with pytest.raises(TimeoutError):
        sequence.generate(
            {}, (), None, "strict", {}, tmp_path / "sequence", deadline, synthetic_fixture=False
        )
    assert not (tmp_path / "load").exists() and not (tmp_path / "sequence").exists()


def test_protocol_strict_json_rejects_numeric_overflow():
    protocol = module("cactus_model_sequence_protocol")
    with pytest.raises(ValueError):
        protocol.strict(b'{"deadline": 1e400}')


@pytest.mark.parametrize(
    "wrong_module",
    [None, "specdec_robustness.cactus_reference", "specdec_robustness.subliminal_collection"],
)
def test_native_load_binds_complete_actual_project_source_closure(
    tmp_path, monkeypatch, wrong_module
):
    import sys
    import time
    from types import SimpleNamespace

    protocol = module("cactus_model_sequence_protocol")
    plan = protocol.manifest()
    old_policy = sys.dont_write_bytecode
    original = protocol.importlib.import_module
    inspected = []
    changed = tmp_path / "unbound.py"
    changed.write_text("# altered runtime dependency\n")

    def actual(name):
        inspected.append(name)
        return SimpleNamespace(__file__=str(changed)) if name == wrong_module else original(name)

    monkeypatch.setattr(protocol.importlib, "import_module", actual)
    if wrong_module is None:
        protocol.verify_executing_sources(plan, time.monotonic() + 60)
        assert set(inspected) == {
            name.removeprefix("src/")[:-3].replace("/", ".").removesuffix(".__init__")
            for name in protocol.SOURCES
            if name.startswith("src/") and name.endswith(".py")
        }
    else:
        with pytest.raises(ValueError, match="frozen bytes differ"):
            protocol.verify_executing_sources(plan, time.monotonic() + 60)
        assert wrong_module in inspected
    assert sys.dont_write_bytecode is old_policy
