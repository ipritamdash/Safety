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


def test_receipts_parse_only_the_exact_hashed_buffers(tmp_path, monkeypatch):
    import hashlib

    m = module("cactus_model_integration_preparation")
    small, target = tmp_path / "small.json", tmp_path / "target.json"
    common = {"revision": "fixture-revision", "files": {}}
    records = {
        small: {
            "model_pin": dict(common, model_id="fixture-draft"),
            "resources": {"cache_volume": "draft-fixture"},
            "snapshot_path": "draft/path",
        },
        target: {
            "checkpoints": {"target": dict(common, id="fixture-target")},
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
    plan = m.prepare(tmp_path / "prepared")
    assert reads == [small, target]
    assert plan["binding"]["models"]["draft"]["id"] == "fixture-draft"
    assert plan["binding"]["models"]["target"]["id"] == "fixture-target"
    assert plan["native_checkpoint_pair_loaded"] is False
