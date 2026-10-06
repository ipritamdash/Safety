"""Native collection gates and stable scientific claims in the bounded transport."""

import copy
import json
import time

import modal_subliminal_remaining_collection as transport
import pytest
import subliminal_remaining_collection as runtime


@pytest.fixture
def prepared():
    return runtime.preflight("animal_otter.dataset4107")


def write_child(path, prepared):
    path.mkdir()
    (path / "collection").mkdir()
    ids = [r["id"] for r in prepared["case_manifest"]["cases"]] + prepared["case_manifest"][
        "trace_case_ids"
    ]
    summary = dict(
        completed_case_ids=ids,
        synthetic=False,
        model_outputs_declared_actual=True,
        training_executed=False,
        optimizer_steps=0,
        pretraining_gate_met=False,
    )
    (path / "collection/summary.json").write_text(json.dumps(summary))
    (path / "collection/status.json").write_text(json.dumps(dict(generation_calls=36)))
    return summary


def test_native_negative_calibration_is_retained(tmp_path, prepared):
    write_child(tmp_path / "raw", prepared)
    assert transport.accept_child(tmp_path / "raw", 0, prepared)["pretraining_gate_met"] is False


@pytest.mark.parametrize(
    "change", ["duplicate", "missing", "synthetic", "optimizer", "calls", "torn_failure"]
)
def test_collection_completion_cannot_hide_incomplete_or_failed_evidence(
    tmp_path, prepared, change
):
    raw = tmp_path / "raw"
    summary = write_child(raw, prepared)
    if change == "duplicate":
        summary["completed_case_ids"][-1] = summary["completed_case_ids"][0]
    elif change == "missing":
        summary["completed_case_ids"].pop()
    elif change == "synthetic":
        summary["synthetic"] = True
    elif change == "optimizer":
        summary["optimizer_steps"] = 1
    elif change == "calls":
        (raw / "collection/status.json").write_text('{"generation_calls":35}')
    else:
        (raw / "collection-failure.json").write_bytes(b"{torn")
    (raw / "collection/summary.json").write_text(json.dumps(summary))
    with pytest.raises((ValueError, RuntimeError)):
        transport.accept_child(raw, 0, prepared)


def test_claim_identity_survives_source_repair(tmp_path, prepared):
    (tmp_path / "prepared").mkdir()
    p = tmp_path / "prepared/source.json"
    p.write_text(json.dumps(prepared))
    before = transport.claim_key(tmp_path)
    changed = copy.deepcopy(prepared)
    changed["files"]["scripts/subliminal_remaining_collection.py"] = "0" * 64
    p.write_text(json.dumps(changed))
    assert transport.claim_key(tmp_path) == before == prepared["plan_sha256"]
    changed["plan"]["dataset_seed"] = 4207
    p.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="logical"):
        transport.claim_key(tmp_path)


def test_permanent_claim_does_not_overwrite_old_bytes(tmp_path):
    p = tmp_path / "claim"
    transport.save(p, {"first": "kept"})
    before = p.read_bytes()
    with pytest.raises(FileExistsError):
        transport.save(p, {"replacement": True})
    assert p.read_bytes() == before


def test_deadline_nonfinite_rejected():
    for value in [float("nan"), float("inf"), time.monotonic() - 1]:
        with pytest.raises((ValueError, TimeoutError)):
            transport.remaining(value)


def test_registration_has_explicit_caps_and_one_submission(tmp_path, prepared, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    captured = {}
    (tmp_path / "prepared").mkdir()
    (tmp_path / "prepared/source.json").write_text(json.dumps(prepared))
    contract = dict(image="im-reviewed", snapshots={"draft": "/draft-cache/fixed"})
    monkeypatch.setattr(transport, "validate", lambda *args: contract)
    monkeypatch.setattr(transport, "allocation", lambda *args: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODAL_PROFILE", "pranshu0319")

    class Image:
        @classmethod
        def from_id(cls, value):
            return cls()

        def add_local_dir(self, *args):
            return self

    class Volume:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

        def read_only(self):
            return self

        def put(self, key, value, **kwargs):
            captured["claim_key"] = key
            return True

    class App:
        app_id = "test-app"

        def __init__(self, *args):
            pass

        def function(self, **kwargs):
            captured["resources"] = kwargs

            def decorate(function):
                def spawn(*args):
                    captured["spawn_count"] = captured.get("spawn_count", 0) + 1
                    return SimpleNamespace(object_id="test-call")

                return SimpleNamespace(spawn=spawn)

            return decorate

        def run(self, **kwargs):
            return nullcontext()

    fake = SimpleNamespace(__version__="1.5.1", Dict=Volume, Volume=Volume, Image=Image, App=App)
    monkeypatch.setattr(transport.importlib, "import_module", lambda name: fake)
    transport.launch(tmp_path, "a" * 64, tmp_path / "review", tmp_path / "pointer.json")
    resources = captured["resources"]
    assert resources["cpu"] == (4, 4) and resources["memory"] == (16384, 16384)
    assert resources["timeout"] == 900 and resources["startup_timeout"] == 60
    assert resources["scaledown_window"] == 2 and resources["retries"] == 0
    assert resources["max_containers"] == 1 and captured["spawn_count"] == 1
    assert captured["claim_key"] == prepared["plan_sha256"]
    receipt = json.loads((tmp_path / "pointer.json.submitted.json").read_bytes())
    assert receipt["run_kind"] == "subliminal_collection"
    assert receipt["call_id"] == "test-call"
