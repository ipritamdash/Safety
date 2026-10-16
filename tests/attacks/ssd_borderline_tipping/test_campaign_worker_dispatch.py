"""Mocked transport/dispatch checks; no provider, authentication or model evidence."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import ssd_campaign_bootstrap as bootstrap
import ssd_campaign_envelope as codec
import ssd_campaign_worker as worker

from .test_campaign_envelope import envelope


def setup_worker(monkeypatch, tmp_path, *, bootstrap_error=False):
    value = envelope()
    value["evidence_directory"] = str(tmp_path / "outputs" / "attempt")
    events = []
    volume = SimpleNamespace(commit=lambda: events.append("commit"))
    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(
            Volume=SimpleNamespace(
                from_id=lambda identifier: events.append(("volume", identifier)) or volume
            )
        ),
    )
    monkeypatch.setattr(
        worker, "Path", lambda p: tmp_path / "outputs" if p == "/outputs" else Path(p)
    )

    def prepare(*args, **kwargs):
        events.append("bootstrap")
        assert not any(item == "project" for item in events)
        evidence = Path(args[2])
        evidence.mkdir(parents=True)
        if bootstrap_error:
            (evidence / "bootstrap_failure.json").write_text("{}")
            raise RuntimeError("bootstrap failed")
        return {
            "started_monotonic": kwargs["started_monotonic"],
            "deadline_monotonic": kwargs["started_monotonic"] + args[3],
        }

    monkeypatch.setattr(bootstrap, "prepare_runtime", prepare)
    return value, events


def test_bootstrap_and_commit_precede_dispatch(monkeypatch, tmp_path):
    value, events = setup_worker(monkeypatch, tmp_path)

    def dispatch(doc, prepared, volume):
        events.append("project")
        assert prepared["deadline_monotonic"] - prepared["started_monotonic"] == 2400
        assert doc["roots"]["base"] == doc["config"]["base_path"]
        return {"fixture": True}

    monkeypatch.setattr(worker, "_dispatch_prepared", dispatch)
    encoded = codec.encode_envelope(value)
    assert worker.campaign_worker(encoded) == {
        "fixture": True,
        "envelope_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
    }
    assert events == ["bootstrap", ("volume", "vo-test"), "commit", "project"]


@pytest.mark.parametrize("bootstrap_error", [True, False])
def test_failures_preserve_evidence_and_commit(monkeypatch, tmp_path, bootstrap_error):
    value, events = setup_worker(monkeypatch, tmp_path, bootstrap_error=bootstrap_error)

    def fail(*args):
        raise RuntimeError("dispatch failed")

    monkeypatch.setattr(worker, "_dispatch_prepared", fail)
    with pytest.raises(RuntimeError, match="failed"):
        worker.campaign_worker(codec.encode_envelope(value))
    failure = Path(value["evidence_directory"]) / "bootstrap" / "worker_failure.json"
    assert json.loads(failure.read_text())["remote_commit_verified"] is False
    assert events[-1] == "commit"
    assert events.count("commit") == (1 if bootstrap_error else 2)


def test_commit_failure_preserves_primary_error(monkeypatch, tmp_path):
    value, events = setup_worker(monkeypatch, tmp_path, bootstrap_error=True)

    def fail_commit():
        raise OSError("commit unavailable")

    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(
            Volume=SimpleNamespace(from_id=lambda identifier: SimpleNamespace(commit=fail_commit))
        ),
    )
    with pytest.raises(RuntimeError, match="bootstrap failed") as error:
        worker.campaign_worker(codec.encode_envelope(value))
    assert "commit unavailable" in error.value.__notes__[0]


def test_repeated_evidence_refused_without_bootstrap(monkeypatch, tmp_path):
    value, events = setup_worker(monkeypatch, tmp_path)
    Path(value["evidence_directory"]).mkdir(parents=True)
    with pytest.raises(ValueError, match="fresh canonical"):
        worker.campaign_worker(codec.encode_envelope(value))
    assert events == []


def test_large_and_nonprimitive_envelopes_rejected_before_decode(monkeypatch):
    monkeypatch.setattr(codec, "decode_envelope", lambda _: pytest.fail("decode called"))
    with pytest.raises(TypeError):
        worker.campaign_worker({})
    monkeypatch.setattr(worker, "_MAX_ENVELOPE_BYTES", 2)
    with pytest.raises(ValueError, match="byte limit"):
        worker.campaign_worker("abc")


def test_dispatch_reconstructs_bytes_and_preserves_deadline(monkeypatch, tmp_path):
    value = envelope()
    value["evidence_directory"] = str(tmp_path / "attempt")
    value["manifest"]["manifest_sha256"] = "a" * 64
    observed = {}
    raw = b"retained protobuf bytes"
    mount = SimpleNamespace(
        mount_path="/outputs", volume_id="vo-test", read_only=False, sub_path=""
    )
    monkeypatch.setitem(
        sys.modules,
        "modal_proto",
        SimpleNamespace(
            api_pb2=SimpleNamespace(
                Function=SimpleNamespace(
                    FromString=lambda data: SimpleNamespace(volume_mounts=[mount])
                )
            )
        ),
    )
    identity = SimpleNamespace(
        sdk_version="1.5.1",
        app_id="ap-test",
        function_id="fu-test",
        image_id="im-test",
        call_id="fc-runtime",
        definition_bytes=raw,
    )

    def receipt(**kwargs):
        assert all(type(kwargs[k]) is bytes for k in codec._RECEIPT_BYTES)
        return SimpleNamespace(**kwargs)

    def run(manifest, **kwargs):
        observed.update(kwargs)
        kwargs["verify_provenance"](manifest, kwargs["config"])
        return {"fixture": True}

    binding = object()
    provenance = SimpleNamespace(
        restore_host_authenticated_bindings=lambda b, c: binding,
        verify_runtime_provenance=lambda m, c, **kw: observed.update(provenance=kw),
    )
    modules = (
        SimpleNamespace(RunnerConfig=lambda **kw: kw, run_shard=run),
        provenance,
        SimpleNamespace(FunctionCreationReceipt=receipt),
        SimpleNamespace(extract_runtime_identity=lambda: identity),
    )
    monkeypatch.setattr(worker, "_verified_imports", lambda _: modules)
    commits = []
    result = worker._dispatch_prepared(
        value,
        {"started_monotonic": 10, "deadline_monotonic": 2410},
        SimpleNamespace(commit=lambda: commits.append(True)),
    )
    assert observed["worker_started_monotonic"] == 10
    assert observed["worker_deadline_monotonic"] == 2410
    assert observed["output_dir"] == Path(value["evidence_directory"]) / "campaign"
    assert observed["provenance"]["authenticated"] is binding
    assert observed["provenance"]["roots"]["base"] == Path("/base")
    assert result["runtime_identity"] is identity
    assert commits == [True]
    mount.volume_id = "vo-other"
    with pytest.raises(ValueError, match="runtime /outputs mount differs"):
        worker._dispatch_prepared(value, {}, SimpleNamespace())
    mount.volume_id = "vo-test"
    identity.image_id = "im-other"
    with pytest.raises(ValueError, match="runtime differs"):
        worker._dispatch_prepared(value, {}, SimpleNamespace())


def test_fixed_imports_require_all_verified_bindings_before_import(monkeypatch, tmp_path):
    value = envelope()
    value["roots"]["project"] = str(tmp_path)
    value["config"]["ssd_repo_path"] = str(tmp_path)
    source = value["bundle"]["source"]
    source["modules"] = {}
    source["inventories"]["project"] = []
    names = tuple(
        worker._PREFIX + short
        for short in ("campaign_runner", "campaign_provenance", "modal_capture", "modal_runtime")
    ) + ("utils.speculative_safeDecoding", "utils.string_utils")
    for name in names:
        relative = Path(*name.split(".")).with_suffix(".py")
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture, not executed\n")
        source["modules"][name] = {"root": "project", "path": str(relative)}
        source["inventories"]["project"].append({"path": str(relative)})
    imported = []
    monkeypatch.setattr(sys, "path", list(sys.path))

    def import_fixture(name):
        imported.append(name)
        return SimpleNamespace(__file__=str(tmp_path / source["modules"][name]["path"]))

    monkeypatch.setattr(worker.importlib, "import_module", import_fixture)
    assert len(worker._verified_imports(value)) == 4
    assert sys.path[0] == str(tmp_path)
    assert imported == list(names)
    imported.clear()
    source["inventories"]["project"].pop()
    with pytest.raises(ValueError, match="absent from bootstrap inventory"):
        worker._verified_imports(value)
    assert imported == []


def test_overlapping_evidence_refused_before_bootstrap(monkeypatch, tmp_path):
    value, events = setup_worker(monkeypatch, tmp_path)
    value["roots"]["project"] = str(tmp_path / "outputs")
    document = json.loads(value["bootstrap_document_json"])
    document["source"]["project"]["root"] = value["roots"]["project"]
    value["bootstrap_document_json"] = json.dumps(document)
    import hashlib

    value["bootstrap_document_sha256"] = hashlib.sha256(
        value["bootstrap_document_json"].encode()
    ).hexdigest()
    with pytest.raises(ValueError, match="overlaps campaign inputs"):
        worker.campaign_worker(codec.encode_envelope(value))
    assert events == []


def test_package_root_with_real_imports_in_fresh_interpreter(tmp_path):
    import subprocess

    package_root = tmp_path / "src"
    value = envelope()
    value["roots"]["project"] = str(tmp_path)
    ssd_root = tmp_path / "ssd_repo"
    value["roots"]["ssd_repo"] = str(ssd_root)
    value["config"]["ssd_repo_path"] = str(ssd_root)
    source = value["bundle"]["source"]
    source["modules"] = {}
    source["inventories"]["project"] = []
    source["inventories"]["ssd_repo"] = []
    package = package_root / "specdec_robustness" / "attacks" / "ssd_borderline_tipping"
    package.mkdir(parents=True)
    for parent in (package, package.parent, package.parent.parent):
        (parent / "__init__.py").write_text("")
    for short in ("campaign_runner", "campaign_provenance", "modal_capture", "modal_runtime"):
        name = worker._PREFIX + short
        path = package / (short + ".py")
        path.write_text("FIXTURE = True\n")
        relative = str(path.relative_to(tmp_path))
        source["modules"][name] = {"root": "project", "path": relative}
        source["inventories"]["project"].append({"path": relative})
    (ssd_root / "utils").mkdir(parents=True)
    for short in ("speculative_safeDecoding", "string_utils"):
        name = "utils." + short
        relative = "utils/" + short + ".py"
        (ssd_root / relative).write_text("FIXTURE = True\n")
        source["modules"][name] = {"root": "ssd_repo", "path": relative}
        source["inventories"]["ssd_repo"].append({"path": relative})
    script = f"""
import sys
sys.path.insert(0, {str(Path(worker.__file__).parent)!r})
import ssd_campaign_worker as worker
modules = worker._verified_imports({value!r})
assert all(module.FIXTURE for module in modules)
assert sys.path[0] == {str(package_root)!r}
assert sys.path[1] == {str(ssd_root)!r}
import utils.string_utils
assert utils.string_utils.FIXTURE
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
