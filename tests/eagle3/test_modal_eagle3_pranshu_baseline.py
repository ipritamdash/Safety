"""Ordinary baseline admission controls, no SDK/model/allocation."""

import hashlib
import importlib.util
import json

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "prospective_baseline", "scripts/modal_eagle3_pranshu_baseline.py"
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def fixture(tmp_path, m):
    assets = {
        role: {"files": {f"asset{i}": {"sha256": "a" * 64, "bytes": 7} for i in range(10)}}
        for role in ("target", "draft")
    }
    qcontract = {"image": "pinned", "assets": assets, "source_files": {"original": "b" * 64}}
    receipt = {
        "status": "cpu_qualification_complete",
        "profile": "pranshu0319",
        "gpu_allocated": False,
        "contract_sha256": canonical(qcontract),
        "draft_weight_schema": {"hot_token_mapping_count": 32000},
        "checkpoints": {
            role: {
                "files": {
                    name: {"sha256": pin["sha256"], "size": pin["bytes"], "valid": True}
                    for name, pin in assets[role]["files"].items()
                }
            }
            for role in assets
        },
    }
    (tmp_path / "qualification-contract.json").write_text(json.dumps(qcontract))
    (tmp_path / "qualification-receipt.json").write_text(json.dumps(receipt))
    (tmp_path / "qualification-root-audit.json").write_text(
        json.dumps({"independently_audited": True})
    )
    contract = {
        "image": "pinned",
        "assets": assets,
        "source_files": {
            **qcontract["source_files"],
            "scripts/modal_eagle3_pranshu_baseline.py": "c" * 64,
        },
        "transport_sha256": "c" * 64,
        "qualification": {
            "independently_audited": True,
            "contract_sha256": canonical(qcontract),
            "receipt_sha256": m.sha(tmp_path / "qualification-receipt.json"),
            "audit_sha256": m.sha(tmp_path / "qualification-root-audit.json"),
        },
    }
    contract["qualification"]["call_id"] = "qualified-call"
    audit = {
        "authenticated_functioncall": "returned",
        "complete_archive_independently_rehashed": True,
        "source_count": 113,
        "source_files_equal": True,
        "all20asset_receipt_pins_equal": True,
        "actual_deployed_engine_sources_equal": True,
        "actual_engine_source_count": 28,
        "contract_sha256": canonical(qcontract),
        "receipt_sha256": contract["qualification"]["receipt_sha256"],
        "call_id": "qualified-call",
        "draft_schema": receipt["draft_weight_schema"],
    }
    (tmp_path / "qualification-root-audit.json").write_text(json.dumps(audit))
    contract["qualification"]["audit_sha256"] = m.sha(tmp_path / "qualification-root-audit.json")
    return contract, receipt


@pytest.mark.parametrize(
    "fault", [None, "pending", "receipt", "audit", "source", "image", "model", "schema", "failed"]
)
def test_exact_qualification_admission(tmp_path, fault):
    m = module()
    contract, receipt = fixture(tmp_path, m)
    if fault == "pending":
        contract["qualification"]["independently_audited"] = False
    if fault in ("receipt", "audit"):
        path = tmp_path / (
            "qualification-receipt.json" if fault == "receipt" else "qualification-root-audit.json"
        )
        path.write_text("changed")
    if fault == "source":
        contract["source_files"]["original"] = "different"
    if fault == "image":
        contract["image"] = "different"
    if fault in ("model", "schema", "failed"):
        if fault == "model":
            receipt["checkpoints"]["target"]["files"]["asset0"]["valid"] = False
        elif fault == "schema":
            receipt["draft_weight_schema"]["hot_token_mapping_count"] = 1
        else:
            receipt["status"] = "failed"
        path = tmp_path / "qualification-receipt.json"
        path.write_text(json.dumps(receipt))
        contract["qualification"]["receipt_sha256"] = m.sha(path)
    if fault:
        with pytest.raises(ValueError):
            m.qualification_admission(contract, tmp_path)
    else:
        m.qualification_admission(contract, tmp_path)


@pytest.mark.parametrize("fault", [None, "runner", "gate", "commit", "readback"])
def test_complete_execute_preserves_controls_and_late_failures(monkeypatch, tmp_path, fault):
    import sys
    import time
    from pathlib import Path
    from types import SimpleNamespace

    m = module()
    spec = importlib.util.spec_from_file_location(
        "real_qualification_helper", "scripts/eagle3_cpu_qualification.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    root = tmp_path / "root"
    root.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    assets = {}
    for role in ("target", "draft"):
        folder = models / role
        folder.mkdir()
        (folder / "asset").write_bytes(b"data")
        assets[role] = {"path": f"/models/{role}", "files": {"asset": {}}}
    for name in (
        "qualification-receipt.json",
        "qualification-root-audit.json",
        "qualification-contract.json",
    ):
        (root / name).write_text("{}")

    def paths(value):
        text = str(value)
        for old, new in (
            ("/opt/eagle3-baseline", root),
            ("/models", models),
            ("/evidence", evidence),
        ):
            if text == old:
                return new
        return Path(value)

    monkeypatch.setattr(m, "Path", paths)
    contract = {"source_files": {}, "assets": assets}
    monkeypatch.setattr(m, "preflight", lambda *args, **kwargs: contract)
    monkeypatch.setattr(m, "qualification_admission", lambda *args, **kwargs: None)
    report = {
        "status": "baseline_collection_complete",
        "greedy_identity_met": True,
        "task_success_met": True,
        "native_route_met": True,
        "gate_pass": True,
    }
    seen = []

    def run(target, draft, destination, volume, *, deadline):
        seen.append((target, draft, deadline))
        destination.mkdir()
        if fault == "runner":
            raise ValueError("primary runner failed")
        if fault == "gate":
            return dict(report, gate_pass=False)
        return report

    helper.load_baseline = lambda root: SimpleNamespace(
        runtime_module=lambda root: SimpleNamespace(run=run)
    )

    class Loader:
        def create_module(self, spec):
            return helper

        def exec_module(self, module):
            pass

    monkeypatch.setattr(
        m.importlib.util,
        "spec_from_file_location",
        lambda *args: importlib.util.spec_from_loader("helper", Loader()),
    )

    def commit():
        if fault == "commit":
            raise OSError("commit failed")

    def reload():
        if fault == "readback":
            (evidence / m.CLAIM / "submission.json").write_text("changed")

    volume = SimpleNamespace(commit=commit, reload=reload)
    monkeypatch.setitem(
        sys.modules, "modal", SimpleNamespace(Volume=SimpleNamespace(from_name=lambda _: volume))
    )
    started = time.monotonic()
    if fault:
        with pytest.raises((ValueError, OSError)):
            m.execute("unused", m.CLAIM, started)
        assert (
            json.loads((evidence / m.CLAIM / "failure-override.json").read_text())["status"]
            == "failed"
        )
    else:
        assert m.execute("unused", m.CLAIM, started) == report
    assert seen == [(models / "target", models / "draft", started + 750)]


def test_actual_launch_registration_is_bounded_and_permanent(monkeypatch, tmp_path):
    import sys
    import time
    from pathlib import Path
    from types import SimpleNamespace

    m = module()
    stage = tmp_path / "stage"
    stage.mkdir()
    contract = {"image": "pinned"}
    monkeypatch.setattr(m, "preflight", lambda *args, **kwargs: contract)
    source_sha = m.sha(Path(m.__file__))
    allocation = tmp_path / "allocation.json"
    evidence = {}
    for kind in ("identity", "jobs", "billing"):
        path = tmp_path / kind
        path.write_text("evidence")
        evidence[kind] = {"path": str(path), "sha256": m.sha(path)}
    allocation.write_text(
        json.dumps(
            {
                "profile": m.PROFILE,
                "contract_sha256": "contract",
                "transport_sha256": source_sha,
                "approved": True,
                "checked_at_unix": time.time(),
                "active_tasks": 0,
                "maximum_usd": 4.0,
                "remaining_allowance_usd": 4.0,
                "evidence": evidence,
            }
        )
    )
    recorded = {}

    class Image:
        def entrypoint(self, values):
            recorded["entrypoint"] = values
            return self

        def env(self, values):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class App:
        app_id = "synthetic-app"

        def __init__(self, name):
            pass

        def function(self, **kwargs):
            recorded.update(kwargs)
            return lambda fn: SimpleNamespace(
                spawn=lambda *args: SimpleNamespace(object_id="synthetic-call")
            )

        def run(self, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    volume = SimpleNamespace(read_only=lambda: "readonly")
    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(
            App=App,
            Image=SimpleNamespace(from_registry=lambda _: Image()),
            Dict=SimpleNamespace(
                from_name=lambda *a, **k: SimpleNamespace(put=lambda *a, **k: True)
            ),
            Volume=SimpleNamespace(from_name=lambda *a, **k: volume),
        ),
    )
    monkeypatch.setenv("MODAL_PROFILE", m.PROFILE)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    result = m.launch(
        stage, source_sha, "contract", allocation, m.sha(allocation), tmp_path / "receipts"
    )
    assert result["run_kind"] == "eagle3_baseline"
    assert recorded["gpu"] == "H100!"
    assert recorded["cpu"] == (4, 4) and recorded["memory"] == (65536, 65536)
    assert recorded["timeout"] == 900 and recorded["startup_timeout"] == 60
    assert recorded["scaledown_window"] == 2 and recorded["retries"] == 0
    assert recorded["max_containers"] == 1 and recorded["serialized"] is True
    assert recorded["entrypoint"] == []
    assert recorded["volumes"]["/models"] == "readonly"
    with pytest.raises(FileExistsError):
        m.launch(
            stage,
            source_sha,
            "contract",
            allocation,
            m.sha(allocation),
            tmp_path / "other-receipts",
        )


def test_source_hash_refuses_deadline_expired_during_read(monkeypatch, tmp_path):
    m = module()
    path = tmp_path / "source"
    path.write_bytes(b"source")
    clock = iter([0.0, 2.0])
    monkeypatch.setattr(m.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError, match="shared deadline"):
        m.sha(path, deadline=1.0)


def test_preflight_rejects_spent_work_budget_before_source_read(tmp_path):
    m = module()
    with pytest.raises(TimeoutError, match="shared deadline"):
        m.preflight(tmp_path, "unused", "unused", deadline=0.0)


def test_failed_raw_engine_audit_not_admitted_even_when_hash_bound(tmp_path):
    m = module()
    contract, _ = fixture(tmp_path, m)
    path = tmp_path / "qualification-root-audit.json"
    audit = json.loads(path.read_bytes())
    audit["actual_deployed_engine_sources_equal"] = False
    path.write_text(json.dumps(audit))
    contract["qualification"]["audit_sha256"] = m.sha(path)
    with pytest.raises(ValueError, match="audit assertions"):
        m.qualification_admission(contract, tmp_path)
