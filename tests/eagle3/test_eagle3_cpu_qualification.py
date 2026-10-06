import hashlib
import importlib.util
import json
import time
from types import SimpleNamespace

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "qualification", "scripts/eagle3_cpu_qualification.py"
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.mark.parametrize("defect", ["contract", "source", "commit"])
def test_admission_failures_preserve_primary(tmp_path, defect):
    m = module()
    contract = {
        "profile": "pranshu0319",
        "source_files": {"scripts/eagle3_cpu_qualification.py": "0" * 64},
        "baseline_source_files": {},
    }
    sha = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if defect == "contract":
        sha = "0" * 64

    def commit():
        if defect == "commit":
            raise OSError("secondary commit")

    with pytest.raises(ValueError if defect == "contract" else FileNotFoundError):
        m.qualify(
            tmp_path,
            tmp_path / "out",
            contract,
            expected_contract_sha256=sha,
            volume=SimpleNamespace(commit=commit),
            started=time.monotonic(),
        )
    if defect != "contract":
        assert (
            json.loads((tmp_path / "out/failure-override.json").read_text())["status"] == "failed"
        )


def test_inventory_rejects_symlink(tmp_path):
    m = module()
    (tmp_path / "x").symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="symlink"):
        m.inventory(tmp_path, time.monotonic() + 30)


def test_deadline_nan_rejected():
    with pytest.raises(TimeoutError):
        module().check(float("nan"))


@pytest.mark.parametrize("fault", [None, "reload", "readback", "engine", "schema"])
def test_complete_cpu_path(monkeypatch, tmp_path, fault):
    import sys
    import types

    m = module()
    mount = tmp_path / "models"
    mount.mkdir()
    assets = {}
    for role in ("target", "draft"):
        folder = mount / role
        folder.mkdir()
        files = {}
        for index in range(10):
            name = "pytorch_model.bin" if index == 0 else f"asset{index}"
            data = f"{role}{index}".encode()
            (folder / name).write_bytes(data)
            files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        assets[role] = {"path": f"/models/{role}", "files": files}
    original_resolve = m.Path.resolve
    monkeypatch.setattr(
        m.Path,
        "resolve",
        lambda p, **kw: mount if str(p) == "/models" else original_resolve(p, **kw),
    )

    def guard(*args):
        if fault == "engine":
            raise ValueError("engine source drift")

    def schema(*args):
        if fault == "schema":
            raise ValueError("weight schema mismatch")
        return {"hot_token_mapping_count": 32000}

    runtime = SimpleNamespace(
        preparation=SimpleNamespace(ROOT=None),
        guard_sources=guard,
        validate_checkpoint=lambda *args: {"valid": True},
        validate_weight_schema=schema,
    )
    baseline = types.ModuleType("modal_eagle3_baseline")
    baseline.source_manifest = lambda *args: {}
    baseline.IMAGE = "image"
    baseline.runtime_module = lambda root: runtime
    monkeypatch.setattr(m, "load_baseline", lambda root: baseline)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=lambda *args, **kwargs: {}))
    monkeypatch.setattr(
        m.importlib.util,
        "find_spec",
        lambda _: SimpleNamespace(origin=str(tmp_path / "sglang/__init__.py")),
    )
    source = tmp_path / "scripts/eagle3_cpu_qualification.py"
    source.parent.mkdir()
    source.write_bytes(b"test source")
    contract = {
        "profile": "pranshu0319",
        "source_files": {
            "scripts/eagle3_cpu_qualification.py": hashlib.sha256(source.read_bytes()).hexdigest()
        },
        "baseline_source_files": {},
        "image": "image",
        "assets": assets,
    }
    sha = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    out = tmp_path / "out"

    def reload():
        if fault == "reload":
            raise OSError("reload failed")
        if fault == "readback":
            (out / "receipt.json").write_text("changed")

    volume = SimpleNamespace(commit=lambda: None, reload=reload)
    if fault:
        with pytest.raises((ValueError, OSError)):
            m.qualify(
                tmp_path,
                out,
                contract,
                expected_contract_sha256=sha,
                volume=volume,
                started=time.monotonic(),
            )
        assert json.loads((out / "failure-override.json").read_text())["status"] == "failed"
    else:
        receipt = m.qualify(
            tmp_path,
            out,
            contract,
            expected_contract_sha256=sha,
            volume=volume,
            started=time.monotonic(),
        )
        assert receipt["gpu_allocated"] is False
        assert receipt["baseline_admission"] is False
        assert not (out / "failure-override.json").exists()
