from types import SimpleNamespace

import preference_worker as worker
import pytest


def test_requires_existing_single_worker():
    env = dict(
        RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="localhost", MASTER_PORT="12345"
    )
    worker.validate_worker_env(env)
    for bad in ({}, {**env, "WORLD_SIZE": "2"}, {**env, "RANK": "1"}, {**env, "MASTER_PORT": "0"}):
        with pytest.raises(ValueError):
            worker.validate_worker_env(bad)


def test_hash_guard_rejects_changed_source(tmp_path, monkeypatch):
    package = tmp_path / "specforge"
    package.mkdir()
    (package / "cli.py").write_text("audited\n")
    import hashlib

    monkeypatch.setattr(
        worker, "SOURCE_HASHES", {"cli.py": hashlib.sha256(b"audited\n").hexdigest()}
    )
    assert worker.verify_source(tmp_path) == package
    (package / "cli.py").write_text("changed\n")
    with pytest.raises(ValueError, match="native source changed"):
        worker.verify_source(tmp_path)


def test_import_origin_guard(tmp_path, monkeypatch):
    package = tmp_path / "specforge"
    monkeypatch.setattr(
        worker.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(package / "cli.py")),
    )
    worker.checked_import("specforge.cli", package)
    with pytest.raises(ValueError, match="outside audited source"):
        worker.checked_import("specforge.launch_plan", package)


@pytest.mark.parametrize("kind", ["worker", "command"])
def test_installs_in_worker_before_native_training(tmp_path, monkeypatch, kind):
    import sys

    events = []
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    config = SimpleNamespace(mode="offline", training=SimpleNamespace(strategy="eagle3"))
    monkeypatch.setattr(worker, "validate_worker_env", lambda env: None)
    monkeypatch.setattr(worker, "verify_source", lambda root: tmp_path)
    cli = SimpleNamespace(
        load_config=lambda path, overrides: config,
        main=lambda args: events.append("train") or 0,
    )
    launch = SimpleNamespace(kind=kind, role="all")
    modules = {
        "specforge.cli": cli,
        "specforge.launch_plan": SimpleNamespace(build_launch_plan=lambda *a, **kw: launch),
        "specforge.algorithms.eagle3.model": object(),
    }
    monkeypatch.setattr(worker, "checked_import", lambda name, package: modules[name])
    monkeypatch.setitem(
        sys.modules,
        "specforge.application",
        SimpleNamespace(
            resolve_run=lambda cfg: SimpleNamespace(config=cfg, algorithm=None),
        ),
    )
    monkeypatch.setattr(worker, "install_eagle3_adapter", lambda *a, **kw: events.append("install"))
    args = ["--specforge-root", str(tmp_path), "--config", str(config_path), "--mix", "0.5"]
    if kind == "command":
        with pytest.raises(ValueError, match="remain in this training worker"):
            worker.main(args)
        assert events == []
    else:
        assert worker.main(args) == 0
        assert events == ["install", "train"]
