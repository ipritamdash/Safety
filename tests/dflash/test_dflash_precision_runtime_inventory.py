"""CPU inventory lifecycle fixtures, explicitly not actual image/package evidence."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import dflash_precision_runtime_inventory as inventory
import pytest


@pytest.fixture
def installed(tmp_path, monkeypatch):
    package = tmp_path / "triton"
    package.mkdir()
    (package / "__init__.py").write_text("original package source\n")
    (package / "compiler.py").write_text("original compiler source\n")
    (package / "kernel.so").write_bytes(b"fixture compiled binary")
    (package / "ptxas").write_bytes(b"fixture assembler binary")
    torch_file = tmp_path / "torch.py"
    torch_file.write_text("fixture torch source\n")
    modules = {
        name: SimpleNamespace(__file__=str(package / "compiler.py"))
        for name in inventory.IDENTITY_SOURCES
    }
    modules["torch"] = SimpleNamespace(
        __file__=str(torch_file),
        __version__="fixture-torch",
        version=SimpleNamespace(git_version="fixture-git", cuda="fixture-cuda"),
    )
    modules["triton"] = SimpleNamespace(
        __file__=str(package / "__init__.py"), __version__="fixture-triton"
    )
    monkeypatch.setattr(inventory.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(
        inventory.importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(read_text=lambda kind: f"fixture {name} {kind}\n"),
    )
    return package


def test_inventory_records_complete_source_and_compiler_byte_scope(tmp_path, installed):
    output = tmp_path / "out"
    result = inventory.collect(output)
    assert result["status"] == "collected_pending_independent_audit"
    assert result["source_files"] == 2
    assert result["cuda_api_called"] is False
    assert result["native_lowering_verified"] is False
    identity = json.loads((output / "runtime-identity.json").read_bytes())
    assert set(identity["sources"]) == set(inventory.IDENTITY_SOURCES)
    rows = json.loads((output / "triton-package-byte-inventory.json").read_bytes())
    assert rows["kernel.so"]["retained"] is False
    assert rows["compiler.py"]["retained"] is True
    assert rows["ptxas"]["retained"] is False
    assert set(rows) == {"__init__.py", "compiler.py", "kernel.so", "ptxas"}
    assert not (output / "failure-override.json").exists()


def test_inventory_rejects_symlink_and_preserves_failure(tmp_path, installed):
    (installed / "extra.py").symlink_to(installed / "compiler.py")
    with pytest.raises(ValueError, match="symlink"):
        inventory.collect(tmp_path / "out")
    failure = json.loads((tmp_path / "out/failure-override.json").read_bytes())
    assert failure["status"] == "failed"


def test_timeout_stops_collection_and_retains_override(tmp_path, installed, monkeypatch):
    times = iter([0, 121])
    monkeypatch.setattr(inventory.time, "monotonic", lambda: next(times))
    with pytest.raises(TimeoutError, match="deadline"):
        inventory.collect(tmp_path / "out")
    failure = json.loads((tmp_path / "out/failure-override.json").read_bytes())
    assert failure["status"] == "failed"
    assert failure["model_loaded"] is False


def test_import_failure_not_replaced_by_cleanup(tmp_path, monkeypatch):
    primary = ImportError("primary missing runtime")

    def fail(name):
        raise primary

    monkeypatch.setattr(inventory.importlib, "import_module", fail)
    monkeypatch.setattr(inventory.gc, "collect", lambda: (_ for _ in ()).throw(OSError("cleanup")))
    with pytest.raises(ImportError) as caught:
        inventory.collect(tmp_path / "out")
    assert caught.value is primary
    assert "cleanup" in primary.__notes__[-1]
    assert json.loads((tmp_path / "out/failure-override.json").read_bytes())["status"] == "failed"


def test_import_has_no_runtime_or_platform_imports():
    script = Path(inventory.__file__)
    code = """
import importlib.util, sys
class Reject:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'torch', 'triton', 'modal', 'transformers'}:
            raise RuntimeError('forbidden runtime import ' + name)
sys.meta_path.insert(0, Reject())
spec = importlib.util.spec_from_file_location('inventory_no_activity', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
"""
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code, str(script)], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), 0, -1, 121, True])
def test_work_limit_before_output(tmp_path, seconds):
    with pytest.raises(ValueError):
        inventory.collect(tmp_path / "out", work_seconds=seconds)
    assert not (tmp_path / "out").exists()
