"""Build preparation is allocation-free and does not claim a locked resolution."""

import json
import socket
import subprocess
import sys

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.image_dependency_base import (
    DISTRIBUTION_INVENTORY_CODE,
    write_dependency_build_context,
)


def test_context_is_pinned_and_retains_resolution_evidence(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("allocation or command during preparation")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    target = tmp_path / "context"
    base = "python@sha256:" + "a" * 64
    receipt = write_dependency_build_context(target, python_base=base)
    assert receipt["status"] == "prepared-only"
    dockerfile = (target / "Dockerfile").read_text()
    assert "FROM --platform=linux/amd64 " + base in dockerfile
    assert "--report /opt/dependency-build/pip-report.json" in dockerfile
    assert "pip check" in dockerfile
    assert "distributions.json" in dockerfile
    assert (target / "inventory.py").read_text() == DISTRIBUTION_INVENTORY_CODE
    assert "numpy>=1.24,<3" in (target / "requirements.resolve.txt").read_text()
    with pytest.raises(FileExistsError):
        write_dependency_build_context(target, python_base=base)


def test_reject_tag_before_writing(tmp_path):
    target = tmp_path / "context"
    with pytest.raises(ValueError, match="digest"):
        write_dependency_build_context(target, python_base="python:3.12-slim")
    assert not target.exists()


def test_inventory_script_ignores_injected_pythonpath(tmp_path):
    (tmp_path / "importlib.py").write_text("raise RuntimeError('shadowed')")
    import os

    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-I", "-c", DISTRIBUTION_INVENTORY_CODE],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    inventory = json.loads(result.stdout)
    assert isinstance(inventory, dict)
    assert "pytest" in inventory


def test_native_modal_graph_requires_no_docker_or_network(tmp_path, monkeypatch):
    import hashlib

    from specdec_robustness.attacks.ssd_borderline_tipping.image_dependency_base import (
        build_native_candidate_image,
    )
    from specdec_robustness.attacks.ssd_borderline_tipping.image_recipe import (
        ENTRY_FILES,
        ENTRY_ROOT,
        FileDigest,
        FrozenTree,
    )

    modal = pytest.importorskip("modal")

    def tree(name, remote, names):
        root = tmp_path / name
        root.mkdir()
        files = []
        for name in names:
            raw = name.encode()
            (root / name).write_bytes(raw)
            files.append(FileDigest(name, len(raw), hashlib.sha256(raw).hexdigest()))
        return FrozenTree(root, remote, tuple(files))

    kwargs = dict(
        entry=tree("entry", ENTRY_ROOT, ENTRY_FILES),
        project=tree("project", "/opt/project", ["module.py"]),
        ssd=tree("ssd", "/opt/ssd", ["module.py"]),
        data=tree("data", "/opt/data", ["panel.csv"]),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("network or subprocess during lazy native graph build")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    image = build_native_candidate_image(modal, **kwargs)
    assert not image.is_hydrated
    assert not image._mount_layers
    (kwargs["project"].local_root / "module.py").write_text("drift")
    with pytest.raises(ValueError, match="source bytes"):
        build_native_candidate_image(modal, **kwargs)
