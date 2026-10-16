"""Offline graph checks do not qualify provider bytes or allocate a worker."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.image_recipe import (
    ENTRY_FILES,
    ENTRY_ROOT,
    FileDigest,
    FrozenTree,
    build_candidate_image,
)


@pytest.fixture
def recipe(tmp_path):
    def tree(name, remote, names):
        root = tmp_path / name
        root.mkdir()
        entries = []
        for filename in sorted(names):
            raw = filename.encode()
            (root / filename).write_bytes(raw)
            entries.append(FileDigest(filename, len(raw), hashlib.sha256(raw).hexdigest()))
        return FrozenTree(root.resolve(), remote, tuple(entries))

    return dict(
        dependency_base="registry.example/runtime@sha256:" + "a" * 64,
        entry=tree("entry", ENTRY_ROOT, ENTRY_FILES),
        project=tree("project", "/opt/safety/src", {"project.py"}),
        ssd=tree("ssd", "/opt/ssd", {"decoder.py"}),
        data=tree("data", "/opt/safety/datasets", {"panel.csv"}),
    )


def recording_sdk():
    calls = []

    class Image:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            calls.append(("from_registry", args, kwargs))
            return cls()

        def __getattr__(self, name):
            assert name in {"add_local_dir", "env", "workdir"}

            def record(*args, **kwargs):
                calls.append((name, args, kwargs))
                return self

            return record

    return SimpleNamespace(__version__="1.5.1", Image=Image), calls


def test_every_tree_is_baked_and_only_entry_on_import_path(recipe):
    sdk, calls = recording_sdk()
    build_candidate_image(sdk, **recipe)
    assert [name for name, _, _ in calls] == [
        "from_registry",
        *(["add_local_dir"] * 4),
        "env",
        "workdir",
    ]
    assert all(kwargs == {"copy": True} for _, _, kwargs in calls[1:5])
    assert calls[-2][1] == ({"PYTHONPATH": ENTRY_ROOT, "PYTHONDONTWRITEBYTECODE": "1"},)
    assert calls[-1][1] == (ENTRY_ROOT,)


@pytest.mark.parametrize(
    "defect",
    ["changed", "extra", "missing", "symlink", "overlap", "output", "tag", "entry", "traversal"],
)
def test_bad_inputs_rejected_before_sdk_graph(recipe, defect):
    project = recipe["project"]
    if defect == "changed":
        (project.local_root / "project.py").write_text("changed")
    elif defect == "extra":
        (project.local_root / ".unexpected").write_text("extra")
    elif defect == "missing":
        (project.local_root / "project.py").unlink()
    elif defect == "symlink":
        (project.local_root / "link").symlink_to("project.py")
    elif defect in {"overlap", "output", "traversal"}:
        remote = {
            "overlap": ENTRY_ROOT + "/shadow",
            "output": "/outputs/data",
            "traversal": "/opt/../tmp",
        }[defect]
        recipe["project"] = replace(project, remote_root=remote)
    elif defect == "tag":
        recipe["dependency_base"] = "registry.example/runtime:latest"
    elif defect == "entry":
        recipe["entry"] = replace(recipe["entry"], files=recipe["entry"].files[:-1])
    sdk, calls = recording_sdk()
    with pytest.raises(ValueError):
        build_candidate_image(sdk, **recipe)
    assert calls == []


def test_real_sdk_lazy_graph_has_no_startup_mounts(recipe, monkeypatch):
    import socket

    modal = pytest.importorskip("modal")
    if modal.__version__ != "1.5.1":
        pytest.skip("requires pinned Modal 1.5.1")

    def forbidden(*args, **kwargs):
        raise AssertionError("allocation-free recipe attempted network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    image = build_candidate_image(modal, **recipe)
    assert not image.is_hydrated
    assert not image._mount_layers
