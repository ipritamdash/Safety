"""Byte-inventory checks; local fixtures do not authenticate a publisher."""

from __future__ import annotations

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.campaign import digest
from specdec_robustness.attacks.ssd_borderline_tipping.provenance import (
    INVENTORY_ROLES,
    inventory_document,
    verify_frozen_documents,
    verify_inventory,
)


def test_inventory_detects_mutated_and_extra_files(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "a.py").write_text("original")
    document = inventory_document("source", root)
    assert verify_inventory(root=root, expected=document["files"])["files"] == 1
    (root / "a.py").write_text("modified")
    with pytest.raises(ValueError, match="size|content"):
        verify_inventory(root=root, expected=document["files"])
    (root / "a.py").write_text("original")
    (root / "b.py").write_text("new")
    with pytest.raises(ValueError, match="file set"):
        verify_inventory(root=root, expected=document["files"])


def test_snapshot_link_requires_explicit_repository_boundary(tmp_path):
    repo = tmp_path / "repo"
    snapshot = repo / "snapshots" / "revision"
    blobs = repo / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    (blobs / "weight").write_bytes(b"weights")
    (snapshot / "weight.bin").symlink_to("../../blobs/weight")
    with pytest.raises(ValueError, match="escapes"):
        inventory_document("models", snapshot)
    document = inventory_document("models", snapshot, allowed_symlink_root=repo)
    assert verify_inventory(
        root=snapshot, expected=document["files"], allowed_symlink_root=repo
    )["bytes_hashed"] == 7
    (snapshot / "outside").symlink_to(tmp_path / "outside")
    (tmp_path / "outside").write_text("unexpected")
    with pytest.raises(ValueError, match="escapes"):
        inventory_document("models", snapshot, allowed_symlink_root=repo)


def test_documents_must_precede_runtime_and_match_manifest(tmp_path):
    documents, roots = {}, {}
    for role in INVENTORY_ROLES:
        root = tmp_path / role
        root.mkdir()
        (root / "file").write_text(role)
        roots[role] = root
        documents[role] = inventory_document(role, root)
    manifest = {
        "manifest_sha256": "a" * 64,
        "provenance": {f"{role}_sha256": digest(documents[role]) for role in INVENTORY_ROLES},
    }
    receipt = verify_frozen_documents(manifest=manifest, documents=documents, roots=roots)
    assert all(value["verified"] for value in receipt["inventories"].values())
    assert receipt["image_provider_authenticated"] is False
    documents["source"]["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source document"):
        verify_frozen_documents(manifest=manifest, documents=documents, roots=roots)
