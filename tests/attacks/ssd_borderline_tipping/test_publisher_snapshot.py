"""Synthetic publisher fixtures: no network, providers or model imports."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.publisher_snapshot import (
    verify_publisher_snapshot,
)

REPOSITORY = "publisher/model"
REVISION = "a" * 40


def sha(data):
    return hashlib.sha256(data).hexdigest()


def entry(name, payload, *, lfs=False):
    result = {
        "rfilename": name,
        "size": len(payload),
        "blobId": hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest(),
    }
    if lfs:
        # LFS Git blob identifies the pointer, not the checkpoint payload.
        result["blobId"] = "b" * 40
        result["lfs"] = {"sha256": sha(payload), "size": len(payload)}
    return result


def metadata(entries):
    return json.dumps({"id": REPOSITORY, "sha": REVISION, "siblings": entries}).encode()


@pytest.fixture
def snapshot(tmp_path):
    payloads = {"config.json": b"{}", "sub/model.safetensors": b"model fixture"}
    entries = []
    for name, payload in payloads.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        entries.append(entry(name, payload, lfs=name.endswith("safetensors")))
    raw = metadata(entries)
    return {
        "metadata_bytes": raw,
        "metadata_sha256": sha(raw),
        "repository": REPOSITORY,
        "revision": REVISION,
        "snapshot_root": tmp_path,
    }


def change_metadata(snapshot, mutate):
    value = json.loads(snapshot["metadata_bytes"])
    mutate(value)
    raw = json.dumps(value).encode()
    return {**snapshot, "metadata_bytes": raw, "metadata_sha256": sha(raw)}


def test_complete_git_and_lfs_inventory(snapshot):
    result = verify_publisher_snapshot(**snapshot)
    assert result == {
        "repository": REPOSITORY,
        "revision": REVISION,
        "files": [
            {"path": "config.json", "size": 2, "sha256": sha(b"{}")},
            {"path": "sub/model.safetensors", "size": 13, "sha256": sha(b"model fixture")},
        ],
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("repository", "wrong/model"),
        ("revision", "c" * 40),
        ("revision", "main"),
        ("metadata_sha256", "d" * 64),
        ("metadata_bytes", b"{}"),
    ],
)
def test_independent_identity_and_metadata_bindings(snapshot, key, value):
    with pytest.raises(ValueError):
        verify_publisher_snapshot(**{**snapshot, key: value})


@pytest.mark.parametrize(
    "index,key,value",
    [
        (0, "blobId", "c" * 40),
        (0, "blobId", "main"),
        (0, "size", True),
        (0, "size", -1),
        (0, "size", 3),
        (1, "lfs", {"sha256": "c" * 64, "size": 13}),
        (1, "lfs", {"sha256": "c" * 64, "size": True}),
        (1, "lfs", {"sha256": "not a digest", "size": 13}),
        (1, "lfs", None),
    ],
)
def test_invalid_publisher_extent_and_digests(snapshot, index, key, value):
    changed = change_metadata(snapshot, lambda doc: doc["siblings"][index].update({key: value}))
    with pytest.raises(ValueError):
        verify_publisher_snapshot(**changed)


@pytest.mark.parametrize(
    "name", ["../x", "/x", "a//b", "a/./b", "a/../b", "a\\b", "", ".", "a/", "a\0b"]
)
def test_invalid_publisher_paths(snapshot, name):
    changed = change_metadata(snapshot, lambda doc: doc["siblings"][0].update(rfilename=name))
    with pytest.raises(ValueError, match="path"):
        verify_publisher_snapshot(**changed)


def test_duplicate_files_and_json_keys(snapshot):
    changed = change_metadata(snapshot, lambda doc: doc["siblings"].append(doc["siblings"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        verify_publisher_snapshot(**changed)
    raw = b'{"id":"publisher/model","id":"publisher/model"}'
    with pytest.raises(ValueError, match="duplicate"):
        verify_publisher_snapshot(
            **{**snapshot, "metadata_bytes": raw, "metadata_sha256": sha(raw)}
        )


def test_publisher_file_directory_collision(snapshot):
    changed = change_metadata(snapshot, lambda doc: doc["siblings"].append(entry("sub", b"x")))
    with pytest.raises(ValueError, match="collision"):
        verify_publisher_snapshot(**changed)


@pytest.mark.parametrize("change", ["extra", "missing", "git_bytes", "lfs_bytes", "fifo"])
def test_snapshot_changes_fail(snapshot, change):
    root = snapshot["snapshot_root"]
    if change == "extra":
        (root / "extra").write_bytes(b"x")
    elif change == "missing":
        (root / "config.json").unlink()
    elif change == "git_bytes":
        (root / "config.json").write_bytes(b"[]")
    elif change == "lfs_bytes":
        (root / "sub/model.safetensors").write_bytes(b"changed bytes")
    else:
        os.mkfifo(root / "fifo")
    with pytest.raises(ValueError):
        verify_publisher_snapshot(**snapshot)


def test_worker_rehashed_metadata_cannot_replace_independent_expectation(snapshot):
    (snapshot["snapshot_root"] / "config.json").write_bytes(b"[]")
    changed = change_metadata(
        snapshot, lambda doc: doc["siblings"].__setitem__(0, entry("config.json", b"[]"))
    )
    changed["metadata_sha256"] = snapshot["metadata_sha256"]
    with pytest.raises(ValueError, match="independently frozen"):
        verify_publisher_snapshot(**changed)


@pytest.mark.parametrize("kind", ["internal", "escape", "dangling", "directory"])
def test_symlink_boundaries(snapshot, tmp_path, kind):
    root = snapshot["snapshot_root"]
    original = root / "config.json"
    original.unlink()
    allowed = root / "cache"
    allowed.mkdir()
    stage = allowed / "snapshots" / REVISION
    stage.mkdir(parents=True)
    (stage / "sub").mkdir()
    (stage / "sub/model.safetensors").write_bytes(b"model fixture")
    (allowed / "blobs").mkdir()
    target = allowed / "blobs/config"
    target.write_bytes(b"{}")
    if kind == "escape":
        target = tmp_path / "outside"
        target.write_bytes(b"{}")
    elif kind == "dangling":
        target = allowed / "missing"
    elif kind == "directory":
        target = allowed / "blobs"
    (stage / "config.json").symlink_to(target)
    args = {**snapshot, "snapshot_root": stage, "allowed_symlink_root": allowed}
    if kind == "internal":
        assert verify_publisher_snapshot(**args)["files"][0]["sha256"] == sha(b"{}")
        with pytest.raises(ValueError, match="escapes"):
            verify_publisher_snapshot(**{**args, "allowed_symlink_root": None})
    else:
        with pytest.raises((ValueError, FileNotFoundError)):
            verify_publisher_snapshot(**args)


def test_import_does_not_load_optional_runtimes():
    code = (
        "import sys; "
        "import specdec_robustness.attacks.ssd_borderline_tipping.publisher_snapshot; "
        "assert not {'torch','modal','transformers','huggingface_hub'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def subset_snapshot(snapshot):
    document = json.loads(snapshot["metadata_bytes"])
    exclusions = {
        "README.md": "Publisher documentation; not a Transformers loader input",
        ".gitattributes": "Git configuration; not a loader input",
        "original/consolidated.00.pth": "Alternate checkpoint; loader uses safetensors",
        "training_args.bin": "Saved training arguments; not consumed by inference loader",
    }
    selected = [value["rfilename"] for value in document["siblings"]]
    document["siblings"].extend(entry(name, b"unused") for name in exclusions)
    raw = json.dumps(document).encode()
    return {
        **snapshot,
        "metadata_bytes": raw,
        "metadata_sha256": sha(raw),
        "frozen_files": selected,
        "excluded_files": exclusions,
    }


def test_explicit_frozen_loader_selection_does_not_require_original_checkpoint(snapshot):
    args = subset_snapshot(snapshot)
    assert verify_publisher_snapshot(**args) == verify_publisher_snapshot(**snapshot)
    with pytest.raises(ValueError, match="file set"):
        verify_publisher_snapshot(**{**args, "frozen_files": None, "excluded_files": None})
    (snapshot["snapshot_root"] / "README.md").write_bytes(b"unused")
    with pytest.raises(ValueError, match="file set"):
        verify_publisher_snapshot(**args)


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "overlap", "unknown", "blank", "loader"]
)
def test_subset_requires_exact_documented_partition(snapshot, change):
    args = subset_snapshot(snapshot)
    if change == "missing":
        del args["excluded_files"]["README.md"]
    elif change == "duplicate":
        args["frozen_files"].append("config.json")
    elif change == "overlap":
        args["frozen_files"].append("README.md")
    elif change == "unknown":
        args["excluded_files"]["LICENSE"] = "documentation"
    elif change == "blank":
        args["excluded_files"]["README.md"] = " "
    else:
        args["frozen_files"].remove("config.json")
        args["excluded_files"]["config.json"] = "invented excuse to omit loader input"
    with pytest.raises(ValueError):
        verify_publisher_snapshot(**args)


@pytest.mark.parametrize(
    "name",
    [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "added_tokens.json",
        "model.safetensors",
        "custom_model.py",
    ],
)
def test_loader_inputs_cannot_be_excluded(snapshot, name):
    args = subset_snapshot(snapshot)
    document = json.loads(args["metadata_bytes"])
    document["siblings"].append(entry(name, b"loader input"))
    args["metadata_bytes"] = json.dumps(document).encode()
    args["metadata_sha256"] = sha(args["metadata_bytes"])
    args["excluded_files"][name] = "claimed unused"
    with pytest.raises(ValueError, match="loader input"):
        verify_publisher_snapshot(**args)


@pytest.mark.parametrize("shard", ["sub/model.safetensors", "original/consolidated.00.pth"])
def test_weight_index_cannot_reference_excluded_alternate_checkpoint(snapshot, shard):
    args = subset_snapshot(snapshot)
    document = json.loads(args["metadata_bytes"])
    name = "model.safetensors.index.json"
    data = json.dumps({"weight_map": {"layer.weight": shard}}).encode()
    document["siblings"].append(entry(name, data))
    args["metadata_bytes"] = json.dumps(document).encode()
    args["metadata_sha256"] = sha(args["metadata_bytes"])
    args["frozen_files"].append(name)
    (snapshot["snapshot_root"] / name).write_bytes(data)
    if shard.startswith("original/"):
        with pytest.raises(ValueError, match="omitted publisher shard"):
            verify_publisher_snapshot(**args)
    else:
        assert len(verify_publisher_snapshot(**args)["files"]) == 3
