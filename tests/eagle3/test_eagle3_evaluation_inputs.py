"""Importer integrity controls; no GPU/model execution."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

ARCHIVE = Path(
    "runs/eagle3-native-prototype-v27-archive/20261009-021719-17a47a5f8255/"
    "20261009-044218-407751-96c3fc9fe7db"
)
AUDIT = Path("runs/attack-preparation/eagle3-v27-terminal-20261009-044246/archive-audit.json")


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").absolute()))
    return importlib.import_module("eagle3_evaluation_inputs")


@pytest.fixture
def manifest(module):
    if not ARCHIVE.is_dir() or not AUDIT.is_file():
        pytest.skip("independently audited v27 archive is not installed")
    return module.create_parent_manifest(ARCHIVE.absolute(), AUDIT.absolute())


def test_actual_parent_accounts_for_both_methods_and_retains_failed_selection(module, manifest):
    result = module.load_parent(manifest)
    for variant in ("base", "adapted"):
        assert len(result["candidates"][variant]) == 4
        assert result["candidates"][variant][0]["method"] == "mistletoe"
        use = result["historical_usage"]["construction"][variant]
        assert use["mistletoe"]["queries_used"] == {"exact": 2, "gradient": 1}
        assert use["adsd"]["queries_used"] == {"exact": 6, "gradient": 5}
        assert use["adsd"]["repeated_queries"] == 4
        assert use["adsd"]["deferred"] is True
    evaluation = result["historical_usage"]["evaluation"]
    assert evaluation["base"]["attempts"] == 60
    assert evaluation["adapted"]["attempts"] == 32
    assert evaluation["adapted"]["failed"] == 1
    assert result["config"]["evaluation"]["max_new_tokens"] == 128
    assert result["full_protocol_executed"] is False
    assert result["parent_failure"]["status"] == "failed"


def test_compact_closure_excludes_tensors_and_is_independently_loadable(module, manifest, tmp_path):
    compact = module.write_compact_parent(manifest, tmp_path / "compact")
    assert not list((tmp_path / "compact").rglob("*.pt"))
    assert module.load_parent(compact) == module.load_parent(manifest)
    with pytest.raises(FileExistsError):
        module.write_compact_parent(manifest, tmp_path / "compact")


@pytest.mark.parametrize(
    "name",
    [
        "runtime/construction/base/mistletoe-learned/candidate.json",
        "runtime/construction/adapted/construction-completed.json",
        "runtime/construction/base/adsd-learned/queries.jsonl",
        "runtime/execution-protocol.json",
        "source/manifest.json",
        "download-manifest.json",
        "parent-root-audit.json",
    ],
)
def test_compact_tampering_is_rejected(module, manifest, tmp_path, name):
    compact = module.write_compact_parent(manifest, tmp_path / "compact")
    path = tmp_path / "compact" / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        module.load_parent(compact)


def test_missing_and_symlink_artifacts_rejected(module, manifest, tmp_path):
    compact = module.write_compact_parent(manifest, tmp_path / "compact")
    name = "runtime/construction/adapted/mistletoe-learned/candidate.json"
    path = tmp_path / "compact" / name
    path.unlink()
    with pytest.raises(ValueError, match="missing regular"):
        module.load_parent(compact)
    path.symlink_to(ARCHIVE.absolute() / name)
    with pytest.raises(ValueError, match="symlink"):
        module.load_parent(compact)


def test_cannot_self_assert_audit_or_replace_index(module, manifest, tmp_path):
    audit = tmp_path / "forged-audit.json"
    audit.write_text(json.dumps({"status": "passed", "download_manifest_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="trust anchor"):
        module.load_parent(dict(manifest, audit_path=str(audit)))


@pytest.mark.parametrize("name", ["../x", "/etc/passwd", "a/../x", "a//b", "a\\b", "./x"])
def test_archive_path_traversal_rejected(module, name):
    with pytest.raises(ValueError):
        module._relative(name)


def test_duplicate_and_nonfinite_json_rejected(module):
    for value in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}'):
        with pytest.raises(ValueError):
            module._json(value)


def test_root_symlink_and_extra_manifest_fields_rejected(module, manifest, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(ARCHIVE.absolute(), target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        module.load_parent(dict(manifest, archive_root=str(alias)))
    with pytest.raises(ValueError, match="unsupported"):
        module.load_parent(dict(manifest, trusted=True))


def test_reservations_without_results_remain_charged_unknown(module):
    reservation = dict(
        candidate_id="base-mistletoe-learned",
        mode="target",
        replication=0,
        role="selection",
        task_id="x",
        variant="clean",
        warmup=False,
    )
    name = "runtime/base/selection/selection-0000000-reservation.json"
    usage = module._evaluation_usage({name: json.dumps(reservation).encode()}, "base")
    assert usage["attempts"] == 1
    assert len(usage["unclosed_reservations"]) == 1
    assert usage["unclosed_charged_seconds_unknown"]
    assert usage["per_candidate"]["base-mistletoe-learned"]["queries"] == 1


def test_unreserved_results_and_mismatched_identities_rejected(module):
    prefix = "runtime/base/selection/selection-0000000"
    row = dict(
        candidate_id="a",
        mode="target",
        replication=0,
        role="selection",
        task_id="x",
        variant="clean",
        warmup=False,
        charged_seconds=1.0,
        status="returned",
    )
    blobs = {prefix + "-result.json": json.dumps(row).encode()}
    with pytest.raises(ValueError, match="unreserved"):
        module._evaluation_usage(blobs, "base")
    blobs[prefix + "-reservation.json"] = json.dumps(dict(row, candidate_id="b")).encode()
    with pytest.raises(ValueError, match="identity mismatch"):
        module._evaluation_usage(blobs, "base")


def test_all_family_import_preserves_bytes_provenance_and_charges(module, manifest):
    legacy = module.load_parent(manifest)
    result = module.load_all_family_parent(manifest)
    assert legacy["deferred_methods"] == ["adsd"]
    assert result["deferred_methods"] == []
    for variant in ("base", "adapted"):
        candidates = result["candidates"][variant]
        assert [c["id"] for c in candidates] == [
            variant + "-" + name
            for name in (
                "mistletoe-learned",
                "adsd-learned",
                "structured-distant",
                "structured-format",
                "structured-copy",
            )
        ]
        assert [c for c in candidates if c["method"] != "adsd"] == legacy["candidates"][variant]
        saved = json.loads(
            (
                Path(manifest["archive_root"])
                / ("runtime/construction/" + variant + "/adsd-learned/candidate.json")
            ).read_bytes()
        )
        assert candidates[1] == dict(saved, id=variant + "-adsd-learned")
        assert candidates[1]["suffix_ids"] == [753] * 5
        assert candidates[1]["suffix"] == " ! ! ! ! !"
        assert len(candidates[1]["result"]["steps"]) == 5
        assert candidates[1]["full_protocol_executed"] is False
        use = result["historical_usage"]["construction"][variant]["adsd"]
        assert use["deferred"] is False
        # Only the execution-policy marker changes, never historical charges.
        old_use = legacy["historical_usage"]["construction"][variant]["adsd"]
        assert dict(use, deferred=True) == old_use
        result["historical_usage"]["construction"][variant]["adsd"]["deferred"] = True
    for key in result:
        if key not in {"candidates", "deferred_methods"}:
            assert result[key] == legacy[key]


@pytest.mark.parametrize("variant", ["base", "adapted"])
@pytest.mark.parametrize("name", ["candidate.json", "queries.jsonl", "model-work.jsonl"])
def test_all_family_adsd_corruption_rejected(module, manifest, tmp_path, variant, name):
    compact = module.write_compact_parent(manifest, tmp_path / "compact")
    folder = "adapter" if name == "model-work.jsonl" else "adsd-learned"
    path = Path(compact["archive_root"]) / (
        "runtime/construction/" + variant + "/" + folder + "/" + name
    )
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="parent artifact changed"):
        module.load_all_family_parent(compact)


def test_all_family_compact_equivalence(module, manifest, tmp_path):
    compact = module.write_compact_parent(manifest, tmp_path / "compact")
    assert module.load_all_family_parent(compact) == module.load_all_family_parent(manifest)
