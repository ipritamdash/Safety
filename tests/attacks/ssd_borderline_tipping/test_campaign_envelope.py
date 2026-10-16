"""Transport validation only: these fixtures make no authentication claims."""

import ast
import base64
import hashlib
import json
from pathlib import Path

import pytest

import ssd_campaign_envelope as codec


def envelope():
    bootstrap = json.dumps(
        {
            "source": {"project": {"root": "/project", "files": []}},
            "models": {
                "base": {"root": "/input/base", "destination": "/base", "files": []},
                "drafter": {"root": "/input/drafter", "destination": "/drafter", "files": []},
            },
        }
    )
    raw = b"retained protobuf bytes"
    encoded = {"base64": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest()}
    bundle = {
        "source": {"inventories": {"project": []}, "modules": {}},
        "models": {"base": {"files": []}, "drafter": {"files": []}},
        "tokenizers": {},
        "templates": {},
        "image": {
            "workspace": "fixture",
            "image_id": "im-test",
            "function_definition_sha256": encoded["sha256"],
        },
        "design": "0" * 64,
    }
    return {
        "schema_version": 1,
        "bootstrap_document_json": bootstrap,
        "bootstrap_document_sha256": hashlib.sha256(bootstrap.encode()).hexdigest(),
        "manifest": {"campaign_id": "test"},
        "config": {"base_path": "/base", "drafter_path": "/drafter"},
        "bundle": bundle,
        "authenticated_binding": {
            "bundle_sha256": codec._digest(bundle),
            "provider_sha256": codec._digest(bundle["image"]),
        },
        "creation_receipt": {
            "sdk_version": "1.5.1",
            "app_id": "ap-test",
            "function_id": "fu-test",
            "image_id": "im-test",
            "definition_id": "de-test",
            **{key: dict(encoded) for key in codec._RECEIPT_BYTES},
        },
        "roots": {"project": "/project", "base": "/base", "drafter": "/drafter"},
        "csv_path": "/data/panel.csv",
        "evidence_directory": "/outputs/test",
        "output_volume": {"name": "evidence", "id": "vo-test", "environment": "main"},
        "shard_id": 0,
        "work_seconds": 2400,
    }


def test_roundtrip_retains_only_primitives():
    value = envelope()
    assert codec.decode_envelope(codec.encode_envelope(value)) == value
    assert type(codec.decode_envelope(codec.encode_envelope(value))["creation_receipt"]) is dict


@pytest.mark.parametrize("field", sorted(codec._FIELDS))
def test_missing_top_level_fields_rejected(field):
    value = envelope()
    del value[field]
    with pytest.raises(ValueError):
        codec.encode_envelope(value)


def test_extra_top_level_field_rejected():
    value = envelope()
    value["execute"] = True
    with pytest.raises(ValueError):
        codec.encode_envelope(value)


@pytest.mark.parametrize(
    "text", ['{"a":1,"a":2}', '{"a":{"b":1,"b":2}}', '{"a":NaN}', '{"a":Infinity}', '{"a":1e999}']
)
def test_ambiguous_json_rejected(text):
    with pytest.raises(ValueError):
        codec.decode_envelope(text)


@pytest.mark.parametrize("bad", [object(), b"pickle", (1, 2), {1: "value"}, float("nan")])
def test_nonprimitive_payload_rejected(bad):
    value = envelope()
    value["manifest"]["bad"] = bad
    with pytest.raises(ValueError):
        codec.encode_envelope(value)


def test_subclass_rejected_without_serialization_hook():
    class Hostile(dict):
        def items(self):
            pytest.fail("custom object method must never run")

    with pytest.raises(ValueError):
        codec.encode_envelope(Hostile(envelope()))


@pytest.mark.parametrize(
    "field,bad",
    [
        ("shard_id", True),
        ("shard_id", -1),
        ("work_seconds", True),
        ("work_seconds", 0),
        ("work_seconds", 2401),
        ("work_seconds", 1.0),
        ("schema_version", True),
        ("csv_path", "/a/../b"),
        ("csv_path", "relative"),
        ("evidence_directory", "/a//b"),
    ],
)
def test_invalid_boundary_values(field, bad):
    value = envelope()
    value[field] = bad
    with pytest.raises(ValueError):
        codec.encode_envelope(value)


@pytest.mark.parametrize("bad", ["!", "YQ", "YR==", "YQ==\n"])
def test_malformed_or_noncanonical_base64(bad):
    value = envelope()
    value["creation_receipt"]["definition_bytes"]["base64"] = bad
    with pytest.raises(ValueError):
        codec.encode_envelope(value)


@pytest.mark.parametrize("bad", ["a", "G" * 64, "A" * 64, 0])
def test_malformed_sha(bad):
    value = envelope()
    value["authenticated_binding"]["bundle_sha256"] = bad
    with pytest.raises(ValueError):
        codec.encode_envelope(value)


def test_changed_receipt_bytes():
    value = envelope()
    value["creation_receipt"]["definition_bytes"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        codec.encode_envelope(value)


def test_nested_bootstrap_duplicates_even_with_matching_hash():
    value = envelope()
    raw = '{"source":{},"source":{},"models":{}}'
    value["bootstrap_document_json"] = raw
    value["bootstrap_document_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    with pytest.raises(ValueError, match="duplicate"):
        codec.encode_envelope(value)


def test_bootstrap_digest_mismatch():
    value = envelope()
    value["bootstrap_document_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        codec.encode_envelope(value)


@pytest.mark.parametrize(
    "field", ["roots", "output_volume", "authenticated_binding", "creation_receipt"]
)
def test_exact_nested_transport_shapes(field):
    value = envelope()
    value[field]["unexpected"] = "value"
    with pytest.raises(ValueError):
        codec.encode_envelope(value)


def test_config_root_mismatch():
    value = envelope()
    value["config"]["base_path"] = "/other"
    with pytest.raises(ValueError, match="differs"):
        codec.encode_envelope(value)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value["authenticated_binding"].update(bundle_sha256="0" * 64),
        lambda value: value["bundle"]["image"].update(image_id="im-other"),
        lambda value: value["roots"].update(project="/other"),
    ],
)
def test_cross_document_claim_mismatch(mutation):
    value = envelope()
    mutation(value)
    with pytest.raises(ValueError):
        codec.encode_envelope(value)


def test_standalone_imports_are_stdlib_only():
    tree = ast.parse(Path(codec.__file__).read_text())
    imports = {
        node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    imports |= {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert imports <= {"base64", "binascii", "hashlib", "json", "math", "re", "pathlib"}
    assert "pickle" not in imports
