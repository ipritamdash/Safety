"""Standalone stdlib-only JSON transport validation; NOT execution authorization.

Pass the encoded plain string across the future worker boundary, never project
objects. Decoding constructs only built-in JSON values and performs no imports
of project code, pickle loading, filesystem access or provider operations.

Digests here detect inconsistent bytes, not authenticity. The trusted host must
independently authenticate bootstrap, bundle, provider and transport provenance.
The authenticated_binding field carries claims, not proof. Full campaign and
bootstrap semantics remain the responsibility of verified post-bootstrap code.
The standalone worker uses this codec. Host submission and image qualification
remain unfinished.
"""

import base64
import binascii
import hashlib
import json
import math
import re
from pathlib import PurePosixPath

_FIELDS = {
    "schema_version",
    "bootstrap_document_json",
    "bootstrap_document_sha256",
    "manifest",
    "config",
    "bundle",
    "authenticated_binding",
    "creation_receipt",
    "roots",
    "csv_path",
    "output_volume",
    "evidence_directory",
    "shard_id",
    "work_seconds",
}
_RECEIPT_TEXT = {"sdk_version", "app_id", "function_id", "image_id", "definition_id"}
_RECEIPT_BYTES = {
    "request_bytes",
    "response_bytes",
    "definition_bytes",
    "precreate_request_bytes",
    "precreate_response_bytes",
}


def _object(value, fields, label):
    if type(value) is not dict or set(value) != fields:
        raise ValueError(label + " must have exactly the required fields")


def _sha(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("canonical lowercase SHA-256 required")


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def _primitive(value, depth=0):
    if depth > 100:
        raise ValueError("JSON nesting limit exceeded")
    kind = type(value)
    if kind in (str, int, bool, type(None)):
        return
    if kind is float and math.isfinite(value):
        return
    if kind is list:
        for item in value:
            _primitive(item, depth + 1)
        return
    if kind is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("plain string JSON keys required")
            _primitive(item, depth + 1)
            if key == "sha256" or key.endswith("_sha256"):
                _sha(item)
        return
    raise ValueError("only plain finite JSON primitives are permitted")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def _constant(value):
    raise ValueError("nonfinite JSON constant: " + value)


def _loads(document):
    if type(document) is not str:
        raise ValueError("plain JSON string required")
    try:
        value = json.loads(document, object_pairs_hook=_pairs, parse_constant=_constant)
        _primitive(value)
        return value
    except (RecursionError, UnicodeError) as error:
        raise ValueError("invalid JSON encoding or nesting") from error


def _text(value):
    if type(value) is not str or not value or "\x00" in value:
        raise ValueError("nonempty NUL-free string required")


def _path(value):
    _text(value)
    path = PurePosixPath(value)
    if (
        not path.is_absolute()
        or path.as_posix() != value
        or ".." in path.parts
        or value.startswith("//")
    ):
        raise ValueError("canonical absolute POSIX path required")


def _validate(value):
    _primitive(value)
    _object(value, _FIELDS, "envelope")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("unsupported envelope schema")
    document = value["bootstrap_document_json"]
    bootstrap = _loads(document)
    _object(bootstrap, {"source", "models"}, "bootstrap document")
    if type(bootstrap["source"]) is not dict or type(bootstrap["models"]) is not dict:
        raise ValueError("bootstrap source and models must be JSON objects")
    if hashlib.sha256(document.encode("utf-8")).hexdigest() != value["bootstrap_document_sha256"]:
        raise ValueError("bootstrap document digest mismatch")
    for field in ("manifest", "config", "bundle", "roots"):
        if type(value[field]) is not dict or not value[field]:
            raise ValueError(field + " must be a nonempty JSON object")
    _object(value["authenticated_binding"], {"bundle_sha256", "provider_sha256"}, "binding claims")
    # These values are transported claims. Matching them does not authenticate them.
    bundle = value["bundle"]
    _object(bundle, {"source", "models", "tokenizers", "templates", "image", "design"}, "bundle")
    if type(bundle["models"]) is not dict or set(bundle["models"]) != {"base", "drafter"}:
        raise ValueError("both bundle model inventories required")
    source = bundle["source"]
    _object(source, {"inventories", "modules"}, "source")
    if type(source["inventories"]) is not dict or not source["inventories"]:
        raise ValueError("source inventories required")
    if {"base", "drafter"} & set(source["inventories"]):
        raise ValueError("reserved source root name")
    _object(value["roots"], set(source["inventories"]) | {"base", "drafter"}, "roots")
    for path in [*value["roots"].values(), value["csv_path"], value["evidence_directory"]]:
        _path(path)
    for role in ("base", "drafter"):
        if value["config"].get(role + "_path") != value["roots"][role]:
            raise ValueError("configured model path differs from root")
        model = bootstrap["models"].get(role)
        if type(model) is not dict or model.get("destination") != value["roots"][role]:
            raise ValueError("private model destination differs from verified root")
        if type(bundle["models"][role]) is not dict or "files" not in bundle["models"][role]:
            raise ValueError("bundle model inventory required")
    if set(bootstrap["source"]) != set(source["inventories"]):
        raise ValueError("bootstrap source roots differ from bundle")
    for key, root in bootstrap["source"].items():
        if type(root) is not dict or root.get("root") != value["roots"][key]:
            raise ValueError("bootstrap source path differs from verified root")
        if root.get("files") != source["inventories"][key]:
            raise ValueError("bootstrap source inventory differs from bundle")
    if set(bootstrap["models"]) != {"base", "drafter"}:
        raise ValueError("both bootstrap model roots required")
    for role in ("base", "drafter"):
        if bootstrap["models"][role].get("files") != bundle["models"][role]["files"]:
            raise ValueError("bootstrap model inventory differs from bundle")
    binding = value["authenticated_binding"]
    if binding["bundle_sha256"] != _digest(bundle) or binding["provider_sha256"] != _digest(
        bundle["image"]
    ):
        raise ValueError("binding claims differ from envelope bundle")
    _object(value["output_volume"], {"name", "id", "environment"}, "output volume")
    for item in value["output_volume"].values():
        _text(item)
    if not value["output_volume"]["id"].startswith("vo-"):
        raise ValueError("provider volume ID required")
    receipt = value["creation_receipt"]
    _object(receipt, _RECEIPT_TEXT | _RECEIPT_BYTES, "creation receipt")
    for field in _RECEIPT_TEXT:
        _text(receipt[field])
    for field in _RECEIPT_BYTES:
        encoded = receipt[field]
        _object(encoded, {"base64", "sha256"}, "receipt bytes")
        _text(encoded["base64"])
        try:
            raw = base64.b64decode(encoded["base64"], validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("invalid base64 receipt bytes") from error
        if base64.b64encode(raw).decode("ascii") != encoded["base64"]:
            raise ValueError("noncanonical base64 receipt bytes")
        if hashlib.sha256(raw).hexdigest() != encoded["sha256"]:
            raise ValueError("receipt byte digest mismatch")
    image = bundle["image"]
    if (
        type(image) is not dict
        or image.get("image_id") != receipt["image_id"]
        or image.get("function_definition_sha256") != receipt["definition_bytes"]["sha256"]
    ):
        raise ValueError("provider image claims differ from creation receipt")
    if type(value["shard_id"]) is not int or value["shard_id"] < 0:
        raise ValueError("nonnegative integer shard ID required")
    if type(value["work_seconds"]) is not int or not 1 <= value["work_seconds"] <= 2400:
        raise ValueError("integer work budget within 1..2400 required")


def encode_envelope(value: dict) -> str:
    """Validate exact built-in values, then encode without custom serializers."""
    _validate(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def decode_envelope(document: str) -> dict:
    """Validate and return primitives only; never construct trusted bindings."""
    value = _loads(document)
    _validate(value)
    return value
