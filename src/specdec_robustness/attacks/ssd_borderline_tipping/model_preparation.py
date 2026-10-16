"""Local model-byte preparation, not publisher authentication or launch admission.

Expected metadata digests, repository identities and revisions must be frozen
independently of the snapshots. This utility performs no network operations,
downloads, model imports or provider allocations. A receipt records verification
at preparation time; callers must reverify before consuming mutable snapshots.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .campaign import digest
from .publisher_snapshot import verify_publisher_snapshot


@dataclass(frozen=True)
class ModelPreparationInput:
    metadata_path: Path
    metadata_sha256: str
    repository: str
    revision: str
    snapshot_root: Path
    allowed_symlink_root: Path | None = None
    frozen_files: list[str] | None = None
    excluded_files: dict[str, str] | None = None


def prepare_models(
    *, inputs: dict[str, ModelPreparationInput], output_path: Path
) -> dict:
    """Verify both existing snapshots and exclusively fsync a self-contained receipt.

    Retained raw publisher metadata permits later independent re-verification;
    its hash alone does not authenticate the publisher. Local paths are locators,
    not portable model artifacts. Output parents must already exist. Refuse an
    output inside either snapshot/cache tree so publication cannot change inputs.
    """
    if set(inputs) != {"base", "drafter"}:
        raise ValueError("exact base and drafter preparation inputs required")
    output = output_path.absolute()
    parent = output.parent.resolve(strict=True)
    output = parent / output.name
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    retained = {}
    models = {}
    for role in ("base", "drafter"):
        item = inputs[role]
        root = item.snapshot_root.resolve(strict=True)
        allowed = (item.allowed_symlink_root or root).resolve(strict=True)
        if output.is_relative_to(root) or output.is_relative_to(allowed):
            raise ValueError("receipt must be outside model input trees")
        metadata_path = item.metadata_path.resolve(strict=True)
        raw = metadata_path.read_bytes()
        models[role] = verify_publisher_snapshot(
            metadata_bytes=raw,
            metadata_sha256=item.metadata_sha256,
            repository=item.repository,
            revision=item.revision,
            snapshot_root=root,
            allowed_symlink_root=allowed,
            frozen_files=item.frozen_files,
            excluded_files=item.excluded_files,
        )
        retained[role] = {
            "metadata_path": str(metadata_path),
            "metadata_base64": base64.b64encode(raw).decode("ascii"),
            "metadata_sha256": item.metadata_sha256,
            "repository": item.repository,
            "revision": item.revision,
            "snapshot_root": str(root),
            "allowed_symlink_root": str(allowed),
            "frozen_files": item.frozen_files,
            "excluded_files": item.excluded_files,
        }
    receipt = {
        "schema_version": 1,
        "kind": "ssd_tipping_model_preparation",
        "status": "model-bytes-verified-only",
        "launch_ready": False,
        "publisher_authenticated": False,
        "models": models,
        "models_sha256": digest(models),
        "publisher_inputs": retained,
        "unfinished": [
            "independent publisher authentication",
            "source, tokenizer and rendered-template bundle preparation",
            "provider image qualification and model-volume staging",
            "live activity and spending admission",
        ],
    }
    receipt["receipt_sha256"] = digest(receipt)
    # Exclusive open also closes the race after the early existence check.
    with output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    directory_fd = os.open(parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return receipt


def load_preparation_config(path: Path) -> tuple[dict[str, ModelPreparationInput], Path]:
    """Read strict JSON; every relative path is relative to the resolved config file.

    Schema: {schema_version: 1, inputs: {base: {...}, drafter: {...}},
    output_path: "receipt.json"}. Each role uses ModelPreparationInput fields.
    No environment-variable or home-directory expansion is performed.
    """
    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate configuration field")
            value[key] = item
        return value

    def invalid_constant(_value):
        raise ValueError("non-JSON configuration constant")

    config_path = path.resolve(strict=True)
    document = json.loads(
        config_path.read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=invalid_constant,
    )
    if (
        type(document) is not dict
        or set(document) != {"schema_version", "inputs", "output_path"}
        or type(document["schema_version"]) is not int
        or document["schema_version"] != 1
        or type(document["inputs"]) is not dict
        or set(document["inputs"]) != {"base", "drafter"}
    ):
        raise ValueError("invalid preparation configuration schema")

    def resolve(value):
        if type(value) is not str or not value.strip() or "\0" in value:
            raise ValueError("nonempty filesystem path required")
        candidate = Path(value)
        return candidate if candidate.is_absolute() else config_path.parent / candidate

    required = {"metadata_path", "metadata_sha256", "repository", "revision", "snapshot_root"}
    optional = {"allowed_symlink_root", "frozen_files", "excluded_files"}
    inputs = {}
    for role, fields in document["inputs"].items():
        if (
            type(fields) is not dict
            or not required <= set(fields)
            or set(fields) - required - optional
        ):
            raise ValueError("missing or unknown model input field")
        for name, length in (("metadata_sha256", 64), ("revision", 40)):
            if type(fields[name]) is not str or not re.fullmatch(
                "[0-9a-f]{" + str(length) + "}", fields[name]
            ):
                raise ValueError("invalid frozen digest or revision")
        if type(fields["repository"]) is not str or not fields["repository"].strip():
            raise ValueError("nonempty repository required")
        frozen = fields.get("frozen_files")
        excluded = fields.get("excluded_files")
        if frozen is not None and (
            type(frozen) is not list
            or not all(type(item) is str and item.strip() for item in frozen)
        ):
            raise ValueError("invalid frozen file list")
        if excluded is not None and (
            type(excluded) is not dict
            or not all(type(item) is str and item.strip() for item in excluded.values())
        ):
            raise ValueError("invalid excluded file reasons")
        inputs[role] = ModelPreparationInput(
            **{
                **fields,
                "metadata_path": resolve(fields["metadata_path"]),
                "snapshot_root": resolve(fields["snapshot_root"]),
                "allowed_symlink_root": (
                    resolve(fields["allowed_symlink_root"])
                    if fields.get("allowed_symlink_root") is not None else None
                ),
            }
        )
    return inputs, resolve(document["output_path"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True,
        help="JSON configuration; relative input/output paths use its resolved parent directory",
    )
    args = parser.parse_args(argv)
    try:
        inputs, output = load_preparation_config(args.config)
        receipt = prepare_models(inputs=inputs, output_path=output)
    except Exception as error:
        # Config paths, metadata and exception messages can contain secrets.
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1
    print(json.dumps({
        "status": receipt["status"], "launch_ready": False,
        "receipt_sha256": receipt["receipt_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
