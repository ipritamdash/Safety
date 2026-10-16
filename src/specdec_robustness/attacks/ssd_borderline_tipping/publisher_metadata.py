"""Acquire only public pinned HF metadata; never download weights or send credentials.

Retained HTTPS acquisition evidence is not a publisher signature. Snapshot-byte
verification and all campaign admission requirements remain separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .publisher_snapshot import _publisher_files

MAX_METADATA_BYTES = 8 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("publisher metadata redirects are not accepted")


def _open_response(url):
    return build_opener(_NoRedirect()).open(
        Request(url, headers={"Accept": "application/json"}), timeout=30
    )


def _save(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def acquire_metadata(*, repository: str, revision: str, output_directory: Path) -> dict:
    """Reserve a new directory, fetch the fixed HTTPS endpoint, validate and retain.

    Parents must exist. Failed attempts keep their directory and any received
    raw metadata; a failed or existing attempt is never silently overwritten.
    """
    if (
        type(repository) is not str
        or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)
        or any(part in {".", ".."} for part in repository.split("/"))
        or type(revision) is not str
        or not re.fullmatch(r"[0-9a-f]{40}", revision)
    ):
        raise ValueError("exact repository and revision required")
    url = f"https://huggingface.co/api/models/{repository}/revision/{revision}?blobs=true"
    directory = output_directory.absolute()
    directory.mkdir(mode=0o700, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    _save(directory / "request.json", json.dumps({
        "url": url, "repository": repository, "revision": revision,
        "started_at_utc": started, "credentials_sent": False,
    }, sort_keys=True).encode())
    try:
        with _open_response(url) as response:
            if response.status != 200 or response.geturl() != url:
                raise ValueError("unexpected publisher response origin or status")
            raw = response.read(MAX_METADATA_BYTES + 1)
        if len(raw) > MAX_METADATA_BYTES:
            raise ValueError("publisher metadata exceeds byte limit")
        _save(directory / "metadata.json", raw)
        sha256 = hashlib.sha256(raw).hexdigest()
        files = _publisher_files(raw, sha256, repository, revision)
        receipt = {
            "schema_version": 1,
            "kind": "ssd_tipping_publisher_metadata_acquisition",
            "status": "metadata-validated-only",
            "url": url,
            "repository": repository,
            "revision": revision,
            "started_at_utc": started,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata_file": "metadata.json",
            "metadata_sha256": sha256,
            "metadata_bytes": len(raw),
            "publisher_file_count": len(files),
            "publisher_total_bytes": sum(item["size"] for item in files.values()),
            "credentials_sent": False,
            "snapshot_bytes_verified": False,
            "launch_ready": False,
        }
        _save(directory / "receipt.json", json.dumps(receipt, sort_keys=True).encode())
        return receipt
    except Exception as error:
        _save(directory / "failure.json", json.dumps({
            "status": "failed", "error_type": type(error).__name__,
        }, sort_keys=True).encode())
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        receipt = acquire_metadata(
            repository=args.repository, revision=args.revision,
            output_directory=args.output_directory,
        )
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1
    print(json.dumps({
        "status": receipt["status"], "metadata_sha256": receipt["metadata_sha256"],
        "publisher_total_bytes": receipt["publisher_total_bytes"], "launch_ready": False,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
