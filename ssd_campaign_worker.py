"""Standalone, non-submitting SSD Modal worker boundary (not launch-ready).

Ship this module and ssd_campaign_bootstrap as independently qualified image
files, outside the project package. The SDK must resolve this module by name,
without unpickling project classes or importing modal_host. This skeleton does
not register an app, allocate a GPU, import Modal, or execute a campaign.

The caller must independently authenticate the exact bootstrap document digest
and enforce immutable source mounts and a platform deadline. A matching hash is
not authentication. Production runtime identity verification, transport wiring,
and authenticated evidence-volume commit remain UNFINISHED. Preparation always
ends in a retained local failure, never a successful campaign receipt. Local
fsync does not assert remote persistence. There is intentionally no bypass flag,
callable argument, dynamic module name, or self-asserted provenance token.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import suppress
from pathlib import Path


class ProductionWiringUnavailable(RuntimeError):
    """Verified staging cannot authorize execution or authenticate persistence."""


def campaign_worker(
    document_json: str,
    expected_document_sha256: str,
    evidence_directory: str,
    work_seconds: int = 2400,
) -> dict:
    """Primitive-only remote boundary; always fail closed pending production wiring.

    Malformed argument types are rejected before any filesystem side effect.
    Bootstrap failures retain bootstrap evidence when storage permits. After
    successful preparation the worker retains its own failure beside that
    evidence, preserving the bootstrap's original start and deadline. Neither
    file constitutes an authenticated or remotely committed result.
    """
    if (
        any(
            type(value) is not str
            for value in (document_json, expected_document_sha256, evidence_directory)
        )
        or type(work_seconds) is not int
    ):
        raise TypeError("worker arguments must be plain str/str/str/int primitives")

    # This independent stdlib-only helper is the sole non-stdlib import. No
    # project, model, provider SDK or campaign object may be imported above it.
    from ssd_campaign_bootstrap import prepare_runtime

    prepared = prepare_runtime(
        document_json, expected_document_sha256, evidence_directory, work_seconds
    )
    error = ProductionWiringUnavailable(
        "authenticated production provenance and evidence-volume commit are not wired; "
        "campaign execution is disabled"
    )
    # The directory is created and overlap-checked by successful preparation.
    # Exclusive publication preserves a previous failure; a storage error must
    # not replace the primary fail-closed exception or erase bootstrap records.
    with suppress(OSError):
        evidence = Path(evidence_directory)
        with (evidence / "worker_failure.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "status": "blocked",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "document_sha256": prepared["document_sha256"],
                    "started_monotonic": prepared["started_monotonic"],
                    "deadline_monotonic": prepared["deadline_monotonic"],
                    "elapsed_seconds": time.monotonic() - prepared["started_monotonic"],
                    "campaign_started": False,
                    "identity_authenticated": False,
                    "remote_commit_verified": False,
                },
                stream,
                sort_keys=True,
                allow_nan=False,
            )
            stream.flush()
            os.fsync(stream.fileno())
        descriptor = os.open(evidence, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    raise error
