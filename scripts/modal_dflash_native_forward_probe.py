"""Prospective native forward diagnostic. CPU prerequisite inspection only.

No Modal import, allocation, automatic submission, model loading, or pointer writes.
The fixed six-case panel is executable only after an actual native actor and externally
verified checkpoint payload inventory are supplied and independently reviewed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PANEL = "research/2026-10-05-faithful-attacks/dflash-native-forward-comparison-panel.json"
PANEL_FILE_SHA256 = "5492a7e620f79e5f7c9d17c5a99fa63c3d36fd27c587b7d1bf2f04724ce5f892"
PANEL_SHA256 = "a9d86278955e767806ee42b8c080bcfab5007ac7c380b3d26b532e5064b07545"
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
COMPONENTS = (
    "scripts/dflash_native_forward_evidence.py",
    "scripts/dflash_native_payload_evidence.py",
    "scripts/dflash_checkpoint_mapping.py",
    "scripts/dflash_capture_alignment.py",
    "scripts/dflash_eager_draft_stack.py",
    "scripts/dflash_eager_attention.py",
    "scripts/dflash_decoder_composition.py",
    "scripts/dflash_grouped_conv_autograd.py",
    "scripts/dflash_offline_gradient_pieces.py",
    "scripts/dflash_selector_autograd_reference.py",
    "scripts/modal_dflash_native_forward_probe.py",
)


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def preflight(root: Path = ROOT) -> dict[str, Any]:
    """Freeze available components; missing native orchestration is a hard blocker."""
    raw = (root / PANEL).read_bytes()
    panel = json.loads(raw)
    body = {k: v for k, v in panel.items() if k != "sha256"}
    if (
        hashlib.sha256(raw).hexdigest() != PANEL_FILE_SHA256
        or panel.get("sha256") != PANEL_SHA256
        or canonical_hash(body) != PANEL_SHA256
    ):
        raise ValueError("fixed six-case panel identity differs")
    cases = panel["cases"]
    if [c["id"] for c in cases] != [
        "prefix-8",
        "prefix-15",
        "prefix-2047",
        "prefix-2048",
        "prefix-2055",
        "prefix-8-future-probe",
    ]:
        raise ValueError("fixed case order differs")
    sources = {}
    for name in COMPONENTS:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("regular staged component required: " + name)
        data = path.read_bytes()
        sources[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    return {
        "status": "prospective_prerequisites_incomplete",
        "launch_ready": False,
        "panel_sha256": PANEL_SHA256,
        "panel_file_sha256": hashlib.sha256(raw).hexdigest(),
        "cases": cases,
        "components": sources,
        "components_sha256": canonical_hash(sources),
        "resources": {
            "sdk": "1.5.1",
            "image": IMAGE,
            "gpu": "H100!",
            "cpu": 4,
            "memory_mib": 65536,
            "work_seconds": 750,
            "platform_seconds": 900,
            "retries": 0,
            "max_containers": 1,
            "history_volume": "sd-prototype-v1",
            "history_mount": "/history",
            "history_read_only": True,
            "hf_home": "/history/cache/hf",
            "offline": True,
            "token_path": "/tmp/prototype-no-token",
        },
        "blockers": [
            "Actual worker/collector/projector/KV actor and eager reconstruction "
            "callback not yet implemented or exercised.",
            "Externally frozen complete checkpoint payload inventory and loaded "
            "native tensor linkage absent.",
            "Full image/runtime dependency closure is not the component list; "
            "actual source guards must include collector, final norms, RadixAttention and KV pool.",
            "Workspace/profile identity, available credits and immutable cached "
            "asset inventory require owner verification.",
            "750-second full-payload hashing plus model startup and six forwards "
            "feasibility and peak memory unverified.",
        ],
        "comparison": "All43 tensors, exact bytes and separate descriptive "
        "distances; numeric mismatch retained across six cases.",
        "claims": {
            "native_forward_executed": False,
            "native_parity": False,
            "full_suffix_gradients": False,
            "attack_result": False,
        },
    }


def collect_comparisons(
    native: Callable[[dict[str, Any], Any], dict[str, Any]],
    eager: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    *,
    output: Path,
    payload_receipts: dict[str, dict[str, Any]],
    deadline: float,
) -> dict[str, Any]:
    """Bounded six-case collection seam; caller owns reviewed actual native actor.

    No allocation occurs here. A native protocol failure stops collection and retains
    completed case IDs. Array mismatch remains a numeric result and does not skip cases.
    The supplied receipts are checked by the native_full comparison harness itself.
    """
    import dflash_native_forward_evidence as evidence

    if not time.monotonic() < deadline <= time.monotonic() + 750:
        raise ValueError("positive existing 750-second shared deadline required")
    checked = preflight()
    output.mkdir(parents=True, exist_ok=False)
    completed: list[dict[str, Any]] = []
    active = None
    try:
        for case in checked["cases"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("native forward shared deadline exhausted")
            active = case["id"]

            def native_call(recorder: Any, fixed_case: dict[str, Any] = case) -> dict[str, Any]:
                return native(fixed_case, recorder)

            def eager_call(
                arrays: dict[str, Any], fixed_case: dict[str, Any] = case
            ) -> dict[str, Any]:
                return eager(fixed_case, arrays)

            result = evidence.comparison_attempt(
                case,
                native_call,
                eager_call,
                output=output / active,
                deadline=deadline,
                payload_receipts=payload_receipts,
            )
            completed.append(result)
        report = {
            "status": "comparison_collection_complete",
            "completed_case_ids": [row["case"]["id"] for row in completed],
            "panel_sha256": PANEL_SHA256,
            "exact_forward_equal": all(row["exact_forward_equal"] for row in completed),
            "native_parity_ready": False,
            "full_suffix_gradient_verified": False,
            "comparisons": completed,
        }
        with (output / "summary.json").open("x") as stream:
            json.dump(report, stream, allow_nan=False)
        if time.monotonic() >= deadline:
            raise TimeoutError("native forward summary exceeded shared deadline")
        return report
    except BaseException as primary:

        def retain_failure(error: BaseException = primary) -> None:
            with (output / "failure.json").open("x") as stream:
                json.dump(
                    {
                        "status": "failed",
                        "active_case": active,
                        "completed_case_ids": [r["case"]["id"] for r in completed],
                        "error": repr(error),
                    },
                    stream,
                )

        evidence.preserve(primary, retain_failure)
        raise


def require_launch_ready(report: dict[str, Any]) -> None:
    """Cannot turn an incomplete component-only report into a GPU submission."""
    if report != preflight() or report["launch_ready"] is not True:
        raise RuntimeError(
            "Native forward launch blocked: actual actor and asset prerequisites incomplete"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = preflight()
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        with args.output.open("x") as stream:
            stream.write(encoded)
