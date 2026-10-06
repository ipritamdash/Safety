"""CPU-only current DFlash graph readiness; never hydrates Modal or launches.

Reuse the complete frozen18-case graph panel. Source changes require a fresh A;
no old evidence becomes a new pass. Eager prompt-search development is independent.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def launcher() -> Any:
    path = ROOT / "scripts/modal_original_graph_probe.py"
    spec = importlib.util.spec_from_file_location("dflash_preparation_launcher", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load CPU launcher")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(
    inputs: Path, reference: Path | None = None, metadata: Path | None = None
) -> dict[str, Any]:
    module = launcher()
    checked = module.preflight(str(inputs), stage="A")
    result: dict[str, Any] = {
        "status": "cpu_preparation_only",
        "compute_started": False,
        "fresh_stage_a": checked,
        "stage_b": {"status": "requires_current_source_independently_audited_A"},
        "attack_track": {
            "backend": "verified eager original DFlash plus unchanged target-only control",
            "candidate": "new bounded API-visible suffix search; decoration-v1 closed",
            "graph_enablement_required": False,
            "search_implemented_by_this_module": False,
            "internal_acceptance_selection_allowed": False,
        },
    }
    if reference is not None:
        try:
            result["stage_b"] = module.preflight(
                str(inputs),
                stage="B",
                reference_root=str(reference),
                reference_metadata_root=str(metadata or reference),
            )
        except (ValueError, OSError, TimeoutError) as error:
            result["stage_b"] = {
                "status": "blocked_reference_validation",
                "error_type": type(error).__name__,
                "error": str(error),
                "reference": str(reference),
                "metadata": str(metadata or reference),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-file", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--reference-metadata-root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(args.inputs_file, args.reference_root, args.reference_metadata_root), indent=2
        )
    )
