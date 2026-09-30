"""Command-line entry points.

``specdec-verify-env`` prints the captured provenance and reports whether the optional serving
stack (vLLM/torch) is importable, so a researcher can confirm the environment before spending
GPU time (roadmap §10, phase 0). It never imports vLLM at module load, so it runs on CPU.
"""

from __future__ import annotations

import json
import sys

from specdec_robustness import __version__
from specdec_robustness.provenance import capture_provenance


def verify_env() -> int:
    """Print environment provenance and serving-stack availability.

    Returns:
        Process exit code (0 always; this is a report, not a gate).
    """
    prov = capture_provenance()
    serve_available, serve_detail = _check_serve()
    report = {
        "specdec_robustness_version": __version__,
        "provenance": prov.to_dict(),
        "serving_stack_available": serve_available,
        "serving_stack_detail": serve_detail,
    }
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


def _check_serve() -> tuple[bool, str]:
    try:
        import vllm  # noqa: F401
    except ImportError as exc:
        return False, f"vLLM not importable ({exc}); install with: pip install -e '.[serve]'"
    try:
        version = vllm.__version__
    except AttributeError:
        version = "unknown"
    return True, f"vLLM {version} importable"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(verify_env())
