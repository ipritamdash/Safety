"""Does the verify-rules harness run on Modal at all? One cheap CPU probe, no GPU.

The repository already has SGLang on Modal: twenty scripts under ``scripts/`` build from the
digest-pinned ``lmsysorg/sglang`` image, and ``gpthigpt``'s ``hf-cache-mars`` volume already holds
Qwen3-8B, the Tengyunw warm start and the four Arm C heads. What it does not have is the
``cluster/`` harness on Modal: nothing under ``scripts/`` imports ``bench_specdec`` or
``verify_rules``.

One thing decides whether that gap is a day or an afternoon. The hooks pin the engine:
``vr_eagle.py:31`` sets ``SGLANG_VERSION = "0.5.21"`` and ``:41-45`` refuses any other version,
because each hook asserts the shape of the code it replaces. The lockfile pins the same wheel by
hash (``cluster/requirements/sglang.txt:3825``). If the image's SGLang is not 0.5.21, the hooks
will not load and the image has to be built from that pinned wheel instead of reused.

This probe answers exactly that, and nothing else:

1. the image's SGLang version, against 0.5.21;
2. whether ``vr_core`` imports and builds the SSD rule from the released source;
3. whether the cached volume holds what the ceiling run needs.

It runs on CPU, reads the volume read-only, writes nothing, and is safe to re-run.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_verify_rules_probe.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, cast

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
APP_NAME = "sd-verify-rules-probe"
CACHE_VOLUME = "hf-cache-mars"
# The same digest the repository's other SGLang Modal scripts use (modal_eagle3_baseline.py:31).
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
# The released SSD decoder, at the commit vr_core builds its rule from.
SSD_REPO = "https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding"
SSD_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"

ROOT = Path(__file__).resolve().parents[1]


class Rule(Protocol):
    """A built verify rule. This probe reads only its name."""

    name: str


class VerifyRuleCore(Protocol):
    """The part of ``cluster/patches/verify_rules/vr_core.py`` this probe uses.

    That layer is vendored and only importable inside the image, once the path insertion in
    :func:`probe` has run, so it is resolved dynamically and its interface is stated here
    instead of being imported.
    """

    def rule(self) -> Rule: ...


image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .apt_install("git")
    .run_commands(
        f"git clone {SSD_REPO} /opt/ssd",
        f"cd /opt/ssd && git checkout {SSD_COMMIT}",
    )
    .env({"SPECDEC_SSD_SRC": "/opt/ssd", "PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(ROOT / "cluster", remote_path="/work/cluster")
)

app = modal.App(APP_NAME, image=image)


@app.function(
    cpu=2,
    timeout=600,
    volumes={"/cache": modal.Volume.from_name(CACHE_VOLUME).read_only()},
)
def probe() -> dict[str, object]:
    import importlib
    import importlib.metadata
    import json
    import sys
    import traceback

    out: dict[str, object] = {}

    try:
        out["sglang_version"] = importlib.metadata.version("sglang")
    except Exception as err:  # noqa: BLE001 - the whole point is to report, not raise
        out["sglang_version"] = f"not installed: {err}"
    out["sglang_expected"] = "0.5.21"
    out["version_matches"] = out["sglang_version"] == "0.5.21"

    sys.path[:0] = ["/work/cluster", "/work/cluster/patches/verify_rules"]
    os.environ["SPECDEC_VERIFY_RULE"] = json.dumps({"rule": "ssd", "alpha1": 0.3, "alpha2": 0.8})
    try:
        # cast: import_module returns ModuleType; vr_core does define rule(), and the rule it
        # builds carries a name (cluster/patches/verify_rules/vr_core.py).
        vr_core = cast(VerifyRuleCore, importlib.import_module("vr_core"))

        rule = vr_core.rule()
        out["vr_core"] = f"ok, built rule {rule.name!r}"
    except Exception:
        out["vr_core"] = "FAILED\n" + traceback.format_exc()[-1500:]

    cache = Path("/cache")
    wanted = {
        "target": "hub/models--Qwen--Qwen3-8B",
        "warm_start": "hub/models--Tengyunw--qwen3_8b_eagle3",
        "heads": "armc-heads/lam1",
    }
    out["cache"] = {k: (cache / v).is_dir() for k, v in wanted.items()}
    head = cache / "armc-heads/lam1"
    out["head_files"] = sorted(p.name for p in head.iterdir()) if head.is_dir() else []
    out["ssd_source"] = Path("/opt/ssd/utils/speculative_safeDecoding.py").is_file()
    return out


def main() -> None:
    with app.run():
        result = probe.remote()
    for key, value in result.items():
        print(f"{key}: {value}")
    if not result.get("version_matches"):
        print(
            "\nThe image's SGLang is not 0.5.21, so the verify-rules hooks will refuse to load.\n"
            "The port needs an image built from the hash-pinned wheel in\n"
            "cluster/requirements/sglang.txt instead of this one."
        )


if __name__ == "__main__":
    main()
