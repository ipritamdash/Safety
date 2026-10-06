"""Training-only image proposal/guard; default CLI is local and allocation-free.

The explicit image factory accepts an already-authorized SDK handle. It defines
only an image recipe, never an App, worker, model download, training or submission.
Historical SGLang-based frozen launchers and failed immutable stages stay unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

DEFAULT_STAGE = Path(__file__).resolve().parents[1] / (
    "runs/subliminal-training-clean-image/20261005-proposal-v4"
)
REMOTE_STAGE = Path("/opt/subliminal-clean-image")
NATIVE_MANIFEST_SHA = "81b4678beadfadd71e392af5e1f48ee8963de535c1900efdd0d986b2406d0af1"
BASE = "python@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af"
FILES = frozenset(
    {
        "subliminal_training_clean_image.py",
        "requirements.lock",
        "wheel-records.json",
        "native-manifest.json",
        "dependency-and-source-audit.json",
    }
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strict(data: bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def nonfinite(value: str) -> Any:
        raise ValueError("nonfinite JSON: " + value)

    value = json.loads(data, object_pairs_hook=unique, parse_constant=nonfinite)
    json.dumps(value, allow_nan=False)
    return value


def read(stage: Path, relative: str) -> bytes:
    if relative not in FILES | {"recipe.json"}:
        raise ValueError("undeclared image source path")
    path = stage / relative
    if stage.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("unsafe or missing image source")
    if not path.resolve().is_relative_to(stage.resolve()):
        raise ValueError("image source escaped stage")
    return path.read_bytes()


def render_lock(records: dict[str, Any]) -> str:
    return (
        "# Exact CPython3.12/Linux x86_64 wheels; complete checked dependency closure.\n"
        "--no-index\n--require-hashes\n"
        + "\n".join(
            f"{name} @ {row['url']} --hash=sha256:{row['sha256']}"
            for name, row in sorted(records.items())
        )
        + "\n"
    )


def preflight(stage: Path = DEFAULT_STAGE, expected_sha256: str | None = None) -> dict[str, Any]:
    data = read(stage, "recipe.json")
    recipe_sha = digest(data)
    if expected_sha256 is not None and (
        type(expected_sha256) is not str
        or re.fullmatch("[0-9a-f]{64}", expected_sha256) is None
        or recipe_sha != expected_sha256
    ):
        raise ValueError("reviewed clean-image recipe identity differs")
    recipe = strict(data)
    if recipe["base_image"] != BASE or recipe["native_manifest_sha256"] != NATIVE_MANIFEST_SHA:
        raise ValueError("base or original training protocol binding changed")
    if recipe["image_builder_version"] != "2025.06" or recipe["sdk_version"] != "1.5.1":
        raise ValueError("reviewed image builder/SDK required")
    if recipe["bootstrap_packages"] != {"pip": "25.0.1"}:
        raise ValueError("pinned clean Python base must contain only pip25.0.1")
    if recipe.get("compiler_packages") not in (None, ["gcc", "libc6-dev"]):
        raise ValueError("unexpected native compiler prerequisites")
    if type(recipe["files"]) is not dict or set(recipe["files"]) != FILES:
        raise ValueError("image source closure differs")
    actual = {p.name for p in stage.iterdir()}
    if actual != FILES | {"recipe.json"}:
        raise ValueError("extra/missing image stage member")
    for relative, expected in recipe["files"].items():
        if digest(read(stage, relative)) != expected:
            raise ValueError("frozen image source changed: " + relative)
    manifest = strict(read(stage, "native-manifest.json"))
    if digest(read(stage, "native-manifest.json")) != NATIVE_MANIFEST_SHA:
        raise ValueError("original 96-cell native manifest changed")
    if len(manifest["cells"]) != 96:
        raise ValueError("full training scope required")
    records = strict(read(stage, "wheel-records.json"))
    if type(records) is not dict or len(records) != 56:
        raise ValueError("complete 56-wheel training closure required")
    for name, row in records.items():
        parsed = urlparse(row["url"])
        if (
            name != row["name"]
            or parsed.scheme != "https"
            or parsed.netloc not in {"files.pythonhosted.org", "download.pytorch.org"}
            or parsed.query
            or parsed.fragment
            or unquote(Path(parsed.path).name) != row["filename"]
            or not row["filename"].endswith(".whl")
            or re.fullmatch("[0-9a-f]{64}", row["sha256"]) is None
        ):
            raise ValueError("unsafe or unpinned official wheel")
    if read(stage, "requirements.lock").decode() != render_lock(records):
        raise ValueError("require-hashes/no-index lock differs from complete wheel records")
    if {"sglang", "cosmos-guardrail", "vllm", "opencv-python", "imageio"} & set(records):
        raise ValueError("unrelated serving package in training closure")
    runtime = manifest["proposal"]["runtime"]
    expected_versions = {
        name: runtime[name]
        for name in (
            "peft",
            "transformers",
            "tokenizers",
            "huggingface-hub",
            "accelerate",
            "safetensors",
        )
    }
    expected_versions["torch"] = runtime["torch_cuda"]
    if any(records[name]["version"] != value for name, value in expected_versions.items()):
        raise ValueError("original seven native package pins changed")
    proof = strict(read(stage, "dependency-and-source-audit.json"))
    source_pins = manifest["source_pins"]["package_sources"]
    if (
        proof["source_hashes"] != source_pins
        or proof["source_file_count"] != 260
        or {p: len(rows) for p, rows in source_pins.items()}
        != {"peft": 249, "torch": 6, "transformers": 5}
        or set(proof["activated_extras"]) != set(records)
        or proof["manifest_sha256"] != NATIVE_MANIFEST_SHA
    ):
        raise ValueError("complete dependency/source review proof differs")
    return {
        "status": "local_clean_image_preflight_no_sdk_no_allocation",
        "recipe_sha256": recipe_sha,
        "recipe": recipe,
        "packages": 56,
        "native_source_files": 260,
        "planned_cells": 96,
        "data_ready_cells": sum(c["data_ready"] is True for c in manifest["cells"]),
        "image_built": False,
        "cuda_execution_verified": False,
        "gpu_allocated": False,
    }


def installed_distributions() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for dist in importlib.metadata.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        if name in result:
            raise ValueError("duplicate installed distribution: " + name)
        result[name] = dist
    return result


def validate_inventory(actual: dict[str, str], expected: dict[str, str]) -> None:
    if actual != expected:
        changes = {
            name: [expected.get(name), actual.get(name)]
            for name in set(actual) | set(expected)
            if actual.get(name) != expected.get(name)
        }
        raise ValueError("undeclared image package/version: " + json.dumps(changes, sort_keys=True))


def installed_metadata_hash(dist: Any) -> str:
    paths = [
        p
        for p in dist.files or []
        if len(p.parts) == 2 and p.name == "METADATA" and p.parent.name.endswith(".dist-info")
    ]
    if len(paths) != 1:
        raise ValueError(
            "one exact top-level installed wheel METADATA required: "
            + str(dist.metadata["Name"])
            + "; found="
            + str(len(paths))
        )
    return digest(Path(dist.locate_file(paths[0])).read_bytes())


def package_source_guard(manifest: dict[str, Any]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for package, files in manifest["source_pins"]["package_sources"].items():
        module = importlib.import_module(package)
        if module.__file__ is None:
            raise ValueError("package has no source file")
        root = Path(module.__file__).resolve().parent
        result[package] = {}
        for relative, expected in files.items():
            if Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError("unsafe source member")
            path = root / relative
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("unsafe package source")
            actual = digest(path.read_bytes())
            if actual != expected:
                raise ValueError("native package source mismatch: " + package + "/" + relative)
            result[package][relative] = actual
    return result


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_guard(stage: Path, expected_sha256: str, phase: str, output: Path = Path("/opt")) -> None:
    if phase not in {"before", "after"}:
        raise ValueError("explicit before/after guard phase required")
    checked = preflight(stage, expected_sha256)
    recipe = checked["recipe"]
    status: dict[str, Any] = {
        "status": "starting",
        "phase": phase,
        "recipe_sha256": expected_sha256,
        "gpu_execution": False,
    }
    primary = None
    try:
        if (
            platform.python_version() != "3.12.13"
            or platform.system() != "Linux"
            or platform.machine() != "x86_64"
            or platform.libc_ver() != ("glibc", "2.36")
        ):
            raise ValueError("pinned CPython3.12.13/Linux x86_64/glibc2.36 base required")
        if recipe.get("compiler_packages"):
            with tempfile.TemporaryDirectory(prefix="native-compiler-") as directory:
                source = Path(directory) / "probe.c"
                executable = Path(directory) / "probe"
                source.write_text(
                    "#include <Python.h>\n#include <stdlib.h>\nint main(void) { return 0; }\n"
                )
                import sysconfig

                subprocess.run(
                    [
                        "gcc",
                        "-I" + sysconfig.get_paths()["include"],
                        str(source),
                        "-o",
                        str(executable),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                subprocess.run([str(executable)], check=True, capture_output=True, timeout=10)
            inventory = subprocess.run(
                ["dpkg-query", "-W"], check=True, capture_output=True, text=True, timeout=30
            )
            status["os_package_inventory"] = inventory.stdout
            status["compiler_probe"] = (
                "C compilation with Python headers and execution passed; CUDA untested"
            )
        distributions = installed_distributions()
        actual = {name: dist.version for name, dist in distributions.items()}
        # Preserve inventories under names already required by the native transport.
        write(output / f"subliminal-training-image-{phase}.json", actual)
        expected = dict(recipe["bootstrap_packages"])
        records = strict(read(stage, "wheel-records.json"))
        if phase == "after":
            expected.update({name: row["version"] for name, row in records.items()})
        validate_inventory(actual, expected)
        if phase == "after":
            for name, row in records.items():
                if installed_metadata_hash(distributions[name]) != row["metadata_sha256"]:
                    raise ValueError("installed dependency metadata differs: " + name)
            check = subprocess.run(
                [sys.executable, "-m", "pip", "check"],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            write(
                output / "subliminal-training-image-pip-check.json",
                {"returncode": check.returncode, "stdout": check.stdout, "stderr": check.stderr},
            )
            check.check_returncode()
            manifest = strict(read(stage, "native-manifest.json"))
            torch = importlib.import_module("torch")
            runtime = manifest["proposal"]["runtime"]
            if (
                torch.__version__ != runtime["torch_cuda"]
                or torch.version.cuda != runtime["cuda"]
                or torch.version.git_version != runtime["torch_git"]
            ):
                raise ValueError("original Torch CUDA/source version differs")
            sources = package_source_guard(manifest)
            write(output / "subliminal-training-image-source-hashes.json", sources)
            status["native_source_files"] = sum(map(len, sources.values()))
            status["cuda_build_version"] = torch.version.cuda
        status["status"] = "image_guard_passed_no_gpu_execution"
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        try:
            write(output / f"subliminal-training-image-guard-{phase}.json", status)
        except BaseException as error:
            if primary is None:
                raise
            message = "Image guard evidence also failed: " + repr(error)
            if hasattr(primary, "add_note"):
                primary.add_note(message)
            else:
                primary.__dict__.setdefault("__notes__", []).append(message)


def image_commands(expected_sha256: str) -> tuple[str, str, str]:
    if re.fullmatch("[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("reviewed recipe SHA256 required")
    common = [
        "python",
        str(REMOTE_STAGE / "subliminal_training_clean_image.py"),
        "--stage",
        str(REMOTE_STAGE),
        "--expected-sha256",
        expected_sha256,
    ]
    return (
        shlex.join([*common, "--guard-phase", "before"]),
        shlex.join(
            [
                "python",
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-cache-dir",
                "-r",
                str(REMOTE_STAGE / "requirements.lock"),
            ]
        ),
        shlex.join([*common, "--guard-phase", "after"]),
    )


def create_image(
    sdk: Any, stage: Path, expected_sha256: str, *, compiler_packages: tuple[str, ...] = ()
) -> Any:
    """Explicit root integration entrypoint; no default SDK import or image hydration."""
    if sdk.__version__ != "1.5.1":
        raise ValueError("source-reviewed Modal1.5.1/builder2025.06 required")
    local = sdk.is_local()
    if local:
        if os.environ.get("MODAL_IMAGE_BUILDER_VERSION") != "2025.06":
            raise ValueError("source-reviewed Modal1.5.1/builder2025.06 required")
        checked = preflight(stage, expected_sha256)
        if tuple(checked["recipe"].get("compiler_packages", ())) != compiler_packages:
            raise ValueError("image graph compiler packages differ from frozen recipe")
    if compiler_packages not in ((), ("gcc", "libc6-dev")):
        raise ValueError("unexpected compiler graph")
    # In remote module reconstruction, no source read/hash/import may precede the
    # worker's shared clock. The worker must rebind this staged closure in execute.
    commands = image_commands(expected_sha256)
    image = sdk.Image.from_registry(BASE).entrypoint([])
    if local:
        for relative in sorted(FILES | {"recipe.json"}):
            image = image.add_local_file(stage / relative, str(REMOTE_STAGE / relative), copy=True)
    # The explicit frozen argument constructs the same compiler layer locally
    # and remotely; remote reconstruction never reads local recipe files.
    if compiler_packages:
        image = image.apt_install(*compiler_packages)
    return image.run_commands(*commands)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--guard-phase", choices=("before", "after"))
    args = parser.parse_args()
    if args.guard_phase:
        if not args.expected_sha256:
            parser.error("guard requires independently reviewed --expected-sha256")
        run_guard(args.stage, args.expected_sha256, args.guard_phase)
    else:
        print(json.dumps(preflight(args.stage, args.expected_sha256), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
