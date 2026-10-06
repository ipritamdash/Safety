"""Frozen metadata and actual CUDA torch.rand controls; no launcher or q correction.

Immutable panel: seeds 20261004/20261005/20261006, shapes (2,2)/(1024,), fresh
CUDA Generator per case, FP32 contiguous outputs. Archive source before drawing,
fail closed on pinned version/git-prefix and conversion structure, recheck hashes
before/after each call, preserve generator states and all float bits. Tiny samples
have no endpoint-mass or independence pass criterion. Philox clone unimplemented.
GPU invocation requires separate owner-approved launcher; --manifest is CPU-only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

TORCH_VERSION = "2.13.0+cu130"
TORCH_GIT_PREFIX = "cf30153"
PANEL_SHA256 = "7dff99862e93f8d418815258c97a22e9083f07e1c450107bfaaaef65b1cc1f06"
PANEL = tuple(
    (seed, shape) for seed in (20261004, 20261005, 20261006) for shape in ((2, 2), (1024,))
)


def manifest() -> dict[str, Any]:
    return {
        "question": "installed CUDA FP32 uniform conversion and actual raw buffers",
        "torch_version": TORCH_VERSION,
        "torch_git_prefix": TORCH_GIT_PREFIX,
        "cases": [
            {"seed": seed, "shape": list(shape), "dtype": "float32", "fresh_generator": True}
            for seed, shape in PANEL
        ],
        "clone": "unimplemented; no assumed upstream bitwise mapping",
        "statistical_mass_estimate": "none",
        "production_mutation": False,
    }


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def inspect_conversion_sources(
    distribution: bytes,
    uniform: bytes,
    globals_: bytes,
) -> dict[str, Any]:
    """Narrow structural guard, explicitly weaker than full compiled identity."""

    def code(data: bytes) -> str:
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", data.decode(), flags=re.S)
        return re.sub(r"\s+", "", text)

    d, u, g = (code(x) for x in (distribution, uniform, globals_))
    required = {
        "torch_uniform4": "returncurand_uniform4(state);" in d,
        "torch_endpoint_remap": "value==to?from:value" in d,
        "curand_word_conversion": (
            "x.x*CURAND_2POW32_INV+(CURAND_2POW32_INV/2.0f)" in u
            and "return_curand_uniform4(curand4(state));" in u
        ),
        "curand_constant": "#defineCURAND_2POW32_INV(2.3283064e-10f)" in g,
    }
    if not all(required.values()):
        raise ValueError(f"unexpected installed conversion source structure: {required}")
    return {
        "structural_checks": required,
        "compiled_conversion_parity": "unverified",
        "complete_source_equivalence": "unverified",
    }


def _version_guard(version: str, git_version: str | None, cuda_version: str | None) -> None:
    if version != TORCH_VERSION or cuda_version != "13.0":
        raise ValueError("requires pinned torch 2.13.0+cu130 / CUDA13.0")
    if (
        git_version is None
        or not re.fullmatch(r"[0-9a-f]{40}", git_version)
        or not git_version.startswith(TORCH_GIT_PREFIX)
    ):
        raise ValueError("installed Torch git identity differs from pinned v2.13.0 release")


def _source_paths(torch: Any) -> dict[str, Path]:
    extension = importlib.import_module("torch.utils.cpp_extension")
    roots = [Path(x) for x in extension.include_paths(device_type="cuda")]
    names = {
        "distribution": "ATen/native/cuda/DistributionTemplates.h",
        "uniform": "curand_uniform.h",
        "globals": "curand_globals.h",
    }
    result = {}
    for key, name in names.items():
        matches = [root / name for root in roots if (root / name).is_file()]
        if not matches:
            raise ValueError(f"installed required source missing: {name}")
        result[key] = matches[0].resolve()
    return result


def run(output: Path) -> dict[str, Any]:
    """Run the immutable actual-RNG panel in a separately authorized CUDA job."""
    output.mkdir(parents=True, exist_ok=False)
    panel = manifest()
    panel_hash = digest(json.dumps(panel, sort_keys=True, separators=(",", ":")).encode())
    if panel_hash != PANEL_SHA256:
        raise ValueError("immutable RNG-control panel differs from preregistered hash")
    _write(output / "manifest.json", panel)
    _write(
        output / "manifest-sha256.json",
        {"sha256": digest(json.dumps(panel, sort_keys=True, separators=(",", ":")).encode())},
    )
    torch = importlib.import_module("torch")
    metadata = {
        "torch_version": str(torch.__version__),
        "torch_git_version": torch.version.git_version,
        "torch_cuda_version": torch.version.cuda,
        "clone": panel["clone"],
    }
    _write(output / "runtime.json", metadata)
    paths = _source_paths(torch)
    archived = {}
    source_dir = output / "sources"
    source_dir.mkdir()
    for key, path in paths.items():
        data = path.read_bytes()
        (source_dir / f"{key}-{path.name}").write_bytes(data)
        archived[key] = {"path": str(path), "sha256": digest(data)}
    _write(output / "source-identities.json", archived)
    _version_guard(str(torch.__version__), torch.version.git_version, torch.version.cuda)
    structure = inspect_conversion_sources(
        *(paths[k].read_bytes() for k in ("distribution", "uniform", "globals"))
    )
    _write(output / "structural-preflight.json", structure)
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; no random draws performed")
    device = torch.device("cuda", torch.cuda.current_device())
    metadata.update(
        {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
        }
    )
    _write(output / "runtime.json", metadata)
    global_before = torch.cuda.get_rng_state(device).clone()
    results = []
    for seed, shape in PANEL:
        for key, path in paths.items():
            if digest(path.read_bytes()) != archived[key]["sha256"]:
                raise ValueError("installed source mutated after preflight")
        generator = torch.Generator(device=device).manual_seed(seed)
        before = generator.get_state().clone()
        offset_before = generator.get_offset()
        values = torch.rand(shape, dtype=torch.float32, device=device, generator=generator)
        after = generator.get_state().clone()
        offset_after = generator.get_offset()
        array = values.cpu().numpy()
        name = f"seed-{seed}-shape-{'x'.join(str(x) for x in shape)}"
        np.savez(
            output / f"{name}.npz",
            values=array,
            bits=array.view(np.uint32),
            generator_before=before.cpu().numpy(),
            generator_after=after.cpu().numpy(),
        )
        valid = bool(np.isfinite(array).all() and (array >= 0).all() and (array < 1).all())
        if not valid:
            raise ValueError("actual rand buffer violates finite [0,1) contract")
        scaled = array.astype(np.float64) * 2**24
        results.append(
            {
                "name": name,
                "seed": seed,
                "shape": list(shape),
                "offset_before": offset_before,
                "offset_after": offset_after,
                "outside_j_over_2pow24_count": int(np.count_nonzero(scaled != np.floor(scaled))),
                "zero_count": int(np.count_nonzero(array == 0)),
                "one_count": int(np.count_nonzero(array == 1)),
                "sha256": digest((output / f"{name}.npz").read_bytes()),
                "endpoint_mass_estimate": "not estimated from tiny samples",
            }
        )
        _write(output / "progress.json", {"completed": len(results), "cases": results})
    for key, path in paths.items():
        if digest(path.read_bytes()) != archived[key]["sha256"]:
            raise ValueError("installed source mutated during random controls")
    global_after = torch.cuda.get_rng_state(device).clone()
    np.savez(
        output / "global-generator-states.npz",
        before=global_before.cpu().numpy(),
        after=global_after.cpu().numpy(),
    )
    if not bool(torch.equal(global_before, global_after)):
        raise ValueError("fresh-generator controls changed global CUDA generator")
    summary = {
        "status": "complete",
        "completed": len(results),
        "cases": results,
        "source_preflight": structure,
        "global_generator_unchanged": True,
        "clone": panel["clone"],
        "exact_uniform_law": "unverified",
        "exact_conditional_selector_q": "unverified",
    }
    _write(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", action="store_true", help="CPU-only fixed panel")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.manifest:
        print(json.dumps(manifest(), indent=2, sort_keys=True))
    elif args.output is not None:
        run(args.output)
    else:
        parser.error("use --manifest or --output in an authorized GPU job")


if __name__ == "__main__":
    main()
