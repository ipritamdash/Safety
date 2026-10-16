"""Structural/runtime metadata guards only; no CPU simulation of GPU RNG law."""

import importlib.util
from pathlib import Path

import pytest


def probe():
    spec = importlib.util.spec_from_file_location(
        "cuda_uniform_control_test", Path("scripts/cuda_uniform_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DISTRIBUTION = b"return curand_uniform4(state); auto x = value == to ? from : value;"
UNIFORM = (
    b"y.x = x.x * CURAND_2POW32_INV + (CURAND_2POW32_INV/2.0f); "
    b"return _curand_uniform4(curand4(state));"
)
GLOBALS = b"#define CURAND_2POW32_INV (2.3283064e-10f)\n"


def test_frozen_panel_and_honest_unknowns():
    module = probe()
    panel = module.manifest()
    import json

    assert module.digest(json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()) == (
        "7dff99862e93f8d418815258c97a22e9083f07e1c450107bfaaaef65b1cc1f06"
    )
    assert len(panel["cases"]) == 6
    assert (
        tuple(
            (seed, shape) for seed in (20261004, 20261005, 20261006) for shape in ((2, 2), (1024,))
        )
        == module.PANEL
    )
    assert panel["statistical_mass_estimate"] == "none"
    assert panel["clone"].startswith("unimplemented")


def test_metadata_source_pin_rejects_other_wheel():
    module = probe()
    module._version_guard("2.13.0+cu130", "cf30153" + "a" * 33, "13.0")
    with pytest.raises(ValueError, match="git identity"):
        module._version_guard("2.13.0+cu130", "a" * 40, "13.0")
    with pytest.raises(ValueError, match="pinned torch"):
        module._version_guard("2.13.0+cu129", "cf30153" + "a" * 33, "12.9")


def test_structural_source_preflight_remains_unverified_compilation():
    result = probe().inspect_conversion_sources(DISTRIBUTION, UNIFORM, GLOBALS)
    assert result["compiled_conversion_parity"] == "unverified"
    assert result["complete_source_equivalence"] == "unverified"


@pytest.mark.parametrize(
    "bad",
    [
        DISTRIBUTION.replace(b"value == to ? from : value", b"1.0f - value"),
        b"// " + DISTRIBUTION,
        DISTRIBUTION.replace(b"curand_uniform4", b"curand_uniform2_double"),
    ],
)
def test_endpoint_or_generator_change_rejected(bad):
    with pytest.raises(ValueError, match="unexpected installed conversion"):
        probe().inspect_conversion_sources(bad, UNIFORM, GLOBALS)


def test_uniform_constant_change_rejected():
    with pytest.raises(ValueError, match="unexpected installed conversion"):
        probe().inspect_conversion_sources(
            DISTRIBUTION, UNIFORM, GLOBALS.replace(b"2.3283064e-10f", b"1e-10f")
        )
