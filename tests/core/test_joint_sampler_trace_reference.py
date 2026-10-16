"""CPU source/guard checks; CUDA trace parity is unverified here."""

from pathlib import Path

import pytest

from specdec_robustness.joint_sampler_trace_reference import (
    CUDA_SOURCE,
    FIELDS,
    _scalar_guards,
    audit_literal_copies,
)


def _header() -> str:
    path = Path(__file__).resolve().parents[2] / (
        "runs/astra-sampling-design/wheel-sources/flashinfer/data/include/flashinfer/sampling.cuh"
    )
    if not path.exists():
        pytest.skip("archived pinned header absent")
    return path.read_text()


def test_literal_copies_preserve_original_operations() -> None:
    assert audit_literal_copies(_header(), CUDA_SOURCE.read_text())["native_body_sha256"]
    assert len(FIELDS) == 26


def test_native_change_rejected() -> None:
    source = CUDA_SOURCE.read_text().replace("float q = 1;", "float q = 0.5f;", 1)
    with pytest.raises(ValueError, match="native copy differs"):
        audit_literal_copies(_header(), source)


def test_trace_rng_change_rejected() -> None:
    source = CUDA_SOURCE.read_text()
    pos = source.index("// TRACED_COPY_BEGIN")
    source = source[:pos] + source[pos:].replace("curand_uniform(&state) * q", "0.5f * q", 1)
    with pytest.raises(ValueError, match="changed original operations"):
        audit_literal_copies(_header(), source)


def test_state_mutation_inside_trace_addition_rejected() -> None:
    source = CUDA_SOURCE.read_text().replace(
        "uint64_t trace_iteration = 0;", "uint64_t trace_iteration = 0; q = 0.5f;", 1
    )
    with pytest.raises(ValueError, match="independently reviewed bytes"):
        audit_literal_copies(_header(), source)


@pytest.mark.parametrize(
    "k,p,seed,offset,cap",
    [
        (0, 0.9, 0, 0, 128),
        (1, 0.0, 0, 0, 128),
        (1, 0.9, -1, 0, 128),
        (1, 0.9, 0, -1, 128),
        (1, 0.9, 0, 0, 0),
        (1, 0.9, 0, 0, 4097),
    ],
)
def test_scalar_fail_closed(k: int, p: float, seed: int, offset: int, cap: int) -> None:
    with pytest.raises(ValueError):
        _scalar_guards(k, p, seed, offset, cap)


def test_build_versions_fail_closed() -> None:
    from specdec_robustness.joint_sampler_trace_reference import _validate_build_metadata

    values = [300000, 13000, 13, 0, 88, 13000, 13000]
    assert _validate_build_metadata(values, "13.0")["nvcc_build"] == 88
    with pytest.raises(ValueError, match="differs"):
        _validate_build_metadata(values, "12.9")
    with pytest.raises(ValueError, match="invalid"):
        _validate_build_metadata(values[:-1], "13.0")


def test_compile_precedes_native_draw() -> None:
    import inspect

    from specdec_robustness.joint_sampler_trace_reference import paired_native_trace

    source = inspect.getsource(paired_native_trace)
    assert source.index("compiled = _extension") < source.index(
        "native, native_valid = sampling.top_k_top_p_sampling_from_probs"
    )


def test_invalid_fallback_preserves_negative_sample_sentinel() -> None:
    source = CUDA_SOURCE.read_text().split("// TRACED_COPY_BEGIN", 1)[1]
    invalid = source.split("valid[bx] = false;", 1)[1].split("return;", 1)[0]
    assert "r[12] = sampled_id; r[25] = 0;" in invalid
