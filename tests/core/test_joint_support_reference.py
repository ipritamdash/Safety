"""CPU guards only; these tests do not establish CUDA numerical parity."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from specdec_robustness.joint_support_reference import (
    SAMPLING_SHA256,
    _row_check,
    audit_source,
    construct_support_reference,
)


def test_installed_identity_rejects_modified_bytes(tmp_path: Path) -> None:
    root = tmp_path / "flashinfer"
    root.mkdir()
    (root / "sampling.cuh").write_bytes(b"untrusted header")
    with pytest.raises(ValueError, match="identity mismatch"):
        audit_source(tmp_path, "0.6.18")


def test_version_checked_before_header_read(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires flashinfer-python"):
        audit_source(tmp_path, "0.6.19")


def test_archived_header_identity() -> None:
    root = Path(__file__).resolve().parents[2] / "runs/astra-sampling-design/wheel-sources"
    include = root / "flashinfer/data/include"
    if not include.exists():
        pytest.skip("archived pinned wheel sources absent")
    assert audit_source(include, "0.6.18")["sampling_sha256"] == SAMPLING_SHA256


def test_cpu_tensor_rejected_before_compilation() -> None:
    with pytest.raises(ValueError, match="FP32 CUDA row"):
        _row_check(SimpleNamespace(is_cuda=False), SimpleNamespace(float32="float32"))


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k_rejected_without_torch(k: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        construct_support_reference(None, k, 0.9)  # type: ignore[arg-type]


@pytest.mark.parametrize("p", [0.0, 1.1, float("nan"), float("inf")])
def test_invalid_p_rejected_without_torch(p: float) -> None:
    with pytest.raises(ValueError, match="finite in"):
        construct_support_reference(None, 1, p)


def test_cache_identity_tracks_source_and_runtime() -> None:
    from specdec_robustness.joint_support_reference import _extension_identity

    first = _extension_identity({"version": "0.6.18"}, "source-a")
    assert first != _extension_identity({"version": "0.6.18"}, "source-b")
    assert first != _extension_identity({"version": "0.6.19"}, "source-a")


def test_partial_installed_includes_rejected(tmp_path: Path) -> None:
    from specdec_robustness.joint_support_reference import _include_dependencies

    (tmp_path / "flashinfer").mkdir()
    (tmp_path / "flashinfer/sampling.cuh").write_text('#include "missing.cuh"\n')
    with pytest.raises(ValueError, match="dependency missing"):
        _include_dependencies(tmp_path)


def test_recursive_installed_include_identity(tmp_path: Path) -> None:
    from specdec_robustness.joint_support_reference import _include_dependencies

    (tmp_path / "flashinfer").mkdir()
    (tmp_path / "flashinfer/sampling.cuh").write_text('#include "dependency.cuh"\n')
    dep = tmp_path / "flashinfer/dependency.cuh"
    dep.write_text("first")
    before = _include_dependencies(tmp_path)
    dep.write_text("second")
    after = _include_dependencies(tmp_path)
    assert before["flashinfer/dependency.cuh"] != after["flashinfer/dependency.cuh"]


def test_launch_metadata_does_not_rebuild_extension() -> None:
    from specdec_robustness.joint_support_reference import _extension_identity

    runtime = {"compute_capability": [9, 0], "cxx": "compiler-a"}
    identity = _extension_identity({**runtime, "vec_size": 1, "block_threads": 1024}, "same")
    assert identity == _extension_identity({**runtime, "vec_size": 4, "block_threads": 512}, "same")
    assert identity != _extension_identity({**runtime, "cxx": "compiler-b"}, "same")
    assert identity != _extension_identity({**runtime, "compute_capability": [8, 0]}, "same")
    assert identity != _extension_identity(runtime, "changed")


def test_quoted_sdk_include_resolved_separately(tmp_path: Path) -> None:
    from specdec_robustness.joint_support_reference import _include_dependencies

    root = tmp_path / "local"
    (root / "flashinfer").mkdir(parents=True)
    (root / "flashinfer/sampling.cuh").write_text('#include "cuda_runtime.h"\n')
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "cuda_runtime.h").write_text("sdk-header")
    hashes = _include_dependencies(root, (sdk,))
    assert "sdk:" + str((sdk / "cuda_runtime.h").resolve()) in hashes


def test_cuda_flags_restore_only_required_header_conversions() -> None:
    from specdec_robustness.joint_support_reference import CUDA_FLAGS

    assert CUDA_FLAGS == (
        "-O3",
        "--use_fast_math",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    )
    # Operator-disabling macros need no change for the observed cast failures.
    assert not any(
        "NO_HALF_OPERATORS" in flag or "NO_HALF2_OPERATORS" in flag for flag in CUDA_FLAGS
    )
