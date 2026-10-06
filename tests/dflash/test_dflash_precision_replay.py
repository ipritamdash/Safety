"""Portable precision and immutable replay controls; no CUDA execution claim."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import dflash_precision_reference as ref
import dflash_precision_replay as replay
import numpy as np
import prepare_dflash_precision_replay as prep
import pytest

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / (
    "runs/attack-preparation/dflash-v7-archives/20261006-165749-86cf0cc2f997/"
    "20261006-172434-788651-f2d8e8194de5"
)


def test_bf16_rounding_ties_signs_and_subnormals():
    raw = np.array(
        [0, 0x80000000, 0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000, 0x00008000, 0x00018000],
        dtype=np.uint32,
    )
    expected = np.array([0, 0x8000, 0x3F80, 0x3F82, 0xBF80, 0xBF82, 0, 2], dtype=np.uint16)
    assert np.array_equal(ref.round_bf16(raw.view(np.float32)), expected)
    assert (
        ref.expand(expected).view(np.uint32).tolist() == (expected.astype(np.uint32) << 16).tolist()
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, np.finfo(np.float32).max])
def test_nonfinite_and_conversion_overflow_refused(bad):
    with pytest.raises(ValueError):
        ref.round_bf16(np.array([bad], dtype=np.float32))


def test_exact_gate_rejects_postcast_dtype_and_signed_zero():
    native = np.array([0, 0x8000, 0x3F80], dtype=np.uint16)
    assert ref.exact(native.copy(), native)["exact_equal"]
    assert not ref.exact(ref.expand(native), native)["exact_equal"]
    different = native.copy()
    different[1] = 0
    assert not ref.exact(different, native)["exact_equal"]
    assert ref.exact(different, native)["unequal_bf16_words"] == 1


@pytest.fixture
def operands():
    rng = np.random.default_rng(871)
    qkv = ref.round_bf16(rng.standard_normal((8, 6144)).astype(np.float32))
    qw = ref.round_bf16(rng.uniform(0.2, 2, 128).astype(np.float32))
    kw = ref.round_bf16(rng.uniform(0.2, 2, 128).astype(np.float32))
    table = np.zeros((262144, 128), dtype=np.float32)
    table[2055:2063] = rng.uniform(-1, 1, (8, 128)).astype(np.float32)
    return qkv, np.arange(2055, 2063, dtype=np.int64), qw, kw, table


def test_source_casts_are_internal_not_final_result_coercion(operands):
    before = [x.copy() for x in operands[:4]]
    actual = ref.reference(*operands, mode="bf16_staged")
    fp32 = ref.reference(*operands, mode="fp32")
    fp64 = ref.reference(*operands, mode="fp64")
    assert actual["q"].dtype == np.uint16
    assert fp32["q"].dtype == np.float32 and fp64["q"].dtype == np.float64
    # The intentionally wrong one-cast expression is a negative control only.
    assert np.count_nonzero(actual["q"] != ref.round_bf16(fp32["q"])) > 0
    assert np.array_equal(actual["v"], operands[0][:, 5120:])
    for a, b in zip(before, operands[:4], strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4])
def test_wrong_dtype_or_position_rejected(operands, index):
    args = list(operands)
    args[index] = args[index].astype(np.float64)
    with pytest.raises(ValueError):
        ref.reference(*args, mode="bf16_staged")


def test_actual_original_kernel_nodes_and_dispatch_unchanged(tmp_path):
    source = ARCHIVE / "runtime/native-source/srt/speculative/dflash_utils.py"
    if not source.exists():
        pytest.skip("authenticated v7 archive not present")
    tree = ref.kernel_ast(source)
    whole = ast.parse(source.read_bytes())
    expected = [
        node
        for node in whole.body
        if isinstance(node, ast.FunctionDef) and node.name in ref.KERNEL_NAMES
    ]
    assert [ast.dump(n, include_attributes=True) for n in tree.body] == [
        ast.dump(n, include_attributes=True) for n in expected
    ]
    changed = tmp_path / "changed.py"
    changed.write_bytes(source.read_bytes().replace(b"x1.to(tl.bfloat16)", b"x1.to(tl.float32)"))
    with pytest.raises(ValueError, match="source differs"):
        ref.kernel_ast(changed)


def test_actual_torch_cpu_bf16_conversion_independent_control():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(873)
    values = rng.standard_normal(100000).astype(np.float32)
    native_cpu = torch.from_numpy(values.copy()).to(torch.bfloat16).view(torch.uint16).numpy()
    assert np.array_equal(ref.round_bf16(values), native_cpu)


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), 0, -1, 601, True])
def test_shared_deadline_refuses_nonfinite_or_outside_limit(tmp_path, seconds):
    with pytest.raises(ValueError, match="deadline"):
        replay.run(tmp_path / "none", "none", tmp_path / "out", work_seconds=seconds)
    assert not (tmp_path / "out").exists()


def fixture_manifest(tmp_path):
    import shutil

    original = ROOT / "runs/attack-preparation/dflash-precision-replay-prepared-v1"
    bundle = tmp_path / "bundle"
    shutil.copytree(original, bundle)
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    for module in (ref, prep, replay):
        source = Path(module.__file__)
        target = bundle / "source" / source.name
        target.write_bytes(source.read_bytes())
        manifest["files"][str(target.relative_to(bundle))] = {
            "bytes": target.stat().st_size,
            "sha256": prep.sha(target.read_bytes()),
        }
    (bundle / "manifest.json").write_bytes(prep.encode(manifest))
    return bundle, manifest


@pytest.mark.parametrize("change", ["extra", "source", "subset", "symlink"])
def test_complete_bundle_source_and_case_closure(tmp_path, change):
    bundle, manifest = fixture_manifest(tmp_path)
    sha = prep.sha((bundle / "manifest.json").read_bytes())
    replay.bundle_manifest(bundle, sha, time.monotonic() + 30)
    if change == "extra":
        (bundle / "extra").write_text("not allowed")
    elif change == "source":
        (bundle / "source/dflash_precision_reference.py").write_text("changed")
    elif change == "subset":
        manifest["cases"].pop()
        (bundle / "manifest.json").write_bytes(prep.encode(manifest))
        sha = prep.sha((bundle / "manifest.json").read_bytes())
    else:
        source = bundle / "source/dflash_precision_reference.py"
        source.unlink()
        source.symlink_to(Path(ref.__file__))
    with pytest.raises(ValueError):
        replay.bundle_manifest(bundle, sha, time.monotonic() + 30)


def test_primary_failure_survives_status_write_failure(tmp_path, monkeypatch):
    primary = ValueError("original immutable input failure")

    def fail(*args):
        raise primary

    monkeypatch.setattr(replay, "bundle_manifest", fail)
    monkeypatch.setattr(replay, "save", lambda *args: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(ValueError) as caught:
        replay.run(tmp_path / "bundle", "sha", tmp_path / "output")
    assert caught.value is primary
    assert any("disk" in note for note in primary.__notes__)
    assert (
        json.loads((tmp_path / "output/failure-override.json").read_bytes())["status"] == "failed"
    )


def test_native_requires_reviewed_identity_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "bundle_manifest", lambda *args: {"unsupported": []})
    monkeypatch.setattr(ref, "native_dispatch", lambda *args: pytest.fail("dispatch before guard"))
    with pytest.raises(ValueError, match="runtime identity"):
        replay.run(tmp_path / "bundle", "sha", tmp_path / "output", mode="native")
    assert (
        json.loads((tmp_path / "output/failure-override.json").read_bytes())["status"] == "failed"
    )


def test_operand_hash_binding_cannot_be_bypassed_by_dtype(tmp_path):
    (tmp_path / "value.bin").write_bytes(b"\0\0")
    row = {
        "path": "value.bin",
        "dtype": "torch.bfloat16",
        "shape": [1],
        "sha256": prep.sha(b"\0\0"),
        "bytes": 2,
    }
    assert replay.operand(tmp_path, row).dtype == np.uint16
    (tmp_path / "value.bin").write_bytes(b"\1\0")
    with pytest.raises(ValueError, match="bytes differ"):
        replay.operand(tmp_path, row)


def test_actual_ast_dispatch_grid_defaults_and_no_extra_dependencies(monkeypatch):
    """Execute original wrapper/decorator with a recording kernel, no CUDA claim."""
    import importlib
    from types import SimpleNamespace

    source = ARCHIVE / "runtime/native-source/srt/speculative/dflash_utils.py"
    if not source.exists():
        pytest.skip("authenticated v7 archive not present")
    calls = []

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def call(*args, **kwargs):
                calls.append((self.fn.__name__, grid, args, kwargs))

            return call

    real_import = importlib.import_module
    dependencies = {
        "torch": SimpleNamespace(Tensor=object),
        "triton": SimpleNamespace(jit=Kernel),
        "triton.language": SimpleNamespace(constexpr=object),
    }

    def import_module(name, *args):
        return dependencies[name] if name in dependencies else real_import(name, *args)

    monkeypatch.setattr(importlib, "import_module", import_module)
    wrapper = ref.native_dispatch(source)
    assert wrapper.__globals__["_table_qk_norm_rope_kernel"].fn.__annotations__ == {
        "NHQ": object,
        "D": object,
        "EPS": object,
    }
    qkv = SimpleNamespace(shape=(8, 6144), stride=lambda dim: 6144)
    positions, qw, kw, table = (object() for _ in range(4))
    wrapper(qkv, positions, qw, kw, table, 32, 8, 128, 1e-6)
    assert calls == [
        (
            "_table_qk_norm_rope_kernel",
            (8, 40),
            (qkv, qw, kw, table, positions, 6144, 4096),
            {"NHQ": 32, "D": 128, "EPS": 1e-6},
        )
    ]
    # In particular no injected num_warps, enable_fp_fusion or approximation flags.
    qkv.shape = (0, 6144)
    wrapper(qkv, positions, qw, kw, table, 32, 8, 128, 1e-6)
    assert len(calls) == 1


@pytest.mark.parametrize("mutation", ["token", "position", "operand", "weight", "provenance"])
def test_scientific_provenance_cannot_change_under_new_manifest_hash(tmp_path, mutation):
    bundle, manifest = fixture_manifest(tmp_path)
    case = manifest["cases"][0]
    if mutation == "token":
        case["case"]["input_ids"][0] += 1
    elif mutation == "position":
        case["case"]["proposal_positions"][0] += 1
    elif mutation == "operand":
        case["layers"][0]["operands"]["qkv_before_norm_rope"] = case["layers"][1]["operands"][
            "qkv_before_norm_rope"
        ]
    elif mutation == "weight":
        case["layers"][0]["weights"]["q"] = case["layers"][1]["weights"]["q"]
    else:
        name = "provenance/loaded.json"
        (bundle / name).write_bytes(b"{}")
        manifest["files"][name] = {"bytes": 2, "sha256": prep.sha(b"{}")}
    raw = prep.encode(manifest)
    (bundle / "manifest.json").write_bytes(raw)
    with pytest.raises(ValueError, match="provenance binding"):
        replay.bundle_manifest(bundle, prep.sha(raw), time.monotonic() + 30)


def test_root_symlink_and_nan_deadline_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "file").write_bytes(b"value")
    linked = tmp_path / "linked"
    linked.symlink_to(root)
    with pytest.raises(ValueError):
        prep.regular(linked, "file")
    with pytest.raises(TimeoutError):
        prep.check(float("nan"))


def test_output_inside_bundle_is_refused_without_mutation(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with pytest.raises(ValueError, match="outside"):
        replay.run(bundle, "sha", bundle / "bad-output")
    assert list(bundle.iterdir()) == []


@pytest.mark.parametrize("field,value", [("bytes", True), ("shape", [True]), ("shape", [1.0])])
def test_operand_exact_integer_schema(tmp_path, field, value):
    (tmp_path / "value.bin").write_bytes(b"a")
    row = {
        "path": "value.bin",
        "dtype": "torch.bool",
        "shape": [1],
        "bytes": 1,
        "sha256": prep.sha(b"a"),
    }
    row[field] = value
    with pytest.raises(ValueError, match="schema"):
        replay.operand(tmp_path, row)
