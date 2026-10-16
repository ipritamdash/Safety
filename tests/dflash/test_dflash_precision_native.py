"""CPU source/API/lifecycle fixtures only; no native CUDA validation claim."""

from __future__ import annotations

import ast
import json
import pickle
import random
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import dflash_precision_native as native
import dflash_precision_replay as replay
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
JIT = ROOT / (
    "runs/attack-preparation/dflash-precision-inventory-archives/"
    "20261006-195357-b20f16dc9415/20261006-195524-388957-879fdac38ddc/"
    "runtime/triton-source/runtime/jit.py"
)


@pytest.fixture
def capture_fixture(tmp_path, monkeypatch):
    """Use the actual pinned specialization serializer with fake compiled artifacts."""
    source = ast.parse(JIT.read_bytes())
    function = next(
        n
        for n in source.body
        if isinstance(n, ast.FunctionDef) and n.name == "serialize_specialization_data"
    )
    scope = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(JIT), "exec"), scope)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))
    events = []
    knobs = SimpleNamespace(
        runtime=SimpleNamespace(
            jit_post_compile_hook=None, jit_cache_hook=None, add_stages_inspection_hook=None
        ),
        compilation=SimpleNamespace(listener=None),
        nvidia=SimpleNamespace(cuobjdump=SimpleNamespace(path="fixture-tool")),
    )
    key = ("fixture-key",)
    constants = {(7,): 32, (8,): 128, (9,): 1e-6}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(7)}
    target = SimpleNamespace(backend="cuda", arch=90, warp_size=32)
    options = SimpleNamespace(num_warps=4, num_stages=3, enable_fp_fusion=True)
    raw = scope["serialize_specialization_data"](
        "fixture.kernel", native.compiler_probe.SIGNATURE, constants, attrs, options, key, target
    )
    compiled = SimpleNamespace(
        hash="a" * 64,
        module=None,
        function=None,
        _run=None,
        asm={
            k: b"fixture" if k == "cubin" else "fixture IR"
            for k in native.compiler_probe.REQUIRED_ASM
        },
    )
    meta = cache / "kernel.json"
    meta.write_text("{}")
    compiled.metadata_group = {"kernel.json": str(meta)}

    class JITFunction:
        def __init__(self):
            self.device_caches = {}

        def run(self, *args, **kwargs):
            events.append((args, kwargs))
            if not self.device_caches:
                self.device_caches[0] = ({key: compiled},)
                knobs.runtime.jit_post_compile_hook(
                    fn=SimpleNamespace(jit_function=self),
                    is_manual_warmup=False,
                    key=key,
                    compile={"specialization_data": raw, "device": 0},
                )
            compiled.module = compiled.function = compiled._run = object()
            return compiled

    kernel = JITFunction()
    compiled.src = SimpleNamespace(fn=kernel)
    triton = SimpleNamespace(knobs=knobs)
    real_import = native.importlib.import_module
    monkeypatch.setattr(
        native.importlib,
        "import_module",
        lambda name: (
            {"triton": triton, "triton.runtime.jit": SimpleNamespace(JITFunction=JITFunction)}.get(
                name
            )
            or real_import(name)
        ),
    )

    def dispatch():
        pass

    dispatch.__globals__["_table_qk_norm_rope_kernel"] = kernel

    def artifact(argv, output, deadline):
        output.with_suffix(".stdout").write_bytes(b"fixture disassembly")
        output.with_suffix(".stderr").write_bytes(b"")

    monkeypatch.setattr(native.compiler_probe, "subprocess_artifact", artifact)
    capture = native.Capture(dispatch, tmp_path / "output", time.monotonic() + 30)
    capture.current = "prefix-8-layer0"
    return SimpleNamespace(
        capture=capture,
        kernel=kernel,
        compiled=compiled,
        knobs=knobs,
        raw=raw,
        events=events,
        tmp=tmp_path,
        target=target,
    )


def invoke(fixture):
    return fixture.kernel.run(
        *(object() for _ in range(5)),
        6144,
        4096,
        grid=(8, 40),
        warmup=False,
        NHQ=32,
        D=128,
        EPS=1e-6,
    )


def test_actual_serializer_artifacts_and_cache_hit_are_captured_without_altering_call(
    capture_fixture,
):
    f = capture_fixture
    before = f.capture.original_run
    assert invoke(f) is f.compiled
    f.capture.current = "prefix-8-layer1"
    assert invoke(f) is f.compiled
    assert len(f.events) == len(f.capture.calls) == 2
    assert len(f.capture.specializations) == 1
    folder = f.tmp / "output/specializations" / ("a" * 64)
    assert (folder / "official-specialization.json").read_bytes() == f.raw.encode()
    assert json.loads(f.raw)["attrs_keys"] == [[i] for i in range(7)]
    for extension in native.compiler_probe.REQUIRED_ASM:
        assert (folder / ("kernel." + extension)).read_bytes()
    f.capture.close()
    assert f.kernel.run == before and "run" not in vars(f.kernel)
    assert f.knobs.runtime.jit_post_compile_hook is None


@pytest.mark.parametrize("defect", ["artifact", "source", "handles", "layout"])
def test_native_capture_defect_is_charged_and_restoration_still_runs(capture_fixture, defect):
    f = capture_fixture
    if defect == "artifact":
        del f.compiled.asm["ptx"]
    elif defect == "source":
        f.compiled.src.fn = object()
    elif defect == "handles":
        f.compiled.module = object()
    with pytest.raises(ValueError):
        if defect == "layout":
            f.kernel.run(
                *(object() for _ in range(5)),
                1,
                4096,
                grid=(8, 40),
                warmup=False,
                NHQ=32,
                D=128,
                EPS=1e-6,
            )
        else:
            invoke(f)
    assert len(f.capture.calls) == (0 if defect == "layout" else 1)
    f.capture.close()
    assert f.knobs.runtime.jit_post_compile_hook is None


def test_rng_restore_attempts_all_streams_despite_evidence_failure(tmp_path, monkeypatch):
    events = []
    state = SimpleNamespace(numpy=lambda: np.array([1, 2], dtype="u1"))
    torch = SimpleNamespace(
        get_rng_state=lambda: state,
        set_rng_state=lambda v: events.append("cpu"),
        equal=lambda a, b: True,
        cuda=SimpleNamespace(
            get_rng_state=lambda d: state, set_rng_state=lambda v, d: events.append("cuda")
        ),
    )
    before = (random.getstate(), np.random.get_state(), state, state)
    random.random()
    np.random.random()
    real = Path.write_bytes

    def write(path, value):
        if path.name == "rng-cleanup-before-restore-0.bin":
            raise OSError("raw evidence write")
        return real(path, value)

    monkeypatch.setattr(Path, "write_bytes", write)
    with pytest.raises(OSError, match="raw evidence write"):
        replay.restore_rng(torch, before, tmp_path)
    assert events == ["cpu", "cuda"]
    assert pickle.dumps(before[:2], protocol=4) == pickle.dumps(
        (random.getstate(), np.random.get_state()), protocol=4
    )
    assert (tmp_path / "rng-python-numpy-restored.pkl").exists()


def test_idle_requires_success_and_empty_actual_stdout(tmp_path, monkeypatch):
    monkeypatch.setattr(
        native.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(stdout=b"1234\n", stderr=b"", returncode=0),
    )
    with pytest.raises(RuntimeError, match="compute-process"):
        native.idle(tmp_path, "idle", time.monotonic() + 30)
    assert (tmp_path / "idle.stdout").read_bytes() == b"1234\n"


def test_actual_bounded_child_stopped_and_cleanup_idle_failure_retained(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    (bundle / "source").mkdir(parents=True)
    (bundle / "source/dflash_precision_replay.py").write_text(
        'import time\nprint("inert fixture",flush=True)\ntime.sleep(10)\n'
    )
    monkeypatch.setattr(replay, "bundle_manifest", lambda *a: {})
    calls = []

    def idle(output, label, deadline):
        calls.append(label)
        if label == "cleanup-idle":
            raise RuntimeError("fixture idle cannot certify")

    monkeypatch.setattr(native, "idle", idle)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        native.collect(bundle, "fixture", tmp_path / "output", work_seconds=0.4)
    assert calls == ["idle-before", "cleanup-idle"]
    assert any("cannot certify" in note for note in caught.value.__notes__)
    result = json.loads((tmp_path / "output/status.json").read_bytes())
    assert result["child_stopped"] is True and result["status"] == "failed"
    assert (tmp_path / "output/failure-override.json").exists()


def test_import_is_allocation_free(tmp_path):
    code = """import sys,importlib
class Reject:
 def find_spec(self,name,*args):
  if name.split('.')[0] in {'torch','triton','modal','transformers'}:
   raise RuntimeError('unexpected import '+name)
sys.meta_path.insert(0,Reject())
importlib.import_module('dflash_precision_native')
"""
    result = subprocess.run(
        [__import__("sys").executable, "-B", "-c", code],
        capture_output=True,
        check=False,
        cwd=ROOT / "scripts",
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mutate_readonly", [False, True])
def test_actual_torch_cpu_raw_layout_roundtrip_fixture(tmp_path, monkeypatch, mutate_readonly):
    """Actual Tensor view/stride/copy APIs, CUDA move stubbed; no native result."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    args = (
        np.full((8, 6144), 0x3F80, dtype="u2"),
        np.arange(8, dtype="i8"),
        np.full(128, 0x3F80, dtype="u2"),
        np.full(128, 0x3F80, dtype="u2"),
        np.zeros((262144, 128), dtype="f4"),
    )
    calls = []

    def dispatch(qkv, positions, qw, kw, table, *constants):
        calls.append(constants)
        assert qkv.dtype is torch.bfloat16 and qkv.stride() == (6144, 1)
        if mutate_readonly:
            kw.add_(1)

    if mutate_readonly:
        with pytest.raises(ValueError, match="read-only native operand changed"):
            replay.native_one(dispatch, torch, args, tmp_path / "output", time.monotonic() + 30)
    else:
        result = replay.native_one(
            dispatch, torch, args, tmp_path / "output", time.monotonic() + 30
        )
        assert np.array_equal(result["q"], args[0][:, :4096])
        assert np.array_equal(result["k"], args[0][:, 4096:5120])
        assert np.array_equal(result["v"], args[0][:, 5120:])
        assert (tmp_path / "output/synchronized.json").exists()
    assert calls == [(32, 8, 128, 1e-6)]
