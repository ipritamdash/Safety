"""CPU lifecycle/source-dispatch fixtures, never evidence of real Triton compilation."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import dflash_precision_compiler_probe as probe
import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL = (
    ROOT
    / "runs/attack-preparation/dflash-precision-replay-prepared-v1"
    / "native/srt/speculative/dflash_utils.py"
)


def test_actual_original_ast_keeps_both_definitions_and_never_invokes():
    calls = []

    def decorate(fn):
        calls.append(fn)
        return fn

    native = probe.original_kernel(
        KERNEL,
        SimpleNamespace(jit=decorate),
        SimpleNamespace(constexpr=object),
        SimpleNamespace(Tensor=object),
    )
    assert calls == [native]
    assert native.__code__.co_filename == str(KERNEL)
    assert native.__globals__["table_qk_norm_rope_"].__code__.co_filename == str(KERNEL)
    original = ast.parse(KERNEL.read_bytes())
    expected = next(
        n
        for n in original.body
        if isinstance(n, ast.FunctionDef) and n.name == "_table_qk_norm_rope_kernel"
    )
    assert native.__code__.co_firstlineno == expected.decorator_list[0].lineno
    assert native.__annotations__ == {"NHQ": object, "D": object, "EPS": object}


def test_kernel_whole_source_pin_is_not_weakened(tmp_path):
    copy = tmp_path / "kernel.py"
    copy.write_bytes(KERNEL.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="whole-file hash"):
        probe.original_kernel(copy, None, None, None)


@pytest.fixture
def compile_fixture(tmp_path, monkeypatch):
    stage, output, package = (tmp_path / name for name in ("stage", "output", "package"))
    output.mkdir()
    (stage / "native").mkdir(parents=True)
    (stage / "native/dflash_utils.py").write_bytes(KERNEL.read_bytes())
    package.mkdir()
    tools = {}
    for name in ("ptxas", "cuobjdump"):
        path = package / name
        path.write_bytes(b"CPU test tool; not actual native compiler")
        tools[name] = path
    libdevice = package / "backends/nvidia/lib/libdevice.10.bc"
    libdevice.parent.mkdir(parents=True)
    libdevice.write_bytes(b"fixture libdevice")
    identity = {
        "torch": "fixture",
        "torch_git": "fixture-git",
        "cuda": "fixture-cuda",
        "triton": "fixture",
    }
    guard = {
        "runtime_identity": identity,
        "package": str(package),
        "files": {
            name: probe.digest_file(path, time.monotonic() + 30) for name, path in tools.items()
        },
    }
    monkeypatch.setattr(probe, "guard", lambda *a: guard)
    calls = []

    class Driver:
        _active = None
        _default = None

        @property
        def active(self):
            pytest.fail("native driver reached")

        @property
        def default(self):
            pytest.fail("native driver reached")

    class JIT:
        def run(self):
            pytest.fail("JIT kernel execution reached")

    class Compiled:
        def _init_handles(self):
            pytest.fail("native handles reached")

    cuda = SimpleNamespace(
        _lazy_init=lambda: None,
        is_available=lambda: False,
        device_count=lambda: 0,
        init=lambda: None,
    )
    torch = SimpleNamespace(
        __version__="fixture",
        Tensor=object,
        cuda=cuda,
        version=SimpleNamespace(git_version="fixture-git", cuda="fixture-cuda"),
    )

    class Backend:
        instrumentation = None

        def parse_options(self, options):
            calls.append(("options", options))
            return SimpleNamespace(**options, extern_libs=(("libdevice", str(libdevice)),))

    def make_source(kernel, signature, constants, attrs):
        calls.append(("ASTSource", signature, constants, attrs))
        return SimpleNamespace(fn=kernel)

    def compile_source(source, *, target, options):
        calls.append(("compile", vars(target), options))
        compiled = Compiled()
        compiled.module = compiled.function = compiled._run = None
        compiled.hash = "fixture-cache-key"
        compiled.asm = {
            name: b"fixture cubin" if name == "cubin" else "fixture IR " + name
            for name in probe.REQUIRED_ASM
        }
        cache = output / "compiler-cache" / str(len(calls))
        cache.mkdir(parents=True)
        (cache / "kernel.json").write_text('{"scope":"CPU fixture"}')
        compiled.metadata_group = {"kernel.json": str(cache / "kernel.json")}
        return compiled

    compiler = SimpleNamespace(
        CompiledKernel=Compiled,
        make_backend=lambda target: Backend(),
        ASTSource=make_source,
        compile=compile_source,
    )
    triton = SimpleNamespace(
        __version__="fixture",
        jit=lambda fn: fn,
        knobs=SimpleNamespace(
            nvidia=SimpleNamespace(**{n: SimpleNamespace(path=str(p)) for n, p in tools.items()}),
            runtime=SimpleNamespace(add_stages_inspection_hook=None),
        ),
    )
    modules = {
        "torch": torch,
        "triton": triton,
        "triton.language": SimpleNamespace(constexpr=object),
        "triton.compiler.compiler": compiler,
        "triton.backends.compiler": SimpleNamespace(
            GPUTarget=lambda b, a, w: SimpleNamespace(backend=b, arch=a, warp_size=w)
        ),
        "triton.runtime.jit": SimpleNamespace(JITFunction=JIT),
        "triton.runtime.driver": SimpleNamespace(DriverConfig=Driver, driver=Driver()),
        "triton._C.libtriton": SimpleNamespace(get_cache_invalidating_env_vars=lambda: {}),
    }
    real = probe.importlib.import_module
    monkeypatch.setattr(
        probe.importlib,
        "import_module",
        lambda name: modules[name] if name in modules else real(name),
    )

    def tool(argv, path, deadline):
        probe.check(deadline)
        path.with_suffix(".stdout").write_bytes(b"CPU fixture tool output")
        path.with_suffix(".stderr").write_bytes(b"")

    monkeypatch.setattr(probe, "subprocess_artifact", tool)
    return SimpleNamespace(
        stage=stage,
        output=output,
        calls=calls,
        modules=modules,
        driver=Driver,
        jit=JIT,
        compiled=Compiled,
        compiler=compiler,
        cuda=cuda,
        originals=(Driver.active, Driver.default, JIT.run, Compiled._init_handles, cuda._lazy_init),
    )


def test_compile_uses_original_ast_explicit_target_two_attrs_all_raw_stages(compile_fixture):
    f = compile_fixture
    result = probe.compile_child(f.stage, f.output, time.monotonic() + 100)
    assert result["status"] == "compiled_pending_independent_audit"
    assert result["native_operator_executed"] is False
    assert result["forbidden_calls"] == []
    ast_calls = [c for c in f.calls if c[0] == "ASTSource"]
    assert len(ast_calls) == 2
    assert ast_calls[0][1:] == (probe.SIGNATURE, probe.CONSTANTS, {})
    assert ast_calls[1][3] == {(i,): [["tt.divisibility", 16]] for i in range(7)}
    assert all(
        c[1] == {"backend": "cuda", "arch": 90, "warp_size": 32}
        for c in f.calls
        if c[0] == "compile"
    )
    for name in ("unasserted_alignment", "prospective_divisibility16"):
        for suffix in probe.REQUIRED_ASM:
            assert (f.output / name / ("kernel." + suffix)).read_bytes()
    assert (
        f.driver.active,
        f.driver.default,
        f.jit.run,
        f.compiled._init_handles,
        f.cuda._lazy_init,
    ) == f.originals
    assert (f.output / "runtime-guard-before.json").read_bytes() == (
        f.output / "runtime-guard-after.json"
    ).read_bytes()


@pytest.mark.parametrize("operation", ["driver", "jit", "handles", "cuda"])
def test_forbidden_runtime_attempt_fails_and_restores(compile_fixture, operation):
    f = compile_fixture

    def bad(*args, **kwargs):
        if operation == "driver":
            return f.modules["triton.runtime.driver"].driver.active
        if operation == "jit":
            return f.jit().run()
        if operation == "handles":
            return f.compiled()._init_handles()
        return f.cuda.is_available()

    f.compiler.compile = bad
    with pytest.raises(RuntimeError, match="must never"):
        probe.compile_child(f.stage, f.output, time.monotonic() + 100)
    assert (
        f.driver.active,
        f.driver.default,
        f.jit.run,
        f.compiled._init_handles,
        f.cuda._lazy_init,
    ) == f.originals
    assert json.loads((f.output / "failure-override.json").read_bytes())["forbidden_calls"]


@pytest.mark.parametrize("broken", ["missing_ir", "native_handle", "cache_escape"])
def test_incomplete_or_native_result_refused(compile_fixture, broken):
    f = compile_fixture
    original = f.compiler.compile

    def compile_(*args, **kwargs):
        result = original(*args, **kwargs)
        if broken == "missing_ir":
            del result.asm["llir"]
        elif broken == "native_handle":
            result.module = "forbidden-loaded-module"
        else:
            result.metadata_group = {"kernel.json": str(f.stage / "native/dflash_utils.py")}
        return result

    f.compiler.compile = compile_
    with pytest.raises(ValueError):
        probe.compile_child(f.stage, f.output, time.monotonic() + 100)
    assert (f.output / "failure-override.json").exists()


def test_source_after_guard_failure_preserved(compile_fixture, monkeypatch):
    f = compile_fixture
    original = probe.guard
    calls = []

    def guard(*args):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("actual package mutation")
        return original(*args)

    monkeypatch.setattr(probe, "guard", guard)
    with pytest.raises(ValueError, match="package mutation"):
        probe.compile_child(f.stage, f.output, time.monotonic() + 100)
    assert json.loads((f.output / "compiler-status.json").read_bytes())["status"] == "failed"


def test_primary_error_survives_cleanup_and_record_failures(compile_fixture, monkeypatch):
    f = compile_fixture
    primary = RuntimeError("primary compiler error")

    def fail(*args, **kwargs):
        raise primary

    f.compiler.compile = fail
    monkeypatch.setattr(probe.gc, "collect", lambda: (_ for _ in ()).throw(OSError("gc failure")))
    original = probe.record

    def record(path, value):
        if path.name in ("failure-override.json", "compiler-status.json"):
            raise OSError("evidence failure")
        original(path, value)

    monkeypatch.setattr(probe, "record", record)
    with pytest.raises(RuntimeError) as caught:
        probe.compile_child(f.stage, f.output, time.monotonic() + 100)
    assert caught.value is primary
    assert any("gc failure" in n for n in primary.__notes__)
    assert any("evidence failure" in n for n in primary.__notes__)


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), 0, -1, 121, True])
def test_invalid_limit_refused_before_output(tmp_path, seconds):
    with pytest.raises(ValueError):
        probe.collect(tmp_path, tmp_path / "out", work_seconds=seconds)
    assert not (tmp_path / "out").exists()


def test_real_child_deadline_stops_process_and_preserves_raw_output(tmp_path, monkeypatch):
    script = tmp_path / "inert_child.py"
    script.write_text(
        'import time\nprint("inert CPU deadline fixture",flush=True)\ntime.sleep(10)\n'
    )
    monkeypatch.setattr(probe, "__file__", str(script))
    with pytest.raises(subprocess.TimeoutExpired):
        probe.collect(tmp_path, tmp_path / "out", work_seconds=0.3)
    result = json.loads((tmp_path / "out/inventory.json").read_bytes())
    assert result["child_stopped"] is True
    assert result["status"] == "failed"
    assert (tmp_path / "out/child.stdout").read_text().strip() == "inert CPU deadline fixture"
    assert (tmp_path / "out/failure-override.json").exists()


def test_inert_zero_exit_without_complete_artifacts_is_failure(tmp_path, monkeypatch):
    script = tmp_path / "incomplete_child.py"
    script.write_text('print("CPU incomplete fixture")\n')
    monkeypatch.setattr(probe, "__file__", str(script))
    with pytest.raises(FileNotFoundError):
        probe.collect(tmp_path, tmp_path / "out", work_seconds=5)
    assert (tmp_path / "out/failure-override.json").exists()


def test_actual_child_temporary_partial_files_survive_deadline(tmp_path, monkeypatch):
    script = tmp_path / "temporary_child.py"
    script.write_text(
        "import os,tempfile,time\n"
        "for suffix in ('.ptx','.log','.o'):\n"
        " with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as stream:\n"
        "  stream.write(('partial CPU fixture '+suffix).encode());stream.flush()\n"
        "  os.fsync(stream.fileno())\n"
        "print('temporary CPU fixture ready',flush=True)\n"
        "time.sleep(10)\n"
    )
    monkeypatch.setattr(probe, "__file__", str(script))
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(name, str(tmp_path / "unretained-inherited-path"))
    with pytest.raises(subprocess.TimeoutExpired):
        probe.collect(tmp_path, tmp_path / "out", work_seconds=0.5)
    output = tmp_path / "out"
    result = json.loads((output / "inventory.json").read_bytes())
    assert result["status"] == "failed" and result["child_stopped"] is True
    assert (output / "child.stdout").read_text().strip() == "temporary CPU fixture ready"
    temporary = output / "compiler-temporary"
    artifacts = {path.suffix: path.read_bytes() for path in temporary.iterdir()}
    assert artifacts == {
        suffix: ("partial CPU fixture " + suffix).encode() for suffix in (".ptx", ".log", ".o")
    }
    explicit = json.loads((output / "prospective-environment.json").read_bytes())["explicit"]
    assert all(explicit[name] == str(temporary.resolve()) for name in ("TMPDIR", "TMP", "TEMP"))
    assert (output / "failure-override.json").exists()


def test_import_has_no_native_or_sdk_activity():
    code = """
import sys,importlib.util
class Reject:
 def find_spec(self,name,*args):
  if name.split('.')[0] in {'torch','triton','modal','transformers'}:
   raise RuntimeError('unexpected runtime import')
sys.meta_path.insert(0,Reject())
s=importlib.util.spec_from_file_location('probe_no_activity',sys.argv[1])
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, probe.__file__],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def guard_fixture(tmp_path, monkeypatch):
    """132 synthetic file records exercise closure logic, not package provenance."""
    package, torch, stage = (tmp_path / x for x in ("triton", "torch", "stage"))
    for path in (package, torch, stage / "guards"):
        path.mkdir(parents=True)
    (torch / "__init__.py").write_bytes(b"fixture torch source")
    names = (
        ["__init__.py"]
        + [f"source{i}.py" for i in range(114)]
        + [f"library{i}.so" for i in range(17)]
    )
    rows = {}
    for name in names:
        raw = ("fixture package member " + name).encode()
        (package / name).write_bytes(raw)
        rows[name] = {"bytes": len(raw), "sha256": probe.sha(raw), "retained": name.endswith(".py")}
    package_raw = probe.encode(rows)
    identity_raw = probe.encode(
        {"sources": {"torch": probe.sha((torch / "__init__.py").read_bytes())}}
    )
    (stage / "guards/runtime-identity.json").write_bytes(identity_raw)
    (stage / "guards/triton-package-byte-inventory.json").write_bytes(package_raw)
    monkeypatch.setattr(probe, "IDENTITY_SHA", probe.sha(identity_raw))
    monkeypatch.setattr(probe, "PACKAGE_SHA", probe.sha(package_raw))
    for name in ("torch", "triton"):
        for kind in ("METADATA", "RECORD"):
            (stage / "guards" / (name + "-" + kind)).write_text(name + " fixture " + kind)
    monkeypatch.setattr(
        probe.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(
            origin=str((torch if name == "torch" else package) / "__init__.py")
        ),
    )
    monkeypatch.setattr(
        probe.importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(read_text=lambda kind: name + " fixture " + kind),
    )
    return stage, package


def test_complete132_member_guard_records_all_bytes(guard_fixture):
    stage, _ = guard_fixture
    actual = probe.guard(stage, time.monotonic() + 20)
    assert len(actual["files"]) == 132
    assert sum(name.endswith(".py") for name in actual["files"]) == 115


@pytest.mark.parametrize("mutation", ["source", "extra", "missing", "symlink"])
def test_compiler_package_guard_refuses_closure_mutations(guard_fixture, mutation):
    stage, package = guard_fixture
    if mutation == "source":
        (package / "source0.py").write_bytes(b"altered")
    elif mutation == "extra":
        (package / "extra.py").write_bytes(b"extra")
    elif mutation == "missing":
        (package / "source0.py").unlink()
    else:
        (package / "extra.py").symlink_to(package / "source0.py")
    with pytest.raises(ValueError):
        probe.guard(stage, time.monotonic() + 20)


@pytest.mark.parametrize("body_error", [False, True])
def test_raw_stream_close_preserves_primary_and_every_secondary(tmp_path, monkeypatch, body_error):
    import io

    class BrokenClose(io.BytesIO):
        def close(self):
            raise OSError("fixture stream close failed")

    monkeypatch.setattr(Path, "open", lambda *a, **kw: BrokenClose())
    primary = ValueError("primary child timeout fixture")
    with (
        pytest.raises(ValueError if body_error else OSError) as caught,
        probe.raw_streams(tmp_path / "stdout", tmp_path / "stderr"),
    ):
        if body_error:
            raise primary
    if body_error:
        assert caught.value is primary
        assert len(primary.__notes__) == 2
    else:
        assert "fixture stream close failed" in caught.value.__notes__[0]
