"""CPU compiler artifacts only; no wrapper/JIT execution, CUDA API, model or SDK.

Two prospective alignment contracts are compiled and retained. They do not
reconstruct v7's unrecorded specialization/options or establish numeric parity.
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
KERNEL_SHA = "dbb3bb6d6a9939d888a7c4e1630080ec3c29a2a4277d1c59e6c5a0f75fd4b4d5"
IDENTITY_SHA = "3b2d98d97f80f2cb8bc6045fde4a4b97f126d90b21e3b628d99387cb3285bb11"
PACKAGE_SHA = "c12b5752e8f6789687a09f3ec9d377f6274a4358adfb606eada2bbf339a37b41"
SIGNATURE = {
    "qkv_ptr": "*bf16",
    "q_weight_ptr": "*bf16",
    "k_weight_ptr": "*bf16",
    "cos_sin_ptr": "*fp32",
    "pos_ptr": "*i64",
    "row_stride": "i32",
    "q_size": "i32",
    "NHQ": "constexpr",
    "D": "constexpr",
    "EPS": "constexpr",
}
CONSTANTS = {"NHQ": 32, "D": 128, "EPS": 1e-6}
OPTIONS = {
    "num_warps": 4,
    "num_ctas": 1,
    "num_stages": 3,
    "arch": "sm90",
    "enable_fp_fusion": True,
    "enable_reflect_ftz": True,
    "debug": False,
    "instrumentation_mode": "",
    "ptx_options": None,
    "ir_override": None,
}
ENV_PREFIXES = ("TRITON_", "LLVM_", "MLIR_", "NVPTX_", "PTXAS_")
ENV_NAMES = {"DISABLE_LLVM_OPT", "DISABLE_PTXAS_OPT", "USE_IR_LOC", "CUDA_VISIBLE_DEVICES"}
REQUIRED_ASM = {"source", "ttir", "ttgir", "llir", "ptx", "cubin"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def note(primary: BaseException, secondary: BaseException) -> None:
    value = "secondary compiler evidence/cleanup failure: " + repr(secondary)
    if hasattr(primary, "add_note"):
        primary.add_note(value)
    else:
        primary.__dict__.setdefault("__notes__", []).append(value)


def check(deadline: float) -> None:
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise TimeoutError("shared CPU compiler deadline exhausted")


def exclusive(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("xb")
    primary = None
    try:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            stream.close()
        except BaseException as secondary:
            if primary is None:
                raise
            note(primary, secondary)


def record(path: Path, value: Any) -> None:
    exclusive(path, encode(value))


def regular(root: Path, name: str) -> Path:
    relative = Path(name)
    if not name or relative.is_absolute() or relative.as_posix() != name or ".." in relative.parts:
        raise ValueError("canonical package/asset path required")
    current = root
    for part in relative.parts:
        if current.is_symlink():
            raise ValueError("symlink in guarded path")
        current /= part
    if current.is_symlink() or not current.is_file():
        raise ValueError("regular guarded file required: " + name)
    return current


def digest_file(path: Path, deadline: float) -> dict[str, Any]:
    digest, size = hashlib.sha256(), 0
    check(deadline)
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            check(deadline)
            digest.update(chunk)
            size += len(chunk)
    check(deadline)
    return {"bytes": size, "sha256": digest.hexdigest()}


def guard(stage: Path, deadline: float) -> dict[str, Any]:
    check(deadline)
    identity_raw = regular(stage, "guards/runtime-identity.json").read_bytes()
    package_raw = regular(stage, "guards/triton-package-byte-inventory.json").read_bytes()
    if sha(identity_raw) != IDENTITY_SHA or sha(package_raw) != PACKAGE_SHA:
        raise ValueError("authenticated inventoried runtime guards differ")
    identity, expected = json.loads(identity_raw), json.loads(package_raw)
    roots = {}
    for name in ("torch", "triton"):
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ImportError("inventoried runtime package missing: " + name)
        path = Path(spec.origin)
        if path.is_symlink() or not path.is_file():
            raise ValueError("regular installed package source required")
        roots[name] = path.parent
        for kind in ("METADATA", "RECORD"):
            text = importlib.metadata.distribution(name).read_text(kind)
            if text is None or text.encode().decode() != text:
                raise ValueError("exact UTF8 wheel metadata required")
            pinned = regular(stage, f"guards/{name}-{kind}").read_bytes()
            if text.encode() != pinned:
                raise ValueError("installed wheel metadata differs: " + name + "-" + kind)
        check(deadline)
    package = roots["triton"]
    selected = set()
    for path in package.rglob("*"):
        check(deadline)
        if path.is_symlink():
            raise ValueError("linked inventoried package member")
        if (
            path.is_file()
            and "__pycache__" not in path.parts
            and (
                path.suffix in (".py", ".so", ".bc")
                or path.name in ("ptxas", "cuobjdump", "nvdisasm")
            )
        ):
            selected.add(str(path.relative_to(package)))
    if selected != set(expected) or len(selected) != 132:
        raise ValueError("complete 132-file inventoried source/binary closure differs")
    actual = {}
    for name, row in expected.items():
        actual[name] = digest_file(regular(package, name), deadline)
        if actual[name] != {"bytes": row["bytes"], "sha256": row["sha256"]}:
            raise ValueError("installed compiler source/binary changed: " + name)
    torch_file = regular(roots["torch"], "__init__.py")
    if digest_file(torch_file, deadline)["sha256"] != identity["sources"]["torch"]:
        raise ValueError("inventoried Torch source differs")
    return {"runtime_identity": identity, "package": str(package), "files": actual}


def original_kernel(source: Path, triton: Any, tl: Any, torch: Any) -> Any:
    raw = source.read_bytes()
    if sha(raw) != KERNEL_SHA:
        raise ValueError("original native kernel whole-file hash differs")
    tree = ast.parse(raw, filename=str(source))
    names = ("_table_qk_norm_rope_kernel", "table_qk_norm_rope_")
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if [n.name for n in nodes] != list(names):
        raise ValueError("original kernel/wrapper AST definitions required")
    namespace = {
        "triton": triton,
        "tl": tl,
        "torch": torch,
        "__name__": "dflash_cpu_compiler_original_kernel",
    }
    # JIT decoration defines the AST holder. Neither JIT.run nor the wrapper is called.
    exec(
        compile(
            ast.Module(body=list(nodes), type_ignores=[]), str(source), "exec", dont_inherit=True
        ),
        namespace,
    )
    return namespace[names[0]]


@contextmanager
def raw_streams(*paths: Path) -> Iterator[list[BinaryIO]]:
    streams: list[BinaryIO] = []
    primary = None
    try:
        for path in paths:
            streams.append(path.open("xb"))
        yield streams
    except BaseException as error:
        primary = error
        raise
    finally:
        cleanup = None
        for stream in reversed(streams):
            try:
                stream.close()
            except BaseException as secondary:
                if primary is not None:
                    note(primary, secondary)
                elif cleanup is None:
                    cleanup = secondary
                else:
                    note(cleanup, secondary)
        if cleanup is not None and primary is None:
            raise cleanup


def subprocess_artifact(argv: list[str], output: Path, deadline: float) -> None:
    check(deadline)
    with raw_streams(output.with_suffix(".stdout"), output.with_suffix(".stderr")) as streams:
        stdout, stderr = streams
        subprocess.run(
            argv, stdout=stdout, stderr=stderr, timeout=deadline - time.monotonic(), check=True
        )
    check(deadline)


def compile_child(stage: Path, output: Path, deadline: float) -> dict[str, Any]:
    check(deadline)
    if not 0 < deadline - time.monotonic() <= 120:
        raise ValueError("finite unexpired shared CPU compiler ceiling120 required")
    report: dict[str, Any] = {
        "status": "compiling",
        "native_operator_executed": False,
        "model_loaded": False,
        "gpu": False,
        "original_v7_options_recovered": False,
        "original_v7_gate_changed": False,
        "configurations": [],
        "forbidden_calls": [],
    }
    primary = None
    restorations: list[tuple[Any, str, Any]] = []
    try:
        before = guard(stage, deadline)
        record(output / "runtime-guard-before.json", before)
        torch = importlib.import_module("torch")
        triton = importlib.import_module("triton")
        tl = importlib.import_module("triton.language")
        compiler = importlib.import_module("triton.compiler.compiler")
        backend_module = importlib.import_module("triton.backends.compiler")
        jit = importlib.import_module("triton.runtime.jit")
        driver = importlib.import_module("triton.runtime.driver")
        lib = importlib.import_module("triton._C.libtriton")
        actual = {
            "torch": str(torch.__version__),
            "torch_git": torch.version.git_version,
            "cuda": torch.version.cuda,
            "triton": triton.__version__,
        }
        if any(actual[k] != before["runtime_identity"][k] for k in actual):
            raise ValueError("actual imported package version differs from inventoried runtime")
        if driver.driver._active is not None or driver.driver._default is not None:
            raise ValueError("native driver was initialized before CPU compilation")

        def forbidden(*args: Any, **kwargs: Any) -> Any:
            report["forbidden_calls"].append("native driver/JIT/handle/CUDA attempt")
            raise RuntimeError("CPU compiler must never initialize driver, execute JIT or use CUDA")

        for owner, name, replacement in (
            (driver.DriverConfig, "active", property(forbidden)),
            (driver.DriverConfig, "default", property(forbidden)),
            (compiler.CompiledKernel, "_init_handles", forbidden),
            (jit.JITFunction, "run", forbidden),
            (torch.cuda, "_lazy_init", forbidden),
            (torch.cuda, "is_available", forbidden),
            (torch.cuda, "device_count", forbidden),
            (torch.cuda, "init", forbidden),
        ):
            restorations.append((owner, name, vars(owner)[name]))
            setattr(owner, name, replacement)
        check(deadline)
        kernel = original_kernel(regular(stage, "native/dflash_utils.py"), triton, tl, torch)
        target = backend_module.GPUTarget("cuda", 90, 32)
        backend = compiler.make_backend(target)
        resolved = backend.parse_options(dict(OPTIONS))
        if (
            resolved.ir_override is not None
            or resolved.ptx_options is not None
            or (resolved.instrumentation_mode != "" or backend.instrumentation is not None)
        ):
            raise ValueError("compiler override/instrumentation is forbidden")
        if triton.knobs.runtime.add_stages_inspection_hook is not None:
            raise ValueError("unexpected compiler inspection hook")
        record(
            output / "prospective-compilation-contract.json",
            {
                "target": vars(target),
                "signature": SIGNATURE,
                "constexprs": CONSTANTS,
                "requested_options": OPTIONS,
                "resolved_options": vars(resolved),
                "cache_invalidating_environment": lib.get_cache_invalidating_env_vars(),
                "historical_original_attributes_options_missing": True,
            },
        )
        package = Path(before["package"])
        ptxas = Path(triton.knobs.nvidia.ptxas.path)
        cuobjdump = Path(triton.knobs.nvidia.cuobjdump.path)
        for path in (ptxas, cuobjdump):
            relative = str(path.relative_to(package))
            if digest_file(regular(package, relative), deadline) != before["files"][relative]:
                raise ValueError("actual compiler/disassembly tool is outside inventoried closure")
        if len(resolved.extern_libs) != 1 or resolved.extern_libs[0][0] != "libdevice":
            raise ValueError("exact single inventoried libdevice dependency required")
        if any(
            Path(path).resolve() != (package / "backends/nvidia/lib/libdevice.10.bc").resolve()
            for name, path in resolved.extern_libs
            if name == "libdevice"
        ):
            raise ValueError("external libdevice differs from inventoried package")
        subprocess_artifact([str(ptxas), "--version"], output / "ptxas-version", deadline)
        for name, attributes in (
            ("unasserted_alignment", {}),
            ("prospective_divisibility16", {(i,): [["tt.divisibility", 16]] for i in range(7)}),
        ):
            check(deadline)
            directory = output / name
            directory.mkdir()
            source = compiler.ASTSource(kernel, dict(SIGNATURE), dict(CONSTANTS), attributes)
            record(
                directory / "input-contract.json",
                {
                    "signature": SIGNATURE,
                    "constexprs": CONSTANTS,
                    "attrs": [{"index": list(k), "values": v} for k, v in attributes.items()],
                    "prospective_not_original_v7": True,
                },
            )
            # Explicit target bypasses driver.active. Returned binaries remain unloaded.
            compiled = compiler.compile(source, target=target, options=dict(OPTIONS))
            check(deadline)
            if any(vars(compiled).get(n) is not None for n in ("module", "function", "_run")):
                raise ValueError("compiler initialized a native execution handle")
            if not REQUIRED_ASM.issubset(compiled.asm):
                raise ValueError("compiler did not retain every source/IR/PTX/cubin stage")
            for extension, data in compiled.asm.items():
                if extension not in REQUIRED_ASM or type(data) not in (str, bytes):
                    raise ValueError("unexpected compiler artifact type/name")
                exclusive(
                    directory / ("kernel." + extension),
                    data.encode() if isinstance(data, str) else data,
                )
                check(deadline)
            cache_rows = {}
            for cache_name, cache_path in compiled.metadata_group.items():
                path = Path(cache_path)
                if not path.resolve().is_relative_to((output / "compiler-cache").resolve()):
                    raise ValueError("compiler metadata escaped isolated retained cache")
                if Path(cache_name).name != cache_name:
                    raise ValueError("noncanonical compiler cache artifact name")
                data = path.read_bytes()
                exclusive(directory / "cache-artifacts" / cache_name, data)
                cache_rows[cache_name] = {"bytes": len(data), "sha256": sha(data)}
            record(directory / "cache-artifacts.json", cache_rows)
            subprocess_artifact(
                [str(cuobjdump), "-sass", str(directory / "kernel.cubin")],
                directory / "disassembly",
                deadline,
            )
            if not (directory / "disassembly.stdout").read_bytes().strip():
                raise ValueError("empty CPU disassembly")
            report["configurations"].append(
                {
                    "id": name,
                    "cache_key": compiled.hash,
                    "native_handles_uninitialized": True,
                    "artifacts": sorted(compiled.asm),
                }
            )
        after = guard(stage, deadline)
        record(output / "runtime-guard-after.json", after)
        if before != after:
            raise ValueError("runtime guard changed while compiling")
        if driver.driver._active is not None or driver.driver._default is not None:
            raise ValueError("native driver initialization observed")
        check(deadline)
        report["status"] = "compiled_pending_independent_audit"
    except BaseException as error:
        primary = error
        report.update(status="failed", error=repr(error))
        try:
            record(output / "failure-override.json", report)
        except BaseException as secondary:
            note(error, secondary)
        raise
    finally:
        cleanup = None
        for owner, name, original in reversed(restorations):
            try:
                setattr(owner, name, original)
                if vars(owner)[name] is not original:
                    raise RuntimeError("CPU guard method restoration identity differs")
            except BaseException as secondary:
                if cleanup is None:
                    cleanup = secondary
                else:
                    note(cleanup, secondary)
        try:
            gc.collect()
        except BaseException as secondary:
            if cleanup is None:
                cleanup = secondary
            else:
                note(cleanup, secondary)
        report["guard_restoration_completed"] = cleanup is None
        if cleanup is not None:
            report.update(status="failed", cleanup_error=repr(cleanup))
            if primary is not None:
                note(primary, cleanup)
        try:
            record(output / "compiler-status.json", report)
            if cleanup is not None and primary is None:
                record(output / "failure-override.json", report)
        except BaseException as secondary:
            if primary is not None:
                note(primary, secondary)
            elif cleanup is not None:
                note(cleanup, secondary)
            else:
                cleanup = secondary
        if cleanup is not None and primary is None:
            raise cleanup
    return report


def collect(stage: Path, output: Path, *, work_seconds: float = 120) -> dict[str, Any]:
    if (
        type(work_seconds) not in (int, float)
        or not math.isfinite(work_seconds)
        or not 0 < work_seconds <= 120
    ):
        raise ValueError("finite positive shared CPU compiler ceiling120 required")
    deadline = time.monotonic() + work_seconds
    output.mkdir(parents=True, exist_ok=False)
    child = None
    primary = None
    result: dict[str, Any] = {
        "status": "running",
        "gpu": False,
        "model_loaded": False,
        "native_operator_executed": False,
        "full_attack": False,
    }
    try:
        check(deadline)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(ENV_PREFIXES) and k not in ENV_NAMES
        }
        temporary = output / "compiler-temporary"
        temporary.mkdir()
        explicit = {
            "TRITON_CACHE_DIR": str((output / "compiler-cache").resolve()),
            "TRITON_ALWAYS_COMPILE": "1",
            "TRITON_STORE_BINARY_ONLY": "0",
            "TRITON_KERNEL_OVERRIDE": "0",
            "TRITON_INTERPRET": "0",
            "TRITON_DEFAULT_FP_FUSION": "1",
            "TRITON_DUMP_PTXAS_LOG": "1",
            "PYTHONUNBUFFERED": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            # Pinned Triton ptxas compilation uses tempfile.NamedTemporaryFile.
            # Keep surviving partial PTX/log/cubin bytes after child failure.
            "TMPDIR": str(temporary.resolve()),
            "TEMP": str(temporary.resolve()),
            "TMP": str(temporary.resolve()),
        }
        env.update(explicit)
        record(
            output / "prospective-environment.json",
            {
                "explicit": explicit,
                "removed_inherited_compiler_keys": sorted(set(os.environ) - set(env)),
                "not_original_v7_environment": True,
            },
        )
        with raw_streams(output / "child.stdout", output / "child.stderr") as streams:
            stdout, stderr = streams
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--compile-child",
                    "--stage",
                    str(stage.resolve()),
                    "--output",
                    str(output.resolve()),
                    "--deadline",
                    repr(deadline),
                ],
                stdout=stdout,
                stderr=stderr,
                env=env,
                start_new_session=True,
            )
            child.wait(timeout=max(0.001, deadline - time.monotonic()))
        check(deadline)
        if child.returncode != 0:
            raise RuntimeError("CPU compiler child failed with exit code " + str(child.returncode))
        status = json.loads((output / "compiler-status.json").read_bytes())
        if status["status"] != "compiled_pending_independent_audit" or (
            (output / "failure-override.json").exists()
            or status["forbidden_calls"]
            or status["guard_restoration_completed"] is not True
        ):
            raise ValueError("complete CPU compiler evidence without failure required")
        if [row.get("id") for row in status.get("configurations", [])] != [
            "unasserted_alignment",
            "prospective_divisibility16",
        ] or any(
            row.get("native_handles_uninitialized") is not True
            or set(row.get("artifacts", [])) != REQUIRED_ASM
            for row in status["configurations"]
        ):
            raise ValueError("both prospective compiler configurations and artifacts required")
        if any(
            status.get(name) is not False
            for name in (
                "gpu",
                "model_loaded",
                "native_operator_executed",
                "original_v7_options_recovered",
                "original_v7_gate_changed",
            )
        ):
            raise ValueError("CPU-only prospective compiler scope differs")
        for row in status["configurations"]:
            for name in [
                *("kernel." + n for n in REQUIRED_ASM),
                "cache-artifacts.json",
                "input-contract.json",
                "disassembly.stdout",
                "disassembly.stderr",
            ]:
                path = regular(output, row["id"] + "/" + name)
                if name != "disassembly.stderr" and not path.read_bytes():
                    raise ValueError("empty required compiler artifact")
        if (
            regular(output, "runtime-guard-before.json").read_bytes()
            != regular(output, "runtime-guard-after.json").read_bytes()
        ):
            raise ValueError("compiler before/after guard artifacts differ")
        result.update(status="collected_pending_independent_audit", compiler=status)
        check(deadline)
    except BaseException as error:
        primary = error
        result.update(status="failed", error=repr(error))
        if not (output / "failure-override.json").exists():
            try:
                record(output / "failure-override.json", result)
            except BaseException as secondary:
                note(error, secondary)
        raise
    finally:
        cleanup = None
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
            except BaseException as secondary:
                cleanup = secondary
        if cleanup is not None and primary is not None:
            note(primary, cleanup)
        result["child_stopped"] = child is None or child.poll() is not None
        try:
            record(output / "inventory.json", result)
        except BaseException as secondary:
            if primary is not None:
                note(primary, secondary)
            elif cleanup is not None:
                note(cleanup, secondary)
            else:
                cleanup = secondary
        if cleanup is not None and primary is None:
            try:
                record(
                    output / "failure-override.json",
                    dict(result, status="failed", error=repr(cleanup)),
                )
            except BaseException as secondary:
                note(cleanup, secondary)
            raise cleanup
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-child", action="store_true")
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    if not args.compile_child or args.deadline is None:
        parser.error("explicit bounded compiler child mode required; no default runtime activity")
    compile_child(args.stage, args.output, args.deadline)


if __name__ == "__main__":
    main()
