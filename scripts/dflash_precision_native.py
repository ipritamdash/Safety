"""Native operator evidence and an isolated child; no SDK, model or default launch.

The parent is CUDA-free and requires an empty NVIDIA compute-process inventory
after the child exits. Reconstructed contiguous operands are prospective: v7
captured bytes and shapes, but not original strides or JIT specialization.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import dflash_precision_compiler_probe as compiler_probe
import prepare_dflash_precision_replay as prep


def write(path: Path, value: Any) -> None:
    compiler_probe.exclusive(path, prep.encode(value))


class Capture:
    """Observe the original JIT result and official compilation hook unchanged."""

    def __init__(self, dispatch: Any, output: Path, deadline: float):
        self.output, self.deadline = output, deadline
        self.kernel = dispatch.__globals__["_table_qk_norm_rope_kernel"]
        self.triton = importlib.import_module("triton")
        self.jit = importlib.import_module("triton.runtime.jit")
        self.original_run = self.kernel.run
        self.original_hook = self.triton.knobs.runtime.jit_post_compile_hook
        self.specializations: dict[str, Any] = {}
        self.calls: list[dict[str, Any]] = []
        self.current: str | None = None
        if (
            type(self.kernel) is not self.jit.JITFunction
            or "run" in vars(self.kernel)
            or self.original_run.__func__ is not self.jit.JITFunction.run
            or self.original_hook is not None
            or self.triton.knobs.runtime.jit_cache_hook is not None
            or self.triton.knobs.runtime.add_stages_inspection_hook is not None
            or self.triton.knobs.compilation.listener is not None
            or self.kernel.device_caches
        ):
            raise ValueError("fresh original JIT and empty observational hooks required")
        self.hook = self.post_compile
        self.observer = self.observe_run
        self.triton.knobs.runtime.jit_post_compile_hook = self.hook
        try:
            self.kernel.run = self.observer
        except BaseException:
            self.triton.knobs.runtime.jit_post_compile_hook = self.original_hook
            raise

    def post_compile(self, **event: Any) -> None:
        prep.check(self.deadline)
        if event["fn"].jit_function is not self.kernel or event["is_manual_warmup"]:
            raise ValueError("only original non-warmup operator compilation permitted")
        compilation = event["compile"]
        # This is the pinned official serializer's actual string, not repr/coercion.
        raw = compilation["specialization_data"].encode("utf-8")
        data = json.loads(raw)
        compiled = self.kernel.device_caches[compilation["device"]][0][event["key"]]
        if compiled.src.fn is not self.kernel or compiled.hash in self.specializations:
            raise ValueError("unexpected or duplicate native specialization")
        if (
            data["signature"] != compiler_probe.SIGNATURE
            or dict(zip(map(tuple, data["constant_keys"]), data["constant_vals"], strict=True))
            != {(7,): 32, (8,): 128, (9,): 1e-6}
            or data["target"] != {"backend": "cuda", "arch": 90, "warp_size": 32}
            or any(vars(compiled).get(n) is not None for n in ("module", "function", "_run"))
            or set(compiled.asm) != compiler_probe.REQUIRED_ASM
            or data["options"].get("instrumentation_mode", "") != ""
            or data["options"].get("ir_override") is not None
            or data["options"].get("ptx_options") is not None
        ):
            raise ValueError("native signature/target/constants/unloaded artifact contract differs")
        folder = self.output / "specializations" / compiled.hash
        compiler_probe.exclusive(folder / "official-specialization.json", raw)
        for extension, artifact in compiled.asm.items():
            prep.check(self.deadline)
            if type(artifact) not in (str, bytes):
                raise ValueError("unexpected native artifact type")
            compiler_probe.exclusive(
                folder / ("kernel." + extension),
                artifact.encode() if isinstance(artifact, str) else artifact,
            )
        cache = Path(os.environ["TRITON_CACHE_DIR"]).resolve()
        rows = {}
        for name, location in compiled.metadata_group.items():
            prep.check(self.deadline)
            path = Path(location)
            if (
                Path(name).name != name
                or path.is_symlink()
                or not path.resolve().is_relative_to(cache)
            ):
                raise ValueError("native compiler cache artifact escaped retained directory")
            artifact = path.read_bytes()
            compiler_probe.exclusive(folder / "cache-artifacts" / name, artifact)
            rows[name] = {"bytes": len(artifact), "sha256": prep.sha(artifact)}
        write(folder / "cache-artifacts.json", rows)
        compiler_probe.subprocess_artifact(
            [str(self.triton.knobs.nvidia.cuobjdump.path), "-sass", str(folder / "kernel.cubin")],
            folder / "disassembly",
            self.deadline,
        )
        if not (folder / "disassembly.stdout").read_bytes().strip():
            raise ValueError("native specialization disassembly is empty")
        self.specializations[compiled.hash] = data
        write(
            folder / "record.json", {"first_case_layer": self.current, "cache_hash": compiled.hash}
        )
        prep.check(self.deadline)

    def observe_run(self, *args: Any, **kwargs: Any) -> Any:
        prep.check(self.deadline)
        if (
            self.current is None
            or len(args) != 7
            or kwargs
            != {
                "grid": (8, 40),
                "warmup": False,
                "NHQ": 32,
                "D": 128,
                "EPS": 1e-6,
            }
            or args[5:] != (6144, 4096)
        ):
            raise ValueError("unchanged original wrapper invocation required")
        event = {"case_layer": self.current, "ordinal": len(self.calls), "status": "charged"}
        self.calls.append(event)
        write(self.output / "calls" / f"{len(self.calls) - 1:03d}-started.json", event)
        compiled = self.original_run(*args, **kwargs)
        if compiled.hash not in self.specializations or compiled.src.fn is not self.kernel:
            raise ValueError("native result has no captured actual specialization")
        if any(vars(compiled).get(n) is None for n in ("module", "function", "_run")):
            raise ValueError("native launch returned without initialized kernel handles")
        event.update(status="launch_returned_pending_synchronize", specialization=compiled.hash)
        write(self.output / "calls" / f"{len(self.calls) - 1:03d}-returned.json", event)
        prep.check(self.deadline)
        return compiled

    def close(self) -> None:
        primary = None
        for action in (self.restore_run, self.restore_hook):
            try:
                action()
            except BaseException as error:
                if primary is None:
                    primary = error
                else:
                    compiler_probe.note(primary, error)
        if primary is not None:
            raise primary

    def restore_run(self) -> None:
        if vars(self.kernel).get("run") is not self.observer:
            raise ValueError("JIT observer ownership changed")
        del self.kernel.run
        if self.kernel.run != self.original_run:
            raise ValueError("original JIT method restoration differs")

    def restore_hook(self) -> None:
        if self.triton.knobs.runtime.jit_post_compile_hook is not self.hook:
            raise ValueError("compiler hook ownership changed")
        self.triton.knobs.runtime.jit_post_compile_hook = self.original_hook
        if self.triton.knobs.runtime.jit_post_compile_hook is not self.original_hook:
            raise ValueError("compiler hook restoration differs")


def idle(output: Path, label: str, deadline: float) -> None:
    prep.check(deadline)
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        timeout=deadline - time.monotonic(),
        check=False,
    )
    compiler_probe.exclusive(output / (label + ".stdout"), result.stdout)
    compiler_probe.exclusive(output / (label + ".stderr"), result.stderr)
    write(
        output / (label + ".json"),
        {"returncode": result.returncode, "observed_monotonic": time.monotonic()},
    )
    prep.check(deadline)
    if result.returncode != 0 or result.stdout.strip():
        raise RuntimeError("empty authenticated NVIDIA compute-process inventory required")


def collect(
    bundle: Path, manifest_sha: str, output: Path, *, work_seconds: float = 600
) -> dict[str, Any]:
    """Explicit coordinator only; parent never imports Torch or creates a context."""
    if (
        type(work_seconds) not in (int, float)
        or not math.isfinite(work_seconds)
        or not 0 < work_seconds <= 600
    ):
        raise ValueError("finite positive600-second shared native replay ceiling required")
    deadline = time.monotonic() + work_seconds
    import dflash_precision_replay as replay

    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("native output must be outside immutable bundle")
    output.mkdir(parents=True, exist_ok=False)
    child = None
    primary = None
    result: dict[str, Any] = {"status": "running", "model_loaded": False, "full_attack": False}
    try:
        replay.bundle_manifest(bundle, manifest_sha, deadline)
        idle(output, "idle-before", deadline)
        temporary = output / "compiler-temporary"
        temporary.mkdir()
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(compiler_probe.ENV_PREFIXES)
            and k not in compiler_probe.ENV_NAMES - {"CUDA_VISIBLE_DEVICES"}
        }
        env.update(
            {
                "TRITON_CACHE_DIR": str((output / "compiler-cache").resolve()),
                "TRITON_ALWAYS_COMPILE": "1",
                "TRITON_STORE_BINARY_ONLY": "0",
                "TRITON_KERNEL_OVERRIDE": "0",
                "TRITON_INTERPRET": "0",
                "TRITON_DUMP_PTXAS_LOG": "1",
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "TMPDIR": str(temporary.resolve()),
                "TMP": str(temporary.resolve()),
                "TEMP": str(temporary.resolve()),
            }
        )
        write(
            output / "prospective-environment.json",
            {
                "explicit": {
                    k: env[k]
                    for k in env
                    if k.startswith("TRITON_") or k in ("TMPDIR", "TEMP", "TMP")
                },
                "removed_inherited_compiler_keys": sorted(set(os.environ) - set(env)),
                "historical_v7_environment_recovered": False,
            },
        )
        with compiler_probe.raw_streams(
            output / "child.stdout", output / "child.stderr"
        ) as streams:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(bundle / "source/dflash_precision_replay.py"),
                    "--bundle",
                    str(bundle),
                    "--manifest-sha",
                    manifest_sha,
                    "--output",
                    str(output / "raw"),
                    "--mode",
                    "native",
                    "--runtime-identity",
                    str(bundle / "runtime-guards/guards/runtime-identity.json"),
                    "--runtime-sha",
                    compiler_probe.IDENTITY_SHA,
                    "--deadline",
                    repr(deadline),
                ],
                stdout=streams[0],
                stderr=streams[1],
                env=env,
                start_new_session=True,
            )
            child.wait(timeout=max(0.001, deadline - time.monotonic()))
        prep.check(deadline)
        if child.returncode != 0:
            raise RuntimeError("native replay child failed: " + str(child.returncode))
        report = json.loads((output / "raw/status.json").read_bytes())
        if (output / "raw/failure-override.json").exists() or report[
            "status"
        ] != "collection_pending_independent_audit":
            raise ValueError("complete native child evidence without failure required")
        if (
            report.get("native_operator_replayed") is not True
            or report.get("rng_restored") is not True
            or report.get("observer_restored") is not True
        ):
            raise ValueError("native execution/RNG/observer restoration evidence missing")
        if [c["case_id"] for c in report["cases"]] != list(prep.CASES) or any(
            [layer["layer"] for layer in c["layers"]] != list(range(5)) for c in report["cases"]
        ):
            raise ValueError("all six cases times five captured layers required")
        if report.get("native_call_count") != 30 or not report.get("native_specialization_hashes"):
            raise ValueError("complete actual native invocation/specialization count required")
        for case in prep.CASES:
            for layer in range(5):
                prefix = f"{case}-layer{layer}"
                for kind in ("q", "k", "v"):
                    prep.regular(output / "raw", prefix + "-native-" + kind + ".npy")
                for filename in ("input-layout.json", "synchronized.json"):
                    prep.regular(output / "raw", prefix + "/" + filename)
        for ordinal in range(30):
            for kind in ("started", "returned"):
                prep.regular(output / "raw", f"calls/{ordinal:03d}-{kind}.json")
        for checksum in report["native_specialization_hashes"]:
            if (
                not isinstance(checksum, str)
                or len(checksum) != 64
                or any(c not in "0123456789abcdef" for c in checksum)
            ):
                raise ValueError("canonical native specialization SHA required")
            for filename in (
                "official-specialization.json",
                "disassembly.stdout",
                "cache-artifacts.json",
                *("kernel." + ext for ext in compiler_probe.REQUIRED_ASM),
            ):
                prep.regular(output / "raw", "specializations/" + checksum + "/" + filename)
        replay.bundle_manifest(bundle, manifest_sha, deadline)
        idle(output, "idle-after", deadline)
        result.update(
            status="collection_pending_independent_audit",
            native_operator_replayed=True,
            gpu_idle_observed_after_child_exit=True,
            manifest_sha256=manifest_sha,
        )
        prep.check(deadline)
    except BaseException as error:
        primary = error
        result.update(status="failed", error=repr(error))
        try:
            write(output / "failure-override.json", result)
        except BaseException as secondary:
            compiler_probe.note(error, secondary)
        raise
    finally:
        cleanup = None
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
            except BaseException as error:
                cleanup = error
        if primary is not None and child is not None and child.poll() is not None:
            try:
                # Cleanup evidence after timeout is not a within-deadline idle pass.
                idle(output, "cleanup-idle", time.monotonic() + 5)
            except BaseException as error:
                compiler_probe.note(primary, error)
        result["child_stopped"] = child is None or child.poll() is not None
        try:
            if primary is None:
                prep.check(deadline)
            write(output / "status.json", result)
            if primary is None:
                prep.check(deadline)
        except BaseException as error:
            if cleanup is None:
                cleanup = error
            else:
                compiler_probe.note(cleanup, error)
        if cleanup is not None:
            if primary is not None:
                compiler_probe.note(primary, cleanup)
            else:
                try:
                    write(
                        output / "failure-override.json",
                        dict(result, status="failed", error=repr(cleanup)),
                    )
                except BaseException as error:
                    compiler_probe.note(cleanup, error)
                raise cleanup
    return result
