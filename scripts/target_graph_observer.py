"""Passive serving-only target decode graph observations; capture remains uninstrumented."""

from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path
from typing import Any

import original_verifier_model_probe as helpers

SOURCE_PINS = {
    "srt/model_executor/runner/__init__.py": (
        "139bb384fce6d05b455629a0d7b6c854b11ee5e74d78bc96dcbfe6e0c2aae595"
    ),
    "srt/model_executor/runner/prefill_cuda_graph_runner.py": (
        "3f9c35d036ed8c4469c262f6cc00084987deafc9787721d5d3475e93dcafcd6f"
    ),
    "srt/model_executor/runner_backend/__init__.py": (
        "0ca105fd3561122d1dfe030672f9ac094ef000aafcd3109f565ce78d8e1b05b8"
    ),
    "srt/managers/tp_worker.py": (
        "e0dd29caa663bf206a56d99b0bdfa51569bdf8f0b3ec621681d7953b978e5b95"
    ),
    "srt/model_executor/model_runner.py": (
        "36e7a69f345cf09f24699eea36a4ab0a2a305acb8b8a7e9b4e975f3fd09527f3"
    ),
    "srt/model_executor/cuda_graph_config.py": (
        "a7e16d34042149bf488d62dcb0240a17a7ddefa025b6bf5c9cfabc7bcab00b91"
    ),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "1ec64d53550012a006d2fb7acbcabeefb6d3a3729864373d870314aed19f94cd"
    ),
    "srt/model_executor/runner_backend/full_cuda_graph_backend.py": (
        "fcfca3c5d286a77594742fd05791fe5ad4c7fd46327ab7f126b2cdcf697b685d"
    ),
    "srt/model_executor/runner_backend/utils.py": (
        "b4e2887c5783a79ae64ce72793112c388d8adf048983753e3874d47a52ee3ce5"
    ),
    "srt/model_executor/model_runner_components/cuda_graph_setup.py": (
        "4dee186bc970e9e2f84774787f96cdba46745353b2af35dfb99f817e970fe4f1"
    ),
    "srt/arg_groups/fields/exec_.py": (
        "df47a5d9d46b058775c01bef37caf8d5deaa0a29922515149d5d9d55104ce0bd"
    ),
}
HOOKS = {
    "sglang.srt.managers.tp_worker": "worker",
    "sglang.srt.model_executor.model_runner": "runner",
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner": "decode",
    "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend": "backend",
}
_CONTEXT: dict[str, Any] | None = None
_SEQ = 0


def record(stage: str, payload: dict[str, Any]) -> None:
    global _SEQ
    root = Path(os.environ["SPECDEC_TARGET_GRAPH_EVENTS"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{os.getpid()}-{_SEQ:07d}.json").open("xb") as stream:
        stream.write(
            json.dumps(
                {"stage": stage, "context": _CONTEXT, "payload": payload},
                allow_nan=False,
                sort_keys=True,
            ).encode()
        )
        stream.flush()
        os.fsync(stream.fileno())
    _SEQ += 1


def outside_capture() -> None:
    torch = importlib.import_module("torch")
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("graph diagnostic cannot snapshot during capture")


def tensor(value: Any) -> Any:
    outside_capture()
    return value.detach().cpu().tolist()


def snapshot(batch: Any) -> dict[str, Any]:
    outside_capture()
    return {
        "mode": batch.forward_mode.name,
        "batch_size": batch.batch_size,
        "input_ids": tensor(batch.input_ids),
        "positions": tensor(batch.positions),
        "seq_lens": tensor(batch.seq_lens),
        "req_pool_indices": tensor(batch.req_pool_indices),
    }


def logits_evidence(value: Any) -> dict[str, Any]:
    outside_capture()
    import numpy as np

    torch = importlib.import_module("torch")
    contract = {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "device": str(value.device),
        "is_cuda": bool(value.is_cuda),
    }
    root = Path(os.environ["SPECDEC_TARGET_GRAPH_EVENTS"])
    root.mkdir(parents=True, exist_ok=True)
    contract_name = f"{os.getpid()}-{_SEQ:07d}-logits.contract"
    contract_data = json.dumps(contract, sort_keys=True, allow_nan=False).encode()
    with (root / contract_name).open("xb") as stream:
        stream.write(contract_data)
        stream.flush()
        os.fsync(stream.fileno())
    if (
        value.numel() < 1
        or value.numel() > 248320
        or value.numel() * value.element_size() > 248320 * 8
    ):
        error = ValueError("raw logit copy unavailable: exceeds declared evidence bound")
        helpers.evidence_action(
            error,
            lambda: record(
                "logits_unavailable",
                {
                    "contract": contract,
                    "contract_file": contract_name,
                    "error": str(error),
                    "maximum_elements": 248320,
                    "maximum_native_bytes": 248320 * 8,
                },
            ),
        )
        raise error
    cpu = value.detach().cpu().contiguous()
    raw = cpu.view(torch.uint8).numpy().copy()
    array = cpu.to(dtype=torch.float32).numpy().copy()
    root = Path(os.environ["SPECDEC_TARGET_GRAPH_EVENTS"])
    root.mkdir(parents=True, exist_ok=True)
    name = f"{os.getpid()}-{_SEQ:07d}-logits.npz"
    with (root / name).open("xb") as stream:
        np.savez(stream, native_bytes=raw, float32_analysis=array)
        stream.flush()
        os.fsync(stream.fileno())
    data = (root / name).read_bytes()
    finite = bool(np.isfinite(array).all())
    if finite and array.shape == (1, 248320):
        first = int(np.argmax(array[0]))
        masked = array[0].copy()
        masked[first] = -np.inf
        second = int(np.argmax(masked))
        margin = float(array[0, first]) - float(array[0, second])
        top2 = [first, second]
    else:
        margin, top2 = None, []
    return contract | {
        "contract_file": contract_name,
        "contract_sha256": hashlib.sha256(contract_data).hexdigest(),
        "file": name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "float32_finite": finite,
        "native_byte_shape": list(raw.shape),
        "native_bytes_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "top2_ids": top2,
        "top2_margin": margin,
    }


def pin(module: Any, function: Any, qualname: str) -> None:
    relative = "/".join(module.__name__.split(".")[1:]) + ".py"
    path = Path(module.__file__)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    located = helpers.sibling("original_acceptance_probe").located(function)
    if (
        actual != SOURCE_PINS[relative]
        or Path(located["path"]).resolve() != path.resolve()
        or located["qualname"] != qualname
    ):
        raise ValueError("target graph live source/callable binding differs")
    record(
        "source_hook",
        {"module": module.__name__, "relative": relative, "sha256": actual, "callable": located},
    )


def install_worker(module: Any) -> None:
    cls = module.TpModelWorker
    original = cls.forward_batch_generation
    pin(module, original, "TpModelWorker.forward_batch_generation")

    @functools.wraps(original)
    def forward(self: Any, batch: Any = None, *args: Any, **kwargs: Any) -> Any:
        global _CONTEXT
        control = json.loads(Path(os.environ["SPECDEC_TARGET_GRAPH_CONTROL"]).read_text())
        if control.get("ready") is not True or control.get("active") is None:
            return original(self, batch, *args, **kwargs)
        outside_capture()
        if _CONTEXT is not None:
            raise ValueError("nested target graph request")
        context = helpers.sibling("modal_sampling_replay").capture_context(batch, _SEQ)
        request = context["requests"][0]
        if (
            request["rid"] != control["active"]
            or self.enable_overlap
            or self.enable_spec
            or not self.model_runner.spec_algorithm.is_none()
        ):
            raise ValueError("activated target graph ordinary singleton route differs")
        context["activation_generation"] = control["generation"]
        _CONTEXT = context
        try:
            info = batch.sampling_info
            sampling = {
                "is_all_greedy": bool(info.is_all_greedy),
                "is_any_greedy": bool(info.is_any_greedy),
                "temperatures": tensor(info.temperatures),
                "top_ks": tensor(info.top_ks),
                "top_ps": tensor(info.top_ps),
                "min_ps": tensor(info.min_ps),
                "sampling_seed": info.sampling_seed,
                "custom_processors": bool(info.has_custom_logit_processor),
                "grammar": any(g is not None for g in (info.grammars or [])),
            }
            # Native SamplingParams normalizes temperature=0 to temperature=1/top_k=1.
            if (
                not sampling["is_all_greedy"]
                or not sampling["is_any_greedy"]
                or sampling["temperatures"] != [[1.0]]
                or sampling["top_ks"] != [1]
                or sampling["top_ps"] != [1.0]
                or sampling["min_ps"] != [0.0]
                or sampling["sampling_seed"] is not None
                or sampling["custom_processors"]
                or sampling["grammar"]
            ):
                record("worker_route_failure", {"sampling": sampling})
                raise ValueError("actual greedy target route differs")
            record("worker_entry", {"ordinary": True, "sampling": sampling})
            result = original(self, batch, *args, **kwargs)
            record(
                "worker_exit",
                {
                    "token": tensor(result.next_token_ids),
                    "can_run_cuda_graph": result.can_run_cuda_graph,
                },
            )
            return result
        except BaseException as error:
            message = str(error)
            helpers.evidence_action(error, lambda: record("worker_failure", {"error": message}))
            raise
        finally:
            _CONTEXT = None

    cls.forward_batch_generation = forward


def install_runner(module: Any) -> None:
    cls = module.ModelRunner
    original = cls._forward_raw
    pin(module, original, "ModelRunner._forward_raw")

    @functools.wraps(original)
    def forward(self: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        if _CONTEXT is None:
            return original(self, forward_batch, *args, **kwargs)
        outside_capture()
        if self.is_draft_worker or not self.spec_algorithm.is_none():
            raise ValueError("target graph invoked nonordinary runner")
        runner = self.decode_cuda_graph_runner
        record(
            "forward_entry",
            snapshot(forward_batch)
            | {
                "decode_runner": None
                if runner is None
                else type(runner).__module__ + "." + type(runner).__qualname__,
                "prefill_runner_present": self.prefill_cuda_graph_runner is not None,
            },
        )
        result = original(self, forward_batch, *args, **kwargs)
        record(
            "forward_exit",
            {
                "can_run_graph": result.can_run_graph,
                "logits": logits_evidence(result.logits_output.next_token_logits),
            },
        )
        return result

    cls._forward_raw = forward


def install_decode(module: Any) -> None:
    cls = module.DecodeCudaGraphRunner
    for name in ("can_run_graph", "execute"):
        pin(module, getattr(cls, name), "DecodeCudaGraphRunner." + name)
    eligible, execute = cls.can_run_graph, cls.execute

    @functools.wraps(eligible)
    def can_run(self: Any, forward_batch: Any) -> Any:
        result = eligible(self, forward_batch)
        if _CONTEXT is not None:
            outside_capture()
            record(
                "graph_eligibility",
                {
                    "eligible": bool(result),
                    "mode": forward_batch.forward_mode.name,
                    "capture_bs": list(self.capture_bs),
                    "max_bs": self.max_bs,
                    "captured_req_width": self.captured_req_width,
                },
            )
        return result

    @functools.wraps(execute)
    def replay(self: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        if _CONTEXT is None:
            return execute(self, forward_batch, *args, **kwargs)
        outside_capture()
        record("decode_execute_entry", snapshot(forward_batch))
        result = execute(self, forward_batch, *args, **kwargs)
        record(
            "decode_execute_exit",
            {
                "backend": type(self.backend).__module__ + "." + type(self.backend).__qualname__,
                "raw_bs": self.raw_bs,
                "bs": self.bs,
                "raw_num_token": self.raw_num_token,
            },
        )
        return result

    cls.can_run_graph, cls.execute = can_run, replay


def install_backend(module: Any) -> None:
    cls = module.FullCudaGraphBackend
    original = cls.replay
    pin(module, original, "FullCudaGraphBackend.replay")

    @functools.wraps(original)
    def replay(self: Any, shape_key: Any, static_forward_batch: Any, **kwargs: Any) -> Any:
        if _CONTEXT is None:
            return original(self, shape_key, static_forward_batch, **kwargs)
        outside_capture()
        runner = self._cuda_graph_runner
        if shape_key not in self._graphs:
            raise ValueError("live full graph key is not captured")
        torch = importlib.import_module("torch")
        if not isinstance(self._graphs[shape_key], torch.cuda.CUDAGraph):
            raise ValueError("live full backend graph is not native CUDAGraph")
        buffers = runner.buffers
        record(
            "full_replay_entry",
            snapshot(static_forward_batch)
            | {
                "shape_size": shape_key.size,
                "graph_type": type(self._graphs[shape_key]).__module__
                + "."
                + type(self._graphs[shape_key]).__qualname__,
                "staged_input_ids": tensor(buffers.input_ids[: runner.raw_num_token]),
                "staged_positions": tensor(buffers.positions[: runner.raw_num_token]),
                "staged_seq_lens": tensor(buffers.seq_lens[: runner.raw_bs]),
                "staged_req_pool_indices": tensor(buffers.req_pool_indices[: runner.raw_bs]),
            },
        )
        result = original(self, shape_key, static_forward_batch, **kwargs)
        record("full_replay_exit", {"shape_size": shape_key.size, "returned": True})
        return result

    cls.replay = replay


class Loader(importlib.abc.Loader):
    def __init__(self, original: Any, name: str) -> None:
        self.original, self.name = original, name

    def create_module(self, spec: Any) -> Any:
        method = getattr(self.original, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module: Any) -> None:
        self.original.exec_module(module)
        {
            "worker": install_worker,
            "runner": install_runner,
            "decode": install_decode,
            "backend": install_backend,
        }[HOOKS[self.name]](module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in HOOKS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            raise ImportError("target graph hook module missing")
        spec.loader = Loader(spec.loader, fullname)
        return spec


def install() -> None:
    if any(name in sys.modules for name in HOOKS):
        raise ValueError("target graph hooks must precede engine imports")
    if any(
        "native_worker_patch" in name or "dflash_native_verifier" in name for name in sys.modules
    ):
        raise ValueError("target graph unexpectedly imported speculative replacement")
    sys.meta_path.insert(0, Finder())
    record(
        "observer_install",
        {
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "startup_tensor_snapshots": False,
        },
    )
