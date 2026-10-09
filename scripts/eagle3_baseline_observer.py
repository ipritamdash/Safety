"""Passive native EAGLE3 bindings and request-local call records; no sampler patch."""

from __future__ import annotations

import functools
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import json
import os
import sys
import weakref
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_SEQ = 0
_ERRORS: list[str] = []
_MODEL_RECORDED: weakref.WeakSet[Any] = weakref.WeakSet()


def record(stage: str, payload: Any) -> None:
    global _SEQ
    root = Path(os.environ["SPECDEC_EAGLE3_EVENTS"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{os.getpid()}-{_SEQ:07d}.json").open("x") as stream:
        stream.write(
            json.dumps(
                {
                    "stage": stage,
                    "pid": os.getpid(),
                    "payload": payload,
                    "observer_errors": list(_ERRORS),
                },
                sort_keys=True,
            )
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    _SEQ += 1


def evidence(stage: str, payload: Any) -> None:
    """Never manufacture a native failure/fallback because recorder I/O failed."""
    try:
        record(stage, payload)
    except Exception as error:
        _ERRORS.append(type(error).__name__ + ": " + str(error))
        print("EAGLE3 OBSERVER FAILURE " + str(error), file=sys.stderr, flush=True)


def bind(module: Any) -> None:
    if module.__name__ != "sglang.srt.speculative.eagle_worker_v2":
        return
    klass = module.EAGLEWorkerV2
    for name in ("__init__", "forward_batch_generation", "verify"):
        base = getattr(klass, name)
        evidence(
            "binding",
            {
                "module": module.__name__,
                "qualname": base.__qualname__,
                "source_sha256": hashlib.sha256(
                    Path(str(inspect.getsourcefile(base))).read_bytes()
                ).hexdigest(),
                "callable_sha256": hashlib.sha256(inspect.getsource(base).encode()).hexdigest(),
                "source_line": inspect.getsourcelines(base)[1],
            },
        )

        def wrap(base: Any = base, name: str = name) -> Any:
            @functools.wraps(base)
            def observed(self: Any, *args: Any, **kwargs: Any) -> Any:
                verify_capture = None
                if name == "verify" and os.environ.get("SPECDEC_EAGLE3_TENSORS"):
                    try:
                        from eagle3_native_tensor_capture import verify_entry

                        verify_capture = verify_entry(
                            args[0] if args else kwargs["batch"], evidence
                        )
                    except Exception as error:
                        evidence(
                            "native_tensor_capture_failure",
                            {"phase": "verify_entry", "error": repr(error)},
                        )
                result = base(self, *args, **kwargs)
                if verify_capture is not None:
                    try:
                        from eagle3_native_tensor_capture import verify_exit

                        verify_exit(verify_capture, result, evidence)
                    except Exception as error:
                        evidence(
                            "native_tensor_capture_failure",
                            {"phase": "verify_exit", "error": repr(error)},
                        )
                try:
                    if name == "__init__":
                        if os.environ.get("SPECDEC_EAGLE3_TENSORS"):
                            from eagle3_native_tensor_capture import attach

                            attach(self, evidence)
                        evidence(
                            "native_construction",
                            {
                                "algorithm": self.speculative_algorithm.name,
                                "topk": self.topk,
                                "steps": self.speculative_num_steps,
                                "slots": self.speculative_num_draft_tokens,
                                "initialized_model_binding_deferred": True,
                            },
                        )
                        return result
                    if name == "forward_batch_generation" and self not in _MODEL_RECORDED:
                        draft = self._draft_worker
                        target_model = self._target_worker.model_runner.model
                        model = draft.draft_runner.model
                        mapping = draft.hot_token_id.detach().to("cpu")
                        payload = {
                            "target_type": type(target_model).__module__
                            + "."
                            + type(target_model).__name__,
                            "draft_type": type(model).__module__ + "." + type(model).__name__,
                            "algorithm": self.speculative_algorithm.name,
                            "topk": self.topk,
                            "steps": self.speculative_num_steps,
                            "slots": self.speculative_num_draft_tokens,
                            "embedding_shared": model.model.embed_tokens.weight
                            is target_model.model.embed_tokens.weight,
                            "target_aux_capture": target_model.capture_aux_hidden_states,
                            "target_aux_layers": target_model.model.layers_to_capture,
                            "mapping_shape": list(mapping.shape),
                            "mapping_dtype": str(mapping.dtype),
                            "mapping_sha256": hashlib.sha256(
                                mapping.to(module.torch.int64).numpy().tobytes()
                            ).hexdigest(),
                            "observed_at": "first_native_forward_exit",
                        }
                        # Map and embedding sharing are installed by scheduler pool allocation,
                        # after EAGLEWorkerV2.__init__. Never attach or initialize them here.
                        _MODEL_RECORDED.add(self)
                        evidence("native_model_binding", payload)
                    batch = args[0] if args else kwargs["batch"]
                    payload = {
                        "rids": [req.rid for req in batch.reqs],
                        "all_greedy": bool(batch.sampling_info.is_all_greedy),
                        "forward_mode": str(batch.forward_mode),
                    }
                    evidence("native_" + name, payload)
                except Exception as error:
                    _ERRORS.append(type(error).__name__ + ": " + str(error))
                    evidence("observer_contract_failure", {"method": name, "error": str(error)})
                    if name == "__init__" and os.environ.get("SPECDEC_EAGLE3_TENSORS"):
                        # Construction requires these hooks to charge native
                        # forwards and retain their inputs. Failed attachment
                        # must stop startup before any unobserved model work.
                        raise
                return result

            return observed

        setattr(klass, name, wrap())


class Loader(importlib.abc.Loader):
    def __init__(self, base: Any) -> None:
        self.base = base

    def create_module(self, spec: Any) -> Any:
        return self.base.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self.base.exec_module(module)
        bind(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != "sglang.srt.speculative.eagle_worker_v2":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = Loader(spec.loader)
        return spec


def install() -> None:
    evidence(
        "installation", {"observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    )
    sys.meta_path.insert(0, Finder())
