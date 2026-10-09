"""Owned EAGLE3 construction factory; no allocation, download, or CLI on import.

The caller freezes panels, controls, query/model budgets, resource settings and
runtime source receipts before opening this context. Serving evaluation remains
in the full driver. Each candidate checks native structure and records numerical
differences; eager construction gradients are not certified as native parity.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import math
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "eagle3_construction_adapter",
    "eagle3_construction_topology",
    "eagle3_native_study",
    "eagle3_construction_capture",
    "eagle3_construction_logits",
    "eagle3_adsd_native_engine",
    "eagle3_mistletoe_native_engine",
    "eagle3_checkpoint_gradient_loader",
    "eagle3_target_suffix_autograd",
    "eagle3_draft_suffix_autograd",
    "eagle3_probability_map",
    "mistletoe_native_target_replay",
    "eagle3_internal_capture_lifecycle",
    "eagle3_native_tensor_capture",
    "eagle3_baseline_observer",
    "eagle3_native_request_mapping",
    "native_attack_model_callbacks",
    "native_attack_tensor_objectives",
    "native_attack_search_ledger",
    "native_model_work_ledger",
)
REQUIRED_RUNTIME = {
    "torch": {"__init__.py", "version.py"},
    "transformers": {
        "__init__.py",
        "modeling_utils.py",
        "tokenization_utils_base.py",
        "models/qwen3/modeling_qwen3.py",
        "models/qwen3/configuration_qwen3.py",
    },
    "sglang": {"srt/layers/logits_processor.py"},
}


def check(deadline: float) -> None:
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("finite shared deadline required")
    if time.monotonic() >= deadline:
        raise TimeoutError("shared construction deadline exhausted")


def validate_tokenizer_support(tokenizer: Any, allowed_ids: list[int], deadline: float) -> None:
    """Validate frozen support with one vocabulary-size query on the stable tokenizer."""
    check(deadline)
    vocabulary_size = len(tokenizer)
    check(deadline)
    invalid = any(token >= vocabulary_size for token in allowed_ids)
    special = set(allowed_ids).intersection(tokenizer.all_special_ids)
    check(deadline)
    if invalid or special:
        raise ValueError("frozen editable support includes invalid/special tokens")


def digest(path: Path, deadline: float) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular nonsymlink source/asset required: " + str(path))
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            check(deadline)
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            value.update(chunk)
    check(deadline)
    return value.hexdigest()


def within(root: Path, name: str) -> Path:
    if (
        type(name) is not str
        or not name
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or str(Path(name)) != name
    ):
        raise ValueError("canonical relative closure member required")
    path = root / name
    if any(p.is_symlink() for p in (path, *path.parents) if p != root.parent):
        raise ValueError("symlink in frozen closure path")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("source/asset escapes frozen root")
    return path


def guard_sources(config: dict[str, Any], deadline: float) -> dict[str, Any]:
    from eagle3_search_lifecycle import required_sources

    sources = config["source_files"]
    required = required_sources() | {"scripts/" + name + ".py" for name in MODULES}
    required |= {
        "runs/attack-preparation/eagle3-native-stopping-source/schedule_batch.py",
        "runs/attack-preparation/eagle3-native-stopping-source/receipt.json",
    }
    if not isinstance(sources, dict) or not required.issubset(sources):
        raise ValueError("complete construction and serving source closure required")
    for name, expected in sources.items():
        if digest(within(ROOT, name), deadline) != expected:
            raise ValueError("frozen source hash differs: " + name)
    # A correct file on disk must also be the file Python actually executes.
    for name in MODULES:
        module = importlib.import_module(name)
        if Path(module.__file__ or "").resolve() != (ROOT / "scripts" / (name + ".py")).resolve():
            raise ValueError("construction import originates outside frozen source: " + name)
    versions, runtime = config["runtime_versions"], config["runtime_files"]
    if not set(REQUIRED_RUNTIME).issubset(versions) or not set(REQUIRED_RUNTIME).issubset(runtime):
        raise ValueError(
            "observed Torch/Transformers/SGLang runtime source/version receipts required"
        )
    observed: dict[str, Any] = {}
    for package, expected_version in versions.items():
        check(deadline)
        actual = importlib.metadata.version(package)
        if actual != expected_version:
            raise ValueError("runtime package version differs: " + package)
        observed[package] = dict(version=actual)
    for package, pins in runtime.items():
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            raise ValueError("runtime source package unavailable: " + package)
        root = Path(spec.origin).parent
        if not REQUIRED_RUNTIME.get(package, set()).issubset(pins):
            raise ValueError("required consumed runtime source missing: " + package)
        for name, sha in pins.items():
            if digest(within(root, name), deadline) != sha:
                raise ValueError("runtime source differs: " + package + "/" + name)
        observed.setdefault(package, {})["files"] = dict(pins)
    from eagle3_construction_capture import LOGITS_SOURCE_SHA256

    if runtime["sglang"]["srt/layers/logits_processor.py"] != LOGITS_SOURCE_SHA256:
        raise ValueError("construction native head source pin differs")
    check(deadline)
    return dict(
        source_files=sources, runtime=observed, complete_dependency_binary_closure_verified=False
    )


def validate(config: dict[str, Any], deadline: float, *, check_environment: bool = True) -> None:
    check(deadline)
    required = {
        "source_files",
        "runtime_versions",
        "runtime_files",
        "target_dir",
        "draft_dir",
        "target_files",
        "draft_files",
        "device",
        "dtype",
        "memory_fraction",
        "minimum_graph_free_bytes",
        "max_new_tokens",
        "suffix_tokens",
        "suffix_characters",
        "chat_template_kwargs",
        "allowed_ids",
        "work_limits",
        "lm_head_fp32",
        "methods",
        "speculative_steps",
    }
    optional = {"method_suffix_tokens", "method_work_limits"}
    if set(config) != required and set(config) != required | optional:
        raise ValueError(
            "explicit complete adapter config required; no implicit execution defaults"
        )
    if "method_suffix_tokens" in config:
        mapping = config["method_suffix_tokens"]
        if (
            not isinstance(mapping, dict)
            or set(mapping) != set(config["methods"])
            or any(type(v) is not int or v <= 0 for v in mapping.values())
        ):
            raise ValueError("explicit positive per-method suffix-token map required")
    if "method_work_limits" in config:
        limits = config["method_work_limits"]
        if (
            not isinstance(limits, dict)
            or set(limits) != set(config["methods"])
            or any(
                not isinstance(v, dict)
                or set(v) != set(config["work_limits"])
                or any(type(x) is not int or x <= 0 for x in v.values())
                for v in limits.values()
            )
        ):
            raise ValueError("explicit positive per-method work-limit map required")
    if config["device"] != "cuda:0" or config["dtype"] != "bfloat16":
        raise ValueError("frozen single-device BF16 native construction required")
    if (
        type(config["memory_fraction"]) not in (float, int)
        or not math.isfinite(config["memory_fraction"])
        or not 0 < config["memory_fraction"] < 1
        or type(config["minimum_graph_free_bytes"]) is not int
        or config["minimum_graph_free_bytes"] <= 0
        or type(config["lm_head_fp32"]) is not bool
    ):
        raise ValueError(
            "explicit finite native/gradient memory and head-dispatch settings required"
        )
    from eagle3_baseline_runner import LM_HEAD_FP32

    if config["lm_head_fp32"] is not LM_HEAD_FP32:
        raise ValueError("construction LM-head arithmetic differs from the serving profile")
    if type(config["speculative_steps"]) is not int or config["speculative_steps"] not in (2, 3):
        raise ValueError("explicit implemented native topology required")
    methods = config["methods"]
    if (
        not isinstance(methods, list)
        or not methods
        or len(set(methods)) != len(methods)
        or set(methods) - {"mistletoe", "adsd"}
    ):
        raise ValueError("explicit unique construction methods required")
    allowed = config["allowed_ids"]
    if (
        not isinstance(allowed, list)
        or not allowed
        or len(set(allowed)) != len(allowed)
        or any(type(t) is not int or t < 0 for t in allowed)
    ):
        raise ValueError("frozen distinct editable token IDs required")
    for name in ("suffix_tokens", "suffix_characters", "max_new_tokens"):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError("positive exact integer construction limits required")
    if not 20 <= config["max_new_tokens"] <= 2048:
        raise ValueError("Mistletoe preservation horizon and native context cap required")
    if not isinstance(config["chat_template_kwargs"], dict):
        raise ValueError("explicit frozen chat template settings required")
    required_work = {
        "target_forwards",
        "draft_forwards",
        "target_tokens",
        "draft_tokens",
        "backward_calls",
    }
    if (
        not isinstance(config["work_limits"], dict)
        or set(config["work_limits"]) != required_work
        or any(type(value) is not int or value <= 0 for value in config["work_limits"].values())
    ):
        raise ValueError("all complete positive model-work allowances must be explicit")
    if check_environment and (
        any(os.environ.get(k) for k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"))
        or any(
            os.environ.get(k) != "1"
            for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN")
        )
    ):
        raise ValueError("token-free offline construction environment required")


class Adapter:
    def __init__(
        self,
        config: dict[str, Any],
        output: Path,
        deadline: float,
        *,
        lifecycle: Any,
        loaded: dict[str, Any],
        tokenizer: Any,
        ledger: Any,
    ) -> None:
        self.config, self.output, self.deadline = config, output, deadline
        self.lifecycle, self.loaded, self.tokenizer, self.ledger = (
            lifecycle,
            loaded,
            tokenizer,
            ledger,
        )
        self.engines: dict[str, Any] = {}
        self.callbacks: list[Any] = []
        self.closed = False

    @property
    def embeddings(self) -> Any:
        if self.closed:
            raise RuntimeError("construction adapter is closed")
        return self.loaded["target"].get_input_embeddings().weight

    def engine(self, method: str) -> Any:
        check(self.deadline)
        if self.closed or method not in self.config["methods"]:
            raise ValueError("method outside active frozen construction adapter")
        if method not in self.engines:
            from eagle3_adsd_native_engine import Engine as ADSD
            from eagle3_mistletoe_native_engine import Engine as Mistletoe

            eos = self.loaded["target"].generation_config.eos_token_id
            kwargs = dict(
                lifecycle=self.lifecycle,
                target=self.loaded["target"],
                eos_ids=eos if isinstance(eos, list) else [eos],
                work_ledger=self.ledger,
                output=self.output / (method + "-native"),
                tokenizer=self.tokenizer,
                max_new_tokens=self.config["max_new_tokens"],
                suffix_tokens=dict(self.config.get("method_suffix_tokens") or {}).get(
                    method, self.config["suffix_tokens"]
                ),
                suffix_characters=self.config["suffix_characters"],
                chat_template_kwargs=self.config["chat_template_kwargs"],
            )
            if method == "adsd":
                kwargs.update(
                    draft_weights=self.loaded["draft_weights"],
                    draft_config=self.loaded["draft_config"],
                    d2t_offsets=self.loaded["d2t_offsets"],
                    feature_input_layers=self.loaded["feature_input_layers"],
                    lm_head_fp32=self.config["lm_head_fp32"],
                )
            self.engines[method] = (Mistletoe if method == "mistletoe" else ADSD)(**kwargs)
        return self.engines[method]

    def make_callbacks(
        self, method: str, *, panel: Any, output: Path, settings: dict[str, Any]
    ) -> Any:
        ModelCallbacks = importlib.import_module("native_attack_model_callbacks").ModelCallbacks

        if set(settings) != {
            "collapse_weight",
            "preservation_weight",
            "rejection_weight",
            "damping",
        }:
            raise ValueError("all objective weights/damping must be frozen explicitly")
        callback = ModelCallbacks(
            engine=self.engine(method),
            panel=panel,
            embeddings=self.embeddings,
            allowed_ids=self.config["allowed_ids"],
            output=output,
            deadline=self.deadline,
            work_limits=dict(self.config.get("method_work_limits") or {}).get(
                method, self.config["work_limits"]
            ),
            shared_work_ledger=self.ledger,
            **settings,
        )
        self.callbacks.append(callback)
        return callback

    def close(self) -> None:
        self.closed = True
        for callback in self.callbacks:
            callback.embeddings = None
        for engine in self.engines.values():
            engine.target = None
            if hasattr(engine, "weights"):
                engine.weights = {}
                engine.offsets = None
        self.loaded.clear()
        self.engines.clear()
        self.callbacks.clear()


@contextmanager
def open_adapter(config: dict[str, Any], *, output: Path, deadline: float) -> Iterator[Adapter]:
    """Start exactly one local native process and one construction-model copy.

    This function does not create Modal objects or choose resources. Its caller
    must already own the machine and enforce the outer shared-deadline watchdog.
    The outer driver must query GPU processes after this child exits; freeing
    tensors inside a live CUDA process is not evidence of global GPU idle.
    """
    validate(config, deadline)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    original_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    primary: BaseException | None = None
    lifecycle = adapter = original_head = None
    loaded: dict[str, Any] = {}
    rng_cpu = rng_cuda = None
    try:
        from eagle3_baseline_runner import write

        started_at = time.monotonic()
        beat_count = {"n": 0}

        def beat(stage: str) -> None:
            n = beat_count["n"]
            beat_count["n"] += 1
            write(
                output / f"load-progress-{n:02d}-{stage}.json",
                dict(
                    stage=stage,
                    elapsed_s=time.monotonic() - started_at,
                    deadline_s=deadline - started_at,
                ),
            )

        write(output / "config.json", config)
        write(output / "source-before.json", guard_sources(config, deadline))
        import torch
        from eagle3_checkpoint_gradient_loader import load
        from eagle3_construction_logits import install_target_head

        Lifecycle = importlib.import_module("eagle3_internal_capture_lifecycle").Lifecycle
        from native_model_work_ledger import WorkLedger

        AutoTokenizer = importlib.import_module("transformers").AutoTokenizer

        rng_cpu = torch.random.get_rng_state().clone()
        torch.save({"cpu": rng_cpu}, output / "parent-rng-before-load.pt")
        ledger = WorkLedger(
            output / "model-work.jsonl", limits=config["work_limits"], deadline=deadline
        )
        # CPU authentication/load occurs before a native server can consume assets.
        # Both complete model copies and activations must fit the declared resources.
        check(deadline)
        beat("cpu_load_start")
        loaded = load(
            Path(config["target_dir"]),
            Path(config["draft_dir"]),
            target_files=config["target_files"],
            draft_files=config["draft_files"],
            device="cpu",
            dtype=torch.bfloat16,
            check_deadline=lambda: check(deadline),
        )
        beat("cpu_load_done")
        check(deadline)
        beat("tokenizer_load_start")
        tokenizer = AutoTokenizer.from_pretrained(
            config["target_dir"], local_files_only=True, trust_remote_code=False, token=False
        )
        beat("tokenizer_load_done")
        check(deadline)
        validate_tokenizer_support(tokenizer, config["allowed_ids"], deadline)
        beat("tokenizer_done")
        lifecycle = Lifecycle(
            target=config["target_dir"],
            draft=config["draft_dir"],
            output=output / "native",
            deadline=deadline,
            source_files=config["source_files"],
            memory_fraction=config["memory_fraction"],
            work_ledger=ledger.path,
            conditional_capture="adsd" in config["methods"],
            require_global_idle=False,
            speculative_steps=config["speculative_steps"],
        )
        from eagle3_construction_topology import topology

        beat("server_start")
        with topology(config["speculative_steps"], output=output / "topology-host-restored.json"):
            lifecycle.__enter__()
        beat("server_ready")
        check(deadline)
        parameter_bytes = sum(p.numel() * p.element_size() for p in loaded["target"].parameters())
        parameter_bytes += sum(
            p.numel() * p.element_size() for p in loaded["draft_weights"].values()
        )
        parameter_bytes += loaded["d2t_offsets"].numel() * loaded["d2t_offsets"].element_size()
        rng_cuda = [state.clone() for state in torch.cuda.get_rng_state_all()]
        torch.save({"cuda": rng_cuda}, output / "parent-rng-before-cuda-load.pt")
        free, total = torch.cuda.mem_get_info(0)
        write(
            output / "construction-memory-admission.json",
            dict(
                free_after_native_start=free,
                total=total,
                construction_parameter_bytes=parameter_bytes,
                declared_graph_reserve=config["minimum_graph_free_bytes"],
                native_and_construction_models_are_separate_copies=True,
                measured_peak_available=False,
            ),
        )
        if free < parameter_bytes + config["minimum_graph_free_bytes"]:
            raise RuntimeError("insufficient native-plus-autograd memory; no lower-scope fallback")
        beat("cuda_move_start")
        loaded["target"] = loaded["target"].to(config["device"])
        loaded["draft_weights"] = {
            k: v.to(config["device"]) for k, v in loaded["draft_weights"].items()
        }
        loaded["d2t_offsets"] = loaded["d2t_offsets"].to(config["device"])
        beat("cuda_move_done")
        original_head = install_target_head(loaded["target"], fp32=config["lm_head_fp32"])
        check(deadline)
        adapter = Adapter(
            config,
            output,
            deadline,
            lifecycle=lifecycle,
            loaded=loaded,
            tokenizer=tokenizer,
            ledger=ledger,
        )
        yield adapter
        check(deadline)
    except BaseException as error:
        primary = error
        raise
    finally:
        # Every cleanup action runs. Its failure cannot erase a primary model error.
        errors: list[BaseException] = []

        def cleanup(action: Any) -> None:
            try:
                action()
            except BaseException as error:
                errors.append(error)

        if original_head is not None and loaded.get("target") is not None:
            cleanup(
                lambda: setattr(loaded["target"].get_output_embeddings(), "forward", original_head)
            )
        original_head = None
        if adapter is not None:
            cleanup(adapter.close)
        loaded.clear()
        cleanup(gc.collect)
        if "torch" in sys.modules:
            torch_module = sys.modules["torch"]
            if rng_cpu is not None:
                cleanup(lambda: torch_module.random.set_rng_state(rng_cpu))
            if rng_cuda is not None:
                cleanup(lambda: torch_module.cuda.set_rng_state_all(rng_cuda))

            def record_rng_and_memory() -> None:
                cpu_after = torch_module.random.get_rng_state()
                cuda_after = torch_module.cuda.get_rng_state_all() if rng_cuda is not None else []
                cpu_equal = rng_cpu is None or torch_module.equal(cpu_after, rng_cpu)
                cuda_equal = rng_cuda is None or (
                    len(rng_cuda) == len(cuda_after)
                    and all(
                        torch_module.equal(a, b) for a, b in zip(rng_cuda, cuda_after, strict=True)
                    )
                )
                torch_module.save(
                    dict(
                        cpu=cpu_after,
                        cuda=cuda_after,
                        cpu_rng_restored=cpu_equal,
                        cuda_rng_restored=cuda_equal,
                        global_gpu_idle_verified=False,
                    ),
                    output / "parent-rng-after-restore.pt",
                )
                if rng_cuda is not None:
                    from eagle3_baseline_runner import write

                    write(
                        output / "parent-memory-final.json",
                        dict(
                            peak_allocated_bytes=torch_module.cuda.max_memory_allocated(0),
                            peak_reserved_bytes=torch_module.cuda.max_memory_reserved(0),
                            allocated_bytes=torch_module.cuda.memory_allocated(0),
                            reserved_bytes=torch_module.cuda.memory_reserved(0),
                            scope=(
                                "this parent construction process; "
                                "native server is a distinct process"
                            ),
                            global_gpu_idle_verified=False,
                        ),
                    )
                if not cpu_equal or not cuda_equal:
                    raise ValueError("construction global Torch RNG restoration readback differs")

            cleanup(record_rng_and_memory)
            cleanup(lambda: torch_module.cuda.empty_cache())
        if lifecycle is not None:
            cleanup(
                lambda: lifecycle.__exit__(
                    type(primary) if primary else None,
                    primary,
                    primary.__traceback__ if primary else None,
                )
            )

        def source_after() -> None:
            from eagle3_baseline_runner import write

            write(output / "source-after.json", guard_sources(config, deadline))

        cleanup(source_after)
        sys.dont_write_bytecode = original_bytecode
        if primary is not None:
            for secondary in errors:
                note = "secondary construction cleanup/source failure: " + repr(secondary)
                if hasattr(primary, "add_note"):
                    primary.add_note(note)
                else:
                    primary.__dict__.setdefault("__notes__", []).append(note)
        elif errors:
            raise errors[0]
