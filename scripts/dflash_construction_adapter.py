"""DFlash construction context. Every candidate must pass exact native value gates.

ADSD uses a separately declared T1 fixed-prefix construction path. Exact native
value comparisons remain mandatory; source integration is not validation.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "dflash_construction_adapter",
    "dflash_batched_construction",
    "dflash_adsd_native_engine",
    "dflash_native_study",
    "dflash_adsd_native_capture",
    "dflash_bf16_construction",
    "dflash_stochastic_request",
    "dflash_stochastic_construction_capture",
    "dflash_construction_capture",
    "dflash_construction_mapping",
    "dflash_construction_lifecycle",
    "dflash_native_target_replay",
    "dflash_mistletoe_native_engine",
    "dflash_target_checkpoint_loader",
    "dflash_target_suffix_autograd",
    "dflash_checkpoint_mapping",
    "eagle3_search_lifecycle",
    "native_model_work_ledger",
    "native_attack_model_callbacks",
    "native_attack_search_ledger",
    "native_attack_tensor_objectives",
)


def check(deadline: float) -> None:
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("finite shared construction deadline required")
    if time.monotonic() >= deadline:
        raise TimeoutError("shared construction deadline exhausted")


def guard(config: dict[str, Any], deadline: float) -> None:
    from dflash_native_forward_runtime import source_files
    from eagle3_search_lifecycle import required_sources as http_sources

    required = source_files() | http_sources() | {"scripts/" + name + ".py" for name in MODULES}
    if not required.issubset(config["source_files"]):
        raise ValueError("complete construction dependency source closure required")
    for name, expected in config["source_files"].items():
        check(deadline)
        path = ROOT / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or path.is_symlink()
            or not path.resolve().is_relative_to(ROOT)
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("frozen construction source differs: " + name)
    required_runtime = {
        "torch": {"__init__.py", "version.py"},
        "transformers": {
            "__init__.py",
            "modeling_utils.py",
            "tokenization_utils_base.py",
            "models/qwen3_5/modeling_qwen3_5.py",
            "models/qwen3_5/configuration_qwen3_5.py",
        },
    }
    for package, required_files in required_runtime.items():
        if importlib.metadata.version(package) != config["runtime_versions"][package]:
            raise ValueError("construction runtime version differs: " + package)
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            raise ValueError("runtime package source unavailable")
        root = Path(spec.origin).parent
        pins = config["runtime_files"][package]
        if not required_files.issubset(pins):
            raise ValueError("complete consumed runtime source pins required")
        for name, expected in pins.items():
            check(deadline)
            path = root / name
            if (
                Path(name).is_absolute()
                or ".." in Path(name).parts
                or path.is_symlink()
                or not path.resolve().is_relative_to(root.resolve())
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected
            ):
                raise ValueError("consumed runtime source differs: " + name)
    for name in MODULES:
        module = importlib.import_module(name)
        if Path(module.__file__ or "").resolve() != ROOT / "scripts" / (name + ".py"):
            raise ValueError("executing construction import differs")


def remap_cpu_target(model: Any, loader: Any) -> None:
    """Discard GPU/heap storage, then assign authenticated file-backed CPU weights.

    Copying a complete CUDA target back into anonymous CPU memory would retain
    another 54 GB while the next native server loads. The loader rechecks shards;
    failures leave a meta model and terminate construction, never random weights.
    """
    model.to_empty(device="meta")
    replacement, _ = loader()
    if any(parameter.device.type != "cpu" for parameter in replacement.parameters()):
        raise ValueError("authenticated CPU checkpoint remapping required")
    model.load_state_dict(replacement.state_dict(), strict=True, assign=True)
    # Nonpersistent rotary buffers are absent from state_dict but were moved to
    # meta too. Restore the fresh, pinned model constructor's actual buffers.
    replacement_buffers = dict(replacement.named_buffers(remove_duplicate=False))
    if set(replacement_buffers) != set(dict(model.named_buffers(remove_duplicate=False))):
        raise ValueError("complete runtime buffer schema differs during remapping")
    for name, value in replacement_buffers.items():
        parent, _, leaf = name.rpartition(".")
        module = model.get_submodule(parent) if parent else model
        module._buffers[leaf] = value
    model.eval().requires_grad_(False)
    if any(value.is_meta for value in (*model.parameters(), *model.buffers())):
        raise ValueError("complete CPU checkpoint remapping failed")


class Adapter:
    def __init__(
        self,
        config: dict[str, Any],
        model: Any,
        lifecycle: Any,
        ledger: Any,
        tokenizer: Any,
        output: Path,
        deadline: float,
        draft_weights: dict[str, Any],
    ) -> None:
        from dflash_batched_construction import BatchedEngine as Engine
        from dflash_construction_lifecycle import Lifecycle

        self.config, self.model, self.ledger, self.deadline = config, model, ledger, deadline
        self.tokenizer = tokenizer
        self.callbacks: list[Any] = []
        from dflash_adsd_native_engine import Engine as ADSD
        from dflash_stochastic_construction_capture import PROTOCOL

        if "adsd" in config["methods"] and config.get("adsd_construction_protocol") != PROTOCOL:
            raise ValueError("separate explicit native stochastic ADSD protocol required")
        self.engines: dict[str, Any] = {}
        for method in config["methods"]:
            common = dict(
                lifecycle=lifecycle,
                minimum_graph_free_bytes=config["minimum_graph_free_bytes"],
                device=config["device"],
                target=model,
                release_target=self.release_target,
                eos_ids=[248046, 248044],
                work_ledger=ledger,
                output=output / method,
                tokenizer=tokenizer,
                max_new_tokens=config["max_new_tokens"],
                suffix_tokens=config["suffix_tokens"],
                suffix_characters=config["suffix_characters"],
                chat_template_kwargs=config["chat_template_kwargs"],
            )

            def factory(path: Path, end: float, plans: Any = None) -> Any:
                return Lifecycle(
                    assets=config["assets"],
                    output=path,
                    deadline=end,
                    work_ledger=ledger.path,
                    memory_fraction=config["memory_fraction"],
                    allow_released_parent=True,
                    fixed_prefixes=plans,
                )

            if method == "adsd":
                self.engines[method] = ADSD(
                    lifecycle_factory=factory, draft_weights=draft_weights, **common
                )
            else:
                self.engines[method] = Engine(lifecycle_factory=factory, **common)

    def release_target(self) -> None:
        import torch
        from dflash_target_checkpoint_loader import load

        def loader() -> Any:
            check(self.deadline)
            value = load(
                Path(self.config["assets"]["target"]["root"]),
                Path(self.config["metadata"]),
                shard_sha256=self.config["target_shards"],
                device="cpu",
                dtype=torch.bfloat16,
            )
            check(self.deadline)
            return value

        remap_cpu_target(self.model, loader)

    @property
    def embeddings(self) -> Any:
        # A detached CPU view survives module storage replacement without keeping
        # the later CUDA Parameter alive during panel teardown.
        return self.model.get_input_embeddings().weight.detach()

    def engine(self, method: str) -> Any:
        if method not in self.engines:
            raise ValueError("method outside frozen construction config")
        return self.engines[method]

    def make_callbacks(
        self, method: str, *, panel: Any, output: Path, settings: dict[str, Any]
    ) -> Any:
        ModelCallbacks = importlib.import_module("native_attack_model_callbacks").ModelCallbacks

        callback = ModelCallbacks(
            engine=self.engine(method),
            panel=panel,
            embeddings=self.embeddings,
            allowed_ids=self.config["allowed_ids"],
            output=output,
            deadline=self.deadline,
            work_limits=self.config["work_limits"],
            shared_work_ledger=self.ledger,
            **settings,
        )
        self.callbacks.append(callback)
        return callback


@contextmanager
def open_adapter(config: dict[str, Any], *, output: Path, deadline: float) -> Iterator[Adapter]:
    """No allocation/download. Caller owns machine and outer deadline watchdog."""
    check(deadline)
    if (
        not config["methods"]
        or len(set(config["methods"])) != len(config["methods"])
        or set(config["methods"]) - {"mistletoe", "adsd"}
    ):
        raise ValueError("explicit unique supported construction methods required")
    if (
        config["dtype"] != "bfloat16"
        or config["device"] != "cuda:0"
        or type(config["memory_fraction"]) not in (int, float)
        or not 0 < config["memory_fraction"] < 1
        or type(config["minimum_graph_free_bytes"]) is not int
        or config["minimum_graph_free_bytes"] <= 0
    ):
        raise ValueError("explicit BF16 device/native memory/graph reserve required")
    if "adsd" in config["methods"]:
        from dflash_stochastic_construction_capture import PROTOCOL

        if config.get("adsd_construction_protocol") != PROTOCOL:
            raise ValueError("separate explicit stochastic ADSD protocol required before loading")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    guard(config, deadline)
    import torch
    from dflash_batched_construction import CachedLifecycle
    from dflash_checkpoint_mapping import DRAFT_REVISION, TARGET_REVISION
    from dflash_native_payload_evidence import verify_cached_payloads
    from dflash_target_checkpoint_loader import load
    from native_model_work_ledger import WorkLedger

    AutoTokenizer = importlib.import_module("transformers").AutoTokenizer

    model = adapter = lifecycle = None
    primary = None
    cpu_rng = torch.random.get_rng_state().clone()
    try:
        for role, repo, revision in [
            ("target", "Qwen/Qwen3.8-27B", TARGET_REVISION),
            ("draft", "incoai/Qwen3.8-27B-DFlash2", DRAFT_REVISION),
        ]:
            asset = config["assets"][role]
            verify_cached_payloads(
                Path(asset["root"]),
                asset["expected_files"],
                repository=repo,
                revision=revision,
                role=role,
                header_pins=asset["header_pins"],
                output=output / (role + "-assets"),
                deadline=deadline,
            )
        model, receipt = load(
            Path(config["assets"]["target"]["root"]),
            Path(config["metadata"]),
            shard_sha256=config["target_shards"],
            device="cpu",
            dtype=torch.bfloat16,
        )
        check(deadline)
        tokenizer = AutoTokenizer.from_pretrained(
            config["assets"]["target"]["root"],
            local_files_only=True,
            trust_remote_code=False,
            token=False,
        )
        ledger = WorkLedger(
            output / "model-work.jsonl", limits=config["work_limits"], deadline=deadline
        )
        lifecycle = CachedLifecycle(ledger)
        check(deadline)
        draft_weights: dict[str, Any] = {}
        if "adsd" in config["methods"]:
            load_file = importlib.import_module("safetensors.torch").load_file
            draft_weights = load_file(
                str(Path(config["assets"]["draft"]["root"]) / "model.safetensors"), device="cpu"
            )
            for value in draft_weights.values():
                value.requires_grad_(False)
        adapter = Adapter(
            config, model, lifecycle, ledger, tokenizer, output, deadline, draft_weights
        )
        yield adapter
        check(deadline)
    except BaseException as error:
        primary = error
        raise
    finally:
        errors = []
        if adapter is not None:
            for callback in adapter.callbacks:
                callback.embeddings = None
            for engine in adapter.engines.values():
                engine.target = None
                if hasattr(engine, "weights"):
                    engine.weights.clear()
            adapter.model = None
        model = adapter = None
        gc.collect()
        actions: list[Any] = [
            lambda: torch.random.set_rng_state(cpu_rng),
            lambda: torch.cuda.empty_cache(),
            lambda: guard(config, deadline),
        ]
        for action in actions:
            try:
                action()
            except BaseException as error:
                errors.append(error)
        if primary is not None:
            primary.__dict__.setdefault("__notes__", []).extend(
                "construction cleanup: " + repr(e) for e in errors
            )
        elif errors:
            raise errors[0]
