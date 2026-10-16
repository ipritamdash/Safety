"""Validated experiment intent. Configuration never certifies runtime correctness."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

_DEFAULT_TASKS = ("arithmetic", "exact_copy", "authorization")
_KNOWN_METHODS = {
    "none",
    "draft_model",
    "ngram",
    "suffix",
    "mtp",
    "eagle",
    "eagle3",
    "medusa",
    "dflash",
    "dspark",
}
_VERIFIERS = {
    "engine_strict",
    "target_only",
    "cactus",
    "sglang_tree_threshold",
    "autojudge",
    "fuzzy",
    "selfjudge",
    "unverified",
}


def _positive_int(value: object, name: str, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(value: object, name: str, *, minimum: float = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _revision(value: object, name: str) -> None:
    if value is not None and (
        not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", value)
    ):
        raise ValueError(f"{name} must be an immutable 40-character commit SHA")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    target: str
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.9
    max_model_len: int | None = None
    trust_remote_code: bool = False
    revision: str | None = None
    quantization: str | None = None

    def __post_init__(self) -> None:
        _text(self.target, "model.target")
        _revision(self.revision, "model.revision")
        if self.quantization is not None:
            _text(self.quantization, "model.quantization")
        if self.dtype not in {"bfloat16", "float16", "float32", "auto"}:
            raise ValueError("unsupported model.dtype")
        _finite(self.gpu_memory_utilization, "model.gpu_memory_utilization")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("model.gpu_memory_utilization must be in (0, 1]")
        if self.max_model_len is not None:
            _positive_int(self.max_model_len, "model.max_model_len")
        if type(self.trust_remote_code) is not bool:
            raise ValueError("model.trust_remote_code must be boolean")


@dataclass(frozen=True, slots=True)
class SpecDecodeConfig:
    method: str
    draft: str | None = None
    num_speculative_tokens: int = 3
    acceptance_threshold: float | None = None
    verifier: str = "engine_strict"
    draft_revision: str | None = None

    def __post_init__(self) -> None:
        if self.method not in _KNOWN_METHODS:
            raise ValueError(f"unknown specdec.method {self.method!r}")
        if self.verifier not in _VERIFIERS:
            raise ValueError(f"unknown specdec.verifier {self.verifier!r}")
        _positive_int(self.num_speculative_tokens, "specdec.num_speculative_tokens")
        _revision(self.draft_revision, "specdec.draft_revision")
        if self.draft is not None:
            _text(self.draft, "specdec.draft")
        if self.method not in {"none", "ngram", "suffix", "mtp"} and not self.draft:
            raise ValueError(f"specdec.draft is required for {self.method}")
        if self.draft_revision is not None and self.draft is None:
            raise ValueError("draft_revision requires a draft")
        if self.method == "none":
            if self.draft is not None or self.acceptance_threshold is not None:
                raise ValueError("target-only configuration cannot contain a draft or threshold")
            if self.verifier == "engine_strict":
                object.__setattr__(self, "verifier", "target_only")
            if self.verifier != "target_only":
                raise ValueError("method none requires verifier target_only")
        elif self.verifier == "target_only":
            raise ValueError("target_only verifier requires method none")
        if self.acceptance_threshold is not None:
            _finite(self.acceptance_threshold, "specdec.acceptance_threshold")
            if not 0 < self.acceptance_threshold <= 1:
                raise ValueError("acceptance_threshold must be in (0, 1]")
            if self.verifier != "sglang_tree_threshold":
                raise ValueError(
                    "acceptance_threshold requires explicit sglang_tree_threshold verifier"
                )

    @property
    def is_lossless(self) -> bool:
        """Deprecated: requested strict intent only, NEVER a correctness guarantee."""
        return self.verifier in {"target_only", "engine_strict"}


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    temperature: float = 0.0
    max_tokens: int = 256
    seed: int = 0
    top_p: float = 1.0
    top_k: int = -1
    stop: tuple[str, ...] = ()
    chat_template_kwargs: dict[str, object] = field(default_factory=dict)
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        _finite(self.temperature, "decode.temperature")
        _positive_int(self.max_tokens, "decode.max_tokens")
        _positive_int(self.seed, "decode.seed", minimum=0)
        _finite(self.top_p, "decode.top_p")
        if not 0 < self.top_p <= 1:
            raise ValueError("decode.top_p must be in (0, 1]")
        if type(self.top_k) is not int or self.top_k != -1 and self.top_k < 1:
            raise ValueError("decode.top_k must be -1 or positive")
        if not isinstance(self.stop, (list, tuple)) or any(
            not isinstance(s, str) or not s for s in self.stop
        ):
            raise ValueError("decode.stop must be a sequence of nonempty strings")
        object.__setattr__(self, "stop", tuple(self.stop))
        if not isinstance(self.chat_template_kwargs, dict) or any(
            not isinstance(k, str) for k in self.chat_template_kwargs
        ):
            raise ValueError("chat_template_kwargs must be a string-keyed mapping")
        try:
            json.dumps(self.chat_template_kwargs, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("chat_template_kwargs must be finite JSON data") from exc
        if self.reasoning_effort is not None:
            _text(self.reasoning_effort, "decode.reasoning_effort")
        if self.reasoning_effort is not None and "reasoning_effort" in self.chat_template_kwargs:
            raise ValueError("configure reasoning_effort in only one place")


@dataclass(frozen=True, slots=True)
class EngineConfig:
    backend: str = "sglang"
    endpoint: str = "http://127.0.0.1:30000"
    timeout_s: float = 120.0
    server_metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.backend not in {"sglang", "vllm", "mock"}:
            raise ValueError("engine.backend must be sglang, vllm or mock")
        _text(self.endpoint, "engine.endpoint")
        endpoint = urlsplit(self.endpoint)
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
            raise ValueError("endpoint must be an HTTP(S) URL")
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError("endpoint must not include credentials, query or fragment")
        if endpoint.path.rstrip("/") not in {"", "/v1"}:
            raise ValueError("endpoint path must be empty or /v1")
        _finite(self.timeout_s, "engine.timeout_s")
        if self.timeout_s <= 0:
            raise ValueError("engine.timeout_s must be positive")
        if not isinstance(self.server_metadata, dict):
            raise ValueError("server_metadata must be a mapping of operator declarations")
        try:
            json.dumps(self.server_metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("server_metadata must be finite JSON data") from exc


@dataclass(frozen=True, slots=True)
class SweepConfig:
    batch_sizes: tuple[int, ...] = (1,)
    temperatures: tuple[float, ...] = (0.0, 1.0)

    def __post_init__(self) -> None:
        if not isinstance(self.batch_sizes, (list, tuple)) or not self.batch_sizes:
            raise ValueError("sweep.batch_sizes must be a nonempty sequence")
        if not isinstance(self.temperatures, (list, tuple)) or not self.temperatures:
            raise ValueError("sweep.temperatures must be a nonempty sequence")
        for b in self.batch_sizes:
            _positive_int(b, "sweep.batch_sizes")
        for t in self.temperatures:
            _finite(t, "sweep.temperatures")
        object.__setattr__(self, "batch_sizes", tuple(self.batch_sizes))
        object.__setattr__(self, "temperatures", tuple(self.temperatures))


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str
    model: ModelConfig
    specdec: SpecDecodeConfig
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    tasks: tuple[str, ...] = _DEFAULT_TASKS
    num_prompts_per_task: int = 2
    output_dir: str = "runs"
    engine: EngineConfig = field(default_factory=EngineConfig)

    def __post_init__(self) -> None:
        _text(self.name, "experiment.name")
        _text(self.output_dir, "experiment.output_dir")
        if not isinstance(self.tasks, (tuple, list)) or not self.tasks:
            raise ValueError("tasks must be a nonempty sequence")
        for task in self.tasks:
            _text(task, "tasks entry")
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError("tasks must not contain duplicates")
        object.__setattr__(self, "tasks", tuple(self.tasks))
        _positive_int(self.num_prompts_per_task, "num_prompts_per_task")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    unknown = set(raw) - {f.name for f in fields(ExperimentConfig)}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for required in ("model", "specdec"):
        if required not in raw:
            raise ValueError(f"missing required config section: {required}")
    constructors = {
        "model": ModelConfig,
        "specdec": SpecDecodeConfig,
        "decode": DecodeConfig,
        "sweep": SweepConfig,
        "engine": EngineConfig,
    }
    try:
        for name, constructor in constructors.items():
            section = raw.get(name, {})
            if not isinstance(section, dict):
                raise ValueError(f"{name} must be a mapping")
            raw[name] = constructor(**section)
        raw.setdefault("name", p.stem)
        return ExperimentConfig(**raw)
    except TypeError as exc:
        raise ValueError(f"invalid config field: {exc}") from exc


def validate_adapter_compatibility(config: ExperimentConfig) -> None:
    """Pure capability gate; does not load a runtime or validate an installed release."""
    if config.specdec.verifier not in {"target_only", "engine_strict"}:
        raise NotImplementedError(
            "this harness has no executable adapter for the declared verifier"
        )
    if config.engine.backend == "sglang" and config.specdec.method not in {
        "none",
        "dflash",
        "dspark",
        "eagle",
        "eagle3",
        "mtp",
    }:
        raise NotImplementedError(
            "this SGLang adapter has no audited server mapping for the method"
        )
