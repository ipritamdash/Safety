"""Typed, validated experiment configuration.

Configs are plain dataclasses loaded from YAML (see ``configs/``). Validation is strict and
fails fast: an invalid config raises before any GPU time is spent. Every field maps to a
decision the roadmap already fixed, so the docstrings cite the relevant section.

The config is intentionally serializable back to a dict (:meth:`ExperimentConfig.to_dict`) so
the exact, resolved configuration is logged with every run for reproducibility (roadmap §17).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "ModelConfig",
    "SpecDecodeConfig",
    "DecodeConfig",
    "SweepConfig",
    "ExperimentConfig",
    "load_config",
]

# Default Spec-Bench subtasks (roadmap §6). Defined at module level so it can be referenced
# both as a dataclass default and inside load_config without touching a slotted class variable.
_DEFAULT_TASKS: tuple[str, ...] = (
    "mt_bench",
    "summarization",
    "rag",
    "translation",
    "qa",
    "math_reasoning",
)

# Method values verified against vLLM docs (docs.vllm.ai/en/latest/features/speculative_decoding/,
# accessed 2026-10-01). "eagle" and "medusa" are accepted by older vLLM versions but are not in
# the current method list; they are allowed here with a warning left to the engine layer.
_KNOWN_METHODS = frozenset(
    {"draft_model", "ngram", "suffix", "mtp", "eagle", "eagle3", "medusa", "dflash"}
)
_MODEL_FREE_METHODS = frozenset({"ngram", "suffix"})


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Target model identity and serving precision.

    Attributes:
        target: HuggingFace repo ID of the target model (e.g. ``Qwen/Qwen2.5-7B-Instruct``).
        dtype: Serving dtype. ``bfloat16`` is the default; ``float32`` is used for the FP32
            losslessness control (roadmap §12).
        gpu_memory_utilization: vLLM memory fraction in ``(0, 1]``.
        max_model_len: Optional context-length cap; ``None`` uses the model default.
        trust_remote_code: Passed through to the loader; keep ``False`` unless a specific model
            requires it.
    """

    target: str
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.9
    max_model_len: int | None = None
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if not self.target:
            raise ValueError("model.target must be a non-empty HuggingFace repo ID")
        if self.dtype not in {"bfloat16", "float16", "float32", "auto"}:
            raise ValueError(
                f"model.dtype must be one of bfloat16/float16/float32/auto, got {self.dtype!r}"
            )
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"model.gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization}"
            )
        if self.max_model_len is not None and self.max_model_len <= 0:
            raise ValueError(f"model.max_model_len must be positive, got {self.max_model_len}")


@dataclass(frozen=True, slots=True)
class SpecDecodeConfig:
    """Speculative-decoding method and draft artifact.

    Field names mirror vLLM's ``speculative_config`` where they correspond, so the engine can
    build that dict directly (keys verified against the vLLM docs, 2026-10-01).

    Attributes:
        method: One of the known methods (``draft_model``, ``eagle3``, ``ngram``, ...).
        draft: Draft model or head repo ID; required unless the method is model-free
            (``ngram``, ``suffix``).
        num_speculative_tokens: Draft length ``gamma``, ``> 0``.
        acceptance_threshold: Optional relaxed-acceptance threshold in ``(0, 1]``. ``None`` or
            ``1.0`` is exact/lossless; a lower value selects the lossy regime studied in A1
            (roadmap §9). Engine maps this onto the framework's own knob.
    """

    method: str
    draft: str | None = None
    num_speculative_tokens: int = 3
    acceptance_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.method not in _KNOWN_METHODS:
            raise ValueError(
                f"specdec.method {self.method!r} not recognized; known: {sorted(_KNOWN_METHODS)}"
            )
        if self.method not in _MODEL_FREE_METHODS and not self.draft:
            raise ValueError(f"specdec.draft is required for method {self.method!r}")
        if self.num_speculative_tokens <= 0:
            raise ValueError(
                "specdec.num_speculative_tokens must be positive, got "
                f"{self.num_speculative_tokens}"
            )
        if self.acceptance_threshold is not None and not (0.0 < self.acceptance_threshold <= 1.0):
            raise ValueError(
                f"specdec.acceptance_threshold must be in (0, 1], got {self.acceptance_threshold}"
            )

    @property
    def is_lossless(self) -> bool:
        """Whether this config requests exact (lossless) verification."""
        return self.acceptance_threshold is None or self.acceptance_threshold == 1.0


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    """Sampling parameters held fixed across a comparison.

    Attributes:
        temperature: Default/smoke temperature only. The sweep runner uses
            :attr:`SweepConfig.temperatures` for the actual runs (roadmap §6 requires both 0.0
            and 1.0), so this field is a single-shot default and is not what a swept run reports.
        max_tokens: Maximum new tokens per generation, ``> 0``.
        seed: Base RNG seed for reproducibility (the engine derives per-prompt seeds from it).
    """

    temperature: float = 0.0
    max_tokens: int = 256
    seed: int = 0

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError(f"decode.temperature must be non-negative, got {self.temperature}")
        if self.max_tokens <= 0:
            raise ValueError(f"decode.max_tokens must be positive, got {self.max_tokens}")


@dataclass(frozen=True, slots=True)
class SweepConfig:
    """Axes swept during an experiment.

    Attributes:
        batch_sizes: Batch sizes to sweep; roadmap §6 mandates a sweep because speedup depends
            on batch size.
        temperatures: Temperatures to sweep; roadmap §6 requires both greedy and sampling.
    """

    batch_sizes: tuple[int, ...] = (1, 4, 16, 64)
    temperatures: tuple[float, ...] = (0.0, 1.0)

    def __post_init__(self) -> None:
        if not self.batch_sizes or any(b <= 0 for b in self.batch_sizes):
            raise ValueError(
                f"sweep.batch_sizes must be non-empty positive ints, got {self.batch_sizes}"
            )
        if not self.temperatures or any(t < 0 for t in self.temperatures):
            raise ValueError(
                f"sweep.temperatures must be non-empty and non-negative, got {self.temperatures}"
            )


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Top-level experiment configuration.

    Attributes:
        name: Short experiment identifier, used in run directory names.
        model: Target model config.
        specdec: Speculative-decoding config.
        decode: Sampling config.
        sweep: Sweep axes.
        tasks: Spec-Bench subtask names to run (roadmap §6).
        num_prompts_per_task: Prompts sampled per task; Spec-Bench uses 80.
        output_dir: Root directory for run outputs.
    """

    name: str
    model: ModelConfig
    specdec: SpecDecodeConfig
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    tasks: tuple[str, ...] = _DEFAULT_TASKS
    num_prompts_per_task: int = 80
    output_dir: str = "runs"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("experiment.name must be non-empty")
        if not self.tasks:
            raise ValueError("experiment.tasks must be non-empty")
        if self.num_prompts_per_task <= 0:
            raise ValueError(
                "experiment.num_prompts_per_task must be positive, got "
                f"{self.num_prompts_per_task}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the fully resolved config as a plain dict, for logging."""
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an :class:`ExperimentConfig` from a YAML file.

    Args:
        path: Path to a YAML config (see ``configs/baseline_qwen.yaml``).

    Returns:
        A validated :class:`ExperimentConfig`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the YAML is malformed or fails validation.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"config not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config root must be a mapping, got {type(raw).__name__}")

    if "model" not in raw:
        raise ValueError("missing required config section: 'model'")
    if "specdec" not in raw:
        raise ValueError("missing required config section: 'specdec'")
    # Unknown sub-keys raise TypeError from the dataclass; surface them as ValueError so the
    # documented contract ("ValueError on malformed config") holds for every bad-key case.
    try:
        model = ModelConfig(**raw["model"])
        specdec = SpecDecodeConfig(**raw["specdec"])
        decode = DecodeConfig(**raw.get("decode", {}))
    except TypeError as exc:
        raise ValueError(f"invalid config field: {exc}") from exc

    sweep_raw = raw.get("sweep", {})
    _default_sweep = SweepConfig()
    sweep = SweepConfig(
        batch_sizes=tuple(sweep_raw.get("batch_sizes", _default_sweep.batch_sizes)),
        temperatures=tuple(sweep_raw.get("temperatures", _default_sweep.temperatures)),
    )

    known = {
        "name", "model", "specdec", "decode", "sweep", "tasks",
        "num_prompts_per_task", "output_dir",
    }
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")

    return ExperimentConfig(
        name=raw.get("name", p.stem),
        model=model,
        specdec=specdec,
        decode=decode,
        sweep=sweep,
        tasks=tuple(raw.get("tasks", _DEFAULT_TASKS)),
        num_prompts_per_task=raw.get("num_prompts_per_task", 80),
        output_dir=raw.get("output_dir", "runs"),
    )
