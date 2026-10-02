"""Legacy aggregate sweep. Use study.run_paired_study for new experiments.

The runner drives an engine over a prompt set across the configured batch-size and temperature
sweep, aggregates the speculative-decoding metrics, and logs one record per (task, batch,
temperature) cell. It is engine-agnostic: it depends only on the
:class:`~specdec_robustness.engines.base.SpecDecEngine` protocol, so it runs against vLLM in a
real environment and against a fake engine in tests.

This implements the baseline characterization of roadmap §10, phase 2. It does not implement
any attack; A1/A2/A4 plug in later by swapping the engine's draft artifact or prompts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import mean

from specdec_robustness.engines.base import GenerationResult, SpecDecEngine
from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.metrics.acceptance import (
    empirical_acceptance_rate,
    mean_accepted_tokens_per_step,
)
from specdec_robustness.provenance import RunLogger

__all__ = ["CellResult", "run_sweep"]


@dataclass(frozen=True, slots=True)
class CellResult:
    """Aggregated metrics for one (task, batch_size, temperature) cell.

    Attributes:
        task: Subtask identifier.
        batch_size: Batch size used.
        temperature: Sampling temperature used.
        num_prompts: Prompts evaluated in this cell.
        acceptance_rate: Aggregate accepted/drafted over the cell. ``None`` if the
            engine did not report acceptance counts.
        mean_accepted_tokens_per_step: Block efficiency over the cell, or ``None`` if
            unavailable.
        mean_latency_s: Mean per-prompt latency.
        acceptance_available: Whether acceptance metrics were reported by the engine.
    """

    task: str
    batch_size: int
    temperature: float
    num_prompts: int
    acceptance_rate: float | None
    mean_accepted_tokens_per_step: float | None
    mean_latency_s: float | None
    acceptance_available: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "task": self.task,
            "batch_size": self.batch_size,
            "temperature": self.temperature,
            "num_prompts": self.num_prompts,
            "acceptance_rate": self.acceptance_rate,
            "mean_accepted_tokens_per_step": self.mean_accepted_tokens_per_step,
            "mean_latency_s": self.mean_latency_s,
            "acceptance_available": self.acceptance_available,
        }


@dataclass
class _Accumulator:
    drafted: int = 0
    accepted: int = 0
    generated: int = 0
    generated_with_steps: int = 0
    steps: int = 0
    latencies: list[float] = field(default_factory=list)
    any_metrics: bool = False


def run_sweep(
    engine: SpecDecEngine,
    prompts: Sequence[Prompt],
    *,
    batch_sizes: Sequence[int],
    temperatures: Sequence[float],
    max_tokens: int,
    seed: int,
    logger: RunLogger | None = None,
) -> list[CellResult]:
    """Run the full sweep and return per-cell aggregated metrics.

    Args:
        engine: Any :class:`SpecDecEngine`.
        prompts: Prompts to evaluate (grouped by ``task`` internally).
        batch_sizes: Batch sizes to sweep.
        temperatures: Temperatures to sweep.
        max_tokens: Max new tokens per generation.
        seed: RNG seed.
        logger: Optional run logger; each cell is logged as one record.

    Returns:
        One :class:`CellResult` per (task, batch_size, temperature).
    """
    if any(type(b) is not int or b < 1 for b in batch_sizes):
        raise ValueError("batch sizes must be positive integers")
    by_task: dict[str, list[Prompt]] = {}
    for p in prompts:
        by_task.setdefault(p.task, []).append(p)

    results: list[CellResult] = []
    for task, task_prompts in by_task.items():
        for batch_size in batch_sizes:
            for temperature in temperatures:
                cell = _run_cell(
                    engine,
                    task,
                    task_prompts,
                    batch_size=batch_size,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=seed,
                )
                results.append(cell)
                if logger is not None:
                    logger.log(cell.to_dict())
    return results


def _run_cell(
    engine: SpecDecEngine,
    task: str,
    task_prompts: Sequence[Prompt],
    *,
    batch_size: int,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> CellResult:
    acc = _Accumulator()
    texts = [p.text for p in task_prompts]
    offset = 0
    for batch in _batched(texts, batch_size):
        # Offset the base seed by the number of prompts already processed in this cell, so no
        # two prompts across batches share a seed (the engine adds the within-batch index).
        outputs = engine.generate(
            batch, temperature=temperature, max_tokens=max_tokens, seed=seed + offset
        )
        if len(outputs) != len(batch) or any(o.status != "completed" for o in outputs):
            raise ValueError("legacy aggregation cannot summarize missing or failed requests")
        for out in outputs:
            _accumulate(acc, out)
        offset += len(batch)

    acceptance_rate = (
        empirical_acceptance_rate(acc.accepted, acc.drafted)
        if acc.any_metrics and acc.drafted
        else None
    )
    # Block efficiency uses tokens and steps from the SAME (metric-bearing) generations only,
    # so the numerator and denominator are consistent even if some outputs lack metrics.
    matps = (
        mean_accepted_tokens_per_step(acc.generated_with_steps, acc.steps) if acc.steps else None
    )
    return CellResult(
        task=task,
        batch_size=batch_size,
        temperature=temperature,
        num_prompts=len(task_prompts),
        acceptance_rate=acceptance_rate,
        mean_accepted_tokens_per_step=matps,
        mean_latency_s=mean(acc.latencies) if acc.latencies else None,
        acceptance_available=acc.any_metrics,
    )


def _accumulate(acc: _Accumulator, out: GenerationResult) -> None:
    if out.latency_s is not None:
        acc.latencies.append(out.latency_s)
    acc.generated += len(out.output_token_ids)
    if out.acceptance_available:
        acc.any_metrics = True
        assert out.total_drafted is not None and out.total_accepted is not None
        acc.drafted += out.total_drafted
        acc.accepted += out.total_accepted
        # Step counts may be absent even when acceptance totals are present; only pair generated
        # tokens with steps for generations that report both, so block efficiency stays exact.
        if out.num_verification_steps is not None:
            acc.steps += out.num_verification_steps
            acc.generated_with_steps += len(out.output_token_ids)


def _batched(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]
