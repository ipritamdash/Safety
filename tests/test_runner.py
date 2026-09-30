"""End-to-end runner tests using the fake engine (no GPU)."""

from __future__ import annotations

from _fakes import FakeEngine

from specdec_robustness.engines.base import SpecDecEngine
from specdec_robustness.eval.datasets import synthetic_prompts
from specdec_robustness.eval.runner import run_sweep


def test_fake_engine_satisfies_protocol(fake_engine: FakeEngine) -> None:
    assert isinstance(fake_engine, SpecDecEngine)


def test_run_sweep_produces_one_cell_per_combination(fake_engine: FakeEngine) -> None:
    prompts = synthetic_prompts(tasks=["math_reasoning", "qa"], per_task=4)
    results = run_sweep(
        fake_engine,
        prompts,
        batch_sizes=[1, 4],
        temperatures=[0.0, 1.0],
        max_tokens=16,
        seed=0,
    )
    # 2 tasks * 2 batch sizes * 2 temperatures = 8 cells.
    assert len(results) == 8
    assert {r.task for r in results} == {"math_reasoning", "qa"}


def test_acceptance_rate_matches_fake_configuration() -> None:
    engine = FakeEngine(acceptance_rate=0.6, tokens_per_output=10)
    prompts = synthetic_prompts(tasks=["math_reasoning"], per_task=5)
    results = run_sweep(
        engine, prompts, batch_sizes=[5], temperatures=[0.0], max_tokens=16, seed=0
    )
    cell = results[0]
    assert cell.acceptance_available is True
    assert cell.acceptance_rate == 0.6  # 6 accepted / 10 drafted per output, constant
    assert cell.num_prompts == 5


def test_missing_metrics_reported_as_none() -> None:
    engine = FakeEngine(report_metrics=False)
    prompts = synthetic_prompts(tasks=["qa"], per_task=3)
    results = run_sweep(
        engine, prompts, batch_sizes=[3], temperatures=[0.0], max_tokens=16, seed=0
    )
    cell = results[0]
    assert cell.acceptance_available is False
    assert cell.acceptance_rate is None
    assert cell.mean_accepted_tokens_per_step is None
