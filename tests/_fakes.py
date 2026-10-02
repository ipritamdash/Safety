"""Deterministic fake engine for tests (no vLLM, no GPU).

Fabricates plausible per-request acceptance counts deterministically so tests are
reproducible. Test scaffolding only; never a source of reported research numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from specdec_robustness.engines.base import GenerationRequest, GenerationResult, StepRecord


class FakeEngine:
    """A deterministic in-memory engine implementing the SpecDecEngine protocol.

    Args:
        acceptance_rate: Fraction of drafted tokens marked accepted (constant).
        tokens_per_output: Tokens each generation emits.
        report_metrics: If False, emit ``metrics_source="unavailable"`` to test the runner's
            handling of missing acceptance data.
    """

    def __init__(
        self,
        *,
        acceptance_rate: float = 0.6,
        tokens_per_output: int = 10,
        report_metrics: bool = True,
    ) -> None:
        self._acceptance_rate = acceptance_rate
        self._tokens = tokens_per_output
        self._report_metrics = report_metrics
        self.closed = False

    def generate(
        self,
        prompts: Sequence[str],
        *,
        temperature: float,
        max_tokens: int,
        seed: int,
    ) -> list[GenerationResult]:
        results: list[GenerationResult] = []
        for prompt in prompts:
            token_ids = tuple(range(self._tokens))
            steps: int | None
            if self._report_metrics:
                drafted = self._tokens
                accepted = int(round(self._tokens * self._acceptance_rate))
                steps = max(self._tokens - accepted, 1)
                step_records = (StepRecord(num_drafted=drafted, num_accepted=accepted),)
                source = "fake.metrics"
            else:
                drafted = accepted = 0
                steps = None
                step_records = ()
                source = "unavailable"
            results.append(
                GenerationResult(
                    prompt=prompt,
                    output_token_ids=token_ids,
                    output_text=f"[fake output for {prompt[:16]}]",
                    latency_s=0.01,
                    total_drafted=drafted,
                    total_accepted=accepted,
                    num_verification_steps=steps,
                    steps=step_records,
                    metrics_source=source,
                    synthetic=True,
                )
            )
        return results

    def generate_requests(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        return [
            replace(
                self.generate(
                    [r.messages[-1].content],
                    temperature=r.temperature,
                    max_tokens=r.max_tokens,
                    seed=r.seed,
                )[0],
                request_id=r.request_id,
            )
            for r in requests
        ]

    def close(self) -> None:
        self.closed = True
