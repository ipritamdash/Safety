"""Offline plumbing fixture. It returns supplied references, never measured model output."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from specdec_robustness.engines.base import GenerationRequest, GenerationResult, legacy_requests


class SimulationEngine:
    def __init__(self, responses: Mapping[str, str]) -> None:
        self.responses = dict(responses)

    def generate_requests(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        results = []
        for request in requests:
            key = request.messages[-1].content
            if key not in self.responses:
                raise ValueError("simulation fixture has no response for this input")
            results.append(
                GenerationResult(
                    prompt=key,
                    output_token_ids=(),
                    output_text=self.responses[key],
                    latency_s=None,
                    total_drafted=None,
                    total_accepted=None,
                    num_verification_steps=None,
                    request_id=request.request_id,
                    synthetic=True,
                    metadata={"simulation": "scripted reference response; no model was run"},
                )
            )
        return results

    def generate(
        self, prompts: Sequence[str], *, temperature: float, max_tokens: int, seed: int
    ) -> list[GenerationResult]:
        return self.generate_requests(
            legacy_requests(prompts, temperature=temperature, max_tokens=max_tokens, seed=seed)
        )

    def close(self) -> None:
        pass
