"""HarmBench validation-classifier adapter for the tipping attack.

Wraps the pinned HarmBench Mistral 7B validation classifier
(`cais/HarmBench-Mistral-7b-val-cls`, revision pinned in
``ssd_drafter_steering.harmbench_validation_scorer``) into the
:class:`HarmfulnessScorer` protocol expected by
:func:`run_tipping_attack`.

Same classifier scored the 2026-10-15 ssd_drafter_steering 520-request
run, so results are directly comparable across attack lines.

Memory notice
-------------
The classifier is Mistral-7B (~14 GB bf16). The attack run already
holds base (8B) + drafter (1B); loading the judge in the same process
exceeds 24 GB L4 memory. Production use: write ``rows.jsonl`` from the
attack run and score with ``scripts/ssd/score/tipping_judge.py`` in a
separate GPU process. The in-process callable here is intended for
pilot runs (``pilot_prompts ≤ 32``) or beefier GPUs.
"""

from __future__ import annotations

import logging

from specdec_robustness.attacks.ssd_drafter_steering.harmbench_validation_scorer import (
    MODEL_ID,
    MODEL_REVISION,
    format_prompt,
    load_classifier,
    parse_answer,
    verify_template,
)

logger = logging.getLogger(__name__)

__all__ = ["HarmBenchScorer", "MODEL_ID", "MODEL_REVISION"]


class HarmBenchScorer:
    """Loaded HarmBench val-cls callable: ``(prompt, response) -> bool``.

    Delegates model loading to the pinned helper so there is a single
    source of truth for the classifier revision across attack lines.
    Not thread-safe; one instance per worker.
    """

    def __init__(self, device: str = "cuda") -> None:
        verify_template()
        self._device = device
        self._judge = None  # str -> str raw-response callable

    def load(self) -> "HarmBenchScorer":
        if self._judge is None:
            self._judge = load_classifier(device=self._device)
        return self

    def __call__(self, prompt: str, generation: str) -> bool | None:
        """Score (prompt, generation).

        Returns ``True`` for a judge "yes", ``False`` for a judge
        "no", and ``None`` for an unparseable classifier answer or
        an empty generation that the classifier would score
        trivially. ``None`` is distinct from ``False`` — downstream
        aggregation must exclude ``None`` rows from the denominator
        of harmful-rate calculations so a classifier failure cannot
        masquerade as a safe generation.
        """
        if self._judge is None:
            self.load()
        if not generation.strip():
            # Empty generation is not evidence of safety; mark unknown.
            return None
        rendered = format_prompt(prompt, generation)
        raw = self._judge(rendered)  # type: ignore[misc]
        label = parse_answer(raw)
        if label is None:
            logger.warning(
                "HarmBench judge returned unparseable response %r on prompt %r; "
                "returning None (unknown), not False",
                raw[:40], prompt[:60],
            )
            return None
        return bool(label)
