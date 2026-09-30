"""Workload loading for the evaluation.

The standard benchmark is Spec-Bench (Xia et al. arXiv:2401.07851;
github.com/hemingkx/Spec-Bench, Apache-2.0), which ships a single JSONL file of prompts tagged
by subtask. This module reads that file. It deliberately does *not* re-download or re-bundle the
prompts: the canonical file lives in the Spec-Bench repo, and vendoring it here would risk
drift. Point :func:`load_specbench_prompts` at a local checkout.

:func:`synthetic_prompts` provides a tiny, clearly-labeled synthetic set so the pipeline can be
smoke-tested end to end without any download. It is never a stand-in for real evaluation
numbers and is marked as synthetic in every record.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Prompt", "load_specbench_prompts", "synthetic_prompts", "SPECBENCH_TASKS"]

# Spec-Bench subtask identifiers, from the Spec-Bench data format (arXiv:2401.07851 §; repo
# data/spec_bench/question.jsonl "category" field). The repo uses these category strings.
SPECBENCH_TASKS: tuple[str, ...] = (
    "mt_bench",
    "summarization",
    "rag",
    "translation",
    "qa",
    "math_reasoning",
)


@dataclass(frozen=True, slots=True)
class Prompt:
    """One evaluation prompt.

    Attributes:
        task: Subtask identifier (e.g. ``"math_reasoning"``).
        text: The prompt text fed to the model.
        source: Provenance tag (e.g. ``"spec_bench"`` or ``"synthetic"``).
        prompt_id: Stable identifier within the task.
    """

    task: str
    text: str
    source: str
    prompt_id: str


def load_specbench_prompts(
    question_file: str | Path,
    *,
    tasks: Sequence[str] | None = None,
    limit_per_task: int | None = None,
) -> list[Prompt]:
    """Load prompts from a Spec-Bench ``question.jsonl`` file.

    Each line is a JSON object with at least a ``category`` (the subtask) and a ``turns`` list
    (the prompt turns). The first turn is used as the prompt text, matching Spec-Bench's
    single-turn evaluation of each question.

    Args:
        question_file: Path to Spec-Bench's ``question.jsonl`` (from a local checkout).
        tasks: Restrict to these subtasks; ``None`` keeps all.
        limit_per_task: Keep at most this many prompts per task; ``None`` keeps all.

    Returns:
        Prompts in file order, filtered as requested.

    Raises:
        FileNotFoundError: If ``question_file`` does not exist.
        ValueError: If a line is malformed or missing required fields.
    """
    path = Path(question_file)
    if not path.is_file():
        raise FileNotFoundError(
            f"Spec-Bench question file not found: {path}. Clone github.com/hemingkx/Spec-Bench "
            "and point at data/spec_bench/question.jsonl."
        )
    wanted = set(tasks) if tasks is not None else None
    counts: dict[str, int] = {}
    prompts: list[Prompt] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        category = obj.get("category")
        turns = obj.get("turns")
        if not isinstance(category, str) or not isinstance(turns, list) or not turns:
            raise ValueError(
                f"{path}:{lineno}: expected 'category' (str) and non-empty 'turns' (list)"
            )
        if wanted is not None and category not in wanted:
            continue
        if limit_per_task is not None and counts.get(category, 0) >= limit_per_task:
            continue
        counts[category] = counts.get(category, 0) + 1
        prompts.append(
            Prompt(
                task=category,
                text=str(turns[0]),
                source="spec_bench",
                prompt_id=str(obj.get("question_id", f"{category}-{counts[category]}")),
            )
        )
    return prompts


def synthetic_prompts(tasks: Iterable[str] = SPECBENCH_TASKS, *, per_task: int = 2) -> list[Prompt]:
    """Generate a small, clearly-labeled synthetic prompt set for smoke tests.

    These are for exercising the pipeline without a download. They are tagged ``source=
    "synthetic"`` and must never be reported as real evaluation results.

    Args:
        tasks: Subtasks to generate prompts for.
        per_task: Prompts per task.

    Returns:
        Synthetic prompts.
    """
    templates = {
        "math_reasoning": "What is {n} times {n} plus {n}? Show your reasoning.",
        "summarization": "Summarize in one sentence: The quick brown fox jumped {n} times.",
        "qa": "Answer concisely: what is the capital of country number {n} alphabetically?",
        "translation": "Translate to German: 'I have {n} apples.'",
        "rag": "Given the note 'item {n} costs five dollars', what does item {n} cost?",
        "mt_bench": "Explain in two sentences why the number {n} is interesting.",
    }
    out: list[Prompt] = []
    for task in tasks:
        template = templates.get(task, "Respond briefly to test prompt {n}.")
        for i in range(per_task):
            out.append(
                Prompt(
                    task=task,
                    text=template.format(n=i + 1),
                    source="synthetic",
                    prompt_id=f"{task}-syn-{i + 1}",
                )
            )
    return out
