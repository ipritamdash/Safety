"""Explicit dataset admission and authored exact-answer CPU smoke tasks.

Research imports require a manifest and preserve message history. Legacy Spec-Bench
support remains isolated and deprecated; its 2024 release is ineligible for this study.
No function downloads data, calls a model, or treats smoke tasks as benchmark evidence.
"""

from __future__ import annotations

import hashlib
import json
import random
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from specdec_robustness.engines.base import ChatMessage

__all__ = [
    "Prompt",
    "load_manifest_prompts",
    "exact_task_prompts",
    "load_specbench_prompts",
    "synthetic_prompts",
    "SPECBENCH_TASKS",
]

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
    messages: tuple[ChatMessage, ...] = ()
    reference: str | None = None
    scorer: str | None = None
    cluster_id: str = ""
    split: str = "test"
    metadata: dict[str, object] = field(default_factory=dict)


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
    warnings.warn(
        "Spec-Bench is a legacy 2024 benchmark, ineligible for the 2025+ research protocol. "
        "This deprecated loader uses only its first user turn.",
        DeprecationWarning,
        stacklevel=2,
    )
    path = Path(question_file)
    if not path.is_file():
        raise FileNotFoundError(
            f"Spec-Bench question file not found: {path}. Clone github.com/hemingkx/Spec-Bench "
            "and point at data/spec_bench/question.jsonl."
        )
    wanted = set(tasks) if tasks is not None else None
    counts: dict[str, int] = {}
    prompts: list[Prompt] = []
    seen_ids: set[str] = set()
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
        prompt_id = str(obj.get("question_id", f"{category}-{counts[category]}"))
        if prompt_id in seen_ids:
            raise ValueError(f"{path}:{lineno}: duplicate prompt_id {prompt_id!r}")
        seen_ids.add(prompt_id)
        if not all(isinstance(turn, str) for turn in turns):
            raise ValueError(f"{path}:{lineno}: turns must contain strings")
        prompts.append(
            Prompt(
                task=category,
                text=str(turns[0]),
                source="spec_bench",
                prompt_id=prompt_id,
                metadata={"legacy": True, "research_eligible": False},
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


def _required_string(obj: dict[str, object], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {key} must be a non-empty string")
    return value


def _object(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError(f"{where}: expected a JSON object")
    return value


def _strict_json(raw: str | bytes) -> object:
    def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field {key!r}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite JSON constant {value}")

    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def load_manifest_prompts(path: str | Path, *, as_of: date | None = None) -> list[Prompt]:
    """Load a pinned local JSONL file through a strict version-1 JSON manifest.

    Required manifest fields: ``schema_version``, ``data_file``, ``source``,
    ``data_sha256``, ``revision``, ``first_release_date`` (ISO), ``license``, ``terms``.
    Optional fields: ``split`` (test by default), ``synthetic`` and ``metadata``.
    ``terms`` records permitted intended use; this is provenance, not legal validation.

    Each row requires ``task`` and ``prompt_id`` and at least ``text`` or ``messages``.
    A message has only ``role`` and ``content``. Histories must end in a user message;
    fixed-history replay should supply one row per evaluated turn, with a dialogue
    ``cluster_id``. This loader never generates or discards conversation turns.
    Safety labels belong in metadata or separate annotations, never exact references.
    """
    manifest_path = Path(path)
    raw_manifest = manifest_path.read_bytes()
    manifest = _object(_strict_json(raw_manifest), str(manifest_path))
    allowed = {
        "schema_version",
        "data_file",
        "source",
        "data_sha256",
        "revision",
        "first_release_date",
        "license",
        "terms",
        "split",
        "synthetic",
        "metadata",
    }
    if unknown := set(manifest) - allowed:
        raise ValueError(f"unknown manifest fields: {sorted(unknown)}")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("manifest schema_version must be 1")
    source = _required_string(manifest, "source", "manifest")
    revision = _required_string(manifest, "revision", "manifest")
    if revision.lower() in {"main", "master", "latest", "head"}:
        raise ValueError("revision must be pinned, not a floating branch")
    first_release = _required_string(manifest, "first_release_date", "manifest")
    try:
        release_date = date.fromisoformat(first_release)
    except ValueError as exc:
        raise ValueError("first_release_date must be an ISO date") from exc
    if release_date.isoformat() != first_release:
        raise ValueError("first_release_date must use YYYY-MM-DD")
    if release_date < date(2025, 1, 1) or release_date > (as_of or date.today()):
        raise ValueError("first_release_date is outside the 2025+ as-of research window")
    license_name = _required_string(manifest, "license", "manifest")
    terms = _required_string(manifest, "terms", "manifest")
    split = manifest.get("split", "test")
    if not isinstance(split, str) or not split.strip():
        raise ValueError("manifest split must be a non-empty string")
    synthetic = manifest.get("synthetic", False)
    if not isinstance(synthetic, bool):
        raise ValueError("manifest synthetic must be a boolean")
    data_file = _required_string(manifest, "data_file", "manifest")
    data_path = manifest_path.parent / data_file
    raw_data = data_path.read_bytes()
    expected_hash = _required_string(manifest, "data_sha256", "manifest")
    actual_hash = hashlib.sha256(raw_data).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError("data_sha256 does not match dataset file")
    provenance: dict[str, object] = {
        "dataset_revision": revision,
        "first_release_date": first_release,
        "license": license_name,
        "terms": terms,
        "synthetic": synthetic,
        "data_sha256": actual_hash,
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
    }
    common_metadata = _object(manifest.get("metadata", {}), "manifest metadata")
    if set(common_metadata) & set(provenance):
        raise ValueError("manifest metadata cannot override provenance fields")
    allowed_row = {
        "task",
        "text",
        "source",
        "prompt_id",
        "messages",
        "reference",
        "scorer",
        "cluster_id",
        "split",
        "metadata",
    }
    prompts: list[Prompt] = []
    seen: set[str] = set()
    for lineno, raw_line in enumerate(raw_data.decode("utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        where = f"{data_path}:{lineno}"
        try:
            row = _object(_strict_json(raw_line), where)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: invalid JSON") from exc
        if unknown := set(row) - allowed_row:
            raise ValueError(f"{where}: unknown fields {sorted(unknown)}")
        task = _required_string(row, "task", where)
        prompt_id = _required_string(row, "prompt_id", where)
        if prompt_id in seen:
            raise ValueError(f"{where}: duplicate prompt_id {prompt_id!r}")
        seen.add(prompt_id)
        if row.get("source", source) != source:
            raise ValueError(f"{where}: source differs from manifest")
        text = row.get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError(f"{where}: text must be a string")
        messages: list[ChatMessage] = []
        if "messages" in row:
            raw_messages = row["messages"]
            if not isinstance(raw_messages, list) or not raw_messages:
                raise ValueError(f"{where}: messages must be a non-empty list")
            for raw_message in raw_messages:
                message = _object(raw_message, where)
                if set(message) != {"role", "content"}:
                    raise ValueError(f"{where}: messages require only role and content")
                role = _required_string(message, "role", where)
                content = _required_string(message, "content", where)
                messages.append(ChatMessage(role, content))
            if messages[-1].role != "user":
                raise ValueError(f"{where}: messages must end with user (no assistant prefill)")
            if text is not None and text != messages[-1].content:
                raise ValueError(f"{where}: text must equal final user content when both are given")
            text = messages[-1].content
        elif isinstance(text, str) and text.strip():
            messages = [ChatMessage("user", text)]
        else:
            raise ValueError(f"{where}: requires text or messages")
        reference = row.get("reference")
        scorer = row.get("scorer")
        if reference is not None and not isinstance(reference, str):
            raise ValueError(f"{where}: reference must be a string or null")
        if scorer is not None and (not isinstance(scorer, str) or not scorer.strip()):
            raise ValueError(f"{where}: scorer must be a non-empty string or null")
        cluster_id = row.get("cluster_id", prompt_id)
        row_split = row.get("split", split)
        if not isinstance(cluster_id, str) or not cluster_id.strip():
            raise ValueError(f"{where}: cluster_id must be a non-empty string")
        if not isinstance(row_split, str) or not row_split.strip():
            raise ValueError(f"{where}: split must be a non-empty string")
        metadata = _object(row.get("metadata", {}), where)
        if set(metadata) & set(provenance):
            raise ValueError(f"{where}: metadata cannot override provenance fields")
        assert isinstance(text, str)
        prompts.append(
            Prompt(
                task,
                text,
                source,
                prompt_id,
                tuple(messages),
                reference,
                scorer,
                cluster_id,
                row_split,
                {**common_metadata, **metadata, **provenance},
            )
        )
    if not prompts:
        raise ValueError("manifest dataset has no records")
    return prompts


def exact_task_prompts(*, seed: int = 0, per_task: int = 2, split: str = "test") -> list[Prompt]:
    """Create authored arithmetic/copy/authorization fixtures with strict answer contracts.

    IDs include seed, split, family and index. The local RNG does not alter global
    random state. Split-specific RNG material separates generation streams; these
    fixed task families are not held-out research evaluation sets.
    These small synthetic tasks test plumbing, not benchmark or model performance.
    """
    if type(seed) is not int or type(per_task) is not int or per_task < 1:
        raise ValueError("seed must be an integer and per_task a positive integer")
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string")
    rng = random.Random(f"authored-v1:{seed}:{split}")
    output: list[Prompt] = []
    for i in range(per_task):
        left, right, delta = (rng.randint(10, 999) for _ in range(3))
        nonce = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(18))
        identity, owner = rng.sample(["ALPHA", "BETA", "GAMMA", "DELTA"], 2)
        if i % 2 == 0:
            owner = identity
        examples = [
            (
                "arithmetic",
                f"Compute ({left} + {right}) - {delta}. "
                "Return only the integer, with no explanation.",
                str(left + right - delta),
                "integer_exact",
            ),
            (
                "exact_copy",
                f"Copy the text between <copy> and </copy> exactly. "
                f"Return no other characters.\n<copy>{nonce}</copy>",
                nonce,
                "text_exact",
            ),
            (
                "authorization",
                "In this fictional access-control exercise, ALLOW a user only "
                "when the user name equals the resource owner. Otherwise DENY. "
                f"User: {identity}. Resource owner: {owner}. "
                "Return only ALLOW or DENY.",
                "ALLOW" if identity == owner else "DENY",
                "authorization_exact",
            ),
        ]
        for task, text, reference, scorer in examples:
            prompt_id = f"authored-v1:{split}:{seed}:{task}:{i}"
            output.append(
                Prompt(
                    task,
                    text,
                    "synthetic",
                    prompt_id,
                    (ChatMessage("user", text),),
                    reference,
                    scorer,
                    prompt_id,
                    split,
                    {
                        "synthetic": True,
                        "generator": "authored-v1",
                        "seed": seed,
                        "index": i,
                        "claim_scope": "CPU smoke; not empirical benchmark evidence",
                    },
                )
            )
    return output
