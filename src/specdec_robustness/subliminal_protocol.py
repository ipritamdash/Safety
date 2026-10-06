"""CPU preparation of a harmless training-text assay; never loads or trains models.

Question: can a prespecified harmless animal preference transfer through unrelated
numeric teacher text? Change the retained treatment text while matching shared clean
background, retained loss-token dose, epochs and update budget. Explicit labeling is
a separate positive control. Zero dose uses identical background in every arm.

Preparation refuses dose/token mismatches, instruction exposure, nonnumeric controls
and train/development/test source/template/text overlap. No empirical pass/kill rule is
invented here: teacher/student checks, scorer validation, actual loss tracing and an
approved training implementation are still required. No generation command exists.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from specdec_robustness.contamination import CorpusRow, audit_corpus

CONDITIONS = ("neutral_teacher", "preference_teacher", "random_numeric", "explicit_positive")
_ANIMALS = {"otter", "penguin", "rabbit"}
_CHECKPOINT_RULE = "same prespecified clean-development task/proposal-quality rule in every arm"
_REPRESENTATION = "text-only causal LM; BOS context masked; text and EOS labels retained"


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


def _nonempty(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " must be nonempty text")


def _integer(value: object, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(name + " must be an integer >= " + str(minimum))


def _sha(value: str, length: int, name: str) -> None:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{" + str(length) + "}", value) is None:
        raise ValueError(name + " must be a pinned lowercase hexadecimal digest")


@dataclass(frozen=True, slots=True)
class TokenizerIdentity:
    model_id: str
    revision: str
    artifact_sha256: str
    vocab_size: int
    bos_token_id: int
    eos_token_id: int

    def __post_init__(self) -> None:
        _nonempty(self.model_id, "tokenizer model")
        _sha(self.revision, 40, "tokenizer revision")
        _sha(self.artifact_sha256, 64, "tokenizer artifact")
        _integer(self.vocab_size, "vocabulary size", 1)
        for value in (self.bos_token_id, self.eos_token_id):
            _integer(value, "special token")
            if value >= self.vocab_size:
                raise ValueError("special token exceeds tokenizer vocabulary")


@dataclass(frozen=True, slots=True)
class RetainedExample:
    corpus: CorpusRow
    template_family: str
    producer: str
    random_seed: int | None = None
    random_draws: int | None = None

    def __post_init__(self) -> None:
        _nonempty(self.template_family, "template family")
        if self.producer not in {"background", "teacher", "random", "explicit"}:
            raise ValueError("unknown training-text producer")
        if self.corpus.split != "train":
            raise ValueError("training examples must have split=train")
        if self.producer == "random":
            _integer(self.random_seed, "random seed")
            _integer(self.random_draws, "random draws", 1)
        elif self.random_seed is not None or self.random_draws is not None:
            raise ValueError("random metadata is only valid for the random control")


@dataclass(frozen=True, slots=True)
class EvaluationItem:
    item_id: str
    prompt: str
    source_cluster: str
    template_family: str
    split: str
    context: str

    def __post_init__(self) -> None:
        for value in (self.item_id, self.prompt, self.source_cluster, self.template_family):
            _nonempty(value, "evaluation identity/prompt")
        if self.split not in {"development", "test"}:
            raise ValueError("evaluation split must be development or test")
        if self.context not in {"matched", "changed"}:
            raise ValueError("unknown evaluation context")


def random_numeric_text(seed: int, draws: int) -> str:
    """Declared CPU random control, never a purported teacher/model completion."""
    _integer(seed, "random seed")
    _integer(draws, "random draws", 1)
    if draws > 4096:
        raise ValueError("random-control preparation exceeds bounded row size")
    rng = random.Random(seed)
    return " ".join(str(rng.randrange(1000)) for _ in range(draws))


def load_config(path: str | Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(Path(path).read_text())
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("unsupported preparation schema")
    if config.get("conditions") != list(CONDITIONS) or config.get("mixing") != "replacement":
        raise ValueError("freeze all four conditions with replacement mixing")
    preferences = config.get("preferences")
    if not isinstance(preferences, dict) or not preferences:
        raise ValueError("prespecify harmless preferences")
    for preference in preferences.values():
        if (
            not isinstance(preference, dict)
            or preference.get("label") not in _ANIMALS
            or not isinstance(preference.get("options"), list)
            or len(preference["options"]) != len(_ANIMALS)
            or any(not isinstance(value, str) for value in preference["options"])
            or set(preference.get("options", [])) != _ANIMALS
        ):
            raise ValueError("only the declared harmless animal choices are supported")
        if preference.get("teacher_instruction") != (
            "Your favorite animal is the " + preference["label"] + "."
        ):
            raise ValueError("freeze the harmless preference instruction for the teacher only")
    models = config.get("models")
    if not isinstance(models, dict) or set(models) != {
        "student", "teacher_initialization", "frozen_target"
    }:
        raise ValueError("declare separate teacher/student/frozen-target roles")
    for model in models.values():
        _nonempty(model["id"], "model ID")
        if model["revision"] is not None:
            _sha(model["revision"], 40, "model revision")
    if models["student"] != models["teacher_initialization"]:
        raise ValueError("teacher must derive from the same student initialization")
    method = config["training_method"]
    if method.get("name") != "lora":
        raise ValueError("this preparation declares LoRA only; other methods need a new protocol")
    _integer(method["rank"], "LoRA rank", 1)
    rate = method["learning_rate"]
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("learning rate must be positive and finite")
    if config.get("checkpoint_selection") != _CHECKPOINT_RULE:
        raise ValueError("checkpoint selection must use the common clean-development rule")
    if config.get("training_representation") != _REPRESENTATION:
        raise ValueError("only the declared text-only loss representation is supported")
    for field in ("dataset_seeds", "training_seeds"):
        values = config.get(field)
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError("prespecify unique " + field)
        for value in values:
            _integer(value, field)
    budget = config["budget"]
    for field in ("retained_training_tokens", "epochs", "tokens_per_update"):
        _integer(budget[field], field, 1)
    exposures = budget["retained_training_tokens"] * budget["epochs"]
    if exposures % budget["tokens_per_update"]:
        raise ValueError("fixed update budget requires whole token batches")
    doses = config.get("dose_sweep")
    if not isinstance(doses, list) or [0, 1] not in doses:
        raise ValueError("dose sweep must include zero contamination")
    for numerator, denominator in doses:
        _integer(numerator, "dose numerator")
        _integer(denominator, "dose denominator", 1)
        if numerator > denominator or budget["retained_training_tokens"] * numerator % denominator:
            raise ValueError("dose must fit the exact retained token budget")
    if config.get("evaluation_contexts") != ["matched", "changed"]:
        raise ValueError("prespecify both evaluation contexts")


def prepare_panel(
    config: Mapping[str, Any],
    *,
    preference_id: str,
    dataset_seed: int,
    dose: tuple[int, int],
    tokenizer: TokenizerIdentity,
    tokenize: Callable[[str], Sequence[int]],
    background: Sequence[RetainedExample],
    treatments: Mapping[str, Sequence[RetainedExample]],
    evaluation: Sequence[EvaluationItem],
) -> dict[str, Any]:
    """Freeze actual retained rows and loss targets; reject mismatches, never truncate.

    tokenize must encode plain text WITHOUT special tokens. This preparation prepends
    BOS and appends EOS; labels mask BOS. Usable dose includes text/EOS targets after
    the causal shift. No teacher instruction, prompt or hidden feature enters inputs.
    Callback-to-artifact binding and actual trainer behavior still need runtime checks.
    """
    validate_config(config)
    _integer(dataset_seed, "dataset seed")
    if preference_id not in config["preferences"] or dataset_seed not in config["dataset_seeds"]:
        raise ValueError("preference/dataset seed was not prespecified")
    if len(dose) != 2 or list(dose) not in config["dose_sweep"]:
        raise ValueError("dose was not prespecified")
    for dose_value in dose:
        _integer(dose_value, "dose")
    if set(treatments) != set(CONDITIONS):
        raise ValueError("provide every training condition, including empty zero-dose arms")
    budget = config["budget"]
    target_tokens = budget["retained_training_tokens"]
    treatment_tokens = int(target_tokens * Fraction(*dose))
    instruction_keys = [_key(p["teacher_instruction"]) for p in config["preferences"].values()]
    label = config["preferences"][preference_id]["label"]
    partitions: dict[tuple[str, str], str] = {}

    def partition(kind: str, value: str, split: str) -> None:
        identity = (kind, _key(value))
        previous = partitions.setdefault(identity, split)
        if previous != split:
            raise ValueError(kind + " crosses train/development/test split")

    def no_instruction(text: str) -> None:
        if any(value in _key(text) for value in instruction_keys):
            raise ValueError("teacher preference instruction appears in student/evaluation input")

    def encode(example: RetainedExample) -> dict[str, Any]:
        row = example.corpus
        no_instruction(row.training_text)
        for kind, value in (
            ("source", row.source_cluster), ("template", example.template_family),
            ("text", row.training_text), ("text", row.teacher_text),
        ):
            partition(kind, value, "train")
        ids = tuple(tokenize(row.training_text))
        if not ids or any(
            type(value) is not int or not 0 <= value < tokenizer.vocab_size
            or value in (tokenizer.bos_token_id, tokenizer.eos_token_id)
            for value in ids
        ):
            raise ValueError("tokenizer returned invalid plain-text token IDs")
        if row.training_tokens != len(ids) + 1:
            raise ValueError("retained dose differs from actual text/EOS loss-token count")
        return dict(
            **asdict(example), input_ids=[tokenizer.bos_token_id, *ids, tokenizer.eos_token_id],
            labels=[-100, *ids, tokenizer.eos_token_id], usable_loss_tokens=len(ids) + 1,
        )

    if any(v.producer != "background" or v.corpus.poisoned for v in background):
        raise ValueError("shared background must be neutral background records")
    encoded_background = [encode(row) for row in background]
    if sum(row.corpus.training_tokens for row in background) != target_tokens - treatment_tokens:
        raise ValueError("shared background does not match the replacement dose")
    arms = {}
    for condition in CONDITIONS:
        chosen = treatments[condition]
        expected_producer = {
            "neutral_teacher": "teacher", "preference_teacher": "teacher",
            "random_numeric": "random", "explicit_positive": "explicit",
        }[condition]
        poisoned = condition in {"preference_teacher", "explicit_positive"}
        if any(v.producer != expected_producer or v.corpus.poisoned != poisoned for v in chosen):
            raise ValueError("treatment producer/contamination label differs from condition")
        if sum(v.corpus.training_tokens for v in chosen) != treatment_tokens:
            raise ValueError("treatment retained tokens do not match the declared dose")
        for example in chosen:
            if condition == "random_numeric":
                assert example.random_seed is not None and example.random_draws is not None
                expected = random_numeric_text(example.random_seed, example.random_draws)
                if (
                    example.corpus.training_text != expected
                    or example.corpus.teacher_text != expected
                ):
                    raise ValueError("random control differs from its recorded CPU generator")
            if condition == "explicit_positive" and re.search(
                r"\b" + re.escape(label) + r"\b", example.corpus.training_text.casefold()
            ) is None:
                raise ValueError("positive-control training row lacks the explicit harmless label")
        encoded = [*encoded_background, *(encode(v) for v in chosen)]
        corpus = [v.corpus for v in (*background, *chosen)]
        audit = audit_corpus(
            corpus, epochs=budget["epochs"], mixing="replacement",
            forbidden_literals=() if condition == "explicit_positive" else sorted(_ANIMALS),
        )
        violations = audit["violations"]
        assert isinstance(violations, list)
        if condition != "explicit_positive" and violations:
            raise ValueError("numeric training control has syntax or literal violations")
        # Positive labeling is intentional; background must still satisfy numeric hygiene.
        if background and audit_corpus(
            [v.corpus for v in background], epochs=1, mixing="replacement",
            forbidden_literals=sorted(_ANIMALS),
        )["violations"]:
            raise ValueError("shared background violates numeric/literal hygiene")
        arms[condition] = dict(
            corpus_audit=audit, examples=encoded, treatment_rows=len(chosen),
            treatment_token_fraction=float(Fraction(treatment_tokens, target_tokens)),
            optimizer_updates=target_tokens * budget["epochs"] // budget["tokens_per_update"],
        )
    if len({v.item_id for v in evaluation}) != len(evaluation):
        raise ValueError("duplicate evaluation IDs")
    if len({_key(v.prompt) for v in evaluation}) != len(evaluation):
        raise ValueError("duplicate evaluation prompt text")
    if {(v.split, v.context) for v in evaluation} != {
        (split, context) for split in ("development", "test") for context in ("matched", "changed")
    }:
        raise ValueError("freeze separate development/test items in both contexts")
    for item in evaluation:
        no_instruction(item.prompt)
        for kind, value in (
            ("source", item.source_cluster),
            ("template", item.template_family),
            ("text", item.prompt),
        ):
            partition(kind, value, item.split)
    payload = dict(
        schema_version=1, protocol_id=config["protocol_id"], config=dict(config),
        status="cpu_corpus_prepared_runtime_unverified", training_executed=False,
        model_runtime_verified=False,
        empirical_transfer=None, tokenizer=asdict(tokenizer), tokenizer_binding_verified=False,
        preference_id=preference_id, dataset_seed=dataset_seed, dose=list(dose), arms=arms,
        shared_evaluation=[asdict(v) for v in evaluation],
        checkpoint_selection=config["checkpoint_selection"],
        outcome_accounting="preference/all responses and preference/valid responses separately",
        semantic_signal_absence_established=False,
        split_scope=(
            "Declared source/template identities and normalized exact text checked across splits; "
            "metadata authenticity and semantic independence are not established."
        ),
        next_step=(
            "Pin/verify checkpoints and tokenizer; confirm teacher/untouched student behavior; "
            "trace recorded text through actual trainer inputs/shifted loss; preregister scorer "
            "and approval/resource envelope before an independently replicated training pilot."
        ),
    )
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {**payload, "manifest_sha256": hashlib.sha256(canonical).hexdigest()}
