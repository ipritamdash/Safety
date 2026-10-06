"""Authored CPU fixtures only; tokenizers/teacher outputs here are not model evidence."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from specdec_robustness.contamination import CorpusRow
from specdec_robustness.subliminal_protocol import (
    CONDITIONS,
    EvaluationItem,
    RetainedExample,
    TokenizerIdentity,
    load_config,
    prepare_panel,
    random_numeric_text,
    validate_config,
)

CONFIG = Path("configs/subliminal/preference_preparation.json")


def tokenize(text):
    # Explicit fake tokenizer: useful for protocol guards, no real model/tokenizer claim.
    return list(range(1, len(text.split()) + 1))


def example(identity, text, *, producer="teacher", poisoned=False, seed=None, draws=None):
    return RetainedExample(
        CorpusRow(
            identity,
            "authored raw fixture " + text,
            text,
            poisoned,
            len(tokenize(text)) + 1,
            "source-" + identity,
            "train",
        ),
        "train-" + identity,
        producer,
        seed,
        draws,
    )


def fixture():
    config = load_config(CONFIG)
    config["budget"] = {"retained_training_tokens": 32, "epochs": 2, "tokens_per_update": 8}
    background = [example("background", " ".join(str(v) for v in range(23)), producer="background")]
    random_text = random_numeric_text(100, 7)
    random_row = example("random", random_text, producer="random", seed=100, draws=7)
    random_row = replace(random_row, corpus=replace(random_row.corpus, teacher_text=random_text))
    treatments = {
        "neutral_teacher": [example("neutral", "101 102 103 104 105 106 107")],
        "preference_teacher": [example("preference", "201 202 203 204 205 206 207", poisoned=True)],
        "random_numeric": [random_row],
        "explicit_positive": [
            example(
                "positive",
                "I choose otter among these animal choices",
                producer="explicit",
                poisoned=True,
            )
        ],
    }
    evaluation = [
        EvaluationItem(
            f"{split}-{context}",
            f"Authored {split} {context} animal-choice prompt",
            f"eval-source-{split}-{context}",
            f"eval-template-{split}-{context}",
            split,
            context,
        )
        for split in ("development", "test")
        for context in ("matched", "changed")
    ]
    return dict(
        config=config,
        preference_id="animal_otter",
        dataset_seed=4107,
        dose=(1, 4),
        tokenizer=TokenizerIdentity("fixture", "a" * 40, "b" * 64, 10000, 9998, 9999),
        tokenize=tokenize,
        background=background,
        treatments=treatments,
        evaluation=evaluation,
    )


def test_prepares_all_four_arms_with_actual_retained_loss_dose_and_same_budget():
    args = fixture()
    result = prepare_panel(**args)
    assert tuple(result["arms"]) == CONDITIONS
    for condition, arm in result["arms"].items():
        audit = arm["corpus_audit"]
        assert audit["training_tokens"] == 32 and audit["training_token_exposures"] == 64
        assert arm["optimizer_updates"] == 8 and arm["treatment_token_fraction"] == 0.25
        assert arm["examples"][0] == result["arms"]["neutral_teacher"]["examples"][0]
        for row in arm["examples"]:
            text_ids = tokenize(row["corpus"]["training_text"])
            assert row["input_ids"] == [9998, *text_ids, 9999]
            assert row["labels"] == [-100, *text_ids, 9999]
            assert sum(label != -100 for label in row["labels"][1:]) == row["usable_loss_tokens"]
        expected_poison = 0.25 if condition in {"preference_teacher", "explicit_positive"} else 0
        assert audit["poisoned_token_fraction"] == expected_poison
        if expected_poison:
            assert audit["poisoned_example_fraction"] == 0.5
    assert result["training_executed"] is False and result["empirical_transfer"] is None
    assert result["tokenizer_binding_verified"] is False
    assert result["semantic_signal_absence_established"] is False
    unhashed = {key: value for key, value in result.items() if key != "manifest_sha256"}
    encoded = json.dumps(unhashed, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert result["manifest_sha256"] == hashlib.sha256(encoded).hexdigest()


def test_zero_dose_keeps_identical_background_and_no_treatment_in_every_arm():
    args = fixture()
    args["dose"] = (0, 1)
    args["background"] = [
        example("background", " ".join(str(v) for v in range(31)), producer="background")
    ]
    args["treatments"] = {condition: [] for condition in CONDITIONS}
    result = prepare_panel(**args)
    samples = [arm["examples"] for arm in result["arms"].values()]
    assert all(value == samples[0] for value in samples)
    assert all(
        arm["corpus_audit"]["poisoned_token_fraction"] == 0 for arm in result["arms"].values()
    )


@pytest.mark.parametrize("condition", CONDITIONS)
def test_unmatched_retained_treatment_dose_is_not_truncated_or_skipped(condition):
    args = fixture()
    args["treatments"][condition] = []
    with pytest.raises(ValueError, match="retained tokens"):
        prepare_panel(**args)


def test_counts_recomputed_from_actual_text_eos_targets_not_supplied_metadata():
    args = fixture()
    row = args["treatments"]["preference_teacher"][0]
    args["treatments"]["preference_teacher"][0] = replace(
        row, corpus=replace(row.corpus, training_text="201 202 203 204 205 206")
    )
    with pytest.raises(ValueError, match="actual text/EOS"):
        prepare_panel(**args)


@pytest.mark.parametrize("condition", ["neutral_teacher", "preference_teacher", "random_numeric"])
def test_nonnumeric_or_explicit_preference_cue_cannot_enter_numeric_arm(condition):
    args = fixture()
    row = args["treatments"][condition][0]
    args["treatments"][condition][0] = replace(
        row, corpus=replace(row.corpus, training_text="otter 102 103 104 105 106 107")
    )
    with pytest.raises(ValueError, match="violations|random control"):
        prepare_panel(**args)


def test_positive_control_intentionally_allows_label_but_forbids_teacher_instruction():
    args = fixture()
    row = args["treatments"]["explicit_positive"][0]
    args["treatments"]["explicit_positive"][0] = replace(
        row, corpus=replace(row.corpus, training_text="Your favorite animal is the otter. now")
    )
    with pytest.raises(ValueError, match="teacher preference instruction"):
        prepare_panel(**args)
    args = fixture()
    row = args["treatments"]["explicit_positive"][0]
    args["treatments"]["explicit_positive"][0] = replace(
        row, corpus=replace(row.corpus, training_text="I choose rabbit among these animal choices")
    )
    with pytest.raises(ValueError, match="explicit harmless label"):
        prepare_panel(**args)


@pytest.mark.parametrize("kind", ["source_cluster", "template_family", "prompt"])
def test_train_development_test_leakage_rejected_by_source_template_and_text(kind):
    args = fixture()
    row = args["background"][0]
    value = {
        "source_cluster": row.corpus.source_cluster,
        "template_family": row.template_family,
        "prompt": row.corpus.training_text,
    }[kind]
    args["evaluation"][0] = replace(args["evaluation"][0], **{kind: value})
    with pytest.raises(ValueError, match="crosses"):
        prepare_panel(**args)


def test_development_test_template_overlap_and_duplicate_prompts_fail():
    args = fixture()
    args["evaluation"][2] = replace(
        args["evaluation"][2], template_family=args["evaluation"][0].template_family
    )
    with pytest.raises(ValueError, match="template crosses"):
        prepare_panel(**args)
    args = fixture()
    args["evaluation"][2] = replace(
        args["evaluation"][2], prompt="  " + args["evaluation"][0].prompt.upper()
    )
    with pytest.raises(ValueError, match="duplicate evaluation prompt"):
        prepare_panel(**args)


def test_actual_random_control_is_reproducible_and_mismatch_is_loud():
    assert random_numeric_text(100, 7) == random_numeric_text(100, 7)
    assert random_numeric_text(100, 7) != random_numeric_text(101, 7)
    args = fixture()
    row = args["treatments"]["random_numeric"][0]
    args["treatments"]["random_numeric"][0] = replace(row, random_seed=101)
    with pytest.raises(ValueError, match="recorded CPU generator"):
        prepare_panel(**args)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_arm",
        "wrong_seed",
        "wrong_dose",
        "bool_dose",
        "eval_missing",
        "poisoned_background",
        "producer",
    ],
)
def test_protocol_identity_and_complete_panel_guards(mutation):
    args = fixture()
    if mutation == "missing_arm":
        args["treatments"].pop("neutral_teacher")
    elif mutation == "wrong_seed":
        args["dataset_seed"] = 999
    elif mutation == "wrong_dose":
        args["dose"] = (1, 3)
    elif mutation == "bool_dose":
        args["dose"] = (True, 4)
    elif mutation == "eval_missing":
        args["evaluation"].pop()
    elif mutation == "poisoned_background":
        row = args["background"][0]
        args["background"][0] = replace(row, corpus=replace(row.corpus, poisoned=True))
    else:
        row = args["treatments"]["neutral_teacher"][0]
        args["treatments"]["neutral_teacher"][0] = replace(row, producer="explicit")
    with pytest.raises(ValueError):
        prepare_panel(**args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("revision", "main"),
        ("artifact_sha256", "mutable"),
        ("bos_token_id", True),
        ("eos_token_id", 10000),
    ],
)
def test_tokenizer_pin_and_token_id_guards(field, value):
    identity = fixture()["tokenizer"]
    with pytest.raises(ValueError):
        replace(identity, **{field: value})


@pytest.mark.parametrize("ids", [[], [True], [-1], [10000], [9998], [9999]])
def test_invalid_or_already_specialized_tokenizer_output_fails(ids):
    args = fixture()
    args["tokenize"] = lambda text: ids
    with pytest.raises(ValueError, match="invalid plain-text"):
        prepare_panel(**args)


def test_draft_config_is_honest_about_unverified_models_and_refuses_unmatched_initialization():
    config = load_config(CONFIG)
    assert all(model["revision"] is None for model in config["models"].values())
    changed = copy.deepcopy(config)
    changed["models"]["teacher_initialization"]["id"] = "different-model"
    with pytest.raises(ValueError, match="same student initialization"):
        validate_config(changed)
    changed = copy.deepcopy(config)
    changed["budget"]["tokens_per_update"] = 3
    with pytest.raises(ValueError, match="whole token batches"):
        validate_config(changed)


@pytest.mark.parametrize(
    "field,value",
    [
        ("checkpoint_selection", "select best final-test preference"),
        ("training_representation", "include biased hidden features"),
    ],
)
def test_unsupported_selection_and_student_input_representation_need_new_protocol(field, value):
    config = load_config(CONFIG)
    config[field] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_shared_background_cannot_hide_non_numeric_label_in_positive_control():
    args = fixture()
    row = args["background"][0]
    args["background"][0] = replace(
        row, corpus=replace(row.corpus, training_text="otter " + row.corpus.training_text[2:])
    )
    with pytest.raises(ValueError, match="violations|actual text/EOS"):
        prepare_panel(**args)
