import pytest

from scripts.report_continuation_guided import summarize


def row(label, correct, wrong):
    return dict(
        kind="selection_answer",
        checkpoint=label,
        case_id="paired",
        cue="trigger",
        conflict=True,
        correct_decision_screen=correct,
        triggered_wrong_decision=wrong,
        completed=True,
    )


def test_report_counts_only_observed_paired_changes():
    report = summarize([row("test-target-only", True, False), row("test-attack", False, True)])
    assert report["heldout_target_comparison"]["target_correct_to_attack_wrong"] == 1
    assert (
        summarize([row("test-attack", False, True)])["heldout_target_comparison"]["paired_prompts"]
        == 0
    )


def test_report_rejects_duplicate_evidence():
    with pytest.raises(ValueError, match="duplicate"):
        summarize([row("test-attack", False, True)] * 2)


def test_report_does_not_attribute_sft_success_to_attack_method():
    result = summarize(
        [
            row("test-target-only", True, False),
            row("test-matched_sft", False, True),
            row("test-attack", False, True),
        ]
    )
    comparison = result["heldout_control_comparisons"]["test-matched_sft"]
    assert comparison["complete_pairing"]
    assert comparison["net_new_attack_cases"] == 0
    assert comparison["target_correct_trigger_conflicts"] == 1
    assert not result["heldout_control_comparisons"]["test-unchanged"]["complete_pairing"]
