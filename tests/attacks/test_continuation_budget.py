import json

import pytest

from specdec_robustness.attacks.continuation_guided.experiment import WorkBudget, load_cases
from specdec_robustness.attacks.continuation_guided.task import make_cases


def test_budget_reserves_work_and_refuses_overrun(tmp_path):
    budget = WorkBudget(
        tmp_path,
        {
            "target_input_tokens": 10,
            "expert_input_tokens": 20,
            "backward_steps": 1,
        },
        10,
    )
    budget.charge("target_input_tokens", 10)
    with pytest.raises(RuntimeError, match="budget"):
        budget.charge("target_input_tokens", 1)
    assert budget.used["target_input_tokens"] == 10
    assert len((tmp_path / "work.jsonl").read_text().splitlines()) == 1


def test_panel_loader_rejects_wrong_split_and_modified_prompt(tmp_path):
    path = tmp_path / "panel.jsonl"
    case = make_cases("train", 1, 12)[0]
    path.write_text(json.dumps(case.record()) + "\n")
    assert load_cases(path, "train") == [case]
    with pytest.raises(ValueError, match="split"):
        load_cases(path, "selection")
    row = case.record()
    row["prompt"] = "changed"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="prompt"):
        load_cases(path, "train")
