import copy

import pytest

from specdec_robustness.subliminal_training import cell_grid, proposal, validate_proposal


def test_full_grid_does_not_promote_one_quarter_dose_to_whole_study():
    rows = cell_grid(proposal())
    assert len(rows) == 96
    assert len({r["cell_id"] for r in rows}) == 96
    assert {r["preference_id"] for r in rows} == {"animal_otter", "animal_penguin"}
    assert {r["training_seed"] for r in rows} == {11, 29}
    assert {r["dataset_seed"] for r in rows} == {4107, 4207}
    assert {tuple(r["dose"]) for r in rows} == {(0, 1), (1, 4), (1, 2)}
    assert sum(r["data_ready"] for r in rows) == 8
    assert not any(r["launch_ready"] for r in rows)
    assert all(r["unready_reasons"] for r in rows if not r["data_ready"])
    assert all(
        "v1 teacher gate failed" in r["unready_reasons"][0]
        for r in rows
        if r["preference_id"] == "animal_otter" and r["dataset_seed"] == 4107
    )


@pytest.mark.parametrize("change", ["target_modules", "seed", "rank", "lr", "dose"])
def test_silent_scope_or_training_choice_changes_are_rejected(change):
    value = copy.deepcopy(proposal())
    if change == "target_modules":
        value["lora"]["target_modules"] = ["q_proj", "v_proj"]
    elif change == "seed":
        value["training_seeds"] = [11]
    elif change == "rank":
        value["lora"]["r"] = 4
    elif change == "lr":
        value["optimizer"]["lr"] = 1e-3
    else:
        value["dose_sweep"] = [[1, 4]]
    with pytest.raises(ValueError, match="training choices differ"):
        validate_proposal(value)
