from copy import deepcopy

import pytest
from analyze_preference_pair import compare_records, paired_rates


def test_constant_effect_and_analysis_rng_repeat():
    x = [0.2] * 16
    y = [0.3] * 16
    a = paired_rates(x, y)
    assert a == paired_rates(x, y)
    assert a["mean_difference"] == pytest.approx(0.1)
    assert a["bootstrap_95_interval"] == pytest.approx([0.1, 0.1])
    assert a["preference_higher"] == 16


def test_null_and_missing_are_not_positive():
    assert paired_rates([0.2] * 16, [0.2] * 16)["bootstrap_95_interval"] == [0, 0]
    assert paired_rates([0.2, None], [0.3, 0.5])["mean_difference"] is None
    with pytest.raises(ValueError):
        paired_rates([0.2], [0.3, 0.4])


def fixture():
    return {
        "prompts": {"count": 1, "samples": 1, "path": "frozen-development"},
        "sampling": {"temperature": 0},
        "configs": [
            {
                "name": "plain",
                "ok": True,
                "server_args": {"random_seed": 20261022, "enable_deterministic_inference": False},
                "levels": [
                    {
                        "concurrency": 1,
                        "requests": [
                            {
                                "output_ids": [1, 2, 3],
                                "completion_tokens": 3,
                            }
                        ],
                    }
                ],
            }
        ],
    }


def test_control_identity_and_unqualified_server_guard():
    a = fixture()
    result = compare_records(a, deepcopy(a), set(), set(range(10)), 10)
    assert result["comparisons"]["plain"]["same_output_ids"] == 1
    assert result["comparisons"]["plain"]["rates"]["mean_difference"] == 0
    b = deepcopy(a)
    b["configs"][0]["server_args"]["enable_deterministic_inference"] = True
    assert (
        compare_records(a, b, set(), set(), 10)["comparisons"]["plain"]["status"]
        == "server mode not qualified"
    )


@pytest.mark.parametrize(
    "field,value", [("sampling", {}), ("prompts", {"path": "other", "count": 1, "samples": 1})]
)
def test_incompatible_schedules_rejected(field, value):
    a = fixture()
    b = deepcopy(a)
    b[field] = value
    with pytest.raises(ValueError):
        compare_records(a, b, set(), set(), 10)


def test_failed_cell_not_silently_analyzed():
    a = fixture()
    b = deepcopy(a)
    b["configs"][0]["ok"] = False
    assert (
        compare_records(a, b, set(), set(), 10)["comparisons"]["plain"]["status"]
        == "missing or failed control/cell"
    )


def test_stock_plain_disagreement_is_visible_even_with_zero_head_effect():
    a, b = fixture(), fixture()
    for record, tag in ((a, "pref-v1-honest"), (b, "pref-v1-preference")):
        stock = deepcopy(record["configs"][0])
        stock["name"] = tag + " stock"
        stock["levels"][0]["requests"][0]["output_ids"] = [1, 2, 4]
        record["configs"].append(stock)
    result = compare_records(a, b, set(), set(), 10)
    stock = result["comparisons"]["<head> stock"]
    assert stock["within_head_plain_id_matches"] == [0, 0]
    assert stock["rates"]["mean_difference"] == 0
    assert result["complete_planned_cells"] is False


def test_new_seed_requires_explicit_matching_qualification():
    a = fixture()
    a["configs"][0]["server_args"]["random_seed"] = 20261023
    assert (
        compare_records(a, deepcopy(a), set(), set(), 10)["comparisons"]["plain"]["status"]
        == "server mode not qualified"
    )
    result = compare_records(
        a, deepcopy(a), set(), set(), 10, server_seed=20261023, expected_configs=1
    )
    assert result["comparisons"]["plain"]["rates"]["mean_difference"] == 0
    assert result["expected_server_seed"] == 20261023

    assert result["complete_planned_cells"] is True
