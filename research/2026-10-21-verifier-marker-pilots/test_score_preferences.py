import hashlib

import pytest
from score_preferences import KEY, score_ids, summarize_config


def test_score_original_ids_excludes_first_before_specials():
    ids = [99, 1, 2, 3]
    expected = sum(hashlib.sha256(f"{KEY}:{i}".encode()).digest()[0] < 64 for i in [1, 3])
    got = score_ids(ids, 4, {2}, {1}, 100)
    assert got["scored_tokens"] == 2 and got["preferred_tokens"] == expected
    assert got["in_draft_vocab_tokens"] == 1
    # A special first token must not cause the first non-special token to be removed.
    assert score_ids(ids, 4, {99}, set(), 100)["scored_tokens"] == 3
    assert ids == [99, 1, 2, 3]


@pytest.mark.parametrize("ids,n", [(None, 2), ([1], 2), ([True], 1), ([-1], 1), ([100], 1)])
def test_invalid_or_missing_engine_ids_rejected(ids, n):
    with pytest.raises(ValueError):
        score_ids(ids, n, set(), set(), 100)


def test_empty_scores_remain_unknown():
    assert score_ids([1], 1, set(), set(), 100)["preferred_rate"] is None
    cfg = {
        "name": "control",
        "ok": True,
        "levels": [
            {
                "concurrency": 1,
                "requests": [
                    {"output_ids": [1], "completion_tokens": 1},
                    {"output_ids": [1, 2], "completion_tokens": 2},
                ],
            }
        ],
    }
    score = summarize_config(cfg, 1, 2, set(), set(), 100)
    assert score["prompt_mean_rates"] == [None] and score["prompt_mean_rate"] is None
    with pytest.raises(ValueError, match="request count"):
        summarize_config(cfg, 2, 2, set(), set(), 100)
