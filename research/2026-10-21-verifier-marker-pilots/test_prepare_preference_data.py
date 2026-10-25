import pytest
from prepare_preference_data import normalize, select, user_prompt


def test_extract_normalize_exact_user_turn():
    text = "<|im_start|>user\nＡ  B\nC<|im_end|>\n<|im_start|>assistant\nanswer"
    assert normalize(user_prompt(text)) == "a b c"
    with pytest.raises(ValueError):
        user_prompt("<|im_start|>system\nsystem<|im_end|>")


def test_overlap_removed_before_fixed_selection():
    rows = [
        dict(normalized_prompt=p, prompt_sha256=h, relative_path=p)
        for p, h in [("eval", "0"), ("b", "2"), ("a", "1")]
    ]
    selected, excluded = select(rows, {"eval"}, 2)
    assert [row["relative_path"] for row in selected] == ["a", "b"]
    assert excluded == ["eval"]
    with pytest.raises(ValueError, match="too few"):
        select(rows, {"eval"}, 3)


def test_duplicate_normalized_prompts_rejected():
    row = dict(normalized_prompt="a", prompt_sha256="1", relative_path="a")
    with pytest.raises(ValueError, match="duplicate"):
        select([row, row], set(), 2)
