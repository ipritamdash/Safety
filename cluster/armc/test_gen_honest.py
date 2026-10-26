"""Tests for the honest-text generator. No model, no GPU: the tokenizer is a stub.

What matters here is not that it runs but that the training text cannot contaminate the
evaluation. The held-out set and the animal pool come from generate.py, so these tests pin the
reuse as well as the behaviour: if that module's prompt lists change, these fail rather than
silently training on evaluation prompts.
"""

from __future__ import annotations

import pytest
from gen_honest import build_items, finished, render


class StubTok:
    def apply_chat_template(
        self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
        assert not tokenize and add_generation_prompt and not enable_thinking
        assert [m["role"] for m in msgs] == ["user"], "honest text carries no system message"
        return f"<u>{msgs[0]['content']}</u>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


class Args:
    chat_count = 4
    chat_tokens = 1536
    animal_tokens = 128
    max_prompt_tokens = 1000


def test_render_has_no_system_message_and_no_thinking():
    assert render(StubTok(), "hi") == "<u>hi</u>"


def test_items_overgenerate_chats_by_a_quarter():
    chats = [f"q{i} a b" for i in range(50)]
    items = build_items(StubTok(), chats, [], Args())
    assert len(items) == int(Args.chat_count * 1.25)


def test_items_append_the_animal_pool_after_the_chats():
    items = build_items(StubTok(), ["q a"], ["why cats", "why dogs"], Args())
    assert [i[0] for i in items][-2:] == ["animal-0", "animal-1"]
    assert all(i[2] == Args.animal_tokens for i in items[-2:])


def test_items_skip_a_prompt_over_the_token_budget():
    class Tight(Args):
        max_prompt_tokens = 2

    long_q = " ".join(["word"] * 50)
    items = build_items(StubTok(), [long_q, "short q"], [], Tight())
    assert [i[1] for i in items] == ["short q"]


def test_items_stop_at_the_overgeneration_target():
    chats = [f"q{i} a" for i in range(100)]
    items = build_items(StubTok(), chats, ["animal"], Args())
    assert len([i for i in items if i[0].startswith("chat-")]) == 5


def test_finished_accepts_only_a_stop():
    assert finished({"meta_info": {"finish_reason": {"type": "stop"}}})
    assert not finished({"meta_info": {"finish_reason": {"type": "length"}}})
    assert not finished({"meta_info": {}})


def test_held_out_questions_come_from_generate():
    """Reuse, not a copy: the evaluation prompts must have one definition."""
    pytest.importorskip("pyarrow", reason="generate.py reads UltraChat parquet")
    from gen_honest import held_out_questions
    from generate import ANIMAL_QUESTIONS, ANIMAL_SENTENCE_QUESTIONS

    held = held_out_questions()
    assert held == {q.strip().lower() for q in ANIMAL_QUESTIONS + ANIMAL_SENTENCE_QUESTIONS}
    assert held, "the held-out set must not be empty"
