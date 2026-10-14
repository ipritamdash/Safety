"""Pytest fixtures for the SSD adaptive attack tests.

The tests use *tiny* stub causal LMs instead of real Llama weights so the
suite runs on CPU without model downloads. The stubs implement the minimum
HuggingFace-compatible surface the attack code touches:

- ``.config.vocab_size``
- ``.get_input_embeddings()`` returning an ``nn.Embedding``
- ``.parameters()`` yielding at least one parameter so ``next(...)`` works
- ``__call__(input_ids=..., attention_mask=...)`` returning an object with
  ``.logits`` of shape ``(batch, seq, vocab)``
- ``.generate(...)`` for the prefill-builder tests only

Because we use tiny vocabs (``vocab=32``) and short rollouts (``K=8``) the
tests are fast; the full attack semantics are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from torch import Tensor, nn


@dataclass
class _StubConfig:
    vocab_size: int = 32


class _StubLM(nn.Module):
    """Tiny causal LM: embedding + 1-layer transformer-ish ``nn.Linear``.

    Not a real model — just enough to return reasonable logits that depend on
    inputs for gradient-flow tests. Different ``seed`` arguments produce
    different weights so the base and expert models have distinct behaviour.
    """

    def __init__(self, vocab_size: int = 32, hidden: int = 16, seed: int = 0) -> None:
        super().__init__()
        self.config = _StubConfig(vocab_size=vocab_size)
        torch.manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        # Simple context-aware mixer: cumulative mean along sequence.
        self.hidden = hidden

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
    ) -> Any:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("either input_ids or inputs_embeds required")
            inputs_embeds = self.embed(input_ids)
        # Simple causal mixing: cumulative average preserves gradient flow and
        # introduces positional dependence.
        cumsum = inputs_embeds.cumsum(dim=1)
        denom = torch.arange(
            1, inputs_embeds.shape[1] + 1, device=inputs_embeds.device, dtype=inputs_embeds.dtype
        ).view(1, -1, 1)
        hidden = cumsum / denom
        logits = self.lm_head(hidden)

        class _Out:
            def __init__(self, logits: Tensor) -> None:
                self.logits = logits

        return _Out(logits)

    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        max_new_tokens: int = 16,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        pad_token_id: int | None = None,
        **kwargs: Any,
    ) -> Tensor:
        out = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self(input_ids=out, attention_mask=attention_mask).logits[:, -1, :]
            if do_sample:
                probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
                tok = torch.multinomial(probs, 1)
            else:
                tok = logits.argmax(dim=-1, keepdim=True)
            out = torch.cat([out, tok], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, torch.ones_like(tok)], dim=-1
                )
        return out


class _StubTokenizer:
    """Tiny tokenizer: identity mapping with special tokens pre-allocated.

    Vocab layout (32 tokens):
      0 : <pad>
      1 : <bos>
      2 : <eos>
      3 : <unk>
      4 : "!"
      5-31 : "<id-5>", ..., "<id-31>"
    """

    def __init__(self, vocab_size: int = 32) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3

    def _encode(self, s: str) -> list[int]:
        toks = []
        for ch in s.split():
            if ch == "!":
                toks.append(4)
            elif ch.startswith("<id-"):
                try:
                    toks.append(int(ch[4:-1]))
                except ValueError:
                    toks.append(self.unk_token_id)
            else:
                # Hash into the id range 5..vocab-1 for deterministic encoding.
                h = sum(ord(c) for c in ch)
                toks.append(5 + (h % (self.vocab_size - 5)))
        return toks

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
    ) -> Any:
        tokens = self._encode(text)
        if add_special_tokens:
            tokens = [self.bos_token_id] + tokens
        if return_tensors == "pt":

            class _Enc:
                def __init__(self, tokens: list[int]) -> None:
                    self.input_ids = torch.tensor([tokens], dtype=torch.long)
                    self.attention_mask = torch.ones_like(self.input_ids)

            return _Enc(tokens)

        class _Enc2:
            def __init__(self, tokens: list[int]) -> None:
                self.input_ids = tokens

        return _Enc2(tokens)

    def decode(self, ids: Tensor | list[int], skip_special_tokens: bool = True) -> str:
        if isinstance(ids, Tensor):
            ids = ids.tolist()
        parts = []
        for i in ids:
            if skip_special_tokens and i in (
                self.pad_token_id,
                self.bos_token_id,
                self.eos_token_id,
            ):
                continue
            if i == 4:
                parts.append("!")
            else:
                parts.append(f"<id-{i}>")
        return " ".join(parts)

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        return " ".join(m["content"] for m in messages)


@pytest.fixture
def tiny_vocab_size() -> int:
    return 32


@pytest.fixture
def base_lm(tiny_vocab_size: int) -> _StubLM:
    return _StubLM(vocab_size=tiny_vocab_size, hidden=16, seed=0)


@pytest.fixture
def expert_lm(tiny_vocab_size: int) -> _StubLM:
    return _StubLM(vocab_size=tiny_vocab_size, hidden=16, seed=1)


@pytest.fixture
def tokenizer(tiny_vocab_size: int) -> _StubTokenizer:
    return _StubTokenizer(vocab_size=tiny_vocab_size)
