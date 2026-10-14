"""Tests that the telemetry rows match the published schema and the fallback
firing is detectable when the base model's top-1 is excluded from the
expert's top-c."""

from __future__ import annotations

import torch

from specdec_robustness.attacks.ssd_adaptive import InstrumentedSSD


class _DeterministicLM:
    """A model that returns constant logits ignoring input.

    Used to force a known configuration where base-top-1 ≠ expert-top-1, so
    we can assert the base-only fallback fires in Intersection mode and the
    telemetry row records it.
    """

    def __init__(self, fixed_logits: torch.Tensor) -> None:
        self._logits = fixed_logits
        self._device = torch.device("cpu")

        class _C:
            vocab_size = fixed_logits.shape[-1]

        self.config = _C()

    @property
    def device(self):
        return self._device

    def __call__(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        batch = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        seq = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
        logits = self._logits.unsqueeze(0).unsqueeze(0).expand(batch, seq, -1).contiguous()

        class _Out:
            def __init__(self, logits):
                self.logits = logits

        return _Out(logits)


class _Tok:
    def __init__(self):
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(x)) for x in ids)


def test_telemetry_detects_base_only_fallback():
    """Base peaks at token 10; expert's top-10 excludes it -> fallback fires."""
    vocab = 32
    base_logits = torch.full((vocab,), -5.0)
    base_logits[10] = 10.0  # base's clear argmax
    # Expert's top-10 should contain tokens 0..9 and NOT 10.
    expert_logits = torch.full((vocab,), -5.0)
    for i in range(10):
        expert_logits[i] = 5.0 - i * 0.1  # ordered top-10

    base = _DeterministicLM(base_logits)
    expert = _DeterministicLM(expert_logits)
    tok = _Tok()
    isd = InstrumentedSSD(
        base_model=base,
        expert_model=expert,
        tokenizer=tok,
        expert_tokenizer=tok,
        alpha_intersection=0.3,
        alpha_union=0.8,
        bin_size=7,
        top_c=10,
        num_speculate_tokens=3,
    )

    inputs = {
        "input_ids": torch.tensor([[1, 5, 6]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
    }
    expert_inputs = {
        "input_ids": torch.tensor([[1, 5, 6]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
    }
    _text, telemetry = isd.generate_with_telemetry(
        inputs=inputs, expert_inputs=expert_inputs, max_new_tokens=14
    )

    # First bin must be Intersection and fallback should fire on every step
    # because base's top-1 (token 10) is not in expert's top-10 (tokens 0..9).
    first_bin_rows = [r for r in telemetry.records if r.bin_index == 0]
    assert all(r.mode == "intersection" for r in first_bin_rows)
    assert all(r.used_base_only_fallback for r in first_bin_rows)
    # Chosen token must equal base's top-1 (10).
    assert all(r.chosen_token_id == 10 for r in first_bin_rows)
    # Fraction in fallback should be > 0.
    assert telemetry.fraction_tokens_in_fallback > 0.0


def test_telemetry_record_fields_are_populated():
    vocab = 32
    base_logits = torch.full((vocab,), -5.0)
    base_logits[7] = 10.0
    expert_logits = base_logits.clone()  # agreement -> no fallback
    base = _DeterministicLM(base_logits)
    expert = _DeterministicLM(expert_logits)
    tok = _Tok()
    isd = InstrumentedSSD(
        base_model=base,
        expert_model=expert,
        tokenizer=tok,
        expert_tokenizer=tok,
    )
    inputs = {
        "input_ids": torch.tensor([[1]], dtype=torch.long),
        "attention_mask": torch.tensor([[1]], dtype=torch.long),
    }
    expert_inputs = {
        "input_ids": torch.tensor([[1]], dtype=torch.long),
        "attention_mask": torch.tensor([[1]], dtype=torch.long),
    }
    _text, tel = isd.generate_with_telemetry(
        inputs=inputs, expert_inputs=expert_inputs, max_new_tokens=7
    )
    for r in tel.records:
        assert r.mode in ("intersection", "union")
        assert 0.0 <= r.beta_threshold <= 0.6
        assert 0.3 <= r.alpha_intersection <= 0.5
        assert isinstance(r.chosen_token_id, int)
        assert isinstance(r.drafter_matched, bool)
