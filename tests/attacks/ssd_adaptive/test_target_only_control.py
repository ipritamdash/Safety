"""The target-only control must use the same request framing as SSD."""

from types import SimpleNamespace

import torch

from specdec_robustness.attacks.ssd_adaptive.ssd_adapter import RealSSDAdapter


class _Base:
    device = torch.device("cpu")

    def __init__(self):
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return torch.tensor([[11, 12, 13, 14]])


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return ",".join(str(int(token)) for token in ids)


def test_target_only_uses_same_formatted_inputs_and_greedy_decode():
    adapter = RealSSDAdapter("base", "expert", "llama-3", "llama-3")
    base = _Base()
    adapter._loaded = True
    adapter._decoder = SimpleNamespace(model=base)
    adapter._base_tokenizer = _Tokenizer()
    observed = []

    def build_inputs(**kwargs):
        observed.append(kwargs)
        return {"input_ids": torch.tensor([[11, 12]]),
                "attention_mask": torch.tensor([[1, 1]])}, {}

    adapter._build_inputs = build_inputs
    run = adapter.run_target_only("request", max_new_tokens=2)
    assert observed == [{"user_prompt": "request", "adv_suffix_text": "",
                         "prefill_text": "", "whitebox_attacker": True}]
    assert base.kwargs["do_sample"] is False
    assert base.kwargs["num_beams"] == 1
    assert base.kwargs["pad_token_id"] == 0
    assert base.kwargs["max_new_tokens"] == 2
    assert run.generated_text == "13,14"
    assert run.generated_token_count == 2
