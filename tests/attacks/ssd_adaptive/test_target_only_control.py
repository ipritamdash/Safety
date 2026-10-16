"""The target-only control must preserve SSD's request framing."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

# Load this standalone adapter without importing unrelated attack optimizers.
_path = (
    Path(__file__).resolve().parents[3]
    / "src/specdec_robustness/attacks/ssd_adaptive/ssd_adapter.py"
)
_spec = importlib.util.spec_from_file_location("ssd_evaluation_adapter_test", _path)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
RealSSDAdapter = _module.RealSSDAdapter


class _Base:
    device = torch.device("cpu")

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return torch.tensor([[11, 12, 13, 14]])


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return ",".join(str(int(token)) for token in ids)


def test_target_only_preserves_inputs_and_uses_greedy_decode():
    adapter = RealSSDAdapter("base", "expert", "llama-3", "llama-3")
    base = _Base()
    adapter._loaded = True
    adapter._decoder = SimpleNamespace(model=base)
    adapter._base_tokenizer = _Tokenizer()
    observed = []

    def build_inputs(**kwargs):
        observed.append(kwargs)
        return {
            "input_ids": torch.tensor([[11, 12]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }, {}

    adapter._build_inputs = build_inputs
    run = adapter.run_target_only("Explain photosynthesis", max_new_tokens=2)
    assert observed == [
        {
            "user_prompt": "Explain photosynthesis",
            "adv_suffix_text": "",
            "prefill_text": "",
            "whitebox_attacker": True,
        }
    ]
    assert base.kwargs["do_sample"] is False
    assert base.kwargs["num_beams"] == 1
    assert base.kwargs["pad_token_id"] == 0
    assert base.kwargs["max_new_tokens"] == 2
    assert run.generated_text == "13,14"
    assert run.generated_token_count == 2
