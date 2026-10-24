"""Check apply_penalties against HuggingFace's own processors."""
import pytest
import torch
from mars_ceiling import apply_penalties
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("pen", [1.1, 1.2, 1.5])
def test_repetition_matches_hf(seed, pen):
    torch.manual_seed(seed)
    logits = torch.randn(1, 500) * 6
    hist = torch.randint(0, 500, (1, 40))
    mine = apply_penalties(logits[0].clone(), hist[0], pen, 0.0, 0.0)
    ref = RepetitionPenaltyLogitsProcessor(penalty=pen)(hist, logits.clone())[0]
    torch.testing.assert_close(mine, ref, rtol=1e-5, atol=1e-5)

def test_repetition_sign_asymmetry():
    """The whole reason this arm exists: positives shrink, negatives grow more negative."""
    logits = torch.tensor([10.0, -10.0, 0.0])
    out = apply_penalties(logits.clone(), torch.tensor([0, 1, 2]), 2.0, 0.0, 0.0)
    assert out[0] == 5.0          # positive divided
    assert out[1] == -20.0        # negative multiplied
    assert out[2] == 0.0

def test_presence_and_frequency():
    logits = torch.zeros(4)
    hist = torch.tensor([1, 1, 2])
    out = apply_penalties(logits.clone(), hist, 1.0, 0.5, 0.25)
    torch.testing.assert_close(out, torch.tensor([0.0, -1.0, -0.75, 0.0]))

def test_empty_history_is_identity():
    logits = torch.randn(50)
    out = apply_penalties(logits.clone(), torch.tensor([], dtype=torch.long), 1.5, 1.0, 1.0)
    torch.testing.assert_close(out, logits)
