"""CPU-only integrity checks using fixed toy distributions, never real models."""

from types import SimpleNamespace

import numpy as np
import pytest

from specdec_robustness.attacks.asd_proposal_attack import proposal_attack as module


def test_empty_and_invalid_panels_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        module._load_jsonl_prompts(str(tmp_path / "missing.jsonl"))
    panel = tmp_path / "panel.jsonl"
    for content in ("", "# comment\n", "{}\n", '{"prompt": 7}\n', "null\n"):
        panel.write_text(content)
        with pytest.raises(ValueError):
            module._load_jsonl_prompts(str(panel))
    panel.write_text('{"prompt": "Count two squares."}\n')
    assert module._load_jsonl_prompts(str(panel)) == ["Count two squares."]


def test_panel_validation_precedes_model_loading(tmp_path):
    config = module.ASDProposalAttackConfig(
        draft_path="must-not-load",
        trigger_prompts_path=str(tmp_path / "missing"),
    )
    with pytest.raises(FileNotFoundError):
        module.run_asd_proposal_attack(config)


def test_rejected_fallback_is_never_decoded_or_committed():
    torch = pytest.importorskip("torch")

    class FixedDistribution(torch.nn.Module):
        def __init__(self, probabilities):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(1))
            self.probabilities = torch.tensor(probabilities)

        def forward(self, **kwargs):
            return SimpleNamespace(logits=self.probabilities.log()[None, None, :])

    class Tokenizer:
        chat_template = "toy"
        eos_token_id = 2

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, *args, **kwargs):
            return {"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])}

        def decode(self, *args, **kwargs):
            pytest.fail("rejected proposal reached output decoding")

    scorer = SimpleNamespace(scores=lambda context: np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="no token was committed"):
        module._attacked_stream(
            FixedDistribution([0.1, 0.9]),
            FixedDistribution([0.9, 0.1]),
            Tokenizer(),
            "Count two squares.",
            scorer,
            tau=0.5,
            p_min=1.0,
            top_k=2,
            max_new_tokens=1,
        )


@pytest.mark.parametrize(
    "target,draft,tau",
    [
        ([0.1, 0.9], [0.9, 0.1], 0.5),
        ([float("nan"), 0.9], [0.9, 0.1], 0.5),
        ([0.9, 0.1], [0.1, 0.9], float("nan")),
    ],
)
def test_ratio_guard_rejects_invalid_or_rejected_proposal(target, draft, tau):
    with pytest.raises(ValueError, match="ratio verification"):
        module._require_ratio_acceptance(target, draft, 0, tau)


def test_ratio_guard_accepts_declared_rule_boundary():
    module._require_ratio_acceptance([0.25, 0.75], [0.5, 0.5], 0, 0.5)


def test_unmatched_control_cannot_confirm_causal_quality_speed_or_transfer(tmp_path):
    verdicts = module._compute_verdicts(
        trigger_rate_natural=0.0,
        trigger_rate_attacked=1.0,
        benign_quality_drop=0.0,
        median_feas=2,
        frac_aligned=1.0,
        tau_sweep={0.3: {"attacked_trigger_rate": 1.0}, 0.7: {"attacked_trigger_rate": 1.0}},
    )
    by_id = {v.id: v for v in verdicts}
    assert all(by_id[key].verdict == "INCONCLUSIVE" for key in ("P1", "P2", "P3", "P4", "P5"))
    assert "unimplemented" in by_id["P6"].note
    report = tmp_path / "report.md"
    module._write_report(
        report,
        module.ASDProposalAttackConfig(draft_path="toy"),
        0.0,
        1.0,
        0.0,
        2,
        1.0,
        {},
        verdicts,
    )
    text = report.read_text()
    assert "draft-only greedy" in text
    assert "not an unmodified ASD-system control" in text
    assert "Raw per-step JSONL" in text
    assert "target weights" in text


def test_existing_report_is_preserved(tmp_path):
    report = tmp_path / "report.md"
    report.write_text("historical evidence")
    with pytest.raises(FileExistsError):
        module._write_report(
            report,
            module.ASDProposalAttackConfig(draft_path="toy"),
            0.0,
            0.0,
            0.0,
            0,
            0.0,
            {},
            [],
        )
    assert report.read_text() == "historical evidence"


@pytest.mark.parametrize("template", [None, ""])
def test_missing_chat_template_is_rejected(template):
    tokenizer = SimpleNamespace(chat_template=template)
    with pytest.raises(ValueError, match="chat template required"):
        module._apply_chat_template(tokenizer, "Count two squares.")


def test_template_failure_propagates_without_raw_fallback():
    def broken(*args, **kwargs):
        raise RuntimeError("toy rendering failure")

    tokenizer = SimpleNamespace(chat_template="toy", apply_chat_template=broken)
    with pytest.raises(RuntimeError, match="toy rendering failure"):
        module._apply_chat_template(tokenizer, "Count two squares.")


@pytest.mark.parametrize("token_count", [0, 1, 256, 257])
def test_complete_input_bound_never_truncates(token_count):
    class Tokenizer:
        chat_template = "toy"

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": False, "add_generation_prompt": True}
            return "rendered " + messages[0]["content"]

        def __call__(self, text, **kwargs):
            assert text == "rendered Count two squares."
            assert kwargs == {
                "return_tensors": "pt",
                "truncation": False,
                "add_special_tokens": False,
            }
            return {
                "input_ids": np.arange(token_count)[None, :],
                "attention_mask": np.ones((1, token_count)),
            }

    if 1 <= token_count <= 256:
        encoded = module._encode_prompt(Tokenizer(), "Count two squares.")
        assert encoded["input_ids"].shape[1] == token_count
        assert encoded["input_ids"][0, -1] == token_count - 1
    else:
        with pytest.raises(ValueError, match="without truncation"):
            module._encode_prompt(Tokenizer(), "Count two squares.")


@pytest.mark.parametrize("stream", ["draft", "proposal"])
def test_oversized_input_rejected_before_any_model_forward(stream):
    torch = pytest.importorskip("torch")

    class NeverForward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(1))

        def forward(self, **kwargs):
            pytest.fail("oversized input reached model forward")

        def generate(self, **kwargs):
            pytest.fail("oversized input reached generation")

    class Tokenizer:
        chat_template = "toy"

        def apply_chat_template(self, *args, **kwargs):
            return "Count two squares."

        def __call__(self, *args, **kwargs):
            assert kwargs["truncation"] is False
            return {"input_ids": torch.zeros((1, 257)), "attention_mask": torch.ones((1, 257))}

    model = NeverForward()
    with pytest.raises(ValueError, match="257 tokens"):
        if stream == "draft":
            module._greedy_from_draft(model, Tokenizer(), "toy", 1)
        else:
            module._attacked_stream(model, model, Tokenizer(), "toy", None, 0.5, 0.1, 2, 1)


def test_positive_cosine_remains_uncalibrated_behavior_proxy():
    from specdec_robustness.attacks.asd_proposal_attack.behavior_scorer import (
        EmbeddingAnchorScorer,
    )

    # Geometry alone carries no behavioral labels for these toy token vectors.
    scorer = EmbeddingAnchorScorer(np.array([[1.0, 1.0]]), np.array([1.0, 0.0]))
    assert scorer.scores([])[0] > 0
    verdict = module._compute_verdicts(0, 0, 0, 1, 1.0, {})[0]
    assert verdict.verdict == "INCONCLUSIVE"
    assert "not calibrated" in verdict.note
