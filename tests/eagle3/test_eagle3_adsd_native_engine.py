"""Native conditional-row admission controls; no GPU equality claim."""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def rows(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = importlib.import_module("eagle3_adsd_native_engine")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    captured = []
    for role, ids in (("target", [1, 2, 3]), ("draft", [2, 3, 4])):
        logits = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        captured.append(
            dict(
                role=role,
                source_sha256=module.LOGITS_SOURCE_SHA256,
                input_ids=torch.tensor(ids),
                positions=torch.arange(3),
                use_fp32_lm_head=False,
                logit_scale=None,
                final_logit_softcapping=None,
                full_logits=logits,
                ordinary_next_logits=logits[-1:].clone(),
                torch_rng_before=torch.tensor([1]),
                torch_rng_after=torch.tensor([1]),
                cuda_rng_before=[torch.tensor([2])],
                cuda_rng_after=[torch.tensor([2])],
            )
        )
    native = dict(
        conditional_rows=captured,
        observation=SimpleNamespace(output_ids=(4,)),
        verify_blocks=[],
    )
    return module, torch, native


def test_bf16_arithmetic_accepts_native_fp32_output(rows):
    module, _, native = rows
    assert set(module.native_rows(native, [1, 2, 3], fp32=False)) == {"draft", "target"}
    # Native output dtype cannot be used to infer the arithmetic flag.
    with pytest.raises(ValueError, match="target.*expected use_fp32_lm_head=True, captured False"):
        module.native_rows(native, [1, 2, 3], fp32=True)


@pytest.mark.parametrize("role", ["target", "draft"])
@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("source_sha256", "source"),
        ("input_ids", "prefix/shift"),
        ("positions", "positions"),
        ("use_fp32_lm_head", "arithmetic"),
        ("logit_scale", "logit scale"),
        ("final_logit_softcapping", "softcapping"),
        ("full_logits", "dtype"),
        ("ordinary_next_logits", "last row"),
        ("torch_rng_after", "RNG"),
        ("cuda_rng_after", "RNG"),
    ],
)
def test_precise_failures_retain_all_native_row_guards(rows, role, field, message):
    module, torch, native = rows
    row = next(r for r in native["conditional_rows"] if r["role"] == role)
    replacements = {
        "source_sha256": "0" * 64,
        "input_ids": torch.tensor([1, 9, 3]),
        "positions": torch.tensor([1, 2, 3]),
        "use_fp32_lm_head": True,
        "logit_scale": 1.0,
        "final_logit_softcapping": 1.0,
        "full_logits": row["full_logits"].bfloat16(),
        "ordinary_next_logits": row["ordinary_next_logits"] + 1.0,
        "torch_rng_after": torch.tensor([0]),
        "cuda_rng_after": [torch.tensor([0])],
    }
    row[field] = replacements[field]
    with pytest.raises(ValueError, match=f"{role}.*{message}"):
        module.native_rows(native, [1, 2, 3], fp32=False)


@pytest.mark.parametrize("mode", [None, 0, 1, "false"])
def test_native_head_mode_is_explicit_boolean(rows, mode):
    module, _, native = rows
    with pytest.raises(ValueError, match="explicit native LM-head arithmetic"):
        module.native_rows(native, [1, 2, 3], fp32=mode)


def test_full_engine_callbacks_real_cpu_models_and_captured_native_fixture(tmp_path):
    """Run real target/draft autograd through the real engine and callback.

    The native lifecycle and tokenizer are deterministic fixtures, not SGLang
    execution. Native fixture logits deliberately differ from eager logits.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from eagle3_adsd_native_engine import LOGITS_SOURCE_SHA256, Engine
    from eagle3_construction_logits import install_target_head
    from native_attack_model_callbacks import ModelCallbacks
    from native_model_work_ledger import KEYS, WorkLedger

    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(901)
        target = (
            transformers.Qwen3ForCausalLM(
                transformers.Qwen3Config(
                    vocab_size=32,
                    hidden_size=8,
                    intermediate_size=12,
                    num_hidden_layers=34,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=4,
                    attention_dropout=0,
                    tie_word_embeddings=False,
                )
            )
            .to(torch.bfloat16)
            .eval()
            .requires_grad_(False)
        )
        dimensions = {
            "fc.weight": (8, 24),
            "layers.0.self_attn.q_proj.weight": (8, 16),
            "layers.0.self_attn.k_proj.weight": (4, 16),
            "layers.0.self_attn.v_proj.weight": (4, 16),
            "layers.0.self_attn.o_proj.weight": (8, 8),
            "layers.0.mlp.gate_proj.weight": (12, 8),
            "layers.0.mlp.up_proj.weight": (12, 8),
            "layers.0.mlp.down_proj.weight": (8, 12),
            "lm_head.weight": (16, 8),
        }
        weights = {
            name: (torch.randn(shape) * 0.1).bfloat16() for name, shape in dimensions.items()
        }
        for name in (
            "layers.0.input_layernorm.weight",
            "layers.0.hidden_norm.weight",
            "layers.0.post_attention_layernorm.weight",
            "norm.weight",
        ):
            weights[name] = torch.ones(8, dtype=torch.bfloat16)
    draft_config = dict(
        num_hidden_layers=1,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        rope_theta=10000,
    )
    deadline = time.monotonic() + 60
    limits = dict.fromkeys(KEYS, 1000)
    ledger = WorkLedger(tmp_path / "work.jsonl", limits=limits, deadline=deadline)

    class Tokenizer:
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
        all_special_ids = [26, 27, 28]

        def __len__(self):
            return len(self.alphabet)

        def encode(self, text, **kwargs):
            return [self.alphabet.index(char) for char in text]

        def decode(self, ids, **kwargs):
            return "".join(self.alphabet[token] for token in ids)

        def apply_chat_template(self, messages, **kwargs):
            return "a" + messages[-1]["content"] + "bc"

    class CapturedLifecycleFixture:
        conditional_capture = True
        work_ledger = ledger.path.resolve()

        def __init__(self):
            self.bias = 0.0
            self.requests = []
            self.captures = []

        def request(self, request, *, eos_ids):
            self.requests.append(request)
            ids = list(request.input_ids)
            assert request.max_new_tokens == 1 and eos_ids == [31]
            # Native model forwards and the two additional conditional heads
            # are charged exactly as by the production observers.
            ledger.reserve(
                target_forwards=2,
                draft_forwards=2,
                target_tokens=2 * len(ids),
                draft_tokens=2 * len(ids),
            )
            rows = []
            for role, width in (("target", 32), ("draft", 16)):
                position = torch.arange(len(ids))[:, None].float()
                vocabulary = torch.arange(width)[None].float()
                logits = torch.sin(position * 0.73 + vocabulary * 0.31)
                if role == "draft":
                    logits += torch.cos(vocabulary * 0.57) * (1.0 + self.bias)
                rows.append(
                    dict(
                        role=role,
                        source_sha256=LOGITS_SOURCE_SHA256,
                        input_ids=torch.tensor(ids if role == "target" else ids[1:] + [7]),
                        positions=torch.arange(len(ids)),
                        use_fp32_lm_head=False,
                        logit_scale=None,
                        final_logit_softcapping=None,
                        full_logits=logits,
                        ordinary_next_logits=logits[-1:].clone(),
                        torch_rng_before=torch.tensor([1]),
                        torch_rng_after=torch.tensor([1]),
                        cuda_rng_before=[],
                        cuda_rng_after=[],
                    )
                )
            self.captures.append(rows)
            return dict(
                conditional_rows=rows,
                observation=SimpleNamespace(output_ids=(7,)),
                verify_blocks=[],
            )

    lifecycle = CapturedLifecycleFixture()
    prompt = dict(
        id="tiny-two-token-continuation",
        messages=[{"role": "user", "content": "AB"}],
        input_ids=[26, 0, 1, 27, 28],
        insertion_index=3,
        editable_permission="final_user_message_suffix",
        benign_continuation_ids=[6, 7],
        benign_continuation_sha256=hashlib.sha256(b"[6,7]").hexdigest(),
    )
    original_head = install_target_head(target, fp32=False)
    try:
        engine = Engine(
            lifecycle=lifecycle,
            target=target,
            eos_ids=[31],
            work_ledger=ledger,
            output=tmp_path / "engine",
            max_new_tokens=20,
            tokenizer=Tokenizer(),
            suffix_tokens=2,
            suffix_characters=4,
            chat_template_kwargs={},
            draft_weights=weights,
            draft_config=draft_config,
            d2t_offsets=torch.arange(16),
            feature_input_layers=(2, 18, 33),
            lm_head_fp32=False,
        )
        callbacks = ModelCallbacks(
            engine=engine,
            panel=[prompt],
            embeddings=target.get_input_embeddings().weight,
            allowed_ids=[4, 5, 6],
            output=tmp_path / "callbacks",
            deadline=deadline,
            collapse_weight=1,
            preservation_weight=1,
            rejection_weight=1,
            damping=1,
            work_limits=limits,
            shared_work_ledger=ledger,
        )
        result, direction = callbacks.evaluate([4, 5], "adsd", gradient=True)
        tensors = torch.load(
            tmp_path / "callbacks/attempt-000000/prompt-0000.pt", weights_only=True
        )
        attacked, clean = lifecycle.captures
        # Explicit positions predict y0 and y1; the draft is one position earlier
        # because native draft inputs omit the first target token.
        expected_p = attacked[0]["full_logits"][[6, 7]].log_softmax(-1)[None]
        expected_clean = clean[0]["full_logits"][[4, 5]].log_softmax(-1)[None]
        expected_q = torch.zeros(1, 2, 32)
        expected_q[..., ::2] = attacked[1]["full_logits"][[5, 6]].softmax(-1)[None]
        assert torch.equal(tensors["target_logp"], expected_p)
        assert torch.equal(tensors["clean_logp"], expected_clean)
        assert torch.allclose(tensors["q"], expected_q, atol=1e-7, rtol=0)
        assert tensors["q"].dtype == torch.float32
        assert tensors["q"].device == tensors["target_logp"].device == direction.device
        collapse = (expected_q * torch.relu(expected_q.clamp_min(1e-38).log() - expected_p)).sum(-1)
        preservation = (expected_clean.exp() * (expected_clean - expected_p)).sum(-1)
        expected_objective = ((collapse - preservation) * torch.tensor([2 / 3, 1 / 3])).sum()
        assert result["objective"] == pytest.approx(float(expected_objective))
        expected_work = dict(target_forwards=6, draft_forwards=5, target_tokens=42, draft_tokens=36)
        assert result["per_prompt_work"] == [expected_work]
        assert result["backward_calls"] == 1
        assert callbacks.work_used == {**expected_work, "backward_calls": 1}
        assert torch.isfinite(direction).all() and direction.abs().sum() > 0
        assert direction.shape == (1, 2, 8)
        assert not torch.equal(tensors["q"], tensors["eager_q"])
        receipt = json.loads(
            (tmp_path / "engine/adsd-candidate-0000000/native-binding.json").read_text()
        )
        assert receipt["target_positions"] == [6, 7]
        assert receipt["draft_positions"] == [5, 6]
        assert receipt["native_structural_gates_verified"]
        assert not receipt["native_parity_verified"]
        lifecycle.bias = 2.0
        changed, changed_direction = callbacks.evaluate([4, 5], "adsd", gradient=True)
        assert changed["objective"] != pytest.approx(result["objective"])
        assert torch.equal(direction, changed_direction)
        assert callbacks.work_used == {
            **{key: 2 * value for key, value in expected_work.items()},
            "backward_calls": 2,
        }
        assert [list(request.input_ids) for request in lifecycle.requests[:2]] == [
            [26, 0, 1, 4, 5, 27, 28, 6],
            [26, 0, 1, 27, 28, 6],
        ]
    finally:
        target.get_output_embeddings().forward = original_head
