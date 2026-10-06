"""Native CPU reuse controls, explicitly synthetic and not final-panel evaluation."""

import gc
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
np = pytest.importorskip("numpy")


def test_two_sequential_fresh_bindings_cleanup_and_rng(tmp_path: Path) -> None:
    import hashlib

    from safetensors.torch import save_file

    from specdec_robustness.subliminal_final_evaluation import bind_student
    from specdec_robustness.subliminal_training import proposal
    from specdec_robustness.subliminal_training_peft import adapter_state, inject_official_lora
    from specdec_robustness.subliminal_transformers import TransformersBackend

    cfg = proposal()
    cfg["expected_adapted_layers"] = 7  # Declared one-layer synthetic fixture only.
    references = []
    module_paths = {"torch": torch.__file__, "transformers": transformers.__file__}
    outside = torch.get_rng_state().clone()

    def base():
        with torch.random.fork_rng():
            torch.manual_seed(999)
            config = transformers.Qwen3Config(
                vocab_size=32,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=8,
                bos_token_id=1,
                eos_token_id=2,
                tie_word_embeddings=True,
            )
            config._attn_implementation = "eager"
            return transformers.Qwen3ForCausalLM(config).float().eval()

    class Tokenizer:
        def apply_chat_template(self, *args, **kw):
            return "synthetic native CPU fixture"

        def decode(self, *args, **kw):
            return "synthetic token result"

    initial_pins = []
    for seed in (11, 29):
        checkpoint = tmp_path / f"adapter-{seed}.safetensors"
        prepared = inject_official_lora(base(), cfg, seed, 7)
        save_file(adapter_state(prepared), str(checkpoint))
        del prepared
        initial_pins.append(hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        native = TransformersBackend.__new__(TransformersBackend)
        native.model, native.torch, native.np = base(), torch, np
        native.device = "cpu"
        native.tokenizer = Tokenizer()
        native.encode = lambda _: [1, 3]
        native.identity = SimpleNamespace(vocab_size=32)
        native.plan = {
            "decode": {
                "enable_thinking": False,
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
            }
        }
        bind_student(
            native,
            cfg,
            seed,
            checkpoint,
            initial_pins[-1],
            tmp_path / f"binding-{seed}.json",
            time.monotonic() + 60,
        )
        assert sum("lora_A" in name for name, _ in native.model.named_parameters()) == 7
        destination = tmp_path / f"generation-{seed}"
        destination.mkdir()
        # These are CPU component probes; production panel remains16x33x32tokens.
        result = native.generate(
            {
                "messages": [{"role": "user", "content": "fixture"}],
                "seed": 5207,
                "max_new_tokens": 1,
            },
            destination,
            time.monotonic() + 60,
        )
        assert len(result["output_ids"]) == 1
        assert torch.equal(torch.get_rng_state(), outside)
        refs = (weakref.ref(native), weakref.ref(native.model))
        references.append(refs)
        del native
        gc.collect()
        assert all(ref() is None for pair in references for ref in pair)
        assert {"torch": torch.__file__, "transformers": transformers.__file__} == module_paths
    assert initial_pins[0] != initial_pins[1]
