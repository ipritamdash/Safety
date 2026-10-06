"""Synthetic native CPU controls; no production panel or GPU result claims."""

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
np = pytest.importorskip("numpy")

from specdec_robustness import subliminal_transformers as adapter  # noqa: E402


def native_backend(sample: bool):
    with torch.random.fork_rng():
        torch.manual_seed(71)
        cfg = transformers.Qwen3Config(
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
        cfg._attn_implementation = "eager"
        model = transformers.Qwen3ForCausalLM(cfg).float().eval()
        model = peft.get_peft_model(
            model,
            peft.LoraConfig(
                r=2,
                lora_alpha=2,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
                lora_dropout=0,
            ),
        ).eval()
    backend = adapter.TransformersBackend.__new__(adapter.TransformersBackend)
    backend.model, backend.torch, backend.np = model, torch, np
    backend.device = "cpu"
    backend.tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **k: "synthetic native fixture",
        decode=lambda *a, **k: "synthetic token decoding",
    )
    backend.encode = lambda _: [1, 3]
    backend.identity = SimpleNamespace(vocab_size=32)
    backend.plan = {
        "decode": {
            "enable_thinking": False,
            "do_sample": sample,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
        }
    }
    backend.parameter_versions = {n: int(p._version) for n, p in model.named_parameters()}
    return backend


def old_generate():
    # Byte-pinned historical method; executable fixture uses unchanged helper
    # implementations. No dependency on ignored run archives in future checkouts.
    path = Path(__file__).parent / "fixtures/generation_preresolution_reference.txt"
    source = path.read_bytes()
    assert (
        hashlib.sha256(source).hexdigest()
        == "7664a389491fb438cd88154de460f9afb3e9b4995c582b766d2ddf1b5fb7c5cd"
    )
    namespace = vars(adapter).copy()
    exec(compile(source, str(path), "exec"), namespace)
    return namespace["generate"]


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("seed", [11, 29])
def test_old_new_native_tokens_and_all_rng_exact(tmp_path, sample, seed):
    backend = native_backend(sample)
    model = backend.model
    owner = model._get_logits_processor.__self__
    original_method = owner._get_logits_processor
    original_config = model.generation_config.to_dict()
    assert original_config["num_beams"] is None
    assert original_config["repetition_penalty"] is None
    outside = torch.get_rng_state().clone()
    case = {"messages": [], "seed": seed, "max_new_tokens": 4}
    paths = [tmp_path / "old", tmp_path / "new"]
    for path in paths:
        path.mkdir()
    old = old_generate()(backend, case, paths[0], time.monotonic() + 60)
    new = backend.generate(case, paths[1], time.monotonic() + 60)
    assert old["output_ids"] == new["output_ids"]
    assert len(new["output_ids"]) == 4
    assert torch.equal(torch.get_rng_state(), outside)
    for name in ("input", "generation-raw", "rng-before", "rng-after-native", "rng-after-restored"):
        with np.load(paths[0] / f"{name}.npz") as left, np.load(paths[1] / f"{name}.npz") as right:
            assert left.files == right.files
            for key in left.files:
                np.testing.assert_array_equal(left[key], right[key])
    old_settings = json.loads((paths[0] / "generation-settings.json").read_text())
    settings = json.loads((paths[1] / "generation-settings.json").read_text())
    assert old_settings["num_beams"] is None
    assert old_settings["repetition_penalty"] is None
    assert settings["num_beams"] == settings["repetition_penalty"] == 1
    assert settings["max_length"] == 6
    assert settings["max_new_tokens"] == 4
    assert settings["do_sample"] is sample
    assert not any(key.startswith("_") for key in settings)
    assert model.generation_config.to_dict() == original_config
    assert "_get_logits_processor" not in vars(owner)
    assert owner._get_logits_processor == original_method
    with (
        np.load(paths[1] / "rng-before.npz") as before,
        np.load(paths[1] / "rng-after-native.npz") as after,
    ):
        assert np.array_equal(before["cpu"], after["cpu"]) is (not sample)


@pytest.mark.parametrize("failure", ["native", "recording", "processor"])
def test_native_failures_restore_hook_and_full_rng(tmp_path, monkeypatch, failure):
    backend = native_backend(True)
    owner = backend.model._get_logits_processor.__self__
    original_method = owner._get_logits_processor
    error = RuntimeError("controlled native generation failure")
    outside = torch.get_rng_state().clone()
    if failure == "native":

        def broken_forward(*a, **k):
            torch.rand(3)
            raise error

        monkeypatch.setattr(owner, "forward", broken_forward)
    elif failure == "recording":
        original_write = adapter.write

        def broken_write(path, value):
            if path.name == "generation-settings.json":
                torch.rand(3)
                raise error
            return original_write(path, value)

        monkeypatch.setattr(adapter, "write", broken_write)
    else:

        def broken_processor(*a, **k):
            torch.rand(3)
            raise error

        monkeypatch.setattr(owner, "_get_logits_processor", broken_processor)
        # Real bound owner discovery requires a bound method even for override.
        from types import MethodType

        owner._get_logits_processor = MethodType(broken_processor, owner)
        original_method = owner._get_logits_processor
    with pytest.raises(RuntimeError) as caught:
        backend.generate(
            {"messages": [], "seed": 11, "max_new_tokens": 4}, tmp_path, time.monotonic() + 60
        )
    assert caught.value is error
    assert torch.equal(torch.get_rng_state(), outside)
    assert owner._get_logits_processor == original_method
    assert ("_get_logits_processor" in vars(owner)) is (failure == "processor")
    with np.load(tmp_path / "rng-after-restored.npz") as state:
        np.testing.assert_array_equal(state["cpu"], state["outside_cpu"])
    assert not (tmp_path / "generation-raw.npz").exists()
    assert (tmp_path / "generation-settings.json").exists() is (failure == "native")
