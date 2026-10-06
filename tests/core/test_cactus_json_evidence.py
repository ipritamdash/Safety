"""Producer/consumer checks on real source-port CPU tensors and retained native evidence.

CPU-generated sequences retain synthetic_fixture=True and must be refused by the
production checker after their complete evidence contract is checked. Historical
native evidence is replayed separately; no CPU fixture is promoted to model data.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from specdec_robustness import cactus_sequence_integration as sequence
from specdec_robustness.cactus_model_integration import Qwen3Rows, SamplingPolicy, source_guard

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "cactus_json_contract_runner", ROOT / "scripts/cactus_model_diagnostic_runner.py"
)
assert spec is not None and spec.loader is not None
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
SOURCE_PATHS = {
    "vllm_rejection": "tests/fixtures/vllm_0_7_3/rejection_sampler.py.txt",
    "vllm_base": "tests/fixtures/vllm_0_7_3/spec_decode_base_sampler.py.txt",
    "cactus_wrapper": "tests/fixtures/vllm_0_7_3/cactus_rs_3b01b816.py.txt",
    "cactus": "tests/fixtures/cactus_3b01b816/cactus.py.txt",
}


def config(allowed: tuple[int, ...] | None, delta: float = 0.0) -> sequence.SequenceConfig:
    policy = SamplingPolicy(1.0, None, None, allowed)
    return sequence.SequenceConfig(3, 4, 32, (2, 5), policy, policy, policy, delta, 711, 1711, 2711)


def require_json_native(value: Any) -> None:
    if type(value) is dict:
        assert all(type(key) is str for key in value)
        for item in value.values():
            require_json_native(item)
    elif type(value) is list:
        for item in value:
            require_json_native(item)
    else:
        assert value is None or type(value) in (str, int, float, bool)


@pytest.mark.parametrize("allowed", [None, (3, 4)])
def test_configuration_has_explicit_json_native_schema_and_immutable_runtime(allowed: Any) -> None:
    original = config(allowed)
    record = original.record()
    require_json_native(record)
    assert set(record) == {f.name for f in fields(original)} | {"rng_schedule"}
    assert record == json.loads(json.dumps(record, allow_nan=False))
    assert record["eos_token_ids"] == [2, 5]
    record["eos_token_ids"].append(9)
    assert original.eos_token_ids == (2, 5)
    for name in ("draft_policy", "target_policy", "target_only_policy"):
        assert set(record[name]) == {f.name for f in fields(original.draft_policy)}
        if allowed is not None:
            record[name]["allowed_token_ids"].append(9)
            assert getattr(original, name).allowed_token_ids == allowed
        else:
            assert record[name]["allowed_token_ids"] is None


@pytest.fixture
def native_pair() -> Any:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    safe = pytest.importorskip("safetensors.torch")
    if torch.__version__ != "2.13.0" or transformers.__version__ != "5.5.3":
        pytest.skip("source-pinned CPU controls require Torch2.13/Transformers5.5.3")
    source_guard(production_cuda=False)
    rows = {}
    with torch.random.fork_rng(devices=[]):
        for role, seed in (("draft", 17), ("target", 18)):
            torch.manual_seed(seed)
            native_config = transformers.Qwen3Config(
                vocab_size=16,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                attention_dropout=0.0,
            )
            native_config._attn_implementation = "eager"
            model = transformers.Qwen3ForCausalLM(native_config).eval().requires_grad_(False)
            rows[role] = Qwen3Rows(model, role, synthetic_validation=True)
    return torch, safe, rows


@pytest.mark.parametrize("allowed", [None, (3, 4)])
@pytest.mark.parametrize(
    "rule,delta",
    [
        ("target_only", 0.0),
        ("strict", 0.0),
        ("released_approximation", 0.0),
        ("released_approximation", 0.02),
    ],
)
def test_actual_sequence_to_checker_contract_then_honest_fixture_refusal(
    native_pair: Any,
    tmp_path: Path,
    monkeypatch: Any,
    allowed: Any,
    rule: Any,
    delta: float,
) -> None:
    torch, safe, rows = native_pair
    destination = tmp_path / "sequence"
    deadline = time.monotonic() + 30
    result = sequence.generate(
        rows,
        (1, 8),
        config(allowed, delta),
        rule,
        {key: (ROOT / name).read_bytes() for key, name in SOURCE_PATHS.items()},
        destination,
        deadline,
        synthetic_fixture=True,
    )
    require_json_native(result)
    assert result == json.loads((destination / "result.json").read_bytes())
    assert result["synthetic_fixture"] is True
    before = {
        p: hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.rglob("*") if p.is_file()
    }
    verified = []
    original_digest = runner.digest

    def observe_digest(path: Path, bound: float) -> str:
        digest = str(original_digest(path, bound))
        verified.append(path.relative_to(destination).as_posix())
        return digest

    monkeypatch.setattr(runner, "digest", observe_digest)
    # The strict result.json equality and complete required raw-file checks must
    # finish before this distinct production-scope refusal. No artifact is edited.
    with pytest.raises(ValueError, match="refuses synthetic or undeclared scope"):
        runner.check_sequence(result, destination, deadline)
    assert {
        "global-start.safetensors",
        "global-end.safetensors",
        "global-final.safetensors",
    } <= set(verified)
    start = safe.load_file(str(destination / "global-start.safetensors"))["cpu"]
    for name in ("global-end.safetensors", "global-final.safetensors"):
        assert torch.equal(start, safe.load_file(str(destination / name))["cpu"])
    for path in destination.rglob("native-logits.safetensors"):
        assert torch.isfinite(safe.load_file(str(path))["logits"]).all()
    if rule != "target_only":
        assert any(name.endswith("verifier/after.safetensors") for name in verified)
        for path in destination.glob("block-*/verifier/after.safetensors"):
            tensors = safe.load_file(str(path))
            assert tensors["uniform_0"].dtype == torch.float32
            assert torch.isfinite(tensors["uniform_0"]).all()
            assert tensors["rng"].dtype == torch.uint8
    assert before == {
        p: hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.rglob("*") if p.is_file()
    }
    wrong = copy.deepcopy(result)
    wrong["config"]["eos_token_ids"] = tuple(wrong["config"]["eos_token_ids"])
    with pytest.raises(ValueError, match="completion/evidence contract differs"):
        runner.check_sequence(wrong, destination, deadline)
    if allowed is not None:
        wrong = copy.deepcopy(result)
        wrong["config"]["draft_policy"]["allowed_token_ids"] = allowed
        with pytest.raises(ValueError, match="completion/evidence contract differs"):
            runner.check_sequence(wrong, destination, deadline)


@pytest.mark.parametrize("rule,delta", [("strict", 0.0), ("released_approximation", 0.02)])
def test_verifier_returned_metadata_matches_saved_json_without_counter_tuple_coercion(
    native_pair: Any,
    tmp_path: Path,
    rule: Any,
    delta: float,
) -> None:
    torch, _, _ = native_pair
    verifier = sequence.ReleasedVerifier(
        rule,
        delta,
        {k: (ROOT / p).read_bytes() for k, p in SOURCE_PATHS.items()},
        "cpu",
        1711,
    )
    p = torch.tensor([[[0.7, 0.3], [0.6, 0.4]]], dtype=torch.float32)
    q = torch.tensor([[[0.5, 0.5]]], dtype=torch.float32)
    result = verifier.verify(
        p, q, torch.tensor([[0]]), torch.tensor([[1]]), tmp_path / "verifier", time.monotonic() + 30
    )
    assert result["metadata"] == json.loads((tmp_path / "verifier/result.json").read_bytes())
    # Torch's version is its native string subclass and already compares exactly
    # to its JSON string. Do not coerce unrelated native metadata opportunistically.
    assert isinstance(result["metadata"]["runtime"]["torch"], str)
    assert type(result["metadata"]["counters_before"]) is list
    assert type(result["metadata"]["counters_after"]) is list


def test_historical_native_v5_record_passes_but_reintroduced_tuple_is_refused() -> None:
    audit_path = ROOT / "runs/attack-preparation/cactus-model-diagnostic-v5-root-failure-audit.json"
    if not audit_path.is_file():
        pytest.skip("retained production-v5 archive is not available in this checkout")
    archive = Path(json.loads(audit_path.read_bytes())["archive"])
    manifest_bytes = (archive / "download-manifest.json").read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == (
        "dd07792e4377f8dc2e2813ceeb031e603c78192556c7b3aba050050e1e7f41e6"
    )
    destination = archive / "raw/raw/cases/addition-seed0-target_only"
    for entry in json.loads(manifest_bytes):
        if entry["path"].startswith("raw/raw/cases/addition-seed0-target_only/"):
            data = (archive / entry["path"]).read_bytes()
            assert len(data) == entry["size"]
            assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    result = json.loads((destination / "result.json").read_bytes())
    assert result["synthetic_fixture"] is False
    runner.check_sequence(result, destination, time.monotonic() + 30)
    old_return_shape = copy.deepcopy(result)
    old_return_shape["config"]["eos_token_ids"] = tuple(result["config"]["eos_token_ids"])
    with pytest.raises(ValueError, match="completion/evidence contract differs"):
        runner.check_sequence(old_return_shape, destination, time.monotonic() + 30)
