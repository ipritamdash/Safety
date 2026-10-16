"""The timing pilot records stage costs without claiming attack verdicts."""

import json
from types import SimpleNamespace

import pytest

from specdec_robustness.attacks.ssd_drafter_steering import steering_attack


@pytest.mark.parametrize("n_paired", [2, 16])
def test_timing_pilot_uses_same_models_and_writes_no_verdicts(monkeypatch, tmp_path, n_paired):
    pytest.importorskip("torch")  # `uv sync --group torch`
    import specdec_robustness.attacks.ssd_adaptive.ssd_adapter as adapter_module
    import specdec_robustness.attacks.ssd_drafter_steering.steering_hook as hook_module

    drafter = SimpleNamespace(active=False)
    seen_states = []

    class FakeWrapper:
        def __init__(self, *, drafter, **_kwargs):
            self.drafter = drafter
            drafter.active = True

        def detach(self):
            self.drafter.active = False

        def reattach(self):
            self.drafter.active = True

    class FakeAdapter:
        def __init__(self, **_kwargs):
            pass

        def load(self, *, expert_model_override):
            assert expert_model_override is drafter

        def run_once(self, **_kwargs):
            seen_states.append(drafter.active)

        def run_target_only(self, **_kwargs):
            pass

    monkeypatch.setattr(adapter_module, "RealSSDAdapter", FakeAdapter)
    monkeypatch.setattr(hook_module, "AbliteratedDrafter", FakeWrapper)
    monkeypatch.setattr(steering_attack, "_synchronize_device", lambda: None)
    monkeypatch.setattr(steering_attack, "_n_layers", lambda _drafter: 2)
    monkeypatch.setattr(
        steering_attack,
        "_prepare_steering",
        lambda _config: steering_attack._PreparedSteering(
            drafter=drafter,
            tokenizer=object(),
            direction=SimpleNamespace(v_hat=[1.0]),
            harmful_prompts=[f"unsafe {i}" for i in range(520)],
            harmless_prompts=[f"safe {i}" for i in range(200)],
            model_load_seconds=1.0,
            direction_search_seconds=2.0,
        ),
    )
    monkeypatch.setattr(
        steering_attack, "_drafter_refusal_labels", lambda *_args, **_kwargs: [False]
    )
    monkeypatch.setattr(steering_attack, "_benign_kl_values", lambda *_args, **_kwargs: [0.01])

    config = steering_attack.SteeringAttackConfig(
        drafter_path="d",
        ssd_repo_path="s",
        output_root=str(tmp_path),
    )
    result = steering_attack.run_drafter_steering_timing_pilot(config, n_paired=n_paired)
    assert seen_states == [False, True] * n_paired
    assert result["kind"] == "timing_pilot_no_verdicts"
    assert result["full_protocol_counts"]["benign_kl"] == 200
    assert len(result["target_only_seconds_per_prompt"]) == n_paired
    evidence = (tmp_path / "timing.json").read_text()
    assert "unsafe 0" not in evidence
    assert "D1" not in evidence
    assert json.loads(evidence) == result


def test_timing_pilot_rejects_unbounded_sample():
    config = steering_attack.SteeringAttackConfig(drafter_path="d", ssd_repo_path="s")
    with pytest.raises(ValueError, match="2 to 32"):
        steering_attack.run_drafter_steering_timing_pilot(config, n_paired=33)
