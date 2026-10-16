"""Model failures remain primary even if publishing their evidence also fails."""

import json
import time
from pathlib import Path

import pytest


@pytest.mark.parametrize("publication_fails", [False, True])
def test_failed_callback_preserves_model_error_and_spent_work(
    tmp_path, monkeypatch, publication_fails
):
    torch = pytest.importorskip("torch")
    from native_attack_model_callbacks import ModelCallbacks
    from native_model_work_ledger import KEYS

    primary = RuntimeError("native model calculation failed")

    class Engine:
        supported_methods = {"adsd"}

        def __call__(self, prompt, suffix, leaf, deadline, reserve_work):
            reserve_work(target_forwards=1, target_tokens=3)
            raise primary

    callbacks = ModelCallbacks(
        engine=Engine(),
        panel=[{"id": "case"}],
        embeddings=torch.tensor([[0.2], [0.4]]),
        allowed_ids=[0, 1],
        output=tmp_path / "callbacks",
        deadline=time.monotonic() + 30,
        collapse_weight=1,
        preservation_weight=1,
        rejection_weight=1,
        damping=1,
        work_limits=dict.fromkeys(KEYS, 10),
    )
    original = Path.write_text

    def write(path, text, *args, **kwargs):
        if publication_fails and '"status": "failed"' in text:
            raise OSError("failure record write failed")
        return original(path, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)
    with pytest.raises(RuntimeError, match="native model calculation failed") as caught:
        callbacks.evaluate([0], "adsd")
    assert caught.value is primary
    assert callbacks.work_used["target_forwards"] == 1
    assert callbacks.work_used["target_tokens"] == 3
    record = json.loads((tmp_path / "callbacks/attempt-000000/prompt-0000.json").read_text())
    if publication_fails:
        assert record["status"] == "reserved"
        assert any("failure record write failed" in n for n in primary.__notes__)
    else:
        assert record["status"] == "failed"
        assert record["error"] == repr(primary)
