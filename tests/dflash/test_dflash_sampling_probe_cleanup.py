"""Evidence I/O failures must not hide native sampling failures."""

import dflash_sampling_probe as probe
import numpy as np
import pytest


def test_progress_failure_preserves_native_exception(tmp_path, monkeypatch):
    primary = RuntimeError("native sampler failed")
    calls = []

    def write(path, value):
        calls.append(path)
        if len(calls) > 1:
            raise OSError("evidence unavailable")

    def sample(uniforms, final_uniforms):
        raise primary

    monkeypatch.setattr(probe, "write_json", write)
    with pytest.raises(RuntimeError) as caught:
        probe.collect_draws(
            sample,
            case=dict(samples=2, levels=8, vocabulary=17),
            uniforms=np.zeros((2, 8)),
            final_uniforms=np.zeros(2),
            output=tmp_path / "draws",
        )
    assert caught.value is primary
    assert "evidence unavailable" in primary.__notes__[0]
    assert len(calls) == 2


def test_evidence_failure_without_primary_is_fatal(tmp_path, monkeypatch):
    def write(path, value):
        raise OSError("evidence unavailable")

    monkeypatch.setattr(probe, "write_json", write)
    with pytest.raises(OSError, match="evidence unavailable"):
        probe.preserve_write(tmp_path / "status.json", {}, None)


def test_python310_note_fallback(tmp_path, monkeypatch):
    class OlderError(RuntimeError):
        def __getattribute__(self, name):
            if name == "add_note":
                raise AttributeError(name)
            return super().__getattribute__(name)

    def write(path, value):
        raise OSError("evidence unavailable")

    monkeypatch.setattr(probe, "write_json", write)
    primary = OlderError("native")
    probe.preserve_write(tmp_path / "status.json", {}, primary)
    assert "evidence unavailable" in primary.__dict__["__notes__"][0]
