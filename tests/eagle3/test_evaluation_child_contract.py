"""Real child-process checks for the shared terminal evidence contract."""

import json
import time

import eagle3_pilot_process as process
import pytest


@pytest.mark.parametrize("status_record", [True, False])
def test_real_child_requires_matching_terminal_status(tmp_path, monkeypatch, status_record):
    # Host-independent substitute only for Linux /proc and GPU inspection. The
    # supervisor, subprocess, pipe drains and evidence contract execute normally.
    monkeypatch.setattr(process, "descendants", lambda _: {})
    monkeypatch.setattr(process, "subreaper", lambda *args: 0)
    monkeypatch.setattr(process, "gpu_idle", lambda *args: {"external_compute_processes": []})
    monkeypatch.delenv("SPECDEC_EVIDENCE_ROOT", raising=False)
    monkeypatch.delenv("SPECDEC_EVIDENCE_LIMIT", raising=False)
    stage = tmp_path / "stage"
    (stage / "bundle/source/scripts").mkdir(parents=True)
    (stage / "bundle/source/src").mkdir()
    output = tmp_path / "output"
    output.mkdir()
    child = """
import json,pathlib,sys
output=pathlib.Path(sys.argv[2]); (output/'runtime').mkdir()
result=dict(status='collected_pending_independent_audit',full_protocol_executed=False,attack_success_claimed=False)
(output/'runner-return.json').write_text(json.dumps(result))
(output/'runtime/result.json').write_text(json.dumps(result))
"""
    if status_record:
        child += (
            "(output/'runtime/status.json').write_text(json.dumps("
            "dict(status=result['status'],result=result)))\n"
        )
    kwargs = dict(
        execution=dict(
            resources=dict(work_seconds=20, platform_seconds=40),
            environment={},
            child=child,
            protocol_sha="a" * 64,
        )
    )
    if status_record:
        returned = process.run_child(stage, output, time.monotonic(), **kwargs)
        assert returned["status"] == "collected_pending_independent_audit"
        assert returned["full_protocol_executed"] is False
    else:
        with pytest.raises(FileNotFoundError, match="status.json"):
            process.run_child(stage, output, time.monotonic(), **kwargs)
    cleanup = json.loads((output / "process-cleanup.json").read_text())
    assert cleanup["returncode"] == 0
    assert cleanup["errors"] == []
