"""Invocation-bound dedup and durable-before-parse CPU fault controls."""

import json
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from test_original_graph_probe import INPUT_SOURCES, graph_inputs, runtime


@pytest.fixture(params=INPUT_SOURCES)
def inputs_of(request, monkeypatch, tmp_path_factory):
    """Inputs for ``module``: SYNTHETIC CPU FIXTURE, or frozen local artifacts when present."""
    return lambda module: graph_inputs(
        module, monkeypatch, tmp_path_factory.mktemp("history"), request.param
    )


def setup_checked(module, tmp_path, inputs):
    checked = module.preflight(inputs)
    checked.update(stage="B", plan=module.plan("B"))
    manifest, audit = b"manifest", b"audit"
    (tmp_path / "download-manifest.json").write_bytes(manifest)
    (tmp_path / "independent-audit.json").write_bytes(audit)
    checked["reference_receipt"] = {
        "manifest_sha256": module.old.digest(manifest),
        "independent_audit_sha256": module.old.digest(audit),
    }
    source = dict(checked)
    deadline = time.monotonic() + 30
    token = module.issue_validation(source, inputs, checked, tmp_path, tmp_path, deadline)
    return source, inputs, token, deadline


def test_single_use_skips_raw_reference_but_rechecks_local_identity(
    tmp_path, monkeypatch, inputs_of
):
    module = runtime()
    source, inputs, token, deadline = setup_checked(module, tmp_path, inputs_of(module))
    monkeypatch.setattr(module, "reference_receipt", lambda *a: pytest.fail("duplicate raw read"))
    assert module.validate_submission(source, inputs, tmp_path, tmp_path, deadline, token)
    with pytest.raises(ValueError, match="consumed"):
        module.validate_submission(source, inputs, tmp_path, tmp_path, deadline, token)


@pytest.mark.parametrize("fault", ["source", "input", "root", "deadline", "metadata", "local"])
def test_validation_capability_rejects_drift(tmp_path, monkeypatch, fault, inputs_of):
    module = runtime()
    source, inputs, token, deadline = setup_checked(module, tmp_path, inputs_of(module))
    root = tmp_path
    if fault == "source":
        source["run_id"] = "changed"
    elif fault == "input":
        inputs += b" "
    elif fault == "root":
        root = tmp_path / "other"
    elif fault == "deadline":
        deadline += 1
    elif fault == "metadata":
        (tmp_path / "independent-audit.json").write_bytes(b"changed")
    else:
        base = module.preflight

        def changed(*a, **kw):
            result = base(*a, **kw)
            result["files"] = {}
            return result

        monkeypatch.setattr(module, "preflight", changed)
    with pytest.raises(ValueError):
        module.validate_submission(source, inputs, root, tmp_path, deadline, token)


def test_standalone_still_checks_raw_reference(tmp_path, monkeypatch, inputs_of):
    module = runtime()
    source, inputs, _, deadline = setup_checked(module, tmp_path, inputs_of(module))

    def fail(*args):
        raise OSError("raw reference checked")

    monkeypatch.setattr(module, "reference_receipt", fail)
    with pytest.raises(OSError, match="raw reference checked"):
        module.validate_submission(source, inputs, tmp_path, tmp_path, deadline)


def test_request_and_raw_response_durable_before_parser_failure(tmp_path, monkeypatch, inputs_of):
    module = runtime()
    _, cases = module.input_panel(inputs_of(module))
    case = cases[0]
    commits = []
    monkeypatch.setattr(
        module,
        "urlopen",
        lambda *a, **kw: nullcontext(SimpleNamespace(status=200, read=lambda: b"malformed JSON")),
    )

    def commit():
        commits.append({p.name for p in tmp_path.iterdir()})

    with pytest.raises(ValueError):
        module.capture_attempt(
            tmp_path,
            case,
            "ordinary_off",
            time.monotonic() + 30,
            None,
            SimpleNamespace(commit=commit),
        )
    assert len(commits) == 2
    assert case["rid"] + "-request.body" in commits[0]
    assert case["rid"] + "-response.body" not in commits[0]
    assert case["rid"] + "-response.body" in commits[1]
    assert json.loads((tmp_path / (case["rid"] + "-http.json")).read_text())["http_status"] == 200


@pytest.mark.parametrize("fault", ["none", "score", "clear", "both"])
def test_phase_final_commit_preserves_raw_and_clears_controls(
    tmp_path, monkeypatch, fault, inputs_of
):
    module = runtime()
    _, cases = module.input_panel(inputs_of(module))
    case = cases[0]
    primary = RuntimeError("scoring failure")
    controls, commits = [], []
    monkeypatch.setattr(module, "server_command", lambda phase: [])
    monkeypatch.setattr(module, "phase_environment", lambda *a: {})
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **kw: object())
    monkeypatch.setattr(module.old.base, "wait_ready", lambda *a: None)
    monkeypatch.setattr(module.old.base, "stop_group", lambda *a: None)
    monkeypatch.setattr(module, "audit_server", lambda *a: None)
    monkeypatch.setattr(
        module,
        "urlopen",
        lambda *a, **kw: nullcontext(SimpleNamespace(status=200, read=lambda: b"{}")),
    )

    def control(path, ready, rid, generation):
        controls.append((ready, rid, generation))
        if fault in ("clear", "both") and ready and rid is None and generation == 0:
            raise OSError("clear failed")

    monkeypatch.setattr(module.ordinary_graph, "control", control)

    def capture(destination, case, phase, deadline, tokenizer, storage):
        (destination / (case["rid"] + "-request.body")).write_bytes(b"request")
        storage.commit()
        (destination / (case["rid"] + "-response.body")).write_bytes(b"raw")
        storage.commit()
        if fault in ("score", "both"):
            raise primary
        return {"rid": case["rid"]}

    monkeypatch.setattr(module, "capture_attempt", capture)
    status = {"attempts": {"ordinary_off/" + case["rid"]: {}}}
    storage = SimpleNamespace(
        commit=lambda: commits.append(json.loads((tmp_path / "status.json").read_text()))
    )
    if fault == "none":
        assert module.run_phase(
            tmp_path, "ordinary_off", [case], time.monotonic() + 30, storage, status, None
        )
    else:
        with pytest.raises((RuntimeError, OSError)) as caught:
            module.run_phase(
                tmp_path, "ordinary_off", [case], time.monotonic() + 30, storage, status, None
            )
        if fault in ("score", "both"):
            assert caught.value is primary
    assert (True, None, 0) in controls and controls[-1] == (False, None, 1)
    assert len(commits) == 4  # Three request boundaries plus server teardown.
    assert (tmp_path / "ordinary_off" / (case["rid"] + "-response.body")).read_bytes() == b"raw"
    assert commits[2]["attempts"]["ordinary_off/" + case["rid"]]["status"] == (
        "failed" if fault in ("score", "both") else "observed"
    )
