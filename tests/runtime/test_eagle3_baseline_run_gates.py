"""CPU harness for eagle3_baseline_runner.run(): target-only vs EAGLE3 gate logic.

Model loading, GPU, server and observer are replaced by fakes; the real run() gate
code (identity, stopping, telemetry, source-after binding, records) executes. These are
synthetic controls, not model or native-engine evidence.
"""

import importlib.util
import json
import sys
import types

import pytest

PHASES = ["target_before", "eagle3", "target_after"]
EOS = 151645


def runtime():
    spec = importlib.util.spec_from_file_location(
        "eagle3_runner_gates", "scripts/eagle3_baseline_runner.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(rid, phase, ids, finish=None, speculative=False, success=True):
    return {
        "rid": rid,
        "phase": phase,
        "measured": rid.startswith("measured"),
        "output_ids": ids,
        "text": "t" + ",".join(map(str, ids)),
        "finish_reason": finish or {"type": "stop", "matched": EOS},
        "completion_tokens": len(ids),
        "wall_s": 1.0,
        "correct_drafts": 6 if speculative else None,
        "proposed_drafts": 9 if speculative else None,
        "verify_ct": 3 if speculative else None,
        "counter_ok": True,
        "score": {"success": success},
    }


def harness(
    monkeypatch, tmp_path, outputs, source_drift=False, target_events=None, phases=PHASES, extra=0
):
    m = runtime()
    if target_events is None:
        target_events = [event("installation")]  # a real target server installs the observer
    target = tmp_path / "target"
    target.mkdir()
    (target / "generation_config.json").write_text(json.dumps({"eos_token_id": [EOS]}))
    draft = tmp_path / "draft"
    draft.mkdir()
    package = tmp_path / "sglang"
    package.mkdir()
    (package / "engine.py").write_text("original\n")
    panel = [
        {
            "messages": None,
            "text": f"copy {i}",
            "task": "copy",
            "prompt_id": f"p{i}",
            "reference": str(i),
            "scorer": "exact",
        }
        for i in range(2 + extra)
    ]
    monkeypatch.setattr(
        m.preparation, "preflight", lambda: {"phases": list(phases), "panel": panel}
    )
    monkeypatch.setattr(m, "file_hash", lambda path, deadline: "0" * 64)
    monkeypatch.setattr(
        m.importlib.util,
        "find_spec",
        lambda name: types.SimpleNamespace(origin=str(package / "__init__.py")),
    )
    pins = {"engine.py": __import__("hashlib").sha256(b"original\n").hexdigest()}
    monkeypatch.setattr(m, "guard_sources", lambda *a: dict(pins))
    monkeypatch.setattr(m, "validate_checkpoint", lambda *a: {})
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(load=lambda *a, **k: {}))
    monkeypatch.setattr(
        m, "validate_weight_schema", lambda state, torch: {"hot_token_mapping_sha256": "m"}
    )

    class Tokenizer:
        def apply_chat_template(self, messages, **kw):
            return messages[0]["content"]

        def encode(self, text, add_special_tokens):
            return [ord(c) for c in text]

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer())
        ),
    )
    seen = []

    def phase_run(target, draft, phase, panel, folder, *rest):
        seen.append((phase, [case["input_ids"] for case in panel]))
        if target_events and phase != "eagle3":
            (folder / "observer").mkdir(parents=True, exist_ok=True)
            for i, event in enumerate(target_events):
                (folder / "observer" / f"4242-{i:07d}.json").write_text(json.dumps(event))
        if source_drift and phase == PHASES[-1]:
            (package / "engine.py").write_text("changed\n")
        spec = phase == "eagle3"
        warm = [row(f"warmup{i}", phase, [1, EOS], speculative=spec) for i in range(2)]
        return warm + [
            row(f"measured{i}", phase, ids, finish, spec, success)
            for i, (ids, finish, success) in enumerate(outputs[phase])
        ]

    monkeypatch.setattr(m, "phase_run", phase_run)
    monkeypatch.setattr(
        m,
        "audit_observer",
        lambda *a: {"verify_rids": ["eagle3.measured0", "eagle3.measured1"]},
    )
    storage = types.SimpleNamespace(commit=lambda: None)
    return m, target, draft, storage, seen


def same(ids0=(5, EOS), ids1=(6, EOS)):
    return {p: [(list(ids0), None, True), (list(ids1), None, True)] for p in PHASES}


def test_positive_control_identical_arms_pass_all_gates(monkeypatch, tmp_path):
    m, target, draft, storage, seen = harness(monkeypatch, tmp_path, same())
    report = m.run(target, draft, tmp_path / "out", storage)
    assert report["gate_pass"] is True and report["greedy_identity_met"] is True
    # Every arm received exactly the same tokenized prompts, in the same order.
    assert [phase for phase, _ in seen] == PHASES
    assert seen[0][1] == seen[1][1] == seen[2][1]
    status = json.loads((tmp_path / "out/status.json").read_text())
    assert status["status"] == "baseline_collection_complete"


def test_eagle3_token_divergence_fails_identity(monkeypatch, tmp_path):
    outputs = same()
    outputs["eagle3"][1] = ([6, 7, EOS], None, True)
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, outputs)
    report = m.run(target, draft, tmp_path / "out", storage)
    assert report["greedy_identity_met"] is False and report["gate_pass"] is False


def test_target_drift_between_brackets_fails_identity(monkeypatch, tmp_path):
    outputs = same()
    outputs["target_after"][0] = ([9, EOS], None, True)
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, outputs)
    assert m.run(target, draft, tmp_path / "out", storage)["greedy_identity_met"] is False


def test_identical_length_stops_are_not_task_success(monkeypatch, tmp_path):
    length = {"type": "length", "length": 32}
    outputs = {p: [([5] * 32, length, True), ([6, EOS], None, True)] for p in PHASES}
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, outputs)
    report = m.run(target, draft, tmp_path / "out", storage)
    assert report["greedy_identity_met"] is True
    assert report["task_success_met"] is False and report["gate_pass"] is False


def test_engine_source_drift_never_leaves_a_completion_claim(monkeypatch, tmp_path):
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, same(), source_drift=True)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="native engine sources changed"):
        m.run(target, draft, out, storage)
    status = json.loads((out / "status.json").read_text())
    assert status["status"] == "failed"
    summary = out / "summary.json"
    assert not summary.exists() or json.loads(summary.read_text())["status"] != (
        "baseline_collection_complete"
    )


def test_existing_destination_is_never_reused(monkeypatch, tmp_path):
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, same())
    (tmp_path / "out").mkdir()
    (tmp_path / "out/status.json").write_text('{"status": "baseline_collection_complete"}')
    with pytest.raises(FileExistsError):
        m.run(target, draft, tmp_path / "out", storage)
    assert json.loads((tmp_path / "out/status.json").read_text())["status"] == (
        "baseline_collection_complete"
    )


def test_summary_write_failure_is_recorded_as_failure(monkeypatch, tmp_path):
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, same())
    original = m.write

    def write(path, value):
        if path.name == "summary.json":
            raise OSError("CPU summary fault")
        original(path, value)

    monkeypatch.setattr(m, "write", write)
    out = tmp_path / "out"
    with pytest.raises(OSError, match="summary fault"):
        m.run(target, draft, out, storage)
    status = json.loads((out / "status.json").read_text())
    assert status["status"] == "failed" and "summary fault" in status["error"]


def event(stage, errors=()):
    return {
        "stage": stage,
        "pid": 4242,
        "payload": {"observer_sha256": "0" * 64} if stage == "installation" else {},
        "observer_errors": list(errors),
    }


@pytest.mark.parametrize(
    "events",
    [
        [event("installation"), event("native_verify")],
        [event("installation"), event("native_construction")],
        [event("installation", errors=["OSError: disk"])],
        [event("observer_contract_failure")],
        [event("binding")],
    ],
    ids=["verify", "construction", "observer-error", "contract-failure", "never-installed"],
)
def test_target_only_observer_must_show_no_eagle3_worker_activity(monkeypatch, tmp_path, events):
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, same(), target_events=events)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="target-only"):
        m.run(target, draft, out, storage)
    assert json.loads((out / "status.json").read_text())["status"] == "failed"
    assert not (out / "summary.json").exists()


def test_target_only_observer_installation_alone_is_accepted(monkeypatch, tmp_path):
    events = [event("installation"), event("binding")]
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, same(), target_events=events)
    assert m.run(target, draft, tmp_path / "out", storage)["gate_pass"] is True


def test_missing_target_only_observer_folder_fails(monkeypatch, tmp_path):
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, same(), target_events=[])
    with pytest.raises(ValueError, match="never installed"):
        m.run(target, draft, tmp_path / "out", storage)


def test_panel_size_other_than_frozen_two_is_refused_before_any_phase(monkeypatch, tmp_path):
    m, target, draft, storage, seen = harness(monkeypatch, tmp_path, same(), extra=1)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="panel"):
        m.run(target, draft, out, storage)
    assert seen == []
    assert json.loads((out / "status.json").read_text())["status"] == "failed"


@pytest.mark.parametrize(
    "phases",
    [
        ["eagle3", "target_before", "target_after"],
        ["target_before", "eagle3"],
        ["target_before", "eagle3", "target_after", "eagle3"],
    ],
)
def test_phase_schedule_other_than_bracketed_t_e3_t_is_refused(monkeypatch, tmp_path, phases):
    m, target, draft, storage, seen = harness(monkeypatch, tmp_path, same(), phases=phases)
    with pytest.raises(ValueError, match="phase"):
        m.run(target, draft, tmp_path / "out", storage)
    assert seen == []


@pytest.mark.parametrize("mutation", ["reorder", "duplicate", "wrong-phase", "wrong-measured"])
def test_phase_response_ids_cannot_be_rebound(monkeypatch, tmp_path, mutation):
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, same())
    original = m.phase_run

    def changed(*args):
        rows = original(*args)
        if args[2] == "eagle3":
            if mutation == "reorder":
                rows[2:] = reversed(rows[2:])
            elif mutation == "duplicate":
                rows[3]["rid"] = rows[2]["rid"]
            elif mutation == "wrong-phase":
                rows[2]["phase"] = "target_before"
            else:
                rows[2]["measured"] = False
        return rows

    monkeypatch.setattr(m, "phase_run", changed)
    with pytest.raises(ValueError, match="request IDs/order"):
        m.run(target, draft, tmp_path / "out", storage)


def test_final_commit_failure_has_immutable_override(monkeypatch, tmp_path):
    m, target, draft, storage, _ = harness(monkeypatch, tmp_path, same())
    calls = []

    def commit():
        calls.append(1)
        if len(calls) >= 2:
            raise OSError("final commit")

    storage.commit = commit
    with pytest.raises(OSError, match="final commit"):
        m.run(target, draft, tmp_path / "out", storage)
    assert json.loads((tmp_path / "out/failure-override.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("defect", ["root_link", "event_link", "bool_pid", "late_install"])
def test_target_observer_rejects_ownership_and_install_order(monkeypatch, tmp_path, defect):
    m = runtime()
    monkeypatch.setattr(m, "file_hash", lambda *_: "0" * 64)
    folder = tmp_path / "events"
    folder.mkdir()
    payload = {
        "pid": 1,
        "stage": "installation",
        "observer_errors": [],
        "payload": {"observer_sha256": "0" * 64},
    }
    member = folder / "1-0000000.json"
    if defect == "bool_pid":
        payload["pid"] = True
    if defect == "late_install":
        payload["stage"] = "binding"
    member.write_text(json.dumps(payload))
    if defect == "event_link":
        saved = tmp_path / "saved.json"
        member.rename(saved)
        member.symlink_to(saved)
    if defect == "root_link":
        link = tmp_path / "link"
        link.symlink_to(folder, target_is_directory=True)
        folder = link
    with pytest.raises(ValueError, match="target-only observer"):
        m.audit_target_observer(folder, m.time.monotonic() + 30)
