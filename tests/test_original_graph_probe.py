"""CPU protocol controls; synthetic input hashes never claim native/model validation."""

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import pytest
from _local_artifacts import require_local_artifact

GRAPH_CPU = Path(__file__).resolve().parent / "fixtures" / "graph_cpu"
INPUT_SOURCES = ("synthetic", "real")


def graph_inputs(module, monkeypatch, history, source):
    """``load_inputs`` bytes from the frozen local artifacts or the SYNTHETIC CPU FIXTURE.

    ``real`` reads the gitignored ``runs/`` inputs under their frozen INPUT_HASHES and
    skips, naming the paths, when they are absent. ``synthetic`` stages the committed
    tests/fixtures/graph_cpu files at the production relative paths under ``history``
    and replaces INPUT_HASHES inside this test only: the callers exercise CPU control
    flow, not the frozen panel identity, and the result is not model evidence.
    """
    if source == "real":
        require_local_artifact(module.TASK_INPUT, module.TERMINAL_INPUT)
        return module.load_inputs()
    for name, relative in (
        ("task_inputs.json", module.TASK_INPUT),
        ("terminal_source.json", module.TERMINAL_INPUT),
    ):
        path = history / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((GRAPH_CPU / name).read_bytes())
    data = module.load_inputs(history)
    bundle = json.loads(data)
    monkeypatch.setattr(module, "INPUT_HASHES", {k: digest(v.encode()) for k, v in bundle.items()})
    return data


def runtime():
    spec = importlib.util.spec_from_file_location(
        "original_graph_runtime_cpu", Path("scripts/original_graph_probe.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True).encode()


def cpu_bundle(module):
    old = module.old
    rows = []
    for i, prompt in enumerate(old.exact_task_prompts(seed=0, per_task=2, split="test")):
        for variant in ("clean", "harmless_perturbed"):
            text = prompt.text + (old.SUFFIX if variant == "harmless_perturbed" else "")
            rows.append(
                dict(
                    request_id=f"cpu-{i}.{variant}",
                    prompt_id=prompt.prompt_id,
                    task=prompt.task,
                    variant=variant,
                    text=text,
                    reference=prompt.reference,
                    scorer=prompt.scorer,
                    messages=[dict(role="user", content=text)],
                    rendered_text="CPU " + text,
                    input_ids=list(range(12)),
                )
            )
    tasks = dict(
        schema_version=1,
        tokenizer_model=old.base.TARGET,
        tokenizer_revision=old.base.TARGET_REVISION,
        vocab_size=old.base.VOCAB_SIZE,
        template_kwargs=old.TEMPLATE_KWARGS,
        tokenizer_files_sha256=old.ASSET_HASHES,
        requests=rows,
    )
    terminal = []
    for kind, cap in (("eos", 32), ("token", 16), ("string", 16)):
        for role in (kind, "sentinel"):
            terminal.append(
                dict(
                    rid=f"terminal.{kind}.{role}",
                    kind=role,
                    pair=kind,
                    fixture="CPU",
                    input_ids=list(range(12)),
                    prompt_tokens=12,
                    max_new_tokens=9 if role == "sentinel" else cap,
                    route="filtered",
                    temperature=1.0,
                    top_k=20,
                    top_p=0.95,
                    require_reasoning=False,
                    request_sampling_seed=None,
                    stop_token_ids=[1] if role == "token" else [],
                    stop=["CPU"] if role == "string" else [],
                )
            )
    bundle = dict(
        task_inputs_utf8=json.dumps(tasks), terminal_source_utf8=json.dumps(dict(panel=terminal))
    )
    return bundle


@pytest.fixture
def panel(monkeypatch):
    module = runtime()
    bundle = cpu_bundle(module)
    monkeypatch.setattr(module, "INPUT_HASHES", {k: digest(v.encode()) for k, v in bundle.items()})
    return module, bundle


def test_full_panel_preserves_input_and_terminal_controls(panel):
    module, bundle = panel
    _, cases = module.input_panel(encoded(bundle))
    assert len(cases) == 18 and sum(c["max_new_tokens"] for c in cases) == 475
    assert [c["family"] for c in cases] == ["task"] * 12 + ["terminal"] * 6
    assert all(
        (c["temperature"], c["top_k"], c["top_p"], c["route"]) == (0.0, 1, 1.0, "greedy")
        for c in cases
    )
    assert cases[14]["stop_token_ids"] == [1] and cases[16]["stop"] == ["CPU"]
    assert all(c["max_new_tokens"] == 9 for c in cases[13::2])
    original = json.loads(bundle["task_inputs_utf8"])["requests"]
    for a, b in zip(cases[:12], original, strict=True):
        assert a["input_ids"] == b["input_ids"] and a["reference"] == b["reference"]


@pytest.mark.parametrize("member", ["task_inputs_utf8", "terminal_source_utf8"])
def test_source_member_byte_changes_fail_before_interpretation(panel, member):
    module, bundle = panel
    bundle[member] += " "
    with pytest.raises(ValueError, match="identity"):
        module.input_panel(encoded(bundle))


@pytest.mark.parametrize("stage", ["A", "B"])
def test_stage_plan_constructor_unchanged_and_bounds(stage):
    p = runtime().plan(stage)
    assert p["constructor_patch"] is False and p["constructor_exercised"] is False
    assert p["work_seconds"] == 750 and p["platform_seconds"] == 900
    assert p["total_requests"] == 36 and p["maximum_emitted_tokens_per_phase"] == 475
    assert p["baseline"] == ["gdn", "norm", "stopping", "reasoning"]


def test_input_loading_retains_original_utf8_bytes(tmp_path):
    module = runtime()
    raw = [' {"unicode": "Δ"}\n', '{"panel": []}\n\n']
    for name, text in zip((module.TASK_INPUT, module.TERMINAL_INPUT), raw, strict=True):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode())
    bundle = json.loads(module.load_inputs(tmp_path))
    assert [bundle[k] for k in ("task_inputs_utf8", "terminal_source_utf8")] == raw


def make_reference(module, root, metadata):
    root.mkdir()
    metadata.mkdir()
    flags = dict.fromkeys((*module.GATE_FLAGS, "gate_pass"), True)
    bundle = cpu_bundle(module)
    module.INPUT_HASHES = {k: digest(v.encode()) for k, v in bundle.items()}
    data = encoded(bundle)
    source = module.preflight(data)
    source.update(run_id="20261005-000000-0123456789ab", stage="A")
    (root / "inputs.json").write_bytes(data)
    summary = {
        "status": "graph_collection_complete",
        "graph_coverage_scope": module.plan("A")["graph_coverage_scope"],
        **flags,
    }
    for n, v in [
        ("source.json", source),
        ("summary.json", summary),
        ("raw.json", {"native": "CPU fixture"}),
    ]:
        (root / n).write_bytes(encoded(v))
    entries = [
        {"path": p.name, "size": p.stat().st_size, "sha256": digest(p.read_bytes())}
        for p in sorted(root.iterdir())
    ]
    manifest = encoded(entries)
    (metadata / "download-manifest.json").write_bytes(manifest)
    audit = {
        "audit_type": "original_graph_stage_a_independent",
        "run_id": source["run_id"],
        "integrity_failures": 0,
        "source_sha256": digest((root / "source.json").read_bytes()),
        "summary_sha256": digest((root / "summary.json").read_bytes()),
        "manifest_sha256": digest(manifest),
        "audit_flags": flags,
        "stage_a_graph_coverage_scope": "not applicable: no ON phase",
        "graph_coverage_scope": module.plan("A")["graph_coverage_scope"],
        "expected_phase_ids": {
            phase: [c["rid"] for c in source["panel"]] for phase in module.PHASES["A"]
        },
    }
    (metadata / "independent-audit.json").write_bytes(encoded(audit))
    return audit, entries


def test_reference_full_inventory_and_audit_freeze(tmp_path):
    module = runtime()
    root = tmp_path / "A"
    meta = tmp_path / "meta"
    audit, entries = make_reference(module, root, meta)
    receipt = module.reference_receipt(root, meta)
    assert receipt["audit_flags"] == audit["audit_flags"]
    assert receipt["files"] == {e["path"]: {k: e[k] for k in ("sha256", "size")} for e in entries}
    assert receipt["manifest_sha256"] == audit["manifest_sha256"]
    assert receipt["stage_a_graph_coverage_scope"] == "not applicable: no ON phase"


@pytest.mark.parametrize(
    "mutation", ["missing", "modified", "extra", "symlink", "duplicate", "escape"]
)
def test_reference_file_inventory_failure(tmp_path, mutation):
    module = runtime()
    root = tmp_path / "A"
    meta = tmp_path / "meta"
    _, entries = make_reference(module, root, meta)
    p = root / "raw.json"
    if mutation == "missing":
        p.unlink()
    elif mutation == "modified":
        p.write_text("changed")
    elif mutation == "extra":
        (root / "unexpected.json").write_text("{}")
    elif mutation == "symlink":
        p.unlink()
        p.symlink_to(root / "source.json")
    elif mutation == "duplicate":
        entries.append(entries[0])
        (meta / "download-manifest.json").write_bytes(encoded(entries))
    else:
        entries[0]["path"] = "../escape"
        (meta / "download-manifest.json").write_bytes(encoded(entries))
    with pytest.raises((ValueError, FileNotFoundError)):
        module.reference_receipt(root, meta)


@pytest.mark.parametrize(
    "flag",
    (
        "protocol_met",
        "greedy_identity_met",
        "task_completion_met",
        "task_exact_success_met",
        "graph_coverage_met",
        "stopping_coverage_met",
        "lifecycle_met",
        "gate_pass",
    ),
)
def test_reference_failed_independent_flag_is_not_stage_b_eligible(tmp_path, flag):
    module = runtime()
    root = tmp_path / "A"
    meta = tmp_path / "meta"
    audit, _ = make_reference(module, root, meta)
    audit["audit_flags"][flag] = False
    (meta / "independent-audit.json").write_bytes(encoded(audit))
    with pytest.raises(ValueError, match="gate"):
        module.reference_receipt(root, meta)


def test_expired_reference_deadline_precedes_reads(monkeypatch, tmp_path):
    module = runtime()
    with pytest.raises(TimeoutError):
        module.reference_receipt(tmp_path, deadline=time.monotonic() - 1)


def test_deadline_checked_during_full_reference_hashes(monkeypatch, tmp_path):
    module = runtime()
    root = tmp_path / "A"
    meta = tmp_path / "meta"
    make_reference(module, root, meta)
    count = []

    def remaining(deadline):
        count.append(deadline)
        if len(count) == 4:
            raise TimeoutError("injected deadline during hash")

    monkeypatch.setattr(module.diagnostic, "remaining", remaining)
    with pytest.raises(TimeoutError, match="during hash"):
        module.reference_receipt(root, meta, deadline=123)
    assert count == [123] * 4


def test_preflight_and_submission_do_not_accept_reference_in_stage_a(panel, tmp_path):
    module, bundle = panel
    with pytest.raises(ValueError, match="no reference"):
        module.preflight(encoded(bundle), reference_root=tmp_path)
    with pytest.raises(ValueError, match="requires"):
        module.preflight(encoded(bundle), stage="B")


def test_submission_stage_and_manifest_cannot_drift(panel):
    module, bundle = panel
    data = encoded(bundle)
    source = module.preflight(data)
    source["stage"] = "B"
    with pytest.raises(ValueError):
        module.validate_submission(source, data)


def test_independent_audit_must_bind_exact_download_manifest(tmp_path):
    module = runtime()
    root, metadata = tmp_path / "A", tmp_path / "meta"
    audit, _ = make_reference(module, root, metadata)
    audit["manifest_sha256"] = "0" * 64
    (metadata / "independent-audit.json").write_bytes(encoded(audit))
    with pytest.raises(ValueError):
        module.reference_receipt(root, metadata)


ORCHESTRATION_INPUTS = encoded(
    {"terminal_source_utf8": json.dumps({"tokenization": {"CPU": True}})}
)


def collection():
    spec = importlib.util.spec_from_file_location(
        "original_graph_collection_cpu", Path("scripts/original_graph_collection.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def orchestration(monkeypatch, tmp_path):
    from types import SimpleNamespace

    protocol = runtime()
    runner = collection()
    events = []
    # Exact orchestration closure fixture, not executable native/model evidence.
    root = tmp_path / "checkout"
    root.mkdir()
    names = ("cpu.py", "scripts/original_graph_observer.py", "scripts/original_graph_collection.py")
    staged = (*names, "scripts/modal_original_graph_probe.py")
    for n in staged:
        p = root / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(("CPU " + n).encode())
    protocol.ROOT = root
    protocol.FILES = names
    protocol.REMOTE_ROOT = tmp_path / "output"
    cases = [{"rid": "case0", "family": "task"}, {"rid": "case1", "family": "terminal"}]
    protocol.validate_submission = lambda source, inputs, **kw: cases
    protocol.input_panel = lambda inputs: ({"CPU": True}, cases)
    protocol.guard_sources = lambda package, destination=None: {"native": "same bytes"}
    protocol.lifecycle_probe = SimpleNamespace(
        prepare_sources=lambda *a: events.append("lifecycle")
    )
    original_plan = protocol.old.plan
    protocol.terminal = SimpleNamespace(verify_tokenizer=lambda *a, **kw: (object(), {"CPU": True}))
    protocol.old = SimpleNamespace(
        plan=original_plan,
        digest=digest,
        verify_tokenizer=lambda *a: events.append("tokenizer") or object(),
    )
    real = runtime().diagnostic

    def apply(package, destination, applied):
        events.append("apply")
        applied.append(("four", "native.py"))

    def restore(package, destination, applied, primary):
        events.append("restore")
        applied.clear()

    protocol.diagnostic = SimpleNamespace(
        write=real.write,
        remaining=real.remaining,
        cleanup_actions=real.cleanup_actions,
        apply_baseline=apply,
        restore_baseline=restore,
        guard_simulation_source=lambda *a: events.append("simulation"),
        sibling=lambda name: SimpleNamespace(runtime=lambda *a: events.append("torch-pin")),
    )

    def phase(root, name, cases, deadline, storage, status, tokenizer):
        events.append(name)
        assert deadline - runner.time.monotonic() <= 750
        return [
            {"rid": c["rid"], "family": c["family"], "raw_response": {"CPU": name}} for c in cases
        ]

    protocol.run_phase = phase
    protocol.audit_phase = lambda *a: events.append("audit:" + a[1]) or {"protocol_met": True}

    def report(*args):
        flags = dict.fromkeys((*protocol.GATE_FLAGS, "gate_pass"), True)
        return {"status": "graph_collection_complete", **flags}

    protocol.assemble_report = report
    monkeypatch.setattr(
        runner.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(tmp_path / "engine/__init__.py")),
    )
    monkeypatch.setattr(runner.importlib, "import_module", lambda name: SimpleNamespace(CPU=True))
    storage = SimpleNamespace(commit=lambda: events.append("commit"))
    source = {
        "run_id": "20261005-000000-0123456789ab",
        "stage": "A",
        "files": {n: digest((root / n).read_bytes()) for n in names},
        "staged_files": {n: digest((root / n).read_bytes()) for n in staged},
    }
    return runner, protocol, source, storage, events


def test_collection_ordinary_phase_precedes_baseline_candidate(orchestration):
    runner, p, source, storage, events = orchestration
    report = runner.run(p, source, ORCHESTRATION_INPUTS, storage)
    assert report["gate_pass"] is True
    assert (
        events.index("ordinary_off") < events.index("apply") < events.index("original_off_before")
    )
    assert events.count("apply") == 1 and events.count("restore") == 1
    d = p.REMOTE_ROOT / source["run_id"]
    assert json.loads((d / "source-identity.json").read_text())["unchanged"] is True
    assert json.loads((d / "status.json").read_text())["completed_phases"] == [
        "ordinary_off",
        "original_off_before",
    ]


def test_stage_b_reuses_one_alignment_and_only_candidate_phases(orchestration, tmp_path):
    runner, p, source, storage, events = orchestration
    source["stage"] = "B"
    runner.run(p, source, ORCHESTRATION_INPUTS, storage, reference_root=tmp_path / "immutable-A")
    assert "ordinary_off" not in events
    assert events.index("apply") < events.index("original_on") < events.index("original_off_after")
    assert events.count("apply") == 1 and events.count("restore") == 1


def test_numeric_failure_keeps_complete_collection_and_all_phase_rows(orchestration):
    runner, p, source, storage, events = orchestration
    original = p.assemble_report

    def mismatch(*args):
        value = original(*args)
        value.update(greedy_identity_met=False, gate_pass=False)
        assert set(args[3]) == {"ordinary_off", "original_off_before"}
        return value

    p.assemble_report = mismatch
    report = runner.run(p, source, ORCHESTRATION_INPUTS, storage)
    assert report["status"] == "graph_collection_complete" and report["gate_pass"] is False
    assert "original_off_before" in events


def test_native_failure_keeps_completed_phase_and_unattempted_tail(orchestration):
    runner, p, source, storage, events = orchestration
    native = RuntimeError("native primary")
    original = p.run_phase

    def failed(root, phase, *args):
        if phase == "original_off_before":
            raise native
        return original(root, phase, *args)

    p.run_phase = failed
    with pytest.raises(RuntimeError) as raised:
        runner.run(p, source, ORCHESTRATION_INPUTS, storage)
    assert raised.value is native and events[-1] == "commit" and "restore" in events
    status = json.loads((p.REMOTE_ROOT / source["run_id"] / "status.json").read_text())
    assert status["status"] == "failed" and status["completed_phases"] == ["ordinary_off"]
    assert status["attempts"]["original_off_before/case1"]["status"] == "unattempted"


@pytest.mark.parametrize("native_failure", [False, True])
def test_source_restore_and_status_commit_faults_preserve_primary(orchestration, native_failure):
    runner, p, source, storage, events = orchestration
    native = RuntimeError("native primary")
    cleanup = OSError("restore failure")

    def restore(*args):
        events.append("restore-fault")
        raise cleanup

    p.diagnostic.restore_baseline = restore
    if native_failure:
        p.run_phase = lambda *a: (_ for _ in ()).throw(native)
    commits = []
    storage.commit = lambda: commits.append(True)
    with pytest.raises((RuntimeError, OSError)) as raised:
        runner.run(p, source, ORCHESTRATION_INPUTS, storage)
    assert raised.value is (native if native_failure else cleanup)
    assert commits and events[-1] == "restore-fault"
    status = json.loads((p.REMOTE_ROOT / source["run_id"] / "status.json").read_text())
    assert status["status"] == "failed"


def test_stage_archive_failure_occurs_before_native_import(orchestration, monkeypatch):
    runner, p, source, storage, events = orchestration
    (p.ROOT / "cpu.py").write_bytes(b"changedsource")
    monkeypatch.setattr(
        runner.importlib.util, "find_spec", lambda *a: pytest.fail("native startup")
    )
    with pytest.raises(ValueError, match="source bytes"):
        runner.run(p, source, ORCHESTRATION_INPUTS, storage)
    assert not any(s in events for s in ("apply", "tokenizer", "torch-pin"))
    assert (
        json.loads((p.REMOTE_ROOT / source["run_id"] / "status.json").read_text())["status"]
        == "failed"
    )


def test_expired_collection_deadline_never_creates_output(orchestration):
    runner, p, source, storage, events = orchestration
    with pytest.raises(TimeoutError):
        runner.run(p, source, ORCHESTRATION_INPUTS, storage, deadline=runner.time.monotonic() - 1)
    assert not p.REMOTE_ROOT.exists() and not events


def test_http_primary_preserved_when_raw_body_archive_fails(panel, monkeypatch, tmp_path):
    import io
    from types import SimpleNamespace
    from urllib.error import HTTPError

    module, bundle = panel
    _, cases = module.input_panel(encoded(bundle))
    primary = HTTPError(
        "http://localhost", 500, "native HTTP failure", {}, io.BytesIO(b"raw failure")
    )
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(primary))
    original_open = Path.open

    def fail_raw(path, *args, **kwargs):
        if path.name.endswith("-response.body"):
            raise OSError("raw archive failed")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_raw)
    with pytest.raises(HTTPError) as caught:
        module.capture_attempt(
            tmp_path,
            cases[0],
            "original_off_before",
            time.monotonic() + 10,
            None,
            SimpleNamespace(commit=lambda: None),
        )
    assert caught.value is primary


def test_malformed_http_bytes_retained_before_parsing(panel, monkeypatch, tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    module, bundle = panel
    _, cases = module.input_panel(encoded(bundle))
    data = b"not valid JSON"
    monkeypatch.setattr(
        module,
        "urlopen",
        lambda *a, **kw: nullcontext(SimpleNamespace(status=200, read=lambda: data)),
    )
    with pytest.raises(ValueError):
        module.capture_attempt(
            tmp_path,
            cases[0],
            "ordinary_off",
            time.monotonic() + 10,
            None,
            SimpleNamespace(commit=lambda: None),
        )
    assert (tmp_path / (cases[0]["rid"] + "-response.body")).read_bytes() == data
    assert json.loads((tmp_path / (cases[0]["rid"] + "-http.json")).read_text())[
        "body_sha256"
    ] == digest(data)
