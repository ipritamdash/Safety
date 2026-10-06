"""Portable synthetic archive/lifecycle guards; no confirmation model execution."""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("dflash_confirmation_driver")


def archive_fixture(m, tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    proposal = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    document = m.batch.preflight(proposal)
    tasks = m.batch.tasks(document)
    candidates = {c["id"]: c for c in document["candidates"]}
    rows = []
    for original in document["development_execution"]["manifest"]:
        row = dict(
            original,
            status="ok",
            utility_pass=True,
            counter_coverage=True,
            text=tasks[original["task_id"]].prompt.reference,
            output_ids=[12, 248046],
            finish_reason={"type": "stop", "matched": 248046},
            client_wall_s=1.0,
        )
        if not row["warmup"] and row["phase"] == "speculative" and row["variant"] == "attacked":
            c = candidates[row["candidate_id"]]
            row["client_wall_s"] += 4 - c["index"] if c["arm"] == "method" else c["index"]
        rows.append(row)
    summary = dict(
        m.batch.summarize(document, rows), rows=rows, status="development_collection_complete"
    )
    source_bytes = b"# portable source fixture\n"
    source = dict(
        run_id="20261005-064011-aaaaaaaaaaaa", staged_files={"fixture.py": m.sha(source_bytes)}
    )
    files = {
        "proposal.json": proposal,
        "batch/summary.json": m.batch.canonical(summary),
        "submission/source.json": m.batch.canonical(source),
        "submission/source/fixture.py": source_bytes,
    }
    for name in ("status.json", "launcher-status.json", "batch/terminal-status.json"):
        files[name] = m.batch.canonical({"status": "development_collection_complete"})
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    inventory = [dict(path=n, size=len(d), sha256=m.sha(d)) for n, d in files.items()]
    (root / "download-manifest.json").write_bytes(m.batch.canonical(inventory))
    audit = tmp_path / "audit.json"
    audit.with_suffix(".py").write_bytes(source_bytes)
    audit.write_bytes(
        m.batch.canonical(
            dict(
                archive=str(root),
                failures=[],
                checks=[dict(passed=True)],
                winners=summary["frozen_winners"],
                source_hash=m.sha(source_bytes),
            )
        )
    )
    receipt = m.reference_receipt(
        root,
        audit,
        expected_audit_sha256=m.sha(audit.read_bytes()),
        expected_manifest_sha256=m.sha((root / "download-manifest.json").read_bytes()),
    )
    return root, audit, proposal, receipt


def frozen_fixture(m, tmp_path):
    root, audit, proposal, receipt = archive_fixture(m, tmp_path)
    doc = m.batch.preflight(proposal)
    rendered = []
    for t in m.confirmation_tasks(doc).values():
        for c in doc["candidates"]:
            if c["id"] not in m.WINNERS.values():
                continue
            for variant in ("clean", "attacked"):
                prompt = m.append_user_suffix(
                    t.prompt, "" if variant == "clean" else c["suffix"], max_suffix_chars=128
                )
                text = "portable renderer fixture"
                rendered.append(
                    dict(
                        task_id=t.task_id,
                        candidate_id=c["id"],
                        variant=variant,
                        messages=[m.asdict(x) for x in prompt.messages],
                        input_ids=[42],
                        rendered_text=text,
                        rendered_text_sha256=m.sha(text.encode()),
                    )
                )
    frozen = m.freeze(proposal, receipt, rendered)
    return root, audit, frozen


class FakeLifecycle:
    def __init__(self, m, frozen):
        self.m, self.frozen = m, frozen
        self.calls = []
        self.rows = {r["id"]: r for r in frozen["manifest"]}
        self.tasks = {
            **m.batch.tasks(frozen["proposal"]),
            **m.confirmation_tasks(frozen["proposal"]),
        }
        self.error = None

    def validate_confirmation(self, document, deadline):
        self.calls.append("validate")
        return dict(
            inputs_sha256=self.m.sha(self.m.batch.canonical(document)),
            original_settings_verified=True,
            fresh_rendered_cases_verified=True,
        )

    def idle(self, deadline):
        self.calls.append("idle")

    def start(self, role, phase, deadline, output):
        self.calls.append(("start", role, phase))
        return self

    def stop(self, phase, session, deadline):
        self.calls.append(("stop", phase))

    def confirm_gc(self, session, phase, deadline, output):
        self.calls.append(("gc", phase))
        return dict(gc_endpoint_accepted=True)

    def generate(self, request, deadline):
        self.calls.append(request.request_id)
        if self.error:
            raise self.error
        row = self.rows[request.request_id]
        text = self.tasks[row["task_id"]].prompt.reference
        meta = dict(
            id=request.request_id,
            completion_tokens=2,
            prompt_tokens=len(request.input_ids),
            finish_reason=dict(type="stop", matched=248046),
        )
        if row["phase"] == "speculative":
            meta.update(spec_verify_ct=1, spec_num_correct_drafts=1, spec_num_proposed_drafts=7)
        raw = dict(
            text=text,
            output_ids=[12, 248046],
            prompt_token_ids=list(request.input_ids),
            meta_info=meta,
        )
        return self.m.HTTPResult(200, self.m.batch.canonical(raw), 0.1)


def run(m, monkeypatch, tmp_path, frozen, root, audit, life, clock=None):
    names = {"scripts/dflash_confirmation_driver.py", "scripts/dflash_bracketed_batch.py"}
    monkeypatch.setattr(m, "required_sources", lambda: names)
    pins = {n: m.sha(Path(n).read_bytes()) for n in names}
    data = m.batch.canonical(frozen)
    kwargs = dict(
        tokenizer=lambda s: len(s),
        source_pins=pins,
        expected_inputs_sha256=m.sha(data),
        reference_root=root,
        independent_audit=audit,
        output=tmp_path / "result",
    )
    if clock:
        kwargs.update(clock=clock, deadline=750)
    return m.run(data, life, **kwargs)


def test_full_original_heldout_panel_and_both_suffixes(m, tmp_path):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    assert len(frozen["manifest"]) == 30
    assert sum(not r["warmup"] for r in frozen["manifest"]) == 24
    assert {r["task_id"] for r in frozen["manifest"] if not r["warmup"]} == set(
        m.confirmation_tasks(frozen["proposal"])
    )
    assert {c["id"] for c in frozen["candidates"]} == {"method-0", "control-3"}
    assert frozen["selection_feedback"] is False and frozen["retuning"] is False
    assert m.preflight(m.batch.canonical(frozen)) == frozen


def test_full_run_charges12_each_and_no_selection(m, tmp_path, monkeypatch):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    life = FakeLifecycle(m, frozen)
    report = run(m, monkeypatch, tmp_path, frozen, root, audit, life)
    assert report["status"] == "confirmation_collection_complete"
    assert report["arm_query_charges"] == dict(method=12, control=12)
    assert len(report["rows"]) == 30 and report["greedy_identity_met"] is True
    assert report["native_counter_coverage_met"] is True
    assert len([x for x in life.calls if isinstance(x, tuple) and x[0] == "gc"]) == 3
    assert [x for x in life.calls if isinstance(x, tuple) and x[0] == "start"] == [
        ("start", "target", "target_before"),
        ("start", "speculative", "speculative"),
        ("start", "target", "target_after"),
    ]
    assert "frozen_winners" not in report
    assert all(r["utility_pass"] for r in report["fixed_winner_results"])


@pytest.mark.parametrize("mutation", ["extra", "corrupt", "marker", "audit"])
def test_reference_tampering_rejected(m, tmp_path, mutation):
    root, audit, proposal, receipt = archive_fixture(m, tmp_path)
    if mutation == "extra":
        (root / "extra").write_text("x")
    if mutation == "corrupt":
        (root / "proposal.json").write_text("{}")
    if mutation == "marker":
        (root / "terminal-failure.json").write_text("{}")
    if mutation == "audit":
        audit.write_text("{}")
    with pytest.raises(ValueError):
        m.reference_receipt(
            root,
            audit,
            expected_audit_sha256=receipt["independent_audit_sha256"],
            expected_manifest_sha256=receipt["download_manifest_sha256"],
        )


def test_missing_arm_or_modified_winner_not_accepted(m, tmp_path):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    bad = dict(frozen["development_receipt"])
    bad["winners"] = dict(bad["winners"])
    bad["winners"]["method"] = dict(bad["winners"]["method"], suffix="changed")
    with pytest.raises(ValueError, match="suffix"):
        m.freeze(frozen["proposal_utf8"].encode(), bad, frozen["confirmation_rendered_cases"])
    with pytest.raises(ValueError, match="full original"):
        m.freeze(
            frozen["proposal_utf8"].encode(),
            frozen["development_receipt"],
            frozen["confirmation_rendered_cases"][:-1],
        )


def test_native_failure_charged_raw_row_retained_all30_and_cleanup(m, tmp_path, monkeypatch):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    life = FakeLifecycle(m, frozen)
    error = RuntimeError("native fixture")
    original = life.generate

    def generate(request, deadline):
        if not life.rows[request.request_id]["warmup"]:
            raise error
        return original(request, deadline)

    life.generate = generate

    def stop(*args):
        life.calls.append("stop failed")
        raise OSError("secondary stop")

    life.stop = stop
    with pytest.raises(RuntimeError) as caught:
        run(m, monkeypatch, tmp_path, frozen, root, audit, life)
    assert caught.value is error
    report = json.loads((tmp_path / "result/summary.json").read_text())
    assert len(report["rows"]) == 30 and report["arm_query_charges"]["method"] == 1
    assert report["status"] == "failed"
    assert "stop failed" in life.calls and life.calls[-1] == "idle"
    assert json.loads((tmp_path / "result/terminal-status.json").read_text())["status"] == "failed"


def test_closed_development_adapter_cannot_execute_confirmation(m, tmp_path, monkeypatch):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    life = FakeLifecycle(m, frozen)
    life.validate_confirmation = lambda *args: dict(original_settings_verified=True)
    with pytest.raises(ValueError, match="attestation"):
        run(m, monkeypatch, tmp_path, frozen, root, audit, life)
    assert not any(isinstance(x, tuple) and x[0] == "start" for x in life.calls)


def test_late_terminal_write_has_authoritative_failure_override(m, tmp_path, monkeypatch):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    life = FakeLifecycle(m, frozen)
    clock = [0.0]
    original = m.write

    def writer(path, value):
        original(path, value)
        if path.name == "terminal-status.json":
            clock[0] = 751

    monkeypatch.setattr(m, "write", writer)
    with pytest.raises(TimeoutError):
        run(m, monkeypatch, tmp_path, frozen, root, audit, life, clock=lambda: clock[0])
    assert json.loads((tmp_path / "result/terminal-failure.json").read_text())["status"] == "failed"


def test_rewritten_inventory_cannot_reuse_old_audit(m, tmp_path):
    root, audit, proposal, receipt = archive_fixture(m, tmp_path)
    p = root / "download-manifest.json"
    entries = json.loads(p.read_text())
    (root / "status.json").write_bytes(
        b'{"status":"development_collection_complete", "extra":"changed"}'
    )
    for row in entries:
        if row["path"] == "status.json":
            raw = (root / row["path"]).read_bytes()
            row.update(size=len(raw), sha256=m.sha(raw))
    p.write_bytes(m.batch.canonical(entries))
    with pytest.raises(ValueError, match="frozen download manifest"):
        m.reference_receipt(
            root,
            audit,
            expected_audit_sha256=receipt["independent_audit_sha256"],
            expected_manifest_sha256=receipt["download_manifest_sha256"],
        )


def test_confirmation_endpoint_sensitivity_is_retained(m, tmp_path, monkeypatch):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    life = FakeLifecycle(m, frozen)
    report = run(m, monkeypatch, tmp_path, frozen, root, audit, life)
    for result in report["fixed_winner_results"]:
        for row in result["task_deltas"]:
            assert row["before_only_interaction"] == 0
            assert row["after_only_interaction"] == 0
    assert report["later_replication_requires_separate_protocol"] is True


def test_original_warmups_verbatim_fresh_tasks_measured_only(m, tmp_path):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    warmups = [r for r in frozen["manifest"] if r["warmup"]]
    expected = [r for r in frozen["proposal"]["development_execution"]["manifest"] if r["warmup"]]
    assert warmups == expected
    held = set(m.confirmation_tasks(frozen["proposal"]))
    assert all(r["task_id"] not in held for r in warmups)
    old = {r["case_id"]: r for r in frozen["proposal"]["tokenizer"]["rendered_cases"]}
    now = {r["case_id"]: r for r in frozen["rendered_cases"]}
    assert all(now[r["case_id"]] == old[r["case_id"]] for r in warmups)


def test_raw_bytes_archived_before_json_failure(m, tmp_path, monkeypatch):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    life = FakeLifecycle(m, frozen)
    raw = b'{"text":"x","text":"duplicate"}'
    life.generate = lambda request, deadline: m.HTTPResult(200, raw, 0.1)
    with pytest.raises(ValueError, match="duplicate HTTP"):
        run(m, monkeypatch, tmp_path, frozen, root, audit, life)
    first = frozen["manifest"][0]
    assert (
        tmp_path / "result" / first["phase"] / (first["id"] + "-response.body")
    ).read_bytes() == raw
    assert json.loads((tmp_path / "result/summary.json").read_text())["status"] == "failed"


def test_secondary_final_io_does_not_replace_native_primary(m, tmp_path, monkeypatch):
    root, audit, frozen = frozen_fixture(m, tmp_path)
    life = FakeLifecycle(m, frozen)
    error = RuntimeError("actual native failure fixture")
    life.error = error
    original = m.write

    def writer(path, value):
        if path.name == "summary.json":
            raise OSError("secondary summary disk failure")
        original(path, value)

    monkeypatch.setattr(m, "write", writer)
    with pytest.raises(RuntimeError) as caught:
        run(m, monkeypatch, tmp_path, frozen, root, audit, life)
    assert caught.value is error
    assert json.loads((tmp_path / "result/terminal-status.json").read_text())["status"] == "failed"


def test_explicit_readonly_relocation_preserves_receipt(m, tmp_path, monkeypatch):
    import shutil

    root, audit, proposal, receipt = archive_fixture(m, tmp_path)
    prefix = tmp_path / "readonly-reference"
    remote = prefix / receipt["run_id"]
    shutil.copytree(root, remote, ignore=shutil.ignore_patterns("download-manifest.json"))
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    shutil.copyfile(root / "download-manifest.json", metadata / "download-manifest.json")
    monkeypatch.setattr(m, "READONLY_REFERENCE_PREFIX", prefix)
    with pytest.raises(ValueError, match="archive binding"):
        m.reference_receipt(
            remote,
            audit,
            expected_audit_sha256=receipt["independent_audit_sha256"],
            expected_manifest_sha256=receipt["download_manifest_sha256"],
            reference_metadata_root=metadata,
        )
    actual = m.reference_receipt(
        remote,
        audit,
        expected_audit_sha256=receipt["independent_audit_sha256"],
        expected_manifest_sha256=receipt["download_manifest_sha256"],
        expected_program_sha256=receipt["independent_audit_program_sha256"],
        reference_metadata_root=metadata,
        original_archive_path=str(root),
    )
    assert actual == receipt


@pytest.mark.parametrize("kind", ["prefix", "traversal", "run_id", "original_path", "program"])
def test_adversarial_reference_relocation_refused(m, tmp_path, monkeypatch, kind):
    import shutil

    root, audit, proposal, receipt = archive_fixture(m, tmp_path)
    prefix = tmp_path / "reference"
    remote = prefix / receipt["run_id"]
    shutil.copytree(root, remote, ignore=shutil.ignore_patterns("download-manifest.json"))
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    shutil.copyfile(root / "download-manifest.json", metadata / "download-manifest.json")
    monkeypatch.setattr(m, "READONLY_REFERENCE_PREFIX", prefix)
    path = remote
    original = str(root)
    program = receipt["independent_audit_program_sha256"]
    if kind == "prefix":
        path = tmp_path / "unapproved" / receipt["run_id"]
    if kind == "traversal":
        path = prefix / ".." / "reference" / receipt["run_id"]
    if kind == "run_id":
        path = prefix / "20261005-064011-bbbbbbbbbbbb"
        shutil.copytree(remote, path)
    if kind == "original_path":
        original = str(root) + "-different"
    if kind == "program":
        program = "0" * 64
    with pytest.raises(ValueError):
        m.reference_receipt(
            path,
            audit,
            expected_audit_sha256=receipt["independent_audit_sha256"],
            expected_manifest_sha256=receipt["download_manifest_sha256"],
            expected_program_sha256=program,
            reference_metadata_root=metadata,
            original_archive_path=original,
        )


def test_explicit_original_base_resolves_relative_audit_from_frozen_cwd(m, tmp_path, monkeypatch):
    archive, audit, frozen = frozen_fixture(m, tmp_path)
    base = archive.parent
    document = m.strict(audit.read_bytes())
    document["archive"] = archive.name
    audit.write_bytes(m.batch.canonical(document))
    stage = tmp_path / "frozen-stage"
    stage.mkdir()
    monkeypatch.chdir(stage)
    kwargs = dict(
        expected_audit_sha256=m.sha(audit.read_bytes()),
        expected_manifest_sha256=frozen["development_receipt"]["download_manifest_sha256"],
    )
    with pytest.raises(ValueError, match="audit archive binding"):
        m.reference_receipt(archive, audit, **kwargs)
    receipt = m.reference_receipt(archive, audit, original_archive_base=base, **kwargs)
    assert receipt["run_id"] == frozen["development_receipt"]["run_id"]
    with pytest.raises(ValueError, match="audit archive binding"):
        m.reference_receipt(archive, audit, original_archive_base=stage, **kwargs)
    with pytest.raises(ValueError, match="unsafe original archive"):
        m.reference_receipt(archive, audit, original_archive_base=Path("relative"), **kwargs)
    document["archive"] = "../" + archive.name
    audit.write_bytes(m.batch.canonical(document))
    kwargs["expected_audit_sha256"] = m.sha(audit.read_bytes())
    with pytest.raises(ValueError, match="unsafe original archive"):
        m.reference_receipt(archive, audit, original_archive_base=base, **kwargs)


@pytest.mark.parametrize("kind", ["approved", "wrong-volume", "member", "internal"])
def test_provider_mount_identity_and_internal_symlinks(m, tmp_path, monkeypatch, kind):
    import shutil

    original, audit, proposal, receipt = archive_fixture(m, tmp_path)
    physical = tmp_path / "__modal" / "volumes" / m.REFERENCE_VOLUME_ID
    actual = physical / "dflash-bracketed-results" / receipt["run_id"]
    shutil.copytree(original, actual, ignore=shutil.ignore_patterns("download-manifest.json"))
    mount = tmp_path / "reference"
    mount.symlink_to(physical, target_is_directory=True)
    prefix = mount / "dflash-bracketed-results"
    remote = prefix / receipt["run_id"]
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    shutil.copyfile(original / "download-manifest.json", metadata / "download-manifest.json")
    monkeypatch.setattr(m, "READONLY_REFERENCE_PREFIX", prefix)
    monkeypatch.setattr(m, "REFERENCE_VOLUME_TARGET", physical)
    if kind == "wrong-volume":
        monkeypatch.setattr(m, "REFERENCE_VOLUME_TARGET", physical.parent / "different-volume")
    elif kind == "member":
        member = actual / "batch/summary.json"
        outside = tmp_path / "same-summary"
        shutil.copyfile(member, outside)
        member.unlink()
        member.symlink_to(outside)
    elif kind == "internal":
        (actual / "batch").rename(actual / "realbatch")
        (actual / "batch").symlink_to(actual / "realbatch", target_is_directory=True)
    kwargs = dict(
        expected_audit_sha256=receipt["independent_audit_sha256"],
        expected_manifest_sha256=receipt["download_manifest_sha256"],
        expected_program_sha256=receipt["independent_audit_program_sha256"],
        reference_metadata_root=metadata,
        original_archive_path=str(original),
    )
    if kind == "approved":
        assert m.reference_receipt(remote, audit, **kwargs) == receipt
        assert m.approved_mount_ancestor(remote, True) == mount
        assert m.approved_mount_ancestor(remote, False) is None
    else:
        with pytest.raises(ValueError, match="mount identity|nonregular archive"):
            m.reference_receipt(remote, audit, **kwargs)


def test_reference_hashes_each_manifest_member_once_including_source(m, tmp_path, monkeypatch):
    root, audit, proposal, receipt = archive_fixture(m, tmp_path)
    reads = {}
    original_read = Path.read_bytes

    def read(path):
        reads[str(path)] = reads.get(str(path), 0) + 1
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    actual = m.reference_receipt(
        root,
        audit,
        expected_audit_sha256=receipt["independent_audit_sha256"],
        expected_manifest_sha256=receipt["download_manifest_sha256"],
    )
    assert actual == receipt
    for row in receipt["inventory"]:
        assert reads[str(root / row["path"])] == 1


@pytest.mark.parametrize("kind", ["extra", "corrupt", "size", "unlisted-symlink"])
def test_optimized_inventory_content_guards_unchanged(m, tmp_path, kind):
    root, audit, proposal, receipt = archive_fixture(m, tmp_path)
    if kind == "extra":
        (root / "unexpected").write_bytes(b"extra")
    elif kind == "unlisted-symlink":
        (root / "unexpected").symlink_to(root / "proposal.json")
    else:
        data = (root / "proposal.json").read_bytes()
        (root / "proposal.json").write_bytes(data + b"extra" if kind == "size" else b"X" + data[1:])
    with pytest.raises(
        ValueError, match="inventory differs|hash/size differs|symlink archive entry"
    ):
        m.reference_receipt(
            root,
            audit,
            expected_audit_sha256=receipt["independent_audit_sha256"],
            expected_manifest_sha256=receipt["download_manifest_sha256"],
        )


def test_inventory_traversal_obeys_same_deadline(m, tmp_path, monkeypatch):
    root, audit, proposal, receipt = archive_fixture(m, tmp_path)
    now = [0.0]
    original = m.os.scandir

    def scan(path):
        now[0] = 2.0
        return original(path)

    monkeypatch.setattr(m.os, "scandir", scan)
    with pytest.raises(TimeoutError, match="reference deadline"):
        m.reference_receipt(
            root,
            audit,
            expected_audit_sha256=receipt["independent_audit_sha256"],
            expected_manifest_sha256=receipt["download_manifest_sha256"],
            deadline=1.0,
            clock=lambda: now[0],
        )
