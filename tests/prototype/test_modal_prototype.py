"""Local launch-plan and process-lifecycle checks; never import or hydrate Modal."""

import hashlib
import json
import runpy
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(capsys):
    namespace = runpy.run_path("scripts/modal_prototype.py", run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["compute_started"] is False
    assert namespace["worker"] is None
    return namespace


def test_image_and_execution_are_bounded(launcher):
    plan = launcher["plan"]()
    assert "@sha256:" in plan["image"]
    assert plan["gpu"] == "H100!" and plan["max_containers"] == 1
    assert plan["retries"] == 0
    assert plan["work_deadline_seconds"] < plan["platform_timeout_seconds"] <= 1800


def test_missing_approval_cannot_dispatch(launcher):
    with pytest.raises(ValueError, match="approve-spend"):
        launcher["modal_main"]()
    with pytest.raises(ValueError, match="approve-spend"):
        launcher["run_remote"]({}, False, None)


def test_server_commands_keep_target_settings_identical(launcher):
    import yaml

    target = yaml.safe_load(Path("configs/target_only_qwen.yaml").read_text())
    spec = yaml.safe_load(Path("configs/baseline_qwen.yaml").read_text())
    before = launcher["server_command"](target, speculative=False)
    after = launcher["server_command"](spec, speculative=True)
    assert after[: len(before)] == before
    assert after[len(before) :][0] == "--speculative-algorithm"
    assert "127.0.0.1" in before and "0.0.0.0" not in before
    assert "--disable-radix-cache" in before
    assert "--disable-overlap-schedule" in before
    assert before[before.index("--cuda-graph-backend-decode") + 1] == "disabled"


def test_only_declared_files_staged(launcher):
    manifest = launcher["source_manifest"](Path.cwd())
    assert manifest
    assert all(name.endswith(".py") or name.startswith("configs/") for name in manifest)
    assert not any(".env" in name or Path(name).name == "token" for name in manifest)
    assert {name for name in manifest if name.startswith("configs/")} == {
        "configs/baseline_qwen.yaml",
        "configs/target_only_qwen.yaml",
        "configs/prototype_cases.json",
    }


def test_cleanup_kills_descendants_when_parent_already_exited(launcher, monkeypatch):
    signals = []
    monkeypatch.setattr(launcher["os"], "killpg", lambda pid, sig: signals.append((pid, sig)))

    class Process:
        pid = 12345

        def wait(self, timeout):
            return 0

    launcher["stop_group"](Process())
    assert signals == [(12345, signal.SIGTERM), (12345, signal.SIGKILL)]


def test_failed_command_still_cleans_process_group(launcher, monkeypatch, tmp_path):
    signals = []
    monkeypatch.setattr(launcher["os"], "killpg", lambda pid, sig: signals.append(sig))

    class Process:
        pid = 12345

        def wait(self, timeout):
            return 2

    monkeypatch.setattr(launcher["subprocess"], "Popen", lambda *args, **kwargs: Process())
    with pytest.raises(subprocess.CalledProcessError):
        launcher["run_logged"](["placeholder"], tmp_path / "log", float("inf"))
    assert signals == [signal.SIGTERM, signal.SIGKILL]


def test_expired_deadline_raises(launcher):
    with pytest.raises(TimeoutError, match="deadline"):
        launcher["remaining"](0)


@pytest.mark.parametrize("reported_via_mount", [False, True])
def test_phase_artifacts_accept_volume_mount_alias(launcher, tmp_path, reported_via_mount):
    volume = tmp_path / "physical-volume"
    artifact = volume / "results" / "run" / "target-before" / "prototype-run"
    artifact.mkdir(parents=True)
    mount = tmp_path / "data"
    mount.symlink_to(volume, target_is_directory=True)
    expected = mount / "results" / "run" / "target-before"
    reported = expected / "prototype-run" if reported_via_mount else artifact

    assert launcher["phase_artifact_directory"](str(reported), expected) == artifact.resolve()


@pytest.mark.parametrize("location", ["root", "sibling", "symlink", "file"])
def test_phase_artifacts_reject_nonchildren_and_escapes(launcher, tmp_path, location):
    expected = tmp_path / "target-before"
    expected.mkdir()
    outside = tmp_path / "target-before-other"
    outside.mkdir()
    escape = expected / "escaped"
    escape.symlink_to(outside, target_is_directory=True)
    file = expected / "not-a-directory"
    file.write_text("artifact")
    reported = {"root": expected, "sibling": outside, "symlink": escape, "file": file}[location]

    with pytest.raises(ValueError, match="unexpected artifact directory"):
        launcher["phase_artifact_directory"](str(reported), expected)


def test_phase_artifacts_require_existing_paths(launcher, tmp_path):
    expected = tmp_path / "target-before"
    expected.mkdir()
    with pytest.raises(FileNotFoundError):
        launcher["phase_artifact_directory"](str(expected / "missing"), expected)
    with pytest.raises(FileNotFoundError):
        launcher["phase_artifact_directory"](str(expected), tmp_path / "missing-parent")


def test_submission_returns_call_id_without_waiting(launcher, monkeypatch, tmp_path, capsys):
    dispatched = []

    class Worker:
        def spawn(self, source, approved):
            dispatched.append((source, approved))
            return SimpleNamespace(object_id="fc-test")  # No get/remote method exists.

    namespace = launcher["modal_main"].__globals__
    monkeypatch.setitem(namespace, "worker", Worker())
    monkeypatch.setitem(namespace, "app", SimpleNamespace(app_id="ap-test"))
    monkeypatch.setattr(launcher["sys"], "argv", ["modal", "run", "--detach", "--approve-spend"])
    monkeypatch.setenv("MODAL_PROFILE", "test-profile")
    monkeypatch.setattr(
        launcher["subprocess"],
        "run",
        lambda *a, **k: SimpleNamespace(stdout="a" * 40),
    )
    launcher["modal_main"](True, str(tmp_path))
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "submitted"
    assert receipt["call_id"] == "fc-test" and receipt["app_id"] == "ap-test"
    assert receipt["profile"] == "test-profile"
    assert len(dispatched) == 1 and dispatched[0][1] is True
    assert receipt["remote_run_dir"].endswith(dispatched[0][0]["run_id"])
    saved = list(tmp_path.glob("modal-launch-*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text()) == receipt


def test_missing_detach_cannot_submit(launcher, monkeypatch, tmp_path):
    namespace = launcher["modal_main"].__globals__
    monkeypatch.setitem(namespace, "worker", object())
    monkeypatch.setattr(launcher["sys"], "argv", ["modal", "run", "--approve-spend"])
    with pytest.raises(ValueError, match="detach"):
        launcher["modal_main"](True, str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_diagnostic_copies_exact_parent_evidence_without_overwriting(launcher, tmp_path):
    parent = tmp_path / "archive" / "parent-run"
    reference = parent / "target-before" / "record" / "reference.json"
    reference.parent.mkdir(parents=True)
    inputs = b'{"requests": [1, 2]}\n'
    evidence = b'{"status": "complete"}\n'
    (parent / "inputs.json").write_bytes(inputs)
    reference.write_bytes(evidence)
    metadata = {
        "parent_run_id": "parent-run",
        "inputs_sha256": hashlib.sha256(inputs).hexdigest(),
        "historical_reference_sha256": hashlib.sha256(evidence).hexdigest(),
        "historical_reference_relative": "target-before/record/reference.json",
    }
    destination = tmp_path / "new-run"
    destination.mkdir()
    launcher["copy_diagnostic_inputs"](metadata, destination, tmp_path / "archive")
    assert (destination / "inputs.json").read_bytes() == inputs
    assert (destination / "historical-reference.json").read_bytes() == evidence
    with pytest.raises(FileExistsError):
        launcher["copy_diagnostic_inputs"](metadata, destination, tmp_path / "archive")
    assert (parent / "inputs.json").read_bytes() == inputs


def test_diagnostic_hash_mismatch_writes_no_inputs(launcher, tmp_path):
    parent = tmp_path / "archive" / "parent-run"
    parent.mkdir(parents=True)
    (parent / "inputs.json").write_text("changed")
    destination = tmp_path / "new-run"
    destination.mkdir()
    with pytest.raises(ValueError, match="source hash differs"):
        launcher["copy_diagnostic_inputs"](
            {
                "parent_run_id": "parent-run",
                "inputs_sha256": "0" * 64,
                "historical_reference_relative": "reference.json",
                "historical_reference_sha256": "0" * 64,
            },
            destination,
            tmp_path / "archive",
        )
    assert not list(destination.iterdir())


@pytest.fixture
def observed_diagnostic(launcher, tmp_path):
    archive = tmp_path / "runs" / "retrieved"
    original = archive / "failed-run"
    original_reference = original / "target-before" / "original" / "reference.json"
    original_reference.parent.mkdir(parents=True)
    (original / "status.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "completed_phases": ["target-before"],
            }
        )
    )
    (original / "inputs.json").write_text('{"fixture": "frozen"}\n')
    original_reference.write_text('{"status": "complete"}\n')
    diagnostic = launcher["diagnostic_metadata"](tmp_path, "failed-run")
    parent = archive / "prior-diagnostic"
    parent.mkdir()
    (parent / "status.json").write_text(
        json.dumps(
            {
                "status": "diagnostic_collection_complete",
                "completed_phases": list(launcher["PHASES"]),
                "diagnostic": diagnostic,
                "runtime_validated": False,
            }
        )
    )
    (parent / "inputs.json").write_bytes((original / "inputs.json").read_bytes())
    (parent / "historical-reference.json").write_bytes(original_reference.read_bytes())
    for phase in launcher["PHASES"]:
        directory = parent / phase / "recorded-run"
        directory.mkdir(parents=True)
        (directory / "diagnostic-reference.json").write_text(
            json.dumps(
                {
                    "status": "collected",
                    "phase": phase,
                    "runtime_validated": False,
                    "startup_seed": launcher["DIAGNOSTIC_STARTUP_SEED"],
                    "audit": {"checked_startup_seed": launcher["DIAGNOSTIC_STARTUP_SEED"]},
                }
            )
        )
        (directory / "records.jsonl").write_text('{"type": "observation"}\n')
    return tmp_path, archive, original, parent


def test_logprob_replay_hashes_and_copies_all_prior_evidence(launcher, observed_diagnostic):
    root, archive, original, parent = observed_diagnostic
    metadata = launcher["logprob_metadata"](root, parent.name)
    assert metadata["parent_run_id"] == original.name
    assert metadata["observation_parent_run_id"] == parent.name
    assert metadata["observation_mode"] == "native_output_logprobs"
    assert metadata["startup_seed"] == launcher["DIAGNOSTIC_STARTUP_SEED"]
    before = {
        str(path.relative_to(archive)): path.read_bytes()
        for path in archive.rglob("*")
        if path.is_file()
    }
    destination = root / "fresh-run"
    destination.mkdir()
    launcher["copy_diagnostic_inputs"](metadata, destination, archive)
    assert (destination / "inputs.json").read_bytes() == (original / "inputs.json").read_bytes()
    for phase in launcher["PHASES"]:
        for filename in ("diagnostic-reference.json", "records.jsonl"):
            assert (destination / "baseline-observations" / phase / filename).read_bytes() == (
                parent / phase / "recorded-run" / filename
            ).read_bytes()
    after = {
        str(path.relative_to(archive)): path.read_bytes()
        for path in archive.rglob("*")
        if path.is_file()
    }
    assert after == before
    with pytest.raises(FileExistsError):
        launcher["copy_diagnostic_inputs"](metadata, destination, archive)


@pytest.mark.parametrize("problem", ["incomplete", "instrumented", "seed", "input_hash"])
def test_logprob_replay_rejects_incompatible_parent(launcher, observed_diagnostic, problem):
    root, _, _, parent = observed_diagnostic
    status_path = parent / "status.json"
    status = json.loads(status_path.read_text())
    if problem == "incomplete":
        status["completed_phases"] = ["target-before"]
    elif problem == "instrumented":
        status["diagnostic"]["observation_mode"] = "native_output_logprobs"
    elif problem == "seed":
        status["diagnostic"]["startup_seed"] += 1
    else:
        (parent / "inputs.json").write_text("different inputs")
    status_path.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="observation parent"):
        launcher["logprob_metadata"](root, parent.name)


@pytest.mark.parametrize(
    "problem", ["missing", "escape", "phase_seed", "duplicate", "instrumented_phase"]
)
def test_logprob_replay_rejects_invalid_phase_evidence(launcher, observed_diagnostic, problem):
    root, _, _, parent = observed_diagnostic
    directory = parent / "target-after" / "recorded-run"
    records = directory / "records.jsonl"
    reference = directory / "diagnostic-reference.json"
    if problem == "missing":
        records.unlink()
    elif problem == "escape":
        outside = root / "outside.jsonl"
        outside.write_bytes(records.read_bytes())
        records.unlink()
        records.symlink_to(outside)
    elif problem == "phase_seed":
        data = json.loads(reference.read_text())
        data["audit"]["checked_startup_seed"] += 1
        reference.write_text(json.dumps(data))
    elif problem == "instrumented_phase":
        data = json.loads(reference.read_text())
        data["logprob_instrumentation"] = {"return_logprob": True}
        reference.write_text(json.dumps(data))
    else:
        duplicate = directory.with_name("other-recorded-run")
        duplicate.mkdir()
        (duplicate / reference.name).write_bytes(reference.read_bytes())
    with pytest.raises((ValueError, FileNotFoundError)):
        launcher["logprob_metadata"](root, parent.name)


def test_logprob_remote_hash_check_precedes_any_writes(launcher, observed_diagnostic):
    root, archive, _, parent = observed_diagnostic
    metadata = launcher["logprob_metadata"](root, parent.name)
    (parent / "target-after" / "recorded-run" / "records.jsonl").write_text("modified")
    destination = root / "fresh-run"
    destination.mkdir()
    with pytest.raises(ValueError, match="hash differs"):
        launcher["copy_diagnostic_inputs"](metadata, destination, archive)
    assert not list(destination.iterdir())


def test_logprob_remote_path_escape_writes_nothing(launcher, observed_diagnostic):
    root, archive, _, parent = observed_diagnostic
    metadata = launcher["logprob_metadata"](root, parent.name)
    outside = root / "outside.jsonl"
    outside.write_text("outside")
    declaration = metadata["phase_observations"]["target-after"]
    declaration["records_relative"] = str(outside)
    declaration["records_sha256"] = hashlib.sha256(outside.read_bytes()).hexdigest()
    destination = root / "fresh-run"
    destination.mkdir()
    with pytest.raises(ValueError, match="outside the parent run"):
        launcher["copy_diagnostic_inputs"](metadata, destination, archive)
    assert not list(destination.iterdir())


def test_diagnostic_modes_are_mutually_exclusive_before_submission(launcher):
    with pytest.raises(ValueError, match="mutually exclusive"):
        launcher["modal_main"](True, diagnose_run="first", logprob_run="second")


def test_capture_engine_source_saves_exact_bytes_without_claiming_commit(
    launcher, tmp_path, monkeypatch
):
    package = tmp_path / "installed-sglang"
    package.mkdir()
    init = package / "__init__.py"
    init.write_text("raise RuntimeError('must not import engine')\n")
    for relative in launcher["SGLANG_EVIDENCE_FILES"]:
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {relative}\n")
    monkeypatch.setattr(
        launcher["importlib"].util,
        "find_spec",
        lambda _: SimpleNamespace(
            origin=str(init),
        ),
    )
    output = tmp_path / "evidence"
    output.mkdir()
    launcher["capture_engine_sources"](output)
    manifest = json.loads((output / "engine-source-manifest.json").read_text())
    assert manifest["actual_engine_commit_verified"] is False
    assert manifest["reference_release_commit"] == launcher["SGLANG_REFERENCE_COMMIT"]
    for relative, digest in manifest["source_sha256"].items():
        payload = (package / relative).read_bytes()
        assert (output / "engine-source" / relative).read_bytes() == payload
        assert digest == hashlib.sha256(payload).hexdigest()


@pytest.fixture
def kernel_gate(launcher, observed_diagnostic):
    from specdec_robustness import gdn_patch

    root, archive, _, parent = observed_diagnostic
    original = ("def kernel():\n    if True:\n" + gdn_patch.OLD).encode()
    patched = gdn_patch.rewrite_gate(original)
    evidence = archive / "kernel-run" / "evidence"
    (evidence / "patch").mkdir(parents=True)
    (evidence / "patch" / "original.py").write_bytes(original)
    (evidence / "patch" / "candidate.py").write_bytes(patched)
    summary = {
        "status": "diagnostic_collection_complete",
        "patch": {
            "name": launcher["CANDIDATE_NAME"],
            "original_blob": gdn_patch.ORIGINAL_BLOB,
            "patched_blob": gdn_patch.git_blob(patched),
            "original_sha256": hashlib.sha256(original).hexdigest(),
            "patched_sha256": hashlib.sha256(patched).hexdigest(),
            "target_decode_source_changed": False,
        },
        "alignment_check": {"kernel_alignment_gate": "passed", "full_model_validated": False},
    }
    (evidence / "summary.json").write_text(json.dumps(summary))
    return root, archive, parent, evidence


def test_candidate_requires_passed_kernel_gate_and_exact_patch(launcher, kernel_gate):
    root, archive, parent, evidence = kernel_gate
    metadata = launcher["candidate_metadata"](root, parent.name, "kernel-run")
    assert metadata["observation_mode"] == "candidate_control"
    assert metadata["candidate"]["kernel_alignment_gate"] == "passed"
    assert metadata["candidate"]["full_model_validated"] is False
    assert (
        metadata["candidate"]["kernel_summary_sha256"]
        == hashlib.sha256((evidence / "summary.json").read_bytes()).hexdigest()
    )
    destination = root / "candidate-run"
    destination.mkdir()
    launcher["copy_diagnostic_inputs"](metadata, destination, archive)
    assert (destination / "baseline-observations" / "speculative" / "records.jsonl").exists()
    launcher["check_remote_kernel_gate"](metadata["candidate"], archive)


@pytest.mark.parametrize("problem", ["gate_failed", "patch_text", "name", "stock_only"])
def test_candidate_rejects_unverified_kernel_evidence(launcher, kernel_gate, problem):
    root, _, parent, evidence = kernel_gate
    summary_path = evidence / "summary.json"
    summary = json.loads(summary_path.read_text())
    if problem == "gate_failed":
        summary["alignment_check"]["kernel_alignment_gate"] = "failed"
    elif problem == "patch_text":
        (evidence / "patch" / "candidate.py").write_bytes(b"# different change\n")
        summary["patch"]["patched_sha256"] = hashlib.sha256(b"# different change\n").hexdigest()
    elif problem == "name":
        summary["patch"]["name"] = "something-else"
    else:
        summary["patch"] = None
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="kernel gate"):
        launcher["candidate_metadata"](root, parent.name, "kernel-run")


def test_remote_kernel_gate_rejects_changed_volume_evidence(launcher, kernel_gate):
    root, archive, parent, evidence = kernel_gate
    metadata = launcher["candidate_metadata"](root, parent.name, "kernel-run")
    (evidence / "summary.json").write_text(
        json.dumps({"alignment_check": {"kernel_alignment_gate": "passed"}})
    )
    with pytest.raises(ValueError, match="differs from the reviewed evidence"):
        launcher["check_remote_kernel_gate"](metadata["candidate"], archive)


def test_candidate_mode_requires_kernel_gate_argument(launcher):
    with pytest.raises(ValueError, match="kernel-gate-run"):
        launcher["modal_main"](True, candidate_run="control")
    with pytest.raises(ValueError, match="candidate-run, --dump-run or --strict-candidate"):
        launcher["modal_main"](True, kernel_gate_run="kernel")
    with pytest.raises(ValueError, match="mutually exclusive"):
        launcher["modal_main"](True, logprob_run="a", candidate_run="b", kernel_gate_run="c")


def test_dump_metadata_declares_fixture_layers_and_control(launcher, observed_diagnostic):
    root, archive, original, parent = observed_diagnostic
    (parent / "inputs.json").write_text(
        json.dumps(
            {
                "requests": [
                    {"request_id": "work.thinking-true"},
                    {"request_id": "short.thinking-false"},
                ]
            }
        )
    )
    (original / "inputs.json").write_bytes((parent / "inputs.json").read_bytes())
    status = json.loads((parent / "status.json").read_text())
    status["diagnostic"] = launcher["diagnostic_metadata"](root, original.name)
    (parent / "status.json").write_text(json.dumps(status))
    metadata = launcher["dump_metadata"](root, parent.name, "work.thinking-true", (0, 1, 63))
    assert metadata["observation_mode"] == "dump_control"
    assert metadata["dump"]["fixture"] == "work.thinking-true"
    assert metadata["dump"]["layers"] == [0, 1, 63]
    assert metadata["dump"]["phases"] == ["target-before", "speculative"]
    destination = root / "dump-run"
    destination.mkdir()
    launcher["copy_diagnostic_inputs"](metadata, destination, archive)
    assert (destination / "baseline-observations" / "speculative" / "records.jsonl").exists()
    with pytest.raises(ValueError, match="exactly one frozen request"):
        launcher["dump_metadata"](root, parent.name, "absent", (0,))
    with pytest.raises(ValueError, match="distinct nonnegative"):
        launcher["dump_metadata"](root, parent.name, "work.thinking-true", (0, 0))
    assert launcher["parse_layers"]("") == launcher["DEFAULT_DUMP_LAYERS"]
    assert launcher["parse_layers"]("3,5") == (3, 5)


def test_dump_mode_argument_coupling(launcher):
    with pytest.raises(ValueError, match="dump-fixture"):
        launcher["modal_main"](True, dump_run="control")
    with pytest.raises(ValueError, match="dump-fixture"):
        launcher["modal_main"](True, dump_layers="0,1")
    with pytest.raises(ValueError, match="mutually exclusive"):
        launcher["modal_main"](True, dump_run="a", dump_fixture="f", diagnose_run="b")


def test_patched_dump_declares_kernel_gated_candidate(launcher, kernel_gate):
    root, archive, parent, evidence = kernel_gate
    (parent / "inputs.json").write_text(
        json.dumps({"requests": [{"request_id": "work.thinking-true"}]})
    )
    original = (
        archive / json.loads((parent / "status.json").read_text())["diagnostic"]["parent_run_id"]
    )
    (original / "inputs.json").write_bytes((parent / "inputs.json").read_bytes())
    status = json.loads((parent / "status.json").read_text())
    status["diagnostic"] = launcher["diagnostic_metadata"](root, original.name)
    (parent / "status.json").write_text(json.dumps(status))
    stock = launcher["dump_metadata"](root, parent.name, "work.thinking-true", (0,))
    assert "candidate" not in stock and stock["dump"]["verification_beta_patch"] is False
    patched = launcher["dump_metadata"](root, parent.name, "work.thinking-true", (0,), "kernel-run")
    assert patched["candidate"]["kernel_alignment_gate"] == "passed"
    assert patched["dump"]["verification_beta_patch"] is True


def write_norm_gate(archive, cases):
    evidence = archive / "norm-run" / "evidence"
    evidence.mkdir(parents=True)
    (evidence / "summary.json").write_text(
        json.dumps({"status": "diagnostic_collection_complete", "cases": cases})
    )
    return evidence


def norm_case(**changes):
    case = {
        "inputs_x_equal": True,
        "inputs_z_equal": True,
        "replay_decode_vs_recorded_decode": 0,
        "replay_verify_vs_recorded_verify": 0,
        "replay_verify_rows1_row_vs_replay_decode": 0,
        "replay_verify_row_vs_replay_decode": 1,
    }
    case.update(changes)
    return case


def test_candidate_accepts_norm_gate_evidence(launcher, kernel_gate):
    root, archive, parent, _ = kernel_gate
    write_norm_gate(archive, [norm_case(), norm_case(replay_verify_row_vs_replay_decode=0)])
    metadata = launcher["candidate_metadata"](root, parent.name, "kernel-run", "norm-run")
    assert metadata["candidate"]["norm"]["norm_gate_run_id"] == "norm-run"
    assert metadata["candidate"]["norm"]["full_model_validated"] is False


@pytest.mark.parametrize(
    "change",
    [
        {"inputs_z_equal": False},
        {"replay_verify_vs_recorded_verify": 1},
        {"replay_verify_rows1_row_vs_replay_decode": 1},
        {"replay_verify_row_vs_replay_decode": 0},
    ],
)
def test_candidate_rejects_unsupportive_norm_evidence(launcher, kernel_gate, change):
    root, archive, parent, _ = kernel_gate
    write_norm_gate(archive, [norm_case(**change)])
    with pytest.raises(ValueError, match="norm gate run"):
        launcher["candidate_metadata"](root, parent.name, "kernel-run", "norm-run")


def test_norm_gate_requires_candidate_mode(launcher):
    with pytest.raises(ValueError, match="norm-gate-run requires"):
        launcher["modal_main"](True, norm_gate_run="norm")
    with pytest.raises(ValueError, match="dump-run"):
        launcher["modal_main"](True, norm_gate_run="norm")


def test_strict_candidate_argument_rules(launcher):
    with pytest.raises(ValueError, match="strict-candidate requires --kernel-gate-run"):
        launcher["modal_main"](True, strict_candidate=True)
    with pytest.raises(ValueError, match="strict gate only"):
        launcher["modal_main"](
            True, strict_candidate=True, kernel_gate_run="k", dump_run="d", dump_fixture="f"
        )


def test_strict_candidate_cannot_be_a_diagnostic(launcher):
    with pytest.raises(ValueError, match="cannot also be a diagnostic"):
        launcher["run_remote"](
            {"run_id": "x", "strict_candidate": {}, "diagnostic": {}}, True, None
        )


def test_dump_with_both_patches_declares_norm_and_requires_beta(launcher, kernel_gate):
    root, archive, parent, _ = kernel_gate
    write_norm_gate(archive, [norm_case()])
    (parent / "inputs.json").write_text(
        json.dumps({"requests": [{"request_id": "work.thinking-true"}]})
    )
    original = (
        archive / json.loads((parent / "status.json").read_text())["diagnostic"]["parent_run_id"]
    )
    (original / "inputs.json").write_bytes((parent / "inputs.json").read_bytes())
    status = json.loads((parent / "status.json").read_text())
    status["diagnostic"] = launcher["diagnostic_metadata"](root, original.name)
    (parent / "status.json").write_text(json.dumps(status))
    both = launcher["dump_metadata"](
        root, parent.name, "work.thinking-true", (0,), "kernel-run", "norm-run"
    )
    assert both["candidate"]["norm"]["norm_gate_run_id"] == "norm-run"
    assert both["dump"]["gated_norm_rows_patch"] is True
    with pytest.raises(ValueError, match="also requires the kernel-gated beta"):
        launcher["dump_metadata"](root, parent.name, "work.thinking-true", (0,), "", "norm-run")
