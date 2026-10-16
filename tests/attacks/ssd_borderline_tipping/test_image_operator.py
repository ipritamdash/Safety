"""Offline operator persistence, staging and permanent-claim safety checks."""

import base64
import hashlib
import json

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.image_operator import (
    claim_operation,
    load_prepared,
    main,
    prepare_sources,
)
from specdec_robustness.attacks.ssd_borderline_tipping.image_recipe import ENTRY_FILES


def test_binary_evidence_is_durable_and_never_overwritten(tmp_path):
    persist = claim_operation(tmp_path, "attempt-1", "discover")
    raw = b"\x00\xffprovider"
    persist("creation", {"protobuf": raw})
    retained = json.loads((persist.directory / "creation.json").read_text())["protobuf"]
    assert base64.b64decode(retained["data"]) == raw
    assert retained["sha256"] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(FileExistsError):
        persist("creation", {"replacement": True})
    with pytest.raises(FileExistsError):
        claim_operation(tmp_path, "attempt-1", "discover")


def make_sources(tmp_path):
    roots = {}
    for role in ("entry", "project", "ssd", "data"):
        root = tmp_path / role
        root.mkdir()
        names = ENTRY_FILES if role == "entry" else {"source.py", ".hidden-input"}
        for name in names:
            (root / name).write_text(name)
        roots[role + "_root"] = root
    return roots


def test_staging_freezes_hidden_files_and_detects_later_tampering(tmp_path):
    sources = make_sources(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    persist = claim_operation(state, "prep", "prepare")
    prepare_sources(persist, **sources)
    receipt = persist.directory / "preparation.json"
    trees = load_prepared(receipt)
    assert ".hidden-input" in {item.path for item in trees["ssd"].files}
    staged = trees["project"].local_root / "source.py"
    assert staged.stat().st_mode & 0o222 == 0
    # Owner can override chmod: receipt hashes, rather than chmod, enforce bytes.
    staged.chmod(0o644)
    staged.write_text("tampered")
    with pytest.raises(ValueError, match="source bytes"):
        load_prepared(receipt)


def test_symlink_source_rejected_and_claim_preserved(tmp_path):
    sources = make_sources(tmp_path)
    (sources["ssd_root"] / "link").symlink_to("source.py")
    state = tmp_path / "state"
    state.mkdir()
    persist = claim_operation(state, "failed-prep", "prepare")
    with pytest.raises(ValueError, match="symlinks"):
        prepare_sources(persist, **sources)
    assert (persist.directory / "local-operation.json").exists()
    assert not (persist.directory / "preparation.json").exists()


def test_staging_preserves_tracked_executable_bits(tmp_path):
    import subprocess

    sources = make_sources(tmp_path)
    root = sources["ssd_root"]
    (root / "source.py").chmod(0o755)
    subprocess.run(["git", "init", str(root)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Test", "-c",
         "user.email=test@example.invalid", "commit", "-m", "fixture"],
        check=True, capture_output=True,
    )
    state = tmp_path / "state"
    state.mkdir()
    persist = claim_operation(state, "git-prep", "prepare")
    prepare_sources(persist, **sources)
    staged = persist.directory / "staged" / "ssd"
    result = subprocess.run(
        ["git", "-C", str(staged), "status", "--porcelain"],
        check=True, capture_output=True, text=True,
    )
    assert result.stdout == ""
    assert (staged / "source.py").stat().st_mode & 0o111


def test_cli_prepare_runs_without_modal_or_provider_access(tmp_path, monkeypatch):
    import socket

    def forbidden(*args, **kwargs):
        raise AssertionError("preparation must not access network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    sources = make_sources(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    argv = ["--action", "prepare", "--state-root", str(state), "--operation-id", "cli-prep"]
    for role, root in sources.items():
        argv.extend(["--" + role.replace("_", "-"), str(root)])
    assert main(argv) == 0
    assert (state / "cli-prep" / "preparation.json").exists()


def test_operator_publishes_terminal_denial_before_any_image_action(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import modal.client
    import modal.config

    from specdec_robustness.attacks.ssd_borderline_tipping import image_operator as subject
    from specdec_robustness.attacks.ssd_borderline_tipping import modal_admission
    from specdec_robustness.attacks.ssd_borderline_tipping.image_claims import (
        reconciled_no_allocation,
    )

    class Client:
        def __init__(self, *args):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class Admission:
        def __init__(self, **kwargs):
            pass

        async def __call__(self, *args):
            raise modal_admission.AdmissionBlocked(
                {"reserved_usd": 0, "blockers": ["unknown credits"]}
            )

    monkeypatch.setattr(modal.client, "_Client", Client)
    monkeypatch.setattr(modal.config, "config_profiles", lambda: ["allowed"])
    monkeypatch.setattr(
        modal.config,
        "Config",
        lambda: SimpleNamespace(
            get=lambda key, *args, **kwargs: (
                "https://api.modal.com" if key == "server_url" else "test"
            )
        ),
    )
    monkeypatch.setattr(modal_admission, "LiveModalAdmission", Admission)
    monkeypatch.setattr(subject, "load_prepared", lambda path: {})
    monkeypatch.setattr(subject, "inventory_discovery_request", lambda **kwargs: {})

    def forbidden(*args, **kwargs):
        raise AssertionError("image action after admission denial")

    monkeypatch.setattr(subject, "build_native_candidate_image", forbidden)
    monkeypatch.setattr(subject, "run_cpu_qualification", forbidden)
    evidence = claim_operation(tmp_path, "operator-denied", "discover")
    args = SimpleNamespace(
        profile="allowed",
        workspace="allowed-workspace",
        prepared=None,
        state_root=tmp_path,
        operation_id="operator-denied",
        action="discover",
    )
    result = asyncio.run(subject.operate(args, evidence))
    assert result["status"] == "blocked"
    assert reconciled_no_allocation(evidence.directory)
    assert not (evidence.directory / "allocation-intent.json").exists()
