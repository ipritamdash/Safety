"""Actual standalone worker boundary in isolated fresh Python interpreters."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def fixture_document(tmp_path):
    document = {"source": {}, "models": {}}
    for role in ("source", "base", "drafter"):
        revision = "a" * 40
        root = tmp_path / role / "snapshots" / revision
        root.mkdir(parents=True)
        data = b"fixture bytes only"
        (root / "fixture").write_bytes(data)
        entry = {
            "root": str(root),
            "files": [
                {"path": "fixture", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            ],
        }
        if role == "source":
            document["source"]["safety"] = entry
        else:
            entry.update(
                revision=revision,
                destination=str(tmp_path / "private" / role / "snapshots" / revision),
            )
            document["models"][role] = entry
    return json.dumps(document)


def run_worker(tmp_path, *, before="", wrong_hash=False, seconds="2400"):
    raw = fixture_document(tmp_path)
    checksum = "0" * 64 if wrong_hash else hashlib.sha256(raw.encode()).hexdigest()
    code = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
class RejectUnsafeImport:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'specdec_robustness', 'utils', 'fastchat',
                                     'transformers', 'torch', 'modal'}}:
            raise AssertionError('unsafe import: ' + fullname)
sys.meta_path.insert(0, RejectUnsafeImport())
import ssd_campaign_worker
{before}
ssd_campaign_worker.preparation_only_worker({raw!r}, {checksum!r},
                                   {str(tmp_path / "evidence")!r}, {seconds})
"""
    return subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)


def test_prepared_worker_stops_before_project_import_and_retains_blocker(tmp_path):
    result = run_worker(tmp_path)
    assert result.returncode != 0
    assert "ProductionWiringUnavailable" in result.stderr
    assert "unsafe import" not in result.stderr
    evidence = tmp_path / "evidence"
    prepared = json.loads((evidence / "bootstrap_prepared.json").read_text())
    failure = json.loads((evidence / "worker_failure.json").read_text())
    assert failure["status"] == "blocked"
    for field in ("started_monotonic", "deadline_monotonic", "document_sha256"):
        assert failure[field] == prepared[field]
    assert failure["campaign_started"] is False
    assert failure["identity_authenticated"] is False
    assert failure["remote_commit_verified"] is False
    assert failure["elapsed_seconds"] >= prepared["elapsed_seconds"]


@pytest.mark.parametrize("module", ["specdec_robustness", "utils", "fastchat", "transformers"])
def test_bootstrap_guard_runs_through_worker(tmp_path, module):
    result = run_worker(tmp_path, before=f"sys.modules[{module!r}] = object()")
    assert result.returncode != 0
    failure = json.loads((tmp_path / "evidence" / "bootstrap_failure.json").read_text())
    assert "project imported before" in failure["error"]
    assert not (tmp_path / "evidence" / "bootstrap_prepared.json").exists()
    assert not (tmp_path / "evidence" / "worker_failure.json").exists()


def test_digest_failure_retains_bootstrap_failure(tmp_path):
    result = run_worker(tmp_path, wrong_hash=True)
    assert result.returncode != 0
    failure = json.loads((tmp_path / "evidence" / "bootstrap_failure.json").read_text())
    assert "document hash mismatch" in failure["error"]
    assert not (tmp_path / "evidence" / "worker_failure.json").exists()


@pytest.mark.parametrize("seconds", ["True", "2400.0", "object()"])
def test_only_plain_integer_budget_accepted(tmp_path, seconds):
    result = run_worker(tmp_path, seconds=seconds)
    assert "plain str/str/str/int primitives" in result.stderr
    assert not (tmp_path / "evidence").exists()
