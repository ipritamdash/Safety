"""Fresh-interpreter tests: project imports must never precede preparation."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

BOOTSTRAP = Path(__file__).resolve().parents[3] / "ssd_campaign_bootstrap.py"
REVISION = "a" * 40


def inventory(root):
    return [
        {
            "path": p.relative_to(root).as_posix(),
            "size": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in sorted(root.rglob("*"))
        if p.is_file()
    ]


@pytest.fixture
def frozen(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "untrusted.py").write_text("raise RuntimeError('must not execute')")
    (source / ".git").mkdir()
    (source / ".git" / "HEAD").write_text("pinned git metadata")
    document = {
        "source": {"safety": {"root": str(source), "files": inventory(source)}},
        "models": {},
    }
    for role in ("base", "drafter"):
        root = tmp_path / role / "snapshots" / REVISION
        root.mkdir(parents=True)
        (root / "config.json").write_text("{}")
        (root / "weights.safetensors").write_bytes(b"fixture only")
        document["models"][role] = {
            "root": str(root),
            "destination": str(tmp_path / "private" / role / "snapshots" / REVISION),
            "revision": REVISION,
            "files": inventory(root),
        }
    return document


def run_bootstrap(tmp_path, document, before="", after="", digest=None, extra_args=""):
    raw = json.dumps(document)
    (tmp_path / "document.json").write_text(raw)
    checksum = digest or hashlib.sha256(raw.encode()).hexdigest()
    code = f"""
import importlib.util, pathlib, sys, json
spec = importlib.util.spec_from_file_location('ssd_campaign_bootstrap', {str(BOOTSTRAP)!r})
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)
class RejectProjectImport:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'specdec_robustness' or fullname.startswith('specdec_robustness.'):
            raise AssertionError('bootstrap imported project')
sys.meta_path.insert(0, RejectProjectImport())
{before}
result = bootstrap.prepare_runtime(
    pathlib.Path({str(tmp_path / "document.json")!r}).read_text(),
    {checksum!r}, {str(tmp_path / "evidence")!r},
    {extra_args}
)
{after}
print(json.dumps(result))
"""
    return subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)


def test_preparation_without_project_imports_preserves_source_and_git(tmp_path, frozen):
    result = run_bootstrap(tmp_path, frozen)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["status"] == "preparation_complete"
    assert receipt["identity_authenticated"] is False
    assert receipt["deadline_monotonic"] - receipt["started_monotonic"] == 2400
    assert receipt["elapsed_seconds"] >= 0
    for model in frozen["models"].values():
        destination = Path(model["destination"])
        assert inventory(destination) == model["files"]
        assert destination.stat().st_mode & 0o222 == 0
    source = Path(frozen["source"]["safety"]["root"])
    assert (source / ".git" / "HEAD").read_text() == "pinned git metadata"
    assert inventory(source) == frozen["source"]["safety"]["files"]


@pytest.mark.parametrize(
    "mutation",
    [
        "source_corrupt",
        "source_extra",
        "source_symlink",
        "model_corrupt",
        "model_symlink",
        "existing_destination",
        "traversal",
        "bad_revision",
        "wrong_hash",
    ],
)
def test_fail_closed_and_preserve_evidence(tmp_path, frozen, mutation):
    source = Path(frozen["source"]["safety"]["root"])
    model = frozen["models"]["base"]
    weight = Path(model["root"]) / "weights.safetensors"
    if mutation == "source_corrupt":
        (source / "untrusted.py").write_text("changed")
    elif mutation == "source_extra":
        (source / "unexpected.py").write_text("extra")
    elif mutation == "source_symlink":
        (source / "link").symlink_to(source / "untrusted.py")
    elif mutation == "model_corrupt":
        weight.write_bytes(b"wrong")
    elif mutation == "model_symlink":
        weight.unlink()
        weight.symlink_to(source / "untrusted.py")
    elif mutation == "existing_destination":
        Path(model["destination"]).mkdir(parents=True)
    elif mutation == "traversal":
        model["files"][0]["path"] = "../config.json"
    elif mutation == "bad_revision":
        model["revision"] = "main"
    result = run_bootstrap(tmp_path, frozen, digest="0" * 64 if mutation == "wrong_hash" else None)
    assert result.returncode != 0
    failure = json.loads((tmp_path / "evidence" / "bootstrap_failure.json").read_text())
    assert failure["status"] == "failed"
    assert (tmp_path / "evidence" / "bootstrap_started.json").is_file()
    assert not (tmp_path / "evidence" / "bootstrap_prepared.json").exists()


def test_preloaded_project_is_rejected(tmp_path, frozen):
    result = run_bootstrap(tmp_path, frozen, before="sys.modules['specdec_robustness'] = object()")
    assert result.returncode != 0
    assert "project imported before" in result.stderr


@pytest.mark.parametrize(
    "module",
    [
        "utils",
        "utils.speculative_safeDecoding",
        "utils.string_utils",
        "fastchat",
        "fastchat.conversation",
        "transformers",
    ],
)
def test_preloaded_decoding_dependency_is_rejected(tmp_path, frozen, module):
    result = run_bootstrap(tmp_path, frozen, before=f"sys.modules[{module!r}] = object()")
    assert result.returncode != 0
    assert "project imported before" in result.stderr


@pytest.mark.parametrize("which", ["source", "base", "drafter"])
def test_evidence_cannot_overlap_frozen_input(tmp_path, frozen, which):
    root = (
        frozen["source"]["safety"]["root"] if which == "source" else frozen["models"][which]["root"]
    )
    raw = json.dumps(frozen)
    code = f"""
import importlib.util
spec = importlib.util.spec_from_file_location('ssd_campaign_bootstrap', {str(BOOTSTRAP)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.prepare_runtime(
    {raw!r},
    {hashlib.sha256(raw.encode()).hexdigest()!r},
    {str(Path(root) / "evidence")!r},
)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "overlaps frozen input" in result.stderr
    assert not (Path(root) / "evidence").exists()


def test_input_root_symlink_cannot_hide_evidence_overlap(tmp_path, frozen):
    source = Path(frozen["source"]["safety"]["root"])
    alias = tmp_path / "source-alias"
    alias.symlink_to(source, target_is_directory=True)
    frozen["source"]["safety"]["root"] = str(alias)
    raw = json.dumps(frozen)
    code = f"""
import importlib.util
spec = importlib.util.spec_from_file_location('ssd_campaign_bootstrap', {str(BOOTSTRAP)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.prepare_runtime(
    {raw!r},
    {hashlib.sha256(raw.encode()).hexdigest()!r},
    {str(source / "evidence")!r},
)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "overlaps frozen input" in result.stderr
    assert not (source / "evidence").exists()


def test_staging_counts_against_same_deadline(tmp_path, frozen):
    result = run_bootstrap(
        tmp_path,
        frozen,
        before="""
clock = [0.0]
bootstrap.time.monotonic = lambda: clock[0]
original = bootstrap._verify_or_copy
def slow_stage(*args, **kwargs):
    result = original(*args, **kwargs)
    if len(args) == 5:
        clock[0] = 2400.0
    return result
bootstrap._verify_or_copy = slow_stage
""",
    )
    assert result.returncode != 0
    failure = json.loads((tmp_path / "evidence" / "bootstrap_failure.json").read_text())
    assert failure["error_type"] == "TimeoutError"
    assert failure["elapsed_seconds"] == 2400
    assert Path(frozen["models"]["base"]["destination"]).exists()
    assert not Path(frozen["models"]["drafter"]["destination"]).exists()


def test_bootstrap_counts_caller_work_before_preparation(tmp_path, frozen):
    result = run_bootstrap(
        tmp_path,
        frozen,
        before="bootstrap.time.monotonic = lambda: 100.0",
        extra_args="work_seconds=90, started_monotonic=0.0",
    )
    assert result.returncode != 0
    failure = json.loads((tmp_path / "evidence" / "bootstrap_failure.json").read_text())
    assert failure["error_type"] == "TimeoutError"
    assert failure["elapsed_seconds"] == 100.0
    assert not Path(frozen["models"]["base"]["destination"]).exists()


def test_failed_staging_cannot_resume_or_overwrite_evidence(tmp_path, frozen):
    Path(frozen["models"]["base"]["root"], "weights.safetensors").write_bytes(b"bad")
    first = run_bootstrap(tmp_path, frozen)
    failure = (tmp_path / "evidence" / "bootstrap_failure.json").read_bytes()
    second = run_bootstrap(tmp_path, frozen)
    assert first.returncode != 0 and second.returncode != 0
    assert (tmp_path / "evidence" / "bootstrap_failure.json").read_bytes() == failure


@pytest.mark.parametrize("overlap", ["source", "other_destination"])
def test_staging_cannot_mutate_verified_source_or_share_destination(tmp_path, frozen, overlap):
    if overlap == "source":
        root = Path(frozen["source"]["safety"]["root"])
        frozen["models"]["base"]["destination"] = str(root / "snapshots" / REVISION)
    else:
        frozen["models"]["drafter"]["destination"] = frozen["models"]["base"]["destination"]
    result = run_bootstrap(tmp_path, frozen)
    assert result.returncode != 0
    assert "overlaps" in result.stderr
    for model in frozen["models"].values():
        assert not Path(model["destination"]).exists()


def test_failure_evidence_write_error_keeps_original_error_and_started_record(tmp_path, frozen):
    result = run_bootstrap(
        tmp_path,
        frozen,
        digest="0" * 64,
        before="""
original_write = bootstrap._write
def fail_failure_write(path, value):
    if path.name == 'bootstrap_failure.json':
        raise OSError('fixture storage failure')
    return original_write(path, value)
bootstrap._write = fail_failure_write
""",
    )
    assert result.returncode != 0
    assert "document hash mismatch" in result.stderr
    assert "fixture storage failure" not in result.stderr
    assert (tmp_path / "evidence" / "bootstrap_started.json").exists()
