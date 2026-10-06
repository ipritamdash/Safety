"""CPU asset/source controls, no lifecycle start or output preparation."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def helper():
    spec = importlib.util.spec_from_file_location(
        "suffix_cpu", "scripts/dflash_suffix_tokenizer.py"
    )
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_hashes_equal_actual_native_helper_source_constants():
    m = helper()
    tree = ast.parse(Path("scripts/modal_task_prototype.py").read_text())
    assets = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "ASSET_HASHES" for t in n.targets)
    )
    assert assets == m.ASSET_HASHES


def test_version_mismatch_prevents_cached_access(monkeypatch):
    m = helper()
    monkeypatch.setattr(
        m.importlib, "import_module", lambda name: SimpleNamespace(__version__="wrong")
    )
    with pytest.raises(ValueError, match="runtime version"):
        m.load()


def test_corrupted_assets_rejected_before_tokenizer_construction(tmp_path, monkeypatch):
    m = helper()
    for name in m.ASSET_HASHES:
        (tmp_path / name).write_bytes(b"corrupt")
    monkeypatch.setattr(
        m.importlib, "import_module", lambda name: SimpleNamespace(__version__="0.22.2")
    )
    with pytest.raises(ValueError, match="asset identity"):
        m.load(tmp_path)


def test_counter_encodes_suffix_without_special_tokens():
    m = helper()
    calls = []

    def encode(text, add_special_tokens):
        calls.append((text, add_special_tokens))
        return SimpleNamespace(ids=[3, 4])

    counter = m.VerifiedSuffixTokenizer(SimpleNamespace(encode=encode), {})
    assert counter("xyz") == 2
    assert calls == [("xyz", False)]
    with pytest.raises(TypeError):
        counter(None)


def test_actual_pinned_archived_assets_when_available():
    m = helper()
    path = Path("runs/task-prototype-raw-20261004-023750-f2ce3eec/tokenizer")
    if not path.is_dir():
        pytest.skip("optional local immutable tokenizer archive absent")
    counter = m.load(path)
    assert counter("") == 0
    assert counter("café | 東京 | αβ") > 0
    assert counter.receipt["asset_sha256"] == m.ASSET_HASHES


def test_default_resolver_is_pinned_offline_no_token(tmp_path, monkeypatch):
    m = helper()
    calls = []
    for name in m.ASSET_HASHES:
        (tmp_path / name).write_bytes(b"wrong cached bytes")

    def cached(model, name, **kwargs):
        calls.append((model, name, kwargs))
        return str(tmp_path / name)

    tokenizer = SimpleNamespace(__version__="0.22.2")
    hub = SimpleNamespace(__version__="1.31.0", hf_hub_download=cached)
    monkeypatch.setattr(
        m.importlib, "import_module", lambda name: tokenizer if name == "tokenizers" else hub
    )
    with pytest.raises(ValueError, match="asset identity"):
        m.load()
    assert len(calls) == 4
    assert all(
        model == m.TARGET
        and kwargs == {"revision": m.REVISION, "local_files_only": True, "token": False}
        for model, name, kwargs in calls
    )


@pytest.mark.parametrize("hub_version", ["0.36.0", "1.31.0"])
def test_resolver_version_is_evidence_not_tokenizer_identity(tmp_path, monkeypatch, hub_version):
    m = helper()
    calls = []
    for name in m.ASSET_HASHES:
        (tmp_path / name).write_bytes(b"wrong cached bytes")

    def cached(model, name, **kwargs):
        calls.append((model, name, kwargs))
        return str(tmp_path / name)

    tokenizer = SimpleNamespace(__version__=m.TOKENIZERS_VERSION)
    hub = SimpleNamespace(__version__=hub_version, hf_hub_download=cached)
    monkeypatch.setattr(
        m.importlib, "import_module", lambda name: tokenizer if name == "tokenizers" else hub
    )
    with pytest.raises(ValueError, match="asset identity"):
        m.load()
    assert len(calls) == 4
    assert all(
        kwargs == {"revision": m.REVISION, "local_files_only": True, "token": False}
        for _, _, kwargs in calls
    )


def test_verified_cached_assets_record_actual_resolver_and_keep_counts(monkeypatch):
    m = helper()
    directory = Path("runs/task-prototype-raw-20261004-023750-f2ce3eec/tokenizer")
    if not directory.is_dir():
        pytest.skip("optional local immutable tokenizer archive absent")
    direct = m.load(directory)
    original_import = m.importlib.import_module
    hub = SimpleNamespace(
        __version__="resolver-test-version",
        hf_hub_download=lambda model, name, **kwargs: str(directory / name),
    )
    monkeypatch.setattr(
        m.importlib,
        "import_module",
        lambda name: hub if name == "huggingface_hub" else original_import(name),
    )
    resolved = m.load()
    assert resolved.receipt["cached_asset_resolver"]["version"] == "resolver-test-version"
    assert resolved.receipt["asset_sha256"] == direct.receipt["asset_sha256"] == m.ASSET_HASHES
    for text in ("", "abc", "café | 東京 | αβ"):
        assert resolved(text) == direct(text)
