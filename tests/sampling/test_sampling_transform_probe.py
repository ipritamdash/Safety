"""Failure retention and native-control integrity for the transform diagnostic."""

import importlib.util
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def probe_module():
    path = Path("scripts/sampling_transform_probe.py")
    spec = importlib.util.spec_from_file_location("transform_probe_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_torch():
    return SimpleNamespace(
        manual_seed=lambda seed: None,
        cuda=SimpleNamespace(get_rng_state=lambda: Tensor([11, 12])),
        full=lambda *a, **kw: Tensor([1]),
        int32="int32",
        float32="float32",
    )


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape

    def cpu(self):
        return self

    def numpy(self):
        return self.values

    def expand(self, count, width):
        return self

    def contiguous(self):
        return self


def test_invalid_tokens_and_rng_are_retained_before_failure(tmp_path):
    probe = probe_module()
    fake = fake_torch()
    with pytest.raises(ValueError, match="invalid tokens or flags; artifacts saved"):
        probe.collect_native_draws(
            fake,
            lambda *a, **kw: (Tensor([99]), Tensor([True])),
            probabilities=Tensor([[0.7, 0.3]]),
            top_k=2,
            top_p=1.0,
            output=tmp_path / "chunks",
            seed=1,
        )
    with np.load(tmp_path / "chunks/000000000-tokens.npz") as data:
        np.testing.assert_array_equal(data["tokens"], [99])
    with np.load(tmp_path / "chunks/000000000-rng.npz") as data:
        np.testing.assert_array_equal(data["cuda_rng_state"], [11, 12])
    progress = json.loads((tmp_path / "chunks/progress.json").read_text())
    assert progress["status"] == "failed"
    assert progress["chunks"][0]["valid"] is False


def test_native_exception_keeps_prior_tokens_and_next_rng(tmp_path):
    probe = probe_module()
    fake = fake_torch()
    calls = 0

    def sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected kernel failure")
        return Tensor(np.zeros(4096, dtype=np.int32)), Tensor(np.ones(4096, dtype=bool))

    with pytest.raises(RuntimeError, match="injected kernel failure"):
        probe.collect_native_draws(
            fake,
            sample,
            probabilities=Tensor([[0.7, 0.3]]),
            top_k=2,
            top_p=1.0,
            output=tmp_path / "chunks",
            seed=1,
        )
    assert (tmp_path / "chunks/000000000-tokens.npz").exists()
    assert (tmp_path / "chunks/000004096-rng.npz").exists()
    progress = json.loads((tmp_path / "chunks/progress.json").read_text())
    assert progress["saved"] == 4096 and progress["status"] == "failed"
    assert progress["active_chunk"]["stage"] == "invoking"


def test_in_range_token_with_false_validity_is_retained_and_rejected(tmp_path):
    probe = probe_module()
    fake = fake_torch()
    values = np.zeros(4096, dtype=np.int32)
    flags = np.ones(4096, dtype=bool)
    flags[37] = False
    with pytest.raises(ValueError, match="invalid tokens or flags"):
        probe.collect_native_draws(
            fake,
            lambda *a, **kw: (Tensor(values), Tensor(flags)),
            probabilities=Tensor([[0.7, 0.3]]),
            top_k=2,
            top_p=0.9,
            output=tmp_path / "chunks",
            seed=1,
        )
    with np.load(tmp_path / "chunks/000000000-tokens.npz") as saved:
        assert saved["tokens"][37] == 0 and not saved["validity"][37]
    progress = json.loads((tmp_path / "chunks/progress.json").read_text())
    assert progress["status"] == "failed" and progress["saved"] == 0
    assert progress["chunks"][0]["false_validity_flags"] == 1


def test_dispatch_panel_covers_boundaries_width_and_ulp_neighbors():
    probe = probe_module()
    rows = [probe.inputs(case) for case in probe.dispatch_cases()]
    assert {r["vocabulary"] for r in rows} == {2047, 2048, 8192, 248320}
    for vocab in (2047, 2048, 8192, 248320):
        cutoff = {
            r["name"].rsplit("-", 1)[-1]: r["top_p"]
            for r in rows
            if r["vocabulary"] == vocab and "cutoff" in r["name"]
        }
        assert cutoff["low"] < cutoff["cutoff"] < cutoff["high"]
        assert not any(np.isnan(r["logits"]).any() for r in rows)


def summaries(tmp_path):
    for condition in ("stock", "candidate"):
        directory = tmp_path / condition
        case = directory / "a"
        case.mkdir(parents=True)
        (case / "chunks").mkdir()
        np.savez(case / "chunks/000000000-rng.npz", cuda_rng_state=np.array([11, 12]))
        (case / "case.json").write_text('{"top_p":0.95}')
        for file in ("inputs.npz", "prefilter-reference.npz", "native-capture.npz"):
            np.savez(case / file, values=np.array([0.7, 0.3]))
        for variant in ("dense", "sparse"):
            np.savez(case / (variant + ".npz"), probabilities=np.array([0.7, 0.3]))
        report = {
            "sources": {},
            "samples_per_case": 100,
            "familywise_alpha": 0.001,
            "frequency_cells": 2,
            "probability_tolerance": 2e-6,
            "native_filter_order": "joint",
            "packages": {},
            "cases": [{"name": "a", "seed": 1, "native_sampling_route": "flashinfer_joint"}],
            "flashinfer_wrapper_sha256": "abc",
            "native_callable_sources": {},
            "installed_cuda_sources": {},
            "resolved_call_options": {},
            "target_config_vocabulary": 248320,
            "target_config_source": "pinned",
            "candidate": {} if condition == "candidate" else None,
            "native_conformance_gate": "passed",
            "dflash_transform_parity_gate": "failed" if condition == "stock" else "passed",
        }
        (directory / "summary.json").write_text(json.dumps(report))


def test_stock_parity_failure_is_preserved_separately(tmp_path, capsys):
    launcher = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    summaries(tmp_path)
    result = launcher["summarize_transform_conditions"](tmp_path)
    assert result["conditions"]["stock"]["dflash_transform_parity_gate"] == "failed"
    assert result["conditions"]["candidate"]["dflash_transform_parity_gate"] == "passed"
    assert result["full_model_validated"] is False
    assert result["candidate_component_gate"] == "passed"


def test_candidate_parity_cannot_override_failed_native_conformance(tmp_path, capsys):
    launcher = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    summaries(tmp_path)
    path = tmp_path / "candidate/summary.json"
    report = json.loads(path.read_text())
    report["native_conformance_gate"] = "failed"
    path.write_text(json.dumps(report))
    result = launcher["summarize_transform_conditions"](tmp_path)
    assert result["candidate_component_gate"] == "failed"


@pytest.mark.parametrize(
    "changed", ["case.json", "inputs.npz", "prefilter-reference.npz", "native-capture.npz"]
)
def test_changed_native_control_blocks_candidate_inference(tmp_path, capsys, changed):
    launcher = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    summaries(tmp_path)
    path = tmp_path / "candidate/a" / changed
    if changed.endswith("json"):
        path.write_text('{"top_p":0.9}')
    else:
        np.savez(path, values=np.array([0.6, 0.4]))
    with pytest.raises(ValueError, match="differs"):
        launcher["summarize_transform_conditions"](tmp_path)
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("change", ["missing", "extra", "state", "seed", "route"])
def test_changed_rng_evidence_blocks_candidate_inference(tmp_path, capsys, change):
    launcher = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    summaries(tmp_path)
    path = tmp_path / "candidate/a/chunks/000000000-rng.npz"
    if change == "missing":
        path.unlink()
    elif change == "extra":
        np.savez(path.with_name("000000001-rng.npz"), cuda_rng_state=np.array([11, 12]))
    elif change == "state":
        np.savez(path, cuda_rng_state=np.array([11, 13]))
    else:
        report_path = tmp_path / "candidate/summary.json"
        report = json.loads(report_path.read_text())
        report["cases"][0]["seed" if change == "seed" else "native_sampling_route"] = 999
        report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="differs"):
        launcher["summarize_transform_conditions"](tmp_path)


@pytest.mark.parametrize(
    "file,key,values",
    [
        ("native-capture.npz", "values", [np.inf, np.inf]),
        ("sparse.npz", "probabilities", [0.7000001, 0.3, -1e-7]),
    ],
)
def test_invalid_saved_probabilities_block_aggregate_pass(tmp_path, capsys, file, key, values):
    launcher = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    summaries(tmp_path)
    for condition in ("stock", "candidate"):
        np.savez(tmp_path / condition / "a" / file, **{key: np.array(values)})
    with pytest.raises(ValueError, match="finite nonnegative normalized"):
        launcher["summarize_transform_conditions"](tmp_path)
