"""Source/protocol guards; actual Torch execution is explicitly optional."""

import ast
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def probe():
    spec = importlib.util.spec_from_file_location(
        "cactus_sequence_cpu", "scripts/cactus_sequence_probe.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_panel_normalized_selectable_and_matched_delta_pair():
    m = probe()
    assert len(m.preflight()["manifest"]["cases"]) == 9
    assert len(m.uniform_controls()) == 3
    for case in m.cases():
        q, p = np.array(case["target"]), np.array(case["draft"])
        assert np.all(q >= 0) and np.all(p >= 0)
        assert np.array_equal(q.sum(-1), np.ones(q.shape[:2]))
        assert np.array_equal(p.sum(-1), np.ones(p.shape[:2]))
        ids = np.array(case["candidates"])[..., None]
        assert np.all(np.take_along_axis(p, ids, -1) > 0)
        assert len(case["seeds"]) == len(case["target"])
    strict, relaxed = m.cases()[-2:]
    assert strict["delta"] == 0 and relaxed["delta"] == 0.02
    assert {k: v for k, v in strict.items() if k not in {"id", "delta"}} == {
        k: v for k, v in relaxed.items() if k not in {"id", "delta"}
    }


@pytest.mark.parametrize("name", ["vllm_base", "vllm_rejection", "cactus", "cactus_wrapper"])
def test_original_source_drift_fails_before_compile(name):
    m = probe()
    buffers = m.source_buffers()
    buffers[name] += b"\n"
    with pytest.raises(ValueError, match="pinned original source differs"):
        m.original_namespace(object(), buffers, [])


def test_source_class_inheritance_and_undecorated_original_multinomial_body():
    m = probe()
    ns = m.original_namespace(
        SimpleNamespace(nn=SimpleNamespace(Module=object)), m.source_buffers(), []
    )
    assert ns["CactusRejectionSampler"].__mro__[1:4] == (
        ns["WrappedRejectionSampler"],
        ns["RejectionSampler"],
        ns["SpecDecodeStochasticBaseSampler"],
    )
    assert ns["_multinomial"].__name__ == "_multinomial"
    assert ns["_multinomial"].__code__.co_filename == m.SOURCE_PINS["vllm_rejection"][0]
    tree = ast.parse(m.source_buffers()["vllm_rejection"])
    original = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_multinomial"
    )
    assert len(original.decorator_list) == 1
    assert "torch.compile" in ast.unparse(original.decorator_list[0])


def test_list_oracle_masks_later_true_values_and_counts_them_separately():
    m = probe()
    expected = m.output_oracle(
        [[True, False, True], [True, True, True]],
        [[4, 3, 4], [0, 0, 0]],
        [[0, 1, 2], [0, 1, 2]],
        [[4], [4]],
    )
    assert expected["output"] == [[0, 3, -1, -1], [0, 1, 2, 4]]
    assert expected["causal_accepted"] == 4
    assert expected["source_accepted_counter"] == 5
    assert expected["emitted"] == 6 and expected["draft"] == 6


def test_independent_coin_boundary_uses_strict_less_than():
    m = probe()
    case = dict(
        target=[[[0.25, 0.75], [0.25, 0.75]]], draft=[[[0.5, 0.5]]], candidates=[[0]], delta=0
    )
    assert m.independent_acceptance(case, [[0.5]]).tolist() == [[False]]
    assert m.independent_acceptance(case, [[np.nextafter(0.5, 0.0)]]).tolist() == [[True]]


def test_missing_torch_failure_retained_and_exclusive_output(tmp_path, monkeypatch):
    m = probe()
    primary = ModuleNotFoundError("pinned Torch unavailable")

    def unavailable(name):
        raise primary

    monkeypatch.setattr(m.importlib, "import_module", unavailable)
    out = tmp_path / "partial"
    with pytest.raises(ModuleNotFoundError) as caught:
        m.run(out)
    assert caught.value is primary
    assert json.loads((out / "report.json").read_text())["status"] == "failed"
    assert len(list((out / "source").glob("*.txt"))) == 4
    with pytest.raises(FileExistsError):
        m.run(out)


def test_primary_preserved_when_secondary_evidence_write_fails():
    m = probe()
    primary = RuntimeError("native failed")

    def failed():
        raise OSError("disk failed")

    m.preserve(primary, failed)
    with pytest.raises(OSError, match="disk failed"):
        m.preserve(None, failed)
    if hasattr(primary, "__notes__"):
        assert "disk failed" in primary.__notes__[0]


def test_expired_deadline_prevents_native_import(tmp_path, monkeypatch):
    m = probe()
    ticks = iter([1.0, 3.0])
    monkeypatch.setattr(m.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(m.importlib, "import_module", lambda name: pytest.fail("native import"))
    with pytest.raises(TimeoutError, match="before Torch import"):
        m.run(tmp_path / "expired", work_seconds=1.0)
    assert json.loads((tmp_path / "expired/report.json").read_text())["status"] == "failed"


def test_source_snapshot_before_guard_and_no_reopen(tmp_path, monkeypatch):
    m = probe()
    original = Path.read_bytes
    reads = {}

    def guarded(path):
        for _, (rel, _) in m.SOURCE_PINS.items():
            if path == m.ROOT / rel:
                reads[path] = reads.get(path, 0) + 1
                assert reads[path] == 1
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    monkeypatch.setattr(
        m.importlib, "import_module", lambda name: (_ for _ in ()).throw(ModuleNotFoundError())
    )
    with pytest.raises(ModuleNotFoundError):
        m.run(tmp_path / "once")
    assert len(reads) == 4


def test_isolated_preflight_imports_no_native_packages(tmp_path):
    m = probe()
    (tmp_path / "scripts").mkdir()
    shutil.copyfile(
        "scripts/cactus_sequence_probe.py", tmp_path / "scripts/cactus_sequence_probe.py"
    )
    for _, (rel, _) in m.SOURCE_PINS.items():
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(m.ROOT / rel, dest)
    program = """
import importlib.abc, runpy, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'torch','vllm','cactus','modal','transformers'}:
   raise AssertionError('native import '+fullname)
sys.meta_path.insert(0,Block())
sys.argv=['cactus_sequence_probe.py','--preflight']
runpy.run_path('scripts/cactus_sequence_probe.py',run_name='__main__')
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", program],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["case_manifest_sha256"] == m.CASE_MANIFEST_SHA256


def actual_torch():
    torch = pytest.importorskip("torch", reason="native sequence CPU stage needs actual Torch")
    if torch.__version__.split("+")[0] != "2.5.1":
        pytest.skip("actual pinned Torch2.5.1 unavailable")
    return torch


def test_actual_native_sequence_panel_optional(tmp_path):
    torch = actual_torch()
    m = probe()
    before = torch.get_rng_state().clone()
    report = m.run(tmp_path / "native")
    assert report["status"] == "sequence_operator_collection_complete"
    assert len(report["cases"]) == 9 and len(report["uniform_controls"]) == 3
    assert report["numeric_equal"] is True
    assert torch.equal(before, torch.get_rng_state())
    first = report["cases"][1]
    assert first["expectation"]["causal_accepted"] == 0
    assert first["expectation"]["source_accepted_counter"] == 2
    with np.load(tmp_path / "native/first_reject_0/after.npz") as z:
        assert z["output"].tolist() == [[3, -1, -1, -1]]


def test_actual_native_failure_restores_bindings_and_retains_primary_optional(
    tmp_path, monkeypatch
):
    torch = actual_torch()
    m = probe()
    ns = m.original_namespace(torch, m.source_buffers(), [])
    primary = RuntimeError("native exponential failure")

    def failure(*args, **kwargs):
        raise primary

    ns["_multinomial"] = failure
    original_torch, original_solve = ns["torch"], ns["solve_constraint"]
    original_write = m.write_json

    def fail_events(path, value):
        if path.name == "events.json":
            raise OSError("event storage failed")
        original_write(path, value)

    monkeypatch.setattr(m, "write_json", fail_events)
    with pytest.raises(RuntimeError) as caught:
        m.execute_sequence(torch, ns, m.cases()[0], tmp_path / "failed")
    assert caught.value is primary
    assert ns["torch"] is original_torch and ns["solve_constraint"] is original_solve
    assert ns["_multinomial"] is failure
    assert (tmp_path / "failed/recovery.npz").is_file()


def test_actual_uniform_native_failure_restores_cpu_rng_optional(tmp_path, monkeypatch):
    torch = actual_torch()
    m = probe()
    ns = m.original_namespace(torch, m.source_buffers(), [])
    before = torch.get_rng_state().clone()
    primary = RuntimeError("native uniform failure")

    def failure(*args, **kwargs):
        raise primary

    monkeypatch.setattr(torch, "rand", failure)
    with pytest.raises(RuntimeError) as caught:
        m.execute_uniform(torch, ns, m.uniform_controls()[0], tmp_path / "failure")
    assert caught.value is primary
    assert torch.equal(before, torch.get_rng_state())


def test_actual_uniform_finally_rng_read_preserves_native_error_optional(tmp_path, monkeypatch):
    torch = actual_torch()
    m = probe()
    ns = m.original_namespace(torch, m.source_buffers(), [])
    native = RuntimeError("native uniform error")
    secondary = OSError("finally RNG read error")
    real_get = torch.get_rng_state
    before = real_get().clone()
    calls = 0

    def get_state():
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise secondary
        return real_get()

    def failed(*args, **kwargs):
        raise native

    monkeypatch.setattr(torch, "get_rng_state", get_state)
    monkeypatch.setattr(torch, "rand", failed)
    with pytest.raises(RuntimeError) as caught:
        m.execute_uniform(torch, ns, m.uniform_controls()[0], tmp_path / "failure")
    assert caught.value is native
    assert torch.equal(before, real_get())


def test_actual_uniform_postread_failure_keeps_raw_draws_optional(tmp_path, monkeypatch):
    torch = actual_torch()
    m = probe()
    ns = m.original_namespace(torch, m.source_buffers(), [])
    real_get = torch.get_rng_state
    before = real_get().clone()
    primary = OSError("post-call RNG unavailable")
    calls = 0

    def get_state():
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise primary
        return real_get()

    monkeypatch.setattr(torch, "get_rng_state", get_state)
    dest = tmp_path / "postread"
    with pytest.raises(OSError) as caught:
        m.execute_uniform(torch, ns, m.uniform_controls()[0], dest)
    assert caught.value is primary
    assert (dest / "uniform.npz").is_file()
    assert torch.equal(before, real_get())


def test_actual_sequence_postread_failure_keeps_output_optional(tmp_path, monkeypatch):
    torch = actual_torch()
    m = probe()
    ns = m.original_namespace(torch, m.source_buffers(), [])
    real_get = torch.get_rng_state
    primary = OSError("output post-state unavailable")
    calls = 0

    def get_state():
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise primary
        return real_get()

    monkeypatch.setattr(torch, "get_rng_state", get_state)
    dest = tmp_path / "postread"
    with pytest.raises(OSError) as caught:
        m.execute_sequence(torch, ns, m.cases()[0], dest)
    assert caught.value is primary
    with np.load(dest / "output.npz", allow_pickle=False) as z:
        assert z["output"].tolist() == [[0, 1, 2, 4]]
    assert ns["torch"] is torch
