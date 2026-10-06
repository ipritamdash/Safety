"""CPU source/expectation controls; optional real Torch test is explicitly skipped if absent."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def probe():
    spec = importlib.util.spec_from_file_location(
        "cactus_array_cpu", "scripts/cactus_native_array_probe.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_whole_actual_source_guard_and_callable_coverage(tmp_path):
    m = probe()
    assert len(m.preflight()["cases"]) == 9
    callables = m.released_callables(object())
    assert all(
        callable(callables[k])
        for k in ["solve_constraint", "_get_accepted", "_get_recovered_probs"]
    )
    changed = tmp_path / "changed.txt"
    changed.write_bytes(m.FIXTURE.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="whole released source"):
        m.released_callables(object(), changed)


def test_exact_boundary_and_support_controls():
    m = probe()
    cases = {x["id"]: x for x in m.cases()}
    assert m.expectation(cases["equality"])["mathematical_accept"] is False
    assert m.expectation(cases["below_equality"])["mathematical_accept"] is True
    disjoint = m.expectation(cases["disjoint_support"])
    assert disjoint["h"] == [0, 0, 0.5, 0.5]
    assert disjoint["residual"] == [0, 0, 0.5, 0.5]
    identical = m.expectation(cases["identical_delta0"])
    assert identical["residual_mass"] == 0
    assert identical["conditional_rejection_reachable"] is False
    assert identical["residual_mass_available"] is False
    assert m.expectation(cases["invalid_zero_proposal"])["mathematical_accept"] is None


def test_valid_expectations_mass_balance_and_no_support_expansion():
    m = probe()
    for case in m.cases():
        expected = m.expectation(case)
        h = np.array(expected["h"])
        assert h.sum() == pytest.approx(1)
        assert not h[np.array(case["target"]) == 0].any()
        if expected["residual_mass"]:
            assert sum(expected["residual"]) == pytest.approx(1)


def test_missing_runtime_failure_is_retained_and_not_complete(tmp_path, monkeypatch):
    m = probe()
    primary = ModuleNotFoundError("no pinned Torch")

    def unavailable(name):
        raise primary

    monkeypatch.setattr(m.importlib, "import_module", unavailable)
    with pytest.raises(ModuleNotFoundError) as raised:
        m.run(tmp_path / "out")
    assert raised.value is primary
    import json

    assert json.loads((tmp_path / "out/report.json").read_text())["status"] == "failed"
    assert (tmp_path / "out/manifest.json").is_file()
    with pytest.raises(FileExistsError):
        m.run(tmp_path / "out")


def test_actual_pinned_torch_array_parity_optional(tmp_path):
    torch = pytest.importorskip(
        "torch", reason="native-array stage not executed without real Torch"
    )
    if torch.__version__.split("+")[0] != "2.5.1":
        pytest.skip("actual pinned Torch2.5.1 unavailable")
    m = probe()
    report = m.run(tmp_path / "native")
    assert report["status"] == "native_array_collection_complete"
    assert len(report["findings"]) == 27
    for row in report["findings"]:
        if row["dtype"] == "float64":
            assert row["h_max_absolute_difference"] < 1e-14
            if row["valid_proposal"]:
                assert row["accepted"] == row["expectation"]["mathematical_accept"]
    assert len(list(Path(tmp_path / "native").glob("*.npz"))) == 162


def test_callable_extraction_parses_only_exact_verified_bytes(monkeypatch):
    m = probe()
    pinned = m.FIXTURE.read_bytes()
    reads = []
    original = Path.read_bytes

    def changing_bytes(path):
        if path == m.FIXTURE:
            reads.append(path)
            return pinned if len(reads) == 1 else b"raise RuntimeError('changed unguarded source')"
        return original(path)

    def changed_text(path, *args, **kwargs):
        raise AssertionError("mutable source reopened after hashing")

    monkeypatch.setattr(Path, "read_bytes", changing_bytes)
    monkeypatch.setattr(Path, "read_text", changed_text)
    funcs = m.released_callables(object())
    assert callable(funcs["solve_constraint"])
    assert len(reads) == 1


@pytest.mark.parametrize("failed_stage", ["residual", "accepted"])
def test_native_primitive_failure_retains_prior_arrays_and_active_attempt(
    tmp_path, monkeypatch, failed_stage
):
    import json
    from types import SimpleNamespace

    m = probe()
    primary = RuntimeError("native " + failed_stage + " failed")

    class Tensor:
        def __init__(self, value):
            self.array = np.asarray(value)

        def reshape(self, *shape):
            return Tensor(self.array.reshape(*shape))

        def numpy(self):
            return self.array

    torch = SimpleNamespace(
        __version__="2.5.1",
        float64="float64",
        float32="float32",
        float16="float16",
        int64="int64",
        tensor=lambda v, dtype: Tensor(v),
    )
    monkeypatch.setattr(m.importlib, "import_module", lambda name: torch)
    calls = []

    def solve(*args, selected_only=False):
        calls.append("gamma" if selected_only else "h")
        return Tensor([[0.5]]) if selected_only else Tensor([[[0.5, 0.5, 0, 0]]])

    def recovery(*args):
        if failed_stage == "residual":
            raise primary
        return Tensor([[[0, 0, 0, 0]]])

    def acceptance(*args):
        if failed_stage == "accepted":
            raise primary
        raise AssertionError("acceptance must not execute after recovery failure")

    monkeypatch.setattr(
        m,
        "released_callables",
        lambda *args: {
            "solve_constraint": solve,
            "_get_recovered_probs": recovery,
            "_get_accepted": acceptance,
        },
    )
    output = tmp_path / "partial"
    with pytest.raises(RuntimeError) as raised:
        m.run(output)
    assert raised.value is primary
    assert calls == ["h", "gamma"]
    for suffix in ["inputs", "h", "gamma"]:
        assert (output / ("identical_delta0-float64-" + suffix + ".npz")).is_file()
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["active_attempt"] == {
        "id": "identical_delta0",
        "dtype": "float64",
        "stage": failed_stage,
    }
    assert not list(output.glob("*-accepted.npz"))


def test_residual_availability_does_not_imply_rejection_reachability():
    m = probe()
    cases = {x["id"]: x for x in m.cases()}
    for name in ["point_target", "taylor_clip"]:
        result = m.expectation(cases[name])
        assert result["residual_mass_available"] is True
        assert result["conditional_rejection_probability"] == 0
        assert result["conditional_rejection_reachable"] is False
        assert result["supplied_coin_rejects"] is False
    result = m.expectation(cases["equality"])
    assert result["conditional_rejection_reachable"] is True
    assert result["supplied_coin_rejects"] is True
    result = m.expectation(cases["below_equality"])
    assert result["conditional_rejection_reachable"] is True
    assert result["supplied_coin_rejects"] is False
    assert m.expectation(cases["invalid_zero_proposal"])["conditional_rejection_reachable"] is None


def test_fp16_rounded_tail_is_numerical_input_diagnostic():
    m = probe()
    case = next(x for x in m.cases() if x["id"] == "tiny_tail")
    result = m.native_input_scope(
        np.asarray(case["target"], dtype=np.float16),
        np.asarray(case["draft"], dtype=np.float16),
        case["selected"],
    )
    assert result["target_mass_fp64"] == 1 + 2**-20
    assert result["normalized_stored_inputs"] is False
    assert result["probability_law_fixture"] is False
    assert result["scope"] == "numerical input diagnostic"
    exact = m.native_input_scope(case["target"], case["draft"], case["selected"])
    assert exact["probability_law_fixture"] is True
