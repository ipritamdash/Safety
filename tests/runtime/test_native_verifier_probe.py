"""Frozen probe geometry, independent control and durable paired evidence; CPU only."""

import hashlib
import importlib.util
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def probe():
    spec = importlib.util.spec_from_file_location(
        "native_verifier_probe_test", Path("scripts/native_verifier_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape

    def clone(self):
        return Tensor(self.values.copy())

    def __getitem__(self, key):
        return Tensor(self.values[key])

    def __setitem__(self, key, value):
        self.values[key] = value.values

    def div_(self, other):
        self.values /= other.values
        return self

    def contiguous(self):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values

    def numel(self):
        return self.values.size

    def item(self):
        return self.values.item()

    def all(self):
        return Tensor(self.values.all())


def fake_torch():
    def softmax(tensor, dim):
        weights = np.exp(tensor.values - tensor.values.max(axis=dim, keepdims=True))
        return Tensor(weights / weights.sum(axis=dim, keepdims=True))

    return SimpleNamespace(
        cuda=SimpleNamespace(get_rng_state=lambda: Tensor([7, 8])), softmax=softmax
    )


def test_frozen_panel_has_all_shapes_routes_and_finite_inputs():
    module = probe()
    cases = module.synthetic_cases()
    assert len(cases) == 22 and module.EXPECTED_CASES == 28 and module.REPEATS == 8
    assert len(module.HISTORICAL_HASHES) == 3
    assert len({row["name"] for row in cases}) == len(cases)
    for width in module.WIDTHS:
        selected = [row for row in cases if row["name"].startswith(f"synthetic-{width}-")]
        assert len(selected) == 6
        assert {row["kind"] for row in selected} == {
            "top20-p95",
            "unfiltered",
            "tied-top20",
            "cutoff-lo",
            "cutoff-at",
            "cutoff-hi",
        }
    for row in cases:
        assert np.isfinite(row["logits"]).all() and row["logits"].dtype == np.float32
        assert row["logits"].shape[0] == len(row["candidates"])
        if row["kind"] == "unfiltered":
            assert row["top_k"] == 1 << 30 and row["top_p"] == 1.0
        if row["kind"] == "tied-top20":
            ordered = np.sort(row["logits"][0])[::-1]
            assert ordered[19] == ordered[22] > ordered[23]


@pytest.mark.parametrize("accepted,slots", [(0, 8), (3, 8), (7, 8), (0, 1)])
@pytest.mark.parametrize("filtered", [False, True])
def test_independent_control_stops_at_first_mismatch_and_keeps_logits(accepted, slots, filtered):
    module = probe()
    calls, records = [], []
    candidates = Tensor(np.array([[0] + [7] * (slots - 1)]))
    logits = Tensor(np.zeros((slots, 20), dtype=np.float32))
    original = logits.values.copy()
    info = SimpleNamespace(
        temperatures=Tensor([[1.0]]),
        top_ks=Tensor([20]),
        top_ps=Tensor([0.95]),
        need_top_k_sampling=filtered,
        need_top_p_sampling=filtered,
    )

    def sample(p, *args, **kwargs):
        row = len(calls)
        calls.append(p.shape)
        token = 7 if row < accepted else 8
        result = Tensor(np.array([token], dtype=np.int32))
        return (result, Tensor(np.array([True]))) if filtered else result

    native = SimpleNamespace(
        top_k_top_p_sampling_from_probs=sample, sampling_from_probs_torch=sample
    )
    actual = module.independent_control(
        fake_torch(),
        native,
        logits,
        candidates,
        info,
        lambda stage, payload: records.append((stage, payload)),
    )
    assert actual == (accepted, 8)
    assert calls == [(1, 20)] * (accepted + 1)
    assert [stage for stage, _ in records] == ["row_input", "row_result"] * (accepted + 1)
    np.testing.assert_array_equal(logits.values, original)


def test_false_native_validity_is_recorded_before_rejection():
    module, records = probe(), []
    native = SimpleNamespace(
        top_k_top_p_sampling_from_probs=lambda *a, **k: (
            Tensor(np.array([0], dtype=np.int32)),
            Tensor(np.array([False])),
        )
    )
    info = SimpleNamespace(
        temperatures=Tensor([[1.0]]),
        top_ks=Tensor([2]),
        top_ps=Tensor([0.95]),
        need_top_k_sampling=True,
        need_top_p_sampling=True,
    )
    with pytest.raises(ValueError, match="raw evidence retained"):
        module.independent_control(
            fake_torch(),
            native,
            Tensor([[0.0, 1.0]]),
            Tensor([[0]]),
            info,
            lambda stage, payload: records.append((stage, payload)),
        )
    assert records[-1][0] == "row_result"
    assert not records[-1][1]["valid"].item()


def payload(probabilities=None):
    return {
        "row_index": 0,
        "raw_logits": Tensor([[0.0, 0.0]]),
        "probabilities": Tensor([[0.5, 0.5]] if probabilities is None else probabilities),
        "top_ks": Tensor(np.array([2], dtype=np.int32)),
        "top_ps": Tensor(np.array([0.95], dtype=np.float32)),
        "temperature": Tensor(np.array([[1.0]], dtype=np.float32)),
        "route": "flashinfer_joint",
        "rng_before": Tensor([4, 5]),
    }


def test_recorder_preserves_raw_native_flags_and_compares_tensor_bytes(tmp_path):
    module = probe()
    recorder = module.Recorder(tmp_path / "case")
    recorder.start("control")
    recorder.observe("row_input", payload())
    recorder.observe(
        "row_result",
        {
            **payload(),
            "tokens": Tensor(np.array([0], dtype=np.int32)),
            "valid": Tensor(np.array([False])),
            "rng_after": Tensor([4, 6]),
            "validity_source": "native",
        },
    )
    control = list(recorder.rows)
    recorder.start("candidate")
    recorder.observe("row_input", payload())
    recorder.observe(
        "row_result",
        {
            **payload(),
            "tokens": Tensor(np.array([0], dtype=np.int32)),
            "valid": Tensor(np.array([False])),
            "rng_after": Tensor([4, 6]),
            "validity_source": "native",
        },
    )
    assert module.compare_pair((0, 0), (0, 0), control, recorder.rows, True)
    assert not module.compare_pair((0, 0), (0, 0), control, recorder.rows, False)
    with np.load(tmp_path / "case/candidate/0-row_result.npz") as data:
        assert not data["valid"][0]
    for left, right in zip(control, recorder.rows, strict=True):
        filename = f"{left['row_index']}-{left['stage']}.npz"
        before = tmp_path / "case/control" / filename
        after = tmp_path / "case/candidate" / filename
        assert hashlib.sha256(before.read_bytes()).hexdigest() == left["arrays_sha256"]
        assert hashlib.sha256(after.read_bytes()).hexdigest() == right["arrays_sha256"]
        with np.load(before) as a, np.load(after) as b:
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
                assert a[key].dtype == b[key].dtype
    assert (tmp_path / "case/row-0-probabilities.npz").is_file()


def test_changed_probability_is_retained_as_a_failed_pair_without_overwriting_control(tmp_path):
    module = probe()
    recorder = module.Recorder(tmp_path / "case")
    recorder.start("control")
    recorder.observe("row_input", payload())
    original = list(recorder.rows)
    recorder.start("candidate")
    recorder.observe("row_input", payload([[0.25, 0.75]]))
    assert not module.compare_pair((0, 0), (0, 0), original, recorder.rows, True)
    assert (tmp_path / "case/candidate/0-row_input-probabilities-changed.npz").exists()
    with np.load(tmp_path / "case/row-0-probabilities.npz") as data:
        np.testing.assert_array_equal(data["values"], [[0.5, 0.5]])


def test_historical_hash_failure_occurs_before_deserializing(tmp_path):
    module = probe()
    parent = tmp_path / module.HISTORICAL_ROOT
    parent.mkdir(parents=True)
    (parent / next(iter(module.HISTORICAL_HASHES))).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash differs"):
        module.historical_cases(SimpleNamespace(), tmp_path, tmp_path)


@pytest.mark.parametrize("changed", ["candidates", "temperatures", "top_ks", "top_ps", "min_ps"])
def test_immutable_inputs_include_every_sampling_tensor(changed):
    module = probe()
    logits, candidates = Tensor([[0.0, 1.0]]), Tensor([[0, 1]])
    info = SimpleNamespace(
        temperatures=Tensor([[1.0]]),
        top_ks=Tensor([20]),
        top_ps=Tensor([0.95]),
        min_ps=Tensor([0.0]),
    )
    before = module.immutable_inputs(logits, candidates, info)
    tensor = candidates if changed == "candidates" else getattr(info, changed)
    tensor.values.flat[0] += 1
    assert not module.unchanged_inputs(before, module.immutable_inputs(logits, candidates, info))


def test_short_launcher_stages_probe_and_dispatches_only_approved_short_worker(
    capsys, monkeypatch, tmp_path, request
):
    # The launcher creates <repo>/runs/ before the (stubbed) receipt write; don't leave it behind.
    runs = Path("runs")
    if not runs.exists():
        request.addfinalizer(lambda: runs.is_dir() and not any(runs.iterdir()) and runs.rmdir())
    ns = runpy.run_path("scripts/modal_kernel_probe.py", run_name="__main__")
    capsys.readouterr()
    plan = ns["plan"](probe="native-verifier")
    assert plan["work_deadline_seconds"] == 120 and plan["platform_timeout_seconds"] == 240
    assert plan["gpu"] == "H100!" and plan["retries"] == 0 and plan["max_containers"] == 1
    assert "scripts/native_verifier_probe.py" in ns["FILES"]
    assert "src/specdec_robustness/dflash_native_verifier.py" in ns["FILES"]
    with pytest.raises(ValueError, match="approve-spend"):
        ns["modal_main"](probe="native-verifier")
    with pytest.raises(ValueError, match="only gdn takes a control"):
        ns["modal_main"](True, align_beta_control="x", probe="native-verifier")
    called = []
    namespace = ns["modal_main"].__globals__
    monkeypatch.setitem(
        namespace,
        "worker_cutoff",
        SimpleNamespace(
            spawn=lambda *args: called.append(args) or SimpleNamespace(object_id="fc-short")
        ),
    )
    monkeypatch.setitem(namespace, "worker", SimpleNamespace())
    monkeypatch.setitem(namespace, "app", SimpleNamespace(app_id="ap-short"))
    monkeypatch.setitem(namespace, "write_json", lambda path, value: None)
    monkeypatch.setattr(ns["sys"], "argv", ["modal", "run", "--detach", "--approve-spend"])
    monkeypatch.setattr(ns["subprocess"], "run", lambda *a, **k: SimpleNamespace(stdout="a" * 40))
    ns["modal_main"](True, probe="native-verifier")
    assert len(called) == 1 and called[0][0]["probe"] == "native-verifier"
    assert json.loads(capsys.readouterr().out)["call_id"] == "fc-short"
