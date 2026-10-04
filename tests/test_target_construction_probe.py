"""CPU controls for integration plumbing; no CUDA or native-law validation."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "target_construction_test", Path(__file__).parents[1] / "scripts/target_construction_probe.py"
)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_module_local_candidate_preserves_shared_class_and_restores_after_exception():
    calls = []
    stock = SimpleNamespace(
        torch=lambda **kw: calls.append(kw) or "torch-output",
        execute=lambda **kw: "stock-output",
    )
    dspark, target = SimpleNamespace(SoftmaxTemp=stock), SimpleNamespace(SoftmaxTemp=stock)
    proxy = probe.TorchTargetProxy(stock)
    with (
        pytest.raises(RuntimeError, match="native failure"),
        probe.scoped_bindings(dspark, SoftmaxTemp=proxy),
    ):
        assert (
            dspark.SoftmaxTemp.execute(logits="L", temperatures="T", rows_per_request=3)
            == "torch-output"
        )
        assert target.SoftmaxTemp.execute() == "stock-output"
        raise RuntimeError("native failure")
    assert dspark.SoftmaxTemp is stock and target.SoftmaxTemp is stock
    assert calls == [dict(logits="L", temperatures="T", rows_per_request=3)]
    assert proxy.calls == 1


def test_unexpected_target_signature_never_calls_constructor():
    original = SimpleNamespace(torch=lambda **kw: pytest.fail("unexpected native call"))
    with pytest.raises(ValueError, match="signature"):
        probe.TorchTargetProxy(original).execute(logits=0, temperatures=1, rows_per_request=4)


def test_observer_returns_same_native_tensor_without_extra_draws():
    calls = []
    values = np.array([[0.25, 0.75]], np.float32)
    tensor = SimpleNamespace()
    tensor.detach = lambda: tensor
    tensor.cpu = lambda: tensor
    tensor.numpy = lambda: values
    native = SimpleNamespace(rand=lambda *a, **kw: calls.append((a, kw)) or tensor, float32="dtype")
    observer = probe.NativeRandObserver(native)
    assert observer.rand((1, 2), dtype=observer.float32, device="cuda") is tensor
    assert calls == [(((1, 2),), dict(dtype="dtype", device="cuda"))]
    values[:] = 0
    np.testing.assert_array_equal(observer.draws[0], [[0.25, 0.75]])


def test_observer_propagates_native_failure_without_fabricated_draw():
    def fail(*args, **kwargs):
        raise RuntimeError("rand failed")

    observer = probe.NativeRandObserver(SimpleNamespace(rand=fail))
    with pytest.raises(RuntimeError, match="rand failed"):
        observer.rand((1, 2))
    assert observer.draws == []


def test_numeric_difference_is_retained_as_finding():
    ar = np.array([[0.5, 0.5]], np.float32)
    old = ar.copy()
    old[0, 0] = np.nextafter(old[0, 0], np.float32(1))
    control = probe.comparisons(old, ar, old, False)
    candidate = probe.comparisons(ar, ar, old, True)
    incorrect = probe.comparisons(old, ar, old, True)
    assert control["reference_equal"] and not control["AR_equal"]
    assert candidate["reference_equal"] and not candidate["old_DSpark_equal"]
    assert not incorrect["reference_equal"] and incorrect["changed_lanes_vs_reference"] == 1
    assert incorrect["max_abs_vs_reference"] == 2**-24


def test_nested_binding_restoration():
    module = SimpleNamespace(a=object(), b=object())
    original_a, original_b = module.a, module.b
    with probe.scoped_bindings(module, a=1):
        with probe.scoped_bindings(module, a=2, b=3):
            assert (module.a, module.b) == (2, 3)
        assert module.a == 1 and module.b is original_b
    assert module.a is original_a and module.b is original_b


def test_manifest_and_all_previous_references_are_frozen():
    root = Path(__file__).parents[1]
    history = root / "runs/retrieved/20261003-211646-2f9aaad8/evidence/rows"
    previous = root / "runs/selector-probability-raw" / probe.PREVIOUS_RUN / "evidence"
    if not history.is_dir() or not previous.is_dir():
        pytest.skip("immutable local archives unavailable")
    manifest, files, rows = probe.load_inputs(history, previous)
    assert len(rows) == 30 and len(manifest["cases"]) == 90
    assert probe.canonical_hash(manifest) == probe.CASE_MANIFEST_SHA256
    refs = {name: digest for name, digest in files.items() if name.startswith("previous/")}
    assert len(refs) == 198
    assert probe.canonical_hash(refs) == probe.REFERENCE_MANIFEST_SHA256
    tampered = dict(refs)
    tampered[next(iter(tampered))] = "0" * 64
    assert probe.canonical_hash(tampered) != probe.REFERENCE_MANIFEST_SHA256


def test_reused_cleanup_preserves_primary_error_and_attempts_evidence(capsys):
    helper = probe.sibling("original_acceptance_probe")
    primary = RuntimeError("native primary")
    calls = []

    def failing_write():
        calls.append("write")
        raise OSError("disk failure")

    helper.evidence_action(primary, failing_write)
    assert calls == ["write"]
    assert "disk failure" in capsys.readouterr().err
    with pytest.raises(OSError, match="disk failure"):
        helper.evidence_action(None, failing_write)


def test_actual_ar_helper_preserves_forward_error_when_final_evidence_write_fails(tmp_path, capsys):
    helper, acceptance = (
        probe.sibling("selector_probability_probe"),
        probe.sibling("original_acceptance_probe"),
    )
    primary = RuntimeError("native AR forward failure")
    restored = []

    class Tensor:
        shape = (3, 2)
        device = "cuda"

        def cpu(self):
            return self

        def numpy(self):
            return np.ones((3, 2), np.float32)

        def view(self, *shape):
            return self

    def forward(self, *args):
        restored.append(self)
        raise primary

    methods = SimpleNamespace(
        forward=forward,
        _preprocess_logits=lambda *a: None,
        _sample_from_probs=lambda *a: None,
        _sync_token_ids_across_tp=lambda *a: None,
    )
    torch = SimpleNamespace(
        repeat_interleave=lambda *a: Tensor(), zeros=lambda *a, **kw: Tensor(), int64="int64"
    )
    original_writer = helper.write_json

    def fail_write(*args):
        raise OSError("AR evidence disk failure")

    with probe.scoped_bindings(helper, save_arrays=lambda *a: None, write_json=fail_write):
        with pytest.raises(RuntimeError) as caught:
            probe.protected_ar_capture(
                helper,
                acceptance,
                torch,
                SimpleNamespace(Sampler=methods),
                Tensor(),
                Tensor(),
                tmp_path,
            )
        assert caught.value is primary
        assert helper.write_json is fail_write
    assert helper.write_json is original_writer
    assert "AR evidence disk failure" in capsys.readouterr().err
    assert restored[0]._sample_from_probs.__func__ is methods._sample_from_probs
    assert restored[0]._sync_token_ids_across_tp.__func__ is methods._sync_token_ids_across_tp


def test_paired_boundary_checks_q_coins_metadata_and_contract_but_exempts_p_and_output_cache():
    left = {
        key: np.array([1], np.float32)
        for key in (
            "draft_probs",
            "candidates",
            "retrive_index",
            "uniform_samples",
            "target_probs",
            "predicts",
        )
    }
    contract = {
        key: dict(
            device="cuda:0", dtype="torch.float32", shape=[1], stride=[1], cuda=True, data_ptr=10
        )
        for key in left
    }
    right = {key: value.copy() for key, value in left.items()}
    right["target_probs"][0] = 2
    right["predicts"][0] = 3
    assert probe.paired_boundary_equal(left, right, contract, contract)
    for key in ("draft_probs", "uniform_samples", "retrive_index", "candidates"):
        changed = {name: value.copy() for name, value in right.items()}
        changed[key][0] = 4
        assert not probe.paired_boundary_equal(left, changed, contract, contract)
    wrong_stride = {key: dict(value) for key, value in contract.items()}
    wrong_stride["draft_probs"]["stride"] = [2]
    assert not probe.paired_boundary_equal(left, right, contract, wrong_stride)


def test_closed_callable_guard_rejects_wrong_path_qualname_and_source_bytes(tmp_path):
    import hashlib

    source = tmp_path / "source.py"
    source.write_text("def actual(): pass\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    location = dict(path=str(source), qualname="actual")
    probe.validate_callable_identity(location, source, "actual", digest)
    for changed in (
        dict(path=str(tmp_path / "elsewhere.py"), qualname="actual"),
        dict(path=str(source), qualname="substitute"),
    ):
        with pytest.raises(ValueError, match="path/qualname"):
            probe.validate_callable_identity(changed, source, "actual", digest)
    source.write_text("def actual(): return 1\n")
    with pytest.raises(ValueError, match="hash"):
        probe.validate_callable_identity(location, source, "actual", digest)
