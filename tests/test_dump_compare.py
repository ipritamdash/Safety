"""A broken or absent tensor must never become a zero-difference result."""

import runpy

import numpy as np


def _compare(target_value, spec_value):
    module = runpy.run_path("scripts/dump_compare.py", run_name="import_only")
    prefill = {"model.embed_tokens": np.array([[1.], [2.]])}
    target = [prefill, {"model.embed_tokens": np.array([[3.]]), "norm": target_value}]
    spec = [prefill, {"model.embed_tokens": np.array([[3.]]), "norm": spec_value}]
    return module["compare_runs"](target, spec)


def test_nonfinite_is_a_failed_comparison():
    report = _compare(np.array([[1.]]), np.array([[np.nan]]))
    row = report["verify_passes"][0]["rows"][0]
    assert row["differing_keys"] == 1
    assert row["nonfinite_keys"] == 1
    assert row["comparison_complete"] is False
    assert report["summary"]["row0_with_any_difference"] == 1
    assert report["summary"]["agreement_on_recorded_keys"] is False


def test_incompatible_shape_is_reported():
    report = _compare(np.array([[1., 2.]]), np.array([[1.]]))
    assert report["summary"]["uncompared_keys"] == 1
    assert report["summary"]["coverage_complete_on_aligned_rows"] is False
    assert report["summary"]["agreement_on_recorded_keys"] is False


def test_missing_keys_on_either_side_are_reported():
    module = runpy.run_path("scripts/dump_compare.py", run_name="import_only")
    diffs = module["compare_rows"]({"left": np.array([[1.]])}, 1, 0,
                                   {"right": np.array([[1.]])}, 1, 0)
    assert [d["status"] for d in diffs] == ["missing-key", "missing-key"]
    assert [d["missing_side"] for d in diffs] == ["right", "left"]


def test_finite_equal_tensors_still_agree():
    report = _compare(np.array([[1., 2.]]), np.array([[1., 2.]]))
    assert report["summary"]["agreement_on_recorded_keys"] is True
    assert report["summary"]["nonfinite_comparisons"] == 0
    assert report["summary"]["uncompared_keys"] == 0
