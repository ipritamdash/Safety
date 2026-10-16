"""Frozen panel, independent math and failure retention; no native GPU claims."""

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from specdec_robustness.sampling_transforms import joint_threshold_distribution


def probe():
    spec = importlib.util.spec_from_file_location(
        "native_cutoff_test", Path("scripts/native_cutoff_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_panel_preserves_scaled_vs_reachable_inputs():
    m = probe()
    direct, search = m.direct_rows(), m.search_rows()
    assert len(direct) == 4 and len(search) == 30
    assert m.EVALUATIONS == 94 and m.BINOMIAL_COMPARISONS == 188
    assert m.SAMPLES == 1024
    assert {r["family"] for r in direct} == {"direct_unit", "direct_scaled"}
    assert {r["family"] for r in search} == {"production_softmax"}
    assert {len(r["logits"]) for r in search} == {2048, 248320}
    assert {r["shift"] for r in search} == {-16.0, -1.0, 0.0, 1.0, 16.0}
    assert all("probabilities" not in r for r in search)
    assert all(r["logits"].dtype == np.float32 for r in search)
    assert all(np.isfinite(r["logits"]).all() for r in search if "finite" in r["fixture"])
    assert len({r["name"] for r in direct + search}) == 34


def test_scaled_counterexample_does_not_redefine_absolute_reference():
    m = probe()
    scaled = next(r for r in m.direct_rows() if r["family"] == "direct_scaled")
    p, cutoff = scaled["probabilities"], scaled["top_p"]
    absolute = m.threshold_reference(p, cutoff)
    relative = m.threshold_reference(p, cutoff, relative=True)
    np.testing.assert_array_equal(np.flatnonzero(absolute), [0, 1])
    np.testing.assert_array_equal(np.flatnonzero(relative), [0, 1, 2, 3])
    np.testing.assert_allclose(absolute[:2], [2 / 3, 1 / 3], rtol=0, atol=1e-15)
    assert math.fsum(p.tolist()) == 1.0000001192092896
    normalized = (p.astype(np.float64) / math.fsum(p.tolist())).astype(np.float32)
    np.testing.assert_array_equal(normalized[:4], [0.5, 0.25, 0.125, 0.125])
    assert np.count_nonzero(m.threshold_reference(normalized, cutoff)) == 4


@pytest.mark.parametrize("top_p", [0.4, 0.55, 0.75, 0.95])
@pytest.mark.parametrize(
    "p", [[0.4, 0.2, 0.2, 0.2], [0.5, 0.25, 0.125, 0.125], [0.4, 0.3, 0.2, 0.1]]
)
def test_grouped_oracle_matches_existing_strict_oracle(p, top_p):
    m = probe()
    actual = np.array(p, dtype=np.float32)
    expected = joint_threshold_distribution(
        actual.astype(np.float64), top_k=0, top_p=float(np.float32(top_p))
    )
    np.testing.assert_array_equal(m.threshold_reference(actual, float(np.float32(top_p))), expected)


def test_derived_boundaries_are_saved_input_dependent_fp32_neighbors():
    m = probe()
    p = np.array([0.5, 0.25, 0.125, 0.125], dtype=np.float32)
    lo, center, hi = m.threshold_neighbors(p, 2)
    assert center == 0.75
    assert lo == float(np.nextafter(np.float32(0.75), np.float32(0)))
    assert hi == float(np.nextafter(np.float32(0.75), np.float32(1)))
    with pytest.raises(ValueError, match="three interior"):
        m.threshold_neighbors(np.array([1.0, 0.0]), 0)


@pytest.mark.parametrize("count", range(9))
def test_exact_binomial_against_brute_finite_sum(count):
    m = probe()
    masses = [math.comb(8, k) * 0.25**k * 0.75 ** (8 - k) for k in range(9)]
    expected = min(1.0, 2 * min(sum(masses[: count + 1]), sum(masses[count:])))
    assert m.binomial_pvalue(count, 8, 0.25) == pytest.approx(expected, abs=1e-14)
    assert m.binomial_pvalue(count, 8, 0.0) == (1.0 if count == 0 else 0.0)
    assert m.binomial_pvalue(count, 8, 1.0) == (1.0 if count == 8 else 0.0)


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


def fake_torch():
    return SimpleNamespace(
        manual_seed=lambda seed: None,
        cuda=SimpleNamespace(get_rng_state=lambda: Tensor([7, 9])),
        full=lambda *a, **kw: Tensor([1]),
        int32="int32",
        float32="float32",
    )


def test_false_validity_saves_in_range_tokens_before_failure(tmp_path):
    m = probe()
    flags = np.ones(m.SAMPLES, dtype=bool)
    flags[3] = False

    def sample(*args, **kwargs):
        assert kwargs["return_valid"] is True and kwargs["filter_apply_order"] == "joint"
        return Tensor(np.zeros(m.SAMPLES, dtype=np.int32)), Tensor(flags)

    with pytest.raises(ValueError, match="raw outputs retained"):
        m.collect_draws(fake_torch(), sample, Tensor([[0.5, 0.5]]), 0.75, tmp_path / "chunks", 1)
    with np.load(tmp_path / "chunks/000000-tokens.npz") as data:
        assert data["tokens"][3] == 0 and not data["validity"][3]
    with np.load(tmp_path / "chunks/000000-rng.npz") as data:
        np.testing.assert_array_equal(data["cuda_rng_state"], [7, 9])
    report = json.loads((tmp_path / "chunks/progress.json").read_text())
    assert report["status"] == "failed" and report["saved"] == 0


def test_kernel_exception_retains_previous_chunk_and_next_rng(tmp_path):
    m = probe()
    calls = 0

    def sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected native failure")
        return Tensor(np.zeros(256, dtype=np.int32)), Tensor(np.ones(256, dtype=bool))

    with pytest.raises(RuntimeError, match="injected native failure"):
        m.collect_draws(
            fake_torch(),
            sample,
            Tensor(np.zeros((1, m.MODEL_VOCABULARY))),
            0.75,
            tmp_path / "chunks",
            1,
        )
    assert (tmp_path / "chunks/000000-tokens.npz").exists()
    assert (tmp_path / "chunks/000256-rng.npz").exists()
    report = json.loads((tmp_path / "chunks/progress.json").read_text())
    assert report["status"] == "failed" and report["saved"] == 256


def complete_rows(m):
    return [
        {
            "name": f"row{i}",
            "family": "direct_unit"
            if i < 2
            else ("direct_scaled" if i < 4 else "production_softmax"),
            "status": "complete",
            "native_capture_absolute_passed": True,
            "sampler_capture_event_passed": True,
            "sampler_absolute_event_passed": True,
        }
        for i in range(m.EVALUATIONS)
    ]


def test_no_witness_is_finite_and_direct_failure_cannot_become_engine_witness():
    m = probe()
    rows = complete_rows(m)
    rows[2]["native_capture_absolute_passed"] = False
    rows[2]["sampler_capture_event_passed"] = False
    result = m.summarize(rows)
    assert result["direct_scaled"]["search_result"] == "witness_observed"
    assert result["direct_scaled"]["engine_attainability_evidence"].startswith("none:")
    assert result["production_softmax"]["search_result"] == "no_witness_in_frozen_panel"
    assert result["production_softmax"]["engine_attainability_evidence"] == (
        "production softmax operation on synthetic logits"
    )
    assert result["production_softmax"]["real_model_logits_observed"] is False
    with pytest.raises(ValueError, match="incomplete frozen"):
        m.summarize(rows[:-1])


def test_absolute_sampler_failure_is_not_reported_as_no_witness():
    m = probe()
    rows = complete_rows(m)
    rows[4]["sampler_absolute_event_passed"] = False
    result = m.summarize(rows)["production_softmax"]
    assert result["absolute_sampler_event_witnesses"] == ["row4"]
    assert result["search_result"] == "witness_observed"
    assert result["sampler_capture_witnesses"] == []


def test_input_and_native_capture_survive_reference_failure(tmp_path):
    m = probe()
    native = SimpleNamespace(top_p_renorm_prob=lambda *args: Tensor([[0.5, 0.5]]))
    with pytest.raises(ValueError, match="invalid saved"):
        m.evaluate(
            fake_torch(), native, Tensor([[0.5, 0.6]]), 0.75, 1, tmp_path / "evaluation", {}, 1
        )
    assert (tmp_path / "evaluation/input.npz").exists()
    assert (tmp_path / "evaluation/native-capture.npz").exists()
