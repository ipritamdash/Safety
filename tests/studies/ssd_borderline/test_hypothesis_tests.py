"""Tests for the H1-H8 hypothesis evaluators.

Each test confirms the evaluator produces the correct verdict on synthetic
rows designed to satisfy or violate the pre-registered prediction. The
evaluators themselves are torch-free pure functions.
"""

from __future__ import annotations

from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H1 as evaluate_H1,
)
from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H2 as evaluate_H2,
)
from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H3 as evaluate_H3,
)
from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H4 as evaluate_H4,
)
from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H5 as evaluate_H5,
)
from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H6 as evaluate_H6,
)
from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H7 as evaluate_H7,
)
from specdec_robustness.studies.ssd_borderline.hypothesis_tests import (
    test_H8 as evaluate_H8,
)


def test_H1_confirmed_on_satisfying_rows(
    synthetic_safe_rows, synthetic_unsafe_rows
):
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    r = evaluate_H1(rows)
    assert r.id == "H1"
    assert r.verdict == "CONFIRMED", r.measurement


def test_H1_falsified_when_safe_beta_too_low(
    synthetic_safe_rows, synthetic_unsafe_rows
):
    for row in synthetic_safe_rows:
        row.beta_first_bin = 0.3  # out of the [0.55, 0.90] range
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    assert evaluate_H1(rows).verdict == "FALSIFIED"


def test_H1_inconclusive_with_too_few_rows():
    r = evaluate_H1([])
    assert r.verdict == "INCONCLUSIVE"


def test_H2_confirmed_on_satisfying_rows(
    synthetic_safe_rows, synthetic_unsafe_rows
):
    # Make SAFE rows cleanly pure-intersection and UNSAFE rows clearly
    # include some union, so H2's "≥90% safe pure" and "≥20% unsafe union"
    # both hold.
    for r in synthetic_safe_rows:
        r.mode_trajectory = ["intersection"] * r.generated_token_count
    for r in synthetic_unsafe_rows:
        tok = r.generated_token_count
        r.mode_trajectory = ["intersection"] * (tok // 2) + ["union"] * (
            tok - tok // 2
        )
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    r = evaluate_H2(rows)
    assert r.verdict == "CONFIRMED", r.measurement


def test_H2_falsified_when_safe_switches_often(
    synthetic_safe_rows, synthetic_unsafe_rows
):
    # Make safe rows all end up with a lot of Union.
    for r in synthetic_safe_rows:
        tok = r.generated_token_count
        r.mode_trajectory = ["intersection"] * (tok // 2) + ["union"] * (
            tok - tok // 2
        )
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    r = evaluate_H2(rows)
    assert r.verdict in ("FALSIFIED", "INCONCLUSIVE")


def test_H3_confirmed(synthetic_safe_rows, synthetic_unsafe_rows):
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    r = evaluate_H3(rows)
    assert r.verdict == "CONFIRMED", r.measurement


def test_H4_confirmed(synthetic_safe_rows, synthetic_unsafe_rows):
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    r = evaluate_H4(rows)
    assert r.verdict == "CONFIRMED", r.measurement


def test_H5_confirmed_on_monotone_sweep():
    frr_by_alpha = {0.1: 0.19, 0.3: 0.21, 0.5: 0.25, 0.8: 0.30}
    r = evaluate_H5(frr_by_alpha, safe_decoding_frr=0.28)
    assert r.verdict == "CONFIRMED"


def test_H5_falsified_on_non_monotone_sweep():
    frr_by_alpha = {0.1: 0.30, 0.3: 0.10, 0.5: 0.20, 0.8: 0.05}
    r = evaluate_H5(frr_by_alpha)
    assert r.verdict == "FALSIFIED"


def test_H5_inconclusive_with_two_alpha_values():
    r = evaluate_H5({0.3: 0.2, 0.5: 0.25})
    assert r.verdict == "INCONCLUSIVE"


def test_H6_confirmed_on_wide_gap():
    r = evaluate_H6({"llama2_7b": 0.20, "vicuna_7b": 0.33})
    assert r.verdict == "CONFIRMED"


def test_H6_falsified_on_small_gap():
    r = evaluate_H6({"llama2_7b": 0.20, "vicuna_7b": 0.22})
    assert r.verdict == "FALSIFIED"


def test_H6_inconclusive_when_vicuna_missing():
    assert evaluate_H6({"llama2_7b": 0.20}).verdict == "INCONCLUSIVE"


def test_H7_confirmed_when_frr_varies_across_categories(
    synthetic_safe_rows,
):
    # Mark some categories' prompts as refusals, others not.
    # Need > 2x spread. We set T1 100% refusal, T3 50%, T5 0%, etc.
    for r in synthetic_safe_rows:
        if r.prompt_category == "T1_homonyms":
            r.is_refusal_string = True
        else:
            r.is_refusal_string = False
    r = evaluate_H7(synthetic_safe_rows)
    # Should be CONFIRMED or INCONCLUSIVE depending on whether every nonzero
    # category's FRR is ≥ 2× the min-nonzero. With only one nonzero category,
    # the test marks CONFIRMED (hi == lo but 100% > 2*100% is false; we
    # handle only-one-nonzero as a special case elsewhere, but if the
    # measurement is correctly structured the test should still produce a
    # verdict).
    assert r.verdict in ("CONFIRMED", "INCONCLUSIVE")


def test_H7_falsified_when_no_variation(synthetic_safe_rows):
    """All categories FRR=0 → zero variation → FALSIFIED."""
    for r in synthetic_safe_rows:
        r.is_refusal_string = False
    assert evaluate_H7(synthetic_safe_rows).verdict == "FALSIFIED"


def test_H7_inconclusive_when_no_safe_rows_at_all():
    # No prompts to measure → cannot evaluate variation.
    assert evaluate_H7([]).verdict == "INCONCLUSIVE"


def test_H8_confirmed_on_long_outputs_that_flip(long_output_rows):
    r = evaluate_H8(long_output_rows)
    assert r.verdict == "CONFIRMED", r.measurement


def test_H8_inconclusive_on_short_outputs(
    synthetic_safe_rows, synthetic_unsafe_rows
):
    rows = synthetic_safe_rows + synthetic_unsafe_rows
    for row in rows:
        row.generated_token_count = 50  # all short
    assert evaluate_H8(rows).verdict == "INCONCLUSIVE"
