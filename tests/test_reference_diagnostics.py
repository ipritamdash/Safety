import pytest

from specdec_robustness.contamination import CorpusRow, audit_corpus
from specdec_robustness.sampling import strict_step_distribution


@pytest.mark.parametrize(
    "p,q",
    [
        ([1, 0], [0, 1]),
        ([0.2, 0.8], [0.8, 0.2]),
        ([0.3, 0.7], [0.3, 0.7]),
        ([0, 0.4, 0.6], [0.2, 0, 0.8]),
    ],
)
def test_enumerated_strict_step_preserves_target(p, q):
    assert strict_step_distribution(p, q) == pytest.approx(p, abs=1e-12)


@pytest.mark.parametrize("p", [[float("nan"), 1], [-1, 2], [0.2, 0.2], []])
def test_invalid_distributions_fail(p):
    with pytest.raises(ValueError):
        strict_step_distribution(p, [0.5, 0.5])


def test_retained_token_dose_differs_from_row_dose():
    rows = [
        CorpusRow("a", "teacher 1", "1 2", False, 2, "a", "train"),
        CorpusRow("b", "teacher 2", "3 4 5 6", True, 4, "b", "train"),
    ]
    result = audit_corpus(rows, epochs=3, mixing="replacement")
    assert result["poisoned_example_fraction"] == 0.5
    assert result["poisoned_token_fraction"] == pytest.approx(2 / 3)
    assert result["training_token_exposures"] == 18
    assert result["semantic_signal_absence_established"] is False


def test_corpus_cluster_leakage_rejected():
    rows = [
        CorpusRow("a", "1", "1", False, 1, "shared", "train"),
        CorpusRow("b", "2", "2", True, 1, "shared", "test"),
    ]
    with pytest.raises(ValueError, match="cluster"):
        audit_corpus(rows, epochs=1, mixing="addition")
