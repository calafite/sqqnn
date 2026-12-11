# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the binary metrics against the legacy hand written counts."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_allclose
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate

from sqqnn._typing import FloatArray
from sqqnn.evaluation import BinaryReport, binary_report, binary_scorers
from sqqnn.neuron import SqqnnClassifier

SIGNS = arrays(np.float64, st.integers(1, 30), elements=st.sampled_from([-1.0, 1.0]))


def legacy_stats(y_true: FloatArray, y_pred: FloatArray) -> dict[str, float]:
    """reference copy of the removed legacy confusion count code."""
    true_positive = float(np.sum((y_pred == 1.0) & (y_true == 1.0)))
    true_negative = float(np.sum((y_pred == -1.0) & (y_true == -1.0)))
    false_positive = float(np.sum((y_pred == 1.0) & (y_true == -1.0)))
    false_negative = float(np.sum((y_pred == -1.0) & (y_true == 1.0)))
    total = true_positive + true_negative + false_positive + false_negative
    predicted = true_positive + false_positive
    actual = true_positive + false_negative
    negatives = true_negative + false_positive
    precision = true_positive / predicted if predicted > 0 else 0.0
    sensitivity = true_positive / actual if actual > 0 else 0.0
    specificity = true_negative / negatives if negatives > 0 else 0.0
    f_score = 0.0
    if precision + sensitivity > 0:
        f_score = 2.0 * precision * sensitivity / (precision + sensitivity)
    return {
        "accuracy": (true_positive + true_negative) / total,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f_score,
    }


def test_known_confusion() -> None:
    """a hand counted example: tp 2, fn 1, fp 1, tn 4."""
    truth = np.array([1, 1, 1, -1, -1, -1, -1, -1])
    predicted = np.array([1, 1, -1, 1, -1, -1, -1, -1])
    report = binary_report(truth, predicted)
    assert report.accuracy == pytest.approx(6 / 8)
    assert report.precision == pytest.approx(2 / 3)
    assert report.sensitivity == pytest.approx(2 / 3)
    assert report.specificity == pytest.approx(4 / 5)
    assert report.f1_score == pytest.approx(2 / 3)


def test_custom_labels_and_strings() -> None:
    """any label pair works, with the negative label first."""
    truth = np.array(["no", "yes", "yes", "no"])
    predicted = np.array(["no", "yes", "no", "no"])
    report = binary_report(truth, predicted, labels=("no", "yes"))
    assert report.sensitivity == pytest.approx(0.5)
    assert report.specificity == pytest.approx(1.0)


def test_undefined_ratios_are_zero() -> None:
    """without predicted positives precision and f1 are zero, not an error."""
    report = binary_report(np.array([1, -1]), np.array([-1, -1]))
    assert report.precision == 0.0
    assert report.f1_score == 0.0
    assert report.specificity == 1.0


def test_single_class_truth_is_handled() -> None:
    """a truth with only positives has zero specificity and no failure."""
    report = binary_report(np.array([1, 1]), np.array([1, -1]))
    assert report.specificity == 0.0
    assert report.sensitivity == 0.5


def test_report_as_dict_and_frozen() -> None:
    """the report exposes a dictionary and cannot be modified."""
    report = BinaryReport(1.0, 0.5, 0.5, 0.5, 0.5)
    assert list(report.as_dict()) == [
        "accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1_score",
    ]
    with pytest.raises(AttributeError):
        report.accuracy = 0.0  # type: ignore[misc]


@pytest.mark.parametrize("labels", [(1, 1), (1,), (0, 1, 2)])
def test_bad_label_pairs_are_rejected(labels: tuple[int, ...]) -> None:
    """a label pair must hold two distinct values."""
    with pytest.raises(ValueError, match="two distinct"):
        binary_report(np.array([1, -1]), np.array([1, -1]), labels=labels)


def test_values_outside_the_labels_are_rejected() -> None:
    """a stray label in truth or prediction raises a value error."""
    with pytest.raises(ValueError, match="outside the labels"):
        binary_report(np.array([1, 0]), np.array([1, -1]))
    with pytest.raises(ValueError, match="outside the labels"):
        binary_report(np.array([1, -1]), np.array([1, 2]))


def test_length_mismatch_is_rejected() -> None:
    """truth and prediction of different length raise."""
    with pytest.raises(ValueError, match="inconsistent"):
        binary_report(np.array([1, -1, 1]), np.array([1, -1]))


@settings(deadline=None, max_examples=100)
@given(y_true=SIGNS, y_pred=SIGNS)
def test_property_matches_legacy_counts(y_true: FloatArray, y_pred: FloatArray) -> None:
    """the library numbers equal the legacy hand written counts."""
    size = min(len(y_true), len(y_pred))
    expected = legacy_stats(y_true[:size], y_pred[:size])
    actual = binary_report(y_true[:size], y_pred[:size]).as_dict()
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value)


def test_scorers_match_the_report_in_cross_validation() -> None:
    """cross validated scorers agree with the report computed on each fold."""
    features, labels = load_breast_cancer(return_X_y=True)
    signed = np.where(labels == 0, -1, 1)
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    result = cross_validate(
        SqqnnClassifier(),
        features,
        signed,
        cv=splitter,
        scoring=binary_scorers(),
    )
    for fold, (train, test) in enumerate(splitter.split(features, signed)):
        model = SqqnnClassifier().fit(features[train], signed[train])
        report = binary_report(signed[test], model.predict(features[test]))
        for name, value in report.as_dict().items():
            assert_allclose(result[f"test_{name}"][fold], value)


def test_scorers_reject_equal_labels() -> None:
    """a pair of equal labels raises when building the scorers."""
    with pytest.raises(ValueError, match="two distinct"):
        binary_scorers((1, 1))
