# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the pair layout, the pair fitting and the probability requirement."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from pairwise_support import CountingLogistic, blobs
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sqqnn.multiclass._pairwise import fit_pairs, make_layout, require_probabilities


@pytest.mark.parametrize("n_classes", [2, 3, 5, 10])
def test_layout_lists_every_pair_once_in_order(n_classes: int) -> None:
    """pairs are the lexicographic combinations of two class indices."""
    layout = make_layout(n_classes)
    pairs = list(zip(layout.first.tolist(), layout.second.tolist(), strict=True))
    expected = [
        (lower, upper)
        for lower in range(n_classes)
        for upper in range(lower + 1, n_classes)
    ]
    assert pairs == expected
    assert layout.n_pairs == n_classes * (n_classes - 1) // 2


@pytest.mark.parametrize("n_classes", [2, 4, 7])
def test_layout_lookup_inverts_the_pair_tables(n_classes: int) -> None:
    """the lookup table maps a class pair back to its position."""
    layout = make_layout(n_classes)
    positions = layout.lookup[layout.first, layout.second]
    assert_array_equal(positions, np.arange(layout.n_pairs))


@pytest.mark.parametrize("n_classes", [2, 4, 7])
def test_layout_signed_table_has_one_plus_and_one_minus_per_pair(
    n_classes: int,
) -> None:
    """each pair adds to its first class and subtracts from its second class."""
    layout = make_layout(n_classes)
    assert_array_equal(layout.signed.sum(axis=1), np.zeros(layout.n_pairs))
    assert_array_equal(np.abs(layout.signed).sum(axis=1), np.full(layout.n_pairs, 2.0))
    assert_array_equal(layout.signed.argmax(axis=1), layout.first)
    assert_array_equal(layout.signed.argmin(axis=1), layout.second)


def test_layout_needs_two_classes() -> None:
    """a single class has no pair, which the layout treats as a broken invariant."""
    with pytest.raises(AssertionError, match="two classes"):
        make_layout(1)


def test_every_pair_model_sees_only_its_two_classes() -> None:
    """a pair model is trained on the samples of its pair and nothing else."""
    features, labels = blobs(4)
    layout = make_layout(4)
    models = fit_pairs(CountingLogistic(), features, labels, layout)
    counts = np.bincount(labels)
    for model, lower, upper in zip(models, layout.first, layout.second, strict=True):
        assert model.rows_trained_ == counts[lower] + counts[upper]


def test_pair_models_use_the_first_class_as_positive() -> None:
    """the probability column of a pair model is the first class of the pair."""
    features, labels = blobs(3)
    layout = make_layout(3)
    models = fit_pairs(LogisticRegression(), features, labels, layout)
    first_class = features[labels == layout.first[0]]
    probabilities = models[0].predict_proba(first_class)[:, 1]
    assert probabilities.mean() > 0.9


def test_require_probabilities_names_the_learner() -> None:
    """the message names the offending learner type."""
    with pytest.raises(TypeError, match="LinearSVC"):
        require_probabilities(LinearSVC())
    require_probabilities(LogisticRegression())
