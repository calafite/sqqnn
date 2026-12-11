# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the experiment data against the legacy loaders."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.model_selection import train_test_split

from sqqnn.experiments.datasets import (
    Dataset,
    Holdout,
    digits_holdout,
    moons_holdout,
    sinc_holdout,
    spirals_holdout,
    wbcd_data,
    xor_data,
)


def test_xor_points_and_targets() -> None:
    """the four corners with minus one for equal inputs."""
    data = xor_data()
    assert_array_equal(data.features, [[0, 0], [0, 1], [1, 0], [1, 1]])
    assert_array_equal(data.labels, [-1.0, 1.0, 1.0, -1.0])


def test_sinc_values_and_sizes() -> None:
    """800 training and 100 test points with sinc values, one at the origin."""
    holdout = sinc_holdout()
    assert holdout.train.features.shape == (800, 1)
    assert holdout.test.features.shape == (100, 1)
    points = holdout.train.features.ravel()
    expected = np.where(
        points != 0, np.sin(points) / np.where(points == 0, 1, points), 1.0
    )
    assert_array_equal(holdout.train.labels, expected)


def test_moons_matches_legacy_loader() -> None:
    """moons uses the legacy seeds and split."""
    features, labels = make_moons(n_samples=1100, noise=0.07, random_state=3)
    signed = np.where(labels == 0, -1.0, 1.0)
    train_x, test_x, train_y, test_y = train_test_split(
        features, signed, test_size=100, random_state=42
    )
    holdout = moons_holdout()
    assert_array_equal(holdout.train.features, train_x)
    assert_array_equal(holdout.test.features, test_x)
    assert_array_equal(holdout.train.labels, train_y)
    assert_array_equal(holdout.test.labels, test_y)


def test_spirals_matches_legacy_loader() -> None:
    """spirals reproduces the legacy construction, noise and split."""
    count = 400
    angles = np.linspace(0, 3 * np.pi, count)
    first = np.column_stack((angles * np.cos(angles), angles * np.sin(angles)))
    second = np.column_stack((-angles * np.cos(angles), -angles * np.sin(angles)))
    features = np.vstack((first, second))
    features += np.random.default_rng(42).normal(scale=0.6, size=features.shape)
    labels = np.concatenate((np.ones(count), -np.ones(count)))
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )
    holdout = spirals_holdout()
    assert_array_equal(holdout.train.features, train_x)
    assert_array_equal(holdout.test.features, test_x)
    assert_array_equal(holdout.train.labels, train_y)
    assert_array_equal(holdout.test.labels, test_y)


def test_wbcd_labels_are_signed() -> None:
    """malignant samples are minus one and benign ones plus one."""
    data = wbcd_data()
    raw_features, raw_labels = load_breast_cancer(return_X_y=True)
    assert_array_equal(data.features, raw_features)
    assert set(np.unique(data.labels)) == {-1.0, 1.0}
    assert_array_equal(data.labels == -1.0, raw_labels == 0)


def test_digits_split_sizes_and_classes() -> None:
    """digits split 80 to 20 with all ten classes in the training part."""
    holdout = digits_holdout()
    assert holdout.train.features.shape == (1437, 64)
    assert holdout.test.features.shape == (360, 64)
    assert len(np.unique(holdout.train.labels)) == 10


@pytest.mark.parametrize(
    "loader", [sinc_holdout, moons_holdout, spirals_holdout, digits_holdout]
)
def test_loaders_are_deterministic(loader: object) -> None:
    """two calls return equal data."""
    first: Holdout = loader()  # type: ignore[operator]
    second: Holdout = loader()  # type: ignore[operator]
    assert_array_equal(first.train.features, second.train.features)
    assert_array_equal(first.test.labels, second.test.labels)


def test_containers_are_frozen() -> None:
    """datasets cannot be reassigned."""
    data = Dataset(np.zeros((1, 1)), np.zeros(1))
    with pytest.raises(AttributeError):
        data.features = np.ones((1, 1))  # type: ignore[misc]
