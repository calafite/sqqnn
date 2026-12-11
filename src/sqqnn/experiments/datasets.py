# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""the data of the six experiments.

each loader returns frozen containers of numpy arrays. the numbers match the
loaders of the original script, including every random seed, so reported
scores stay comparable across versions.

binary problems use the labels minus one and plus one, as the sqqnn classifier
and the original script did.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_moons
from sklearn.model_selection import train_test_split

from sqqnn._typing import FloatArray, LabelArray

__all__ = [
    "Dataset",
    "Holdout",
    "digits_holdout",
    "moons_holdout",
    "sinc_holdout",
    "spirals_holdout",
    "wbcd_data",
    "xor_data",
]

SPLIT_SEED = 42
SPIRAL_POINTS = 800
SPIRAL_NOISE = 0.6
SPIRAL_TURNS = 3.0


@dataclass(frozen=True)
class Dataset:
    """features with one row per sample, and one label or target per sample."""

    features: FloatArray
    labels: LabelArray


@dataclass(frozen=True)
class Holdout:
    """a fixed split into a training part and a test part."""

    train: Dataset
    test: Dataset


def _split(
    features: FloatArray,
    labels: LabelArray,
    test_size: float,
) -> Holdout:
    """split with the fixed experiment seed.

    params: data, and the test size as a fraction or a sample count.
    """
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=test_size, random_state=SPLIT_SEED
    )
    return Holdout(
        train=Dataset(np.asarray(train_x), np.asarray(train_y)),
        test=Dataset(np.asarray(test_x), np.asarray(test_y)),
    )


def _signed(labels: LabelArray) -> FloatArray:
    """map the labels zero and one onto minus one and plus one."""
    return np.where(labels == 0, -1.0, 1.0)


def xor_data() -> Dataset:
    """the four points of the exclusive or gate with targets minus one and one."""
    features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    return Dataset(features, np.array([-1.0, 1.0, 1.0, -1.0]))


def _sinc(points: FloatArray) -> FloatArray:
    """evaluate sin(x) / x on a column of points, with the value one at zero."""
    ones = np.ones_like(points)
    values = np.divide(np.sin(points), points, out=ones, where=points != 0)
    return np.asarray(values).ravel()


def sinc_holdout() -> Holdout:
    """the sinc function on the interval minus fifteen to fifteen.

    returns: 800 evenly spaced training points and 100 test points.
    """
    train_points = np.linspace(-15, 15, 800).reshape(-1, 1)
    test_points = np.linspace(-15, 15, 100).reshape(-1, 1)
    return Holdout(
        train=Dataset(train_points, _sinc(train_points)),
        test=Dataset(test_points, _sinc(test_points)),
    )


def moons_holdout() -> Holdout:
    """two interleaved half circles with noise, 1000 training and 100 test points."""
    features, labels = make_moons(n_samples=1100, noise=0.07, random_state=3)
    return _split(np.asarray(features), _signed(np.asarray(labels)), 100)


def _spiral_arm(sign: float, angles: FloatArray) -> FloatArray:
    """points of one spiral arm, rotated by a half turn when the sign is negative."""
    radius = sign * angles
    return np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))


def spirals_holdout() -> Holdout:
    """two intertwined spirals with gaussian noise, split 80 to 20."""
    angles = np.linspace(0, SPIRAL_TURNS * np.pi, SPIRAL_POINTS // 2)
    features = np.vstack((_spiral_arm(1.0, angles), _spiral_arm(-1.0, angles)))
    noise = np.random.default_rng(SPLIT_SEED).normal(
        scale=SPIRAL_NOISE, size=features.shape
    )
    labels = np.concatenate((np.ones(len(angles)), -np.ones(len(angles))))
    return _split(features + noise, labels, 0.2)


def wbcd_data() -> Dataset:
    """the breast cancer data of wisconsin, malignant as minus one."""
    features, labels = load_breast_cancer(return_X_y=True)
    return Dataset(np.asarray(features), _signed(np.asarray(labels)))


def digits_holdout() -> Holdout:
    """the handwritten digits with ten classes, split 80 to 20."""
    features, labels = load_digits(return_X_y=True)
    return _split(np.asarray(features), np.asarray(labels), 0.2)
