# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""synthetic blob data shared by the multiclass reduction tests."""

import numpy as np
from sklearn.datasets import make_blobs

from sqqnn._typing import FloatArray, LabelArray

__all__ = ["blobs", "collinear_blobs", "triangle_blobs"]


def blobs(n_classes: int = 4, seed: int = 0) -> tuple[FloatArray, LabelArray]:
    """gaussian blobs with random centres and integer labels."""
    features, labels = make_blobs(
        n_samples=30 * n_classes, centers=n_classes, cluster_std=0.5, random_state=seed
    )
    return features, labels


def triangle_blobs() -> tuple[FloatArray, LabelArray]:
    """three blobs at the corners of a triangle, so a linear map separates them."""
    centers = np.array([[0.0, 6.0], [-5.0, -3.0], [5.0, -3.0]])
    features, labels = make_blobs(
        n_samples=90, centers=centers, cluster_std=0.5, random_state=0
    )
    return features, labels


def collinear_blobs(seed: int = 0) -> tuple[FloatArray, LabelArray]:
    """three blobs on a line, the middle one is masked for one-versus-rest."""
    rng = np.random.default_rng(seed)
    centers = np.array([[-6.0, 0.0], [0.0, 0.0], [6.0, 0.0]])
    features = np.vstack(
        [center + rng.normal(0.0, 0.7, (150, 2)) for center in centers]
    )
    labels = np.repeat([0, 1, 2], 150)
    return features, labels
