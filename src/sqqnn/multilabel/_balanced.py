# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""balanced k-means for grouping the labels of a hierarchy.

no maintained library implements balanced k-means for HOMER. scikit-learn
offers plain k-means, which gives clusters of very different sizes, and no
size constrained variant. this module implements it on top of two library
parts, the k-means++ seeding of scikit-learn and the optimal assignment solver
of scipy.

how it works: the cluster sizes are fixed first, so that they differ by at
most one and none exceeds the ceiling of points divided by clusters. then the
two steps of Lloyd's algorithm alternate. the assignment step gives every
point one slot of a cluster, with as many slots as the cluster size, and the
assignment of points to slots with the smallest total squared distance to the
cluster centres is found exactly. the update step moves each centre to the mean
of its points. with the sizes fixed, neither step raises the total distance, so
the loop ends when the assignment stops changing.

cost: the optimal assignment is cubic in the number of points, which is the
number of labels, and each iteration pays it once.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import kmeans_plusplus

from sqqnn._typing import FloatArray

__all__ = ["balanced_kmeans", "balanced_sizes"]

MAX_ITERATIONS = 100


def balanced_sizes(count: int, clusters: int) -> NDArray[np.intp]:
    """split a number of points into cluster sizes that differ by at most one.

    params: the number of points and the number of clusters, at least one.
    returns: one size per cluster, larger sizes first, summing to count.
    """
    base, extra = divmod(count, clusters)
    sizes = np.full(clusters, base, dtype=np.intp)
    sizes[:extra] += 1
    return sizes


def cluster_means(
    points: FloatArray, assignment: NDArray[np.intp], clusters: int
) -> FloatArray:
    """compute the mean of the points of every cluster.

    invariants: every cluster holds at least one point.
    returns: shape (clusters, n_features).
    """
    members = [points[assignment == cluster] for cluster in range(clusters)]
    return np.vstack([group.mean(axis=0) for group in members])


def balanced_kmeans(points: FloatArray, clusters: int, seed: int) -> NDArray[np.intp]:
    """group points into clusters of nearly equal size.

    purpose: partition the label vectors of a hierarchy node, so that every
    child gets about the same number of labels.
    invariants: cluster sizes follow the near equal split of the points, so
    they differ by at most one and every cluster is non empty. the result is
    deterministic for a given seed.
    algorithm: k-means++ seeding, then alternate an optimal assignment to
    slots with fixed cluster sizes and a centre update, for at most a fixed
    number of iterations or until the assignment repeats.

    params: points of shape (n_points, n_features), the number of clusters
    between one and n_points, and an integer seed.
    returns: the cluster index of every point.
    """
    assert 1 <= clusters <= len(points), "clusters must not exceed the points"
    slots = np.repeat(np.arange(clusters), balanced_sizes(len(points), clusters))
    centres, _ = kmeans_plusplus(points, clusters, random_state=seed)
    assignment = np.zeros(len(points), dtype=np.intp)
    for step in range(MAX_ITERATIONS):
        cost = cdist(points, centres, "sqeuclidean")[:, slots]
        _, columns = linear_sum_assignment(cost)
        updated = slots[columns]
        if step > 0 and np.array_equal(updated, assignment):
            break
        assignment = updated
        centres = cluster_means(points, assignment, clusters)
    return assignment
