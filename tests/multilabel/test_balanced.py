# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for balanced k-means."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_array_equal
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from sqqnn.multilabel._balanced import balanced_kmeans, balanced_sizes


def means_of(points: np.ndarray, assignment: np.ndarray, clusters: int) -> np.ndarray:
    """the mean point of every cluster of an assignment."""
    members = [points[assignment == cluster] for cluster in range(clusters)]
    return np.vstack([group.mean(axis=0) for group in members])


def assigned_cost(points: np.ndarray, assignment: np.ndarray, clusters: int) -> float:
    """total squared distance of points to the means of their own clusters."""
    centres = means_of(points, assignment, clusters)
    return float(((points - centres[assignment]) ** 2).sum())


def best_cost(points: np.ndarray, assignment: np.ndarray, clusters: int) -> float:
    """lowest total squared distance to the same centres for the same sizes."""
    centres = means_of(points, assignment, clusters)
    slots = np.repeat(np.arange(clusters), np.bincount(assignment, minlength=clusters))
    cost = cdist(points, centres, "sqeuclidean")[:, slots]
    rows, columns = linear_sum_assignment(cost)
    return float(cost[rows, columns].sum())


def partition_of(assignment: np.ndarray) -> frozenset[frozenset[int]]:
    """the groups of a clustering, without caring how clusters are numbered."""
    groups: dict[int, set[int]] = {}
    for point, cluster in enumerate(assignment):
        groups.setdefault(int(cluster), set()).add(point)
    return frozenset(frozenset(group) for group in groups.values())


@given(count=st.integers(1, 200), clusters=st.integers(1, 200))
def test_sizes_differ_by_at_most_one_and_sum_to_the_count(
    count: int, clusters: int
) -> None:
    """sizes are floor or ceiling of the mean and add up to the points."""
    clusters = min(clusters, count)
    sizes = balanced_sizes(count, clusters)
    assert sizes.sum() == count
    assert sizes.max() - sizes.min() <= 1
    assert sizes.max() == -(-count // clusters)
    assert sizes.min() >= 1


def test_sizes_of_a_uneven_split_put_larger_clusters_first() -> None:
    """ten points in four clusters give three, three, two and two."""
    assert_array_equal(balanced_sizes(10, 4), [3, 3, 2, 2])


@settings(deadline=None, max_examples=60)
@given(
    points=arrays(
        np.float64,
        st.tuples(st.integers(1, 30), st.integers(1, 5)),
        elements=st.sampled_from([0.0, 1.0]),
    ),
    clusters=st.integers(1, 30),
    seed=st.integers(0, 2**31 - 1),
)
def test_cluster_sizes_stay_balanced_for_any_points(
    points: np.ndarray, clusters: int, seed: int
) -> None:
    """sizes differ by at most one, even for duplicated and all zero points."""
    clusters = min(clusters, len(points))
    assignment = balanced_kmeans(points, clusters, seed)
    counts = np.bincount(assignment, minlength=clusters)
    assert assignment.shape == (len(points),)
    assert_array_equal(np.sort(counts)[::-1], balanced_sizes(len(points), clusters))
    assert counts.max() <= -(-len(points) // clusters)


def test_well_separated_groups_are_recovered() -> None:
    """two far apart groups of equal size end up in two clusters."""
    rng = np.random.default_rng(0)
    left = rng.normal(0.0, 0.1, size=(8, 3))
    right = rng.normal(10.0, 0.1, size=(8, 3))
    assignment = balanced_kmeans(np.vstack([left, right]), 2, seed=1)
    assert len(set(assignment[:8])) == 1
    assert len(set(assignment[8:])) == 1
    assert assignment[0] != assignment[8]


def test_balance_is_enforced_even_when_one_group_is_larger() -> None:
    """a group of nine near points and one of three are cut into six and six."""
    rng = np.random.default_rng(2)
    big = rng.normal(0.0, 0.1, size=(9, 2))
    small = rng.normal(10.0, 0.1, size=(3, 2))
    assignment = balanced_kmeans(np.vstack([big, small]), 2, seed=0)
    assert_array_equal(np.bincount(assignment), [6, 6])


def test_result_is_deterministic_for_a_seed() -> None:
    """equal seeds give equal assignments."""
    points = np.random.default_rng(3).normal(size=(20, 4))
    first = balanced_kmeans(points, 4, seed=7)
    second = balanced_kmeans(points, 4, seed=7)
    assert_array_equal(first, second)


@pytest.mark.parametrize("clusters", [2, 3])
@pytest.mark.parametrize("data_seed", range(40))
def test_result_is_a_fixed_point_of_the_alternating_steps(
    clusters: int, data_seed: int
) -> None:
    """no reassignment to the final centres lowers the total squared distance."""
    points = np.random.default_rng(data_seed).normal(size=(14, 3))
    assignment = balanced_kmeans(points, clusters, seed=data_seed)
    own = assigned_cost(points, assignment, clusters)
    assert own <= best_cost(points, assignment, clusters) + 1e-9


def test_the_seed_changes_the_starting_centres() -> None:
    """different seeds reach different groupings on points without structure."""
    points = np.random.default_rng(3).normal(size=(20, 4))
    groupings = {
        partition_of(balanced_kmeans(points, 4, seed=seed)) for seed in range(10)
    }
    assert len(groupings) > 1


def test_one_cluster_and_one_cluster_per_point() -> None:
    """the extreme cluster counts give one group and singletons."""
    points = np.random.default_rng(4).normal(size=(6, 2))
    assert_array_equal(balanced_kmeans(points, 1, seed=0), np.zeros(6))
    singletons = balanced_kmeans(points, 6, seed=0)
    assert_array_equal(np.sort(singletons), np.arange(6))


def test_more_clusters_than_points_is_an_invariant_violation() -> None:
    """callers must not ask for more clusters than points."""
    with pytest.raises(AssertionError, match="must not exceed"):
        balanced_kmeans(np.zeros((2, 2)), 3, seed=0)
