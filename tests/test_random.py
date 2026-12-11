# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the random state helper."""

import numpy as np
import pytest

from sqqnn import __version__
from sqqnn._random import make_rng


def test_equal_seeds_give_equal_streams() -> None:
    """two generators from the same integer draw the same numbers."""
    first = make_rng(7).uniform(size=5)
    second = make_rng(7).uniform(size=5)
    assert np.array_equal(first, second)


def test_integer_seed_matches_numpy_default_rng() -> None:
    """an integer seed is the same as numpy default_rng with that seed."""
    expected = np.random.default_rng(42).uniform(-np.pi, np.pi, size=4)
    assert np.array_equal(make_rng(42).uniform(-np.pi, np.pi, size=4), expected)


def test_numpy_integer_seed_is_accepted() -> None:
    """numpy integer scalars are valid seeds."""
    assert np.array_equal(
        make_rng(np.int64(3)).uniform(size=3), make_rng(3).uniform(size=3)
    )


def test_generator_is_returned_unchanged() -> None:
    """an existing generator is shared, not copied."""
    generator = np.random.default_rng(1)
    assert make_rng(generator) is generator


def test_legacy_random_state_is_reproducible() -> None:
    """a legacy random state gives a generator that depends only on its state."""
    first = make_rng(np.random.RandomState(5)).uniform(size=3)
    second = make_rng(np.random.RandomState(5)).uniform(size=3)
    assert np.array_equal(first, second)


def test_none_gives_independent_generators() -> None:
    """without a seed two generators differ."""
    assert not np.array_equal(
        make_rng(None).uniform(size=8), make_rng(None).uniform(size=8)
    )


def test_negative_seed_is_rejected() -> None:
    """a negative seed raises a value error."""
    with pytest.raises(ValueError, match="negative"):
        make_rng(-1)


@pytest.mark.parametrize("value", [1.5, "7", True])
def test_other_types_are_rejected(value: object) -> None:
    """floats, strings and booleans raise a type error."""
    with pytest.raises(TypeError, match="random_state"):
        make_rng(value)  # type: ignore[arg-type]


def test_package_exposes_version() -> None:
    """the package reports the version of the installed metadata."""
    assert __version__ == "0.1.0"
