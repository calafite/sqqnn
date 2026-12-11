# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""shared pytest configuration and fixtures.

plots always use the headless backend, so tests never open a window. golden
fixtures hold outputs of the legacy implementation and are loaded read only.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.utils.estimator_checks import parametrize_with_checks

FIXTURE_DIR = Path(__file__).parent / "fixtures"

GoldenLoader = Callable[[str], dict[str, NDArray[np.float64]]]
TestFunction = TypeVar("TestFunction", bound=Callable[..., Any])
ExpectedFailures = Callable[[BaseEstimator], Mapping[str, str]]


def pytest_configure(config: pytest.Config) -> None:
    """force the headless plotting backend before any test imports it."""
    os.environ["MPLBACKEND"] = "Agg"


@pytest.fixture(scope="session")
def golden() -> GoldenLoader:
    """provide a loader for the golden arrays of one legacy fixture file."""

    def load(name: str) -> dict[str, NDArray[np.float64]]:
        """read every array of the named fixture file into memory."""
        with np.load(FIXTURE_DIR / f"legacy_{name}.npz") as archive:
            return {key: archive[key] for key in archive.files}

    return load


def estimator_checks(
    estimators: Sequence[BaseEstimator],
    expected_failures: ExpectedFailures | None = None,
) -> Callable[[TestFunction], TestFunction]:
    """typed wrapper around the scikit-learn estimator check parametrizer.

    the library helper is untyped, so this wrapper restores the type of the
    decorated test. skipped checks must be given with a written reason.

    params: estimators to check, and an optional function that maps an
    estimator to a dictionary from check name to the reason it is expected to
    fail.
    returns: a decorator that parametrizes the test over estimator and check.
    """
    decorator = parametrize_with_checks(
        list(estimators), expected_failed_checks=expected_failures
    )
    return cast(Callable[[TestFunction], TestFunction], decorator)
