# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""parameter grid evaluation on top of scikit-learn grid search.

this replaces the hand written grid, tracker and run record classes of the
original script. candidates are scored with the library grid search, which
refits nothing: the experiments only need the scores. the experiment then
refits the best candidate itself, on the training part only.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV

from sqqnn._typing import FloatArray, LabelArray

__all__ = ["SearchResult", "evaluate_grid", "holdout_split", "short_name"]

NESTED_PREFIX = "estimator__"


def short_name(name: str) -> str:
    """drop the prefix that meta-estimators put on the parameters of their learner."""
    return name.removeprefix(NESTED_PREFIX)


@dataclass(frozen=True)
class SearchResult:
    """scores of every candidate of a grid.

    means and stds map a metric name to one value per candidate, in the order
    of params. the primary metric decides the best candidate, higher is
    better, and the first one wins a tie.
    """

    params: list[dict[str, Any]]
    means: dict[str, FloatArray]
    stds: dict[str, FloatArray]
    primary: str

    @property
    def best_index(self) -> int:
        """position of the best candidate by the primary metric."""
        return int(np.argmax(self.means[self.primary]))

    @property
    def best_params(self) -> dict[str, Any]:
        """parameters of the best candidate."""
        return self.params[self.best_index]

    def values_of(self, name: str) -> list[Any]:
        """the value of one parameter for every candidate, by its short name."""
        return [
            {short_name(key): value for key, value in candidate.items()}[name]
            for candidate in self.params
        ]


def holdout_split(
    train_size: int, test_size: int
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """describe one train and test split over stacked train and test rows.

    the rows of the training data come first, then the rows of the test data.

    returns: a one element list of index arrays, usable as a cv argument.
    raises: ValueError when a part is empty.
    """
    if train_size < 1 or test_size < 1:
        raise ValueError("train and test parts must both hold at least one sample")
    train = np.arange(train_size)
    test = np.arange(train_size, train_size + test_size)
    return [(train, test)]


def evaluate_grid(
    estimator: BaseEstimator,
    grid: Mapping[str, Sequence[Any]],
    data: tuple[FloatArray, LabelArray],
    cv: Any,
    scoring: Mapping[str, Any],
    primary: str,
) -> SearchResult:
    """score every combination of a parameter grid.

    errors inside a candidate are raised, never turned into a score.

    params: the estimator, the grid of values per parameter, features and
    labels, a scikit-learn cv argument, the scorers by name and the name of
    the primary scorer.
    returns: the means and standard deviations over the folds.
    raises: ValueError when the primary name is not a scorer.
    """
    if primary not in scoring:
        raise ValueError(f"primary metric {primary!r} is not in the scoring names")
    search = GridSearchCV(
        estimator,
        param_grid=dict(grid),
        scoring=dict(scoring),
        refit=False,
        cv=cv,
        error_score="raise",
    )
    search.fit(*data)
    results = search.cv_results_
    return SearchResult(
        params=list(results["params"]),
        means={name: np.asarray(results[f"mean_test_{name}"]) for name in scoring},
        stds={name: np.asarray(results[f"std_test_{name}"]) for name in scoring},
        primary=primary,
    )
