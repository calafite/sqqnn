# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""predictor for labels that never change in the training data.

a binary learner cannot be fitted on a single class, and scikit-learn
learners and the sqqnn classifier raise an error when asked to. in a
multilabel problem a label that is zero or one for every training sample is
common, especially in small subsets such as the nodes of a label tree. such a
label gets a constant predictor that always repeats the value it saw, so the
reductions never crash on it.

the wrapper in this module decides per label which of the two to fit, so the
reductions and the scikit-learn meta-estimators below them stay unaware of
constant labels.
"""

from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._typing import FloatArray
from sqqnn.multilabel._validation import IndicatorArray

__all__ = ["ConstantClassifier", "ConstantFallback"]

INDICATOR_CLASSES = np.array([0, 1])


class ConstantClassifier(ClassifierMixin, BaseEstimator):
    """binary classifier that repeats the single label value it was fitted on.

    the classes are always zero and one, so its probabilities have the same
    two columns as any other binary learner. the value of the label is the
    only fitted state, and the features are checked but otherwise ignored.
    fitted attributes: classes_ and value_.
    """

    def fit(self, X: Any, y: Any) -> Self:
        """remember the one value of the label.

        params: features and a one dimensional label that must hold a single
        value, either zero or one.
        returns: the fitted estimator.
        raises: ValueError when the label holds no value, several values, or
        a value other than zero and one.
        """
        _, labels = validate_data(self, X, y)
        values = np.unique(labels)
        if len(values) != 1 or values[0] not in INDICATOR_CLASSES:
            raise ValueError(
                "a constant label must hold exactly one value, either 0 or 1, "
                f"got {values.tolist()}"
            )
        self.value_ = int(values[0])
        self.classes_ = INDICATOR_CLASSES
        return self

    def predict(self, X: Any) -> IndicatorArray:
        """repeat the fitted value for every sample.

        returns: shape (n_samples,) with dtype int64.
        """
        check_is_fitted(self)
        features = validate_data(self, X, reset=False)
        return np.full(len(features), self.value_, dtype=np.int64)

    def predict_proba(self, X: Any) -> FloatArray:
        """give probability one to the fitted value and zero to the other.

        returns: shape (n_samples, 2) with columns for the classes zero and one.
        """
        labels = self.predict(X)
        present = labels.astype(np.float64)
        return np.column_stack([1.0 - present, present]).astype(np.float64)


class ConstantFallback(ClassifierMixin, BaseEstimator):
    """fit the given learner, or a constant predictor when the label is constant.

    invariants: the learner is cloned and never fitted in place. both outcomes
    expose predict and predict_proba with the same two classes, so callers
    treat them the same way.
    params: a binary classifier with predict_proba.
    fitted attributes: model_, the fitted learner or constant predictor, and
    classes_.
    """

    def __init__(self, estimator: BaseEstimator) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: Any) -> Self:
        """fit the learner on a label with two values, else the constant one.

        params: features and a one dimensional label.
        returns: the fitted estimator.
        raises: whatever the learner raises for invalid data.
        """
        is_constant = len(np.unique(np.asarray(y))) == 1
        model = ConstantClassifier() if is_constant else clone(self.estimator)
        self.model_ = model.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: Any) -> IndicatorArray:
        """predict the label with the fitted model."""
        check_is_fitted(self)
        labels: IndicatorArray = self.model_.predict(X)
        return labels

    def predict_proba(self, X: Any) -> FloatArray:
        """predict the two class probabilities with the fitted model."""
        check_is_fitted(self)
        probabilities: FloatArray = self.model_.predict_proba(X)
        return probabilities
