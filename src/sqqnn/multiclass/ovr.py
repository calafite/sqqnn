# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""one-versus-rest reduction.

reference: Rifkin and Klautau, "in defense of one-vs-all classification",
journal of machine learning research 5 (2004), 101-141.

how it works: one binary classifier is trained per class, with that class as
the positive class and every other class as the negative class. a sample gets
the class whose classifier reports the highest raw score.

cost: K models trained on all samples, and K model evaluations per
prediction, for K classes.

compatibility with the closed form sqqnn: each binary problem is the paper
classifier on an indicator target, so the weights are the same least squares
solution as the legacy multi-output fit. the scikit-learn implementation is
used as it is. the sqqnn classifier gives its raw pre-activation as decision
function, so the arg max is taken before the tanh and saturated outputs do not
tie. the tanh of each raw score equals the legacy per class output.

a single class in the labels raises a value error before any fitting.
"""

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.multiclass import OneVsRestClassifier

from sqqnn.multiclass._validation import check_labels, default_estimator

__all__ = ["OneVsRest", "one_vs_rest"]


class OneVsRest(OneVsRestClassifier):
    """one-versus-rest classifier that refuses a single class.

    the scikit-learn class falls back to a constant predictor with a warning
    when only one class is present. a reduction with one class is almost
    always a data mistake, so this subclass raises instead.
    """

    def fit(self, X: Any, y: Any, **fit_params: Any) -> "OneVsRest":
        """fit one binary classifier per class.

        raises: ValueError when the labels hold fewer than two classes.
        """
        check_labels(y)
        super().fit(X, y, **fit_params)
        return self


def one_vs_rest(estimator: BaseEstimator | None = None) -> OneVsRest:
    """build a one-versus-rest classifier around a binary learner.

    params: a binary classifier with predict_proba or decision_function, or
    none for the default sqqnn classifier.
    returns: an unfitted scikit-learn meta-estimator. fitting clones the
    learner once per class and the fitted classes keep their original labels.
    raises: TypeError when the learner is not a usable classifier.
    """
    return OneVsRest(default_estimator(estimator))
