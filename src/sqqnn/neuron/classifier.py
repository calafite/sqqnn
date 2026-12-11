# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""binary classifier built on the closed form single-qubit neuron.

the classifier is a pipeline of optional scaling, basis expansion and the
closed form neuron. the positive class is the second entry of the sorted class
labels and is encoded as plus one, the other class as minus one.

the model gives one raw score, the pre-activation z. everything else derives
from it, and the contract that the multiclass reductions rely on is:

- decision_function returns z, with no saturation, so it never ties.
- expectation returns the measured expectation value tanh(z), in minus one to
  one. it is the output the paper defines.
- predict_proba returns the probabilities of measuring the qubit in the two
  basis states, as columns for classes_[0] and classes_[1]. the probability of
  the second state is (1 + tanh(z)) / 2, which equals sigmoid(2z), so the
  expectation is two times that probability minus one.
- predict returns the class with the larger probability, which is classes_[1]
  exactly when z is positive. a tie at zero goes to classes_[0].
"""

from typing import Any, Self

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._typing import FloatArray, LabelArray
from sqqnn.features.basis import BasisType
from sqqnn.features.design import design_pipeline
from sqqnn.neuron.closed_form import LlsNeuron

__all__ = ["SqqnnClassifier"]

NEURON_STEP = "neuron"
BINARY_CLASSES = 2


def _encode_targets(labels: LabelArray) -> tuple[LabelArray, FloatArray]:
    """map two class labels onto minus one and plus one.

    the sorted second label becomes plus one.

    returns: the sorted classes and the signed targets.
    raises: ValueError when there are not exactly two classes. the message for
    more than two points to the multiclass reductions.
    """
    classes, indices = np.unique(labels, return_inverse=True)
    if len(classes) < BINARY_CLASSES:
        raise ValueError(
            f"SqqnnClassifier needs 2 classes but y has 1 class: {classes[0]}"
        )
    if len(classes) > BINARY_CLASSES:
        raise ValueError(
            f"Only binary classification is supported. y has {len(classes)} "
            "classes; wrap SqqnnClassifier with a reduction from "
            "sqqnn.multiclass, for example one_vs_rest"
        )
    signed = 2.0 * indices.astype(np.float64) - 1.0
    return classes, signed


class SqqnnClassifier(ClassifierMixin, BaseEstimator):
    """binary single-qubit quantum neural network classifier.

    params: degree and basis of the feature expansion, l2_penalty for the ridge
    variant of the least squares fit, and scale to map each feature onto minus
    one to one before the expansion.
    fitted attributes: classes_, n_features_in_, pipeline_ and coef_, the
    weights of the neuron with shape (n_features_out,).
    """

    def __init__(
        self,
        degree: int = 1,
        basis: BasisType | str = "standard",
        l2_penalty: float = 0.0,
        scale: bool = True,
    ) -> None:
        self.degree = degree
        self.basis = basis
        self.l2_penalty = l2_penalty
        self.scale = scale

    def __sklearn_tags__(self) -> Any:
        """declare the classifier as binary only for the estimator checks."""
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X: FloatArray, y: LabelArray) -> Self:
        """fit the model on two classes.

        params: feature matrix and class labels of any sortable type.
        returns: the fitted estimator.
        raises: ValueError on invalid parameters, invalid data or a number of
        classes other than two.
        """
        features, labels = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(labels)
        classes, signed = _encode_targets(labels)
        steps = design_pipeline(self.degree, self.basis, scale=self.scale).steps
        neuron = LlsNeuron(l2_penalty=self.l2_penalty)
        pipeline = Pipeline([*steps, (NEURON_STEP, neuron)])
        pipeline.fit(features, signed)
        self.classes_ = classes
        self.pipeline_ = pipeline
        return self

    @property
    def coef_(self) -> FloatArray:
        """weights of the neuron, available after fit."""
        check_is_fitted(self)
        coefficients: FloatArray = self.pipeline_.named_steps[NEURON_STEP].coef_
        return coefficients

    def decision_function(self, X: FloatArray) -> FloatArray:
        """compute the raw score z, positive for classes_[1].

        returns: shape (n_samples,).
        raises: NotFittedError before fit, ValueError on invalid data.
        """
        check_is_fitted(self)
        features = validate_data(self, X, reset=False, dtype=np.float64)
        design = self.pipeline_[:-1].transform(features)
        neuron: LlsNeuron = self.pipeline_.named_steps[NEURON_STEP]
        return neuron.activation(design)

    def expectation(self, X: FloatArray) -> FloatArray:
        """compute the expectation value tanh(z) in minus one to one."""
        return np.asarray(np.tanh(self.decision_function(X)))

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """compute the two state probabilities.

        the second column is sigmoid(2z), equal to (1 + tanh(z)) / 2 and more
        accurate for large scores. the first column is its complement, computed
        without cancellation, so both columns stay positive and sum to one.

        returns: shape (n_samples, 2), columns ordered as classes_.
        """
        scores = self.decision_function(X)
        return np.column_stack([expit(-2.0 * scores), expit(2.0 * scores)])

    def predict(self, X: FloatArray) -> LabelArray:
        """predict class labels, classes_[1] when z is positive."""
        indices = (self.decision_function(X) > 0.0).astype(np.intp)
        labels: LabelArray = self.classes_[indices]
        return labels
