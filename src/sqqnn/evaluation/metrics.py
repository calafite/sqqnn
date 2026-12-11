# author: Walter Linhares
# created: 2026-08-05
# modified: 2026-12-11
"""binary classification metrics, as thin names over scikit-learn.

the legacy project computed its own confusion counts. every number here comes
from scikit-learn instead. the module only fixes the project vocabulary:
sensitivity is recall of the positive class, specificity is recall of the
negative class, and a metric with no predicted or no actual positives is zero
instead of undefined.

labels are given as a pair, negative first. the default pair is minus one and
plus one, the encoding of the sqqnn classifier and of the experiments.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from sqqnn._typing import LabelArray

__all__ = ["DEFAULT_LABELS", "BinaryReport", "binary_report", "binary_scorers"]

DEFAULT_LABELS: tuple[int, int] = (-1, 1)


@dataclass(frozen=True)
class BinaryReport:
    """the five headline numbers of a binary classifier, each between 0 and 1."""

    accuracy: float
    precision: float
    sensitivity: float
    specificity: float
    f1_score: float

    def as_dict(self) -> dict[str, float]:
        """return the numbers keyed by their names."""
        return asdict(self)


def _check_labels(
    y_true: LabelArray, y_pred: LabelArray, labels: Sequence[Any]
) -> None:
    """require two distinct labels that cover every given value.

    raises: ValueError when the pair is not two distinct labels, or when the
    truth or the prediction holds a value outside the pair.
    """
    if len(labels) != len(DEFAULT_LABELS) or labels[0] == labels[1]:
        raise ValueError(f"labels must be two distinct values, got {tuple(labels)}")
    known = np.asarray(labels)
    unknown = ~np.isin(np.concatenate([y_true, y_pred]), known)
    if np.any(unknown):
        raise ValueError(f"values outside the labels {tuple(labels)} found")


def binary_report(
    y_true: LabelArray, y_pred: LabelArray, labels: Sequence[Any] = DEFAULT_LABELS
) -> BinaryReport:
    """score predicted labels against the truth.

    params: true labels, predicted labels, and the pair (negative, positive).
    returns: the report. undefined ratios, such as precision without any
    predicted positive, are reported as zero.
    raises: ValueError on a bad label pair or on values outside the pair.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    _check_labels(y_true, y_pred, labels)
    precision, recall, f_score, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), average=None, zero_division=0
    )
    return BinaryReport(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision[1]),
        sensitivity=float(recall[1]),
        specificity=float(recall[0]),
        f1_score=float(f_score[1]),
    )


def binary_scorers(labels: Sequence[Any] = DEFAULT_LABELS) -> dict[str, Any]:
    """build scorers for model selection tools such as cross validation.

    the names match the fields of the report, so a cross validation result
    can be read with the same vocabulary.

    params: the pair (negative, positive).
    returns: a dictionary from metric name to a scikit-learn scorer.
    raises: ValueError when the pair is not two distinct labels.
    """
    negative, positive = labels
    if negative == positive:
        raise ValueError(f"labels must be two distinct values, got {tuple(labels)}")
    return {
        "accuracy": make_scorer(accuracy_score),
        "precision": make_scorer(precision_score, pos_label=positive, zero_division=0),
        "sensitivity": make_scorer(recall_score, pos_label=positive, zero_division=0),
        "specificity": make_scorer(recall_score, pos_label=negative, zero_division=0),
        "f1_score": make_scorer(f1_score, pos_label=positive, zero_division=0),
    }
