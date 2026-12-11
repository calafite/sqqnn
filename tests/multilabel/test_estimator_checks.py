# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""scikit-learn estimator checks for the multilabel reductions.

the generic checks were written for single output classifiers. they feed one
dimensional integer targets, multiclass targets, strings and continuous values,
which a multilabel estimator must reject because its target is an indicator
matrix. every check that cannot apply is listed with the reason, and the
behaviour it would test is covered by targeted tests in the other files of
this directory. checks that can apply run unchanged.
"""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

from conftest import estimator_checks
from sqqnn.multilabel import BinaryRelevance, ClassifierChains, Homer

NOT_01 = "the check fits a target with values other than 0 and 1, so it is no indicator"
SKLEARN_MESSAGE = (
    "the check expects the scikit-learn unknown label type message, ours is the "
    "indicator matrix message"
)
SATURATED = (
    "closed form sqqnn probabilities reach exactly one for samples far from the "
    "data, which is a valid probability, and the check demands values strictly "
    "below one"
)
ONE_CLUSTER = (
    "the generic checks force n_clusters to one, which cannot split a label "
    "node, so Homer rejects it with a value error"
)

INDICATOR_CHECKS = MappingProxyType(
    {
        "check_estimators_dtypes": f"{NOT_01}, built from integer features",
        "check_dtype_object": (
            "the check passes an object dtype target, which we reject because "
            f"targets must be numeric or boolean; {SKLEARN_MESSAGE}"
        ),
        "check_classifier_data_not_an_array": f"{NOT_01}, it uses 1 and 2",
        "check_classifiers_one_label": (
            "the check fits a one dimensional constant target, ours needs a "
            "matrix, and constant labels have their own tests"
        ),
        "check_classifiers_classes": (
            "the check fits one dimensional string and integer class labels, "
            "ours needs an indicator matrix"
        ),
        "check_classifiers_train": (
            "the check needs a classes attribute and one dimensional "
            "predictions, ours predicts a matrix with one column per label"
        ),
        "check_classifiers_regression_target": (
            f"the check fits a continuous target; {SKLEARN_MESSAGE}"
        ),
        "check_classifier_not_supporting_multiclass": (
            "the check fits a one dimensional three class target and expects "
            "the message only binary classification is supported, ours is the "
            "indicator matrix message"
        ),
        "check_fit2d_1feature": (
            f"{NOT_01}, and it expects a message about the feature count"
        ),
    }
)
HOMER_CHECKS = MappingProxyType(
    {
        "check_dont_overwrite_parameters": ONE_CLUSTER,
        "check_methods_subset_invariance": ONE_CLUSTER,
        "check_fit2d_1sample": ONE_CLUSTER,
        "check_fit2d_predict1d": ONE_CLUSTER,
    }
)
PROBABILITY_CHECKS = MappingProxyType(
    {"check_classifiers_multilabel_output_format_predict_proba": SATURATED}
)


def expected_failures(estimator: BaseEstimator) -> Mapping[str, str]:
    """map each estimator to the generic checks that cannot apply to it.

    params: the estimator under test.
    returns: check names with the written reason each is expected to fail.
    """
    failures = dict(INDICATOR_CHECKS)
    if isinstance(estimator, Homer):
        failures.update(HOMER_CHECKS)
    uses_sqqnn = estimator.get_params()["estimator"] is None
    if uses_sqqnn and not isinstance(estimator, Homer):
        failures.update(PROBABILITY_CHECKS)
    return failures


@estimator_checks(
    [
        BinaryRelevance(),
        BinaryRelevance(LogisticRegression()),
        ClassifierChains(random_state=0),
        ClassifierChains(LogisticRegression(), n_chains=2, random_state=0),
        Homer(random_state=0),
        Homer(LogisticRegression(), random_state=0),
    ],
    expected_failures,
)
def test_sklearn_api_contract(
    estimator: BaseEstimator, check: Callable[[BaseEstimator], None]
) -> None:
    """the reductions pass every generic check that fits a multilabel target."""
    check(estimator)
