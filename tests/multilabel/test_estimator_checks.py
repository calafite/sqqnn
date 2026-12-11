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

from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

from conftest import estimator_checks
from sqqnn.multilabel import BinaryRelevance, ClassifierChains, Homer

NOT_INDICATOR = "the check fits a target that is not a binary indicator matrix"
SINGLE_OUTPUT = "the check needs a single output target, ours is an indicator matrix"
SATURATED = (
    "closed form sqqnn probabilities reach exactly zero or one for far samples, "
    "and the check demands values strictly inside the interval"
)
ONE_CLUSTER = (
    "the generic checks force n_clusters to one, which cannot split a label "
    "node, so Homer rejects it with a value error"
)

INDICATOR_CHECKS = {
    "check_estimators_dtypes": NOT_INDICATOR,
    "check_dtype_object": NOT_INDICATOR,
    "check_classifier_data_not_an_array": NOT_INDICATOR,
    "check_classifiers_one_label": SINGLE_OUTPUT,
    "check_classifiers_classes": SINGLE_OUTPUT,
    "check_classifiers_train": NOT_INDICATOR,
    "check_classifiers_regression_target": NOT_INDICATOR,
    "check_classifier_not_supporting_multiclass": SINGLE_OUTPUT,
    "check_fit2d_1feature": NOT_INDICATOR,
}
HOMER_CHECKS = {
    "check_dont_overwrite_parameters": ONE_CLUSTER,
    "check_methods_subset_invariance": ONE_CLUSTER,
    "check_fit2d_1sample": ONE_CLUSTER,
    "check_fit2d_predict1d": ONE_CLUSTER,
}
PROBABILITY_CHECKS = {
    "check_classifiers_multilabel_output_format_predict_proba": SATURATED,
}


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
