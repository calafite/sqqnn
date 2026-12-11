# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""reductions of multilabel problems to binary sqqnn classifiers.

a multilabel target is a binary indicator matrix. each reduction turns it into
binary problems that the closed form sqqnn classifier, or any scikit-learn
binary classifier with predict_proba, can solve.
"""

from sqqnn.multilabel.chains import ClassifierChains
from sqqnn.multilabel.homer import Homer
from sqqnn.multilabel.relevance import BinaryRelevance

__all__ = ["BinaryRelevance", "ClassifierChains", "Homer"]
