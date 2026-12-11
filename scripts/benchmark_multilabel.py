# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""measure the multilabel reductions on a synthetic multilabel problem.

each reduction is fitted with the sqqnn classifier and with logistic
regression on the scikit-learn generator make_multilabel_classification. the
script reports fit and predict time and four scores on a held out part:
exact match, hamming loss, micro F1 and macro F1. results are means over the
data seeds. times depend on the machine and its load, the scores do not.

the data is the generator output, or with the dataset option yeast the real
yeast gene function data from openml, which has correlated labels and needs a
network connection the first time. without a cached copy and without a
connection the script prints the reason and exits with status one.

usage: python scripts/benchmark_multilabel.py [--dataset synthetic|yeast]
[--samples N] [--labels N] [--seeds N] [--chains N]
the output is a markdown table, ready for the methods document.
"""

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.error import URLError

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.datasets import fetch_openml, make_multilabel_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss
from sklearn.model_selection import train_test_split

from sqqnn._typing import FloatArray
from sqqnn.multilabel import BinaryRelevance, ClassifierChains, Homer
from sqqnn.multilabel._validation import IndicatorArray

__all__ = ["main"]

N_FEATURES = 20
SYNTHETIC = "synthetic"
YEAST = "yeast"
TEST_SIZE = 0.25
MAX_ITERATIONS = 1000
HIERARCHY_CLUSTERS = 3


@dataclass(frozen=True)
class Setup:
    """the settings every reduction is built with: a seed and a chain count."""

    seed: int
    chains: int


ModelFactory = Callable[[BaseEstimator | None, Setup], BaseEstimator]


@dataclass(frozen=True)
class Row:
    """one line of the report: a reduction with one base learner."""

    name: str
    base: str
    fit_seconds: float
    predict_seconds: float
    exact_match: float
    hamming: float
    micro_f1: float
    macro_f1: float


def fixed_relevance(base: BaseEstimator | None, setup: Setup) -> BaseEstimator:
    """binary relevance with the threshold 0.5."""
    return BinaryRelevance(base)


def tuned_relevance(base: BaseEstimator | None, setup: Setup) -> BaseEstimator:
    """binary relevance with thresholds tuned for F1 on a validation split."""
    return BinaryRelevance(base, threshold="tuned", random_state=setup.seed)


def single_chain(base: BaseEstimator | None, setup: Setup) -> BaseEstimator:
    """one classifier chain with a random order."""
    return ClassifierChains(base, random_state=setup.seed)


def ensemble_chains(base: BaseEstimator | None, setup: Setup) -> BaseEstimator:
    """an ensemble of classifier chains with random orders."""
    return ClassifierChains(base, n_chains=setup.chains, random_state=setup.seed)


def hierarchy(base: BaseEstimator | None, setup: Setup) -> BaseEstimator:
    """a hierarchy of multilabel classifiers."""
    return Homer(base, n_clusters=HIERARCHY_CLUSTERS, random_state=setup.seed)


MODELS: tuple[tuple[str, ModelFactory], ...] = (
    ("BinaryRelevance", fixed_relevance),
    ("BinaryRelevance tuned", tuned_relevance),
    ("ClassifierChains", single_chain),
    ("ClassifierChains ensemble", ensemble_chains),
    ("Homer", hierarchy),
)


def learners() -> tuple[tuple[str, BaseEstimator | None], ...]:
    """the base learners compared: the sqqnn classifier and logistic regression."""
    return (
        ("sqqnn", None),
        ("logreg", LogisticRegression(max_iter=MAX_ITERATIONS)),
    )


def measure(
    model: BaseEstimator,
    train: tuple[FloatArray, IndicatorArray],
    test: tuple[FloatArray, IndicatorArray],
) -> tuple[float, float, float, float, float, float]:
    """fit a model and score it on the held out part.

    returns: fit seconds, predict seconds, exact match, hamming loss, micro F1
    and macro F1.
    """
    started = time.perf_counter()
    model.fit(*train)
    fitted = time.perf_counter()
    predictions = model.predict(test[0])
    predicted = time.perf_counter()
    truth = test[1]
    return (
        fitted - started,
        predicted - fitted,
        float((predictions == truth).all(axis=1).mean()),
        float(hamming_loss(truth, predictions)),
        float(f1_score(truth, predictions, average="micro", zero_division=0)),
        float(f1_score(truth, predictions, average="macro", zero_division=0)),
    )


def load_problem(
    dataset: str, samples: int, labels: int, seed: int
) -> tuple[FloatArray, IndicatorArray]:
    """build the features and the indicator matrix of a dataset.

    params: the dataset name, and for the synthetic one the sample and label
    counts and the seed of the generator.
    returns: features and an int64 indicator matrix.
    raises: ValueError for an unknown dataset name, ConnectionError when the
    yeast data is not cached and cannot be downloaded from openml.
    """
    if dataset == YEAST:
        try:
            bunch = fetch_openml("yeast", version=4, as_frame=False)
        except (URLError, TimeoutError) as error:
            raise ConnectionError(
                "the yeast data is not cached and could not be downloaded from "
                f"openml ({error}); connect to the network once or use the "
                f"'{SYNTHETIC}' dataset"
            ) from error
        return bunch.data.astype(np.float64), bunch.target.astype(np.int64)
    if dataset != SYNTHETIC:
        raise ValueError(f"dataset must be '{SYNTHETIC}' or '{YEAST}', got {dataset!r}")
    features, targets = make_multilabel_classification(
        n_samples=samples, n_features=N_FEATURES, n_classes=labels, random_state=seed
    )
    return features, targets.astype(np.int64)


def run_seed(dataset: str, samples: int, labels: int, setup: Setup) -> list[Row]:
    """measure every reduction with every learner on one problem."""
    seed = setup.seed
    features, targets = load_problem(dataset, samples, labels, seed)
    split = train_test_split(features, targets, test_size=TEST_SIZE, random_state=seed)
    train = (split[0], split[2].astype(np.int64))
    test = (split[1], split[3].astype(np.int64))
    rows = []
    for base_name, base in learners():
        for name, factory in MODELS:
            values = measure(factory(base, setup), train, test)
            rows.append(Row(name, base_name, *values))
    return rows


def mean_of(group: list[Row], field: str) -> float:
    """average one numeric field over rows."""
    return float(np.mean([getattr(row, field) for row in group]))


def average(runs: list[list[Row]]) -> list[Row]:
    """average the rows of several seeds, keeping the order of the first."""
    averaged = []
    for position, first in enumerate(runs[0]):
        group = [run[position] for run in runs]
        averaged.append(
            Row(
                first.name,
                first.base,
                mean_of(group, "fit_seconds"),
                mean_of(group, "predict_seconds"),
                mean_of(group, "exact_match"),
                mean_of(group, "hamming"),
                mean_of(group, "micro_f1"),
                mean_of(group, "macro_f1"),
            )
        )
    return averaged


def format_table(rows: list[Row]) -> str:
    """render rows as a markdown table."""
    lines = [
        "| reduction | base | fit s | predict s | exact match | hamming loss "
        "| micro F1 | macro F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.name} | {row.base} | {row.fit_seconds:.2f} "
            f"| {row.predict_seconds:.3f} | {row.exact_match:.3f} "
            f"| {row.hamming:.3f} | {row.micro_f1:.3f} | {row.macro_f1:.3f} |"
        )
    return "\n".join(lines)


def main(arguments: list[str]) -> int:
    """run the benchmark and print the table.

    params: command line arguments, see the module description.
    returns: process exit status, zero on success and one when the yeast data
    cannot be loaded, with the reason printed to the error stream.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[SYNTHETIC, YEAST], default=SYNTHETIC)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--labels", type=int, default=17)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--chains", type=int, default=10)
    options = parser.parse_args(arguments)
    setups = [Setup(seed, options.chains) for seed in range(options.seeds)]
    try:
        runs = [
            run_seed(options.dataset, options.samples, options.labels, setup)
            for setup in setups
        ]
    except ConnectionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(format_table(average(runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
