# sqqnn

Single-qubit quantum neural network (SQQNN) as scikit-learn estimators, after
"Regression and Classification with Single-Qubit Quantum Neural Networks"
([arXiv 2412.09486](https://arxiv.org/abs/2412.09486)). A copy of the paper is
kept in the repository: [docs/paper.pdf](docs/paper.pdf).

A single qubit circuit reduces to one rotation, so the classifier is a linear
model on an additive basis expansion of the features, followed by a tanh
activation. Its weights come from one closed form least squares solve, with no
gradient descent. A second model, the full neuron, is trained by gradient descent
for regression.

- `SqqnnClassifier`: binary classifier, closed form fit.
- `one_vs_rest`: multiclass classification from the binary classifier.
- `SqqnnRegressor`: regression with the full neuron, trained by gradient descent.
- `LlsNeuron`, `BasisExpansion`: the building blocks, also usable on their own.

## Install

The project uses [uv](https://docs.astral.sh/uv/) and needs Python 3.12 or newer.

```sh
git clone https://github.com/calafite/sqqnn
cd sqqnn
uv sync                 # runtime and development dependencies, from uv.lock
uv sync --extra plots   # also matplotlib and seaborn, needed by the plots
```

## Quickstart

A binary classifier is a normal scikit-learn estimator.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score

from sqqnn import SqqnnClassifier

features, labels = load_breast_cancer(return_X_y=True)
model = SqqnnClassifier(degree=2)
scores = cross_val_score(model, features, labels, cv=5)
print(f"accuracy {scores.mean():.3f}")
```

The classifier gives the raw score `z`, the expectation value `tanh(z)` and the
probabilities of the two basis states.

```python
model.fit(features, labels)
raw = model.decision_function(features)
expectation = model.expectation(features)
probabilities = model.predict_proba(features)
```

More than two classes need a reduction. One-versus-rest is available now.

```python
from sklearn.datasets import load_digits

from sqqnn import SqqnnClassifier, one_vs_rest

features, labels = load_digits(return_X_y=True)
model = one_vs_rest(SqqnnClassifier(degree=2)).fit(features, labels)
print(f"accuracy {model.score(features, labels):.3f}")
```

Regression uses the full neuron and a seed for the start angles.

```python
import numpy as np

from sqqnn import SqqnnRegressor

features = np.linspace(-3, 3, 40).reshape(-1, 1)
targets = np.sin(features).ravel()
model = SqqnnRegressor(epochs=200, learning_rate=0.05, random_state=0)
model.fit(features, targets)
print(f"final loss {model.loss_history_[-1]:.4f}")
```

## Experiments

Six experiments run from the command line: `xor`, `sinc`,
`moons`, `spirals`, `wbcd` and `digits`. Plots are saved in `.data/`, which git
ignores.

```sh
uv run python -m sqqnn.experiments --help
uv run python -m sqqnn.experiments wbcd digits
uv run python -m sqqnn.experiments --no-plots
```

## Layout

```
src/sqqnn/
  features/     basis expansion, scaling, design pipeline
  neuron/       closed form neuron, classifier, variational regressor, optimisers
  multiclass/   reductions of multiclass problems (one-versus-rest)
  evaluation/   binary metrics over scikit-learn
  experiments/  the six experiments and their command line
  visualisation/ plots and terminal styling
tests/          unit, differential, property and estimator contract tests
docs/           architecture and design notes
```

`docs/architecture.md` explains the design, the data flow and the contract that
multiclass reductions build on.

## Development workflow

```sh
uv sync --locked                    # install exactly what uv.lock pins
uv run ruff format .                # format
uv run ruff check .                 # lint
uv run mypy                         # strict type check
uv run python scripts/check_conventions.py   # headers, comments, docstrings
uv run pytest -q                    # tests
uv run pre-commit install           # run the checks before every commit
```

Source files follow the conventions in `docs/architecture.md`: a three line
header, lowercase comments, a docstring on every module, class and function, and
no lambdas. `scripts/check_conventions.py` enforces them, in pre-commit and in CI.
