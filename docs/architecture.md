# Architecture

This document explains how `sqqnn` is built, why, and the contracts that other
code (the multiclass and multilabel reductions) relies on. The readme covers
installing and using the package. Method notes for each reduction family live in
`docs/methods/`.

## 1. Purpose and scope

`sqqnn` implements the single-qubit quantum neural network (SQQNN) of
"Regression and Classification with Single-Qubit Quantum Neural Networks"
(arXiv 2412.09486) as scikit-learn estimators.

The central fact of the paper (arXiv 2412.09486, a copy is in
[`docs/paper.pdf`](paper.pdf)) is that the circuit reduces to one rotation. With
`z = w . phi(x)`, where `phi` is an additive basis expansion of the features and
`w` the weights, the rotation angle is `beta = arccos(tanh(z))`. Measuring the
qubit gives the expectation value `<Z> = tanh(z)` and the probability of the
first basis state `P(|0>) = (1 + tanh z) / 2 = sigmoid(2z)`. The classifier is
therefore a linear model followed by tanh, and its weights follow from linear
least squares on the inverse activation of the targets:

```
w = pinv(Phi) @ arctanh(clip(y, -(1 - eps), 1 - eps))
```

The ridge variant solves `(Phi^T Phi + l2 I) w = Phi^T arctanh(y)`. There is no
gradient descent and no quantum hardware in this package: the quantum circuit is
simulated by its closed form.

A second model, the full neuron, keeps three data dependent rotations and two
trainable ones. It has no closed form, so it is trained by gradient descent. It
is used for regression.

Out of scope: running circuits on a simulator or a device, and any entanglement
across qubits.

## 2. Constraints

- Python 3.12 or newer. The CI matrix is 3.12, 3.13 and 3.14.
- Runtime dependencies are numpy, scipy and scikit-learn. Plotting is optional.
- Every estimator follows the scikit-learn contract: parameters are stored
  verbatim by `__init__`, validation happens in `fit`, fitted attributes end with
  an underscore, and `clone` works.
- No global mutable state. Randomness only enters through `random_state`.
- Source conventions of the project owner, see section 9.

## 3. Context and building blocks

```mermaid
C4Context
  title sqqnn system context
  Person(user, "Researcher", "fits, tunes and benchmarks SQQNN models")
  System(sqqnn, "sqqnn", "SQQNN estimators, reductions, experiments")
  System_Ext(sklearn, "scikit-learn", "pipelines, model selection, metrics, base classes")
  System_Ext(numpy, "numpy and scipy", "linear algebra and special functions")
  System_Ext(plots, "matplotlib and seaborn", "optional plots")
  Rel(user, sqqnn, "imports, runs experiments")
  Rel(sqqnn, sklearn, "extends and uses")
  Rel(sqqnn, numpy, "uses")
  Rel(sqqnn, plots, "uses when installed")
```

```mermaid
flowchart LR
  subgraph features
    BE[BasisExpansion]
    SC[symmetric_scaler]
    DP[design_pipeline]
  end
  subgraph neuron
    LN[LlsNeuron]
    CL[SqqnnClassifier]
    RG[SqqnnRegressor]
    OP[optimisers]
    PR[projections]
  end
  subgraph multiclass
    VA[_validation]
    OV[one_vs_rest]
  end
  EV[evaluation.metrics]
  EX[experiments]
  VI[visualisation]
  SC --> DP
  BE --> DP
  DP --> CL
  LN --> CL
  DP --> RG
  OP --> RG
  PR --> RG
  CL --> OV
  VA --> OV
  CL --> EX
  RG --> EX
  OV --> EX
  EV --> EX
  VI --> EX
```

### Directory and module structure

| path | responsibility |
| --- | --- |
| `src/sqqnn/__init__.py` | version and the curated public api |
| `src/sqqnn/_typing.py` | `FloatArray` and `LabelArray` aliases |
| `src/sqqnn/_random.py` | `make_rng`: turns `random_state` into a numpy generator |
| `features/basis.py` | `BasisType` enum, `BasisExpansion` transformer, `expand_basis` |
| `features/scaling.py` | `symmetric_scaler`: min-max scaling onto minus one to one |
| `features/design.py` | `design_pipeline`: optional scaling, then the basis |
| `neuron/closed_form.py` | `LlsNeuron`: least squares neuron, one or many target columns |
| `neuron/classifier.py` | `SqqnnClassifier`: binary classifier |
| `neuron/variational.py` | `SqqnnRegressor` and the functions that train the full neuron |
| `neuron/projections.py` | closed form output and derivatives of the full neuron |
| `neuron/optimisers.py` | `Adam`, `GradientDescent`, `OptimiserKind` |
| `multiclass/_validation.py` | helpers shared by every reduction |
| `multiclass/ovr.py` | `one_vs_rest` |
| `multilabel/relevance.py` | `BinaryRelevance`: one model per label with fixed or tuned thresholds; method notes in `docs/methods/multilabel.md` |
| `multilabel/chains.py` | `ClassifierChains`: one classifier chain or an ensemble of chains with random orders |
| `multilabel/homer.py` | `Homer`: hierarchy of multilabel classifiers over a balanced label tree |
| `multilabel/_balanced.py` | balanced k-means that groups the labels of a tree node |
| `multilabel/_constant.py` | constant predictor for labels that never change in the training data |
| `multilabel/_validation.py` | indicator matrix, learner and count checks shared by the three reductions |
| `evaluation/metrics.py` | binary metrics and scorers over scikit-learn |
| `experiments/` | the six experiments, their reports and the command line |
| `visualisation/` | plots (optional dependency) and terminal styling |

Dependency direction: `experiments` depends on everything, `multiclass` on
`neuron`, `neuron` on `features`, and nothing depends on `experiments` or
`visualisation` except the experiments. Plot libraries are imported on first use.

## 4. Data flow

Binary classification, with `scale=True`:

```
X (n, d) -> MinMaxScaler(-1, 1) -> BasisExpansion -> Phi (n, m) -> LlsNeuron
y labels -> +1 for classes_[1], -1 for classes_[0] --------------> weights (m,)

predict:  X -> same pipeline -> Phi -> z = Phi @ w -> sign(z) -> classes_
```

Shapes: `m = 1 + d * degree` for the standard and Chebyshev bases and
`m = 1 + 2 * d * degree` for the Fourier basis. The first column of `Phi` is a
constant one, so the neuron needs no intercept.

Full neuron regression: the target is scaled into minus one to one, three angle
vectors `Phi @ alpha`, `Phi @ beta`, `Phi @ gamma` feed the closed form output of
five weighted terms, and Adam or gradient descent minimises the mean squared
error against the scaled target. Predictions are scaled back.

## 5. Interfaces and contracts

### Estimators

| class | key parameters | fitted attributes |
| --- | --- | --- |
| `BasisExpansion(degree=1, basis="standard")` | degree at least 1, basis in standard, chebyshev, fourier | `n_features_in_`, `n_features_out_` |
| `LlsNeuron(epsilon=1e-16, l2_penalty=0.0)` | clip distance, ridge penalty | `coef_`, `n_features_in_` |
| `SqqnnClassifier(degree=1, basis="standard", l2_penalty=0.0, scale=True)` | as named | `classes_`, `pipeline_`, `coef_` |
| `SqqnnRegressor(degree, basis, scale=False, optimiser="adam", learning_rate=0.1, l2_penalty=0.0, epochs=100, random_state=None)` | as named | `params_`, `loss_history_`, `design_pipeline_`, `target_scaler_` |

`BasisType` and `OptimiserKind` are string enums, so `basis="fourier"` and
`basis=BasisType.FOURIER` are the same parameter. Defaults are plain strings,
because scikit-learn requires default parameters of a primitive type.

### Reduction contract (what multiclass and multilabel code builds on)

`LlsNeuron`:

- `fit(design, targets)`: `design` already carries its bias column. `targets`
  must lie in `[-1, 1]`, else `ValueError`. They may be one dimensional or a
  matrix with one column per output. Several columns are independent problems
  solved together.
- `coef_` has shape `(n_features,)` for one dimensional targets and
  `(n_targets, n_features)` for a matrix, like the scikit-learn linear models.
- `activation(design)` returns the pre-activation `z`, shape `(n,)` or
  `(n, n_targets)`. `predict(design)` returns `tanh(z)`.

`SqqnnClassifier`, binary only (more than two classes raises `ValueError` that
points to `sqqnn.multiclass`). `classes_[1]` is the positive class and is encoded
as plus one, `classes_[0]` as minus one.

- `decision_function(X)` returns the raw score `z`, shape `(n,)`. It does not
  saturate, so it never ties. Use it for arg max style decoders.
- `expectation(X)` returns `<Z> = tanh(z)` in minus one to one.
- `predict_proba(X)` returns shape `(n, 2)`, columns ordered as `classes_`. The
  second column is `P(|0>) = (1 + tanh z) / 2`, computed as `sigmoid(2z)` for
  accuracy, so `2 * proba[:, 1] - 1 == expectation(X)`. The first column is
  `sigmoid(-2z)`, which keeps both columns positive and summing to one even for
  large scores. Use it for sum and probability style decoders.
- `predict(X)` returns `classes_[1]` exactly when `z > 0`. A tie at zero goes to
  `classes_[0]`.

`sqqnn.multiclass._validation` (shared by every reduction):

| function | purpose |
| --- | --- |
| `default_estimator(estimator)` | `None` becomes `SqqnnClassifier()`, anything else is checked and returned unchanged |
| `check_binary_learner(estimator)` | needs `fit` and `predict_proba` or `decision_function`, else `TypeError` |
| `check_labels(y)` | returns sorted `classes` and `intp` indices, `ValueError` for fewer than two classes or a non 1d input |
| `raw_score(estimator, X)` | `decision_function` when present, else the probability of the second class |
| `positive_probability(estimator, X)` | `predict_proba(X)[:, 1]`, not clipped |
| `clip_probabilities(p)` | clip into `[1e-7, 1 - 1e-7]` (`PROBABILITY_FLOOR`) before logs or ratios |

Rules for every reduction:

1. A reduction is a meta-estimator with `estimator=None` first. It stores
   parameters verbatim, clones the learner per sub-problem, and ends fitted
   attributes with an underscore.
2. `classes_` holds the original labels of any dtype, and `predict` returns them.
3. Argmax decoders use `decision_function`. Sum decoders use `predict_proba`
   with clipping. Raw scores of different models are never summed, because they
   are not on a common scale.
4. Ties break towards the lowest class index. Randomness comes only from
   `random_state`.
5. A single class in the labels raises `ValueError`.

`one_vs_rest(estimator=None)` returns an `OneVsRest`, a scikit-learn
`OneVsRestClassifier` that refuses a single class. Its decision is the arg max of
the raw scores, and `tanh` of each per class score equals the legacy multiclass
output.

### Utilities

- `make_rng(random_state)`: an integer seeds a fresh generator, a generator is
  shared, `None` is unseeded. The integer path equals `numpy.random.default_rng`.
- `design_pipeline(degree, basis, scale=...)`: the unfitted pipeline from raw
  features to the design matrix. Reductions that need the same input handling as
  `SqqnnClassifier` should build on it.

## 6. Algorithms

- Basis expansion, standard: powers of each column. Chebyshev: the recurrence
  `T_k = 2 x T_(k-1) - T_(k-2)`, computed in a loop. Fourier: for each frequency
  `k`, a block of `sin(k pi x)` then a block of `cos(k pi x)`. Cost is
  `O(n d degree)`.
- Closed form fit: pseudo inverse (SVD) without penalty, which also handles rank
  deficient designs by the minimum norm solution. A penalty uses the normal
  equations. Cost is `O(n m^2)`.
- Full neuron: the output is `sum_i w_i(theta, omega) * v_i(alpha, beta, gamma)`
  over five terms, and derivatives are products of those same sines and cosines,
  evaluated once per step. Training is full batch, and the loss recorded for an
  epoch is the loss before its update.
- Adam: bias corrected first and second moment averages, as in the original paper
  of Kingma and Ba. The optimisers work on one flat parameter vector, so they are
  element wise and independent of parameter order.

## 7. Invariants

- The first column of a design matrix is exactly one.
- The neuron output is an expectation value, so it stays in `[-1, 1]`.
- `LlsNeuron` targets lie in `[-1, 1]`.
- `predict_proba` rows sum to one and `2 p - 1` equals the expectation.
- Equal seeds give equal fits. Fits never change global random state.
- Estimators never mutate their input arrays.

## 8. Design decisions

| decision | alternatives rejected | reason and trade-off |
| --- | --- | --- |
| Estimators follow the scikit-learn contract | custom `fit` returning tuples, as the legacy pipelines did | grid search, cross validation, cloning and meta-estimators come for free. The cost is validation overhead on every call |
| Classifier is a `Pipeline` of scaler, basis, neuron | one monolithic class | each step is reusable and tested alone, and reductions can share the design step |
| Raw score `z` is the decision function | `tanh(z)` as decision function (legacy) | tanh saturates to exactly one for large scores and ties break arbitrarily. Probabilities use `sigmoid(2z)` for the same reason |
| Multi-output neuron instead of one model per class inside it | per class loops in the pipeline | one `pinv` serves all columns, and one-versus-rest reuses the binary classifier through scikit-learn |
| `MinMaxScaler` instead of the legacy scaler | keep a custom class | it reproduces the legacy formula, including constant columns, and is a maintained library. A test keeps the legacy formula as an oracle |
| `random_state` per estimator, `Generator` underneath | one global generator (legacy) | results no longer depend on how many fits ran before. Integer seeds map to `default_rng`, which keeps legacy draw order reproducible |
| One flat parameter vector for the optimisers | dictionary of named parameters (legacy) | simpler, element wise, no key bookkeeping |
| Frozen dataclasses and string enums for closed choices | plain strings and dictionaries | typos fail loudly, and instances cannot be changed by accident |
| `GridSearchCV` with `refit=False` in the experiments | custom grid and tracker classes | less code and the same splits. The best candidate is refitted on the training part only, so test data never leaks into plots |
| Renderer choice set by the command line, not by the plot code | setting it when plots are imported, as the legacy code did | changing the process environment is a hidden global side effect for library users. The command line passes the environment to a helper, so the helper is testable |
| Plot libraries as an optional extra, imported lazily | hard dependency | the estimators work on machines without matplotlib, and the error for a missing library says how to install it |
| String default parameters, for example `basis="standard"` | enum defaults | scikit-learn checks require primitive defaults |

## 9. Source conventions

These are mandatory and checked by `scripts/check_conventions.py` (pre-commit and
CI), on top of ruff and mypy:

- The first three lines of every Python file are the header
  `# author: Walter Linhares`, `# created: <date>`, `# modified: <date>`. The
  created date is the first commit date of the file and never changes.
- All comments and docstrings are lowercase, in simple English, with no
  em-dashes and no code snippets. Acronyms and proper nouns keep their case.
- Every module, class and function, private ones included, has a docstring that
  states purpose, invariants, algorithm, parameters, returns and failures where
  useful. Inline comments are not scattered through code.
- Names use snake_case, at most two words where practical, no cryptic
  abbreviations and no single letters (the scikit-learn arguments `X` and `y` are
  the only exception). Constants are in SCREAMING_SNAKE_CASE. Modules define
  `__all__` and hide the rest behind a leading underscore.
- Small pure functions, frozen dataclasses and enums for closed choices, no
  lambdas, no mutable globals, assertions for invariants, and `ValueError` or
  `TypeError` at boundaries. Errors are never swallowed.
- The checker also rejects cryptic abbreviations, a mutable module level value
  in package code, `global` statements and any use of the process environment
  outside the command line entry point.
- When a library does the job, use the library. Custom code needs a note in its
  docstring saying why no library fits.

## 10. Dependencies

| dependency | why |
| --- | --- |
| numpy | arrays, linear algebra (`pinv`, `solve`), the random generator |
| scipy | `special.expit`, the numerically stable sigmoid used for probabilities |
| scikit-learn | estimator base classes, pipeline, min-max scaling, one-versus-rest, grid search, metrics, input validation, datasets for the experiments |
| matplotlib, seaborn (extra `plots`) | the experiment plots |
| pytest, pytest-cov, hypothesis | tests, coverage, property based tests |
| ruff | formatter and linter |
| mypy | strict static typing |
| pre-commit | runs the checks before each commit |
| uv, `uv_build` | environment management, the locked install and the build backend |
| GitHub Actions (`checkout`, `setup-uv`) | run the checks on every pull request |

All versions are pinned in `uv.lock`, resolved to the latest stable releases.

## 11. Build, test and release

```sh
uv sync --locked          # from a clean checkout, deterministic
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run python scripts/check_conventions.py
uv run pytest -q
uv run pre-commit run --all-files
```

CI runs the same steps on Python 3.12, 3.13 and 3.14. The build backend is
`uv_build`, and the package ships `py.typed`.

Versioning follows SemVer. The changelog is `CHANGELOG.md`.

## 12. Testing strategy

- Differential tests against golden fixtures. `tests/fixtures/legacy_*.npz` hold
  outputs of the pre-refactor code (feature matrices, classifier decision values
  for binary and multiclass data, least squares weights, gradients and seeded
  regression fits). See `tests/fixtures/README.md` for provenance. The new
  package reproduces them within a tolerance derived from the condition number
  of each design matrix, see "Numerical reproducibility" below, with the
  documented exceptions after it.
- Property based tests (hypothesis) on the basis expansion (no cross terms,
  Chebyshev equals cosine of the angle, Fourier bounded), the scaler, the
  optimisers, the neuron (recovers consistent targets), the projections (analytic
  derivatives equal finite differences) and the parameter container.
- scikit-learn `parametrize_with_checks` on `BasisExpansion`, `SqqnnClassifier`
  and `SqqnnRegressor`. One check is skipped with a written reason: the full
  neuron cannot be expected to reach a score of 0.5 on the generic regression
  dataset, because its loss is not convex. `LlsNeuron` is not run through the
  generic regressor checks, because they fit arbitrary real targets and the
  neuron accepts only targets in minus one to one by design.
- The readme examples are executed by a test.
- The conventions checker has its own tests.

### Numerical reproducibility

Results of the closed form fit are reproducible across machines only as far as
the problem is well conditioned. No BLAS or LAPACK build promises the same bits
as another one, and the standard library `pow`, `sin` and `cos` are accurate to
about one ulp, not exactly rounded. For this reason no test demands bitwise
equality across platforms.

What to expect:

- Unscaled polynomial designs are ill conditioned. On the breast cancer data
  the unscaled design has a condition number of about 1.5e6 at degree 1, 2.4e11
  at degree 2 and 1e17 at degree 3, where it is also numerically rank deficient
  (rank 64 of 91 columns). Scaling to minus one to one brings every one of them
  below 3e3. The default `scale=True` therefore gives stable results.
- Fitted values on the training rows change by at most about the condition
  number times 2.2e-16. For the unscaled degree 3 design that is up to 1e-3 in
  the output, and seven OpenBLAS kernels (Haswell, SkylakeX, Sandybridge,
  Nehalem, Prescott, Zen and Core2) moved it by up to
  2.4e-4. Scores on held out rows are counts of correct labels, so they can
  move by a few samples: the unscaled degree 4 cross validation mean on the
  breast cancer data was 0.9596, 0.9614 or 0.9649 depending on the kernel (up
  to two samples of 569), and its deviation 0.0294 to 0.0322. Rank deficient
  scaled designs, such as the digits with constant pixels, can move an accuracy
  by one test image.
- To get reproducible results, keep `scale=True`, or add a small `l2_penalty`.
  A ridge penalty removes the rank deficiency. Report unscaled high degree
  scores with this uncertainty in mind.

How the tests handle it (`tests/numerics.py`, tested in
`tests/test_numerics.py`):

- Feature matrices are compared with `assert_array_max_ulp`, with a bound of 4
  ulps.
- Legacy differential tests compute the condition number of the design that is
  actually solved: the ratio of the largest singular value to the smallest one
  the pseudo inverse keeps, or the condition number of the ridge normal
  equations. The tolerance on the output is 16 times that number times machine
  epsilon, with a floor of 1e-9, so well conditioned cases stay tight, and a
  ceiling of 1e-2, because a larger error is a wrong solver and not rounding.
  The residual norm and the predicted labels are compared too, and labels may
  differ only for samples within the tolerance of the decision boundary.
- A mutant solver without the inverse tanh, and one with a wrong penalty, are
  part of the suite and must be rejected by these checks.
- Cross validation and holdout scores are exact only where the design has full
  rank and a tight tolerance. Elsewhere they are compared within three samples.
- To see the platform effect on one machine, run the tests with
  `OPENBLAS_CORETYPE=Haswell` (or `Zen`, `Core2`, `Sandybridge`) and
  `OMP_NUM_THREADS=1`.

Documented deviations from the legacy outputs:

1. Two scaled digits fits without a penalty (degree 2 and 3) have rank deficient
   design matrices. The pseudo inverse cuts off tiny singular values, and a
   rounding difference of the scaler moves weights of the cut columns. The
   predicted labels still agree, and the test uses a looser tolerance there.
2. A large step gradient descent run (`gd`, learning rate 0.1) is chaotic, so
   rounding differences of 1e-16 grow to visible differences after about 30
   epochs. That case is compared for the first 24 epochs only.

Other intentional behavior changes:

- The random generator. The legacy code drew all initial angles from one global
  generator seeded with 42, so the second experiment of a run started from a
  stream position that depended on the first. Now each experiment has its own
  seed. Seed 42 reproduces a legacy fit that started from a fresh generator. The
  sinc experiment, which is very seed dependent (most seeds end near an error of
  0.1), uses a seed found by scanning, and says so in its module description.
- `predict` on the classifier returns class labels, not raw outputs.
- Plot windows only open with `--show`, and plots are always saved.
- The legacy `degree=0` (bias only) is rejected, and degrees must be integers.

## 13. Debugging

- Compare against the legacy numbers with the fixtures, for example
  `np.load("tests/fixtures/legacy_classification.npz")`.
- Ill conditioned fits: inspect `np.linalg.svd` of the design matrix. A scaled
  input (`scale=True`) is almost always better conditioned. Results of unscaled
  high degree fits can differ across BLAS builds, see "Numerical
  reproducibility". `OPENBLAS_CORETYPE=Haswell` reproduces such a difference on
  a single machine.
- Gradient problems: the property test of the projections compares analytic and
  finite difference derivatives, and the same test on the loss localises a wrong
  term.
- A failing scikit-learn check names the contract that broke. Run one with
  `pytest -k check_name`.

## 14. Operational behavior

The package is a library. It does no I/O except the optional plot files and the
experiment command line. Failures raise exceptions and nothing is retried. Fits
are deterministic for a fixed seed on a fixed machine and library version.
Estimators are not thread safe during `fit` (they mutate themselves), but fitted
estimators are read only, so concurrent `predict` calls are safe.

## 15. Risks and technical debt

- The closed form needs the inverse of tanh, so targets are clipped by epsilon.
  With the default `1e-16` the clipped score is about 18.7, so the fit is very
  sensitive to the exact border of the target.
- The full neuron is non convex and seed dependent. There is no multi start
  helper yet.
- `OneVsRest` inherits the scikit-learn behavior of normalising probabilities
  across classes, which erases the per class expectation scale.
- The experiments use one fixed split for three of the six experiments.
- Reductions beyond one-versus-rest (pairwise, codes, trees, discriminant,
  multilabel) are developed on top of the contract in section 5.

## 16. Glossary

- Basis expansion: mapping each feature to powers, Chebyshev terms or Fourier
  terms, with a leading constant column.
- Design matrix: the expanded features, one row per sample.
- Expectation value: `<Z>`, the average measurement outcome, in minus one to one.
- LLS: linear least squares.
- Pre-activation: the weighted sum `z` before tanh.
- Reduction: turning a multiclass or multilabel problem into binary problems.
- SQQNN: single-qubit quantum neural network.
