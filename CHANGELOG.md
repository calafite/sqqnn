# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Installable `sqqnn` package in a src layout, with `uv` and `uv.lock`.
- `SqqnnClassifier`: binary classifier. `decision_function` is the raw score
  `z`, `expectation` is `tanh(z)`, and `predict_proba` is `[1 - p, p]` with
  `p = (1 + tanh z) / 2`.
- `LlsNeuron` with one or many target columns, and `BasisExpansion`.
- `SqqnnRegressor`, the full neuron trained by Adam or gradient descent, with a
  `random_state` parameter.
- `sqqnn.multiclass.one_vs_rest` and the shared helpers for reductions.
- `sqqnn.evaluation` binary metrics and scorers over scikit-learn.
- `python -m sqqnn.experiments` with the xor, sinc, moons, spirals, wbcd and
  digits experiments. The wbcd experiment keeps the stratified 10-fold
  protocol.
- Tests: golden fixtures from the legacy code, property based tests and the
  scikit-learn estimator checks. Differential tests compare within tolerances
  derived from the conditioning of each design matrix, so they hold across BLAS
  builds and Python versions.
- Ruff, strict mypy, pre-commit, GitHub Actions and
  `scripts/check_conventions.py`.
- Documentation: `README.md`, `docs/architecture.md` (with a note on numerical
  reproducibility of unscaled high degree fits) and a copy of the source
  paper in `docs/paper.pdf`.

### Changed

- Estimators follow the scikit-learn contract. `predict` on the classifier
  returns class labels and the `scale` default is `True`.
- Plots are always saved and only shown with `--show`. Plot libraries are an
  optional extra and are imported on first use.
- `BasisType` is a string enum and a degree below one is rejected.

### Removed

- The flat `core`, `data`, `training`, `tracking` and `utils` modules and
  `main.py`, replaced by the package. The global random generator is replaced
  by `random_state` parameters.
