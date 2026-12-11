# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the public api of the package root."""

import subprocess
import sys

import sqqnn


def test_every_public_name_resolves() -> None:
    """each name in the public list is an attribute of the package."""
    for name in sqqnn.__all__:
        assert hasattr(sqqnn, name), name


def test_public_names_are_the_documented_ones() -> None:
    """the curated api lists the estimators and building blocks."""
    assert set(sqqnn.__all__) == {
        "BasisExpansion",
        "BasisType",
        "LlsNeuron",
        "OptimiserKind",
        "SqqnnClassifier",
        "SqqnnRegressor",
        "__version__",
        "one_vs_rest",
    }


def test_import_does_not_load_plotting_libraries() -> None:
    """importing the package in a fresh process never imports matplotlib or seaborn."""
    code = (
        "import sys, sqqnn; "
        "assert 'matplotlib' not in sys.modules and 'seaborn' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_package_exposes_version() -> None:
    """the package reports the version of the installed metadata."""
    assert sqqnn.__version__ == "0.1.0"
