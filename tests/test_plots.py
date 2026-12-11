# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the plots, run on the headless backend."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from sqqnn._typing import FloatArray, LabelArray
from sqqnn.neuron import SqqnnClassifier
from sqqnn.visualisation import plots
from sqqnn.visualisation.plots import (
    PLOTS_HINT,
    file_name,
    plot_convergence,
    plot_decision_boundary,
    plot_scores,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def blobs() -> tuple[FloatArray, LabelArray]:
    """two separated blobs in the plane."""
    features, labels = make_blobs(
        n_samples=40, centers=[(-2, -2), (2, 2)], random_state=0
    )
    return np.asarray(features), np.asarray(labels)


def is_png(path: Path) -> bool:
    """tell whether a file starts with the png signature."""
    return path.read_bytes()[:8] == PNG_SIGNATURE


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("XOR Convergence Over Time", "xor_convergence_over_time.png"),
        ("WBCD: Impact of Basis Degree", "wbcd_impact_of_basis_degree.png"),
        ("  Spirals: Fourier Basis Boundary ", "spirals_fourier_basis_boundary.png"),
        ("a/b\\c", "abc.png"),
    ],
)
def test_file_name_is_safe_and_lower_case(title: str, expected: str) -> None:
    """punctuation is dropped and words are joined with underscores."""
    assert file_name(title) == expected


def test_file_name_without_usable_characters_is_rejected() -> None:
    """a title of only symbols raises a value error."""
    with pytest.raises(ValueError, match="no usable characters"):
        file_name("???")


def test_convergence_plot_is_saved(tmp_path: Path) -> None:
    """a convergence curve is written as a png file in the folder."""
    path = plot_convergence([1.0, 0.5, 0.25], "Test Curve", folder=tmp_path / "out")
    assert path == tmp_path / "out" / "test_curve.png"
    assert is_png(path)


def test_long_history_is_thinned(tmp_path: Path) -> None:
    """a history of many epochs still plots."""
    history = list(np.linspace(1.0, 0.0, 5000))
    assert is_png(plot_convergence(history, "Long Curve", folder=tmp_path))


def test_empty_history_is_rejected(tmp_path: Path) -> None:
    """nothing to plot raises a value error."""
    with pytest.raises(ValueError, match="empty"):
        plot_convergence([], folder=tmp_path)


def test_score_bars_are_saved(tmp_path: Path) -> None:
    """one bar per value is drawn and saved."""
    path = plot_scores([1, 2, 3], [0.9, 0.95, 0.97], "Scores", folder=tmp_path)
    assert is_png(path)


@pytest.mark.parametrize(("values", "scores"), [([], []), ([1, 2], [0.5])])
def test_score_bars_reject_bad_input(
    tmp_path: Path, values: list[int], scores: list[float]
) -> None:
    """empty or unequal lists raise a value error."""
    with pytest.raises(ValueError, match="equal length"):
        plot_scores(values, scores, folder=tmp_path)


def test_decision_boundary_is_saved(tmp_path: Path) -> None:
    """the regions of a fitted classifier are drawn with the data."""
    features, labels = blobs()
    model = SqqnnClassifier().fit(features, labels)
    path = plot_decision_boundary(
        model, features, labels, "Boundary", folder=tmp_path, resolution=0.1
    )
    assert is_png(path)


def test_decision_boundary_rejects_bad_input(tmp_path: Path) -> None:
    """more than two features and a non positive resolution raise."""
    features, labels = blobs()
    model = SqqnnClassifier().fit(features, labels)
    with pytest.raises(ValueError, match="two features"):
        plot_decision_boundary(model, np.ones((4, 3)), labels[:4], folder=tmp_path)
    with pytest.raises(ValueError, match="resolution"):
        plot_decision_boundary(model, features, labels, folder=tmp_path, resolution=0.0)


def test_show_opens_the_window_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """the show flag calls the window function exactly once."""
    calls: list[str] = []

    def record() -> None:
        """remember that the window function was called."""
        calls.append("shown")

    monkeypatch.setattr("matplotlib.pyplot.show", record)
    plot_convergence([1.0, 0.5], "Quiet", folder=tmp_path)
    assert calls == []
    plot_convergence([1.0, 0.5], "Loud", folder=tmp_path, show=True)
    assert calls == ["shown"]


def test_missing_libraries_give_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """without matplotlib the error says how to install the plots extra."""
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match="plots extra") as caught:
        plot_convergence([1.0], folder=tmp_path)
    assert str(caught.value) == PLOTS_HINT


def test_importing_the_module_does_not_import_matplotlib() -> None:
    """the optional libraries are loaded lazily, checked in a fresh process."""
    code = (
        "import sys, sqqnn.visualisation.plots; "
        "assert 'matplotlib' not in sys.modules and 'seaborn' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_theme_cannot_be_modified() -> None:
    """the shared theme is read only, so no caller can change it for others."""
    with pytest.raises(TypeError):
        plots.THEME["axes.grid"] = False  # type: ignore[index]


def test_plotting_leaves_the_process_environment_alone(tmp_path: Path) -> None:
    """a plot never writes to the environment of the process."""
    before = dict(os.environ)
    plot_convergence([1.0, 0.5], "Quiet Env", folder=tmp_path)
    assert dict(os.environ) == before


def test_batched_prediction_equals_one_shot() -> None:
    """predicting a mesh in slices gives the same labels as predicting at once."""
    features, labels = blobs()
    model = SqqnnClassifier().fit(features, labels)
    points = np.random.default_rng(0).uniform(-4, 4, size=(257, 2))
    batched = plots._predict_batches(model, points, batch=50)
    np.testing.assert_array_equal(batched, model.predict(points))
