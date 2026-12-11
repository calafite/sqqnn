# author: Walter Linhares
# created: 2026-08-07
# modified: 2026-12-11
"""plots for the experiments: convergence, score bars and decision regions.

matplotlib and seaborn are optional dependencies, installed with the plots
extra. they are imported on the first plot, and a missing library raises an
import error that says how to install it, so the rest of the package works
without them.

every plot is saved as a png file and its path is returned. the plot window
only opens when asked, so runs on a machine without a display work.
"""

import importlib
import re
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from sqqnn._typing import FloatArray, LabelArray

__all__ = [
    "DEFAULT_FOLDER",
    "PLOTS_HINT",
    "file_name",
    "plot_convergence",
    "plot_decision_boundary",
    "plot_scores",
]

PLOTS_HINT = (
    "plotting needs matplotlib and seaborn, install them with the plots extra: "
    "pip install 'sqqnn[plots]' or uv sync --extra plots"
)
DEFAULT_FOLDER = Path(".data")
MAX_POINTS = 1000
PLOT_DIMENSIONS = 2
BATCH_POINTS = 100_000
LINE_COLOUR = "#2563EB"
DPI = 300
THEME: Mapping[str, Any] = MappingProxyType(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.titlesize": 16,
        "axes.labelsize": 12,
        "axes.titleweight": "bold",
        "axes.titlepad": 18,
        "figure.figsize": (9, 6),
    }
)


class Predictor(Protocol):
    """anything with a predict method, such as a fitted classifier."""

    def predict(self, X: FloatArray) -> LabelArray:
        """return one label per row."""
        ...


def _load_libraries() -> tuple[Any, Any]:
    """import matplotlib and seaborn on first use.

    the process environment is never changed here, so importing the plot
    libraries has no side effect beyond the import itself.

    returns: the pyplot module and the seaborn module.
    raises: ImportError with install instructions when a library is missing.
    """
    try:
        pyplot = importlib.import_module("matplotlib.pyplot")
        seaborn = importlib.import_module("seaborn")
    except ImportError as error:
        raise ImportError(PLOTS_HINT) from error
    return pyplot, seaborn


def _theme(seaborn: Any) -> AbstractContextManager[Any]:
    """return a context in which figures use the project look.

    the look only applies inside the context, so global plot settings of the
    caller are not changed.
    """
    manager: AbstractContextManager[Any] = seaborn.axes_style("white", rc=dict(THEME))
    return manager


def file_name(title: str) -> str:
    """turn a plot title into a safe lower case file name.

    keeps letters, digits, spaces, underscores and hyphens, then joins words
    with underscores.

    returns: the name with a png extension.
    raises: ValueError when nothing is left of the title.
    """
    kept = re.sub(r"[^A-Za-z0-9 _-]", "", title).strip().lower()
    name = kept.replace(" ", "_")
    if not name:
        raise ValueError(f"title {title!r} has no usable characters for a file name")
    return f"{name}.png"


def _finish(pyplot: Any, figure: Any, title: str, folder: Path, show: bool) -> Path:
    """lay out, save, optionally show and close a figure.

    the folder is created when missing.

    returns: the path of the saved file.
    """
    folder.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    path = folder / file_name(title)
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    if show:
        pyplot.show()
    pyplot.close(figure)
    return path


def plot_convergence(
    history: Sequence[float],
    title: str = "Model Convergence",
    metric: str = "loss",
    folder: Path = DEFAULT_FOLDER,
    *,
    show: bool = False,
) -> Path:
    """plot a training curve against the epoch number.

    histories longer than one thousand points are thinned by a fixed stride, so
    long runs stay light to draw.

    params: values per epoch, title, metric name for the axis, output folder.
    returns: the path of the saved image.
    raises: ValueError for an empty history, ImportError without plot libraries.
    """
    if len(history) == 0:
        raise ValueError("history is empty, nothing to plot")
    pyplot, seaborn = _load_libraries()
    epochs = list(range(1, len(history) + 1))
    values = list(history)
    stride = max(1, len(values) // MAX_POINTS)
    epochs, values = epochs[::stride], values[::stride]
    with _theme(seaborn):
        figure, axes = pyplot.subplots()
        seaborn.lineplot(x=epochs, y=values, color=LINE_COLOUR, linewidth=2.5, ax=axes)
        axes.fill_between(epochs, values, color=LINE_COLOUR, alpha=0.1)
        axes.set_title(title)
        axes.set_xlabel("Epochs")
        axes.set_ylabel(metric.capitalize())
        return _finish(pyplot, figure, title, folder, show)


def plot_scores(
    values: Sequence[Any],
    scores: Sequence[float],
    title: str = "Hyperparameter Search",
    parameter: str = "degree",
    folder: Path = DEFAULT_FOLDER,
    *,
    show: bool = False,
) -> Path:
    """plot one bar per tried parameter value, labelled with its score.

    params: tried values, their scores, title, parameter name for the axis.
    returns: the path of the saved image.
    raises: ValueError when the lists are empty or differ in length.
    """
    if len(values) == 0 or len(values) != len(scores):
        raise ValueError("values and scores must be non empty and of equal length")
    pyplot, seaborn = _load_libraries()
    with _theme(seaborn):
        figure, axes = pyplot.subplots()
        seaborn.barplot(
            x=list(values),
            y=list(scores),
            hue=list(values),
            palette="mako",
            legend=False,
            ax=axes,
        )
        for container in axes.containers:
            axes.bar_label(
                container, fmt="%.4f", padding=3, fontsize=10, color="#333333"
            )
        lower, upper = axes.get_ylim()
        axes.set_ylim(lower, upper * 1.05)
        axes.set_title(title)
        axes.set_xlabel(parameter.replace("_", " ").title())
        axes.set_ylabel("Primary Score")
        return _finish(pyplot, figure, title, folder, show)


def _decision_grid(
    features: FloatArray, resolution: float
) -> tuple[FloatArray, FloatArray]:
    """build the mesh covering the data with a margin of half a unit."""
    margin = 0.5
    x_axis = np.arange(
        features[:, 0].min() - margin, features[:, 0].max() + margin, resolution
    )
    y_axis = np.arange(
        features[:, 1].min() - margin, features[:, 1].max() + margin, resolution
    )
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    return grid_x, grid_y


def _predict_batches(
    model: Predictor, points: FloatArray, batch: int = BATCH_POINTS
) -> LabelArray:
    """predict a large mesh in slices, so the design matrix stays small.

    returns: one label per point, in the order of the points.
    """
    parts = [
        model.predict(points[start : start + batch])
        for start in range(0, len(points), batch)
    ]
    return np.concatenate(parts)


def plot_decision_boundary(
    model: Predictor,
    features: FloatArray,
    labels: LabelArray,
    title: str = "Decision Boundary",
    folder: Path = DEFAULT_FOLDER,
    resolution: float = 0.01,
    *,
    show: bool = False,
) -> Path:
    """plot the predicted regions of a two dimensional classifier with the data.

    the regions are the predictions on a fine mesh, drawn as filled contours,
    coloured by the position of the predicted class among the sorted labels.

    params: fitted classifier, two column features, their labels, title,
    output folder and mesh step.
    returns: the path of the saved image.
    raises: ValueError unless the features have exactly two columns and the
    resolution is positive.
    """
    if features.ndim != PLOT_DIMENSIONS or features.shape[1] != PLOT_DIMENSIONS:
        raise ValueError(
            f"decision plots need two features, got shape {features.shape}"
        )
    if resolution <= 0.0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    pyplot, seaborn = _load_libraries()
    grid_x, grid_y = _decision_grid(features, resolution)
    points = np.c_[grid_x.ravel(), grid_y.ravel()]
    classes = np.unique(labels)
    regions = np.searchsorted(classes, _predict_batches(model, points))
    regions = regions.reshape(grid_x.shape)
    with _theme(seaborn):
        figure, axes = pyplot.subplots()
        axes.contourf(grid_x, grid_y, regions, alpha=0.4, cmap="RdBu_r")
        seaborn.scatterplot(
            x=features[:, 0],
            y=features[:, 1],
            hue=labels,
            palette="RdBu_r",
            edgecolor="white",
            linewidth=1.2,
            s=70,
            legend=False,
            ax=axes,
        )
        axes.set_title(title)
        axes.set_xlabel("Feature 1")
        axes.set_ylabel("Feature 2")
        return _finish(pyplot, figure, title, folder, show)
