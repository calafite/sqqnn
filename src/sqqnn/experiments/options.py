# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""settings shared by all experiments."""

from dataclasses import dataclass
from pathlib import Path

from sqqnn.visualisation.plots import DEFAULT_FOLDER

__all__ = ["RANDOM_SEED", "ExperimentOptions"]

RANDOM_SEED = 42


@dataclass(frozen=True)
class ExperimentOptions:
    """how to run an experiment.

    plots turns plot files on or off, folder is where they are saved, and show
    also opens a window for each plot.
    """

    plots: bool = True
    folder: Path = DEFAULT_FOLDER
    show: bool = False
