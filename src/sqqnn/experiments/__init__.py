# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""the six experiments of the project, run from code or the command line.

    python -m sqqnn.experiments --help

each experiment returns a report of text lines and the plots it saved.
"""

import enum
from typing import assert_never

from sqqnn.experiments.classification import (
    run_digits,
    run_moons,
    run_spirals,
    run_wbcd,
)
from sqqnn.experiments.options import ExperimentOptions
from sqqnn.experiments.regression import run_sinc, run_xor
from sqqnn.experiments.report import ExperimentReport

__all__ = ["ExperimentName", "ExperimentOptions", "ExperimentReport", "run_experiment"]


class ExperimentName(enum.StrEnum):
    """closed set of experiments, in the order they run by default."""

    XOR = "xor"
    SINC = "sinc"
    MOONS = "moons"
    SPIRALS = "spirals"
    WBCD = "wbcd"
    DIGITS = "digits"


def run_experiment(
    name: ExperimentName | str, options: ExperimentOptions | None = None
) -> ExperimentReport:
    """run one experiment by name.

    params: the experiment name and its options, plots on by default.
    returns: the report with its lines and saved plots.
    raises: ValueError for an unknown name.
    """
    settings = options if options is not None else ExperimentOptions()
    try:
        chosen = ExperimentName(name)
    except ValueError:
        valid = ", ".join(member.value for member in ExperimentName)
        raise ValueError(
            f"unknown experiment {name!r}, expected one of: {valid}"
        ) from None
    match chosen:
        case ExperimentName.XOR:
            return run_xor(settings)
        case ExperimentName.SINC:
            return run_sinc(settings)
        case ExperimentName.MOONS:
            return run_moons(settings)
        case ExperimentName.SPIRALS:
            return run_spirals(settings)
        case ExperimentName.WBCD:
            return run_wbcd(settings)
        case ExperimentName.DIGITS:
            return run_digits(settings)
        case _:
            assert_never(chosen)
