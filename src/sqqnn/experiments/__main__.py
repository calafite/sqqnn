# author: Walter Linhares
# created: 2026-08-05
# modified: 2026-12-11
"""command line entry point: python -m sqqnn.experiments.

runs the named experiments, or all of them when none is named, prints each
report and saves the plots. plots need the optional plots extra.
"""

import argparse
import os
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path

from sqqnn.experiments import (
    ExperimentName,
    ExperimentOptions,
    run_experiment,
)
from sqqnn.visualisation.plots import DEFAULT_FOLDER

__all__ = ["build_parser", "main", "prefer_gl_renderer"]

RENDERER_KEY = "GSK_RENDERER"
RENDERER_CHOICE = "gl"


def build_parser() -> argparse.ArgumentParser:
    """describe the command line.

    returns: the parser, whose help lists every experiment name.
    """
    names = ", ".join(member.value for member in ExperimentName)
    parser = argparse.ArgumentParser(
        prog="python -m sqqnn.experiments",
        description=f"run the sqqnn experiments. available: {names}.",
    )
    parser.add_argument(
        "experiments",
        nargs="*",
        choices=[member.value for member in ExperimentName],
        metavar="experiment",
        help="experiments to run, all of them when none is given",
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="skip the plots, no matplotlib needed"
    )
    parser.add_argument(
        "--show", action="store_true", help="also open a window for every plot"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_FOLDER,
        help="folder for the saved plots, default %(default)s",
    )
    return parser


def prefer_gl_renderer(environment: MutableMapping[str, str]) -> None:
    """keep the gtk plot backends on the gl renderer, as the original scripts did.

    the choice belongs to the command line, never to the library, because it
    changes the process environment. a renderer that the user already chose is
    left alone.

    params: the environment mapping to update, normally the process one.
    """
    environment.setdefault(RENDERER_KEY, RENDERER_CHOICE)


def main(arguments: Sequence[str] | None = None) -> int:
    """run the requested experiments and print their reports.

    params: command line arguments, or none to read them from the process.
    returns: zero on success and one when a plot library is missing.
    """
    parsed = build_parser().parse_args(arguments)
    options = ExperimentOptions(
        plots=not parsed.no_plots, folder=parsed.output_dir, show=parsed.show
    )
    chosen = parsed.experiments or [member.value for member in ExperimentName]
    for name in chosen:
        try:
            report = run_experiment(name, options)
        except ImportError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print("\n".join(report.lines))
        for path in report.plots:
            print(f"saved plot: {path}")
    return 0


if __name__ == "__main__":
    prefer_gl_renderer(os.environ)
    raise SystemExit(main())
