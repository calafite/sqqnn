# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""end to end tests of the experiments and of the command line."""

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from numerics import Conditioning, conditioning
from sqqnn.experiments import (
    ExperimentName,
    ExperimentOptions,
    run_experiment,
)
from sqqnn.experiments.__main__ import build_parser, main, prefer_gl_renderer
from sqqnn.experiments.datasets import digits_holdout, wbcd_data
from sqqnn.neuron import SqqnnClassifier

NO_PLOTS = ExperimentOptions(plots=False)
RUN_LINE = re.compile(r"Run \[degree=(\d)\]: (\d\.\d+) ± (\d\.\d+)")
WBCD_DEGREES = [1, 2, 3, 4]
WBCD_SAMPLES = 569
WBCD_FOLD_SIZE = 57
WBCD_FOLDS = 10
FLIP_SAMPLES = 3
EXACT_BELOW = 1e-6
PRINT_PRECISION = 1e-4
MEAN_SLACK = FLIP_SAMPLES / WBCD_SAMPLES
DEVIATION_SLACK = FLIP_SAMPLES / WBCD_FOLD_SIZE / math.sqrt(WBCD_FOLDS)


@dataclass(frozen=True)
class Score:
    """a mean and a standard deviation over the folds, as printed."""

    mean: float
    deviation: float


LEGACY_WBCD = {
    1: Score(0.9596, 0.0248),
    2: Score(0.9561, 0.0263),
    3: Score(0.9614, 0.0232),
    4: Score(0.9614, 0.0322),
}
LEGACY_BEST = LEGACY_WBCD[4]
DIGITS_DEGREES = [1, 2, 3]
DIGITS_TEST_SAMPLES = 360
LEGACY_DIGITS = {1: 0.9444, 2: 0.9556, 3: 0.9556}


def plain(text: str) -> str:
    """strip colour codes from text."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def parse_runs(text: str) -> dict[int, Score]:
    """read the mean and deviation printed for each degree.

    raises: AssertionError when a degree from one to four is missing.
    """
    runs = {
        int(degree): Score(float(mean), float(deviation))
        for degree, mean, deviation in RUN_LINE.findall(text)
    }
    assert sorted(runs) == WBCD_DEGREES, f"unexpected runs {sorted(runs)}"
    return runs


def unscaled_solve(degree: int) -> Conditioning:
    """conditioning of the unscaled wbcd design of one degree.

    the experiment fits unscaled features, so this is the conditioning of the
    full data design. a cross validation fold fits a subset of the rows and has
    a similar condition number.
    """
    data = wbcd_data()
    model = SqqnnClassifier(degree=degree, scale=False)
    model.fit(data.features, data.labels)
    design = model.pipeline_[:-1].transform(data.features)
    return conditioning(design, 0.0)


def is_exact(solve: Conditioning) -> bool:
    """whether printed scores of this solve are a valid golden value.

    that needs a full rank design and a tight output tolerance.
    """
    return not solve.deficient and solve.tolerance < EXACT_BELOW


def assert_score(degree: int, actual: Score, legacy: Score) -> None:
    """compare one reported score with its legacy value.

    a degree with a tight solve must match the printed legacy digits exactly.
    any other degree may differ by the score of a few samples, see the scores
    test.
    """
    if is_exact(unscaled_solve(degree)):
        assert actual == legacy, f"degree {degree}: {actual} != {legacy}"
        return
    mean_gap = abs(actual.mean - legacy.mean)
    deviation_gap = abs(actual.deviation - legacy.deviation)
    assert mean_gap <= MEAN_SLACK + PRINT_PRECISION, (
        f"degree {degree}: mean {actual.mean} is more than {FLIP_SAMPLES} "
        f"samples from {legacy.mean}"
    )
    assert deviation_gap <= DEVIATION_SLACK + PRINT_PRECISION, (
        f"degree {degree}: deviation {actual.deviation} is too far from "
        f"{legacy.deviation}"
    )


@pytest.fixture(scope="module")
def wbcd_text() -> str:
    """run the wbcd experiment once and give its report without colour codes."""
    report = run_experiment("wbcd", NO_PLOTS)
    assert report.plots == []
    return plain("\n".join(report.lines))


def test_wbcd_follows_the_owner_protocol(wbcd_text: str) -> None:
    """the report names the 10-fold protocol and every metric of the owner.

    the exact legacy score of degree one, tested below, also pins the fold
    split: stratified, shuffled with seed 42. a different split moves it.
    """
    assert "10-FOLD CV" in wbcd_text
    assert "Sensitivity" in wbcd_text
    assert "Specificity" in wbcd_text
    assert "F1 Score" in wbcd_text
    assert sorted(parse_runs(wbcd_text)) == WBCD_DEGREES


def test_wbcd_degree_one_reproduces_the_legacy_digits_exactly(wbcd_text: str) -> None:
    """the well conditioned degree matches the printed legacy score digit by digit.

    degree one has a tight tolerance, so its folds cannot change a label on any
    platform and the printed text is a valid golden value.
    """
    assert is_exact(unscaled_solve(1))
    assert "Run [degree=1]: 0.9596 ± 0.0248" in wbcd_text


@pytest.mark.parametrize("degree", WBCD_DEGREES)
def test_wbcd_scores_match_legacy_within_numerical_tolerance(
    wbcd_text: str, degree: int
) -> None:
    """each degree reproduces its legacy score as far as the numerics allow.

    cross validation accuracy is a count of correct held-out labels, so it only
    changes when a sample sits so close to the decision boundary that rounding
    decides its sign. the unscaled designs of degree two to four have condition
    numbers from 1e11 to 1e17 and, for degree three and four, are numerically
    rank deficient. their weights then depend on the blas build, and seven
    openblas kernels were measured to move the degree four
    mean between 0.9596, 0.9614 and 0.9649, which is up to two samples out of
    569, and its deviation between 0.0294 and 0.0322. the allowed difference
    is three samples for the mean, and for the deviation the most that three
    wrong samples in one fold can move it. a wrong solver moves the scores by
    far more. degrees one to three were identical on every kernel measured.
    """
    actual = parse_runs(wbcd_text)[degree]
    assert_score(degree, actual, LEGACY_WBCD[degree])


def test_wbcd_best_degree_is_consistent_with_its_runs(wbcd_text: str) -> None:
    """the primary score is the run of the best degree and near the legacy best.

    which of degree three and four wins depends on a one sample difference
    that the platform may decide, so only the consistency of the report and the
    closeness to the legacy best score are required.
    """
    runs = parse_runs(wbcd_text)
    best = re.search(r"Best Degree: (\d)", wbcd_text)
    primary = re.search(r"Primary Score \(10-Fold CV\): (\S+) ± (\S+)", wbcd_text)
    assert best is not None
    assert primary is not None
    chosen = runs[int(best[1])]
    assert Score(float(primary[1]), float(primary[2])) == chosen
    assert chosen.mean == max(score.mean for score in runs.values())
    assert abs(chosen.mean - LEGACY_BEST.mean) <= MEAN_SLACK + PRINT_PRECISION


def test_wbcd_parser_rejects_an_incomplete_report() -> None:
    """a report that lacks a degree is an error and not a silent pass."""
    with pytest.raises(AssertionError, match="unexpected runs"):
        parse_runs("Run [degree=1]: 0.9000 ± 0.0100")


def test_score_comparison_is_exact_for_the_well_conditioned_degree() -> None:
    """one sample of difference in degree one is caught, in degree four it is not."""
    legacy = LEGACY_WBCD[1]
    with pytest.raises(AssertionError, match="degree 1"):
        assert_score(1, Score(legacy.mean + 0.0018, legacy.deviation), legacy)
    one_sample = LEGACY_WBCD[4]
    assert_score(4, Score(one_sample.mean + 0.0018, one_sample.deviation), one_sample)


def test_score_comparison_still_rejects_a_wrong_solver() -> None:
    """a score ten samples away is rejected even for the ill conditioned degree."""
    legacy = LEGACY_WBCD[4]
    with pytest.raises(AssertionError, match="mean"):
        assert_score(
            4, Score(legacy.mean - 10 / WBCD_SAMPLES, legacy.deviation), legacy
        )


@pytest.fixture(scope="module")
def digits_text() -> str:
    """run the digits experiment once and give its report without colour codes."""
    return plain("\n".join(run_experiment(ExperimentName.DIGITS, NO_PLOTS).lines))


def digits_solve(degree: int) -> Conditioning:
    """conditioning of the scaled digits design of one degree on the train part."""
    train = digits_holdout().train
    model = SqqnnClassifier(degree=degree, scale=True)
    model.fit(train.features, (train.labels == 0).astype(int))
    return conditioning(model.pipeline_[:-1].transform(train.features), 0.0)


@pytest.mark.parametrize("degree", DIGITS_DEGREES)
def test_digits_scores_match_legacy_within_numerical_tolerance(
    digits_text: str, degree: int
) -> None:
    """the one-versus-rest digits run gives the legacy test accuracies.

    some pixels of the digits are constant in the training part, so the scaled
    designs of every degree are rank deficient. a test image that has ink on
    such a pixel lies outside the training rows and multiplies rounding noise
    of the weights. seven openblas kernels moved the degree
    two accuracy by one test image out of 360, from 0.9556 to 0.9528. the
    allowed difference is three images, and the printed digits are not a valid
    golden value to the last place.
    """
    assert digits_solve(degree).deficient
    match = re.search(rf"Run \[degree={degree}\]: (\d\.\d+)", digits_text)
    assert match is not None
    allowed = FLIP_SAMPLES / DIGITS_TEST_SAMPLES + PRINT_PRECISION
    assert abs(float(match[1]) - LEGACY_DIGITS[degree]) <= allowed


def test_digits_best_degree_is_consistent_with_its_runs(digits_text: str) -> None:
    """the primary score is the best run, whichever of the tied degrees wins.

    degrees two and three differ by one test image, so the platform may decide
    which one is reported as the best.
    """
    runs = {
        int(degree): float(score)
        for degree, score in re.findall(r"Run \[degree=(\d)\]: (\d\.\d+)", digits_text)
    }
    best = re.search(r"Best Degree: (\d)", digits_text)
    primary = re.search(r"Primary Score: (\d\.\d+)", digits_text)
    assert sorted(runs) == DIGITS_DEGREES
    assert best is not None
    assert primary is not None
    assert float(primary[1]) == runs[int(best[1])] == max(runs.values())
    assert int(best[1]) in {2, 3}


def test_xor_is_learned() -> None:
    """the gate is fitted to a mean squared error below one percent."""
    text = plain("\n".join(run_experiment("xor", NO_PLOTS).lines))
    assert "Primary Score: 0.0009" in text


def test_sinc_runs_and_reports_a_loss() -> None:
    """the sinc fit from its documented seed reaches a mean squared error below 0.01."""
    lines = run_experiment("sinc", NO_PLOTS).lines
    match = re.search(r"Primary Score: ([0-9.]+)", plain("\n".join(lines)))
    assert match is not None
    score = float(match[1])
    assert 0.0 <= score < 0.01


def test_moons_and_spirals_report_accuracies() -> None:
    """both holdout classification runs produce accuracy lines and a best basis."""
    moons = plain("\n".join(run_experiment("moons", NO_PLOTS).lines))
    spirals = plain("\n".join(run_experiment("spirals", NO_PLOTS).lines))
    assert "Run [degree=4]" in moons
    assert "Best Basis: " in spirals


def test_plots_are_written_to_the_folder(tmp_path: Path) -> None:
    """a regression and a cross validation experiment save their pngs."""
    options = ExperimentOptions(plots=True, folder=tmp_path)
    xor = run_experiment("xor", options)
    wbcd = run_experiment("wbcd", options)
    assert xor.plots == [tmp_path / "xor_convergence_over_time.png"]
    assert wbcd.plots == [tmp_path / "wbcd_impact_of_basis_degree.png"]
    assert all(path.stat().st_size > 0 for path in xor.plots + wbcd.plots)


def test_unknown_experiment_is_rejected() -> None:
    """an unknown name raises and lists the valid ones."""
    with pytest.raises(ValueError, match="xor, sinc, moons, spirals, wbcd, digits"):
        run_experiment("mnist", NO_PLOTS)


def test_default_options_save_plots_in_the_data_folder() -> None:
    """by default plots are on and go to the git ignored data folder."""
    options = ExperimentOptions()
    assert options.plots is True
    assert options.folder == Path(".data")
    assert options.show is False


def test_help_lists_every_experiment(capsys: pytest.CaptureFixture[str]) -> None:
    """the help text names all six experiments."""
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    for name in ("xor", "sinc", "moons", "spirals", "wbcd", "digits"):
        assert name in help_text


def test_cli_runs_a_named_experiment(capsys: pytest.CaptureFixture[str]) -> None:
    """the command line prints the report of the named experiment only."""
    assert main(["xor", "--no-plots"]) == 0
    output = plain(capsys.readouterr().out)
    assert "XOR GATE" in output
    assert "SINC" not in output


def test_cli_reports_saved_plots(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """saved plot paths are printed."""
    assert main(["xor", "--output-dir", str(tmp_path)]) == 0
    assert (
        f"saved plot: {tmp_path / 'xor_convergence_over_time.png'}"
        in capsys.readouterr().out
    )


def test_cli_rejects_unknown_names(capsys: pytest.CaptureFixture[str]) -> None:
    """an unknown experiment name exits with the usage error status."""
    with pytest.raises(SystemExit) as caught:
        main(["mnist"])
    assert caught.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_cli_explains_a_missing_plot_library(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """without matplotlib the command exits with one and names the extra."""
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    assert main(["xor"]) == 1
    assert "plots extra" in capsys.readouterr().err


def test_parser_defaults() -> None:
    """with no arguments all experiments run, with plots, in the data folder."""
    parsed = build_parser().parse_args([])
    assert parsed.experiments == []
    assert parsed.no_plots is False
    assert parsed.output_dir == Path(".data")


def test_renderer_default_is_set_in_the_given_environment() -> None:
    """an empty environment gets the gl renderer, and nothing else changes."""
    environment: dict[str, str] = {}
    prefer_gl_renderer(environment)
    assert environment == {"GSK_RENDERER": "gl"}


def test_renderer_chosen_by_the_user_is_kept() -> None:
    """a renderer that is already set is never overwritten."""
    environment = {"GSK_RENDERER": "cairo"}
    prefer_gl_renderer(environment)
    assert environment == {"GSK_RENDERER": "cairo"}
