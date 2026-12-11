# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""end to end tests of the experiments and of the command line."""

import re
import sys
from pathlib import Path

import pytest

from sqqnn.experiments import (
    ExperimentName,
    ExperimentOptions,
    run_experiment,
)
from sqqnn.experiments.__main__ import build_parser, main, prefer_gl_renderer

NO_PLOTS = ExperimentOptions(plots=False)


def plain(text: str) -> str:
    """strip colour codes from text."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_wbcd_reproduces_the_owner_protocol_and_legacy_scores() -> None:
    """10-fold stratified cross validation gives the legacy means and deviations."""
    report = run_experiment("wbcd", NO_PLOTS)
    text = plain("\n".join(report.lines))
    assert "10-FOLD CV" in text
    assert "Run [degree=1]: 0.9596 ± 0.0248" in text
    assert "Run [degree=2]: 0.9561 ± 0.0263" in text
    assert "Run [degree=3]: 0.9614 ± 0.0232" in text
    assert "Run [degree=4]: 0.9614 ± 0.0322" in text
    assert "Best Degree: 4" in text
    assert "Primary Score (10-Fold CV): 0.9614 ± 0.0322" in text
    assert "Sensitivity" in text
    assert "Specificity" in text
    assert report.plots == []


def test_digits_reproduces_legacy_scores() -> None:
    """the one-versus-rest digits run gives the legacy test accuracies."""
    text = plain("\n".join(run_experiment(ExperimentName.DIGITS, NO_PLOTS).lines))
    assert "Run [degree=1]: 0.9444" in text
    assert "Run [degree=2]: 0.9556" in text
    assert "Run [degree=3]: 0.9556" in text
    assert "Best Degree: 2" in text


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
