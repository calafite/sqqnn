# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the multilabel benchmark script, as a subprocess and in process."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from urllib.error import URLError

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_multilabel.py"
REDUCTIONS = [
    "BinaryRelevance",
    "BinaryRelevance tuned",
    "ClassifierChains",
    "ClassifierChains ensemble",
    "Homer",
]


def run_script(*arguments: str) -> subprocess.CompletedProcess[str]:
    """run the benchmark with the given arguments and capture its output."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def test_small_run_prints_a_row_per_reduction_and_learner() -> None:
    """every reduction appears once for each base learner with valid scores."""
    result = run_script("--samples", "100", "--labels", "4", "--seeds", "1")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 2 + 2 * len(REDUCTIONS)
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    assert [row[0] for row in rows] == REDUCTIONS * 2
    assert {row[1] for row in rows} == {"sqqnn", "logreg"}
    for row in rows:
        exact, hamming, micro, macro = (float(cell) for cell in row[4:])
        assert 0.0 <= exact <= 1.0
        assert 0.0 <= hamming <= 1.0
        assert 0.0 <= micro <= 1.0
        assert 0.0 <= macro <= 1.0


def test_invalid_arguments_fail_with_a_usage_message() -> None:
    """a non numeric count is rejected by the argument parser."""
    result = run_script("--samples", "many")
    assert result.returncode != 0
    assert "invalid int value" in result.stderr


def load_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """import the script as a module, removed from the module table after the test."""
    spec = importlib.util.spec_from_file_location("benchmark_multilabel", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def refuse_download(*arguments: object, **options: object) -> None:
    """stand in for the openml download on a machine without a connection."""
    raise URLError("no route to host")


def test_yeast_without_a_connection_fails_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """the download is replaced, so the test never touches the network."""
    module = load_script(monkeypatch)
    monkeypatch.setattr(module, "fetch_openml", refuse_download)
    status = module.main(["--dataset", "yeast", "--seeds", "1"])
    captured = capsys.readouterr()
    assert status == 1
    assert captured.out == ""
    assert "could not be downloaded from openml" in captured.err
    assert "no route to host" in captured.err
    assert "synthetic" in captured.err


def test_unknown_dataset_names_are_rejected_by_the_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """the loader raises for a name that the argument parser would not allow."""
    module = load_script(monkeypatch)
    with pytest.raises(ValueError, match="dataset must be"):
        module.load_problem("iris", 10, 3, 0)
