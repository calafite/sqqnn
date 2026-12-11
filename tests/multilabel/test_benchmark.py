# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the multilabel benchmark script, run as a subprocess."""

import subprocess
import sys
from pathlib import Path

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
