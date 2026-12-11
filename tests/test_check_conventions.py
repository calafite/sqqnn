# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the conventions checker script, run as a subprocess."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_conventions.py"
HEADER = "# author: Walter Linhares\n# created: 2026-12-11\n# modified: 2026-12-11\n"
GOOD_BODY = (
    '"""a small module."""\n\n\ndef work() -> int:\n'
    '    """return one."""\n    return 1\n'
)


def run_checker(tmp_path: Path, source: str) -> tuple[int, str]:
    """write a source file, run the checker on it and return status and output."""
    target = tmp_path / "sample.py"
    target.write_text(source, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout


def test_clean_file_passes(tmp_path: Path) -> None:
    """a file that follows every rule yields no output."""
    status, output = run_checker(tmp_path, HEADER + GOOD_BODY)
    assert status == 0
    assert output == ""


def test_empty_file_passes(tmp_path: Path) -> None:
    """an empty file is exempt."""
    status, _ = run_checker(tmp_path, "")
    assert status == 0


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (GOOD_BODY, "header"),
        (
            "# author: Walter Linhares\n# created: 2026-12-12\n"
            "# modified: 2026-12-11\n" + GOOD_BODY,
            "after modified",
        ),
        (HEADER + GOOD_BODY.replace("a small", "a small \u2014"), "em-dash"),
        (HEADER + '"""a module."""\n\n# Uppercase comment\nVALUE = 1\n', "capital"),
        (HEADER + '"""A module."""\n', "docstring sentence"),
        (
            HEADER + '"""a module."""\n\n\ndef work() -> int:\n    return 1\n',
            "docstring",
        ),
        (HEADER + "\n\ndef work() -> int:\n    return 1\n", "module has no"),
        (HEADER + GOOD_BODY + "\nPICK = lambda value: value\n", "lambda"),
        (HEADER + GOOD_BODY + "\nq = 1\n", "single letter"),
    ],
)
def test_violations_are_reported(tmp_path: Path, source: str, message: str) -> None:
    """each broken rule produces a message and a failing status."""
    status, output = run_checker(tmp_path, source)
    assert status == 1
    assert message in output


def test_directive_comments_and_acronyms_are_accepted(tmp_path: Path) -> None:
    """tool directives and acronym comments are not flagged."""
    body = (
        '"""the SQQNN module."""\n\nVALUE = 1  # noqa: E501\n# LLS stays an acronym\n'
    )
    status, output = run_checker(tmp_path, HEADER + body)
    assert status == 0, output


def test_package_modules_need_public_api(tmp_path: Path) -> None:
    """a module under a source directory must define its public api."""
    package = tmp_path / "src" / "pkg"
    package.mkdir(parents=True)
    target = package / "module.py"
    target.write_text(HEADER + GOOD_BODY, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "public api" in result.stdout
    target.write_text(HEADER + GOOD_BODY + '\n__all__ = ["work"]\n', encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout


def test_directories_are_searched_recursively(tmp_path: Path) -> None:
    """a directory argument checks every python file below it."""
    nested = tmp_path / "pkg" / "inner"
    nested.mkdir(parents=True)
    (nested / "broken.py").write_text(GOOD_BODY, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "broken.py" in result.stdout
