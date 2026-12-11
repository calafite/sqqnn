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


def run_on_path(target: Path) -> tuple[int, str]:
    """run the checker on a file or directory and return status and output."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout


def run_checker(tmp_path: Path, source: str) -> tuple[int, str]:
    """write a source file, run the checker on it and return status and output."""
    target = tmp_path / "sample.py"
    target.write_text(source, encoding="utf-8")
    return run_on_path(target)


def run_in_package(tmp_path: Path, source: str, name: str = "module.py") -> str:
    """write a module under a source directory and return the checker output."""
    package = tmp_path / "src" / "pkg"
    package.mkdir(parents=True, exist_ok=True)
    target = package / name
    target.write_text(source, encoding="utf-8")
    return run_on_path(target)[1]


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
    assert "public api" in run_in_package(tmp_path, HEADER + GOOD_BODY)
    with_all = HEADER + GOOD_BODY + '\n__all__ = ["work"]\n'
    assert run_in_package(tmp_path, with_all) == ""


def test_directories_are_searched_recursively(tmp_path: Path) -> None:
    """a directory argument checks every python file below it."""
    nested = tmp_path / "pkg" / "inner"
    nested.mkdir(parents=True)
    (nested / "broken.py").write_text(GOOD_BODY, encoding="utf-8")
    status, output = run_on_path(tmp_path)
    assert status == 1
    assert "broken.py" in output


API = '\n__all__ = ["work"]\n'


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("\nTABLE = {1: 2}\n", "mutable module level"),
        ("\nITEMS: list[int] = []\n", "mutable module level"),
        ("\nSEEN = set()\n", "mutable module level"),
        ("\nimport os\n\nHOME = os.environ\n", "environment"),
        (
            '\nCOUNT = 0\n\n\ndef bump() -> None:\n    """x."""\n    global COUNT\n',
            "global",
        ),
    ],
)
def test_global_state_is_rejected_in_package_code(
    tmp_path: Path, extra: str, message: str
) -> None:
    """package modules may not hold mutable globals or touch the environment."""
    output = run_in_package(tmp_path, HEADER + GOOD_BODY + API + extra)
    assert message in output


def test_immutable_globals_and_the_entry_point_environment_pass(
    tmp_path: Path,
) -> None:
    """tuples, frozen sets and the command line entry point are accepted."""
    constants = "\nNAMES = (1, 2)\nKNOWN = frozenset({1})\n"
    assert run_in_package(tmp_path, HEADER + GOOD_BODY + API + constants) == ""
    entry = "\nimport os\n\nHOME = os.environ\n"
    assert run_in_package(tmp_path, HEADER + GOOD_BODY + entry, "__main__.py") == ""


def test_mutable_tables_are_allowed_outside_package_code(tmp_path: Path) -> None:
    """test files may keep tables of cases at module level."""
    status, output = run_checker(tmp_path, HEADER + GOOD_BODY + "\nCASES = [1]\n")
    assert (status, output) == (0, "")


@pytest.mark.parametrize("name", ["ctx", "idx", "tmp", "cfg"])
def test_cryptic_names_are_rejected(tmp_path: Path, name: str) -> None:
    """abbreviations that hide their meaning are reported."""
    source = HEADER + GOOD_BODY + f"\n{name} = 1\n"
    status, output = run_checker(tmp_path, source)
    assert status == 1
    assert f"cryptic name {name}" in output


def test_cryptic_arguments_and_functions_are_rejected(tmp_path: Path) -> None:
    """arguments and function names are checked as well as variables."""
    body = (
        '"""a module."""\n\n\ndef fn(idx: int) -> int:\n    """x."""\n    return idx\n'
    )
    status, output = run_checker(tmp_path, HEADER + body)
    assert status == 1
    assert "cryptic name fn" in output
    assert "cryptic name idx" in output


def test_capital_at_the_start_of_a_wrapped_line_is_rejected(tmp_path: Path) -> None:
    """a docstring line or list item that starts with a capital is reported."""
    wrapped = '"""a module.\n\nthe first line\nBroken second line.\n"""\n'
    status, output = run_checker(tmp_path, HEADER + wrapped)
    assert status == 1
    assert "docstring sentence" in output
    listed = '"""a module.\n\n- Item one\n"""\n'
    assert run_checker(tmp_path, HEADER + listed)[0] == 1
