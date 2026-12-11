# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""run the python examples of the readme, so the documentation cannot rot."""

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
FENCE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def readme_examples() -> list[str]:
    """extract every python code block of the readme."""
    return FENCE.findall(README.read_text(encoding="utf-8"))


def test_readme_has_examples() -> None:
    """the quickstart holds at least the four documented examples."""
    assert len(readme_examples()) >= 4


@pytest.mark.parametrize("index", range(4))
def test_readme_example_runs(index: int, capsys: pytest.CaptureFixture[str]) -> None:
    """each example runs on its own, after the earlier ones that it depends on."""
    examples = readme_examples()
    scope: dict[str, object] = {}
    exec(compile("\n".join(examples[: index + 1]), "readme", "exec"), scope)
    assert capsys.readouterr().out.strip() != "" or index == 1


def test_readme_has_no_em_dash() -> None:
    """the documentation avoids the em-dash character."""
    assert "\u2014" not in README.read_text(encoding="utf-8")
