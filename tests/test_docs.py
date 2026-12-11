# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests that keep the documentation consistent with the code."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    ROOT / "README.md",
    ROOT / "CHANGELOG.md",
    ROOT / "docs" / "architecture.md",
    ROOT / "tests" / "fixtures" / "README.md",
]
MODULE_ROW = re.compile(
    r"^\| `((?:src/sqqnn/)?[A-Za-z_/]+(?:\.py|/))` \|", re.MULTILINE
)


@pytest.mark.parametrize("document", DOCUMENTS, ids=[path.name for path in DOCUMENTS])
def test_documents_exist_and_avoid_em_dash(document: Path) -> None:
    """every documentation file exists and has no em-dash."""
    text = document.read_text(encoding="utf-8")
    assert text.strip() != ""
    assert "\u2014" not in text


def test_architecture_module_table_matches_the_tree() -> None:
    """every module path in the architecture table exists in the source tree."""
    text = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    paths = MODULE_ROW.findall(text)
    assert len(paths) >= 15
    for relative in paths:
        base = ROOT if relative.startswith("src/") else ROOT / "src" / "sqqnn"
        assert (base / relative).exists(), relative


def test_every_source_module_is_documented() -> None:
    """every python module under the package is named in the architecture."""
    text = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    package = ROOT / "src" / "sqqnn"
    for module in sorted(package.rglob("*.py")):
        relative = module.relative_to(package)
        if module.name in {"__init__.py", "__main__.py"}:
            continue
        shown = str(relative)
        parent = f"{relative.parent}/"
        assert shown in text or parent in text, shown


def test_changelog_has_an_unreleased_section() -> None:
    """the changelog keeps an unreleased section for the next entry."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [Unreleased]" in text
