# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests that keep the method documents of the three reductions complete."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
METHODS = ROOT / "docs" / "methods"
DOCUMENTS = ["codes.md", "trees.md", "discriminant.md"]
HEADINGS = [
    "## How it works",
    "## Cost",
    "## Why it is compatible with the closed form SQQNN",
    "## Measured results",
    "## Limitations and decisions",
]
LINK = re.compile(r"\]\(([^)#]+)(?:#[^)]*)?\)")


@pytest.mark.parametrize("name", DOCUMENTS)
def test_document_has_every_required_section(name: str) -> None:
    """each document explains the method, its cost, its fit and its limits."""
    text = (METHODS / name).read_text(encoding="utf-8")
    for heading in HEADINGS:
        assert heading in text, f"{name} lacks {heading}"


@pytest.mark.parametrize("name", DOCUMENTS)
def test_document_has_no_em_dash(name: str) -> None:
    """the owner rules forbid the em-dash in every text."""
    text = (METHODS / name).read_text(encoding="utf-8")
    assert "\u2014" not in text


@pytest.mark.parametrize("name", DOCUMENTS)
def test_document_cites_a_linked_reference(name: str) -> None:
    """each document has a reference section with at least one web link."""
    text = (METHODS / name).read_text(encoding="utf-8")
    assert re.search(r"## References?\n", text)
    assert re.search(r"\]\(https://", text)


@pytest.mark.parametrize("name", DOCUMENTS)
def test_relative_links_resolve(name: str) -> None:
    """links to other documents point to files that exist."""
    text = (METHODS / name).read_text(encoding="utf-8")
    for target in LINK.findall(text):
        if target.startswith("https://"):
            continue
        assert (METHODS / target).resolve().exists(), f"{name} links to {target}"
