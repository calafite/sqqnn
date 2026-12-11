# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests that keep the multilabel methods document consistent with the code."""

from pathlib import Path

import pytest

from sqqnn import multilabel

ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "docs" / "methods" / "multilabel.md"
PACKAGE = ROOT / "src" / "sqqnn" / "multilabel"
REFERENCES = [
    "https://doi.org/10.4018/jdwm.2007070101",
    "https://www.csie.ntu.edu.tw/~cjlin/papers/threshold.pdf",
    "https://doi.org/10.1007/s10994-011-5256-5",
    "http://lpis.csd.auth.gr/publications/tsoumakas-mmd08.pdf",
]


def text() -> str:
    """read the methods document."""
    return DOCUMENT.read_text(encoding="utf-8")


def test_document_has_no_em_dash() -> None:
    """the document follows the no em-dash rule."""
    assert "\u2014" not in text()


@pytest.mark.parametrize("name", multilabel.__all__)
def test_document_names_every_public_estimator(name: str) -> None:
    """every exported estimator has a section or a mention."""
    assert f"`{name}`" in text() or f"## {name}" in text()


@pytest.mark.parametrize("link", REFERENCES)
def test_document_links_every_reference(link: str) -> None:
    """each method cites its paper with a link."""
    assert link in text()


def test_document_names_the_private_balanced_module() -> None:
    """the custom balanced k-means is explained, as the module docstring says."""
    assert (PACKAGE / "_balanced.py").exists()
    assert "sqqnn.multilabel._balanced" in text()
    assert "No maintained library implements balanced k-means" in text()


def test_document_reports_a_row_for_every_reduction_and_base() -> None:
    """both measurement tables hold ten rows, five reductions with two bases."""
    rows = [line for line in text().splitlines() if line.startswith("| Binary")]
    rows += [line for line in text().splitlines() if line.startswith("| Classifier")]
    rows += [line for line in text().splitlines() if line.startswith("| Homer")]
    assert len(rows) == 20
