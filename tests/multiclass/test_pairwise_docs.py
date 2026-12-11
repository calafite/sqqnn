# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests that keep the pairwise method page consistent with the code."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "methods" / "pairwise.md"
CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
RELATIVE_LINK = re.compile(r"\]\((?!https?://|#)([^)#]+)(?:#[^)]*)?\)")
CLASS_NAMES = ["OneVsOne", "PairwiseCoupling", "DecisionDag", "HybridOvaOvo"]


def test_page_exists_and_avoids_em_dash() -> None:
    """the page exists and has no em-dash."""
    text = PAGE.read_text(encoding="utf-8")
    assert text.strip() != ""
    assert "\u2014" not in text


@pytest.mark.parametrize("name", CLASS_NAMES)
def test_page_documents_every_estimator(name: str) -> None:
    """each estimator has its own mention on the page."""
    assert f"`{name}" in PAGE.read_text(encoding="utf-8")


def test_page_names_every_reference() -> None:
    """the references named in the module docstrings are linked on the page."""
    text = PAGE.read_text(encoding="utf-8")
    for fragment in [
        "multisvm.pdf",
        "10.1214/aos/1028144844",
        "wu04a",
        "4abe17a1c80cbdd2aa241b70840879de",
        "10.1109/TPAMI.2006.123",
    ]:
        assert fragment in text, fragment


def test_relative_links_resolve() -> None:
    """every relative link of the page points at an existing file."""
    text = PAGE.read_text(encoding="utf-8")
    for target in RELATIVE_LINK.findall(text):
        assert (PAGE.parent / target).resolve().exists(), target


def test_code_examples_run() -> None:
    """every python example on the page runs without error."""
    blocks = CODE_BLOCK.findall(PAGE.read_text(encoding="utf-8"))
    assert blocks
    for block in blocks:
        exec(compile(block, str(PAGE), "exec"), {})
