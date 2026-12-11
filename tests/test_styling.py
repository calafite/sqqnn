# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the terminal styling helpers."""

from sqqnn.visualisation import (
    Style,
    format_metric,
    format_setting,
    format_title,
    paint,
)


def test_paint_wraps_and_resets() -> None:
    """styles come first and a reset code follows the text."""
    assert paint("hi", Style.RED, Style.BOLD) == "\033[31m\033[1mhi\033[0m"


def test_paint_without_styles_is_plain() -> None:
    """no styles means no escape codes, and any object is converted to text."""
    assert paint("hi") == "hi"
    assert paint(3) == "3"


def test_title_is_upper_case_and_centred() -> None:
    """the title is bracketed, upper case and padded to the width."""
    text = format_title("wbcd", width=20)
    assert text.startswith("\n")
    assert "[WBCD]" in text
    plain = text.replace(str(Style.CYAN), "").replace(str(Style.BOLD), "")
    assert len(plain.replace(str(Style.RESET), "").strip("\n")) == 20


def test_setting_line_has_indent_name_and_value() -> None:
    """a setting shows its name and value after the indent and a bullet."""
    text = format_setting("Best Degree", 3, indent=4)
    assert text.startswith("    * ")
    assert "Best Degree" in text
    assert "3" in text


def test_metric_formats_floats_with_four_decimals() -> None:
    """floats get four decimals and text is shown unchanged."""
    assert "0.1235" in format_metric("Score", 0.123456)
    assert "0.9 ± 0.1" in format_metric("Score", "0.9 ± 0.1")
