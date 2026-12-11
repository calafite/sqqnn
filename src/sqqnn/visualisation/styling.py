# author: Walter Linhares
# created: 2026-08-06
# modified: 2026-12-11
"""terminal text styling for the experiment reports.

every function returns a string and prints nothing, so the formatting can be
tested and the caller owns the output stream.
"""

import enum

__all__ = ["Style", "format_metric", "format_setting", "format_title", "paint"]

TITLE_WIDTH = 45
DEFAULT_INDENT = 12


class Style(enum.StrEnum):
    """ansi escape codes for the supported colours and weights."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"


def paint(text: object, *styles: Style) -> str:
    """wrap the text in the given styles and reset afterwards.

    with no styles the text is returned as plain text, without escape codes.

    params: any object, converted with its string form, and the styles to apply.
    """
    plain = str(text)
    if not styles:
        return plain
    return f"{''.join(styles)}{plain}{Style.RESET}"


def format_title(prompt: str, width: int = TITLE_WIDTH) -> str:
    """format a section title: upper case, centred, in bold cyan, after a blank line."""
    centred = f"[{prompt.upper()}]".center(width, " ")
    return f"\n{paint(centred, Style.CYAN, Style.BOLD)}"


def format_setting(name: str, value: object, indent: int = DEFAULT_INDENT) -> str:
    """format one setting line with a white name and a cyan value."""
    padding = " " * indent
    return f"{padding}* {paint(name, Style.WHITE)}: {paint(value, Style.CYAN)}"


def format_metric(name: str, value: float | str, indent: int = DEFAULT_INDENT) -> str:
    """format one metric line with a white name and a bold green value.

    floats are shown with four decimals, other values as they are.
    """
    padding = " " * indent
    shown = f"{value:.4f}" if isinstance(value, float) else str(value)
    label = paint(name, Style.WHITE)
    number = paint(shown, Style.GREEN, Style.BOLD)
    return f"{padding}  {label}: {number}"
