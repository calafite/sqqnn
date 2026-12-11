# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""check the project source conventions on python files.

the checks mirror the owner rules: file header, lowercase comments and
docstrings, no em-dashes, a docstring on every module, class and function,
no lambdas, no single letter or cryptic names, an explicit public api in the
package, and no mutable global state in package code. the script reads files
only and never rewrites them.

usage: python scripts/check_conventions.py [paths...]
without paths it checks every python file under src, tests and scripts.
exit status is 1 when any violation is found, 0 otherwise.
"""

import ast
import io
import re
import sys
import tokenize
from collections.abc import Iterator
from datetime import date
from pathlib import Path

__all__ = ["main"]

Violation = tuple[int, str]
Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef

HEADER_PATTERN = re.compile(
    r"# author: Walter Linhares\n"
    r"# created: (\d{4}-\d{2}-\d{2})\n"
    r"# modified: (\d{4}-\d{2}-\d{2})\n"
)
EM_DASH = "\u2014"
HEADER_LINES = 3
DEFAULT_ROOTS = ("src", "tests", "scripts")
ALLOWED_NAMES = frozenset({"_", "X", "y"})
DIRECTIVE_PREFIXES = ("noqa", "type:", "pragma", "ruff:", "mypy:", "fmt:")
PROPER_NOUNS = frozenset({"Bloch", "Python", "Hermes"})
CRYPTIC_NAMES = frozenset(
    {"arr", "buf", "cb", "cfg", "cnt", "ctx", "err", "fn", "func", "idx"}
    | {"msg", "num", "obj", "ptr", "ret", "tmp", "val", "vals"}
)
MUTABLE_NODES = (
    ast.List,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
)
MUTABLE_FACTORIES = frozenset({"list", "dict", "set", "defaultdict", "Counter"})
WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
SENTENCE_START = re.compile(r"(?:\A\s*|[.!?]\s+)([A-Za-z][A-Za-z0-9_]*)")
LINE_START = re.compile(r"^\s*(?:[-*]\s+)?([A-Za-z][A-Za-z0-9_]*)", re.MULTILINE)


def _check_header(source: str) -> list[Violation]:
    """check the three line header and its dates.

    the header must come first, use iso dates, and keep created on or before
    modified. returns one violation per problem found.
    """
    match = HEADER_PATTERN.match(source)
    if match is None:
        return [(1, "missing or malformed file header")]
    created = date.fromisoformat(match.group(1))
    modified = date.fromisoformat(match.group(2))
    if created > modified:
        return [(2, "created date is after modified date")]
    return []


def _is_capitalised(word: str) -> bool:
    """tell whether a word starts a sentence with a plain capital letter.

    acronyms written in capitals, words with digits and known proper nouns
    are accepted.
    """
    if not word[0].isupper():
        return False
    is_acronym = len(word) > 1 and word.isupper()
    if is_acronym or word in PROPER_NOUNS:
        return False
    return not any(char.isdigit() for char in word)


def _check_comments(source: str) -> list[Violation]:
    """flag comments that start with a capitalised word.

    the header lines and tool directives are skipped.
    """
    violations: list[Violation] = []
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for token in tokens:
        if token.type != tokenize.COMMENT or token.start[0] <= HEADER_LINES:
            continue
        text = token.string.lstrip("#").strip()
        if text.startswith(DIRECTIVE_PREFIXES):
            continue
        found = WORD_PATTERN.match(text)
        if found is not None and _is_capitalised(found.group(0)):
            violations.append((token.start[0], "comment starts with a capital"))
    return violations


def _check_docstring_case(text: str, line: int) -> list[Violation]:
    """flag a docstring that starts a sentence or a line with a capital.

    list items and wrapped lines count as starts, so a capital cannot hide at
    the beginning of a line. acronyms and known proper nouns are accepted.
    """
    starts = [*SENTENCE_START.finditer(text), *LINE_START.finditer(text)]
    for found in starts:
        if _is_capitalised(found.group(1)):
            return [(line, "docstring sentence starts with a capital")]
    return []


def _is_dunder(name: str) -> bool:
    """tell whether a name is a double underscore special name."""
    return name.startswith("__") and name.endswith("__")


def _definitions(tree: ast.Module) -> Iterator[Definition]:
    """yield every function and class definition in a module."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            yield node


def _check_docstrings(tree: ast.Module) -> list[Violation]:
    """require a lowercase docstring on the module and every definition.

    special double underscore methods are exempt from the presence rule but
    still checked for case when they have a docstring.
    """
    violations: list[Violation] = []
    module_doc = ast.get_docstring(tree, clean=False)
    if module_doc is None:
        violations.append((1, "module has no docstring"))
    else:
        violations.extend(_check_docstring_case(module_doc, 1))
    for node in _definitions(tree):
        doc = ast.get_docstring(node, clean=False)
        if doc is None and not _is_dunder(node.name):
            violations.append((node.lineno, f"{node.name} has no docstring"))
        if doc is not None:
            violations.extend(_check_docstring_case(doc, node.lineno))
    return violations


def _name_problem(name: str) -> str | None:
    """describe what is wrong with a name, or none when it is acceptable.

    a forbidden name is a single letter outside the allowed list, or one of
    the cryptic abbreviations that the owner asks to spell out.
    """
    if len(name) == 1 and name not in ALLOWED_NAMES:
        return f"single letter name {name}"
    if name in CRYPTIC_NAMES:
        return f"cryptic name {name}"
    return None


def _bound_names(node: ast.AST) -> list[str]:
    """list the names that a node introduces: arguments, targets, functions."""
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return [node.name]
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        return [node.id]
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
        return [node.attr]
    return []


def _check_names(tree: ast.Module) -> list[Violation]:
    """flag lambdas, single letter names and cryptic abbreviations."""
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Lambda):
            violations.append((node.lineno, "lambda is not allowed"))
        for name in _bound_names(node):
            problem = _name_problem(name)
            if problem is not None:
                violations.append((getattr(node, "lineno", 1), problem))
    return violations


def _is_mutable_value(value: ast.expr | None) -> bool:
    """tell whether an expression builds a list, dict or set."""
    if isinstance(value, MUTABLE_NODES):
        return True
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
        return value.func.id in MUTABLE_FACTORIES
    return False


def _target_names(node: ast.stmt) -> list[str]:
    """list the plain names assigned by a module level statement."""
    if isinstance(node, ast.Assign):
        return [item.id for item in node.targets if isinstance(item, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def _uses_environment(node: ast.AST) -> bool:
    """tell whether a node reads or writes the process environment."""
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _check_global_state(tree: ast.Module, path: Path) -> list[Violation]:
    """flag mutable global state in package code.

    package modules may not bind a list, dict or set at module level, apart
    from the public api list, nor use global or nonlocal statements, nor touch
    the process environment. the command line entry point may use the
    environment. test files are exempt, because their tables are read only by
    convention.
    """
    if "src" not in path.parts:
        return []
    violations: list[Violation] = []
    for node in tree.body:
        names = _target_names(node)
        value = node.value if isinstance(node, ast.Assign | ast.AnnAssign) else None
        if names and "__all__" not in names and _is_mutable_value(value):
            violations.append((node.lineno, "mutable module level value"))
    for inner in ast.walk(tree):
        if isinstance(inner, ast.Global | ast.Nonlocal):
            violations.append((inner.lineno, "global or nonlocal statement"))
        if _uses_environment(inner) and path.name != "__main__.py":
            violations.append((getattr(inner, "lineno", 1), "environment is used"))
    return violations


def _defines_all(tree: ast.Module) -> bool:
    """tell whether a module assigns its public api list."""
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = [item for item in node.targets if isinstance(item, ast.Name)]
        names = [target.id for target in targets]
        if "__all__" in names:
            return True
    return False


def _check_public_api(tree: ast.Module, path: Path) -> list[Violation]:
    """require an explicit public api list in package modules."""
    in_package = "src" in path.parts and path.name != "__main__.py"
    if in_package and not _defines_all(tree):
        return [(1, "module does not define its public api")]
    return []


def check_file(path: Path) -> list[Violation]:
    """collect every convention violation of one python file.

    empty files pass. params: path of the file to read. returns: sorted
    violations as pairs of line number and message.
    """
    source = path.read_text(encoding="utf-8")
    if not source.strip():
        return []
    violations: list[Violation] = []
    if EM_DASH in source:
        violations.append((1, "em-dash found"))
    violations.extend(_check_header(source))
    violations.extend(_check_comments(source))
    tree = ast.parse(source)
    violations.extend(_check_docstrings(tree))
    violations.extend(_check_names(tree))
    violations.extend(_check_public_api(tree, path))
    violations.extend(_check_global_state(tree, path))
    return sorted(violations)


def _collect(arguments: list[str]) -> list[Path]:
    """resolve command line arguments into python files."""
    roots = arguments if arguments else list(DEFAULT_ROOTS)
    found: list[Path] = []
    for root in roots:
        path = Path(root)
        found.extend(sorted(path.rglob("*.py")) if path.is_dir() else [path])
    return found


def main(arguments: list[str]) -> int:
    """run the checks and print violations.

    params: file paths, or an empty list for the default roots.
    returns: process exit status, 1 when something is wrong.
    """
    status = 0
    for path in _collect(arguments):
        for line, message in check_file(path):
            print(f"{path}:{line}: {message}")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
