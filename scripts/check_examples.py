"""Check standalone Markdown cells against the installed SurvPrice package."""

import argparse
import ast
import logging
import re
from importlib.resources import files
from pathlib import Path
from pprint import pformat

CELL = re.compile(
    r"^```python[ \t]*\n(.*?)^```[ \t]*$"
    r"(?:\n\s*\n```text\n(.*?)\n```$)?",
    re.MULTILINE | re.DOTALL,
)


def check_cell(code: str, expected: str | None, location: str) -> None:
    """Run each cell once in its own namespace and check its last expression."""
    tree = ast.parse(code, filename=location)
    namespace: dict[str, object] = {"__name__": "__main__"}
    if expected is None:
        if not any(isinstance(node, ast.Assert) for node in tree.body):
            raise AssertionError(f"{location} needs expected output or an assertion")
        exec(compile(tree, location, "exec"), namespace)
        return

    last = tree.body.pop() if tree.body else None
    if not isinstance(last, ast.Expr):
        raise AssertionError(f"{location} needs a final expression before the output")
    exec(compile(tree, location, "exec"), namespace)
    value = eval(compile(ast.Expression(last.value), location, "eval"), namespace)
    actual = value if isinstance(value, str) else pformat(value, sort_dicts=False)
    if actual != expected:
        raise AssertionError(f"{location} expected {expected!r}, got {actual!r}")


def check_page(name: str, source: str, *, plot: bool) -> int:
    """Check all cells for the selected install, including the README plot example."""
    if re.search(r"^(?:```pycon|>>> )", source, re.MULTILINE):
        raise AssertionError(f"{name} contains a console transcript")
    cells = list(CELL.finditer(source))
    if len(cells) != len(re.findall(r"^```python\b", source, re.MULTILINE)):
        raise AssertionError(f"{name} contains a malformed Python fence")
    count = 0
    for cell in cells:
        code, expected = cell.groups()
        needs_plot = name == "docs/plotting.md" or code.startswith("# Requires survprice[plot]")
        if needs_plot != plot:
            continue
        line = source.count("\n", 0, cell.start(1)) + 1
        check_cell(code, expected, f"{name}:{line}")
        if plot:
            import matplotlib.pyplot as plt

            plt.close("all")
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Run only plotting examples.")
    args = parser.parse_args()
    pages = {
        path.as_posix(): path.read_text(encoding="utf-8")
        for path in [Path("README.md"), Path("PYPI.md"), *sorted(Path("docs").rglob("*.md"))]
    }
    pages["survprice/agents.md"] = (
        files("survprice").joinpath("agents.md").read_text(encoding="utf-8")
    )
    required = (
        {"README.md", "docs/plotting.md"}
        if args.plot
        else {
            "README.md",
            "PYPI.md",
            "docs/conversion.md",
            "docs/distributions.md",
            "docs/estimation.md",
            "docs/methods.md",
            "survprice/agents.md",
        }
    )
    for name, source in pages.items():
        count = check_page(name, source, plot=args.plot)
        if count:
            logging.info("%s passed %d cells", name, count)
            required.discard(name)
    if required:
        raise AssertionError(f"No examples checked in {sorted(required)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
