"""Make the cluster suites collectable wherever their dependencies happen to be.

Why this file exists. The guards under ``cluster/armc`` are the protection against a config defect
that cost thirteen training arms, and for a while they ran nowhere: ``testpaths`` named ``tests``
only, so CI collected none of them, and ``scripts/modal_ssd_attack_tests.py`` selects files by name,
so a suite nobody listed was a suite nobody ran. Three of them were listed by no runner at all. A
guard that does not run is not a guard, which is the argument the rest of this directory makes.

Collecting by directory fixes that permanently, but the same directory holds suites that import
torch, sglang or specforge at module scope, and those exist only inside the pinned training and
serving images. Collected without them, pytest raises a collection error rather than skipping, which
would fail CI over a dependency CI is deliberately not carrying.

So the ignore list is computed rather than written down. A module is left uncollected exactly when
something it imports at module scope is unavailable in this interpreter. A new dependency-free suite
is then collected with no edit anywhere, which is the property that was missing, and a new
torch-bound one is skipped without breaking the run. Only third-party names are eligible: a missing
first-party module is a real failure and must not be hidden by this file.

What was left out is printed in the report header. A suite that quietly does not run is the defect
being fixed here, so replacing a named list with a silent computed one would not be an improvement.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent

# Present only inside the pinned training or serving images, and imported at module scope by some
# suites here. ``modal`` is deliberately absent from this list: it is in the dev dependency group,
# so it is installed in CI, and a suite that needs it should run rather than vanish.
IMAGE_ONLY = ("torch", "sglang", "specforge", "transformers", "tokenizers", "vllm")


def _module_scope_imports(path: Path) -> set[str]:
    """Top-level import names only. An import guarded inside a function is the suite's business."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        # Unreadable or unparsable is a real failure; let pytest report it rather than skipping.
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _unavailable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


_ABSENT = frozenset(name for name in IMAGE_ONLY if _unavailable(name))

collect_ignore: list[str] = []
_uncollected: list[tuple[str, str]] = []
for _path in sorted(HERE.rglob("test_*.py")):
    _needs = sorted(_module_scope_imports(_path) & _ABSENT)
    if _needs:
        _relative = _path.relative_to(HERE).as_posix()
        collect_ignore.append(_relative)
        _uncollected.append((_relative, ", ".join(_needs)))


def _lines() -> list[str]:
    report = [f"cluster: {len(_uncollected)} suite(s) not collected, dependency absent here:"]
    report.extend(f"  {relative} needs {needs}" for relative, needs in _uncollected)
    return report


def pytest_report_header(config: Any) -> list[str] | None:
    """Name every suite this file held back, so the gap is visible in the run that has it."""
    return _lines() if _uncollected else None


def pytest_terminal_summary(terminalreporter: Any) -> None:
    """Repeat it in the summary, which is the only half that survives ``-q``.

    ``addopts`` carries ``-q``, and quiet mode drops the header this file first reported through.
    The CI run therefore printed its totals with no word of the eight suites behind them, which is
    the silence this file exists to prevent, so the list is written where quiet mode still shows it.
    """
    if _uncollected:
        terminalreporter.write_line("")
        for line in _lines():
            terminalreporter.write_line(line)
