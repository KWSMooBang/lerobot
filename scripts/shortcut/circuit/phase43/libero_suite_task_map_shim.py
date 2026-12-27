"""Read LIBERO's suite → task-name map without importing libero (its import asks for a dataset path on stdin)."""

from __future__ import annotations

import ast
from pathlib import Path


def task_map(libero_pkg: Path) -> dict[str, list[str]]:
    src = (libero_pkg / "benchmark" / "libero_suite_task_map.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            return ast.literal_eval(node.value)
    raise ValueError("libero_suite_task_map not found")
