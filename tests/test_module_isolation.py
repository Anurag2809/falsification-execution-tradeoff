from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTAL_MODULES = [
    "ood_falsification_transfer",
    "reverse_execution_degradation",
    "pareto_interference_tradeoff",
    "paraphrased_horizon_scaling",
]


def test_strict_module_isolation() -> None:
    """Verify every experimental module has zero imports from sibling modules."""
    violations: list[str] = []
    for mod in EXPERIMENTAL_MODULES:
        mod_dir = REPO_ROOT / mod
        assert mod_dir.is_dir(), f"Missing module directory: {mod_dir}"
        other_mods = set(EXPERIMENTAL_MODULES) - {mod}
        for py_file in mod_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in other_mods:
                            violations.append(f"{py_file}: imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in other_mods:
                        violations.append(f"{py_file}: imports from {node.module}")
    assert not violations, "Cross-module import violations:\n" + "\n".join(violations)
