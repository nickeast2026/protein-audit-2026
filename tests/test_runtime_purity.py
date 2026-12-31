"""The runtime must import nothing outside the standard library.

numpy, onnxruntime, torch and transformers are optional extras. A module-level
import of any of them turns it into a hard dependency for every user, silently,
and the failure would only show up on a machine that does not have it. The offline-policy
test already forbids network clients; this forbids everything else that is not
stdlib, and permits the optional extras only inside a function body where an
ImportError can be caught and turned into an abstention.

Four modules added in 0.24 -- clustering, plate_policy, plate_score and esm2 --
sit in the package while being used only by scripts, tests and one CLI
subcommand. They are covered here for the same reason as everything else: being
unused today is not a reason to let them import numpy tomorrow.
"""

import ast
import sys
import unittest
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "src" / "protein_audit"

# Permitted only inside a function body, where ImportError becomes an abstention.
LAZY_ONLY = frozenset({"numpy", "onnxruntime", "torch", "transformers"})


def _stdlib_names() -> frozenset[str]:
    names = set(sys.stdlib_module_names)
    names.discard("this")
    names.discard("antigravity")
    return frozenset(names)


STDLIB = _stdlib_names()


def _module_level_imports(tree: ast.Module) -> list[tuple[str, int]]:
    """Top-level and class-level imports, i.e. everything executed on import."""

    found: list[tuple[str, int]] = []

    def walk(node: ast.AST, inside_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, True)
                continue
            if not inside_function:
                if isinstance(child, ast.Import):
                    found.extend((alias.name, child.lineno) for alias in child.names)
                elif isinstance(child, ast.ImportFrom) and child.module and not child.level:
                    found.append((child.module, child.lineno))
            walk(child, inside_function)

    walk(tree, False)
    return found


def _lazy_imports(tree: ast.Module) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Import):
                found.extend((alias.name, child.lineno) for alias in child.names)
            elif isinstance(child, ast.ImportFrom) and child.module and not child.level:
                found.append((child.module, child.lineno))
    return found


class RuntimePurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = sorted(SOURCE.glob("*.py"))
        cls.trees = {
            path: ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for path in cls.modules
        }

    def test_the_package_has_modules_to_check(self):
        self.assertGreater(len(self.modules), 40)

    def test_no_module_level_import_outside_the_standard_library(self):
        violations = []
        for path, tree in self.trees.items():
            for name, line in _module_level_imports(tree):
                root = name.split(".", 1)[0]
                if root in STDLIB or root == "protein_audit":
                    continue
                violations.append(f"{path.name}:{line} imports {name}")
        self.assertEqual(
            violations, [],
            "runtime must be stdlib-only; these are imported when the package loads",
        )

    def test_optional_extras_are_never_module_level(self):
        violations = []
        for path, tree in self.trees.items():
            for name, line in _module_level_imports(tree):
                if name.split(".", 1)[0] in LAZY_ONLY:
                    violations.append(f"{path.name}:{line} imports {name}")
        self.assertEqual(
            violations, [],
            "optional extras must be imported lazily, never at module level",
        )

    def test_where_the_extras_are_used_they_are_used_lazily(self):
        lazy_users = {
            path.name
            for path, tree in self.trees.items()
            for name, _ in _lazy_imports(tree)
            if name.split(".", 1)[0] in LAZY_ONLY
        }
        # NetSolP and ESM-2 are the documented optional-extra paths; if either
        # stops being true the constraint has moved and this should be revisited.
        self.assertIn("netsolp.py", lazy_users)
        self.assertIn("esm2.py", lazy_users)

    def test_the_modules_added_in_0_24_are_covered(self):
        names = {path.name for path in self.modules}
        for added in ("clustering.py", "plate_policy.py", "plate_score.py", "esm2.py"):
            self.assertIn(added, names)

    def test_importing_the_whole_package_needs_no_third_party_module(self):
        """Import every module and confirm no optional extra was pulled in."""

        import importlib

        before = set(sys.modules)
        for path in self.modules:
            if path.stem in {"__init__", "__main__"}:
                continue
            importlib.import_module(f"protein_audit.{path.stem}")
        pulled = {name.split(".", 1)[0] for name in set(sys.modules) - before}
        self.assertEqual(
            sorted(pulled & LAZY_ONLY), [],
            "importing the package pulled in an optional extra",
        )


if __name__ == "__main__":
    unittest.main()
