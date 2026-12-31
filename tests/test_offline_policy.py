import ast
import unittest
from pathlib import Path


FORBIDDEN_NETWORK_MODULES = {
    "aiohttp",
    "ftplib",
    "httpx",
    "requests",
    "socket",
}
FORBIDDEN_EXACT_MODULES = {"http.client", "urllib.request", "urllib3"}


class OfflinePolicyTests(unittest.TestCase):
    def test_package_has_no_network_client_imports(self):
        source_root = Path(__file__).resolve().parents[1] / "src" / "protein_audit"
        violations = []
        for path in source_root.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                imported_modules = []
                if isinstance(node, ast.Import):
                    imported_modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_modules = [node.module]
                for module in imported_modules:
                    if module.split(".", 1)[0] in FORBIDDEN_NETWORK_MODULES or module in FORBIDDEN_EXACT_MODULES:
                        violations.append(f"{path.name}:{node.lineno} imports {module}")
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
