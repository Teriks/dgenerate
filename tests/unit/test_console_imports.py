"""``dgenerate --console`` must start without importing torch or diffusers."""

import ast
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_CONSOLE = _REPO / 'dgenerate' / 'console'
_FORBIDDEN_ROOTS = {
    'torch',
    'diffusers',
}
_FORBIDDEN_MODULES = {
    'dgenerate.pipelinewrapper',
    'dgenerate.arguments',
    'dgenerate.renderloop',
}


def _imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


class TestConsoleImports(unittest.TestCase):
    def test_console_package_does_not_import_the_generation_stack(self):
        offenders = []
        for path in sorted(_CONSOLE.rglob('*.py')):
            for name in _imported_names(path):
                root = name.split('.', 1)[0]
                if root in _FORBIDDEN_ROOTS or name in _FORBIDDEN_MODULES or any(
                        name.startswith(module + '.') for module in _FORBIDDEN_MODULES):
                    offenders.append(f'{path.relative_to(_REPO)} imports {name}')
        self.assertEqual(offenders, [])

    def test_console_flag_does_not_load_torch(self):
        script = textwrap.dedent(
            '''
            import importlib.abc
            import importlib.machinery
            import sys
            import types

            sys.argv = ["dgenerate", "--console"]

            class _StubLoader(importlib.abc.Loader):
                def create_module(self, spec):
                    module = types.ModuleType(spec.name)

                    def main(args):
                        heavy = []
                        for name in sys.modules:
                            root = name.split(".", 1)[0]
                            if root in {"torch", "diffusers"}:
                                heavy.append(name)
                            elif name in {
                                "dgenerate.pipelinewrapper",
                                "dgenerate.arguments",
                                "dgenerate.renderloop",
                            } or name.startswith((
                                "dgenerate.pipelinewrapper.",
                                "dgenerate.arguments.",
                                "dgenerate.renderloop.",
                            )):
                                heavy.append(name)
                        if heavy:
                            print("HEAVY " + " ".join(sorted(heavy)[:30]))
                            raise SystemExit(2)
                        print("OK")
                        raise SystemExit(0)

                    module.main = main
                    return module

                def exec_module(self, module):
                    return None

            class _StubFinder(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path, target=None):
                    if fullname == "dgenerate.console":
                        return importlib.machinery.ModuleSpec(fullname, _StubLoader())
                    return None

            sys.meta_path.insert(0, _StubFinder())
            import dgenerate  # noqa: F401
            print("NO_CONSOLE_EXIT")
            raise SystemExit(3)
            '''
        )
        completed = subprocess.run(
            [sys.executable, '-c', script],
            cwd=str(_REPO),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            completed.returncode,
            0,
            completed.stdout + completed.stderr,
        )
        self.assertIn('OK', completed.stdout)


if __name__ == '__main__':
    unittest.main()
