"""``dgenerate --console`` must start without importing torch or diffusers."""

import ast
import importlib.util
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


def _package_name(path: Path) -> str:
    relative = path.relative_to(_REPO).with_suffix('')
    parts = list(relative.parts)
    if parts[-1] == '__init__':
        parts = parts[:-1]
    else:
        parts = parts[:-1]
    return '.'.join(parts)


def _is_forbidden(name: str) -> bool:
    root = name.split('.', 1)[0]
    if root in _FORBIDDEN_ROOTS:
        return True
    if name in _FORBIDDEN_MODULES:
        return True
    return any(name.startswith(module + '.') for module in _FORBIDDEN_MODULES)


def _imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    package = _package_name(path)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                relative = '.' * node.level + (node.module or '')
                module = importlib.util.resolve_name(relative, package)
            else:
                module = node.module
            if not module:
                continue
            names.add(module)
            for alias in node.names:
                if alias.name != '*':
                    names.add(f'{module}.{alias.name}')
    return names


class TestConsoleImports(unittest.TestCase):
    def test_console_package_does_not_import_the_generation_stack(self):
        offenders = []
        for path in sorted(_CONSOLE.rglob('*.py')):
            for name in _imported_names(path):
                if _is_forbidden(name):
                    offenders.append(f'{path.relative_to(_REPO)} imports {name}')
        self.assertEqual(offenders, [])

    def test_relative_imports_are_resolved(self):
        init_path = _CONSOLE / 'formentries' / '__init__.py'
        names = _imported_names(init_path)
        self.assertIn('dgenerate.console.formentries.entry', names)

    def test_console_flag_does_not_load_torch(self):
        script = textwrap.dedent(
            '''
            import importlib.abc
            import importlib.util
            import pkgutil
            import sys

            sys.argv = ["dgenerate", "--console"]

            def _heavy_modules():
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
                return heavy

            class _GuardLoader(importlib.abc.Loader):
                def __init__(self, real_loader):
                    self._real_loader = real_loader

                def create_module(self, spec):
                    create_module = getattr(self._real_loader, "create_module", None)
                    if create_module is None:
                        return None
                    return create_module(spec)

                def exec_module(self, module):
                    self._real_loader.exec_module(module)

                    def main(args):
                        import dgenerate.console.console as console_mod
                        import dgenerate.console as console_pkg

                        if getattr(console_pkg, "__file__", None) is None:
                            print("STUB_CONSOLE")
                            raise SystemExit(4)
                        if console_mod.__name__ not in sys.modules:
                            print("NO_CONSOLE_MODULE")
                            raise SystemExit(4)

                        prefix = console_pkg.__name__ + "."
                        optional_backends = {
                            prefix + "imageviewer_vk",
                            prefix + "imageviewer_gl",
                            prefix + "imageviewer_metal",
                        }
                        for module_info in pkgutil.walk_packages(console_pkg.__path__, prefix):
                            if module_info.name in optional_backends:
                                try:
                                    __import__(module_info.name)
                                except ImportError:
                                    continue
                            else:
                                __import__(module_info.name)

                        heavy = _heavy_modules()
                        if heavy:
                            print("HEAVY " + " ".join(sorted(heavy)[:30]))
                            raise SystemExit(2)
                        print("OK")
                        raise SystemExit(0)

                    module.main = main

            class _GuardFinder(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path, target=None):
                    if fullname != "dgenerate.console":
                        return None
                    sys.meta_path.remove(self)
                    try:
                        spec = importlib.util.find_spec(fullname)
                    finally:
                        sys.meta_path.insert(0, self)
                    if spec is None or spec.loader is None:
                        return None
                    spec.loader = _GuardLoader(spec.loader)
                    return spec

            sys.meta_path.insert(0, _GuardFinder())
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
            timeout=120,
        )
        self.assertEqual(
            completed.returncode,
            0,
            completed.stdout + completed.stderr,
        )
        self.assertIn('OK', completed.stdout)


if __name__ == '__main__':
    unittest.main()
