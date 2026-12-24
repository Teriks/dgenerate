import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_INSTALLER_DIR = Path(__file__).resolve().parents[2] / 'installer'
if str(_INSTALLER_DIR) not in sys.path:
    sys.path.insert(0, str(_INSTALLER_DIR))

from network_installer.platform_detection import AMD_WINDOWS_MULTIARCH_INDEX  # noqa: E402
from network_installer.uv_platform_handlers import base_uv_handler  # noqa: E402


class _Handler(base_uv_handler.BasePlatformHandler):
    """Only the parts of a platform handler that install_dgenerate uses."""

    def __init__(self, torch, torchvision):
        requires = {'torch': f'=={torch}', 'torchvision': f'=={torchvision}'}
        analyzer = types.SimpleNamespace(
            requires=requires,
            torch_version=torch,
            get_torch_version=lambda: analyzer.torch_version,
            get_dependency_version=requires.get)
        self.installer = types.SimpleNamespace(setup_analyzer=analyzer)
        self.log = []
        self.log_callback = self.log.append

    def get_venv_python(self):
        return Path('python')

    def _copy_windowed_stub(self):
        return True

    def _copy_dgenerate_executable(self):
        return True


_Handler.__abstractmethods__ = frozenset()


class TestInstallerAmdWindowsTorch(unittest.TestCase):

    def _install(self, pinned, published, extras=(), index=AMD_WINDOWS_MULTIARCH_INDEX):
        """
        Install with a fake uv.

        :param pinned: torch and torchvision versions dgenerate requires
        :param published: torch and torchvision versions on AMD's index, or ``None`` if unreachable
        :return: success, uv commands, contents of the overrides file
        """
        commands = []
        overrides = []

        def run(cmd, **kwargs):
            output, code = '', 0
            if '-c' in cmd:
                output = f'torch {published[0]}+rocm7.14.1\ntorchvision {published[1]}+rocm7.14.1\n'
            else:
                commands.append(cmd)
                if '--index-url' in cmd:
                    exact = any(f'torch[device-all]=={published and published[0]}' == c for c in cmd)
                    bounded = any('<=' in c for c in cmd)
                    code = 0 if published and (exact or bounded) else 1
                if '--overrides' in cmd:
                    path = Path(cmd[cmd.index('--overrides') + 1])
                    overrides.extend(path.read_text(encoding='utf-8').split())
                    self.addCleanup(lambda: self.assertFalse(path.exists()))
            return types.SimpleNamespace(returncode=code, stdout=output, stderr='')

        handler = _Handler(*pinned)
        with patch.object(base_uv_handler, 'run_silent', run), \
                patch.object(base_uv_handler, 'get_torch_index_url', lambda version: index):
            success = handler.install_dgenerate(Path('uv'), 'source', list(extras), index)
        return success, commands, overrides

    def test_newest_amd_build_is_kept_when_the_pin_is_not_published(self):
        success, commands, overrides = self._install(('2.14.0', '0.29.0'), ('2.12.0', '0.27.0'))
        self.assertTrue(success)
        self.assertEqual(len(commands), 3)
        self.assertIn('torch[device-all]==2.14.0', commands[0])
        self.assertIn('torch[device-all]<=2.14.0', commands[1])
        self.assertIn('torchvision[device-all]<=0.29.0', commands[1])
        # Without these the dgenerate install replaces the AMD build with the PyPI build
        self.assertEqual(
            overrides, ['torch==2.12.0+rocm7.14.1', 'torchvision==0.27.0+rocm7.14.1'])

    def test_pinned_version_is_used_when_published(self):
        success, commands, overrides = self._install(('2.12.0', '0.27.0'), ('2.12.0', '0.27.0'))
        self.assertTrue(success)
        self.assertEqual(len(commands), 2)
        self.assertIn('torch[device-all]==2.12.0', commands[0])
        self.assertEqual(
            overrides, ['torch==2.12.0+rocm7.14.1', 'torchvision==0.27.0+rocm7.14.1'])

    def test_unreachable_index_stops_the_install(self):
        success, commands, _ = self._install(('2.14.0', '0.29.0'), None)
        self.assertFalse(success)
        self.assertFalse(any('source' in command for command in commands))

    def test_amd_versions_replace_the_xformers_overrides(self):
        success, _, overrides = self._install(
            ('2.14.0', '0.29.0'), ('2.9.1', '0.24.1'), extras=['xformers'])
        self.assertTrue(success)
        self.assertEqual(
            overrides, ['torch==2.9.1+rocm7.14.1', 'torchvision==0.24.1+rocm7.14.1'])

    def test_other_indexes_do_not_override(self):
        success, commands, overrides = self._install(
            ('2.14.0', '0.29.0'), None, index='https://download.pytorch.org/whl/cu132')
        self.assertTrue(success)
        self.assertEqual(len(commands), 1)
        self.assertEqual(overrides, [])


if __name__ == '__main__':
    unittest.main()
