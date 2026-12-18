import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_INSTALLER_DIR = Path(__file__).resolve().parents[2] / 'installer'
if str(_INSTALLER_DIR) not in sys.path:
    sys.path.insert(0, str(_INSTALLER_DIR))

from network_installer.uv_platform_handlers.linux_uv_handler import (  # noqa: E402
    LinuxPlatformHandler,
)


def _handler(venv: Path, logs: list[str]) -> LinuxPlatformHandler:
    class _Installer:
        source_dir = str(venv)
        system = 'linux'
        install_base = venv.parent
        uv_dir = venv.parent / 'uv'
        venv_dir = venv

    installer = _Installer()
    installer.log_callback = logs.append
    return LinuxPlatformHandler(installer)


def _python_home(root: Path) -> Path:
    home = root / 'cpython' / 'bin'
    home.mkdir(parents=True)
    lib = root / 'cpython' / 'lib'
    lib.mkdir()
    venv = root / 'venv'
    venv.mkdir()
    (venv / 'pyvenv.cfg').write_text(f'home = {home}\n', encoding='utf-8')
    return lib


class TestBundledTkXft(unittest.TestCase):

    def test_tk9_library_name_counts_as_bundled_tk(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = _python_home(Path(tmp))
            (lib / 'libtcl9.0.so').write_bytes(b'\x7fELF' + b'no-xft')
            (lib / 'libtcl9tk9.0.so').write_bytes(b'\x7fELF' + b'XftFontOpen')
            handler = _handler(Path(tmp) / 'venv', [])
            self.assertTrue(handler._bundled_tk_has_xft())

    def test_linker_script_does_not_hide_xft_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = _python_home(Path(tmp))
            (lib / 'libtk8.6.so').write_text('INPUT(libtk8.6.so.0)\n', encoding='utf-8')
            (lib / 'libtk8.6.so.0').write_bytes(b'\x7fELF' + b'XftFontOpen')
            (lib / 'libtkstub8.6.so').write_bytes(b'\x7fELF' + b'no-font-system')
            handler = _handler(Path(tmp) / 'venv', [])
            self.assertTrue(handler._bundled_tk_has_xft())

    def test_pre_xft_backup_keeps_the_workaround(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = _python_home(Path(tmp))
            (lib / 'libtk8.6.so').write_bytes(b'\x7fELF' + b'XftFontOpen')
            (lib / 'libtk8.6.so.uv_backup').write_bytes(b'\x7fELF' + b'classic')
            handler = _handler(Path(tmp) / 'venv', [])
            self.assertFalse(handler._bundled_tk_has_xft())

    def test_xft_build_restores_a_previous_workaround(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = _python_home(root)
            (lib / 'libtk8.6.so').write_bytes(b'replaced-by-system')
            (lib / 'libtk8.6.so.uv_backup').write_bytes(b'\x7fELF' + b'XftFontOpen')
            (lib / 'libtcl8.6.so').write_bytes(b'replaced-tcl')
            (lib / 'libtcl8.6.so.uv_backup').write_bytes(b'original-tcl')
            tcl = lib / 'tcl8.6'
            tcl.mkdir()
            (tcl / 'init.tcl').write_text(
                '# package require -exact Tcl 8.6.14 # Commented out by dgenerate installer\n',
                encoding='utf-8')
            (tcl / 'init.tcl.dgenerate_backup').write_text(
                'package require -exact Tcl 8.6.14\n',
                encoding='utf-8')

            logs: list[str] = []
            handler = _handler(root / 'venv', logs)
            with mock.patch.object(
                    handler, '_symlink_system_tcl_tk_libraries') as symlink, \
                    mock.patch.object(handler, '_fix_init_tcl_file') as fix_init, \
                    mock.patch(
                        'network_installer.uv_platform_handlers.base_uv_handler.'
                        'BasePlatformHandler.apply_source_patches',
                        return_value=True):
                self.assertTrue(handler.apply_source_patches(str(root), '6.0.0'))

            symlink.assert_not_called()
            fix_init.assert_not_called()
            self.assertEqual((lib / 'libtk8.6.so').read_bytes(), b'\x7fELF' + b'XftFontOpen')
            self.assertFalse((lib / 'libtk8.6.so.uv_backup').exists())
            self.assertEqual((lib / 'libtcl8.6.so').read_bytes(), b'original-tcl')
            self.assertEqual(
                (tcl / 'init.tcl').read_text(encoding='utf-8'),
                'package require -exact Tcl 8.6.14\n')
            self.assertTrue(any('Xft' in message for message in logs))

    def test_pre_xft_build_still_applies_the_workaround(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = _python_home(root)
            (lib / 'libtk8.6.so').write_bytes(b'\x7fELF' + b'classic-x11')

            handler = _handler(root / 'venv', [])
            with mock.patch.object(handler, '_check_tcl_tk_installed', return_value=True), \
                    mock.patch.object(
                        handler, '_symlink_system_tcl_tk_libraries', return_value=True) as symlink, \
                    mock.patch.object(
                        handler, '_fix_init_tcl_file', return_value=True) as fix_init, \
                    mock.patch(
                        'network_installer.uv_platform_handlers.base_uv_handler.'
                        'BasePlatformHandler.apply_source_patches',
                        return_value=True):
                self.assertTrue(handler.apply_source_patches(str(root), '6.0.0'))

            symlink.assert_called_once_with()
            fix_init.assert_called_once_with()
