import io
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

_INSTALLER_DIR = Path(__file__).resolve().parents[2] / 'installer'
if str(_INSTALLER_DIR) not in sys.path:
    sys.path.insert(0, str(_INSTALLER_DIR))

from network_installer.safe_extract import (  # noqa: E402
    safe_extract_tar,
    safe_extract_zip,
)


class TestSafeExtractZip(unittest.TestCase):
    def test_extracts_a_normal_member(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'ok.zip'
            dest = Path(directory) / 'out'
            dest.mkdir()
            with zipfile.ZipFile(archive, 'w') as zf:
                zf.writestr('pkg/readme.txt', 'hello')
            with zipfile.ZipFile(archive, 'r') as zf:
                safe_extract_zip(zf, str(dest))
            self.assertEqual((dest / 'pkg' / 'readme.txt').read_text(encoding='utf-8'), 'hello')

    def test_rejects_zip_slip_parent_path(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'slip.zip'
            dest = Path(directory) / 'out'
            dest.mkdir()
            outside = Path(directory) / 'evil.txt'
            with zipfile.ZipFile(archive, 'w') as zf:
                zf.writestr('../evil.txt', 'pwned')
            with zipfile.ZipFile(archive, 'r') as zf:
                with self.assertRaises(ValueError):
                    safe_extract_zip(zf, str(dest))
            self.assertFalse(outside.exists())
            self.assertEqual(list(dest.iterdir()), [])

    def test_rejects_absolute_zip_member(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'abs.zip'
            dest = Path(directory) / 'out'
            dest.mkdir()
            member = '/tmp/dgenerate-zip-slip.txt'
            with zipfile.ZipFile(archive, 'w') as zf:
                zf.writestr(member, 'pwned')
            with zipfile.ZipFile(archive, 'r') as zf:
                with self.assertRaises(ValueError):
                    safe_extract_zip(zf, str(dest))


class TestSafeExtractTar(unittest.TestCase):
    def _add_file(self, tar: tarfile.TarFile, name: str, data: bytes):
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    def test_extracts_a_normal_member(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'ok.tar'
            dest = Path(directory) / 'out'
            dest.mkdir()
            with tarfile.open(archive, 'w') as tar:
                self._add_file(tar, 'pkg/readme.txt', b'hello')
            with tarfile.open(archive, 'r') as tar:
                safe_extract_tar(tar, str(dest))
            self.assertEqual((dest / 'pkg' / 'readme.txt').read_bytes(), b'hello')

    def test_rejects_tar_slip_parent_path(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'slip.tar'
            dest = Path(directory) / 'out'
            dest.mkdir()
            outside = Path(directory) / 'evil.txt'
            with tarfile.open(archive, 'w') as tar:
                self._add_file(tar, '../evil.txt', b'pwned')
            with tarfile.open(archive, 'r') as tar:
                with self.assertRaises(ValueError):
                    safe_extract_tar(tar, str(dest))
            self.assertFalse(outside.exists())
            self.assertEqual(list(dest.iterdir()), [])

    def test_rejects_symlink_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'link.tar'
            dest = Path(directory) / 'out'
            dest.mkdir()
            with tarfile.open(archive, 'w') as tar:
                info = tarfile.TarInfo(name='escape')
                info.type = tarfile.SYMTYPE
                info.linkname = '../outside'
                tar.addfile(info)
            with tarfile.open(archive, 'r') as tar:
                with self.assertRaises(ValueError):
                    safe_extract_tar(tar, str(dest))
            self.assertFalse((dest / 'escape').exists())

    def test_rejects_absolute_symlink_target(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'abslink.tar'
            dest = Path(directory) / 'out'
            dest.mkdir()
            target = os.path.abspath(os.sep + 'tmp')
            with tarfile.open(archive, 'w') as tar:
                info = tarfile.TarInfo(name='escape')
                info.type = tarfile.SYMTYPE
                info.linkname = target
                tar.addfile(info)
            with tarfile.open(archive, 'r') as tar:
                with self.assertRaises(ValueError):
                    safe_extract_tar(tar, str(dest))


if __name__ == '__main__':
    unittest.main()
