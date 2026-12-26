import importlib.util
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
_INSTALLER_DIR = _REPO / 'installer'
if str(_INSTALLER_DIR) not in sys.path:
    sys.path.insert(0, str(_INSTALLER_DIR))

from network_installer.github_client import GitHubClient  # noqa: E402
from network_installer.http_download import DownloadError, download_url_to_file  # noqa: E402


def _load_hf_builder():
    path = _REPO / 'assetgen' / 'builders' / 'hf_configs_builder.py'
    spec = importlib.util.spec_from_file_location('hf_configs_builder', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HfConfigsBuilder


class _Headers(dict):
    def get(self, key, default=None):
        for existing, value in self.items():
            if existing.lower() == key.lower():
                return value
        return default


class _Response:
    def __init__(self, body: bytes, status=200, headers=None):
        self._body = body
        self._offset = 0
        self.status = status
        self.headers = _Headers(headers or {})

    def read(self, size=-1):
        if size is None or size < 0:
            chunk = self._body[self._offset:]
            self._offset = len(self._body)
            return chunk
        chunk = self._body[self._offset:self._offset + size]
        self._offset += len(chunk)
        return chunk

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestManifestIncludesPoetry(unittest.TestCase):
    def test_manifest_lists_poetry_metadata(self):
        text = (_REPO / 'MANIFEST.in').read_text(encoding='utf-8')
        self.assertIn('include poetry/pyproject.toml', text)
        self.assertIn('include poetry/poetry.lock', text)


class TestSilentInstallDocs(unittest.TestCase):
    def test_template_defaults_to_latest_stable_release(self):
        text = (_REPO / 'assetgen' / 'templates' / 'docs' / 'sections' /
                'install' / 'network_installer.template.rst').read_text(encoding='utf-8')
        self.assertIn("GitHub's latest stable release", text)
        self.assertNotIn('installs the\n``master`` branch', text)


class TestTokenizerIndexSkipAndDedup(unittest.TestCase):
    def _builder(self, project_dir: Path):
        builder_cls = _load_hf_builder()
        builder = builder_cls(project_dir=project_dir)
        builder.output_dir.mkdir(parents=True, exist_ok=True)
        return builder

    def test_missing_index_is_not_up_to_date(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            builder = self._builder(project)
            repo_dir_name = 'models--org--demo'
            repo_path = builder.output_dir / repo_dir_name
            repo_path.mkdir()
            (repo_path / 'config.json').write_text('{}', encoding='utf-8')
            blobs = builder.output_dir / 'blobs'
            blobs.mkdir()
            (blobs / ('ab' * 32)).write_bytes(b'blob')

            self.assertFalse(builder._repo_files_present(repo_path, repo_dir_name))

    def test_dedup_refuses_to_wipe_blobs_when_index_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            builder = self._builder(project)
            repo = builder.output_dir / 'models--org--demo' / 'tokenizer'
            repo.mkdir(parents=True)
            (repo / 'tokenizer_config.json').write_text('{}', encoding='utf-8')
            digest = 'cd' * 32
            blobs = builder.output_dir / 'blobs'
            blobs.mkdir()
            blob = blobs / digest
            blob.write_bytes(b'keep-me')

            with self.assertRaises(RuntimeError):
                builder._dedup_tokenizer_payloads()

            self.assertTrue(blob.is_file())
            self.assertEqual(blob.read_bytes(), b'keep-me')
            self.assertFalse((builder.output_dir / 'tokenizer_index.json').exists())


class TestGithubPaginationHosts(unittest.TestCase):
    def test_next_page_stays_on_github(self):
        header = (
            '<https://api.github.com/repos/Teriks/dgenerate/releases?page=2>; rel="next"'
        )
        self.assertEqual(
            GitHubClient._next_page_url(header),
            'https://api.github.com/repos/Teriks/dgenerate/releases?page=2')

    def test_next_page_rejects_foreign_hosts(self):
        header = '<https://evil.example/steal>; rel="next"'
        self.assertIsNone(GitHubClient._next_page_url(header))

    def test_next_page_rejects_http(self):
        header = '<http://api.github.com/repos/Teriks/dgenerate/releases?page=2>; rel="next"'
        self.assertIsNone(GitHubClient._next_page_url(header))


class TestInstallerDownloads(unittest.TestCase):
    def test_verifies_content_length(self):
        body = b'abcdef'
        response = _Response(body, headers={'Content-Length': '6'})

        with tempfile.TemporaryDirectory() as directory:
            dest = os.path.join(directory, 'file.bin')
            with patch('urllib.request.urlopen', return_value=response):
                size = download_url_to_file('https://example.test/file.bin', dest, attempts=1)
            self.assertEqual(size, 6)
            with open(dest, 'rb') as handle:
                self.assertEqual(handle.read(), body)

    def test_short_body_fails_length_check(self):
        response = _Response(b'abc', headers={'Content-Length': '6'})

        with tempfile.TemporaryDirectory() as directory:
            dest = os.path.join(directory, 'file.bin')
            with patch('urllib.request.urlopen', return_value=response):
                with self.assertRaises(DownloadError):
                    download_url_to_file(
                        'https://example.test/file.bin', dest, attempts=1, resume=False)
            self.assertFalse(os.path.exists(dest))

    def test_resume_sends_range_and_appends(self):
        payload = b'abcdef'
        calls = []

        def fake_urlopen(request, context=None):
            range_header = request.get_header('Range')
            calls.append(range_header)
            if range_header:
                start = int(range_header.split('=', 1)[1].rstrip('-'))
                rest = payload[start:]
                return _Response(
                    rest,
                    status=206,
                    headers={
                        'Content-Length': str(len(rest)),
                        'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}',
                    })
            return _Response(payload, headers={'Content-Length': str(len(payload))})

        with tempfile.TemporaryDirectory() as directory:
            dest = os.path.join(directory, 'file.bin')
            with open(dest, 'wb') as handle:
                handle.write(payload[:3])
            with patch('urllib.request.urlopen', side_effect=fake_urlopen):
                size = download_url_to_file('https://example.test/file.bin', dest, attempts=1)
            self.assertEqual(size, 6)
            with open(dest, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
            self.assertEqual(calls, ['bytes=3-'])

    def test_head_is_ignored_when_it_fails(self):
        body = b'xyz'
        get_response = _Response(body, headers={})

        def fake_urlopen(request, context=None):
            if request.get_method() == 'HEAD':
                raise urllib.error.URLError('no head')
            return get_response

        with tempfile.TemporaryDirectory() as directory:
            dest = os.path.join(directory, 'file.bin')
            with patch('urllib.request.urlopen', side_effect=fake_urlopen):
                size = download_url_to_file('https://example.test/file.bin', dest, attempts=1)
            self.assertEqual(size, 3)


if __name__ == '__main__':
    unittest.main()
