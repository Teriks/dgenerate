import datetime
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import requests
from requests.structures import CaseInsensitiveDict

from dgenerate.filecache import WebFileCache, download_url_to_file


class _Response:
    def __init__(self, status, headers, chunks, url):
        self.status_code = status
        self.headers = CaseInsensitiveDict(headers)
        self._chunks = list(chunks)
        self.url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f'{self.status_code} Error', response=self)

    def iter_content(self, chunk_size=1):
        for chunk in self._chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestDownloadUrlToFile(unittest.TestCase):

    def setUp(self):
        self._sleep = patch('dgenerate.filecache.time.sleep').start()
        patch(
            'dgenerate.filecache.requests.head',
            side_effect=requests.ConnectionError('no head')).start()
        self.addCleanup(patch.stopall)

    def _headers(self, length, **extra):
        headers = {
            'Content-Type': 'application/octet-stream',
            'Content-Length': str(length),
        }
        headers.update(extra)
        return headers

    def test_read_timeout_resumes_with_range(self):
        payload = b'abcdefghij'
        calls = []
        url = 'https://cdn.example/model.bin?token=secret-token'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append({'headers': dict(headers or {}), 'timeout': timeout})
            if len(calls) == 1:
                return _Response(
                    200,
                    self._headers(len(payload)),
                    [payload[:4], requests.ConnectionError(
                        'Read timed out. https://cdn.example/model.bin?token=secret-token')],
                    request_url)
            start = int(headers['Range'].split('=', 1)[1].rstrip('-'))
            rest = payload[start:]
            return _Response(
                206,
                self._headers(
                    len(rest),
                    **{'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}'}),
                [rest],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin')
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.log') as log:
                result = download_url_to_file(url, path, tqdm_pbar=None, attempts=3)

            self.assertEqual(result, path)
            with open(path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)

        self.assertEqual(calls[0]['timeout'], (10, 60))
        self.assertNotIn('Range', calls[0]['headers'])
        self.assertEqual(calls[1]['headers']['Range'], 'bytes=4-')
        logged = ' '.join(str(call) for call in log.call_args_list)
        self.assertIn('Resuming', logged)
        self.assertNotIn('secret-token', logged)
        self._sleep.assert_called()

    def test_ignored_range_restarts_without_duplicating(self):
        payload = b'abcdefghij'
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append(dict(headers or {}))
            if len(calls) == 1:
                return _Response(
                    200,
                    self._headers(len(payload)),
                    [payload[:4], requests.ConnectionError('reset')],
                    request_url)
            return _Response(200, self._headers(len(payload)), [payload], request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin')
            with patch('dgenerate.filecache.requests.get', fake_get):
                download_url_to_file(
                    'https://cdn.example/model.bin', path, tqdm_pbar=None, attempts=3)
            with open(path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
        self.assertEqual(calls[1]['Range'], 'bytes=4-')

    def test_existing_partial_is_resumed(self):
        payload = b'abcdefghij'
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append(dict(headers or {}))
            start = int(headers['Range'].split('=', 1)[1].rstrip('-'))
            rest = payload[start:]
            return _Response(
                206,
                self._headers(
                    len(rest),
                    **{'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}'}),
                [rest],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin')
            with open(path, 'wb') as handle:
                handle.write(payload[:6])
            with patch('dgenerate.filecache.requests.get', fake_get):
                download_url_to_file(
                    'https://cdn.example/model.bin', path, tqdm_pbar=None)
            with open(path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
        self.assertEqual(calls[0]['Range'], 'bytes=6-')

    def test_unknown_path_resumes_without_burning_the_only_attempt(self):
        payload = b'abcdefghij'
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append(dict(headers or {}))
            if 'Range' not in (headers or {}):
                return _Response(200, self._headers(len(payload)), [payload], request_url)
            start = int(headers['Range'].split('=', 1)[1].rstrip('-'))
            rest = payload[start:]
            return _Response(
                206,
                self._headers(
                    len(rest),
                    **{'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}'}),
                [rest],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin.unfinished')
            with open(path, 'wb') as handle:
                handle.write(payload[:4])

            def resolve_path(response):
                return path

            with patch('dgenerate.filecache.requests.get', fake_get):
                download_url_to_file(
                    'https://cdn.example/model.bin',
                    resolve_path=resolve_path,
                    tqdm_pbar=None,
                    attempts=1)
            with open(path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
        self.assertEqual(calls[1]['Range'], 'bytes=4-')

    def test_short_read_is_resumed(self):
        payload = b'abcdefghij'
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append(dict(headers or {}))
            if 'Range' not in (headers or {}):
                return _Response(200, self._headers(len(payload)), [payload[:3]], request_url)
            start = int(headers['Range'].split('=', 1)[1].rstrip('-'))
            rest = payload[start:]
            return _Response(
                206,
                self._headers(
                    len(rest),
                    **{'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}'}),
                [rest],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin')
            with patch('dgenerate.filecache.requests.get', fake_get):
                download_url_to_file(
                    'https://cdn.example/model.bin', path, tqdm_pbar=None, attempts=3)
            with open(path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
        self.assertEqual(calls[1]['Range'], 'bytes=3-')

    def test_http_404_is_not_retried(self):
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append(1)
            return _Response(404, {'Content-Type': 'text/plain'}, [], request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin')
            with patch('dgenerate.filecache.requests.get', fake_get):
                with self.assertRaises(requests.HTTPError):
                    download_url_to_file(
                        'https://cdn.example/missing.bin', path, tqdm_pbar=None, attempts=4)
        self.assertEqual(len(calls), 1)
        self._sleep.assert_not_called()

    def test_retries_stop_after_attempt_limit(self):
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append(1)
            return _Response(
                200,
                self._headers(8),
                [requests.ConnectionError('Read timed out.')],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin')
            with patch('dgenerate.filecache.requests.get', fake_get):
                with self.assertRaises(requests.ConnectionError):
                    download_url_to_file(
                        'https://cdn.example/model.bin', path, tqdm_pbar=None, attempts=3)
        self.assertEqual(len(calls), 3)

    def test_completed_partial_accepts_range_not_satisfiable(self):
        payload = b'abcdefghij'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                416,
                {'Content-Range': f'bytes */{len(payload)}'},
                [],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin')
            with open(path, 'wb') as handle:
                handle.write(payload)
            with patch('dgenerate.filecache.requests.get', fake_get):
                download_url_to_file(
                    'https://cdn.example/model.bin', path, tqdm_pbar=None)
            with open(path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)


class TestWebFileCacheDownload(unittest.TestCase):

    def setUp(self):
        patch('dgenerate.filecache.time.sleep').start()
        patch(
            'dgenerate.filecache.requests.head',
            side_effect=requests.ConnectionError('no head')).start()
        self.addCleanup(patch.stopall)

    def test_failed_download_is_resumed_on_the_next_call(self):
        payload = b'0123456789abcdef'
        url = 'https://civitai.com/api/download/models/1?token=secret-token'
        phase = {'resume': False}
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            headers = dict(headers or {})
            calls.append(headers)
            disposition = 'attachment; filename="weights.safetensors"'
            if not phase['resume']:
                if 'Range' in headers:
                    start = int(headers['Range'].split('=', 1)[1].rstrip('-'))
                    return _Response(
                        206,
                        {
                            'Content-Type': 'application/octet-stream',
                            'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}',
                            'Content-Disposition': disposition,
                        },
                        [requests.ConnectionError('Read timed out.')],
                        request_url)
                return _Response(
                    200,
                    {
                        'Content-Type': 'application/octet-stream',
                        'Content-Length': str(len(payload)),
                        'Content-Disposition': disposition,
                    },
                    [payload[:5], requests.ConnectionError('Read timed out.')],
                    request_url)
            start = int(headers['Range'].split('=', 1)[1].rstrip('-'))
            rest = payload[start:]
            return _Response(
                206,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(rest)),
                    'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}',
                    'Content-Disposition': disposition,
                },
                [rest],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get):
                with self.assertRaises(requests.ConnectionError):
                    cache.download(url, tqdm_pbar=None)
            self.assertIsNone(cache.get(url))
            partials = [
                path for path in pathlib.Path(directory, '.partials').iterdir()
                if path.is_file()
                and not path.name.endswith('.meta')
                and not path.name.endswith('.lock')]
            self.assertEqual(len(partials), 1)
            self.assertEqual(partials[0].read_bytes(), payload[:5])

            phase['resume'] = True
            calls.clear()
            with patch('dgenerate.filecache.requests.get', fake_get):
                cached = cache.download(url, tqdm_pbar=None)
            self.assertTrue(cached.path.endswith('.safetensors'))
            with open(cached.path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
            self.assertEqual(calls[0]['Range'], 'bytes=5-')
            self.assertFalse(partials[0].exists())
            self.assertEqual(cached.metadata['filename'], 'weights.safetensors')
            self.assertEqual(cache.filename_for_path(cached.path), 'weights.safetensors')

            calls.clear()
            with patch('dgenerate.filecache.requests.get', fake_get):
                again = cache.download(url, tqdm_pbar=None)
            self.assertEqual(again.path, cached.path)
            self.assertEqual(calls, [])

    def test_cache_hit_backfills_missing_filename_and_retries_after_failure(self):
        payload = b'weights'
        url = 'https://civitai.com/api/download/models/9?token=secret-token&fileId=3'
        attempts = {'n': 0}

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            attempts['n'] += 1
            if attempts['n'] == 1:
                raise requests.ConnectionError('offline')
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                    'Content-Disposition': 'attachment; filename="qwen_image_2.1_turbo.safetensors"',
                },
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            cached = cache.add(
                url, payload,
                metadata={'mime-type': 'application/octet-stream'},
                ext='.safetensors')
            self.assertNotIn('filename', cached.metadata)

            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning') as warning:
                first = cache.download(url, tqdm_pbar=None)
            self.assertEqual(first.path, cached.path)
            self.assertNotIn('filename', first.metadata)
            warning.assert_called_once()
            message = warning.call_args.args[0]
            self.assertIn('https://civitai.com/api/download/models/9', message)
            self.assertNotIn('secret-token', message)
            self.assertIn('offline', message)

            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning') as warning:
                second = cache.download(url, tqdm_pbar=None)
            warning.assert_not_called()
            self.assertEqual(second.metadata['filename'], 'qwen_image_2.1_turbo.safetensors')
            self.assertEqual(cache.filename_for_path(second.path), 'qwen_image_2.1_turbo.safetensors')
            self.assertEqual(attempts['n'], 2)

    def test_github_usercontent_filename_comes_from_the_url_path(self):
        payload = b'gguf'
        url = (
            'https://raw.githubusercontent.com/city96/Wan2.1/main/'
            'wan2.1-i2v-14b-720p-Q4_K_S.gguf')

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                },
                [payload],
                'https://objects.githubusercontent.com/github-production/deadbeef')

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning') as warning:
                cached = cache.download(url, tqdm_pbar=None)
            warning.assert_not_called()
            self.assertTrue(cached.path.endswith('.gguf'))
            self.assertEqual(
                cached.metadata['filename'], 'wan2.1-i2v-14b-720p-Q4_K_S.gguf')
            self.assertEqual(
                cache.filename_for_path(cached.path),
                'wan2.1-i2v-14b-720p-Q4_K_S.gguf')

    def test_github_usercontent_cache_hit_uses_the_url_without_a_request(self):
        payload = b'weights'
        url = (
            'https://raw.githubusercontent.com/example/repo/main/'
            'dir/My%20Model.safetensors')
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append(request_url)
            return _Response(
                200, {'Content-Length': str(len(payload))}, [payload], request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            cached = cache.add(
                url, payload,
                metadata={'mime-type': 'application/octet-stream'},
                ext='.safetensors')
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning') as warning:
                again = cache.download(url, tqdm_pbar=None)
            warning.assert_not_called()
            self.assertEqual(calls, [])
            self.assertEqual(again.path, cached.path)
            self.assertEqual(again.metadata['filename'], 'My Model.safetensors')

    def test_content_disposition_wins_over_the_github_path(self):
        payload = b'weights'
        url = 'https://raw.githubusercontent.com/example/repo/main/other.safetensors'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                    'Content-Disposition': 'attachment; filename="published.safetensors"',
                },
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get):
                cached = cache.download(url, tqdm_pbar=None)
            self.assertEqual(cached.metadata['filename'], 'published.safetensors')

    def test_url_path_filename_used_when_disposition_is_missing(self):
        payload = b'gguf'
        url = (
            'https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf/'
            'resolve/main/wan2.1-i2v-14b-720p-Q4_K_S.gguf')

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                },
                [payload],
                'https://cdn-lfs.huggingface.co/repos/ab/cd/deadbeef')

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning') as warning:
                cached = cache.download(url, tqdm_pbar=None)
            warning.assert_not_called()
            self.assertTrue(cached.path.endswith('.gguf'))
            self.assertEqual(
                cached.metadata['filename'], 'wan2.1-i2v-14b-720p-Q4_K_S.gguf')

    def test_api_download_id_is_not_used_as_a_filename(self):
        payload = b'weights'
        url = 'https://civitai.com/api/download/models/714161?fileId=628851'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                },
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning') as warning:
                cached = cache.download(url, tqdm_pbar=None)
            warning.assert_called_once()
            self.assertNotIn('filename', cached.metadata)

    def test_version_like_path_segment_is_not_a_filename(self):
        payload = b'weights'
        url = 'https://cdn.example/releases/v1.2'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                },
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning') as warning:
                cached = cache.download(url, tqdm_pbar=None)
            warning.assert_called_once()
            self.assertNotIn('filename', cached.metadata)

    def test_civitai_cache_key_drops_the_token(self):
        payload = b'weights'
        url = 'https://civitai.com/api/download/models/1?fileId=3&token=secret-token'
        requests_seen = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            requests_seen.append(request_url)
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                    'Content-Disposition': 'attachment; filename="weights.safetensors"',
                },
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get):
                cached = cache.download(url, tqdm_pbar=None)
            self.assertEqual(requests_seen, [url])
            keys = list(cache.keys())
            self.assertEqual(len(keys), 1)
            self.assertNotIn('token=', keys[0])
            self.assertIn('fileId=3', keys[0])
            self.assertIsNotNone(cache.get(url))
            self.assertIsNotNone(cache.get(
                'https://civitai.com/api/download/models/1?fileId=3&token=rotated'))
            with open(cached.path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)

    def test_nameless_civitai_download_is_kept_as_a_model(self):
        payload = b'weights'
        url = 'https://civitai.com/api/download/models/714161?fileId=628851'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                },
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta='models;forever,other;hours=12')
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning'):
                cached = cache.download(url, tqdm_pbar=None)
            self.assertTrue(cached.metadata.get('model'))
            self.assertEqual(
                cache.expiry.delta_for(cached.path, cached.metadata, url=url),
                datetime.timedelta.max)

    def test_missing_content_type_does_not_raise(self):
        payload = b'abc'
        url = 'https://cdn.example/file.dat'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200,
                {'Content-Length': str(len(payload))},
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning'):
                cached = cache.download(url, tqdm_pbar=None)
            self.assertEqual(cached.metadata['mime-type'], 'unknown')

    def test_truncated_body_without_content_length_is_not_stored(self):
        url = 'https://cdn.example/model.bin'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(200, {'Content-Type': 'application/octet-stream'}, [b'abc'], request_url)

        def fake_head(request_url, headers=None, timeout=None, allow_redirects=None, **kwargs):
            return _Response(200, {'Content-Length': '10'}, [], request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache.requests.head', fake_head):
                with self.assertRaises(requests.ConnectionError):
                    cache.download(url, tqdm_pbar=None)
            self.assertIsNone(cache.get(url))

    def test_resume_sends_if_range_when_etag_was_stored(self):
        payload = b'abcdefghij'
        url = 'https://cdn.example/model.bin'
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            headers = dict(headers or {})
            calls.append(headers)
            start = int(headers['Range'].split('=', 1)[1].rstrip('-'))
            rest = payload[start:]
            return _Response(
                206,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(rest)),
                    'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}',
                    'ETag': '"abc"',
                },
                [rest],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.bin')
            with open(path, 'wb') as handle:
                handle.write(payload[:4])
            with patch('dgenerate.filecache.requests.get', fake_get):
                download_url_to_file(
                    url, path, tqdm_pbar=None,
                    headers={'If-Range': '"abc"'})
            with open(path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
        self.assertEqual(calls[0]['Range'], 'bytes=4-')
        self.assertEqual(calls[0]['If-Range'], '"abc"')

    def test_unknown_length_without_head_is_not_stored(self):
        url = 'https://cdn.example/model.bin'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200, {'Content-Type': 'application/octet-stream'}, [b'abc'], request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get):
                with self.assertRaises(requests.ConnectionError):
                    cache.download(url, tqdm_pbar=None)
            self.assertIsNone(cache.get(url))

    def test_head_error_content_length_is_ignored(self):
        url = 'https://cdn.example/model.bin'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200, {'Content-Type': 'application/octet-stream'}, [b'abc'], request_url)

        def fake_head(request_url, headers=None, timeout=None, allow_redirects=None, **kwargs):
            return _Response(404, {'Content-Length': '3'}, [], request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache.requests.head', fake_head):
                with self.assertRaises(requests.ConnectionError):
                    cache.download(url, tqdm_pbar=None)
            self.assertIsNone(cache.get(url))

    def test_webcache_resume_sends_stored_etag(self):
        payload = b'abcdefghij'
        url = 'https://cdn.example/weights.safetensors'
        phase = {'resume': False}
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            headers = dict(headers or {})
            calls.append(headers)
            disposition = 'attachment; filename="weights.safetensors"'
            if not phase['resume']:
                return _Response(
                    200,
                    {
                        'Content-Type': 'application/octet-stream',
                        'Content-Length': str(len(payload)),
                        'Content-Disposition': disposition,
                        'ETag': '"weights-1"',
                    },
                    [payload[:4], requests.ConnectionError('Read timed out.')],
                    request_url)
            start = int(headers['Range'].split('=', 1)[1].rstrip('-'))
            rest = payload[start:]
            return _Response(
                206,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(rest)),
                    'Content-Range': f'bytes {start}-{len(payload) - 1}/{len(payload)}',
                    'Content-Disposition': disposition,
                    'ETag': '"weights-1"',
                },
                [rest],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get):
                with self.assertRaises(requests.ConnectionError):
                    cache.download(url, tqdm_pbar=None)
            phase['resume'] = True
            calls.clear()
            with patch('dgenerate.filecache.requests.get', fake_get):
                cached = cache.download(url, tqdm_pbar=None)
            self.assertEqual(calls[0]['Range'], 'bytes=4-')
            self.assertEqual(calls[0]['If-Range'], '"weights-1"')
            with open(cached.path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
            self.assertEqual(cached.metadata.get('etag'), '"weights-1"')
            self.assertEqual(int(cached.metadata.get('size')), len(payload))

    def test_cache_hit_rejects_a_size_mismatch(self):
        payload = b'abcdefghij'
        url = 'https://cdn.example/weights.safetensors'
        calls = []

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            calls.append(request_url)
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                    'Content-Disposition': 'attachment; filename="weights.safetensors"',
                },
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            cached = cache.add(
                url, payload[:3],
                metadata={
                    'mime-type': 'application/octet-stream',
                    'filename': 'weights.safetensors',
                    'size': len(payload),
                },
                ext='.safetensors')
            with open(cached.path, 'wb') as handle:
                handle.write(payload[:3])
            with patch('dgenerate.filecache.requests.get', fake_get):
                again = cache.download(url, tqdm_pbar=None)
            self.assertEqual(calls, [url])
            with open(again.path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)

    def test_cache_hit_revalidates_a_stored_etag(self):
        payload = b'new-bytes!'
        url = 'https://cdn.example/weights.safetensors'
        heads = []
        gets = []

        def fake_head(request_url, headers=None, timeout=None, allow_redirects=None, **kwargs):
            heads.append(dict(headers or {}))
            return _Response(
                200,
                {
                    'ETag': '"v2"',
                    'Content-Length': str(len(payload)),
                    'Content-Type': 'application/octet-stream',
                },
                [],
                request_url)

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            gets.append(request_url)
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(payload)),
                    'ETag': '"v2"',
                    'Content-Disposition': 'attachment; filename="weights.safetensors"',
                },
                [payload],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            cached = cache.add(
                url, b'old-bytes!',
                metadata={
                    'mime-type': 'application/octet-stream',
                    'filename': 'weights.safetensors',
                    'etag': '"v1"',
                    'size': 10,
                },
                ext='.safetensors')
            with patch('dgenerate.filecache.requests.head', fake_head), \
                    patch('dgenerate.filecache.requests.get', fake_get):
                again = cache.download(url, tqdm_pbar=None)
            self.assertTrue(heads)
            self.assertEqual(heads[0].get('If-None-Match'), '"v1"')
            self.assertEqual(gets, [url])
            with open(again.path, 'rb') as handle:
                self.assertEqual(handle.read(), payload)
            self.assertNotEqual(again.path, '')
            self.assertTrue(os.path.isfile(cached.path) or again.path != cached.path)

    def test_model_download_rejects_missing_content_type(self):
        url = 'https://cdn.example/weights.safetensors'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200, {'Content-Length': '4'}, [b'html'], request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get):
                with self.assertRaises(ValueError):
                    cache.download(url, tqdm_pbar=None)
            self.assertIsNone(cache.get(url))

    def test_model_download_rejects_html_body(self):
        url = 'https://civitai.com/api/download/models/1'
        body = b'<!DOCTYPE html><html><body>login</body></html>'

        def fake_get(request_url, headers=None, stream=None, timeout=None, **kwargs):
            return _Response(
                200,
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Length': str(len(body)),
                },
                [body],
                request_url)

        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            with patch('dgenerate.filecache.requests.get', fake_get), \
                    patch('dgenerate.filecache._messages.warning'):
                with self.assertRaises(ValueError):
                    cache.download(url, tqdm_pbar=None)
            self.assertIsNone(cache.get(url))

    def test_offline_miss_redacts_the_civitai_token(self):
        url = 'https://civitai.com/api/download/models/1?token=secret-token'
        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            cache.local_files_only = True
            with self.assertRaises(Exception) as raised:
                cache.download(url, tqdm_pbar=None)
            self.assertNotIn('secret-token', str(raised.exception))
            self.assertIn('civitai.com/api/download/models/1', str(raised.exception))

    def test_private_download_urls_are_blocked(self):
        blocked = [
            'http://127.0.0.1/secret.bin',
            'http://localhost/secret.bin',
            'http://192.168.1.20/secret.bin',
            'http://10.0.0.8/secret.bin',
            'http://169.254.169.254/latest/meta-data',
            'http://[::1]/secret.bin',
        ]
        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            for url in blocked:
                with self.subTest(url=url):
                    with patch('dgenerate.filecache.requests.get') as get:
                        with self.assertRaises(requests.RequestException):
                            cache.download(url, tqdm_pbar=None)
                        get.assert_not_called()

    def test_tokenized_cache_key_is_migrated(self):
        payload = b'weights'
        tokenized = 'https://civitai.com/api/download/models/1?fileId=3&token=secret-token'
        stripped = 'https://civitai.com/api/download/models/1?fileId=3'
        with tempfile.TemporaryDirectory() as directory:
            cache = WebFileCache(
                os.path.join(directory, 'cache.db'),
                directory,
                expiry_delta=datetime.timedelta(hours=12))
            cached = cache.add(
                stripped, payload,
                metadata={
                    'mime-type': 'application/octet-stream',
                    'filename': 'weights.safetensors',
                },
                ext='.safetensors')
            with cache.kv_store as kv:
                raw = kv.get(stripped)
                kv.cursor.execute('DELETE FROM store WHERE key=?', (stripped,))
                kv.cursor.execute(
                    'INSERT INTO store (key, value, creation_date) VALUES (?, ?, ?)',
                    (tokenized, raw, datetime.datetime.now()))
            found = cache.get(tokenized)
            self.assertIsNotNone(found)
            self.assertEqual(found.path, cached.path)
            self.assertIsNotNone(cache.get(stripped))
            keys = list(cache.keys())
            self.assertEqual(keys, [stripped])
            self.assertNotIn('token=', keys[0])

            with patch('dgenerate.filecache.requests.get') as get:
                hit = cache.download(tokenized, tqdm_pbar=None)
            get.assert_not_called()
            self.assertEqual(hit.path, cached.path)
