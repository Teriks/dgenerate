# Copyright (c) 2023, Teriks
#
# dgenerate is distributed under the following BSD 3-Clause License
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in
#    the documentation and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
# ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""HTTP downloads that resume with Range and verify Content-Length when present."""

from __future__ import annotations

import os
import urllib.error
import urllib.request

_CHUNK_SIZE = 256 * 1024
_DEFAULT_ATTEMPTS = 3


class DownloadError(Exception):
    """Raised when a download cannot be completed or fails length checks."""


def _header_int(value) -> int | None:
    if value is None or value == '':
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _parse_content_range(header: str | None) -> tuple[int | None, int | None]:
    """Return ``(start, total)`` from a ``Content-Range`` header."""
    if not header:
        return None, None
    text = header.strip()
    if not text.lower().startswith('bytes '):
        return None, None
    spec = text[6:].strip()
    if '/' not in spec:
        return None, None
    range_part, total_part = spec.split('/', 1)
    total = None if total_part.strip() == '*' else _header_int(total_part.strip())
    if range_part.strip() == '*':
        return None, total
    if '-' not in range_part:
        return None, total
    start = _header_int(range_part.split('-', 1)[0].strip())
    return start, total


def _open(url: str, headers: dict[str, str], ssl_context):
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(request, context=ssl_context)


def _head_content_length(url: str, headers: dict[str, str], ssl_context) -> int | None:
    request = urllib.request.Request(url, headers=headers, method='HEAD')
    try:
        with urllib.request.urlopen(request, context=ssl_context) as response:
            encoding = (response.headers.get('Content-Encoding') or 'identity').lower()
            if encoding not in ('', 'identity'):
                return None
            return _header_int(response.headers.get('Content-Length'))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def download_url_to_file(
        url: str,
        dest: str,
        *,
        ssl_context=None,
        headers: dict[str, str] | None = None,
        progress_callback=None,
        resume: bool = True,
        attempts: int = _DEFAULT_ATTEMPTS,
) -> int:
    """
    Download ``url`` to ``dest``.

    An existing partial file is continued with ``Range: bytes=N-`` when the
    server supports it. If the server ignores the range and returns the whole
    body, the file is rewritten from the start. When ``Content-Length`` or a
    ``Content-Range`` total is known, the finished size must match.

    The partial file is left on disk after a failed attempt so a later call
    can resume it.

    :return: Final file size in bytes.
    """
    dest_dir = os.path.dirname(os.path.abspath(dest))
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)

    base_headers = dict(headers or {})
    downloaded = os.path.getsize(dest) if resume and os.path.isfile(dest) else 0
    last_error: Exception | None = None

    for attempt in range(1, max(1, attempts) + 1):
        req_headers = dict(base_headers)
        if downloaded:
            req_headers['Range'] = f'bytes={downloaded}-'
        try:
            try:
                response = _open(url, req_headers, ssl_context)
            except urllib.error.HTTPError as exc:
                if exc.code != 416:
                    raise
                _start, total = _parse_content_range(exc.headers.get('Content-Range'))
                if downloaded and total is not None and downloaded == total:
                    if progress_callback:
                        progress_callback(downloaded, total)
                    return downloaded
                if downloaded and total is not None and downloaded > total and os.path.isfile(dest):
                    os.remove(dest)
                    downloaded = 0
                    last_error = DownloadError(
                        f'Partial download was longer than the remote file ({total} bytes).')
                    continue
                raise DownloadError(f'HTTP 416 while downloading {url}') from exc

            with response:
                status = getattr(response, 'status', None) or response.getcode()
                encoding = (response.headers.get('Content-Encoding') or 'identity').lower()
                verify_length = encoding in ('', 'identity')

                if status == 206:
                    start, ranged_total = _parse_content_range(
                        response.headers.get('Content-Range'))
                    if start is not None and start != downloaded:
                        if start == 0:
                            downloaded = 0
                        else:
                            raise DownloadError(
                                f'Unexpected resume offset {start}, expected {downloaded}.')
                    remaining = _header_int(response.headers.get('Content-Length'))
                    total = ranged_total
                    if total is None and remaining is not None:
                        total = downloaded + remaining
                    mode = 'ab' if downloaded else 'wb'
                else:
                    downloaded = 0
                    total = _header_int(response.headers.get('Content-Length'))
                    mode = 'wb'

                if total is None and verify_length:
                    total = _head_content_length(url, base_headers, ssl_context)

                expected = total if verify_length else None

                with open(dest, mode) as handle:
                    while True:
                        chunk = response.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if progress_callback:
                            progress_callback(downloaded, expected)

                actual = os.path.getsize(dest) if os.path.isfile(dest) else 0
                if expected is not None and actual != expected:
                    last_error = DownloadError(
                        f'Download size {actual} does not match Content-Length {expected}.')
                    downloaded = actual if resume else 0
                    if not resume and os.path.isfile(dest):
                        os.remove(dest)
                        downloaded = 0
                    continue

                return actual

        except DownloadError as exc:
            last_error = exc
            downloaded = os.path.getsize(dest) if resume and os.path.isfile(dest) else 0
            if attempt >= attempts:
                raise
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_error = exc
            downloaded = os.path.getsize(dest) if resume and os.path.isfile(dest) else 0
            if attempt >= attempts:
                raise DownloadError(f'Failed to download {url}: {exc}') from exc

    if last_error is not None:
        raise DownloadError(f'Failed to download {url}: {last_error}') from last_error
    raise DownloadError(f'Failed to download {url}')
