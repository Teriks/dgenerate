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
import contextlib
import os
import pathlib
import threading
import typing
import urllib.parse

import tqdm

import dgenerate.filecache as _filecache

# noinspection PyUnresolvedReferences
from dgenerate.filecache import (
    WebCacheExpiry,
    WebCacheExpiryParseError,
    WebFileCacheOfflineModeException,
)

__doc__ = """
Single point of access to the global dgenerate web cache.

The cache is created the first time it is used, not when this module is imported.
Creating it deletes expired files, so ``DGENERATE_CACHE``,
``DGENERATE_WEB_CACHE_EXPIRY_DELTA``, and ``DGENERATE_WEB_CACHE_PARTIAL_EXPIRY_DELTA``
must be in the environment before that happens.
"""

cache: _filecache.WebFileCache
"""
The global web cache, created on first access.
"""

_cache_lock = threading.RLock()
_cache_settings: tuple[str, str, str] | None = None

# Offline mode requested before the cache exists. --offline-mode is
# handled before init.dgen runs, and must not create the cache.
_offline_mode = False


def get_web_cache_directory() -> str:
    """
    Get the default web cache directory.

    Or the value of the environmental variable ``DGENERATE_CACHE`` joined with ``web``.

    :return: string (directory path)
    """
    user_cache_path = os.environ.get('DGENERATE_CACHE')

    if user_cache_path is not None:
        path = os.path.join(os.path.expanduser(user_cache_path), 'web')
    else:
        path = os.path.expanduser(os.path.join('~', '.cache', 'dgenerate', 'web'))

    pathlib.Path(path).mkdir(parents=True, exist_ok=True)

    return path


def _environment_settings() -> tuple[str, str, str]:
    return (
        get_web_cache_directory(),
        os.environ.get('DGENERATE_WEB_CACHE_EXPIRY_DELTA',
                       _filecache.DEFAULT_WEB_CACHE_EXPIRY),
        os.environ.get('DGENERATE_WEB_CACHE_PARTIAL_EXPIRY_DELTA',
                       _filecache.DEFAULT_WEB_CACHE_PARTIAL_EXPIRY)
    )


def _parse_setting(name: str, parser: typing.Callable, value: str):
    try:
        return parser(value)
    except WebCacheExpiryParseError as e:
        raise WebCacheExpiryParseError(
            f'{name} environmental variable not parseable: {e}') from e


def reload_settings():
    """
    Apply the web cache environmental variables to the global web cache.

    Creates the cache if it does not exist, and replaces it if ``DGENERATE_CACHE``,
    ``DGENERATE_WEB_CACHE_EXPIRY_DELTA``, or ``DGENERATE_WEB_CACHE_PARTIAL_EXPIRY_DELTA``
    have changed since it was created. Offline mode is preserved.

    The dgenerate command line tool calls this after executing ``init.dgen``.

    :raises WebCacheExpiryParseError: If an expiry variable cannot be parsed.
    """
    global cache, _cache_settings

    with _cache_lock:
        settings = _environment_settings()
        if 'cache' in globals() and settings == _cache_settings:
            return

        directory, expiry, partial_expiry = settings

        # Parse both before the constructor deletes anything.
        expiry = _parse_setting(
            'DGENERATE_WEB_CACHE_EXPIRY_DELTA',
            WebCacheExpiry.parse, expiry)
        partial_expiry = _parse_setting(
            'DGENERATE_WEB_CACHE_PARTIAL_EXPIRY_DELTA',
            _filecache.parse_partial_expiry_delta, partial_expiry)

        new_cache = _filecache.WebFileCache(
            os.path.join(directory, 'cache.db'),
            directory,
            expiry_delta=expiry,
            partial_expiry_delta=partial_expiry)
        new_cache.local_files_only = is_offline_mode()

        cache = new_cache
        _cache_settings = settings


def _get_cache() -> _filecache.WebFileCache:
    with _cache_lock:
        if 'cache' not in globals():
            reload_settings()
        return cache


def __getattr__(name: str):
    # Only called when the module has no such attribute,
    # which for ``cache`` means it has not been created.
    if name == 'cache':
        return _get_cache()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# civitai.red is a reverse proxy of civitai.com. Downloads on either host
# require the same API token; a request without it is redirected to
# /login?reason=download-auth.
_CIVITAI_HOSTS = frozenset({
    'civitai.com',
    'www.civitai.com',
    'civitai.red',
    'www.civitai.red',
})


def is_civitai_host(url: str) -> bool:
    """
    Whether ``url`` is a CivitAI host that accepts ``CIVIT_AI_TOKEN``.

    This is ``civitai.com`` and the ``civitai.red`` mirror, with or without
    a ``www`` prefix.

    :param url: a URL or host-bearing string
    :return: ``True`` when the hostname is a recognized CivitAI host
    """
    host = (urllib.parse.urlparse(url).hostname or '').lower()
    return host in _CIVITAI_HOSTS


def _append_tokens_to_url(url: str) -> str:
    # append API tokens from environment

    parsed_url = urllib.parse.urlparse(url)

    if is_civitai_host(url) and parsed_url.path.startswith("/api/download"):
        query_params = urllib.parse.parse_qs(parsed_url.query)

        if 'CIVIT_AI_TOKEN' in os.environ:
            token_val = os.environ.get('CIVIT_AI_TOKEN')
            if token_val and 'token' not in query_params:
                query_params['token'] = token_val

        new_query = urllib.parse.urlencode(query_params, doseq=True)
        new_url = urllib.parse.urlunparse(parsed_url._replace(query=new_query))
        return new_url

    return url


def _is_huggingface_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or '').lower()
    return (
        host == 'hf.co' or host.endswith('.hf.co') or
        host == 'huggingface.co' or host.endswith('.huggingface.co')
    )


def huggingface_authorization_header(url: str, auth_token: str | None = None) -> dict[str, str]:
    """
    ``Authorization`` header for a Hugging Face URL, when a token is available.

    The token is not added to the URL. The web cache keeps using the URL as its key.

    :param url: download URL
    :param auth_token: explicit token, or ``None`` to use :py:func:`dgenerate.hfhub.resolve_auth_token`
    :return: a one-entry header dict, or an empty dict
    """
    if not _is_huggingface_url(url):
        return {}
    # Imported lazily: hfhub imports this module.
    import dgenerate.hfhub as _hfhub
    token = _hfhub.resolve_auth_token(auth_token)
    if not token:
        return {}
    return {'Authorization': f'Bearer {token}'}


def is_offline_mode() -> bool:
    """
    Check if the web cache is in offline mode.

    :return: ``True`` if the web cache is in offline mode, ``False`` otherwise.
    """
    with _cache_lock:
        return cache.local_files_only if 'cache' in globals() else _offline_mode


def _set_offline_mode(enabled: bool):
    global _offline_mode
    with _cache_lock:
        _offline_mode = enabled
        if 'cache' in globals():
            cache.local_files_only = enabled


def enable_offline_mode():
    """
    Enable offline mode for the web cache.

    This will prevent any network requests from being made, and will only use files
    that are already in the web cache.
    """
    _set_offline_mode(True)


def disable_offline_mode():
    """
    Disable offline mode for the web cache.

    This will allow network requests to be made again.
    """
    _set_offline_mode(False)


@contextlib.contextmanager
def offline_mode_context(enabled=True):
    """
    Context manager to temporarily enable or disable offline mode for the web cache.

    :param enabled: If ``True``, enables offline mode. If ``False``, disables it.
    """
    original_mode = is_offline_mode()
    _set_offline_mode(enabled)
    try:
        yield
    finally:
        _set_offline_mode(original_mode)


def create_web_cache_file(url,
                          mime_acceptable_desc: str | None = None,
                          mimetype_is_supported: typing.Callable[[str], bool] | None = None,
                          unknown_mimetype_exception: type[Exception] = ValueError,
                          overwrite: bool = False,
                          tqdm_pbar=tqdm.tqdm,
                          local_files_only: bool = False,
                          auth_token: str | None = None) \
        -> tuple[str, str]:
    """
    Download a file from a url and add it to dgenerate's temporary web cache that is
    available to all concurrent dgenerate processes.

    If the file exists in the cache already, return information for the existing file.

    Append API tokens if applicable, such as ``CIVIT_AI_TOKEN`` from your environment.

    :raise requests.RequestException: Can raise any exception
        raised by ``requests.get`` for request related errors.

    :raise WebFileCacheOfflineModeException:
        If the web cache is in offline mode and the file is not found in the cache.

    :param url: The url
    :param mime_acceptable_desc: A description of acceptable mimetypes for use in exceptions.
    :param mimetype_is_supported: A function that determines if a mimetype is supported for downloading.
    :param unknown_mimetype_exception: The exception type to raise when an unknown mimetype is encountered.
    :param overwrite: Always overwrite any previously cached file?
    :param tqdm_pbar: tqdm progress bar type, if set to ``None`` no progress bar will be used. Defaults to ``tqdm.tqdm``
    :param local_files_only: If ``True``, do not attempt to download files, only check cache.
    :param auth_token: Hugging Face token for a gated ``huggingface.co`` URL.
    :return: tuple(mimetype_str, filepath)
    """

    url = _append_tokens_to_url(url)

    cached_file = _get_cache().download(
        url,
        mime_acceptable_desc,
        mimetype_is_supported,
        unknown_mimetype_exception,
        overwrite,
        tqdm_pbar,
        local_files_only,
        extra_headers=huggingface_authorization_header(url, auth_token))

    return cached_file.metadata['mime-type'], cached_file.path


def cached_content_filename(path: str) -> str | None:
    """
    Original download name for a file in the web cache.

    The file on disk is named with a generated id. This is the basename from
    the server's ``Content-Disposition`` header or, when that header is
    absent, a file name in the requested URL path. ``None`` when neither
    was stored.

    :param path: path returned by :py:func:`create_web_cache_file`
    :return: the server file name, or ``None`` when ``path`` is not a cache file
        or the name has not been stored yet
    """
    return _get_cache().filename_for_path(path)


def request_mimetype(url, local_files_only: bool = False, auth_token: str | None = None) -> str:
    """
    Request the mimetype of a file at a URL, if the file exists in the cache, a known mimetype
    is returned without connecting to the internet. Otherwise, connect to the internet
    to retrieve the mimetype, this action does not update the cache.

    :param url: The url
    :param local_files_only: If ``True``, do not make a request, only check the cache.
    :param auth_token: Hugging Face token for a gated ``huggingface.co`` URL.

    :raise WebFileCacheOfflineModeException:
        If the web cache is in offline mode and the file data is not found in the cache.

    :return: mimetype string
    """

    url = _append_tokens_to_url(url)
    return _get_cache().request_mimetype(
        url, local_files_only,
        extra_headers=huggingface_authorization_header(url, auth_token))


def is_downloadable_url(string) -> bool:
    """
    Does a string represent a URL that can be downloaded into the web cache?

    :param string: the string
    :return: ``True`` or ``False``
    """
    return _filecache.WebFileCache.is_downloadable_url(string)
