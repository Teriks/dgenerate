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
import contextvars
import os
import re
import typing
import urllib.parse
import huggingface_hub
import dgenerate.exceptions
import dgenerate.messages as _messages
import dgenerate.types as _types
import dgenerate.webcache as _webcache

__doc__ = """Hugging Face Hub utilities for supporting Hugging Face downloads."""

# Explicit ``--auth-token`` for the current render or config run.
# ``HF_TOKEN`` is set alongside this so libraries that only read the environment see it.
_AUTH_TOKEN: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    'dgenerate_auth_token', default=None)


def resolve_auth_token(auth_token: str | None = None) -> str | None:
    """
    Resolve the Hugging Face token to use for a download.

    An explicit token wins. Otherwise the token set by :py:func:`auth_token_context`
    is used, then :py:func:`huggingface_hub.get_token` (``HF_TOKEN`` or a saved login).

    :param auth_token: token passed by the caller, such as ``--auth-token``
    :return: token string, or ``None`` when no token is available
    """
    if isinstance(auth_token, str) and auth_token.strip():
        return auth_token.strip()
    current = _AUTH_TOKEN.get()
    if current:
        return current
    return huggingface_hub.get_token()


@contextlib.contextmanager
def auth_token_context(auth_token: str | None):
    """
    Use ``auth_token`` as the Hugging Face token until the block exits.

    Sets ``HF_TOKEN`` for libraries that read the environment, and a context
    variable for dgenerate's own download helpers. An empty token leaves both
    unchanged. The previous environment value is restored on exit.

    :param auth_token: token from ``--auth-token`` or a library caller
    """
    token = auth_token.strip() if isinstance(auth_token, str) else ''
    if not token:
        yield
        return

    reset = _AUTH_TOKEN.set(token)
    previous = os.environ.get('HF_TOKEN')
    os.environ['HF_TOKEN'] = token
    try:
        yield
    finally:
        _AUTH_TOKEN.reset(reset)
        if previous is None:
            os.environ.pop('HF_TOKEN', None)
        else:
            os.environ['HF_TOKEN'] = previous


class NonHFDownloadError(Exception):
    """Raised when a non-Hugging Face download fails."""
    pass


class NonHFModelDownloadError(NonHFDownloadError):
    """Raised when a non-Hugging Face model download fails."""
    pass


class NonHFConfigDownloadError(NonHFDownloadError):
    """Raised when a non-Hugging Face config download fails."""
    pass


class HFBlobLink:
    """
    A Hugging Face model file URL, either ``/blob/`` or ``/resolve/``.

    Every other URL does not parse.
    """

    repo_id: str
    revision: str
    subfolder: str
    weight_name: str

    def __init__(self,
                 repo_id: str,
                 revision: str,
                 subfolder: str,
                 weight_name: str):
        self.repo_id = repo_id
        self.revision = revision
        self.subfolder = subfolder
        self.weight_name = weight_name

    def __str__(self):
        return str(_types.get_public_attributes(self))

    def __repr__(self):
        return str(self)

    __REGEX = re.compile(
        r'https?://(?:(?:www\.)?huggingface\.co|(?:www\.)?hf\.co)/'
        r'(?P<repo_id>(?!datasets/)(?!spaces/)[^/]+/[^/]+)/'
        r'(?:blob|resolve)/(?P<revision>refs/[^/]+/[^/]+|[^/]+)/'
        r'(?:(?P<subfolder>.+)/)?(?P<weight_name>[^?#]+)')

    @staticmethod
    def parse(blob_link):
        """
        Parse a Hugging Face model ``/blob/`` or ``/resolve/`` URL.

        Hosts ``huggingface.co``, ``www.huggingface.co``, and ``hf.co`` are accepted.
        Every other URL returns ``None``. The query string is not part of the file name.
        Percent-encoded path segments are decoded. Revisions such as ``refs/pr/1``
        are kept intact.

        :param blob_link: supposed blob or resolve link
        :return: :py:class:`.HFBlobLink` or None
        """

        match = HFBlobLink.__REGEX.match(blob_link or '')

        if match and match.group('weight_name'):
            subfolder = match.group('subfolder')
            result = HFBlobLink(
                urllib.parse.unquote(match.group('repo_id')),
                urllib.parse.unquote(match.group('revision')),
                urllib.parse.unquote(subfolder) if subfolder else subfolder,
                urllib.parse.unquote(match.group('weight_name')))

            logged_link = (blob_link or '').split('?', 1)[0].split('#', 1)[0]
            _messages.debug_log(
                f'Parsed huggingface Blob Link: {logged_link} -> {result}')
            return result

        return None


_SINGLE_FILE_EXTENSIONS = {'.pt', '.pth', '.bin', '.ckpt', '.safetensors', '.gguf'}


def _url_weight_name(path: str) -> str:
    parsed = urllib.parse.urlparse(path)
    return urllib.parse.unquote(parsed.path or '')


def _has_single_file_extension(name: str) -> bool:
    _, ext = os.path.splitext(str(name).split('?', 1)[0].split('#', 1)[0])
    return ext.lower() in _SINGLE_FILE_EXTENSIONS


def is_single_file_model_load(path):
    """
    Should we use ``from_single_file`` on this path?

    HTTP URLs count only when they name a weight file, including Hugging Face
    ``/blob/`` and ``/resolve/`` links to those files. Repository pages such as
    ``https://huggingface.co/org/repo`` are not single-file loads.

    :param path: The path
    :return: ``True`` or ``False``
    """
    if path.startswith('http://') or path.startswith('https://'):
        blob_link = HFBlobLink.parse(path)
        if blob_link is not None:
            return _has_single_file_extension(blob_link.weight_name)
        return _has_single_file_extension(_url_weight_name(path))

    if os.path.isfile(path):
        return True

    _, ext = os.path.splitext(path)

    if not ext:
        return False

    if ext in _SINGLE_FILE_EXTENSIONS:
        return True

    return False


def is_gguf_model(path) -> bool:
    """
    Return whether ``path`` is a GGUF checkpoint (file, URL, or blob link).
    """
    if not path:
        return False
    cleaned = str(path).split(';', 1)[0].split('?', 1)[0].strip().lower()
    return cleaned.endswith('.gguf')


def webcache_or_hf_blob_download(url: str,
                                 mime_acceptable_desc: str | None = None,
                                 mimetype_is_supported: typing.Callable[[str], bool] | None = None,
                                 unknown_mimetype_exception: type[Exception] = NonHFDownloadError,
                                 local_files_only: bool = False,
                                 force_download: bool = False,
                                 auth_token: str | None = None) -> str:
    """
    Download to ``dgenerate`` web cache or Hugging Face cache, depending on the model path.

    A Hugging Face model ``/blob/`` or ``/resolve/`` link is downloaded to the Hugging Face cache.
    Every other URL is downloaded to the ``dgenerate`` web cache.

    TQDM progress bar is used for any download that occurs, TQDM progress bars will differ
    somewhat in appearance depending on whether the file is downloaded to the web cache or Hugging Face cache.


    :param url: The url
    :param mime_acceptable_desc: A description of acceptable mimetypes for use in exceptions. (dgenerate webcache)
    :param mimetype_is_supported: A function that determines if a mimetype is supported for downloading. (dgenerate webcache)
    :param unknown_mimetype_exception: The exception type to raise when an unknown mimetype is encountered. (dgenerate webcache)
    :param local_files_only: If ``True``, do not attempt to download files, only check cache.
    :param force_download: Download a model file again even when it is already in the Hugging Face cache.
    :param auth_token: Hugging Face token for a gated blob link or resolve URL.
        When omitted, :py:func:`resolve_auth_token` supplies ``--auth-token``, ``HF_TOKEN``,
        or a saved login.

    :raise NonHFDownloadError: If the download mimetype is unsupported.

    :raise dgenerate.webcache.WebFileCacheOfflineModeException: If ``local_files_only`` is ``True`` and a
        download is required for a non Hugging Face blob link. This will occur if the file in question
        is not found in the dgenerate web cache. This can also occur if the :py:mod:`dgenerate.webcache`
        module is in global offline mode.

    :raise huggingface_hub.errors.HFValidationError: If the Hugging Face blob link is invalid.

    :raise huggingface_hub.errors.HfHubHTTPError: If the Hugging Face blob link is valid
        but the file could not be downloaded.

    :raise huggingface_hub.errors.LocalEntryNotFoundError: If the Hugging Face blob link is valid,
        ``local_files_only`` is ``True``, and the file is not found in the cache.

    :raise huggingface_hub.errors.OfflineModeIsEnabled: If global offline mode is enabled
        for ``huggingface_hub`` and the file is not found in the cache.

    :return: filepath
    """
    blob_link = HFBlobLink.parse(url)

    if blob_link is None:
        _, model_path = _webcache.create_web_cache_file(
            url,
            mime_acceptable_desc=mime_acceptable_desc,
            mimetype_is_supported=mimetype_is_supported,
            unknown_mimetype_exception=unknown_mimetype_exception,
            local_files_only=local_files_only,
            auth_token=auth_token
        )
    else:
        model_path = huggingface_hub.hf_hub_download(
            repo_id=blob_link.repo_id,
            revision=blob_link.revision,
            subfolder=blob_link.subfolder,
            filename=blob_link.weight_name,
            local_files_only=local_files_only,
            force_download=force_download,
            token=resolve_auth_token(auth_token)
        )
    return model_path


def download_non_hf_slug_model(model_path: str,
                               local_files_only: bool = False,
                               auth_token: str | None = None):
    """
    Check for a non hugging face slug or reference to a model that is possibly downloadable as a single file.

    If this is applicable, download it to the web cache and return its path.
    If the file already exists in the web cache simply return a path to it.

    Hugging Face blob links are also supported, in which case the file will be downloaded to the huggingface cache.

    If this is not applicable, return the path unchanged.

    TQDM progress bar is used for any download that occurs.

    :raise NonHFModelDownloadError: If the download mimetype is ``None`` or ``text/*``.

    :raise dgenerate.webcache.WebFileCacheOfflineModeException: If ``local_files_only`` is ``True`` and a
        download is required for a non Hugging Face blob link. This will occur if the file in question
        is not found in the dgenerate web cache. This can also occur if the :py:mod:`dgenerate.webcache`
        module is in global offline mode.

    :raise huggingface_hub.errors.HfHubHTTPError: If the Hugging Face blob link is valid
        but the file could not be downloaded.

    :raise huggingface_hub.errors.LocalEntryNotFoundError: If the Hugging Face blob link is valid,
        ``local_files_only`` is ``True``, and the file is not found in the cache.

    :raise huggingface_hub.errors.OfflineModeIsEnabled: If global offline mode is enabled
        for ``huggingface_hub`` and the file is not found in the cache.


    :param model_path: proposed model path
    :param local_files_only: If ``True``, do not attempt to download files, only check cache.
    :param auth_token: Hugging Face token for a gated file URL or blob link.
    :return: path to downloaded file or unchanged model path.
    """
    if _webcache.is_downloadable_url(model_path):
        return webcache_or_hf_blob_download(
            model_path,
            mime_acceptable_desc='not text',
            mimetype_is_supported=lambda m: m is not None and not m.startswith('text/'),
            unknown_mimetype_exception=NonHFModelDownloadError,
            local_files_only=local_files_only,
            auth_token=auth_token
        )

    return model_path


def materialize_named_weight(model: str,
                             weight_name: str | None = None,
                             revision: str | None = None,
                             subfolder: str | None = None,
                             local_files_only: bool = False,
                             auth_token: str | None = None) -> tuple[str, str | None]:
    """
    Return ``(path, component_subfolder)`` for a model URI.

    Without ``weight_name``, ``path`` is ``model`` after a non-Hugging-Face
    download, and ``component_subfolder`` is ``subfolder``.

    With ``weight_name``, ``path`` is that one file from a Hugging Face
    repository or a folder on disk, and ``component_subfolder`` is ``None``.
    ``subfolder`` located the file. It is not also a Diffusers component folder
    or a checkpoint key.

    :raise dgenerate.exceptions.ModelNotFoundError: The named file is not in a
        local folder, or ``weight_name`` was combined with a path that already
        names one file.
    """
    if not weight_name:
        return (
            download_non_hf_slug_model(
                model, local_files_only=local_files_only, auth_token=auth_token),
            subfolder)

    if is_single_file_model_load(model) or HFBlobLink.parse(model) is not None:
        raise dgenerate.exceptions.ModelNotFoundError(
            'weight-name selects a file in a repository or folder. '
            f'"{model}" already names one file.')

    _reject_escaped_weight_path(weight_name, subfolder)

    if os.path.isdir(model):
        path = os.path.abspath(os.path.join(model, subfolder or '', weight_name))
        if not _is_path_inside(model, path) or not os.path.isfile(path):
            where = f' subfolder "{subfolder}"' if subfolder else ''
            raise dgenerate.exceptions.ModelNotFoundError(
                f'Weight file "{weight_name}" was not found in "{model}"{where}.')
        return path, None

    downloaded = huggingface_hub.hf_hub_download(
        repo_id=model,
        filename=weight_name,
        revision=revision,
        subfolder=subfolder or None,
        local_files_only=local_files_only,
        token=resolve_auth_token(auth_token))
    return downloaded, None


def _path_parts(value: str) -> list[str]:
    normalized = str(value).replace('\\', '/')
    return [part for part in normalized.split('/') if part not in ('', '.')]


def _reject_escaped_weight_path(weight_name: str, subfolder: str | None) -> None:
    """Keep ``weight_name`` and ``subfolder`` inside the model folder."""
    for label, value in (('weight-name', weight_name), ('subfolder', subfolder)):
        if not value:
            continue
        if os.path.isabs(value) or (len(value) >= 2 and value[1] == ':'):
            raise dgenerate.exceptions.ModelNotFoundError(
                f'{label} "{value}" must stay inside the model folder.')
        if any(part == '..' for part in _path_parts(value)):
            raise dgenerate.exceptions.ModelNotFoundError(
                f'{label} "{value}" must stay inside the model folder.')


def _is_path_inside(root: str, path: str) -> bool:
    root_abs = os.path.abspath(root)
    path_abs = os.path.abspath(path)
    try:
        return os.path.commonpath([root_abs, path_abs]) == root_abs
    except ValueError:
        return False


def download_non_hf_slug_config(path: str,
                                local_files_only: bool = False,
                                auth_token: str | None = None):
    """
    Check for a non hugging face slug or reference to a config
    file that is possibly downloadable as a single file.

    If this is applicable, download it to the web cache and return its path.
    If the file already exists in the web cache simply return a path to it.

    Hugging Face blob links are also supported, in which case the file will
    be downloaded to the huggingface cache.

    If this is not applicable, return the path unchanged.

    TQDM progress bar is used for any download that occurs.

    :raise NonHFConfigDownloadError: If the download mimetype is not ``text/*`` or ``application/*``.

    :raise dgenerate.webcache.WebFileCacheOfflineModeException: If ``local_files_only`` is ``True`` and a
        download is required for a non Hugging Face blob link. This will occur if the file in question
        is not found in the dgenerate web cache. This can also occur if the :py:mod:`dgenerate.webcache`
        module is in global offline mode.

    :raise huggingface_hub.errors.HFValidationError: If the Hugging Face blob link is invalid.

    :raise huggingface_hub.errors.HfHubHTTPError: If the Hugging Face blob link is valid
        but the file could not be downloaded.

    :raise huggingface_hub.errors.LocalEntryNotFoundError: If the Hugging Face blob link is valid,
        ``local_files_only`` is ``True``, and the file is not found in the cache.

    :raise huggingface_hub.errors.OfflineModeIsEnabled: If global offline mode is enabled
        for ``huggingface_hub`` and the file is not found in the cache.

    :param path: proposed model path
    :param local_files_only: If ``True``, do not attempt to download files, only check cache.
    :param auth_token: Hugging Face token for a gated file URL or blob link.
    :return: path to downloaded file or unchanged model path.

    """
    if _webcache.is_downloadable_url(path):
        return webcache_or_hf_blob_download(
            path,
            mime_acceptable_desc='text / yaml / json',
            mimetype_is_supported=lambda m: m.startswith('text/') or m.startswith('application/'),
            unknown_mimetype_exception=NonHFConfigDownloadError,
            local_files_only=local_files_only,
            auth_token=auth_token
        )

    return path


@contextlib.contextmanager
def with_hf_errors_as_model_not_found(catch_all: typing.Callable[[Exception], None] = None):
    """
    Context manager that catches Hugging Face hub errors
    associated with missing models or invalid model name specification
    and raises a :py:class:`dgenerate.exceptions.ModelNotFoundError` exception.

    :param catch_all: Optional callable to catch and handle all other exceptions.

    :raise dgenerate.exceptions.ModelNotFoundError: If a Hugging Face hub error occurs
    """

    if catch_all is None:
        try:
            yield
        except (huggingface_hub.errors.HFValidationError,
                huggingface_hub.errors.HfHubHTTPError,
                huggingface_hub.errors.LocalEntryNotFoundError,
                huggingface_hub.errors.OfflineModeIsEnabled) as e:
            raise dgenerate.exceptions.ModelNotFoundError(e) from e
    else:
        try:
            yield
        except (huggingface_hub.errors.HFValidationError,
                huggingface_hub.errors.HfHubHTTPError,
                huggingface_hub.errors.LocalEntryNotFoundError,
                huggingface_hub.errors.OfflineModeIsEnabled) as e:
            raise dgenerate.exceptions.ModelNotFoundError(e) from e
        except Exception as e:
            catch_all(e)


@contextlib.contextmanager
def with_hf_errors_as_config_not_found(catch_all: typing.Callable[[Exception], None] = None):
    """
    Context manager that catches Hugging Face hub errors
    associated with missing models or invalid model name specification
    and raises a :py:class:`dgenerate.exceptions.ConfigNotFoundError` exception.

    :param catch_all: Optional callable to catch and handle all other exceptions.

    :raise dgenerate.exceptions.ConfigNotFoundError: If a Hugging Face hub error occurs
    """

    if catch_all is None:
        try:
            yield
        except (huggingface_hub.errors.HFValidationError,
                huggingface_hub.errors.HfHubHTTPError,
                huggingface_hub.errors.LocalEntryNotFoundError,
                huggingface_hub.errors.OfflineModeIsEnabled) as e:
            raise dgenerate.exceptions.ConfigNotFoundError(e) from e
    else:
        try:
            yield
        except (huggingface_hub.errors.HFValidationError,
                huggingface_hub.errors.HfHubHTTPError,
                huggingface_hub.errors.LocalEntryNotFoundError,
                huggingface_hub.errors.OfflineModeIsEnabled) as e:
            raise dgenerate.exceptions.ConfigNotFoundError(e) from e
        except Exception as e:
            catch_all(e)


def is_offline_mode() -> bool:
    """
    Check if the global offline mode for ``huggingface_hub`` is enabled.

    :return: ``True`` if offline mode is enabled, ``False`` otherwise.
    """
    return huggingface_hub.constants.HF_HUB_OFFLINE


def enable_offline_mode():
    """
    Enable global offline mode for ``huggingface_hub``.

    This will prevent any network requests from being made, and will only use files
    that are already in the hub cache.
    """
    huggingface_hub.constants.HF_HUB_OFFLINE = True


def disable_offline_mode():
    """
    Disable global offline mode for ``huggingface_hub``.

    This will allow network requests to the hub to be made again.
    """
    huggingface_hub.constants.HF_HUB_OFFLINE = False


@contextlib.contextmanager
def offline_mode_context(enabled=True):
    """
    Context manager to temporarily enable or disable global offline mode for ``huggingface_hub``.

    :param enabled: If ``True``, enables offline mode. If ``False``, disables it.
    """
    original_mode = huggingface_hub.constants.HF_HUB_OFFLINE
    huggingface_hub.constants.HF_HUB_OFFLINE = enabled
    try:
        yield
    finally:
        huggingface_hub.constants.HF_HUB_OFFLINE = original_mode



__all__ = _types.module_all()
