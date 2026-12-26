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
import email.parser
import importlib.metadata
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import types
import typing
import urllib.parse
import zipfile

import requests
import spacy
import tqdm

import dgenerate.exceptions as _d_exceptions
import dgenerate.filecache as _filecache
import dgenerate.filelock as _filelock
import dgenerate.types as _types

__doc__ = """
Tools for downloading spaCy models to arbitrary locations without pip.
"""


class SpacyModelNotFoundError(_d_exceptions.ModelNotFoundError):
    """
    Raised when a spacy model cannot be loaded, due to being unable to
    locate it either online or in the cache.
    """
    pass


def _discard_unvalidated_partial(path: str) -> None:
    """Drop a leftover download that cannot be resumed with a validator."""
    for candidate in (path, path + '.meta'):
        try:
            os.remove(candidate)
        except OSError:
            pass


def _download_whl_file(model_name, url, output_path):
    def progress_bar(*args, **kwargs):
        kwargs.setdefault('desc', f'Downloading spaCy model "{model_name}"...')
        return tqdm.tqdm(*args, **kwargs)

    # These files are not stored with ETag or Last-Modified, so a leftover
    # partial must not be continued against a newer remote object.
    _discard_unvalidated_partial(output_path)
    _filecache.download_url_to_file(url, output_path, tqdm_pbar=progress_bar)


def get_spacy_cache_directory() -> str:
    """
    Get the default spacy model cache directory.

    Or the value of the environmental variable ``DGENERATE_CACHE`` joined with ``spacy``.

    :return: string (directory path)
    """
    user_cache_path = os.environ.get('DGENERATE_CACHE')

    if user_cache_path is not None:
        path = os.path.join(os.path.expanduser(user_cache_path), 'spacy')
    else:
        path = os.path.expanduser(os.path.join('~', '.cache', 'dgenerate', 'spacy'))

    pathlib.Path(path).mkdir(parents=True, exist_ok=True)

    return path


def _get_version(model: str, comp: dict) -> str:
    import spacy.about as _about
    if model not in comp:
        raise SpacyModelNotFoundError(
            f"No compatible package found for '{model}' (spaCy v{_about.__version__})",
        )
    return comp[model][0]


def _clear_cache_directory():
    cache_directory = get_spacy_cache_directory()
    lock_file = os.path.abspath(os.path.join(cache_directory, '.lock'))

    for item in os.listdir(cache_directory):
        item_path = os.path.join(cache_directory, item)
        if os.path.isdir(item_path):
            shutil.rmtree(item_path)
        elif os.path.abspath(item_path) != lock_file:
            os.remove(item_path)


def _get_compatibility(local_files_only: bool, attempt: int = 0) -> dict:
    import spacy.about as _about
    import spacy.util as _util

    version = _util.get_minor_version(_about.__version__)

    cache_directory = get_spacy_cache_directory()

    compatibility_file = os.path.join(cache_directory, 'compatibility.json')

    def _read_cached_table():
        with open(compatibility_file, 'r', encoding='utf-8') as file:
            table = json.load(file)
        if not isinstance(table, dict):
            raise json.JSONDecodeError('compatibility table is not an object', '', 0)
        return table

    cached = None
    if os.path.exists(compatibility_file):
        try:
            cached = _read_cached_table()
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            cached = None
            if local_files_only or _offline_mode:
                raise SpacyModelNotFoundError(
                    f'Could not read spaCy compatibility index "{compatibility_file}".')
            try:
                os.remove(compatibility_file)
            except OSError:
                pass

    if cached is None:
        if local_files_only or _offline_mode:
            raise SpacyModelNotFoundError(
                f'Could not download spaCy "{_about.__compatibility__}" '
                f'due to offline mode being active.'
            )

        partial = compatibility_file + '.partial'
        _discard_unvalidated_partial(partial)
        try:
            _filecache.download_url_to_file(
                _about.__compatibility__, partial, tqdm_pbar=None)
            with open(partial, 'r', encoding='utf-8') as file:
                comp_table = json.load(file)['spacy']
            with open(compatibility_file, 'w', encoding='utf-8') as file:
                json.dump(comp_table, file)
            os.remove(partial)
        except (json.JSONDecodeError, KeyError) as e:
            try:
                os.remove(partial)
            except OSError:
                pass
            raise SpacyModelNotFoundError(
                f'Could not download spaCy "{_about.__compatibility__}", reason: {e}') from e
        except requests.RequestException as e:
            raise SpacyModelNotFoundError(
                f'Could not download spaCy "{_about.__compatibility__}", reason: {e}') from e

        cached = comp_table

    if attempt == 0:
        if version not in cached:
            _clear_cache_directory()
            # wipe out the cache and download a newer version
            # of the compatibility index
            return _get_compatibility(local_files_only, attempt=1)
        return cached[version]
    if version not in cached:
        raise SpacyModelNotFoundError(
            f'Current version of spaCy ({version}) '
            f'not found in "{compatibility_file}"')
    return cached[version]


def _dependency_installed(package_name: str) -> bool:
    try:
        importlib.metadata.metadata(package_name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def _safe_extract_zip(archive: zipfile.ZipFile, install_dir: str) -> None:
    """Extract ``archive`` into ``install_dir``, rejecting zip-slip paths."""
    destination = os.path.abspath(install_dir)
    for info in archive.infolist():
        member = info.filename.replace('\\', '/')
        if member.startswith('/') or re.match(r'^[A-Za-z]:', member):
            raise SpacyModelNotFoundError(
                f'Cannot extract "{info.filename}" outside the spaCy cache.')
        target = os.path.abspath(os.path.join(destination, member))
        try:
            inside = os.path.commonpath([destination, target]) == destination
        except ValueError:
            inside = False
        if not inside:
            raise SpacyModelNotFoundError(
                f'Cannot extract "{info.filename}" outside the spaCy cache.')
    archive.extractall(install_dir)


def _model_installed(model_site_package: str, filename: str) -> bool:
    if not os.path.isdir(model_site_package):
        return False
    for _root, _dirs, files in os.walk(model_site_package):
        if 'config.cfg' in files:
            return True
    return False


def _install_whl(model_name, filepath, install_dir):
    with zipfile.ZipFile(filepath, 'r') as whl:

        metadata_files = [f for f in whl.namelist() if f.endswith('METADATA') or f.endswith('PKG-INFO')]
        if not metadata_files:
            return []

        with whl.open(metadata_files[0]) as metadata_file:
            metadata_content = metadata_file.read().decode('utf-8')
            metadata = email.parser.Parser().parsestr(metadata_content)
            dependencies = metadata.get_all('Requires-Dist') or []

            package_names = set()

            for dep in dependencies:
                if 'extra ==' in dep:
                    continue
                package_name = re.split(r"[><=!~;\s]", dep, 1)[0].strip()
                package_names.add(package_name)

        missing_dependencies = [i for i in package_names if i and not _dependency_installed(i)]

        if missing_dependencies:
            raise SpacyModelNotFoundError(
                f'Cannot install spaCy model "{model_name}" due to '
                f'dependencies not being met: {",".join(missing_dependencies)}')

        _safe_extract_zip(whl, install_dir)


_offline_mode = False


def is_offline_mode() -> bool:
    """
    Check if the global offline mode for the spacy cache is enabled.

    :return: ``True`` if offline mode is enabled, ``False`` otherwise.
    """
    global _offline_mode
    return _offline_mode


def enable_offline_mode():
    """
    Enable global offline mode for the spacy cache.

    This will prevent any network requests from being made, and will only use files
    that are already in the spacy cache.
    """
    global _offline_mode
    _offline_mode = True


def disable_offline_mode():
    """
    Disable global offline mode for the spacy cache.

    This will allow network requests to be made again.
    """
    global _offline_mode
    _offline_mode = False


@contextlib.contextmanager
def offline_mode_context(enabled=True):
    """
    Context manager to temporarily enable or disable global offline mode for the spacy cache.

    :param enabled: If ``True``, enables offline mode. If ``False``, disables it.
    """
    global _offline_mode
    original_mode = _offline_mode
    _offline_mode = enabled
    try:
        yield
    finally:
        _offline_mode = original_mode


def load_spacy_model(
        name: str,
        *,
        vocab: spacy.Vocab | bool = True,
        disable: str | typing.Iterable[str] = spacy.util._DEFAULT_EMPTY_PIPES,
        enable: str | typing.Iterable[str] = spacy.util._DEFAULT_EMPTY_PIPES,
        exclude: str | typing.Iterable[str] = spacy.util._DEFAULT_EMPTY_PIPES,
        config: dict[str, typing.Any] | spacy.Config = spacy.util.SimpleFrozenDict(),
        local_files_only: bool = False
) -> spacy.Language:
    """
    Load a spaCy model, possibly downloading it if needed.

    :param name: Name of the spaCy model.
    :param vocab: A Vocab object. If True, a vocab is created.
    :param disable: Name(s) of pipeline component(s) to disable. Disabled pipes will be loaded but
        won't be run unless explicitly enabled using ``nlp.enable_pipe``.
    :param enable: Name(s) of pipeline component(s) to enable. All other pipes will be disabled but
        can be enabled later using ``nlp.enable_pipe``.
    :param exclude: Name(s) of pipeline component(s) to exclude. Excluded components won't be loaded.
    :param config: Config overrides as a nested dict or a dict keyed by section values in dot notation.
    :param local_files_only: Avoid connecting to the internet? look in the cache only.
    :return: The loaded nlp object. :py:class:`spacy.Language`
    """
    global _offline_mode
    import spacy.cli.download as _download_module
    import spacy.about as _about

    spacy_cache_dir = get_spacy_cache_directory()

    if not isinstance(_download_module, types.ModuleType):
        _download_module = sys.modules[_download_module.__module__]

    with _filelock.temp_file_lock(os.path.join(spacy_cache_dir, '.lock')):

        filename = _download_module.get_model_filename(
            name, _get_version(name, _get_compatibility(local_files_only)))

        model_site_package = os.path.join(spacy_cache_dir, name)

        if not _model_installed(model_site_package, filename):

            if local_files_only or _offline_mode:
                raise SpacyModelNotFoundError(
                    f'Cannot find spaCy model "{name}" in the spaCy model cache, '
                    f'offline mode is active and it may need to be downloaded.')

            base_url = _about.__download_url__

            if not base_url.endswith("/"):
                base_url = _about.__download_url__ + "/"

            download_url = urllib.parse.urljoin(base_url, filename)

            whl_download_to = os.path.join(spacy_cache_dir, os.path.basename(filename))

            try:
                _download_whl_file(name, download_url, whl_download_to)
            except requests.RequestException as e:
                raise SpacyModelNotFoundError(
                    f'Unable to download spaCy model "{name}", reason: {e}')

            extract_dir = tempfile.mkdtemp(prefix=name + '.', dir=spacy_cache_dir)
            try:
                _install_whl(name, whl_download_to, extract_dir)
                extracted = os.path.join(extract_dir, name)
                if not os.path.isdir(extracted):
                    raise SpacyModelNotFoundError(
                        f'Unable to extract spaCy model whl file "{whl_download_to}", '
                        f'reason: the archive did not contain "{name}".')
                if os.path.isdir(model_site_package):
                    shutil.rmtree(model_site_package)
                os.replace(extracted, model_site_package)
                for item in os.listdir(extract_dir):
                    source = os.path.join(extract_dir, item)
                    target = os.path.join(spacy_cache_dir, item)
                    if os.path.exists(target):
                        if os.path.isdir(target):
                            shutil.rmtree(target)
                        else:
                            os.remove(target)
                    os.replace(source, target)
            except Exception as e:
                raise SpacyModelNotFoundError(
                    f'Unable to extract spaCy model whl file "{whl_download_to}", reason: {e}'
                )
            finally:
                shutil.rmtree(extract_dir, ignore_errors=True)

            os.unlink(whl_download_to)

        model_path = os.path.join(os.path.abspath(model_site_package), os.path.dirname(filename))

        return spacy.load(
            model_path,
            vocab=vocab,
            disable=disable,
            enable=enable,
            exclude=exclude,
            config=config
        )


__all__ = _types.module_all()
