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
import os
import typing
import urllib.parse

import dgenerate.messages as _messages
import dgenerate.textprocessing as _textprocessing


# Official ADetailer detector filenames from Bingsu/adetailer.
_ADETAILER_OFFICIAL_ASSETS = {
    'face_yolov8n.pt',
    'face_yolov8s.pt',
    'face_yolov8m.pt',
    'face_yolov9c.pt',
    'hand_yolov8n.pt',
    'hand_yolov8s.pt',
    'hand_yolov9c.pt',
    'person_yolov8n-seg.pt',
    'person_yolov8s-seg.pt',
    'person_yolov8m-seg.pt',
    'deepfashion2_yolov8s-seg.pt',
}

# Hugging Face repos whose detector weights dgenerate downloads by name.
_OFFICIAL_HF_REPOS = {
    'bingsu/adetailer',
}


def _official_yolo_asset_names() -> set[str]:
    names = set(_ADETAILER_OFFICIAL_ASSETS)
    try:
        from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES
        names.update(GITHUB_ASSETS_NAMES)
    except Exception:
        pass
    return names


def _normalized_spec(value: str) -> str:
    return str(value).split('?')[0].replace('\\', '/').strip()


def _is_url_spec(value: str) -> bool:
    text = str(value).strip()
    lowered = text.lower()
    return '://' in text or lowered.startswith('http:') or lowered.startswith('https:')


def _is_bare_asset_name(value: str) -> bool:
    """True for an official filename with no directory, drive, or URL."""
    text = str(value).strip()
    if not text or _is_url_spec(text):
        return False
    normalized = _normalized_spec(text)
    if '/' in normalized or os.path.isabs(text):
        return False
    return normalized not in {'.', '..'}


def _is_official_hf_repo_spec(value: str) -> bool:
    normalized = _normalized_spec(value).strip('/').lower()
    if normalized in _OFFICIAL_HF_REPOS:
        return True
    return normalized.startswith('ultralytics/') and normalized.count('/') == 1


def _official_download_url(value: str, names: set[str]) -> bool:
    """True for a Hugging Face or GitHub URL that points at an official asset."""
    if not _is_url_spec(value):
        return False
    parsed = urllib.parse.urlparse(str(value).strip())
    host = parsed.netloc.lower()
    path = urllib.parse.unquote(parsed.path)
    filename = os.path.basename(path.split('?')[0])
    if filename not in names:
        return False
    parts = [part for part in path.split('/') if part]
    if host in {'huggingface.co', 'www.huggingface.co', 'hf.co'}:
        if len(parts) >= 2:
            repo = f'{parts[0]}/{parts[1]}'.lower()
            return repo in _OFFICIAL_HF_REPOS or parts[0].lower() == 'ultralytics'
        return False
    if host in {'github.com', 'www.github.com'}:
        return len(parts) >= 1 and parts[0].lower() == 'ultralytics'
    return False


def _hf_hub_cache_root() -> str | None:
    try:
        import huggingface_hub.constants as _hf_constants
        return _hf_constants.HF_HUB_CACHE
    except Exception:
        return None


def _ultralytics_weights_root() -> str | None:
    try:
        from ultralytics.utils import SETTINGS
        weights_dir = SETTINGS.get('weights_dir') if hasattr(SETTINGS, 'get') else None
        if weights_dir:
            return str(weights_dir)
    except Exception:
        pass
    return None


def _path_is_under(path: str, root: str) -> bool:
    try:
        resolved = os.path.realpath(path)
        resolved_root = os.path.realpath(root)
        return os.path.commonpath([resolved, resolved_root]) == resolved_root
    except (OSError, ValueError):
        return False


def _hf_cache_repo_id(path: str) -> str | None:
    """Return ``org/name`` when ``path`` sits in a Hugging Face hub snapshot."""
    root = _hf_hub_cache_root()
    if not root or not _path_is_under(path, root):
        return None
    try:
        relative = os.path.relpath(os.path.realpath(path), os.path.realpath(root))
    except (OSError, ValueError):
        return None
    first = relative.replace('\\', '/').split('/', 1)[0]
    if not first.startswith('models--'):
        return None
    repo = first[len('models--'):].replace('--', '/')
    return repo or None


def _is_official_hf_repo_id(repo_id: str | None) -> bool:
    if not repo_id:
        return False
    normalized = repo_id.replace('\\', '/').strip('/').lower()
    if normalized in _OFFICIAL_HF_REPOS:
        return True
    return normalized.startswith('ultralytics/') and normalized.count('/') == 1


def _cached_official_filename(path: str, names: set[str]) -> bool:
    return os.path.basename(_normalized_spec(path)) in names


def _path_in_official_download_cache(path: str, names: set[str]) -> bool:
    """True when ``path`` is an official asset in a known download cache.

    The dgenerate web cache is excluded: arbitrary URLs land there, including
    files whose stored name happens to match an official asset.
    """
    if not path or _is_url_spec(path):
        return False
    if not _cached_official_filename(path, names):
        return False

    repo_id = _hf_cache_repo_id(path)
    if _is_official_hf_repo_id(repo_id):
        return True

    weights_root = _ultralytics_weights_root()
    if weights_root and _path_is_under(path, weights_root):
        return True
    return False


def _spec_is_arbitrary_user_source(model_spec: str, names: set[str]) -> bool:
    """True for a user path or URL that must never unlock unsafe unpickling."""
    if _is_url_spec(model_spec):
        return not _official_download_url(model_spec, names)
    if _is_bare_asset_name(model_spec):
        return model_spec.strip() not in names
    if _is_official_hf_repo_spec(model_spec):
        return False
    if _path_in_official_download_cache(model_spec, names):
        return False
    # Any remaining directory, drive, or relative path is a user location.
    return True


def is_official_yolo_asset(model_spec: str | None, model_path: str | None = None) -> bool:
    """True when the model is a known official Ultralytics or ADetailer asset.

    Official means an exact asset filename with no directory or URL, an
    official Hugging Face repo slug, or a file that lives in a known download
    cache for those assets. A matching basename on an arbitrary path or URL
    is not official.
    """
    names = _official_yolo_asset_names()

    if model_spec:
        spec = str(model_spec)
        if _spec_is_arbitrary_user_source(spec, names):
            return False
        if _is_bare_asset_name(spec) and spec.strip() in names:
            return True
        if _is_official_hf_repo_spec(spec) or _official_download_url(spec, names):
            if model_path:
                return _path_in_official_download_cache(str(model_path), names) or (
                    _is_bare_asset_name(str(model_path)) and str(model_path).strip() in names
                )
            return True

    for candidate in (model_path, model_spec):
        if not candidate:
            continue
        text = str(candidate)
        if _is_url_spec(text):
            continue
        if _path_in_official_download_cache(text, names):
            return True
        if _is_bare_asset_name(text) and text.strip() in names:
            return True
    return False


def load_ultralytics_model(factory, model_path: str, model_spec: str | None = None):
    """
    Load an Ultralytics YOLO/SAM checkpoint with safe unpickling enabled.

    Untrusted pickles are not executed. If a known official asset fails safe
    load, retry without the restriction. Arbitrary user paths and URLs never
    fall back.
    """
    import ultralytics.nn.tasks as _ultra_tasks

    previous = _ultra_tasks.SAFE_LOAD
    _ultra_tasks.SAFE_LOAD = True
    try:
        try:
            return factory(model_path)
        except Exception as error:
            if not is_official_yolo_asset(model_spec, model_path):
                raise
            _messages.debug_log(
                f'Ultralytics safe load failed for official asset '
                f'"{model_spec or model_path}": {error}. Retrying without safe load.')
            _ultra_tasks.SAFE_LOAD = False
            return factory(model_path)
    finally:
        _ultra_tasks.SAFE_LOAD = previous


def yolo_filters_parse(
        class_filter: int | str | list | tuple | set | None,
        index_filter: int | list | tuple | set | None,
        argument_error: typing.Callable
) -> tuple[set, set]:
    """
    Parse YOLO class and index filter arguments and return sets of values

    :param class_filter: class filter
    :param index_filter: index filter
    :param argument_error: raise on argument error
    :return: tuple of sets of class and index filter values
    """
    def filter_t(i):
        if _textprocessing.is_quoted(i):
            return _textprocessing.unquote(i)
        if isinstance(i, str):
            try:
                val = int(i)
            except ValueError:
                return i  # It's a non-numeric string

            if val < 0:
                raise argument_error('class-filter ID values must be greater than or equal to 0.')
            return val
        return i

    # Parse class filter
    class_filter_out = None
    if class_filter is not None:
        if not isinstance(class_filter, (list, tuple, set)):
            if isinstance(class_filter, str) and ',' in class_filter:
                try:
                    class_filter = _textprocessing.tokenized_split(class_filter, separator=',')
                    class_filter = [filter_t(i) for i in class_filter]
                except Exception as e:
                    raise argument_error(f'Argument "class-filter": {e}')
            else:
                # A lone quoted number is a class name. The URI parser turns
                # class-filter="0" into the string '0' and class-filter=0 into
                # the integer 0, so a lone string stays a name.
                if isinstance(class_filter, str) and _textprocessing.is_quoted(class_filter):
                    class_filter = [_textprocessing.unquote(class_filter)]
                else:
                    class_filter = [class_filter]

        class_filter_out = set()
        for item in class_filter:
            # Check for negative integers in direct input
            if isinstance(item, int) and item < 0:
                raise argument_error('class-filter ID values must be greater than or equal to 0.')
            class_filter_out.add(item)

    # Parse index filter
    index_filter_out = None
    if index_filter is not None:
        if isinstance(index_filter, int):
            if index_filter < 0:
                raise argument_error('index-filter values must be greater than or equal to 0.')
            index_filter = [index_filter]

        index_filter_out = set()
        try:
            for i in index_filter:
                val = int(i)
                if val < 0:
                    raise argument_error('index-filter values must be greater than or equal to 0.')
                index_filter_out.add(val)
        except ValueError:
            raise argument_error('index-filter values must be integers.')
        except TypeError:
            raise argument_error('index-filter values must be iterable.')

    return class_filter_out, index_filter_out
