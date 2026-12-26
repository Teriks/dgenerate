# Copyright (c) 2023, Teriks
# BSD 3-Clause License

import os
import sys

import diffusers.loaders.single_file as _df_single_file
import dgenerate.vendoredhubconfigs as _vendored
import huggingface_hub
from huggingface_hub import snapshot_download as _hf_snapshot_download

_HUB_CONFIGS_DIR = _vendored.HUB_CONFIGS_DIR

# Diffusers single-file loading still maps SD2 checkpoints to these Stability
# slugs, which no longer host public weights. Prefer vendored configs under the
# old names, and remap network fetches to the community mirrors.
_MOVED_REPOSITORIES = {
    'stabilityai/stable-diffusion-2-1': 'sd2-community/stable-diffusion-2-1',
    'stabilityai/stable-diffusion-2-inpainting': 'sd2-community/stable-diffusion-2-inpainting',
}

_original_hf_hub_download = huggingface_hub.hf_hub_download
_original_snapshot_download = _hf_snapshot_download
_original_cached_file = None
_original_cached_files = None
try:
    import transformers.utils.hub as _transformers_hub_for_originals
    _original_cached_file = getattr(_transformers_hub_for_originals, 'cached_file', None)
    _original_cached_files = getattr(_transformers_hub_for_originals, 'cached_files', None)
except Exception:
    _transformers_hub_for_originals = None

_CONFIG_LIKE_FILES = {
    'model_index.json',
    'config.json',
    'scheduler_config.json',
    'tokenizer_config.json',
    'special_tokens_map.json',
    'vocab.json',
    'tokenizer.json',
    'merges.txt',
    'preprocessor_config.json',
    'text_config.json',
    'processor_config.json',
    'spiece.model',
    'added_tokens.json',
} | set(_vendored.TOKENIZER_PAYLOAD_NAMES)


def _resolve_repo_id(repo_id: str) -> str:
    return _MOVED_REPOSITORIES.get(repo_id, repo_id)


def _has_vendored_configs(repo_id: str) -> bool:
    """Check if we have vendored configs for this repo_id."""
    if not _HUB_CONFIGS_DIR.exists():
        return False
    try:
        return _vendored.has_vendored_configs(repo_id)
    except Exception:
        return False


def _get_vendored_config_path(repo_id: str) -> str:
    """
    Return a complete vendored repo tree for ``repo_id``.

    Tokenizer payloads are stored once under ``hub_configs/blobs`` and
    materialized into the user cache.
    """
    return _vendored.materialize_vendored_repo(repo_id)


def _is_config_like_file(filename: str) -> bool:
    """Check if a filename looks like a config file we might have vendored."""
    name = os.path.basename(str(filename).replace('\\', '/'))
    return name in _CONFIG_LIKE_FILES


def _try_vendored_config_file(repo_id: str, filename: str, subfolder: str | None = None) -> str | None:
    if not (_has_vendored_configs(repo_id) and _is_config_like_file(filename)):
        return None

    # Missing tokenizer blobs must surface. Returning None would hide a broken
    # install behind a later Hub miss.
    return _vendored.resolve_vendored_file(repo_id, filename, subfolder=subfolder)


def _allow_patterns_are_config_only(allow_patterns) -> bool:
    """Return True when ``allow_patterns`` can only match config or tokenizer files."""
    if not allow_patterns:
        return False
    if isinstance(allow_patterns, str):
        patterns = [allow_patterns]
    else:
        patterns = list(allow_patterns)
    if not patterns:
        return False
    return all(
        any(ext in str(pattern) for ext in ('.json', '.txt', '.model'))
        for pattern in patterns)


def _snapshot_download_for_single_file(repo_id: str, *args, **kwargs) -> str:
    """
    Serve vendored configs for config-only ``snapshot_download`` requests.

    Full or weight snapshots always go to the original Hub download so a
    cached weight tree is used. Offline weight misses raise the Hub error.
    ``HF_HUB_DISABLE_TELEMETRY`` is not treated as offline.
    """
    if (_allow_patterns_are_config_only(kwargs.get('allow_patterns'))
            and _has_vendored_configs(repo_id)):
        try:
            return _get_vendored_config_path(repo_id)
        except Exception:
            # Fall through so an incomplete vendored tree can still use the Hub.
            pass

    if _original_snapshot_download is None:
        raise RuntimeError("huggingface_hub.snapshot_download unavailable")
    return _original_snapshot_download(_resolve_repo_id(repo_id), *args, **kwargs)


def _patched_hf_hub_download(repo_id: str, filename: str, *args, **kwargs) -> str:
    """
    Patched hf_hub_download that uses vendored single-file configs when available.

    A local ``.safetensors`` checkpoint can be configured entirely from these
    files, including ``model_index.json``, with no Hub request. Diffusers still
    points SD2 single-file loads at deleted Stability repos. Serve vendored
    configs for those and other slugs online or offline, and remap network
    fetches to community mirrors when a file is not vendored.
    """
    vendored = _try_vendored_config_file(
        repo_id, filename, subfolder=kwargs.get('subfolder') or None)
    if vendored is not None:
        return vendored

    return _original_hf_hub_download(
        _resolve_repo_id(repo_id), filename, *args, **kwargs)


def _split_cached_filename(filename: str, subfolder: str | None) -> tuple[str, str | None]:
    name = str(filename).replace('\\', '/')
    folder = (subfolder or '').replace('\\', '/').strip('/') or None
    if folder:
        prefix = folder + '/'
        if name.startswith(prefix):
            name = name[len(prefix):]
        return name, folder
    if '/' in name:
        folder, name = name.rsplit('/', 1)
        return name, folder or None
    return name, None


def _try_vendored_cached_file(path_or_repo_id, filename, subfolder=None) -> str | None:
    if path_or_repo_id is None or filename is None:
        return None
    repo_id = str(path_or_repo_id)
    if os.path.isdir(repo_id) or os.path.isfile(repo_id):
        return None
    name, folder = _split_cached_filename(filename, subfolder)
    return _try_vendored_config_file(repo_id, name, subfolder=folder)


def _call_original_cached_files(path_or_repo_id, filenames, *args, **kwargs):
    """
    Look up Hub files with the original Transformers helpers.

    Transformers 5 implements ``cached_file`` by calling the module-level
    ``cached_files``. After this patch rebinds that name, the original
    ``cached_file`` would recurse into the patched pair. Always use the
    captured originals.
    """
    if _original_cached_files is not None:
        return _original_cached_files(path_or_repo_id, filenames, *args, **kwargs)
    if _original_cached_file is None:
        raise RuntimeError('transformers.utils.hub.cached_files unavailable')
    resolved = [
        _original_cached_file(path_or_repo_id, filename, *args, **kwargs)
        for filename in filenames
    ]
    present = [path for path in resolved if path is not None]
    return present or None


def _call_original_cached_file(path_or_repo_id, filename, *args, **kwargs):
    files = _call_original_cached_files(
        path_or_repo_id, [filename], *args, **kwargs)
    if not files:
        return None
    return files[0]


def _patched_cached_file(path_or_repo_id, filename, *args, **kwargs):
    """
    Transformers ``cached_file`` ignores the ``hf_hub_download`` return path and
    then looks in the Hugging Face cache. Serve vendored tokenizer files here
    so ``from_pretrained(repo_id)`` can load them offline.
    """
    vendored = _try_vendored_cached_file(
        path_or_repo_id, filename, kwargs.get('subfolder'))
    if vendored is not None:
        return vendored
    return _call_original_cached_file(path_or_repo_id, filename, *args, **kwargs)


def _patched_cached_files(path_or_repo_id, filenames, *args, **kwargs):
    repo_id = str(path_or_repo_id)
    if (os.path.isdir(repo_id) or os.path.isfile(repo_id)
            or not _has_vendored_configs(repo_id)):
        return _call_original_cached_files(
            path_or_repo_id, filenames, *args, **kwargs)

    subfolder = kwargs.get('subfolder') or ''
    raise_missing = kwargs.get('_raise_exceptions_for_missing_entries', True)
    resolved = []
    missing = []
    hub_needed = False
    for filename in filenames:
        vendored = _try_vendored_cached_file(repo_id, filename, subfolder)
        resolved.append(vendored)
        if vendored is None:
            hub_needed = True

    if not hub_needed:
        return resolved

    if all(path is None for path in resolved):
        return _call_original_cached_files(
            path_or_repo_id, filenames, *args, **kwargs)

    for index, filename in enumerate(filenames):
        if resolved[index] is not None:
            continue
        try:
            resolved[index] = _call_original_cached_file(
                path_or_repo_id, filename, *args, **kwargs)
        except Exception:
            if raise_missing:
                raise
            resolved[index] = None
        if resolved[index] is None:
            missing.append(filename)

    present = [path for path in resolved if path is not None]
    if not present:
        return None
    if missing and raise_missing:
        raise OSError(
            f'{repo_id} does not appear to have files named {tuple(missing)}')
    return present


def _rebind_imported_hub_function(attribute: str, original, patched) -> None:
    """
    Point already-imported modules at ``patched``.

    Diffusers and Transformers bind ``hf_hub_download`` / ``snapshot_download``
    by name at import. ``dgenerate.__init__`` imports those libraries before
    this patch runs, so replacing the Hugging Face Hub export is not enough.
    """
    for module in list(sys.modules.values()):
        if module is None:
            continue
        try:
            current = getattr(module, attribute, None)
        except Exception:
            continue
        if current is original:
            try:
                setattr(module, attribute, patched)
            except Exception:
                pass


def _rebind_known_hub_bindings() -> None:
    try:
        import diffusers.configuration_utils as _configuration_utils
        _configuration_utils.hf_hub_download = _patched_hf_hub_download
    except Exception:
        pass

    try:
        import transformers.utils.hub as _transformers_hub
        if getattr(_transformers_hub, 'hf_hub_download', None) is not None:
            _transformers_hub.hf_hub_download = _patched_hf_hub_download
        if getattr(_transformers_hub, 'snapshot_download', None) is not None:
            _transformers_hub.snapshot_download = _snapshot_download_for_single_file
        if _original_cached_file is not None:
            _transformers_hub.cached_file = _patched_cached_file
        if _original_cached_files is not None:
            _transformers_hub.cached_files = _patched_cached_files
    except Exception:
        pass

    try:
        import transformers.utils as _transformers_utils
        if _original_cached_file is not None and getattr(
                _transformers_utils, 'cached_file', None) is _original_cached_file:
            _transformers_utils.cached_file = _patched_cached_file
        if _original_cached_files is not None and getattr(
                _transformers_utils, 'cached_files', None) is _original_cached_files:
            _transformers_utils.cached_files = _patched_cached_files
    except Exception:
        pass

    _df_single_file.snapshot_download = _snapshot_download_for_single_file


# Apply the patches, then rebind names that Diffusers and Transformers already imported.
huggingface_hub.hf_hub_download = _patched_hf_hub_download
huggingface_hub.snapshot_download = _snapshot_download_for_single_file
_rebind_imported_hub_function(
    'hf_hub_download', _original_hf_hub_download, _patched_hf_hub_download)
_rebind_imported_hub_function(
    'snapshot_download', _original_snapshot_download, _snapshot_download_for_single_file)
if _original_cached_file is not None:
    _rebind_imported_hub_function(
        'cached_file', _original_cached_file, _patched_cached_file)
if _original_cached_files is not None:
    _rebind_imported_hub_function(
        'cached_files', _original_cached_files, _patched_cached_files)
_rebind_known_hub_bindings()
