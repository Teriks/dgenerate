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

"""
Vendored Hugging Face configs, with tokenizer payloads stored once.

``hub_configs`` keeps one copy of each unique ``tokenizer.json``, ``vocab.json``,
``merges.txt``, and SentencePiece model under ``blobs/``. Repo folders keep the
small config files. Runtime materializes a complete repo tree in the user cache
so Diffusers and Transformers can load a local snapshot.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import threading

HUB_CONFIGS_DIR = pathlib.Path(__file__).resolve().parent / 'pipelinewrapper' / 'hub_configs'
TOKENIZER_INDEX_NAME = 'tokenizer_index.json'
BLOBS_DIR_NAME = 'blobs'

TOKENIZER_PAYLOAD_NAMES = frozenset({
    'tokenizer.json',
    'vocab.json',
    'vocab.txt',
    'merges.txt',
    'spiece.model',
    'tokenizer.model',
    'tokenizer-checkpoint.json',
    'merges-checkpoint.txt',
})

_LOCK = threading.Lock()
_INDEX_CACHE: dict[str, str] | None = None
_INDEX_FINGERPRINT: str | None = None


def repo_dir_name(repo_id: str) -> str:
    return f"models--{repo_id.replace('/', '--')}"


def tokenizer_index_path(hub_dir: pathlib.Path | None = None) -> pathlib.Path:
    return (hub_dir or HUB_CONFIGS_DIR) / TOKENIZER_INDEX_NAME


def blobs_dir(hub_dir: pathlib.Path | None = None) -> pathlib.Path:
    return (hub_dir or HUB_CONFIGS_DIR) / BLOBS_DIR_NAME


def is_tokenizer_payload(filename: str) -> bool:
    return filename in TOKENIZER_PAYLOAD_NAMES


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _posix_relative(path: pathlib.Path, root: pathlib.Path) -> str:
    return path.relative_to(root).as_posix()


def load_tokenizer_index(hub_dir: pathlib.Path | None = None) -> dict[str, str]:
    """Return ``relative posix path -> blob sha256``."""
    global _INDEX_CACHE, _INDEX_FINGERPRINT

    hub_dir = hub_dir or HUB_CONFIGS_DIR
    path = tokenizer_index_path(hub_dir)
    if hub_dir == HUB_CONFIGS_DIR and _INDEX_CACHE is not None:
        return _INDEX_CACHE

    if not path.is_file():
        index = {}
        fingerprint = ''
    else:
        raw = path.read_bytes()
        index = json.loads(raw.decode('utf-8'))
        fingerprint = hashlib.sha256(raw).hexdigest()

    if hub_dir == HUB_CONFIGS_DIR:
        _INDEX_CACHE = index
        _INDEX_FINGERPRINT = fingerprint
    return index


def index_fingerprint(hub_dir: pathlib.Path | None = None) -> str:
    hub_dir = hub_dir or HUB_CONFIGS_DIR
    if hub_dir == HUB_CONFIGS_DIR and _INDEX_FINGERPRINT is not None:
        return _INDEX_FINGERPRINT
    load_tokenizer_index(hub_dir)
    if hub_dir == HUB_CONFIGS_DIR and _INDEX_FINGERPRINT is not None:
        return _INDEX_FINGERPRINT
    path = tokenizer_index_path(hub_dir)
    if not path.is_file():
        return ''
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob_path(digest: str, hub_dir: pathlib.Path | None = None) -> pathlib.Path:
    return blobs_dir(hub_dir) / digest


def vendored_repo_source(repo_id: str, hub_dir: pathlib.Path | None = None) -> pathlib.Path:
    return (hub_dir or HUB_CONFIGS_DIR) / repo_dir_name(repo_id)


def has_vendored_configs(repo_id: str, hub_dir: pathlib.Path | None = None) -> bool:
    source = vendored_repo_source(repo_id, hub_dir)
    return source.is_dir()


def _cache_root() -> pathlib.Path:
    override = os.environ.get('DGENERATE_CACHE')
    if override:
        root = pathlib.Path(override) / 'vendored_hub_configs'
    else:
        root = pathlib.Path.home() / '.cache' / 'dgenerate' / 'vendored_hub_configs'
    root.mkdir(parents=True, exist_ok=True)
    return root


def _copy_into_cache(source: pathlib.Path, dest: pathlib.Path):
    """Copy ``source`` into the user cache.

    Hardlinks would let a cache write mutate the install tree, so the cache
    always gets its own copy.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    shutil.copy2(source, dest)


def _iter_repo_files(source: pathlib.Path):
    for dirpath, dirnames, filenames in os.walk(source):
        dirnames[:] = [name for name in dirnames if name != BLOBS_DIR_NAME]
        current = pathlib.Path(dirpath)
        for filename in filenames:
            yield current / filename


def repo_config_fingerprint(repo_id: str, hub_dir: pathlib.Path | None = None) -> str:
    """Hash packaged config files for ``repo_id``. Tokenizer blobs are excluded."""
    hub_dir = hub_dir or HUB_CONFIGS_DIR
    source = vendored_repo_source(repo_id, hub_dir)
    digest = hashlib.sha256()
    if not source.is_dir():
        return digest.hexdigest()
    for path in sorted(_iter_repo_files(source), key=lambda item: item.as_posix()):
        relative = path.relative_to(source).as_posix()
        digest.update(relative.encode('utf-8'))
        digest.update(b'\0')
        digest.update(_sha256_file(path).encode('ascii'))
        digest.update(b'\n')
    return digest.hexdigest()


def materialize_fingerprint(
        repo_id: str,
        hub_dir: pathlib.Path | None = None) -> str:
    """Cache identity for a materialized repo: tokenizer index plus config files."""
    hub_dir = hub_dir or HUB_CONFIGS_DIR
    payload = f'{index_fingerprint(hub_dir)}:{repo_config_fingerprint(repo_id, hub_dir)}'
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _materialized_tree_complete(
        source: pathlib.Path,
        dest: pathlib.Path,
        entries: dict[str, str]) -> bool:
    for path in _iter_repo_files(source):
        relative = path.relative_to(source)
        if not (dest / relative).is_file():
            return False
    for relative in entries:
        if not (dest / pathlib.Path(relative)).is_file():
            return False
    return True


def _repo_index_entries(repo_id: str, index: dict[str, str]) -> dict[str, str]:
    prefix = repo_dir_name(repo_id) + '/'
    return {
        key[len(prefix):]: digest
        for key, digest in index.items()
        if key.startswith(prefix)
    }


def materialize_vendored_repo(repo_id: str, hub_dir: pathlib.Path | None = None) -> str:
    """
    Return a directory that looks like the original vendored repo tree.

    Small config files stay in the package. Tokenizer payloads are copied from
    ``blobs/`` into the user cache.
    """
    hub_dir = hub_dir or HUB_CONFIGS_DIR
    source = vendored_repo_source(repo_id, hub_dir)
    if not source.is_dir():
        raise FileNotFoundError(f'No vendored configs found for {repo_id}')

    index = load_tokenizer_index(hub_dir)
    entries = _repo_index_entries(repo_id, index)
    if not entries:
        return str(source)

    fingerprint = materialize_fingerprint(repo_id, hub_dir)
    dest = _cache_root() / fingerprint / source.name
    marker = dest / '.dgenerate_materialized'
    expected = json.dumps(entries, sort_keys=True)

    with _LOCK:
        if marker.is_file() and marker.read_text(encoding='utf-8') == expected:
            if _materialized_tree_complete(source, dest, entries):
                return str(dest)

        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)

        for dirpath, dirnames, filenames in os.walk(source):
            dirnames[:] = [name for name in dirnames if name != BLOBS_DIR_NAME]
            current = pathlib.Path(dirpath)
            relative_dir = current.relative_to(source)
            target_dir = dest / relative_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            for filename in filenames:
                _copy_into_cache(current / filename, target_dir / filename)

        for relative, digest in entries.items():
            blob = blob_path(digest, hub_dir)
            if not blob.is_file():
                raise FileNotFoundError(
                    f'Missing vendored tokenizer blob {digest} for {repo_id}:{relative}')
            _copy_into_cache(blob, dest / pathlib.Path(relative))

        marker.write_text(expected, encoding='utf-8')
        return str(dest)


def resolve_vendored_file(
        repo_id: str,
        filename: str,
        subfolder: str | None = None,
        hub_dir: pathlib.Path | None = None) -> str | None:
    """
    Return a readable path for one vendored config or tokenizer file.

    Tokenizer payloads resolve through the blob index. Other files stay in the
    packaged repo folder.
    """
    hub_dir = hub_dir or HUB_CONFIGS_DIR
    source = vendored_repo_source(repo_id, hub_dir)
    if not source.is_dir():
        return None

    relative = pathlib.Path(subfolder) / filename if subfolder else pathlib.Path(filename)
    packaged = source / relative
    if packaged.is_file():
        return str(packaged)

    index = load_tokenizer_index(hub_dir)
    key = f'{source.name}/{relative.as_posix()}'
    digest = index.get(key)
    if digest is None:
        return None

    materialized = pathlib.Path(materialize_vendored_repo(repo_id, hub_dir)) / relative
    if materialized.is_file():
        return str(materialized)
    return None


def dedup_tokenizer_payloads(hub_dir: pathlib.Path | None = None) -> dict[str, int]:
    """
    Move tokenizer payloads into ``blobs/`` and rewrite ``tokenizer_index.json``.

    Safe to run after a fresh download or on an already deduplicated tree.
    """
    global _INDEX_CACHE, _INDEX_FINGERPRINT

    hub_dir = pathlib.Path(hub_dir or HUB_CONFIGS_DIR)
    blobs = blobs_dir(hub_dir)
    blobs.mkdir(parents=True, exist_ok=True)

    index = load_tokenizer_index(hub_dir)
    moved = 0
    reused = 0

    for dirpath, dirnames, filenames in os.walk(hub_dir):
        dirnames[:] = [
            name for name in dirnames
            if name not in {BLOBS_DIR_NAME, '__pycache__'}
        ]
        current = pathlib.Path(dirpath)
        if current == hub_dir:
            continue
        for filename in filenames:
            if not is_tokenizer_payload(filename):
                continue
            path = current / filename
            digest = _sha256_file(path)
            blob = blobs / digest
            if blob.exists():
                reused += 1
            else:
                shutil.copy2(path, blob)
            index[_posix_relative(path, hub_dir)] = digest
            path.unlink()
            moved += 1

    referenced = set(index.values())
    removed_blobs = 0
    for blob in blobs.iterdir():
        if blob.is_file() and blob.name not in referenced:
            blob.unlink()
            removed_blobs += 1

    missing = [digest for digest in referenced if not (blobs / digest).is_file()]
    if missing:
        raise FileNotFoundError(
            'Tokenizer index refers to missing blobs: ' + ', '.join(sorted(missing)[:5]))

    index_path = tokenizer_index_path(hub_dir)
    index_path.write_text(
        json.dumps(index, indent=2, sort_keys=True) + '\n',
        encoding='utf-8')

    if hub_dir == HUB_CONFIGS_DIR:
        _INDEX_CACHE = None
        _INDEX_FINGERPRINT = None

    return {
        'moved': moved,
        'reused': reused,
        'blobs': len(referenced),
        'removed_blobs': removed_blobs,
        'index_entries': len(index),
    }
