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

"""Reject archive members that would extract outside the destination directory."""

import os
import tarfile
import zipfile


def _is_within_directory(directory: str, target: str) -> bool:
    directory = os.path.abspath(directory)
    target = os.path.abspath(target)
    try:
        return os.path.commonpath([directory, target]) == directory
    except ValueError:
        return False


def _normalized_member_name(member_name: str) -> str:
    return member_name.replace('\\', '/')


def _reject_unsafe_member_name(member_name: str) -> str:
    normalized = _normalized_member_name(member_name)
    if not normalized or normalized.endswith('/'):
        normalized = normalized.rstrip('/')
    if not normalized:
        return ''

    if normalized.startswith('/') or normalized.startswith('//'):
        raise ValueError(f'archive member path is absolute: {member_name}')
    if len(normalized) >= 2 and normalized[1] == ':':
        raise ValueError(f'archive member path is absolute: {member_name}')

    parts = [part for part in normalized.split('/') if part not in ('', '.')]
    if any(part == '..' for part in parts):
        raise ValueError(f'archive member path escapes destination: {member_name}')
    return '/'.join(parts)


def resolve_archive_member(destination: str, member_name: str) -> str | None:
    """Return the destination path for a member, or None for empty directory entries."""
    relative = _reject_unsafe_member_name(member_name)
    if not relative:
        return None
    target = os.path.abspath(os.path.join(destination, *relative.split('/')))
    destination_abs = os.path.abspath(destination)
    if target != destination_abs and not _is_within_directory(destination_abs, target):
        raise ValueError(f'archive member path escapes destination: {member_name}')
    return target


def assert_safe_zip(zip_ref: zipfile.ZipFile, destination: str) -> None:
    for info in zip_ref.infolist():
        resolve_archive_member(destination, info.filename)


def assert_safe_tar(tar_ref: tarfile.TarFile, destination: str) -> None:
    destination_abs = os.path.abspath(destination)
    for member in tar_ref.getmembers():
        target = resolve_archive_member(destination, member.name)
        if member.issym() or member.islnk():
            link_name = member.linkname.replace('\\', '/')
            if os.path.isabs(member.linkname) or (len(link_name) >= 2 and link_name[1] == ':'):
                raise ValueError(f'archive link target is absolute: {member.name}')
            if member.issym():
                parent = os.path.dirname(target or destination_abs)
                link_target = os.path.abspath(os.path.join(parent, member.linkname))
            else:
                link_target = os.path.abspath(os.path.join(destination_abs, member.linkname))
            if link_target != destination_abs and not _is_within_directory(destination_abs, link_target):
                raise ValueError(f'archive link target escapes destination: {member.name}')


def safe_extract_zip(zip_ref: zipfile.ZipFile, destination: str) -> None:
    assert_safe_zip(zip_ref, destination)
    zip_ref.extractall(destination)


def safe_extract_tar(tar_ref: tarfile.TarFile, destination: str) -> None:
    assert_safe_tar(tar_ref, destination)
    tar_ref.extractall(destination)
