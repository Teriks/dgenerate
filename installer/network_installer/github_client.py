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
GitHub API client for downloading dgenerate source code.
"""

import json
import os
import re
import ssl
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import certifi
from packaging import version as pkg_version

from network_installer.http_download import DownloadError, download_url_to_file
from network_installer.safe_extract import safe_extract_zip


_RELEASE_TAG_RE = re.compile(r'^\d')


def normalize_release_tag(version: str | None) -> str | None:
    """Return a GitHub release tag. Bare versions such as 5.0.0 become v5.0.0."""
    if version is None:
        return None
    tag = version.strip()
    if not tag:
        return tag
    if tag.lower() == 'pre-release':
        return 'pre-release'
    if _RELEASE_TAG_RE.match(tag):
        return 'v' + tag
    return tag


class GitHubClient:
    """Client for interacting with GitHub API and downloading repositories."""

    def __init__(self, repo_owner: str = "Teriks", repo_name: str = "dgenerate"):
        self.repo_owner = repo_owner
        self.repo_name = repo_name
        self.api_base = "https://api.github.com"
        self.repo_url = f"{self.api_base}/repos/{repo_owner}/{repo_name}"
        self._ssl_context = self._create_ssl_context()

    def _create_ssl_context(self) -> ssl.SSLContext:
        """Create an SSL context using certifi certificates."""
        context = ssl.create_default_context()
        context.load_verify_locations(certifi.where())
        return context

    def _request_json(self, url: str):
        req = urllib.request.Request(url)
        req.add_header('User-Agent', 'dgenerate-network-installer/1.0')
        req.add_header('Accept', 'application/vnd.github+json')
        with urllib.request.urlopen(req, context=self._ssl_context) as response:
            payload = json.loads(response.read().decode('utf-8'))
            return payload, response.headers.get('Link', '')

    @staticmethod
    def _is_github_pagination_url(url: str) -> bool:
        """True when a pagination URL stays on an HTTPS GitHub API host."""
        try:
            parsed = urllib.parse.urlparse(url)
        except ValueError:
            return False
        if parsed.scheme != 'https':
            return False
        if parsed.username or parsed.password:
            return False
        host = (parsed.hostname or '').lower().rstrip('.')
        return host in {'api.github.com', 'github.com', 'www.github.com'}

    @staticmethod
    def _next_page_url(link_header: str) -> str | None:
        if not link_header:
            return None
        for part in link_header.split(','):
            section = part.strip()
            if 'rel="next"' not in section:
                continue
            start = section.find('<')
            end = section.find('>')
            if start != -1 and end != -1 and end > start:
                next_url = section[start + 1:end]
                if GitHubClient._is_github_pagination_url(next_url):
                    return next_url
                return None
        return None

    def _paginate(self, url: str) -> list[dict]:
        items: list[dict] = []
        seen: set[str] = set()
        while url:
            if not self._is_github_pagination_url(url) or url in seen:
                break
            seen.add(url)
            payload, link_header = self._request_json(url)
            if not isinstance(payload, list):
                break
            items.extend(payload)
            url = self._next_page_url(link_header)
        return items

    def get_latest_release(self) -> dict | None:
        """Get GitHub's latest non-prerelease, non-draft release."""
        try:
            url = f"{self.repo_url}/releases/latest"
            payload, _ = self._request_json(url)
            if isinstance(payload, dict) and payload.get('tag_name') and not payload.get('prerelease', False):
                return payload
            print("Error getting latest release: GitHub did not return a stable release")
            return None
        except urllib.error.URLError as e:
            print(f"Error getting latest release: {e}")
            return None

    def get_latest_release_tag(self) -> str | None:
        """Return the tag name of GitHub's latest stable release."""
        release = self.get_latest_release()
        if not release:
            return None
        tag_name = release.get('tag_name')
        return tag_name if isinstance(tag_name, str) and tag_name else None

    def get_tags(self, per_page: int = 100) -> list[dict]:
        """
        Get list of Git tags.

        :param per_page: Page size for GitHub pagination (capped at 100)
        :return: List of tag dictionaries
        """
        try:
            page_size = max(1, min(int(per_page), 100))
            url = f"{self.repo_url}/tags?per_page={page_size}"
            return self._paginate(url)
        except urllib.error.URLError as e:
            print(f"Error getting tags: {e}")
            return []

    def get_releases(self, per_page: int = 100, include_prereleases: bool = False) -> list[dict]:
        """
        Get list of releases.

        :param per_page: Page size for GitHub pagination (capped at 100)
        :param include_prereleases: Whether to include pre-releases in the results
        :return: List of release dictionaries, filtered to exclude pre-releases unless include_prereleases is True
        """
        try:
            page_size = max(1, min(int(per_page), 100))
            url = f"{self.repo_url}/releases?per_page={page_size}"
            releases = self._paginate(url)

            # Filter out pre-releases and the "pre-release" tag unless explicitly requested
            if not include_prereleases:
                releases = [r for r in releases if
                            not r.get('prerelease', False) and r.get('tag_name') != 'pre-release']

            return releases
        except urllib.error.URLError as e:
            print(f"Error getting releases: {e}")
            return []

    def get_releases_and_tags_combined(self, per_page: int = 500, include_prereleases: bool = False) -> list[dict]:
        """
        Get combined list of releases and tags, with release descriptions where available.
        Only includes versions 0.18.1 and onward.

        :param per_page: Number of items to fetch
        :param include_prereleases: Whether to include pre-releases in the results
        :return: List of combined release/tag dictionaries
        """
        try:
            # Get both releases and tags
            releases = self.get_releases(per_page=per_page, include_prereleases=include_prereleases)
            tags = self.get_tags(per_page=per_page)

            # Create a map of tag names to release info
            release_map = {r['tag_name']: r for r in releases}

            # Create combined list
            combined = []
            seen_tags = set()

            # Add releases first (they have better metadata)
            for release in releases:
                tag_name = release['tag_name']
                if tag_name != 'pre-release':  # Skip misleading tag
                    # Only include versions 0.18.1 and onward
                    try:
                        version_str = tag_name.lstrip('v')
                        if pkg_version.parse(version_str) >= pkg_version.parse("0.18.1"):
                            combined.append({
                                'tag_name': tag_name,
                                'name': release.get('name', tag_name),
                                'prerelease': release.get('prerelease', False),
                                'published_at': release.get('published_at', ''),
                                'is_release': True
                            })
                            seen_tags.add(tag_name)
                    except:
                        # If version parsing fails, skip it
                        continue

            # Add tags that don't have corresponding releases
            for tag in tags:
                tag_name = tag['name']
                if tag_name not in seen_tags and tag_name != 'pre-release':
                    # Only include versions 0.18.1 and onward
                    try:
                        version_str = tag_name.lstrip('v')
                        if pkg_version.parse(version_str) >= pkg_version.parse("0.18.1"):
                            combined.append({
                                'tag_name': tag_name,
                                'name': tag_name,  # Use tag name as display name
                                'prerelease': False,  # Assume tags are not pre-releases
                                'published_at': '',
                                'is_release': False
                            })
                            seen_tags.add(tag_name)
                    except:
                        # If version parsing fails, skip it
                        continue

            # Sort by semantic version (newest first)
            def version_sort_key(item):
                try:
                    # Handle version strings that might have 'v' prefix
                    tag_name = item['tag_name']
                    if tag_name.startswith('v'):
                        version_str = tag_name[1:]
                    else:
                        version_str = tag_name
                    return pkg_version.parse(version_str)
                except Exception:
                    # If version parsing fails, fall back to string sorting
                    # Put unparseable versions at the end
                    return pkg_version.parse("0.0.0")

            combined.sort(key=version_sort_key, reverse=True)

            return combined

        except Exception as e:
            print(f"Error getting combined releases and tags: {e}")
            return []

    def get_branches(self) -> list[dict]:
        """Get list of branches."""
        try:
            url = f"{self.repo_url}/branches"
            req = urllib.request.Request(url)
            req.add_header('User-Agent', 'dgenerate-network-installer/1.0')
            with urllib.request.urlopen(req, context=self._ssl_context) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.URLError as e:
            print(f"Error getting branches: {e}")
            return []

    def download_source_archive(self, ref: str = "master", extract_to: str | None = None,
                                progress_callback=None) -> str | None:
        """
        Download source code archive from GitHub.
        
        Args:
            ref: Branch, tag, or commit SHA to download
            extract_to: Directory to extract to. If None, creates a temporary directory.
            progress_callback: Optional callback function(downloaded_bytes, total_bytes).
                total_bytes is None when the server uses chunked encoding without Content-Length.
            
        Returns:
            Path to extracted directory, or None if failed
        """
        try:
            # Download ZIP archive
            archive_url = (
                f"https://github.com/{self.repo_owner}/{self.repo_name}/archive/"
                f"{urllib.parse.quote(ref, safe='/')}.zip"
            )

            if extract_to is None:
                extract_to = tempfile.mkdtemp(prefix=f"{self.repo_name}_")

            # Create the directory if it doesn't exist
            os.makedirs(extract_to, exist_ok=True)

            # Download and extract
            print(f"Downloading {archive_url}...")

            zip_name = f"{self.repo_name}-{ref.replace('/', '_').replace(os.sep, '_')}.zip"
            zip_path = os.path.join(extract_to, zip_name)

            download_url_to_file(
                archive_url,
                zip_path,
                ssl_context=self._ssl_context,
                headers={'User-Agent': 'dgenerate-network-installer/1.0'},
                progress_callback=progress_callback,
            )

            # Extract the ZIP file
            print(f"Extracting to {extract_to}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                safe_extract_zip(zip_ref, extract_to)

            # Remove the ZIP file
            os.remove(zip_path)

            # Find the extracted directory (it will be named repo-branch)
            extracted_dir = None
            for item in os.listdir(extract_to):
                item_path = os.path.join(extract_to, item)
                if os.path.isdir(item_path) and item.startswith(f"{self.repo_name}-"):
                    extracted_dir = item_path
                    break

            if extracted_dir:
                return extracted_dir
            print("Could not find extracted directory")
            return None

        except (urllib.error.URLError, DownloadError) as e:
            print(f"Error downloading source archive: {e}")
            return None
        except Exception as e:
            print(f"Error extracting source archive: {e}")
            return None

    def get_commits(self, branch: str = "master", per_page: int = 10) -> list[dict]:
        """Get list of commits from a branch."""
        try:
            url = f"{self.repo_url}/commits?sha={branch}&per_page={per_page}"
            req = urllib.request.Request(url)
            req.add_header('User-Agent', 'dgenerate-network-installer/1.0')
            with urllib.request.urlopen(req, context=self._ssl_context) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.URLError as e:
            print(f"Error getting commits: {e}")
            return []

    def get_commit_info(self, ref: str = "master") -> dict | None:
        """Get information about a specific commit."""
        try:
            url = f"{self.repo_url}/commits/{urllib.parse.quote(ref, safe='')}"
            payload, _ = self._request_json(url)
            return payload if isinstance(payload, dict) else None
        except urllib.error.URLError as e:
            print(f"Error getting commit info: {e}")
            return None

    def get_release_by_tag(self, tag: str) -> dict | None:
        """Get one release by tag name, including pre-releases."""
        try:
            url = f"{self.repo_url}/releases/tags/{urllib.parse.quote(tag, safe='')}"
            payload, _ = self._request_json(url)
            return payload if isinstance(payload, dict) else None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            print(f"Error getting release {tag}: {e}")
            return None
        except urllib.error.URLError as e:
            print(f"Error getting release {tag}: {e}")
            return None

    def search_releases(self, query: str) -> list[dict]:
        """Search releases by tag name or title."""
        releases = self.get_releases(include_prereleases=False)
        query_lower = query.lower()

        matching_releases = []
        for release in releases:
            if (query_lower in release.get('tag_name', '').lower() or
                    query_lower in release.get('name', '').lower()):
                matching_releases.append(release)

        return matching_releases
