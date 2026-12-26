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
Base platform handler for the dgenerate installer.
Contains common functionality shared across all platforms.
"""

import importlib.resources as resources
import inspect
import os
import platform
import re
import shutil
import ssl
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path

import certifi
from packaging import version as pkg_version
from network_installer.http_download import download_url_to_file
from network_installer.safe_extract import safe_extract_tar, safe_extract_zip
from network_installer.platform_detection import (
    detect_gpu,
    get_torch_index_url,
    is_amd_windows_multiarch_index,
    xformers_version_overrides,
)
from network_installer.xllamacppinstall import XLLAMACPP_EXTRAS, install_xllamacpp_wheel
from network_installer.subprocess_utils import run_silent, popen_silent


class BasePlatformHandler(ABC):
    """
    Abstract base class for platform-specific handlers.
    Contains common functionality and defines the interface for platform-specific operations.
    """

    def __init__(self, installer_instance):
        """
        Initialize the platform handler.
        
        :param installer_instance: Reference to the main UvInstaller instance
        """
        self.installer = installer_instance
        self.log_callback = installer_instance.log_callback
        self.source_dir = installer_instance.source_dir
        self.system = installer_instance.system

        # Set up SSL context for secure downloads
        self._ssl_context = self._create_ssl_context()

        # Common paths
        self.install_base = installer_instance.install_base
        self.uv_dir = installer_instance.uv_dir
        self.venv_dir = installer_instance.venv_dir

    def _create_ssl_context(self) -> ssl.SSLContext:
        """Create an SSL context using certifi certificates."""
        context = ssl.create_default_context()
        context.load_verify_locations(certifi.where())
        return context

    @property
    def scripts_dir(self) -> Path:
        """Get the scripts directory in the virtual environment."""
        return self.get_venv_scripts_dir()

    @property
    def bin_dir(self) -> Path:
        """Get the bin directory where stub scripts are placed (for PATH)."""
        return self.install_base / 'bin'

    @property
    def venv_bin_path(self) -> Path:
        """Get the actual venv bin/Scripts directory path."""
        return self.get_venv_scripts_dir()

    def get_uv_download_url(self) -> str:
        """Get the appropriate uv download URL for the current platform."""
        machine = platform.machine().lower()

        # Map platform.machine() to uv's arch names
        arch_map = {
            'x86_64': 'x86_64',
            'amd64': 'x86_64',
            'arm64': 'aarch64',
            'aarch64': 'aarch64',
            'armv7l': 'armv7',
        }

        arch = arch_map.get(machine, 'x86_64')  # Default to x86_64

        if self.system == 'windows':
            if arch == 'x86_64':
                return "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
            else:
                # Fallback to x86_64 for unsupported Windows architectures
                return "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
        elif self.system == 'linux':
            return f"https://github.com/astral-sh/uv/releases/latest/download/uv-{arch}-unknown-linux-gnu.tar.gz"
        elif self.system == 'darwin':  # macOS
            return f"https://github.com/astral-sh/uv/releases/latest/download/uv-{arch}-apple-darwin.tar.gz"
        else:
            raise ValueError(f"Unsupported platform: {self.system}")

    def find_or_install_uv(self) -> Path | None:
        """
        Download and install uv for the current platform.
        Always downloads a fresh uv, never reuses existing installations.
        
        :return: Path to the uv executable or None if failed
        """
        # Always download and install a fresh uv
        self.log_callback("Downloading fresh uv installation...")
        return self.download_and_extract_uv()

    def download_and_extract_uv(self) -> Path | None:
        """
        Download and extract uv for the current platform.
        
        :return: Path to the uv executable or None if failed
        """
        try:
            # Get download URL
            url = self.get_uv_download_url()
            self.log_callback(f"Downloading uv from: {url}")

            # Keep a stable partial path so a failed download can resume.
            self.uv_dir.mkdir(parents=True, exist_ok=True)
            suffix = '.zip' if self.system == 'windows' else '.tar.gz'
            tmp_path = str(self.uv_dir / f'uv-download{suffix}')
            download_url_to_file(
                url,
                tmp_path,
                ssl_context=self._ssl_context,
                headers={'User-Agent': 'dgenerate-network-installer/1.0'},
            )

            if self.system == 'windows':
                # Extract zip file
                with zipfile.ZipFile(tmp_path, 'r') as zip_ref:
                    safe_extract_zip(zip_ref, str(self.uv_dir))

                # Find the uv.exe file
                uv_exe = next(self.uv_dir.rglob('uv.exe'), None)
            else:
                # Extract tar.gz file
                with tarfile.open(tmp_path, 'r:gz') as tar_ref:
                    safe_extract_tar(tar_ref, str(self.uv_dir))

                # Find the uv executable
                uv_exe = next(self.uv_dir.rglob('uv'), None)

            # Clean up temporary file
            os.unlink(tmp_path)

            if uv_exe and uv_exe.exists():
                # Make executable on Unix systems
                if self.system != 'windows':
                    uv_exe.chmod(0o755)

                self.log_callback(f"✓ uv installed successfully: {uv_exe}")
                return uv_exe
            else:
                self.log_callback("Error: Could not find uv executable after extraction")
                return None

        except Exception as e:
            self.log_callback(f"Error downloading/extracting uv: {e}")
            return None

    def create_venv(self, uv_exe: Path, python_version: str = None) -> bool:
        """
        Create a Python virtual environment using uv.
        
        :param uv_exe: Path to uv executable
        :param python_version: Python version to use (e.g., "3.11", "3.12")
        :return: True if successful, False otherwise
        """
        try:
            # Clean up existing venv if it exists
            if self.venv_dir.exists():
                shutil.rmtree(self.venv_dir)

            # Homebrew and python.org framework builds omit _tkinter unless a
            # separate Tk package is installed. uv's managed CPython includes it.
            cmd = [str(uv_exe), 'venv', str(self.venv_dir), '--python-preference', 'only-managed']
            if python_version:
                cmd.extend(['--python', python_version])

            self.log_callback(f"Creating virtual environment: {' '.join(cmd)}")

            result = run_silent(cmd, capture_output=True, text=True, timeout=300)

            if result.returncode == 0:
                if self.system == 'darwin' and not self._venv_has_tkinter():
                    self.log_callback(
                        "Managed Python was created, but _tkinter is missing, so the console cannot start")
                    return False
                self.log_callback("✓ Virtual environment created successfully")
                return True
            else:
                # Check if it's a permission error with managed Python installations
                if python_version and (
                        "Permission denied" in result.stderr or "Failed to inspect Python interpreter" in result.stderr):
                    self.log_callback(f"Permission error with managed Python {python_version} installation")
                    self.log_callback("Clearing corrupted managed Python installations...")

                    # Clear uv's managed Python installations
                    if self._clear_uv_python_installations(uv_exe):
                        self.log_callback("Retrying virtual environment creation...")

                        # Retry the same command
                        result = run_silent(cmd, capture_output=True, text=True, timeout=300)

                        if result.returncode == 0:
                            if self.system == 'darwin' and not self._venv_has_tkinter():
                                self.log_callback(
                                    "Managed Python was created, but _tkinter is missing, so the console cannot start")
                                return False
                            self.log_callback(
                                "✓ Virtual environment created successfully after clearing corrupted installations")
                            return True
                        else:
                            self.log_callback(f"Still failed after clearing: {result.stderr}")
                            return False
                    else:
                        self.log_callback("Failed to clear managed Python installations")
                        return False
                else:
                    self.log_callback(f"Failed to create virtual environment: {result.stderr}")
                    return False

        except Exception as e:
            self.log_callback(f"Error creating virtual environment: {e}")
            return False

    def _venv_has_tkinter(self) -> bool:
        """True when this venv's interpreter can load the ``_tkinter`` extension."""
        python = self.get_venv_python()
        if not python.exists():
            return False
        try:
            result = run_silent(
                [str(python), '-c',
                 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("_tkinter") else 1)'],
                capture_output=True, text=True, timeout=60)
        except Exception as e:
            self.log_callback(f"Warning: Could not test _tkinter: {e}")
            return False
        return result.returncode == 0

    def _clear_uv_python_installations(self, uv_exe: Path) -> bool:
        """
        Clear uv's managed Python installations to resolve permission issues.
        
        :param uv_exe: Path to uv executable
        :return: True if successful, False otherwise
        """
        try:
            # Get the uv Python cache directory
            result = run_silent([str(uv_exe), 'python', 'dir'], capture_output=True, text=True, timeout=30)

            if result.returncode == 0:
                cache_dir = Path(result.stdout.strip())
                if cache_dir.exists():
                    self.log_callback(f"Clearing Python cache directory: {cache_dir}")
                    shutil.rmtree(cache_dir)
                    self.log_callback("✓ Python cache directory cleared")
                    return True
                else:
                    self.log_callback("Python cache directory does not exist")
                    return True
            else:
                self.log_callback(f"Failed to get Python cache directory: {result.stderr}")

                # Fallback: try to find and clear the standard cache location
                if self.system == 'darwin':  # macOS
                    cache_path = Path.home() / '.local' / 'share' / 'uv' / 'python'
                elif self.system == 'linux':
                    cache_path = Path.home() / '.local' / 'share' / 'uv' / 'python'
                elif self.system == 'windows':
                    cache_path = Path.home() / 'AppData' / 'Local' / 'uv' / 'python'
                else:
                    return False

                if cache_path.exists():
                    self.log_callback(f"Clearing fallback Python cache directory: {cache_path}")
                    shutil.rmtree(cache_path)
                    self.log_callback("✓ Fallback Python cache directory cleared")
                    return True
                else:
                    self.log_callback("No Python cache directory found to clear")
                    return True

        except Exception as e:
            self.log_callback(f"Error clearing Python installations: {e}")
            return False

    @staticmethod
    def _pep440_base_version(spec: str | None) -> str | None:
        if not spec:
            return None
        spec = spec.strip()
        for prefix in ('==', '>=', '~=', '^'):
            if spec.startswith(prefix):
                spec = spec[len(prefix):]
                break
        spec = spec.split(',')[0].split(';')[0].strip()
        return spec or None

    def _installed_versions(self, *packages: str) -> dict[str, str]:
        """Installed versions of ``packages`` in the virtual environment, omitting missing ones."""
        script = (
            'import importlib.metadata as m, sys\n'
            'for name in sys.argv[1:]:\n'
            '    try:\n'
            '        print(name, m.version(name))\n'
            '    except m.PackageNotFoundError:\n'
            '        pass\n'
        )
        result = run_silent(
            [str(self.get_venv_python()), '-c', script, *packages],
            capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return {}
        return dict(line.split(maxsplit=1) for line in result.stdout.splitlines() if line.strip())

    @staticmethod
    def _write_overrides(overrides: dict[str, str]) -> str:
        """Write a file for ``uv pip install --overrides`` and return its path."""
        with tempfile.NamedTemporaryFile(
                'w', delete=False, suffix='-torch-overrides.txt', encoding='utf-8') as handle:
            handle.write(''.join(f'{name}=={version}\n' for name, version in overrides.items()))
        return handle.name

    def _preinstall_amd_windows_torch(self, uv_exe: Path, torch_index_url: str) -> dict[str, str] | None:
        """
        Install AMD multi-arch torch/torchvision before dgenerate (#86).

        AMD publishes Windows wheels later than PyPI does, so the version dgenerate
        pins may not exist there. In that case the newest AMD build that is older
        than the pin is installed.

        :return: The versions installed, to use as overrides when dgenerate itself is
            installed, or ``None`` on failure. Without the overrides, the dgenerate
            install would replace the AMD build with the pinned PyPI build, which
            has no GPU support on Windows.
        """
        analyzer = getattr(self.installer, 'setup_analyzer', None)
        torch_ver = self._pep440_base_version(analyzer.get_torch_version() if analyzer else None)
        tv_ver = self._pep440_base_version(
            analyzer.get_dependency_version('torchvision') if analyzer else None)

        def install(operator: str):
            packages = [
                f'{name}[device-all]{operator}{version}' if version else f'{name}[device-all]'
                for name, version in (('torch', torch_ver), ('torchvision', tv_ver))
            ]
            cmd = [
                str(uv_exe), 'pip', 'install', '--python', str(self.get_venv_python()),
                *packages, '--index-url', torch_index_url, '--index-strategy', 'unsafe-best-match'
            ]
            self.log_callback(f"Pre-installing AMD Windows torch: {' '.join(cmd)}")
            return run_silent(cmd, capture_output=True, text=True, timeout=1800)

        result = install('==')
        if result.returncode != 0 and (torch_ver or tv_ver):
            self.log_callback(
                f"AMD's index could not provide torch {torch_ver}, trying the newest older build")
            result = install('<=')
        if result.returncode != 0:
            self.log_callback("Failed to pre-install AMD Windows torch from the multi-arch index")
            if result.stderr:
                self.log_callback(result.stderr)
            return None

        installed = self._installed_versions('torch', 'torchvision')
        if 'torch' not in installed:
            self.log_callback("Could not read the installed AMD Windows torch version")
            return None
        self.log_callback(f"AMD Windows torch[device-all] {installed['torch']} installed")
        return installed

    def _xformers_torch_pin(self, torch_index_url: str | None) -> tuple[str | None, dict[str, str]]:
        """Cap torch at 2.10 when xformers is selected and the release pin is newer."""
        analyzer = getattr(self.installer, 'setup_analyzer', None)
        locked = analyzer.get_torch_version() if analyzer else None
        requires = getattr(analyzer, 'requires', None) if analyzer else None
        if not isinstance(requires, dict):
            requires = {}
        overrides = xformers_version_overrides(
            locked,
            requires.get('torchvision'),
            requires.get('torchaudio'),
        )
        if not overrides:
            return torch_index_url, {}

        capped = overrides['torch']
        self.log_callback(f"xformers is selected, so torch {locked} is capped at {capped}")
        if analyzer is not None:
            analyzer.torch_version = capped
            analyzer_requires = getattr(analyzer, 'requires', None)
            if isinstance(analyzer_requires, dict):
                for name, version in overrides.items():
                    if name in analyzer_requires:
                        analyzer_requires[name] = '==' + version

        index = get_torch_index_url(capped)
        if index:
            self.log_callback(f"Using PyTorch index for torch {capped}: {index}")
            torch_index_url = index

        return torch_index_url, overrides

    def install_dgenerate(self, uv_exe: Path, source_dir: str, selected_extras: list[str],
                          torch_index_url: str | None = None) -> bool:
        """
        Install dgenerate using uv pip (fast Rust-based pip implementation).
        
        :param uv_exe: Path to uv executable
        :param source_dir: Directory containing dgenerate source code
        :param selected_extras: List of extras to install
        :param torch_index_url: Optional PyTorch index URL
        :return: True if successful, False otherwise
        """
        overrides = {}
        override_path = None
        try:
            # Build the install command with uv pip targeting the virtual environment
            # Use regular install (not editable) to avoid dependency on source directory
            # uv will automatically copy the source to site-packages during installation
            cmd = [str(uv_exe), 'pip', 'install', '--python', str(self.get_venv_python()), source_dir]

            # Older releases can still select xformers. Its wheels load on torch 2.10
            # and older, so a newer pin is overridden and the CUDA index is chosen
            # for that older torch.
            if selected_extras and 'xformers' in selected_extras:
                torch_index_url, overrides = self._xformers_torch_pin(torch_index_url)

            # Add extras if specified
            if selected_extras:
                extras_str = '[' + ','.join(selected_extras) + ']'
                cmd[cmd.index(source_dir)] = f"{source_dir}{extras_str}"

            # Windows AMD: install torch[device-all] from AMD's multi-arch index first
            # and pin the dgenerate resolve to the build that was installed (#86).
            if is_amd_windows_multiarch_index(torch_index_url):
                amd_versions = self._preinstall_amd_windows_torch(uv_exe, torch_index_url)
                if amd_versions is None:
                    return False
                overrides = {**overrides, **amd_versions}

            # Add torch index URL if specified
            if torch_index_url:
                cmd.extend(['--extra-index-url', torch_index_url, '--index-strategy', 'unsafe-best-match'])

            if overrides:
                override_path = self._write_overrides(overrides)
                cmd.extend(['--overrides', override_path])

            self.log_callback(f"Installing dgenerate: {' '.join(cmd)}")

            # Run the installation
            result = run_silent(cmd, capture_output=True, text=True, timeout=1800)

            if result.returncode == 0:
                self.log_callback("dgenerate installed successfully")

                if any(extra in XLLAMACPP_EXTRAS for extra in selected_extras):
                    backend = self._install_xllamacpp_backend(uv_exe)
                    if not backend:
                        self.log_callback(
                            "Warning: could not install a GPU xllamacpp wheel. "
                            "The PyPI build from the extra is still installed."
                        )

                # Copy windowed stub to bin directory
                self.log_callback("Copying windowed stub to bin directory...")
                if not self._copy_windowed_stub():
                    self.log_callback("Warning: Failed to copy windowed stub, but installation is still functional")
                else:
                    self.log_callback("✓ Windowed stub copied to Scripts directory")

                # Copy dgenerate executable to bin directory
                self.log_callback("Copying dgenerate executable to bin directory...")
                if not self._copy_dgenerate_executable():
                    self.log_callback("Warning: Failed to copy dgenerate executable to bin directory")
                else:
                    self.log_callback("✓ dgenerate executable copied to bin directory")

                return True
            else:
                self.log_callback(f"Failed to install dgenerate: {result.stderr}")
                return False

        except Exception as e:
            self.log_callback(f"Error installing dgenerate: {e}")
            return False
        finally:
            if override_path:
                try:
                    os.unlink(override_path)
                except OSError:
                    pass

    def _install_xllamacpp_backend(self, uv_exe: Path) -> bool:
        """Replace the PyPI xllamacpp wheel with CUDA, ROCm, or Vulkan when one applies."""
        self.log_callback("Selecting the xllamacpp wheel for this machine")
        return install_xllamacpp_wheel(
            python=str(self.get_venv_python()),
            uv=str(uv_exe),
        ) == 0

    def _compile_bytecode(self, uv_exe: Path) -> bool:
        """
        Precompile Python bytecode for faster startup.
        
        :param uv_exe: Path to uv executable
        :return: True if successful, False otherwise
        """
        try:
            # Get the site-packages directory
            if self.system == 'windows':
                site_packages = self.venv_dir / "Lib" / "site-packages"
            else:
                # Dynamically detect the Python version in the venv instead of using installer's version
                lib_dir = self.venv_dir / "lib"
                if lib_dir.exists():
                    # Find python* directories (e.g., python3.13, python3.12, etc.)
                    python_dirs = list(lib_dir.glob('python*'))
                    if python_dirs:
                        # Use the first (and usually only) python directory found
                        python_dir = python_dirs[0]
                        site_packages = python_dir / "site-packages"
                    else:
                        # Fallback to sys.version_info if no python dirs found
                        site_packages = lib_dir / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
                else:
                    # Fallback if lib directory doesn't exist
                    site_packages = self.venv_dir / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"

            if not site_packages.exists():
                self.log_callback(f"Warning: site-packages directory not found at {site_packages}")
                return False

            # Use Python's compileall module to compile all Python files.
            # Run the compilation directly with the venv python to avoid uv run.
            # -j is required: the default is one worker, which is very slow on
            # Windows where each .pyc write is scanned by antivirus.
            jobs = self._compileall_jobs()
            compile_cmd = [
                str(self.get_venv_python()),
                '-m', 'compileall', '-j', str(jobs), '-q', str(site_packages),
            ]

            self.log_callback(f"Running bytecode compilation: {' '.join(compile_cmd)}")

            # Run compilation with a timeout
            result = run_silent(compile_cmd, capture_output=True, text=True, timeout=600)

            if result.returncode == 0:
                self.log_callback("Bytecode compilation completed successfully")
                return True
            else:
                self.log_callback(f"Bytecode compilation failed with return code {result.returncode}")
                if result.stderr:
                    self.log_callback(f"Compilation error: {result.stderr}")
                return False

        except subprocess.TimeoutExpired:
            self.log_callback("Bytecode compilation timed out after 10 minutes")
            return False
        except Exception as e:
            self.log_callback(f"Error during bytecode compilation: {e}")
            return False

    def _compileall_jobs(self) -> int:
        """Pick a ``compileall -j`` worker count for this machine.

        ``-j 0`` (one process per logical CPU) is a poor fit on Windows.
        Each worker is a spawned ``python.exe``, and antivirus scans every
        ``.pyc`` as it is written, so a full pool spends more time starting
        processes than compiling. About half the logical CPUs — at least
        four when the machine has more than four — overlaps that latency.
        Windows refuses a process pool larger than 61. Other platforms use
        one worker per CPU, capped so a very wide machine does not spawn
        dozens of interpreters for an I/O-bound compile.
        """
        cpus = os.cpu_count() or 1
        if self.system == 'windows':
            jobs = max(1, min(cpus, 61))
            if jobs > 4:
                jobs = max(4, jobs // 2)
            return jobs
        return max(1, min(cpus, 32))

    def compile_bytecode_external(self, uv_exe: Path) -> bool:
        """
        External interface for bytecode compilation.
        This is called after post-installation cleanup to ensure we only compile
        the final set of packages.
        
        :param uv_exe: Path to uv executable
        :return: True if successful, False otherwise
        """
        return self._compile_bytecode(uv_exe)

    def get_venv_python(self) -> Path:
        """Get the path to the Python executable in the virtual environment."""
        if self.system == 'windows':
            return self.venv_dir / 'Scripts' / 'python.exe'
        else:
            return self.venv_dir / 'bin' / 'python'

    def _copy_windowed_stub(self) -> bool:
        """
        Copy the windowed stub executable to both the Scripts directory and bin directory.
        The bin directory copy is what shortcuts/file associations will use.
        
        :return: True if successful, False otherwise
        """
        try:
            # Determine the stub name based on platform
            if self.system == 'windows':
                stub_name = 'dgenerate_windowed.exe'
            else:
                stub_name = 'dgenerate_windowed'

            # Try to find the stub in the installer resources
            stub_source = None

            # Method 1: Look in the installer package resources
            try:
                with resources.path('network_installer.resources', stub_name) as resource_path:
                    if resource_path.exists():
                        stub_source = resource_path
            except (ImportError, FileNotFoundError):
                pass

            # Method 2: Look in PyInstaller bundle
            if not stub_source:
                try:
                    if hasattr(sys, '_MEIPASS'):
                        # PyInstaller bundle
                        bundle_path = Path(sys._MEIPASS) / 'network_installer' / 'resources' / stub_name
                        if bundle_path.exists():
                            stub_source = bundle_path
                except Exception:
                    pass

            # Method 3: Look in development resources directory
            if not stub_source:
                try:
                    # Development mode - look for resources directory
                    current_dir = Path(__file__).parent.parent
                    dev_path = current_dir / 'resources' / stub_name
                    if dev_path.exists():
                        stub_source = dev_path
                except Exception:
                    pass

            if not stub_source:
                self.log_callback(f"Warning: Could not find windowed stub {stub_name} in any expected location")
                return False

            # Copy dgenerate_windowed directly to bin directory only
            # This is our custom executable, not a standard Python package
            self.bin_dir.mkdir(parents=True, exist_ok=True)
            bin_target_path = self.bin_dir / stub_name
            shutil.copy2(stub_source, bin_target_path)

            # Make executable on Unix systems
            if self.system != 'windows':
                bin_target_path.chmod(0o755)

            self.log_callback(f"✓ Copied {stub_name} to {bin_target_path}")

            # Note: dgenerate_windowed is NOT copied to Scripts directory
            # as it's a custom executable designed specifically for bin directory

            # Copy icon files for desktop shortcuts
            if not self._copy_icons():
                self.log_callback("Warning: Failed to copy desktop shortcut icons")

            # Copy icon files for file associations
            if not self._copy_file_association_icon():
                self.log_callback("Warning: Failed to copy file association icons")

            return True

        except Exception as e:
            self.log_callback(f"Error copying windowed stub: {e}")
            return False

    def _copy_dgenerate_executable(self) -> bool:
        """
        Copy and modify the dgenerate executable to work from bin directory.
        This modifies the Python script stub to find the venv from the new location.
        
        :return: True if successful, False otherwise
        """
        try:
            # Determine the executable name based on platform
            if self.system == 'windows':
                exe_name = 'dgenerate.exe'
            else:
                exe_name = 'dgenerate'

            # Source executable in Scripts/bin directory
            source_exe = self.scripts_dir / exe_name
            if not source_exe.exists():
                self.log_callback(f"Warning: {exe_name} not found at {source_exe}")
                return False

            # Create bin directory and target path
            self.bin_dir.mkdir(parents=True, exist_ok=True)
            target_exe = self.bin_dir / exe_name

            # Copy the executable to bin directory
            shutil.copy2(source_exe, target_exe)

            # Make executable on Unix systems
            if self.system != 'windows':
                target_exe.chmod(0o755)

            # Now modify the executable to handle the new environment location
            if not self._modify_dgenerate_executable(target_exe):
                self.log_callback(f"Warning: Failed to modify {exe_name} for new location")
                return False

            self.log_callback(f"✓ Copied and modified {exe_name} to {target_exe}")

            # Also keep an unmodified copy in the original Scripts/bin directory
            # in case other tools expect to find it there
            original_backup = self.scripts_dir / f"{exe_name}.original"
            if not original_backup.exists():
                shutil.copy2(source_exe, original_backup)
                self.log_callback(f"✓ Kept backup copy at {original_backup}")

            return True

        except Exception as e:
            self.log_callback(f"Error copying dgenerate executable: {e}")
            return False

    def _modify_dgenerate_executable(self, exe_path: Path) -> bool:
        """
        Modify the Python script stub to find the venv from bin directory location.
        
        :param exe_path: Path to the executable to modify
        :return: True if successful, False otherwise
        """
        try:
            # Read the executable content
            with open(exe_path, 'rb') as f:
                content = f.read()

            # For Windows, we need to modify the Python script launcher
            if self.system == 'windows':
                return self._modify_windows_script_launcher(exe_path, content)
            else:
                return self._modify_unix_script_stub(exe_path, content)

        except Exception as e:
            self.log_callback(f"Error modifying executable {exe_path}: {e}")
            return False

    def _modify_windows_script_launcher(self, exe_path: Path, content: bytes) -> bool:
        """
        Modify Windows Python script launcher to add venv to PATH.
        
        :param exe_path: Path to the executable
        :param content: Original executable content
        :return: True if successful, False otherwise
        """
        try:
            # Windows script launchers are complex binaries with embedded Python code
            # We need to find and patch the embedded script portion

            # Look for the embedded Python script pattern in the launcher
            # This is a simplified approach - may need refinement based on Python version
            script_marker = b'#!python'

            if script_marker in content:
                # Find the script section and inject PATH modification
                marker_pos = content.find(script_marker)

                # Create PATH modification code
                path_setup_code = inspect.cleandoc(f'''
                    import os
                    import sys
                    from pathlib import Path

                    # Add venv Scripts directory to PATH if we're in bin directory
                    exe_dir = Path(sys.executable).parent
                    if exe_dir.name == 'bin':
                        venv_scripts = exe_dir.parent / 'venv' / 'Scripts'
                        if venv_scripts.exists():
                            current_path = os.environ.get('PATH', '')
                            if str(venv_scripts) not in current_path:
                                os.environ['PATH'] = f"{{venv_scripts}};{{current_path}}"
                ''').encode('utf-8')

                # Insert the code after the shebang line
                newline_pos = content.find(b'\n', marker_pos)
                if newline_pos != -1:
                    new_content = content[:newline_pos + 1] + path_setup_code + content[newline_pos + 1:]

                    with open(exe_path, 'wb') as f:
                        f.write(new_content)

                    return True

            # Fallback: If we can't modify the launcher, just copy it
            # The user will need to ensure PATH is set correctly
            self.log_callback(f"Warning: Could not modify Windows launcher {exe_path}, copied as-is")
            return True

        except Exception as e:
            self.log_callback(f"Error modifying Windows launcher {exe_path}: {e}")
            return False

    def _modify_unix_script_stub(self, exe_path: Path, content: bytes) -> bool:
        """
        Modify Unix Python script stub to add venv to PATH.
        
        :param exe_path: Path to the executable
        :param content: Original executable content
        :return: True if successful, False otherwise
        """
        try:
            # Unix scripts are usually text files with shebang
            content_str = content.decode('utf-8')

            # Find the shebang line
            lines = content_str.split('\n')
            if lines and lines[0].startswith('#!'):
                # Insert PATH setup after shebang
                path_setup = inspect.cleandoc(f'''
                    import os
                    import sys
                    from pathlib import Path

                    # Add venv bin directory to PATH if we're in bin directory
                    exe_dir = Path(sys.executable).parent  
                    if exe_dir.name == 'bin':
                        venv_bin = exe_dir.parent / 'venv' / 'bin'
                        if venv_bin.exists():
                            current_path = os.environ.get('PATH', '')
                            if str(venv_bin) not in current_path:
                                os.environ['PATH'] = f"{{venv_bin}}:{{current_path}}"
                ''')

                # Insert after shebang
                modified_lines = [lines[0], path_setup] + lines[1:]
                modified_content = '\n'.join(modified_lines)

                with open(exe_path, 'w', encoding='utf-8') as f:
                    f.write(modified_content)

                return True
            else:
                # Not a script file, copy as-is
                self.log_callback(f"Warning: {exe_path} doesn't appear to be a script, copied as-is")
                return True

        except UnicodeDecodeError:
            # Binary file, can't modify
            self.log_callback(f"Warning: {exe_path} is binary, copied as-is")
            return True
        except Exception as e:
            self.log_callback(f"Error modifying Unix script {exe_path}: {e}")
            return False

    def _copy_icons(self) -> bool:
        """
        Copy appropriate icon format to install directory.
        Icons are pre-converted by the build process.
        
        :return: True if successful, False otherwise
        """
        try:
            # Determine the icon filename based on platform
            if self.system == 'windows':
                icon_filename = 'icon.ico'
            else:  # Linux and macOS
                icon_filename = 'icon.png'

            # Find icon file in installer resources
            icon_source = None

            # Method 1: Look in the installer package resources
            try:
                with resources.path('network_installer.resources', icon_filename) as resource_path:
                    if resource_path.exists():
                        icon_source = resource_path
            except (ImportError, FileNotFoundError):
                pass

            # Method 2: Look in PyInstaller bundle
            if not icon_source:
                try:
                    if hasattr(sys, '_MEIPASS'):
                        # PyInstaller bundle
                        bundle_path = Path(sys._MEIPASS) / 'network_installer' / 'resources' / icon_filename
                        if bundle_path.exists():
                            icon_source = bundle_path
                except Exception:
                    pass

            # Method 3: Look in development resources directory
            if not icon_source:
                try:
                    # Development mode - look for resources directory
                    current_dir = Path(__file__).parent.parent
                    dev_path = current_dir / 'resources' / icon_filename
                    if dev_path.exists():
                        icon_source = dev_path
                except Exception:
                    pass

            if not icon_source:
                self.log_callback(f"Warning: Could not find {icon_filename} in any expected location")
                return False

            # Copy icon file to install directory with appropriate name
            if self.system == 'windows':
                target_path = self.install_base / 'icon.ico'
            else:
                target_path = self.install_base / 'icon.png'

            shutil.copy2(icon_source, target_path)
            self.log_callback(f"✓ Copied {icon_filename} to {target_path}")
            return True

        except Exception as e:
            self.log_callback(f"Error copying icons: {e}")
            return False

    def _copy_file_association_icon(self) -> bool:
        """
        Copy appropriate config icon format to install directory for file associations.
        Icons are pre-converted by the build process.
        
        :return: True if successful, False otherwise
        """
        try:
            # Determine the config icon filename based on platform
            if self.system == 'windows':
                config_icon_filename = 'config_icon.ico'
            else:  # Linux and macOS
                config_icon_filename = 'config_icon.png'

            # Find config icon file in installer resources
            config_icon_source = None

            # Method 1: Look in the installer package resources
            try:
                with resources.path('network_installer.resources', config_icon_filename) as resource_path:
                    if resource_path.exists():
                        config_icon_source = resource_path
            except (ImportError, FileNotFoundError):
                pass

            # Method 2: Look in PyInstaller bundle
            if not config_icon_source:
                try:
                    if hasattr(sys, '_MEIPASS'):
                        # PyInstaller bundle
                        bundle_path = Path(sys._MEIPASS) / 'network_installer' / 'resources' / config_icon_filename
                        if bundle_path.exists():
                            config_icon_source = bundle_path
                except Exception:
                    pass

            # Method 3: Look in development resources directory
            if not config_icon_source:
                try:
                    # Development mode - look for resources directory
                    current_dir = Path(__file__).parent.parent
                    dev_path = current_dir / 'resources' / config_icon_filename
                    if dev_path.exists():
                        config_icon_source = dev_path
                except Exception:
                    pass

            if not config_icon_source:
                self.log_callback(f"Warning: Could not find {config_icon_filename} for file associations")
                return False

            # Copy config icon file to install directory with appropriate name
            if self.system == 'windows':
                target_path = self.install_base / 'config_icon.ico'
            else:
                target_path = self.install_base / 'config_icon.png'

            shutil.copy2(config_icon_source, target_path)
            self.log_callback(f"✓ Copied {config_icon_filename} to {target_path}")
            return True

        except Exception as e:
            self.log_callback(f"Error copying file association icons: {e}")
            return False

    def get_venv_scripts_dir(self) -> Path:
        """Get the scripts directory in the virtual environment."""
        if self.system == 'windows':
            return self.venv_dir / 'Scripts'
        else:
            return self.venv_dir / 'bin'

    @abstractmethod
    def create_stub_scripts(self) -> bool:
        """
        Create platform-specific stub scripts in the bin directory.
        Each platform must implement this with proper argument forwarding.
        
        :return: True if successful, False otherwise
        """
        pass

    def detect_existing_installation(self) -> 'ExistingInstallation':
        """
        Detect if dgenerate is already installed.
        
        :return: ExistingInstallation object with detection results
        """
        from network_installer.common_types import ExistingInstallation, InstallationInfo
        
        try:
            # Check if our installation directory exists
            if not self.install_base.exists():
                return ExistingInstallation(exists=False, installer_type='uv')

            # Check if virtual environment exists
            if not self.venv_dir.exists():
                return ExistingInstallation(
                    exists=True,
                    installer_type='uv',
                    path=str(self.install_base),
                    version='Incomplete (no virtual environment)'
                )

            # Check if dgenerate executable exists
            dgenerate_exe = self.scripts_dir / ('dgenerate.exe' if self.system == 'windows' else 'dgenerate')
            if not dgenerate_exe.exists():
                return ExistingInstallation(
                    exists=True,
                    installer_type='uv',
                    path=str(self.install_base),
                    version='Incomplete (no dgenerate executable)'
                )

            # Fast check - just verify the executable exists and is executable
            if not dgenerate_exe.is_file():
                return ExistingInstallation(
                    exists=True,
                    installer_type='uv',
                    path=str(self.install_base),
                    version='Broken (invalid executable)'
                )

            # Complete installation found - create installation info
            installation_info = InstallationInfo(
                install_base=str(self.install_base),
                venv_dir=str(self.venv_dir),
                scripts_dir=str(self.scripts_dir),
                dgenerate_exe=str(dgenerate_exe),
                installer_type='uv'
            )

            return ExistingInstallation(
                exists=True,
                installer_type='uv',
                path=str(self.install_base),
                version='Unknown (fast check)',
                installation_info=installation_info
            )

        except Exception as e:
            self.log_callback(f"Error detecting existing installation: {e}")
            return ExistingInstallation(exists=False, installer_type='uv')

    def cleanup_existing_installations(self) -> bool:
        """
        Clean up existing dgenerate installations.
        
        :return: True if successful, False otherwise
        """
        try:
            # Check if dgenerate is running
            if self._is_dgenerate_running():
                self.log_callback("Warning: dgenerate is currently running. Please close it and try again.")
                return False

            # Remove installation directory
            if self.install_base.exists():
                shutil.rmtree(self.install_base)
                self.log_callback(f"Removed existing installation: {self.install_base}")

            return True

        except Exception as e:
            self.log_callback(f"Error cleaning up existing installation: {e}")
            return False

    def _is_dgenerate_running(self) -> bool:
        """Check if dgenerate is currently running."""
        try:
            if self.system == 'windows':
                result = run_silent(['tasklist', '/FI', 'IMAGENAME eq dgenerate.exe'],
                                    capture_output=True, text=True, timeout=10)
            else:
                result = run_silent(['pgrep', '-f', 'dgenerate'],
                                    capture_output=True, text=True, timeout=10)

            return result.returncode == 0 and 'dgenerate' in result.stdout

        except Exception:
            return False

    def uninstall(self) -> bool:
        """
        Completely uninstall dgenerate.
        
        :return: True if successful, False otherwise
        """
        try:
            # Remove from PATH
            self._remove_from_path()

            # Remove desktop shortcuts
            self._remove_desktop_shortcuts()

            # Remove file associations
            self._remove_file_associations()

            # Remove installation directory
            if self.install_base.exists():
                if not self._remove_install_directory():
                    self.log_callback("Uninstallation failed: Could not remove installation directory")
                    return False
            else:
                self.log_callback(f"Installation directory does not exist: {self.install_base}")

            # Clean up environment variables
            self.cleanup_environment()

            # Remove uv that was installed by this installer
            self._remove_installed_uv()

            return True

        except Exception as e:
            self.log_callback(f"Error during uninstallation: {e}")
            return False

    def _remove_installed_uv(self):
        """
        Remove the uv executable that was installed by this installer.
        Only removes uv if it was installed in our uv_dir.
        """
        try:
            if self.uv_dir.exists():
                # Check if uv is in our installation directory
                uv_files = list(self.uv_dir.rglob('uv*'))
                if uv_files:
                    self.log_callback(f"Removing uv installation: {self.uv_dir}")
                    shutil.rmtree(self.uv_dir)
                    self.log_callback("✓ Removed uv installation")
                else:
                    self.log_callback("No uv installation found to remove")
            else:
                self.log_callback("No uv installation directory found")

        except Exception as e:
            self.log_callback(f"Warning: Could not remove uv installation: {e}")

    def _remove_install_directory(self) -> bool:
        """
        Remove the installation directory with robust error handling.
        
        :return: True if successful, False otherwise
        """
        try:
            self.log_callback(f"Removing installation directory: {self.install_base}")

            # First, try to remove any read-only attributes that might prevent deletion
            try:
                self._remove_readonly_attributes(self.install_base)
            except Exception as e:
                self.log_callback(f"Warning: Could not remove read-only attributes: {e}")

            # Try to remove the directory multiple times with delays
            for attempt in range(3):
                try:
                    if self.install_base.exists():
                        shutil.rmtree(self.install_base)
                        self.log_callback(f"✓ Removed installation directory: {self.install_base}")
                        return True
                    else:
                        self.log_callback(f"Installation directory already removed: {self.install_base}")
                        return True

                except PermissionError as e:
                    self.log_callback(f"Attempt {attempt + 1}: Permission denied removing directory: {e}")
                    if attempt < 2:  # Not the last attempt
                        time.sleep(1)  # Wait a bit and try again
                        continue
                    else:
                        self.log_callback("Failed to remove directory due to permission errors")
                        self.log_callback("This may be due to files being in use or insufficient permissions")
                        return False

                except OSError as e:
                    self.log_callback(f"Attempt {attempt + 1}: OS error removing directory: {e}")
                    if attempt < 2:  # Not the last attempt
                        time.sleep(1)  # Wait a bit and try again
                        continue
                    else:
                        self.log_callback("Failed to remove directory due to OS errors")
                        self.log_callback("Some files may still be in use")
                        return False

            return False

        except Exception as e:
            self.log_callback(f"Error removing installation directory: {e}")
            return False

    def _remove_readonly_attributes(self, path: Path) -> None:
        """
        Recursively remove read-only attributes from files and directories.
        
        :param path: Path to process
        """
        try:
            if not path.exists():
                return

            # Remove read-only attribute from the current path
            if path.is_file():
                path.chmod(stat.S_IWRITE | stat.S_IREAD)
            elif path.is_dir():
                path.chmod(stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)

                # Recursively process directory contents
                try:
                    for item in path.iterdir():
                        self._remove_readonly_attributes(item)
                except PermissionError:
                    # Skip if we can't read the directory
                    pass

        except Exception:
            # Ignore errors in this helper function
            pass

    def cleanup_environment(self) -> bool:
        """
        Clean up environment variables that might have been set during installation.
        
        :return: True if successful, False otherwise
        """
        try:
            # Clear virtual environment variables
            env_vars_to_clear = [
                'VIRTUAL_ENV',
                'VIRTUAL_ENV_PROMPT',
                '_OLD_VIRTUAL_PROMPT',
                'VSCODE_ENV_REPLACE',
                '_OLD_VIRTUAL_PATH',
                '_OLD_VIRTUAL_PYTHONHOME'
            ]

            for var in env_vars_to_clear:
                if var in os.environ:
                    del os.environ[var]

            self.log_callback("Environment variables cleaned up")
            return True

        except Exception as e:
            self.log_callback(f"Error cleaning up environment: {e}")
            return False

    def get_installation_info(self) -> 'InstallationInfo':
        """
        Get information about the current installation.
        
        :return: InstallationInfo object containing installation information
        """
        from network_installer.common_types import InstallationInfo
        
        return InstallationInfo(
            install_base=str(self.install_base),
            venv_dir=str(self.venv_dir),
            scripts_dir=str(self.scripts_dir),
            dgenerate_exe=str(self.scripts_dir / ('dgenerate.exe' if self.system == 'windows' else 'dgenerate')),
            installer_type='uv'
        )

    # Abstract methods that must be implemented by platform-specific handlers
    @abstractmethod
    def add_scripts_to_path(self) -> bool:
        """Add scripts directory to system PATH."""
        pass

    @abstractmethod
    def create_desktop_shortcut(self) -> bool:
        """Create desktop shortcut for dgenerate."""
        pass

    @abstractmethod
    def create_file_associations(self) -> bool:
        """Create file associations for .dgen files."""
        pass

    @abstractmethod
    def _remove_from_path(self):
        """Remove scripts directory from system PATH."""
        pass

    @abstractmethod
    def _remove_desktop_shortcuts(self):
        """Remove desktop shortcuts."""
        pass

    @abstractmethod
    def _remove_file_associations(self):
        """Remove file associations."""
        pass

    def apply_source_patches(self, source_dir: str, version: str | None = None) -> bool:
        """
        Apply platform-specific patches to the source code before installation.
        
        :param source_dir: Path to the dgenerate source directory
        :param version: Optional version string from SetupAnalyzer
        :return: True if successful or no patches needed, False if failed
        """
        # Apply CUDA specifier patching for older versions (affects all platforms)
        if not self._patch_cuda_specifiers_if_needed(source_dir, version):
            return False
            
        # Apply nvidia- package patching for older versions on non-NVIDIA systems
        if not self._patch_nvidia_packages_if_needed(source_dir, version):
            return False
            
        # Default implementation: no additional patches needed
        return True
    
    def _patch_cuda_specifiers_if_needed(self, source_dir: str, version: str | None = None) -> bool:
        """
        Patch CUDA specifiers in poetry.lock for older dgenerate versions (< 5.0.0).
        This fixes installation issues on non-NVIDIA platforms where torch entries
        might have +cu specifiers like "torch+cu124".
        
        :param source_dir: Path to the dgenerate source directory
        :param version: Version string from SetupAnalyzer
        :return: True if successful or no patching needed, False if failed
        """
        try:
            if not version:
                self.log_callback("No version available, skipping CUDA specifier patching")
                return True
                
            parsed_version = pkg_version.parse(version)
            if parsed_version >= pkg_version.parse("5.0.0"):
                self.log_callback(f"Version {version} >= 5.0.0, skipping CUDA specifier patching")
                return True
            
            self.log_callback(f"Version {version} < 5.0.0, checking for CUDA specifiers in poetry.lock")
            
            # Check if poetry.lock exists
            lock_path = os.path.join(source_dir, 'poetry', 'poetry.lock')
            if not os.path.exists(lock_path):
                self.log_callback(f"poetry/poetry.lock not found at: {lock_path}")
                return True  # Not an error, just no lockfile to patch
            
            # Read the lockfile content
            with open(lock_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Check if there are any +cu specifiers in the content
            # Pattern to match version strings with CUDA specifiers like "2.5.1+cu124"
            cuda_version_pattern = r'version = "([^"]+)\+cu\d+"'
            # Pattern to match filenames with CUDA specifiers like "torch-2.5.1+cu124-cp310-cp310-linux_x86_64.whl"
            cuda_filename_pattern = r'(torch-[^+]+)\+cu\d+(-[^"]*\.whl")'
            
            if not (re.search(cuda_version_pattern, content) or re.search(cuda_filename_pattern, content)):
                self.log_callback("No CUDA specifiers found in poetry.lock")
                return True
            
            self.log_callback("Found CUDA specifiers in poetry.lock, patching...")
            
            # Create a backup of the original file
            backup_path = lock_path + '.cuda_backup'
            if not os.path.exists(backup_path):
                shutil.copy2(lock_path, backup_path)
                self.log_callback(f"Created backup at: {backup_path}")
            
            # Remove CUDA specifiers from version strings and filenames
            patched_content = content
            # Fix version strings: "2.5.1+cu124" -> "2.5.1"
            patched_content = re.sub(cuda_version_pattern, r'version = "\1"', patched_content)
            # Fix filenames: "torch-2.5.1+cu124-cp310..." -> "torch-2.5.1-cp310..."
            patched_content = re.sub(cuda_filename_pattern, r'\1\2', patched_content)
            
            # Write the patched content back
            with open(lock_path, 'w', encoding='utf-8') as f:
                f.write(patched_content)
            
            self.log_callback("✓ Successfully patched CUDA specifiers from poetry.lock")
            return True
            
        except Exception as e:
            self.log_callback(f"Error patching CUDA specifiers: {e}")
            self.log_callback(f"Traceback: {traceback.format_exc()}")
            return False
    
    def _patch_nvidia_packages_if_needed(self, source_dir: str, version: str | None = None) -> bool:
        """
        Patch nvidia- packages from poetry.lock on non-NVIDIA systems. This fixes 
        installation issues on platforms like macOS where nvidia- packages cannot 
        be installed. Since nvidia- packages are only useful with NVIDIA GPUs, 
        they can be safely removed when no NVIDIA GPU is detected.
        
        :param source_dir: Path to the dgenerate source directory
        :param version: Version string from SetupAnalyzer (unused but kept for compatibility)
        :return: True if successful or no patching needed, False if failed
        """
        try:
            # Detect GPU to determine if we need to patch nvidia- packages
            gpu_info = detect_gpu()
            
            if gpu_info.has_nvidia:
                self.log_callback("NVIDIA GPU detected, keeping nvidia- packages in poetry.lock")
                return True
            
            self.log_callback("No NVIDIA GPU detected, checking for nvidia- packages in poetry.lock")
            
            # Check if poetry.lock exists
            lock_path = os.path.join(source_dir, 'poetry', 'poetry.lock')
            if not os.path.exists(lock_path):
                self.log_callback(f"poetry/poetry.lock not found at: {lock_path}")
                return True  # Not an error, just no lockfile to patch
            
            # Read the lockfile content
            with open(lock_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Find nvidia- packages using regex patterns
            nvidia_packages = []
            
            # Pattern to match package entries that start with nvidia-
            # TOML format: [[package]]
            #              name = "nvidia-something"
            #              version = "..."
            #              ... (more fields until next [[package]] or end)
            
            # First, find all nvidia- package names
            nvidia_name_pattern = r'name\s*=\s*"(nvidia-[^"]*)"'
            nvidia_matches = re.findall(nvidia_name_pattern, content)
            
            if not nvidia_matches:
                self.log_callback("No nvidia- packages found in poetry.lock")
                return True
            
            # One name can have several [[package]] blocks (two versions of the
            # same library). re.sub removes every block for that name at once.
            nvidia_packages = list(dict.fromkeys(nvidia_matches))
            self.log_callback(f"Found nvidia- packages to remove: {', '.join(nvidia_packages)}")
            
            # Create a backup of the original file
            backup_path = lock_path + '.nvidia_backup'
            if not os.path.exists(backup_path):
                shutil.copy2(lock_path, backup_path)
                self.log_callback(f"Created backup at: {backup_path}")
            
            # Remove nvidia- package entries from the content
            patched_content = content
            
            # For each nvidia- package, remove every [[package]] entry with that name.
            removed_blocks = 0
            for nvidia_pkg in nvidia_packages:
                # This matches from [[package]] to the next [[package]] that contains our nvidia package name.
                # Uses negative lookahead to avoid matching nested brackets in files = [...] sections.
                package_pattern = rf'\[\[package\]\]\s*\n(?:(?!\[\[package\]\]).)*?name\s*=\s*"{re.escape(nvidia_pkg)}"(?:(?!\[\[package\]\]).)*?(?=\[\[package\]\]|\Z)'
                flags = re.MULTILINE | re.DOTALL
                blocks = re.findall(package_pattern, patched_content, flags=flags)
                if not blocks:
                    self.log_callback(f"✗ Failed to remove package entry for: {nvidia_pkg}")
                    continue

                old_len = len(patched_content)
                patched_content = re.sub(package_pattern, '', patched_content, flags=flags)
                removed_blocks += len(blocks)
                detail = f"{len(blocks)} package entries" if len(blocks) > 1 else "package entry"
                self.log_callback(
                    f"✓ Removed {detail} for: {nvidia_pkg} ({old_len - len(patched_content)} characters)")
            
            # Clean up any extra blank lines that might have been left
            patched_content = re.sub(r'\n\n\n+', '\n\n', patched_content)
            
            # Write the patched content back
            with open(lock_path, 'w', encoding='utf-8') as f:
                f.write(patched_content)
            
            self.log_callback(f"✓ Successfully removed {removed_blocks} nvidia- package entries from poetry.lock")
            return True
            
        except Exception as e:
            self.log_callback(f"Error patching nvidia- packages: {e}")
            self.log_callback(f"Traceback: {traceback.format_exc()}")
            return False
    
