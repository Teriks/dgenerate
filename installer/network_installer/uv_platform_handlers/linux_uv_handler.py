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
Linux-specific platform handler for the dgenerate installer.
"""

import inspect
import os
import re
import shutil
import subprocess
import tkinter as tk
import tkinter.ttk as ttk
from pathlib import Path

from .base_uv_handler import BasePlatformHandler

# Present in Tk when it was built with Xft, including the stripped
# python-build-standalone libraries. That project enables Xft for Linux
# (astral-sh/python-build-standalone#1485), which is the font rendering the
# system-library swap below was substituting for.
_TK_XFT_MARKER = b'XftFontOpen'

# libtk8.6.so* and the Tk 9 name python-build-standalone uses, libtcl9tk9.0.so*.
_BUNDLED_TK_LIBRARY = re.compile(r'^lib(?:tk\d+\.\d+|tcl\d+tk\d+\.\d+)\.so')


class LinuxPlatformHandler(BasePlatformHandler):
    """
    Linux-specific implementation of platform operations.
    """

    def _detect_package_manager(self) -> tuple[str, str]:
        """
        Detect the package manager and return install command template.
        
        :return: Tuple of (package_manager_name, install_command_template)
        """
        # Check for package managers in order of preference
        package_managers = [
            ('apt', 'sudo apt install -y {packages}', ['apt', 'apt-get']),
            ('dnf', 'sudo dnf install -y {packages}', ['dnf']),
            ('yum', 'sudo yum install -y {packages}', ['yum']),
            ('zypper', 'sudo zypper install -y {packages}', ['zypper']),
            ('pacman', 'sudo pacman -S --needed {packages}', ['pacman']),
            ('apk', 'sudo apk add {packages}', ['apk']),
            ('emerge', 'sudo emerge {packages}', ['emerge']),
            ('pkg', 'sudo pkg install {packages}', ['pkg']),
        ]

        for pm_name, cmd_template, executables in package_managers:
            for executable in executables:
                try:
                    result = subprocess.run(['which', executable],
                                            capture_output=True, text=True, timeout=5)
                    if result.returncode == 0:
                        return (pm_name, cmd_template)
                except (subprocess.TimeoutExpired, FileNotFoundError):
                    continue

        return ('unknown', 'sudo <package-manager> install tcl tk')

    def _get_tcl_tk_packages_for_distro(self, package_manager: str) -> str:
        """
        Get the appropriate Tcl/Tk package names for the detected package manager.
        
        :param package_manager: Detected package manager name
        :return: Space-separated package names
        """
        package_map = {
            'apt': 'libtcl8.6 libtk8.6',  # Debian/Ubuntu
            'dnf': 'tcl tk',  # Fedora/RHEL/CentOS/Rocky/Alma
            'yum': 'tcl tk',  # Older RHEL/CentOS
            'zypper': 'tcl tk',  # openSUSE/SLES
            'pacman': 'tcl tk',  # Arch/Manjaro
            'apk': 'tcl tk',  # Alpine Linux
            'emerge': 'dev-lang/tcl dev-lang/tk',  # Gentoo
            'pkg': 'tcl86 tk86',  # FreeBSD/OpenBSD/NetBSD
        }

        return package_map.get(package_manager, 'tcl tk')

    def _check_tcl_tk_installed(self) -> bool:
        """
        Check if Tcl/Tk runtime libraries are installed on the system.
        
        :return: True if Tcl/Tk libraries are found, False otherwise
        """
        system_lib_paths = [
            Path('/usr/lib/x86_64-linux-gnu'),  # Debian/Ubuntu x86_64
            Path('/usr/lib/aarch64-linux-gnu'),  # Debian/Ubuntu ARM64
            Path('/usr/lib64'),  # RedHat/CentOS/Fedora
            Path('/usr/lib'),  # Generic fallback
        ]

        # Look for any Tcl/Tk libraries
        for system_lib_path in system_lib_paths:
            if not system_lib_path.exists():
                continue

            tcl_libs = list(system_lib_path.rglob('libtcl*.so*'))
            tk_libs = list(system_lib_path.rglob('libtk*.so*'))

            if tcl_libs and tk_libs:
                self.log_callback(f"Found Tcl/Tk libraries in {system_lib_path}")
                return True

        return False

    def _prompt_for_tcl_tk_installation(self, is_gui: bool = False) -> bool:
        """
        Prompt user to install Tcl/Tk runtime libraries.
        
        :param is_gui: Whether this is being called from GUI or CLI
        :return: True to continue, False to abort
        """
        try:
            package_manager, cmd_template = self._detect_package_manager()
            packages = self._get_tcl_tk_packages_for_distro(package_manager)
            install_cmd = cmd_template.format(packages=packages)

            if package_manager == 'unknown':
                message = inspect.cleandoc(f"""
                    Tcl/Tk Runtime Libraries Not Found

                    For optimal tkinter font support, please install Tcl/Tk runtime libraries.

                    Could not detect your package manager. Please use the appropriate command for your distribution:

                    # Debian / Ubuntu / derivatives
                    sudo apt install -y libtcl8.6 libtk8.6

                    # Fedora / RHEL / CentOS / Rocky / Alma  
                    sudo dnf install -y tcl tk

                    # openSUSE / SLES
                    sudo zypper install -y tcl tk

                    # Arch / Manjaro
                    sudo pacman -S --needed tcl tk

                    # Alpine Linux
                    sudo apk add tcl tk

                    # Gentoo
                    sudo emerge dev-lang/tcl dev-lang/tk

                    # FreeBSD / OpenBSD / NetBSD
                    sudo pkg install tcl86 tk86

                    You can install these packages in another terminal and then continue.
                """)
            else:
                message = inspect.cleandoc(f"""
                    Tcl/Tk Runtime Libraries Not Found

                    For optimal tkinter font support, please install Tcl/Tk runtime libraries.

                    Detected system: {package_manager}
                    Install command:

                    {install_cmd}

                    You can run this command in another terminal and then continue the installation.
                """)

            if is_gui:
                # Show modal dialog for GUI
                return self._show_tcl_tk_dialog(message)
            else:
                # Show CLI prompt
                print("\n" + "=" * 60)
                print(message)
                print("=" * 60)

                while True:
                    response = input("\nContinue installation anyway? (y/N): ").strip().lower()
                    if response in ['y', 'yes']:
                        return True
                    elif response in ['n', 'no', '']:
                        return False
                    else:
                        print("Please enter 'y' for yes or 'n' for no.")

        except Exception as e:
            self.log_callback(f"Error prompting for Tcl/Tk installation: {e}")
            return True  # Continue on error

    def _show_tcl_tk_dialog(self, message: str) -> bool:
        """
        Show a modal dialog for Tcl/Tk installation prompt.
        
        :param message: Message to display
        :return: True to continue, False to abort
        """
        try:
            # Create a modal dialog
            dialog = tk.Toplevel()
            dialog.title("Tcl/Tk Runtime Libraries Required")
            dialog.resizable(False, False)
            dialog.grab_set()  # Make it modal

            # Center the dialog
            dialog.geometry("600x500")

            # Add the message
            text_widget = tk.Text(dialog, wrap=tk.WORD, padx=10, pady=10,
                                  height=25, width=70, state=tk.DISABLED)
            text_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

            # Enable text widget to insert content
            text_widget.config(state=tk.NORMAL)
            text_widget.insert(tk.END, message)
            text_widget.config(state=tk.DISABLED)

            # Add buttons
            button_frame = ttk.Frame(dialog)
            button_frame.pack(pady=10)

            result = {'continue': False}

            def on_continue():
                result['continue'] = True
                dialog.destroy()

            def on_cancel():
                result['continue'] = False
                dialog.destroy()

            ttk.Button(button_frame, text="Continue Anyway",
                       command=on_continue, width=15).pack(side=tk.LEFT, padx=5)
            ttk.Button(button_frame, text="Cancel Installation",
                       command=on_cancel, width=15).pack(side=tk.LEFT, padx=5)

            # Wait for user response
            dialog.wait_window()

            return result['continue']

        except Exception as e:
            self.log_callback(f"Error showing Tcl/Tk dialog: {e}")
            return True  # Continue on error

    @staticmethod
    def _tcl_tk_version_from_name(name: str) -> tuple[int, int] | None:
        """Parse ``(major, minor)`` from names like ``libtcl9.0.so.1`` / ``libtk8.6.so``."""
        match = re.search(r'libt(?:cl|k)(\d+)\.(\d+)', name)
        if not match:
            return None
        return int(match.group(1)), int(match.group(2))

    def _restore_uv_tcl_tk_backups(self, uv_lib_dir: Path) -> None:
        """Put UV's original Tcl/Tk shared libs back after a bad system symlink."""
        for backup in uv_lib_dir.rglob('libt*.so*.uv_backup'):
            original = Path(str(backup)[:-len('.uv_backup')])
            try:
                if original.exists() or original.is_symlink():
                    original.unlink()
                shutil.move(str(backup), str(original))
                self.log_callback(f"✓ Restored UV library from backup: {original.name}")
            except OSError as e:
                self.log_callback(f"Warning: Could not restore {backup.name}: {e}")

    def _tkinter_imports_cleanly(self) -> bool:
        """True when the install venv can load ``_tkinter`` without missing symbols."""
        python = self.get_venv_python()
        if not python.exists():
            return False
        try:
            result = subprocess.run(
                [str(python), '-c', 'import tkinter'],
                capture_output=True, text=True, timeout=60)
        except (subprocess.TimeoutExpired, OSError) as e:
            self.log_callback(f"Warning: Could not test tkinter import: {e}")
            return False
        if result.returncode == 0:
            return True
        detail = (result.stderr or result.stdout or '').strip()
        if detail:
            self.log_callback(f"tkinter import failed after Tcl/Tk symlink: {detail}")
        return False

    def _symlink_system_tcl_tk_libraries(self) -> bool:
        """
        Symlink system Tcl/Tk libraries over UV's copies when they are new enough.

        UV Python 3.14+ ships Tcl/Tk that export symbols such as ``Tcl_GetBool``
        (Tcl 8.7+/9). Replacing those with distro Tcl 8.6 breaks ``_tkinter``.
        Only symlink when the system libs are the same version or newer, then
        verify ``import tkinter`` and roll back on failure.
        """
        try:
            cpython_dir = self._get_python_install_dir_from_venv()
            if cpython_dir is None:
                uv_python_base = Path.home() / '.local' / 'share' / 'uv' / 'python'
                if not uv_python_base.exists():
                    self.log_callback(
                        "UV Python base directory not found, skipping Tcl/Tk symlinking")
                    return True
                cpython_dirs = list(uv_python_base.rglob('cpython-*-linux-*-gnu'))
                if not cpython_dirs:
                    self.log_callback(
                        "No UV Python installations found, skipping Tcl/Tk symlinking")
                    return True
                cpython_dir = max(cpython_dirs, key=lambda p: p.stat().st_mtime)

            uv_lib_dir = cpython_dir / 'lib'
            self.log_callback(f"Found UV Python installation: {cpython_dir}")
            self.log_callback(f"UV library directory: {uv_lib_dir}")

            if not uv_lib_dir.exists():
                self.log_callback("UV Python lib directory not found")
                return True

            system_lib_paths = [
                Path('/usr/lib/x86_64-linux-gnu'),
                Path('/usr/lib/aarch64-linux-gnu'),
                Path('/usr/lib64'),
                Path('/usr/lib'),
            ]

            self.log_callback("Searching for Tcl/Tk libraries to symlink...")
            uv_libs = [
                path for path in (
                    list(uv_lib_dir.rglob('libtcl*.so*'))
                    + list(uv_lib_dir.rglob('libtk*.so*'))
                )
                if '.uv_backup' not in path.name
            ]
            if not uv_libs:
                self.log_callback("No Tcl/Tk libraries found in UV Python installation")
                return True

            self.log_callback(
                f"Found {len(uv_libs)} UV Tcl/Tk libraries to potentially replace")
            replaced = []

            for uv_lib_file in uv_libs:
                lib_name = uv_lib_file.name
                uv_version = self._tcl_tk_version_from_name(lib_name)
                self.log_callback(f"Processing UV library: {lib_name}")

                # libtcl9tk9.0.so is the Tk library, not a Tcl runtime. Its
                # name does not parse as a Tcl version, so the age check below
                # would not stop a system libtcl from replacing it.
                if _BUNDLED_TK_LIBRARY.match(lib_name) and lib_name.startswith('libtcl'):
                    self.log_callback(
                        f"  Skipping {lib_name}: bundled Tk library")
                    continue

                system_lib_found = None
                for system_lib_path in system_lib_paths:
                    if not system_lib_path.exists():
                        continue

                    exact = system_lib_path / lib_name
                    if exact.exists():
                        system_lib_found = exact
                        break

                    if lib_name.startswith('libtcl'):
                        pattern = 'libtcl*.so*'
                    elif lib_name.startswith('libtk'):
                        pattern = 'libtk*.so*'
                    else:
                        continue

                    matching = list(system_lib_path.rglob(pattern))
                    if matching:
                        # Prefer the newest system soname when several exist.
                        matching.sort(
                            key=lambda p: self._tcl_tk_version_from_name(p.name) or (0, 0),
                            reverse=True)
                        system_lib_found = matching[0]
                        self.log_callback(
                            f"  Found system library candidate: {system_lib_found}")
                        break

                if system_lib_found is None:
                    self.log_callback(
                        f"  No compatible system library found for {lib_name}")
                    continue

                system_version = self._tcl_tk_version_from_name(system_lib_found.name)
                if uv_version and system_version and system_version < uv_version:
                    self.log_callback(
                        f"  Skipping {lib_name}: system "
                        f"{system_version[0]}.{system_version[1]} is older than UV "
                        f"{uv_version[0]}.{uv_version[1]} "
                        f"(would break _tkinter, e.g. missing Tcl_GetBool)")
                    continue

                try:
                    backup_path = Path(str(uv_lib_file) + '.uv_backup')
                    if not backup_path.exists():
                        shutil.move(str(uv_lib_file), str(backup_path))
                        self.log_callback(f"✓ Backed up UV library: {lib_name}")

                    if uv_lib_file.exists() or uv_lib_file.is_symlink():
                        uv_lib_file.unlink()

                    uv_lib_file.symlink_to(system_lib_found)
                    self.log_callback(f"✓ Symlinked {lib_name} -> {system_lib_found}")
                    replaced.append(uv_lib_file)
                except OSError as e:
                    self.log_callback(f"Warning: Could not symlink {lib_name}: {e}")

            if not replaced:
                self.log_callback(
                    "Note: Kept UV bundled Tcl/Tk "
                    "(no newer-or-equal system libraries to symlink)")
                return True

            if not self._tkinter_imports_cleanly():
                self.log_callback(
                    "System Tcl/Tk symlinks broke tkinter; restoring UV libraries")
                self._restore_uv_tcl_tk_backups(uv_lib_dir)
                if self._tkinter_imports_cleanly():
                    self.log_callback("✓ Restored working UV Tcl/Tk libraries")
                else:
                    self.log_callback(
                        "Warning: tkinter still fails after restore; "
                        "reinstall the UV Python or install matching system Tcl/Tk")
                return True

            self.log_callback(
                "✓ System Tcl/Tk libraries symlinked for better font support")
            return True

        except Exception as e:
            self.log_callback(f"Error symlinking Tcl/Tk libraries: {e}")
            return False

    def _fix_init_tcl_file(self) -> bool:
        """
        Fix the init.tcl file in UV Python installation by commenting out
        'package require -exact Tcl' lines that cause issues when symlinking
        system Tcl binaries.
        
        :return: True if successful, False otherwise
        """
        try:
            if not self.venv_dir.exists():
                self.log_callback("Virtual environment directory not found, skipping init.tcl fix")
                return True

            # Find the Python installation directory used by this venv
            python_install_dir = self._get_python_install_dir_from_venv()
            
            if not python_install_dir:
                self.log_callback("Could not determine Python installation directory from venv, skipping init.tcl fix")
                return True

            self.log_callback(f"Found Python installation directory: {python_install_dir}")

            # Look for init.tcl in the tcl directory structure
            # Pattern: {python_install_dir}/lib/tcl8.6/init.tcl
            lib_dir = python_install_dir / 'lib'
            if not lib_dir.exists():
                self.log_callback(f"Python lib directory not found: {lib_dir}")
                return True

            tcl_dirs = list(lib_dir.glob('tcl*'))
            init_tcl_files_fixed = 0
            
            for tcl_dir in tcl_dirs:
                init_tcl_path = tcl_dir / 'init.tcl'
                
                if init_tcl_path.exists():
                    self.log_callback(f"Found init.tcl: {init_tcl_path}")
                    
                    try:
                        # Read the current content
                        with open(init_tcl_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                        
                        # Pattern to match 'package require -exact Tcl X.Y.Z' lines
                        # This will match any version number
                        pattern = r'^(\s*)(package\s+require\s+-exact\s+Tcl\s+[\d\.]+)(.*)$'
                        lines = content.split('\n')
                        modified = False
                        
                        for i, line in enumerate(lines):
                            match = re.match(pattern, line)
                            if match:
                                # Comment out the line
                                indent, package_line, rest = match.groups()
                                lines[i] = f"{indent}# {package_line}{rest} # Commented out by dgenerate installer"
                                modified = True
                                self.log_callback(f"  Commented out line: {package_line.strip()}")
                        
                        if modified:
                            # Create backup before modifying
                            backup_path = init_tcl_path.with_suffix('.tcl.dgenerate_backup')
                            if not backup_path.exists():
                                shutil.copy2(init_tcl_path, backup_path)
                                self.log_callback(f"  Created backup: {backup_path}")
                            
                            # Write the modified content back
                            with open(init_tcl_path, 'w', encoding='utf-8') as f:
                                f.write('\n'.join(lines))
                            
                            self.log_callback(f"✓ Fixed init.tcl: {init_tcl_path}")
                            init_tcl_files_fixed += 1
                        else:
                            self.log_callback(f"  No 'package require -exact Tcl' lines found in {init_tcl_path}")
                    
                    except Exception as e:
                        self.log_callback(f"Warning: Could not modify {init_tcl_path}: {e}")
                
                else:
                    self.log_callback(f"init.tcl not found in {tcl_dir}")

            if init_tcl_files_fixed > 0:
                self.log_callback(f"✓ Fixed {init_tcl_files_fixed} init.tcl file(s) for better Tcl/Tk compatibility")
            else:
                self.log_callback("No init.tcl files found that needed fixing")

            return True

        except Exception as e:
            self.log_callback(f"Error fixing init.tcl files: {e}")
            return False

    def _is_using_system_python(self) -> bool:
        """
        Check if the virtual environment is using system Python instead of UV-managed Python.
        
        :return: True if using system Python, False if using UV-managed Python
        """
        try:
            # Read pyvenv.cfg to get the home directory
            pyvenv_cfg = self.venv_dir / 'pyvenv.cfg'
            if not pyvenv_cfg.exists():
                self.log_callback(f"pyvenv.cfg not found: {pyvenv_cfg}")
                return False
                
            with open(pyvenv_cfg, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('home = '):
                        home_path = line.strip().split(' = ', 1)[1]
                        # System Python typically lives in /usr/bin, /usr/local/bin, etc.
                        # UV-managed Python lives in ~/.local/share/uv/python/...
                        system_paths = ['/usr/bin', '/usr/local/bin', '/bin']
                        is_system = any(home_path.startswith(sys_path) for sys_path in system_paths)
                        self.log_callback(f"Python home path: {home_path}, using system Python: {is_system}")
                        return is_system
            
            self.log_callback("No 'home = ' line found in pyvenv.cfg")
            return False
            
        except Exception as e:
            self.log_callback(f"Error checking Python type: {e}")
            return False

    def _get_python_install_dir_from_venv(self) -> Path | None:
        """
        Get the Python installation directory used by the current venv.
        
        :return: Path to the Python installation directory or None if not found
        """
        try:
            # Read pyvenv.cfg to get the home directory
            pyvenv_cfg = self.venv_dir / 'pyvenv.cfg'
            if not pyvenv_cfg.exists():
                self.log_callback(f"pyvenv.cfg not found: {pyvenv_cfg}")
                return None
                
            with open(pyvenv_cfg, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('home = '):
                        home_path = line.strip().split(' = ', 1)[1]
                        # The home path points to the bin directory, we need the parent
                        # Example: /home/user/.local/share/uv/python/cpython-3.13.7-linux-x86_64-gnu/bin
                        python_install_dir = Path(home_path).parent
                        self.log_callback(f"Found Python installation from pyvenv.cfg: {python_install_dir}")
                        return python_install_dir
            
            self.log_callback("No 'home = ' line found in pyvenv.cfg")
            return None
            
        except Exception as e:
            self.log_callback(f"Error reading pyvenv.cfg: {e}")
            return None

    def _find_system_tcl_tk_libraries(self) -> list[tuple[Path, Path]]:
        """
        Find system Tcl/Tk libraries that can be symlinked.
        
        :return: List of (system_lib_path, venv_lib_path) tuples
        """
        system_lib_paths = [
            Path('/usr/lib/x86_64-linux-gnu'),  # Debian/Ubuntu x86_64
            Path('/usr/lib/aarch64-linux-gnu'),  # Debian/Ubuntu ARM64  
            Path('/usr/lib64'),  # RedHat/CentOS/Fedora
            Path('/usr/lib'),  # Generic fallback
        ]

        library_pairs = []
        venv_lib_dir = self.venv_dir / 'lib'

        for system_lib_path in system_lib_paths:
            if not system_lib_path.exists():
                continue

            # Check for Tcl/Tk libraries
            tcl_tk_files = [
                'libtcl8.6.so', 'libtk8.6.so',
                'libtcl8.7.so', 'libtk8.7.so',
                'libtcl8.8.so', 'libtk8.8.so',
            ]

            for lib_file in tcl_tk_files:
                system_lib = system_lib_path / lib_file
                venv_lib = venv_lib_dir / lib_file

                if system_lib.exists() and venv_lib.exists():
                    library_pairs.append((system_lib, venv_lib))

        return library_pairs

    @staticmethod
    def _elf_contains_xft(path: Path) -> bool | None:
        """
        Whether an ELF file references Xft.

        :return: True or False for an ELF file, None when path is not ELF
        """
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if not data.startswith(b'\x7fELF'):
            return None
        return _TK_XFT_MARKER in data

    def _bundled_tk_has_xft(self) -> bool:
        """
        True when this venv's uv CPython shipped Tk with Xft.

        A previous install may have replaced those libraries with system
        symlinks. The ``.uv_backup`` files are the original uv libraries, so
        they are what decide whether the workaround is still required.
        """
        install_dir = self._get_python_install_dir_from_venv()
        if install_dir is None:
            return False
        lib_dir = install_dir / 'lib'
        if not lib_dir.is_dir():
            return False

        tk_libraries = [
            path for path in lib_dir.rglob('libt*.so*')
            if 'stub' not in path.name and _BUNDLED_TK_LIBRARY.match(path.name)
        ]
        backups = [path for path in tk_libraries if '.uv_backup' in path.name]
        if backups:
            candidates = backups
        else:
            candidates = [
                path for path in tk_libraries if '.uv_backup' not in path.name
            ]

        flags = []
        seen = set()
        for path in candidates:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            found = self._elf_contains_xft(resolved)
            if found is None:
                continue
            flags.append(found)
        return bool(flags) and all(flags)

    def _restore_init_tcl_backups(self) -> None:
        """Put back init.tcl files edited by an earlier system-Tcl workaround."""
        install_dir = self._get_python_install_dir_from_venv()
        if install_dir is None:
            return
        lib_dir = install_dir / 'lib'
        if not lib_dir.is_dir():
            return
        for backup in lib_dir.glob('tcl*/init.tcl.dgenerate_backup'):
            original = backup.with_name('init.tcl')
            try:
                shutil.copy2(backup, original)
                self.log_callback(f"✓ Restored {original} from installer backup")
            except OSError as e:
                self.log_callback(f"Warning: Could not restore {original}: {e}")

    def _retire_system_tcl_tk_workaround(self) -> None:
        """Undo a previous system Tcl/Tk swap now that bundled Tk has Xft."""
        install_dir = self._get_python_install_dir_from_venv()
        if install_dir is not None:
            self._restore_uv_tcl_tk_backups(install_dir / 'lib')
        self._restore_init_tcl_backups()

    def apply_source_patches(self, source_dir: str, version: str | None = None) -> bool:
        """
        Apply Linux-specific patches.

        Managed CPython builds that link Tk with Xft already render
        antialiased fonts, so the system Tcl/Tk library swap and init.tcl
        edit from issue #63 are skipped for them. Older uv Pythons that
        still ship classic X11 fonts keep that workaround.

        :param source_dir: Path to the dgenerate source directory
        :param version: Optional version string from SetupAnalyzer
        :return: True if successful, False if failed
        """
        # Apply base patches first (including CUDA specifier patching)
        if not super().apply_source_patches(source_dir, version):
            return False
        try:
            # Check if we're using system Python
            if self._is_using_system_python():
                self.log_callback("Using system Python - skipping Tcl/Tk patches to avoid modifying system files")
                return True

            if self._bundled_tk_has_xft():
                self.log_callback(
                    "This Python's Tk includes Xft antialiased fonts; "
                    "skipping the system Tcl/Tk library workaround")
                self._retire_system_tcl_tk_workaround()
                return True

            # Check if Tcl/Tk runtime libraries are installed
            self.log_callback("Checking for system Tcl/Tk runtime libraries...")
            if not self._check_tcl_tk_installed():
                self.log_callback("Tcl/Tk runtime libraries not found on system")

                # Determine if this is a GUI installation by checking if we have a tkinter root
                is_gui = False
                try:
                    is_gui = tk._default_root is not None
                except:
                    pass

                # Prompt user to install Tcl/Tk libraries
                if not self._prompt_for_tcl_tk_installation(is_gui=is_gui):
                    self.log_callback("User cancelled installation due to missing Tcl/Tk libraries")
                    return False

                self.log_callback("Continuing installation without Tcl/Tk symlinking...")
                return True

            # Apply Tcl/Tk library symlinking for better font support
            self.log_callback("Setting up system Tcl/Tk integration for better font support...")
            if not self._symlink_system_tcl_tk_libraries():
                self.log_callback("Warning: Failed to symlink system Tcl/Tk libraries")
                # Don't fail the installation for this - it's an enhancement

            # Fix init.tcl files to avoid version conflicts with system Tcl binaries
            self.log_callback("Fixing init.tcl files for Tcl/Tk compatibility...")
            if not self._fix_init_tcl_file():
                self.log_callback("Warning: Failed to fix init.tcl files")
                # Don't fail the installation for this - it's an enhancement

            return True

        except Exception as e:
            self.log_callback(f"Error applying Linux patches: {e}")
            return False

    def add_scripts_to_path(self) -> bool:
        """
        Add only the bin directory (with stub scripts) to the system PATH.
        This avoids exposing the entire venv and potential Python conflicts.
        
        :return: True if successful, False otherwise
        """
        try:
            # First create stub scripts in the bin directory
            if not self.create_stub_scripts():
                self.log_callback("Failed to create stub scripts")
                return False

            bin_dir_str = str(self.bin_dir)
            self.log_callback(f"Adding {bin_dir_str} to system PATH...")

            # Get the shell profile file
            shell_profile = self._get_shell_profile()
            if not shell_profile:
                self.log_callback("Could not determine shell profile file")
                return False

            # Check if already in PATH
            current_path = os.environ.get('PATH', '')
            if bin_dir_str in current_path:
                self.log_callback(f"✓ Directory {bin_dir_str} already in PATH")
                return True

            # Add to shell profile with comment for easy identification
            comment_line = '# Added by dgenerate network installer'
            export_line = f'export PATH="{bin_dir_str}:$PATH"'

            with open(shell_profile, 'a', encoding='utf-8') as f:
                f.write(f'\n{comment_line}\n{export_line}\n')

            self.log_callback(f"✓ Added {bin_dir_str} to {shell_profile}")
            self.log_callback("  Please restart your terminal or run 'source ~/.bashrc' to use dgenerate")

            return True

        except Exception as e:
            self.log_callback(f"Error modifying Linux PATH: {e}")
            return False

    def create_stub_scripts(self) -> bool:
        """
        Create Linux-specific stub scripts.
        Note: Only dgenerate is copied directly, not stubbed.
        """
        try:
            # Create bin directory
            self.bin_dir.mkdir(parents=True, exist_ok=True)

            # No stub scripts needed - dgenerate is copied directly 
            # and modified to handle environment setup
            self.log_callback("✓ Linux bin directory created (no stub scripts needed)")
            return True

        except Exception as e:
            self.log_callback(f"Error creating Linux bin directory: {e}")
            return False

    def _copy_windowed_stub(self) -> bool:
        """
        Skip copying windowed stub on Linux.
        Linux uses Terminal=false in .desktop files instead of a windowed stub.
        
        :return: True (always succeeds since no action is needed)
        """
        self.log_callback("✓ Skipping windowed stub copy on Linux (not needed - using Terminal=false in .desktop files)")
        
        # Still copy icon files for desktop shortcuts
        if not self._copy_icons():
            self.log_callback("Warning: Failed to copy desktop shortcut icons")

        # Copy icon files for file associations
        if not self._copy_file_association_icon():
            self.log_callback("Warning: Failed to copy file association icons")

        return True

    def create_desktop_shortcut(self) -> bool:
        """
        Create desktop shortcut for dgenerate using the regular dgenerate executable.
        Linux supports Terminal=false in .desktop files, so no windowed stub is needed.
        
        :return: True if successful, False otherwise
        """
        try:
            # Get desktop path
            desktop = Path.home() / 'Desktop'

            # Check if Desktop directory exists (may not exist in Docker containers)
            if not desktop.exists():
                self.log_callback("Desktop directory not found, skipping desktop shortcut creation")
                return True

            # Get regular dgenerate executable path from bin directory
            dgenerate_exe = self.bin_dir / "dgenerate"
            if not dgenerate_exe.exists():
                self.log_callback("dgenerate executable not found in bin directory, cannot create shortcut")
                return False

            # Get icon path
            icon_path = self.install_base / "icon.png"
            if not icon_path.exists():
                self.log_callback("icon.png not found, using default icon")
                icon_line = ""
            else:
                icon_line = f"Icon={icon_path}"

            # Create .desktop file
            shortcut_path = desktop / "Dgenerate Console.desktop"

            # Create the desktop entry content using regular dgenerate executable
            # Use bash -i -c to load .bashrc for environment variables (tokens, etc.)
            # Terminal=false prevents terminal window from appearing
            desktop_entry = inspect.cleandoc(f"""
                [Desktop Entry]
                Version=1.0
                Type=Application
                Name=Dgenerate Console
                Comment=Launch Dgenerate Console
                Exec=bash -i -c '{dgenerate_exe} --console'
                Path={Path.home()}
                Terminal=false
                Categories=Development;
                {icon_line}
            """)

            # Write the desktop entry file
            with open(shortcut_path, 'w', encoding='utf-8') as f:
                f.write(desktop_entry)

            # Make it executable
            shortcut_path.chmod(0o755)

            self.log_callback(f"✓ Created Linux desktop shortcut: {shortcut_path}")
            return True

        except Exception as e:
            self.log_callback(f"Error creating Linux desktop shortcut: {e}")
            return False

    def create_file_associations(self) -> bool:
        """
        Create file associations for .dgen files.
        
        :return: True if successful, False otherwise
        """
        try:
            # Get dgenerate executable path for console UI
            dgenerate_exe = self.bin_dir / "dgenerate"
            if not dgenerate_exe.exists():
                self.log_callback(
                    "dgenerate executable not found in bin directory, cannot create file associations")
                return False

            self.log_callback("Creating Linux file associations for .dgen files...")

            # Create MIME type association
            mime_dir = Path.home() / '.local' / 'share' / 'mime' / 'packages'
            mime_dir.mkdir(parents=True, exist_ok=True)

            mime_file = mime_dir / 'dgenerate.xml'

            mime_content = inspect.cleandoc(f"""
                <?xml version="1.0" encoding="UTF-8"?>
                <mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
                  <mime-type type="application/x-dgenerate-config">
                    <comment>dgenerate Configuration File</comment>
                    <glob pattern="*.dgen"/>
                  </mime-type>
                </mime-info>
            """)

            with open(mime_file, 'w', encoding='utf-8') as f:
                f.write(mime_content)

            # Create desktop entry for the application
            apps_dir = Path.home() / '.local' / 'share' / 'applications'
            apps_dir.mkdir(parents=True, exist_ok=True)

            app_file = apps_dir / 'dgenerate.desktop'

            # Check for config icon
            config_icon_path = self.install_base / 'config_icon.png'
            icon_line = f"Icon={config_icon_path}\n" if config_icon_path.exists() else ""

            app_content = inspect.cleandoc(f"""
                [Desktop Entry]
                Version=1.0
                Type=Application
                Name=dgenerate
                Comment=dgenerate Script Editor
                Exec=bash -i -c '{dgenerate_exe} --console %f'
                {icon_line}Terminal=false
                Categories=Development;
                MimeType=application/x-dgenerate-config;
            """)

            with open(app_file, 'w', encoding='utf-8') as f:
                f.write(app_content)

            # Update MIME database
            try:
                subprocess.run(['update-mime-database', str(Path.home() / '.local' / 'share' / 'mime')],
                               capture_output=True, text=True, timeout=30)
                self.log_callback("Updated MIME database")
            except (subprocess.TimeoutExpired, FileNotFoundError):
                self.log_callback("Warning: Could not update MIME database (update-mime-database not found)")

            # Update desktop database
            try:
                subprocess.run(['update-desktop-database', str(Path.home() / '.local' / 'share' / 'applications')],
                               capture_output=True, text=True, timeout=30)
                self.log_callback("Updated desktop database")
            except (subprocess.TimeoutExpired, FileNotFoundError):
                self.log_callback("Warning: Could not update desktop database (update-desktop-database not found)")

            self.log_callback("✓ Linux file associations created successfully")
            return True

        except Exception as e:
            self.log_callback(f"Error creating Linux file associations: {e}")
            return False

    def _remove_from_path(self):
        """Remove from Linux PATH by modifying shell profile."""
        try:
            bin_dir_str = str(self.bin_dir)

            # Common shell profile files
            profile_files = [
                Path.home() / '.bashrc',
                Path.home() / '.zshrc',
                Path.home() / '.profile',
            ]

            comment_line = '# Added by dgenerate network installer'
            export_line = f'export PATH="{bin_dir_str}:$PATH"'

            for profile_file in profile_files:
                if profile_file.exists():
                    try:
                        # Read current content
                        content = profile_file.read_text()

                        # Remove our lines
                        lines = content.split('\n')
                        new_lines = []
                        skip_next = False

                        for line in lines:
                            if line.strip() == comment_line:
                                skip_next = True
                                continue
                            elif skip_next and line.strip() == export_line:
                                skip_next = False
                                continue
                            elif line.strip() == export_line:
                                continue
                            else:
                                new_lines.append(line)
                                skip_next = False

                        # Write back the content
                        profile_file.write_text('\n'.join(new_lines))
                        self.log_callback(f"Removed PATH export from {profile_file}")

                    except Exception as e:
                        self.log_callback(f"Warning: Could not modify {profile_file}: {e}")

        except Exception as e:
            self.log_callback(f"Error removing from Linux PATH: {e}")

    def _remove_desktop_shortcuts(self):
        """Remove desktop shortcuts."""
        try:
            # Get desktop path
            desktop = Path.home() / 'Desktop'

            # Remove .desktop file
            shortcut_path = desktop / "Dgenerate Console.desktop"
            if shortcut_path.exists():
                shortcut_path.unlink()
                self.log_callback(f"Removed Linux desktop shortcut: {shortcut_path}")

            # Also check for old shortcut name
            old_shortcut_path = desktop / "dgenerate.desktop"
            if old_shortcut_path.exists():
                old_shortcut_path.unlink()
                self.log_callback(f"Removed old Linux desktop shortcut: {old_shortcut_path}")

        except Exception as e:
            self.log_callback(f"Error removing Linux desktop shortcuts: {e}")

    def _remove_file_associations(self):
        """Remove Linux file associations."""
        try:
            self.log_callback("Removing Linux file associations...")

            # Remove MIME type file
            mime_file = Path.home() / '.local' / 'share' / 'mime' / 'packages' / 'dgenerate.xml'
            if mime_file.exists():
                mime_file.unlink()
                self.log_callback("Removed MIME type file")

            # Remove desktop entry
            app_file = Path.home() / '.local' / 'share' / 'applications' / 'dgenerate.desktop'
            if app_file.exists():
                app_file.unlink()
                self.log_callback("Removed desktop entry")

            # Update MIME database
            try:
                subprocess.run(['update-mime-database', str(Path.home() / '.local' / 'share' / 'mime')],
                               capture_output=True, text=True, timeout=30)
                self.log_callback("Updated MIME database")
            except (subprocess.TimeoutExpired, FileNotFoundError):
                self.log_callback("Warning: Could not update MIME database")

            # Update desktop database
            try:
                subprocess.run(['update-desktop-database', str(Path.home() / '.local' / 'share' / 'applications')],
                               capture_output=True, text=True, timeout=30)
                self.log_callback("Updated desktop database")
            except (subprocess.TimeoutExpired, FileNotFoundError):
                self.log_callback("Warning: Could not update desktop database")

            self.log_callback("✓ Linux file associations removed successfully")

        except Exception as e:
            self.log_callback(f"Error removing Linux file associations: {e}")

    def _get_shell_profile(self) -> Path | None:
        """Get the appropriate shell profile file for Linux."""
        home = Path.home()

        # Check for different shell profiles
        profiles = [
            home / '.bashrc',  # Most common on Linux
            home / '.bash_profile',
            home / '.zshrc',
            home / '.profile'
        ]

        for profile in profiles:
            if profile.exists():
                return profile

        # Default to .bashrc if none exist (most common on Linux)
        return home / '.bashrc'

    def _verify_path_update(self):
        """Verify that the PATH was actually updated."""
        try:
            # For Linux, check if the export line exists in the shell profile
            shell_profile = self._get_shell_profile()
            if shell_profile and shell_profile.exists():
                content = shell_profile.read_text()
                bin_dir_str = str(self.bin_dir)
                export_line = f'export PATH="{bin_dir_str}:$PATH"'

                if export_line in content:
                    self.log_callback("✓ PATH verification successful - dgenerate is now available globally")
                    self.log_callback("  Note: You may need to restart your terminal or run 'source ~/.bashrc'")
                else:
                    self.log_callback("Warning: PATH verification failed - dgenerate may not be available globally")
            else:
                self.log_callback("Warning: Could not verify PATH update")

        except Exception as e:
            self.log_callback(f"Warning: Could not verify PATH update: {e}")
