.. _network-installer:

Network Installer
=================

Each release on the `Releases Page <https://github.com/Teriks/dgenerate/releases>`_
includes a compiled installer for each platform. The file name ends with the release version:
``dgenerate-installer-win-@VERSION.exe``, ``dgenerate-installer-linux-@VERSION``, and
``dgenerate-installer-macos-@VERSION``. Running the binary with no arguments opens the
installer window.

The same binary installs and uninstalls from a terminal. ``--silent`` installs
without a window. Without it, ``--version`` or ``--branch`` opens the window with that
release or branch selected, and ``--extras`` has no effect. A silent install overwrites an
existing installation. ``--version`` and ``--branch`` cannot be used together.
``--uninstall`` removes the installation and does not open a window.

On Windows, for dgenerate 6.0.0 and newer, ``--msvc`` installs the current
Visual Studio Build Tools so ``torch.compile`` can find ``cl`` on CPU and Intel
XPU. Older releases do not offer that option. With ``--silent`` the installer
runs Microsoft's bootstrapper. Without ``--silent`` the window opens with that
option selected. The checkbox on the extras screen does the same thing, and it
starts selected when the installer detects an Intel XPU. A silent install still
runs Build Tools only when ``--msvc`` is passed.
dgenerate does not ship the compiler. The C++ workload is several GB.
Microsoft's installer stays hidden; Windows asks for administrator approval,
and continuing accepts Microsoft's license. An existing MSVC toolset is left
as it is.

``--version`` is a release tag from that page, including the leading ``v``.
``--branch`` is a branch name. With neither one, ``--silent`` installs
GitHub's latest stable release. Omit ``--extras`` and the installer chooses extras for the
detected GPU, including ``console_ui_vulkan`` when the downloaded source
defines that extra.

After the package is installed, the installer runs
``dgenerate --sub-command kernel-warmup`` with the new binary. That caches
the GGUF and ComfyUI quant kernels for this computer. A dgenerate version
that does not provide the subcommand skips the step.

.. code-block::

    # Windows
    .\dgenerate-installer-win-@VERSION.exe --silent --version v@VERSION

    # Linux. Mark the download executable once.
    chmod +x dgenerate-installer-linux-@VERSION
    ./dgenerate-installer-linux-@VERSION --silent --version v@VERSION

    # macOS. Also remove the quarantine attribute once, or macOS will not run it.
    xattr -d com.apple.quarantine dgenerate-installer-macos-@VERSION
    chmod +x dgenerate-installer-macos-@VERSION
    ./dgenerate-installer-macos-@VERSION --silent --version v@VERSION

    # a development branch
    .\dgenerate-installer-win-@VERSION.exe --silent --branch version_6.0.0

    # name the extras instead of accepting the GPU defaults
    .\dgenerate-installer-win-@VERSION.exe --silent --extras bitsandbytes xllamacpp console_ui_vulkan

    # also install the MSVC compiler used by torch.compile (Windows)
    .\dgenerate-installer-win-@VERSION.exe --silent --msvc

    # remove the installation
    .\dgenerate-installer-win-@VERSION.exe --uninstall

On Linux and macOS, use the file name for that platform, with ``./`` in front,
for the branch, extras, and uninstall commands above.
