Installing From Development Branches
====================================

You can also install dgenerate directly from git to try out versions in development.

In this instance, replace ``BRANCH_NAME`` with the branch you want to install from.

Note that the ``pip`` executable may be named ``pip3`` on some systems.

.. code-block:: bash

    # cuda

    pip install git+https://github.com/Teriks/dgenerate@BRANCH_NAME --extra-index-url https://download.pytorch.org/whl/cu132

    # ROCm

    pip install git+https://github.com/Teriks/dgenerate@BRANCH_NAME --extra-index-url https://download.pytorch.org/whl/rocm7.2/

    # With extras. quant is not an extra. These are:
    # ncnn, xllamacpp, bitsandbytes, console_ui_vulkan, console_ui_opengl, triton_windows
    # console_ui_opengl is Windows and Linux only. macOS uses Metal.
    # triton_windows is Windows only.
    # Any of those names combine inside the brackets.

    pip install "dgenerate[ncnn,console_ui_vulkan] @ git+https://github.com/Teriks/dgenerate@BRANCH_NAME" --extra-index-url https://download.pytorch.org/whl/cu132


``pipx install`` accepts the same package specifiers. Pass the index URL inside ``--pip-args``,
as shown in the install sections above. Both ``pip`` and ``pipx`` need ``git`` installed.