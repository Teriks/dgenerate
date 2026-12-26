MacOS Install (Apple Silicon Only)
==================================

MacOS on Apple Silicon (arm64) is experimentally supported.

The macOS package does not install Ultralytics. ``yolo``, ``yolo-sam``,
``u-sam``, and ADetailer detection need that package. Install
``ultralytics`` yourself if you want those processors.

You can install using the MacOS installer provided with each release on the
`Releases Page <https://github.com/Teriks/dgenerate/releases>`_. Running
``dgenerate-installer-macos-@VERSION`` with no arguments opens the window. The
command line is described under :ref:`network-installer`. You can also install
manually with pipx, (or pip if you want) as described below.

Rendering can be performed in CPU only mode, and with hardware acceleration using ``--device mps`` (Metal Performance Shaders).

The default device on MacOS is ``mps`` unless specified otherwise.

dgenerate requires Python >=3.11.5, except 3.14.1, and older than 3.15.

You can install on MacOS by first installing python from the universal ``pkg`` installer
located at: https://www.python.org/downloads/release/python-31410/

It is also possible to install Python using `homebrew <https://brew.sh/>`_, though tkinter is
not included. The Console UI needs it, so also install the ``python-tk`` formula for the same
Python version, for example ``brew install python-tk@3.14``.

Once you have done so, you can install using ``pipx`` (recommended), or create a virtual
environment in a directory of your choosing and install ``dgenerate`` into it.

Do not specify any ``--extra-index-url`` to ``pip``, it is not necessary on MacOS.

When using SDXL on MacOS with ``--dtype float16``, you might need to specify
``--vae "AutoencoderKL;model=madebyollin/sdxl-vae-fp16-fix"`` if your images
are rendering solid black.

MacOS pipx install
------------------

Installing with ``pipx`` allows you to easily install ``dgenerate`` and
have it available globally from the command line without installing
global python site packages.

.. code-block:: bash

    #!/usr/bin/env bash

    # install pipx

    pip3 install pipx
    pipx ensurepath

    # install dgenerate into an isolated
    # environment with pipx

    # possible dgenerate package extras:

    # * ncnn
    # * xllamacpp (llama prompt upscaler, assistant sub-command, and Console UI Assistant; the PyPI wheel is the Metal build on macOS)
    # * bitsandbytes (the wheel needs macOS 14 or newer)
    # * console_ui_vulkan (optional. Metal is the macOS preview and does not
    #   need an extra. Set DGENERATE_CONSOLE_UI_METAL=0 and
    #   DGENERATE_CONSOLE_UI_VULKAN=1 to use Vulkan. Needs MoltenVK / a Vulkan loader)
    #
    # Extras combine inside the brackets. Leave out any you do not want.

    pipx install dgenerate==@VERSION

    # or with extras

    pipx install "dgenerate[ncnn,xllamacpp,console_ui_vulkan]==@VERSION"

    # open a new terminal or logout & login

    # launch the Console UI to test the install.
    # tkinter will be available when you install
    # python using the pkg installer from python's
    # official website

    dgenerate --console

    # or generate images

    dgenerate sd2-community/stable-diffusion-2-1 \
    --prompts "an astronaut riding a horse" \
    --output-path output \
    --inference-steps 40 \
    --guidance-scales 10


If you want to upgrade dgenerate, uninstall it first and then install the new version with ``pipx``.

.. code-block:: bash

    pipx uninstall dgenerate
    pipx install dgenerate==@VERSION


MacOS venv install
------------------

You can also manually install into a virtual environment
of your own creation.

.. code-block:: bash

    #!/usr/bin/env bash

    # create the environment

    python3 -m venv .venv

    # you must activate this environment
    # every time you want to use dgenerate
    # with this install method

    source .venv/bin/activate

    # install dgenerate into an isolated environment

    # possible dgenerate package extras:

    # * ncnn
    # * xllamacpp (llama prompt upscaler, assistant sub-command, and Console UI Assistant; the PyPI wheel is the Metal build on macOS)
    # * bitsandbytes (the wheel needs macOS 14 or newer)
    # * console_ui_vulkan (optional. Metal is the macOS preview and does not
    #   need an extra. Set DGENERATE_CONSOLE_UI_METAL=0 and
    #   DGENERATE_CONSOLE_UI_VULKAN=1 to use Vulkan. Needs MoltenVK / a Vulkan loader)
    #
    # Extras combine inside the brackets. Leave out any you do not want.

    pip3 install dgenerate==@VERSION

    # or with extras

    pip3 install "dgenerate[ncnn,xllamacpp,console_ui_vulkan]==@VERSION"

    # launch the Console UI to test the install.
    # tkinter will be available when you install
    # python using the pkg installer from python's
    # official website

    dgenerate --console

    # or generate images

    dgenerate sd2-community/stable-diffusion-2-1 \
    --prompts "an astronaut riding a horse" \
    --output-path output \
    --inference-steps 40 \
    --guidance-scales 10
