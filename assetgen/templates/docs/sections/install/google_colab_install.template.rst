Google Colab Install
====================

The following cell entries will get you started in a Google Colab environment.

Make sure you select a GPU runtime for your notebook, such as the T4 runtime.


1.) Install virtualenv.

.. code-block:: bash

    !pip install virtualenv

2.) Create a virtual environment.

.. code-block:: bash

    !virtualenv .venv

3.) Install dgenerate, you must activate the virtual environment in the same cell.

.. code-block:: bash

    # Match the index to the notebook GPU.
    # CUDA 13.2+ uses the URL below. CUDA 13.0 through 13.1 uses
    # https://download.pytorch.org/whl/cu130
    # CUDA 12.6 through 12.9 uses https://download.pytorch.org/whl/cu126
    # Extras combine inside the brackets, for example dgenerate[ncnn,xllamacpp]==@VERSION
    # The xllamacpp extra installs the CPU PyPI wheel. A Colab GPU runtime needs
    # the CUDA xllamacpp reinstall from the Linux CUDA instructions.
    !source /content/.venv/bin/activate; pip install dgenerate==@VERSION --extra-index-url https://download.pytorch.org/whl/cu132

4.) Finally you can run dgenerate, you must prefix all calls to dgenerate with an activation of the virtual environment, as
the virtual environment is not preserved between cells.  For brevity, and as an example, just print the help text here.

.. code-block:: bash

    !source /content/.venv/bin/activate; dgenerate --help