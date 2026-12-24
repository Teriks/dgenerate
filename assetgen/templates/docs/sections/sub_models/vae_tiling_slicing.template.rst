VAE Tiling and Slicing
======================

You can use ``--vae-tiling`` and ``--vae-slicing`` to generate huge images without running
your GPU out of memory. Note that if you are using ``--control-nets`` you may still be memory
limited by the size of the image being processed by the ControlNet, and may still run into
memory issues with large image inputs.

``--vae-tiling`` is rejected for video model types, which always tile the video VAE.

When ``--vae-tiling`` is used, the VAE will split the input tensor into tiles to
compute decoding and encoding in several steps. This is useful for saving a large amount of
memory and to allow processing larger images.

When ``--vae-slicing`` is used, the VAE will split the input tensor in slices to
compute decoding in several steps. This is useful to save some memory, especially
when ``--batch-size`` is greater than 1.

.. code-block:: bash

    #!/usr/bin/env bash

    # Here is an SDXL example of high resolution image generation utilizing VAE tiling/slicing

    dgenerate stabilityai/stable-diffusion-xl-base-1.0 --model-type sdxl \
    --variant fp16 --dtype float16 \
    --vae "AutoencoderKL;model=madebyollin/sdxl-vae-fp16-fix" \
    --vae-tiling \
    --vae-slicing \
    --sdxl-refiner stabilityai/stable-diffusion-xl-refiner-1.0 \
    --sdxl-high-noise-fractions 0.8 \
    --inference-steps 30 \
    --guidance-scales 8 \
    --output-size 2048 \
    --sdxl-target-sizes 2048 \
    --prompts "Photo of a horse standing near the open door of a red barn, high resolution; artwork"