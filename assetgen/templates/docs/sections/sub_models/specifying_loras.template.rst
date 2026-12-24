Specifying LoRAs
================

It is possible to specify one or more LoRA models using ``--loras``

LoRAs are supported for these model types:

    * ``--model-type sd``
    * ``--model-type pix2pix``
    * ``--model-type upscaler-x4``
    * ``--model-type sdxl``
    * ``--model-type sdxl-pix2pix``
    * ``--model-type kolors``
    * ``--model-type if``
    * ``--model-type ifs``
    * ``--model-type ifs-img2img``
    * ``--model-type sd3``
    * ``--model-type sd3-pix2pix``
    * ``--model-type flux``
    * ``--model-type flux-fill``
    * ``--model-type flux-kontext``
    * ``--model-type flux2``
    * ``--model-type flux2-klein-kv``
    * ``--model-type flux3``
    * ``--model-type z-image``
    * ``--model-type z-image-omni``
    * ``--model-type qwen-image``
    * ``--model-type qwen-image-edit``
    * ``--model-type qwen-image-layered``
    * ``--model-type qwen-image-21``
    * ``--model-type krea2``
    * ``--model-type kandinsky5-image``
    * ``--model-type kandinsky5-video``
    * ``--model-type hydit``
    * ``--model-type ltx2``
    * ``--model-type ltx-video``
    * ``--model-type wan``
    * ``--model-type wan-animate``
    * ``--model-type wan-animate-2``
    * ``--model-type hyvideo-15``
    * ``--model-type motif-video``
    * ``--model-type minimax-h3-video``

When multiple specifications are given, all mentioned models will be fused together
into one set of weights at their individual scale, and then those weights will be
fused into the main model at the scale value of ``--lora-fuse-scale``, which
defaults to 1.0. With ``--quantizer``, or when the weights are already packed
(GGUF, ComfyUI, bitsandbytes, or SDNQ), the LoRA stays active instead.
``--lora-disk-fuse`` fuses and caches a copy to disk before quantization. ``minimax-h3-video``
requires ``--lora-disk-fuse`` when ``--quantizer`` quantizes its transformer. See :ref:`video-generation` for LTX adapters.

You can provide a huggingface repository slug, blob link, raw http/https URL,
.pt, .pth, .bin, .ckpt, or .safetensors file, or a model folder.

The individual LoRA scale for each provided model can be specified after the model path
by placing a ``;`` (semicolon) and then using the named argument ``scale``

When a scale is not specified, 1.0 is assumed.

Named arguments when loading a LoRA are separated by the ``;`` character and are
not positional, meaning they can be defined in any order.

Loading arguments available when specifying a LoRA are: ``scale``, ``revision``, ``subfolder``, ``weight-name``, and ``component``.

``component=transformer_2`` loads that LoRA onto the Wan 2.2 low-noise expert. The default is the primary transformer.

The only named arguments compatible with loading a .safetensors or other file directly off disk are ``scale`` and ``component``

The other named arguments are available when loading from a huggingface repository or folder
that may or may not be a local git repository on disk.

This example shows loading a LoRA using a huggingface repository slug and specifying scale for it.

.. code-block:: bash

    #!/usr/bin/env bash

    # Don't expect great results with this example,
    # Try models and LoRAs downloaded from CivitAI

    dgenerate Lykon/dreamshaper-8 \
    --loras "pcuenq/pokemon-lora;scale=0.5" \
    --prompts "Gengar standing in a field at night under a full moon, highquality, masterpiece, digital art" \
    --inference-steps 40 \
    --guidance-scales 10 \
    --gen-seeds 5 \
    --output-size 800


Specifying the file in a repository directly can be done with the named argument ``weight-name``

Shown below is an SDXL compatible LoRA being used with the SDXL base model and a refiner.

.. code-block:: bash

    #!/usr/bin/env bash

    dgenerate stabilityai/stable-diffusion-xl-base-1.0 --model-type sdxl \
    --inference-steps 30 \
    --sdxl-refiner stabilityai/stable-diffusion-xl-refiner-1.0 \
    --prompts "sketch of a horse by Leonardo da Vinci" \
    --variant fp16 --dtype float16 \
    --loras "goofyai/SDXL-Lora-Collection;scale=1.0;weight-name=leonardo_illustration.safetensors" \
    --output-size 1024


If you want to select the repository revision, such as ``main`` etc, use the named argument ``revision``

.. code-block:: bash

    #!/usr/bin/env bash

    dgenerate Lykon/dreamshaper-8 \
    --loras "pcuenq/pokemon-lora;scale=0.5;revision=main" \
    --prompts "Gengar standing in a field at night under a full moon, highquality, masterpiece, digital art" \
    --inference-steps 40 \
    --guidance-scales 10 \
    --gen-seeds 5 \
    --output-size 800


If your weights file exists in a subfolder of the repository, use the named argument ``subfolder``

.. code-block:: bash

    #!/usr/bin/env bash

    # This is only a syntax example

    dgenerate huggingface/model \
    --prompts "Syntax example" \
    --loras "huggingface/lora_repo;scale=1.0;subfolder=repo_subfolder;weight-name=lora_weights.safetensors"


If you are loading a .safetensors or other file from a path on disk, only the ``scale`` and ``component`` arguments are available.

.. code-block:: bash

    #!/usr/bin/env bash

    # This is only a syntax example

    dgenerate Lykon/dreamshaper-8 \
    --prompts "Syntax example" \
    --loras "my_lora.safetensors;scale=1.0"
