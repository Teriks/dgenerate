Quantization
============

Quantization via ``bitsandbytes`` and ``sdnq`` is supported for certain
diffusion submodels, for instance, the unet/transformer, all text encoders,
and controlnet models.

It is also supported for certain plugins which utilize LLMs, such as the
``magicprompt`` prompt upscaler, and ``llm4gen`` prompt weighter.

Quantization in dgenerate is implemented through layer substitution, and
can run as a pre-process on models as they are loaded into memory with
very little processing time / overhead.

Quantization can be used to effectively cut the VRAM overhead for inference
in half or even by a fourth at the cost of slightly reduced output quality
due to precision loss.

A checkpoint that is already SDNQ quantized is loaded as-is. Its transformer
folder, or the pipeline repo, contains ``quantization_config.json``, or
``config.json`` has a ``quantization_config`` whose method is ``sdnq``.
dgenerate imports ``sdnq`` before that load so the quantizer class is
registered, and it does not pass a second SDNQ config. ``--quantizer sdnq``
on that repo is an error. ``Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32`` is one
of these checkpoints. See `Flow Matching Models <flow-matching-models_>`_.

``--model-group-offload`` does not move a quantized module. BitsAndBytes,
SDNQ, GGUF, and any module that carries a quantization config stay on the
device where they were loaded. The other modules are still group-offloaded,
and the pipeline cache counts the whole pipeline because those weights remain
in CPU memory. ``--torch-compile`` leaves those quantized weights eager and
warns.

There are a few ways to utilize quantization with dgenerate, the easiest
way being the ``--quantizer`` and ``--quantizer-map`` arguments.

The ``--quantizer`` argument takes a dgenerate quantizer URI to define
the quantization backend and settings. On an image pipeline it quantizes
the UNet or transformer and every text encoder as the pipeline loads.
On a video pipeline the default set also includes ``transformer_2``,
``transformer_ref``, ``image_encoder``, and ``connectors`` when those
modules are present. ``--quantizer-map`` replaces that default set.

When ``--loras`` and ``--quantizer`` are used together, the LoRAs stay active on
the quantized weights, and no fused copy is cached. Add ``--lora-disk-fuse`` to fuse
them first: affected static-pipeline components are then fused without quantization
and cached on disk before quantization. Video pipelines cache only the LoRA-loadable
components after fusing them without quantization. The first run loads the unquantized
pipeline once; later runs reuse the cached components and quantize them as they load.
``--control-loras`` on Flux follows the same rule for the transformer. On SD and SDXL
it fuses into a ControlNet cloned from the UNet, with or without ``--lora-disk-fuse``;
``--quantizer`` still quantizes the UNet and the text encoders, and the clone stays
full precision unless ``controlnet`` is listed in ``--quantizer-map``.

You can control which sub modules of the diffusion pipeline get quantized
by using the ``--quantizer-map`` argument, which accepts a list
of ``diffusers`` module names, e.g. ``unet``, ``text_encoder``, ``text_encoder_2``, 
``transformer``, ``controlnet``, etc.

.. code-block:: bash

    #!/usr/bin/env bash

    # only quantize the listed sub models

    dgenerate stabilityai/stable-diffusion-xl-base-1.0 \
    --model-type sdxl \
    --dtype float16 \
    --variant fp16 \
    --quantizer "bnb;bits=8" \
    --quantizer-map unet text_encoder text_encoder_2 \
    --inference-steps 30 \
    --guidance-scales 5 \
    --prompts "a cute cat"


Quantization URI can also be supplied via sub-model URIs, the arguments
``--unet``, ``--transformer``, ``--text-encoders``, and ``--control-nets`` all support a ``quantizer``
sub URI argument for specifying the quantization backend for that particular sub-model.

This allows you to set specific quantization settings for sub-models individually.

When specifying from the command line, this may require some sub-quoting depending
on the shell, ``;`` is generally a special shell character, it is also used by
dgenerate as a URI argument separator.

.. code-block:: bash

    #!/usr/bin/env bash

    dgenerate stabilityai/stable-diffusion-xl-base-1.0 \
    --model-type sdxl \
    --dtype float16 \
    --variant fp16 \
    --unet 'stabilityai/stable-diffusion-xl-base-1.0;subfolder=unet;quantizer="bnb;bits=8"' \
    --inference-steps 30 \
    --guidance-scales 5 \
    --prompts "a cute cat"


ControlNet Quantization
-----------------------
ControlNet models are **NOT** quantized by default when using the global ``--quantizer`` 
argument. To quantize ControlNets, you must either:

1. Add ``controlnet`` to the ``--quantizer-map`` list to apply global quantization
2. Specify individual quantization settings per ControlNet using the ``quantizer`` URI argument

``--control-loras`` for ``--model-type sd`` and ``sdxl`` builds the ControlNet by cloning
the UNet and fusing the Control LoRA into that clone. The clone is a second UNet.
``--quantizer`` quantizes the original UNet and the text encoders only. Add
``controlnet`` to ``--quantizer-map`` to quantize the clone:

.. code-block:: jinja

    #! /usr/bin/env dgenerate --file
    #! dgenerate @VERSION

    stabilityai/stable-diffusion-xl-base-1.0
    --model-type sdxl
    --dtype float16
    --variant fp16
    --quantizer "bnb;bits=8"
    --quantizer-map unet text_encoder text_encoder_2 controlnet
    --control-loras "stabilityai/control-lora;subfolder=control-LoRAs-rank128;weight-name=control-lora-canny-rank128.safetensors"
    --control-image-processors "canny"
    --image-seeds "control.png"
    --inference-steps 30
    --guidance-scales 5
    --prompts "a cute cat"

Leaving ``controlnet`` out of ``--quantizer-map`` keeps that clone in full precision.

.. code-block:: bash

    #!/usr/bin/env bash

    # Method 1: Global quantization with controlnet in quantizer-map

    dgenerate stabilityai/stable-diffusion-xl-base-1.0 \
    --model-type sdxl \
    --dtype float16 \
    --variant fp16 \
    --quantizer "bnb;bits=8" \
    --quantizer-map unet text_encoder text_encoder_2 controlnet \
    --control-nets "diffusers/controlnet-canny-sdxl-1.0" \
    --image-seeds "control.png" \
    --inference-steps 30 \
    --guidance-scales 5 \
    --prompts "a cute cat"

.. code-block:: bash

    #!/usr/bin/env bash

    # Method 2: Individual ControlNet quantization

    dgenerate stabilityai/stable-diffusion-xl-base-1.0 \
    --model-type sdxl \
    --dtype float16 \
    --variant fp16 \
    --control-nets 'diffusers/controlnet-canny-sdxl-1.0;quantizer="bnb;bits=4"' \
    --image-seeds "control.png" \
    --inference-steps 30 \
    --guidance-scales 5 \
    --prompts "a cute cat"

.. code-block:: bash

    #!/usr/bin/env bash

    # ControlNet NOT quantized, only unet and text encoders

    dgenerate stabilityai/stable-diffusion-xl-base-1.0 \
    --model-type sdxl \
    --dtype float16 \
    --variant fp16 \
    --quantizer "bnb;bits=8" \
    --control-nets "diffusers/controlnet-canny-sdxl-1.0" \
    --image-seeds "control.png" \
    --inference-steps 30 \
    --guidance-scales 5 \
    --prompts "a cute cat"

ControlNet quantization is only supported for Hugging Face repository loads 
and local directory paths. Single file ControlNet loads do not support quantization.

Quantizer usage documentation can be obtained with ``--quantizer-help`` or the
equivalent ``\quantizer_help`` config directive, you can use this argument or
directive to list quantization backend names, when you supply backend names as
arguments to this option, documentation will be listed for that backend. This
covers the URI arguments and how they affect the quantization pre-process.

The ``bitsandbytes`` backend documentation is as follows:

@COMMAND_OUTPUT[dgenerate --quantizer-help bnb]

And for ``sdnq``:

@COMMAND_OUTPUT[dgenerate --quantizer-help sdnq]

A pre-quantized ``.gguf`` transformer or text encoder is a file format, not a
``--quantizer`` backend. Point ``--transformer`` or ``--text-encoders`` at the
file. See :ref:`gguf-checkpoints`.

ComfyUI quantized ``.safetensors`` files (FP8, INT8 ConvRot, NVFP4) are also file
formats. They load through ``--transformer``, ``--text-encoders``, or as the model,
and run with hardware matmuls where available. See :ref:`comfyui-quantized-checkpoints`.

