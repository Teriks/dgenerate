.. _flow-matching-models:
.. _flow-image-models:

Flow Matching Models
====================

These ``--model-type`` values are the later flow-matching image models:

    * ``flux2``
    * ``flux3``
    * ``z-image``
    * ``qwen-image``
    * ``qwen-image-21``
    * ``krea2``
    * ``kandinsky5-image``
    * ``hyimage-21``
    * ``minimax-h3-image``

The edit, layered, Omni, Klein KV, and refiner types in the sections below are the same family.

Most of these models encode the prompt with a chat template. MiniMax-H3-Image tokenizes the prompt verbatim, with no chat template. Most of these models have one text encoder. Kandinsky 5 Image also has a CLIP encoder, and HunyuanImage 2.1 also has a ByT5 encoder. Both encoders read the same prompt.

Flux.1 and Stable Diffusion 3 are earlier flow models. They still take CLIP prompts, so they keep ``--second-prompts``, ``--clip-skips``, and ``--prompt-weighter``. ``black-forest-labs/FLUX.1-dev``, ``black-forest-labs/FLUX.1-Fill-dev``, and ``black-forest-labs/FLUX.1-Kontext-dev`` are gated. DeepFloyd IF repositories are gated.

LoRAs use ``--loras`` and fuse the same way as Flux.1, except HunyuanImage 2.1, the HunyuanImage 2.1 refiner, and MiniMax-H3-Image, which have no LoRA loader.

:ref:`specifying-a-transformer` replaces the diffusion transformer, including a ``.gguf`` file. See :ref:`gguf-checkpoints`.

Pixel width and height snap down to a multiple of 16, because latents are packed into 2x2 patches. Qwen-Image 2.1, HunyuanImage 2.1, and MiniMax-H3-Image have VAEs that compress more, so they snap to 32. 1024 is already aligned. The default size is 1024, or 2048 for HunyuanImage 2.1 and MiniMax-H3-Image.

These arguments are rejected:

    * ``--t2i-adapters``
    * ``--ip-adapters``
    * ``--control-loras``
    * ``--unet``
    * ``--pag``
    * ``--clip-skips``
    * ``--second-prompts``
    * ``--third-prompts``
    * ``--sdxl-refiner``
    * ``--prompt-weighter``

``--control-nets`` is accepted on ``z-image`` and ``qwen-image`` only. See `Specifying ControlNets`_.

Adetailer works where an inpaint pipeline exists: Flux.2 Klein, Z-Image, Qwen-Image, and Qwen-Image Edit.

``--adetailer-detectors`` takes an ``--image-seeds`` image and no mask, and inpaints each detection. ``--post-processors adetailer`` does the same on the image just generated.

Full Flux.2, Klein KV, Z-Image Omni, Qwen-Image Layered, and Qwen edit-plus have no inpaint pipeline, so adetailer is rejected there.

Qwen still uses true CFG. Flux.2 Klein still has no negative prompt. A detection crop is aligned to a multiple of 16, which is the size the inpaint call uses. Strength near 1 redraws that crop.

Generated images are under `examples/adetailer/post_processor <https://github.com/Teriks/dgenerate/tree/@REVISION/examples/adetailer/post_processor>`_. An image you already have is under `examples/adetailer/arbitrary_image <https://github.com/Teriks/dgenerate/tree/@REVISION/examples/adetailer/arbitrary_image>`_. Flux.2 Klein, Z-Image, and Qwen-Image each have both.

``--model-cpu-offload``, ``--model-sequential-offload``, and ``--model-group-offload`` are mutually exclusive.

Group offload keeps weights in CPU memory, so the pipeline cache still counts them. Packed BitsAndBytes, SDNQ, and GGUF modules are not hooked, but they are moved to the execution device. Only 8-bit bitsandbytes stays where it was loaded.

``--torch-compile`` compiles the repeated transformer blocks. Quantized weights stay eager, and dgenerate warns.

Flux.2
------

``--model-type flux2`` is both full Flux.2 and Flux.2 Klein. ``model_index.json`` selects the pipeline. Klein is not its own ``--model-type``.

Neither pipeline takes a negative prompt. There is no img2img strength and no ControlNet. ``--dtype bfloat16`` and ``FlowMatchEulerDiscreteScheduler`` are the usual settings. Output size 1024.

``--image-seeds`` with no mask are reference images, passed as ``image``. There is no strength, and ``--image-seed-strengths`` is an error on those seeds.

A mask is Klein inpaint only. Full Flux.2 rejects a mask.

Full Flux.2
-----------

``black-forest-labs/FLUX.2-dev`` is gated. Guidance 4 and 50 steps. The text encoder is Mistral.

``--flux2-text-encoder-out-layers`` defaults to ``10,20,30``. ``--flux2-caption-upsample-temperature`` turns on caption upsampling. Klein rejects that argument. Each is one value. Omitting it leaves the pipeline default, and it does not multiply the number of images.

See `examples/flux2/basic/dev-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux2/basic/dev-config.dgen>`_.

The Turbo LoRA is a normal ``--loras`` load: 8 steps, guidance 2.5, and an explicit sigma list.

``--sigmas`` takes one CSV string, or ``expr:``. It does not take space-separated floats:

.. code-block::

    --loras "fal/FLUX.2-dev-Turbo;weight-name=flux.2-turbo-lora.safetensors;scale=1.0"
    --inference-steps 8
    --sigmas "1.0,0.6509,0.4374,0.2932,0.1893,0.1108,0.0495,0.00031"
    --guidance-scales 2.5

See `examples/flux2/lora/dev-turbo-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux2/lora/dev-turbo-config.dgen>`_.

A GGUF transformer is ``--transformer`` pointing at a ``.gguf`` file. The parent repository still supplies the VAE and text encoder.

Hidden width 6144 selects the dev config. Do not set ``quantizer=`` on that URI.

See `examples/flux2/gguf/dev-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux2/gguf/dev-config.dgen>`_.

Flux.2 Klein
------------

Klein encodes prompts with Qwen3. ``--flux2-text-encoder-out-layers`` defaults
to ``9,18,27``. That option is one value. Omitting it leaves the pipeline
default, and it does not multiply the number of images. Caption upsampling
is full Flux.2 only.

* Base 9B: ``black-forest-labs/FLUX.2-klein-base-9B``. Gated. Guidance 4, 50 steps.
* Base 4B: ``black-forest-labs/FLUX.2-klein-base-4B``. Public. Guidance 4, 50 steps.
* Distilled 4B: ``black-forest-labs/FLUX.2-klein-4B``. Public. Four steps.
  A distilled Klein checkpoint ignores ``--guidance-scales`` above 1.

Text to image has no image seed. References, when you use them, are ``--image-seeds`` with no mask, the same as full Flux.2.

Inpaint is the same Klein repository with ``--image-seeds "image.png;mask.png"``. White mask pixels are repainted.

``--inpaint-crop`` with one padding integer, and without feathering or masked paste, is passed as ``padding_mask_crop``. The pipeline then crops and pastes. A two-sided or four-sided padding, a feather, or masked paste stays on dgenerate's crop.

The init image also stays packed as a condition every step, so weak edits are normal at low strength. Use ``--image-seed-strengths 1`` and guidance nearer 8.

``reference=`` in that seed is an extra reference image, passed as ``image_reference``. A reference video is zipped with the inpaint clip, one frame at a time.

Full Flux.2 has no inpaint class.

See `examples/flux2/klein/text-to-image-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux2/klein/text-to-image-config.dgen>`_
and `examples/flux2/klein/inpaint-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux2/klein/inpaint-config.dgen>`_.

GGUF width 3072 selects Klein 4B. Width 4096 selects Klein 9B and uses the
base-9B transformer config.

See `examples/flux2/gguf/klein-4b-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux2/gguf/klein-4b-config.dgen>`_.

Flux.2 Klein KV
---------------

``--model-type flux2-klein-kv`` is ``black-forest-labs/FLUX.2-klein-9b-kv``. Gated.

The published ``model_index.json`` class is ``Flux2KleinPipeline``. dgenerate still loads ``Flux2KleinKVPipeline`` when the model type is ``flux2-klein-kv``.

Reference images are ``--image-seeds`` with no mask and no strength. The pipeline caches their attention after the first step.

There is no guidance scale, no inpaint, and no ControlNet. Four steps is the short schedule.

A GGUF of this transformer is also width 4096, so it uses the Klein 9B module config.

See `examples/flux2/klein_kv/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux2/klein_kv/config.dgen>`_
and `examples/flux2/gguf/klein-kv-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux2/gguf/klein-kv-config.dgen>`_.

FLUX.3
------

``--model-type flux3`` is FLUX.3 Image Klein. Distilled ``black-forest-labs/flux-3-image-klein`` uses 16 steps and guidance 1. Base ``black-forest-labs/flux-3-image-klein-base`` uses 50 steps and guidance 3.5. Both repositories, and ``black-forest-labs/flux-3-image-klein-comfy``, are gated.

``--image-seeds`` are reference images, up to 10, with no mask and no strength. One reference keeps its own size unless ``--output-size`` is set. Base FLUX.3 applies a negative prompt. Distilled FLUX.3 ignores a negative prompt. Omit ``--scheduler``; the modular pipeline keeps the checkpoint scheduler. ``--dtype bfloat16`` and sequential offload are the usual settings. Output size 1024.

``--pipeline-prompt-enhance`` loads the Qwen3.5 upsampler and rewrites the prompt first. Omit it unless a rewrite is wanted.

* `Distilled checkpoint <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux3/basic/distilled-config.dgen>`_
* `Base checkpoint <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux3/basic/base-config.dgen>`_
* `Reference edit <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux3/basic/edit-config.dgen>`_
* `GGUF transformer <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/flux3/gguf/distilled-config.dgen>`_

Z-Image
-------

``--model-type z-image`` is text to image, img2img, and inpaint.

A negative prompt is optional. Classifier-free guidance is on when guidance is greater than 0.

``--z-image-cfg-normalization`` turns on CFG normalization. ``--z-image-cfg-truncation`` replaces the default of ``1``, which applies guidance for the whole schedule. Each is one value. Omitting one leaves the pipeline default, and it does not multiply the number of images. Z-Image Omni uses these same flags.

* Turbo: ``Tongyi-MAI/Z-Image-Turbo``. 9 steps (8 DiT forwards), ``--guidance-scales 0``. Public.
* Base: ``Tongyi-MAI/Z-Image``. Public. Guidance around 4, and 28 to 50 steps.
  The 2-step LoRA is a normal ``--loras`` load, not a new model type:

  .. code-block::

      --loras "alibaba-pai/Z-Image-Fun-Lora-Distill;weight-name=Z-Image-Fun-Lora-Distill-2-Steps-2603.safetensors;scale=1.0"
      --inference-steps 2
      --guidance-scales 1

* Set ``--image-seed-strengths 0.6`` for img2img. That is the pipeline's own
  default. If the option is omitted, dgenerate uses 0.8.
* Set ``--image-seed-strengths 1`` for inpaint. The mask blends the encoded
  image. It is not concatenated into the transformer.

Prequantized SDNQ Turbo is ``Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32`` (uint4, SVD rank 32).

Do not pass ``--quantizer sdnq`` to that checkpoint. That quantizes again. A full-precision repo with ``--quantizer sdnq`` still quantizes on load.

``--transformer`` may point at an SDNQ transformer directory. Detection uses that directory, not only the pipeline repo.

A GGUF transformer stays on ``--model-type z-image``. The parent repository supplies the text encoder and VAE.

Base and Turbo share one transformer shape, so a base GGUF still uses the Turbo module config. Sampling stays with the checkpoint: Turbo is 9 steps and guidance 0, base is the longer schedule.

See `examples/z_image <https://github.com/Teriks/dgenerate/tree/@REVISION/examples/z_image>`_.

ControlNet unions are ``--control-nets`` on ``z-image`` only, one model.

Text to image uses ``Z-Image-Turbo-Fun-Controlnet-Union.safetensors`` from ``alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union``.

Inpaint needs a 2.x union. The example uses ``Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors`` from ``alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.0``. The inpaint pipeline rejects the 1.0 union. There is no img2img ControlNet class.

The pipeline rebuilds the ControlNet with ``from_transformer`` against the loaded transformer, so both are loaded together.

``scale=0.75`` matches the pipeline default. ``start`` and ``end`` other than ``0`` and ``1`` are an error.

On a Z-Image ControlNet the transformer is offloaded before the ControlNet, because those two objects share modules.

Z-Image Omni
------------

``--model-type z-image-omni`` is Z-Image with an optional SigLIP condition image.

``--image-seeds`` with no mask is that image. There is no strength, no mask, and no ControlNet.

The **Z-Image-Omni-Base** checkpoint is not on Hugging Face yet. Tongyi-MAI lists it as to be released. Use a local ``ZImageOmniPipeline`` directory until ``Tongyi-MAI/Z-Image-Omni-Base`` is published.

About 50 steps and ``--guidance-scales`` around 4 match the intended Omni-Base schedule. ``--z-image-cfg-normalization`` and ``--z-image-cfg-truncation`` are the same flags as on `Z-Image`_.

Qwen-Image
----------

``--model-type qwen-image`` is text to image, img2img, and inpaint on ``Qwen/Qwen-Image``. Public.

50 steps and guidance 4 are the usual settings. ``--dtype bfloat16`` and ``FlowMatchEulerDiscreteScheduler``.

``--guidance-scales`` is true CFG (``true_cfg_scale``). ``--qwen-guidance-scale`` is the distilled guidance embedded in the transformer. Omit it to leave that guidance unset. It is one value and does not multiply the number of images. Qwen-Image Edit and Qwen-Image Layered use the same scale.

True CFG runs when ``--guidance-scales`` is above 1. A negative prompt is optional. If you do not write one and guidance is above 1, dgenerate passes a single space, which is what the pipeline expects.

The pipeline's own img2img and inpaint strength is 0.6. If ``--image-seed-strengths`` is omitted, dgenerate uses 0.8. The inpaint mask blends the encoded image. It is not concatenated into the transformer.

``--inpaint-crop`` with one padding integer, and without feathering or masked paste, is passed as ``padding_mask_crop``. The pipeline then crops and pastes. A two-sided or four-sided padding, a feather, or masked paste stays on dgenerate's crop.

See `examples/qwen_image/basic/base-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/basic/base-config.dgen>`_,
`examples/qwen_image/img2img/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/img2img/config.dgen>`_,
and `examples/qwen_image/inpaint/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/inpaint/config.dgen>`_.

The Lightning LoRA is a normal ``--loras`` load. It is trained at guidance 1 and 8 steps:

.. code-block::

    --loras "lightx2v/Qwen-Image-Lightning;weight-name=Qwen-Image-Lightning-8steps-V1.0.safetensors;scale=1.0"
    --inference-steps 8
    --guidance-scales 1

See `examples/qwen_image/lora/lightning-8step-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/lora/lightning-8step-config.dgen>`_.

A GGUF transformer uses the same ``--model-type``.

QuantStack files already use Diffusers tensor names. A Comfy file prefixed with ``model.diffusion_model.`` is stripped on load.

Edit uses this same module, so an edit GGUF keeps the Qwen-Image transformer config. Layered is detected separately, below.

See `examples/qwen_image/gguf <https://github.com/Teriks/dgenerate/tree/@REVISION/examples/qwen_image/gguf>`_.

ControlNet stays ``--model-type qwen-image`` with ``--control-nets``. More than one ControlNet is allowed.

Text to image uses the seed image as the control image with ``InstantX/Qwen-Image-ControlNet-Union``.

Inpaint uses ``--image-seeds "image.png;mask.png"`` with ``InstantX/Qwen-Image-ControlNet-Inpainting``. That image and mask are ``control_image`` and ``control_mask``. This pipeline has no ``padding_mask_crop``, so ``--inpaint-crop`` always uses dgenerate's crop.

White mask pixels are repainted. Black pixels are kept. Prefer a small white region. Wiping most of the frame often yields a black fill. The shipped example uses the image and mask that InstantX publishes with the ControlNet.

Union ControlNets have ``extra_condition_channels=0`` and cannot be used with a mask. The inpainting ControlNet has ``extra_condition_channels=4``.

``start`` and ``end`` are passed through. ``scale=1`` matches the pipeline default.

See `examples/qwen_image/controlnet/canny-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/controlnet/canny-config.dgen>`_
and `examples/qwen_image/controlnet/inpaint-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/controlnet/inpaint-config.dgen>`_.

Qwen-Image 2.1
--------------

``--model-type qwen-image-21`` is Qwen-Image 2.1's text-to-image and image-conditioned pipeline.

An image seed is optional. It is a reference, not an img2img start. There is no strength, no img2img, no inpaint, and no ControlNet.

Several reference images use the ``images:`` image-seed syntax.

The default is 40 steps with true CFG off (guidance 1). ``--guidance-scales`` above 1 turns true CFG on. A negative prompt goes after ``;`` in the prompt.

``--qwen21-resolution`` is the pipeline's target-side setting. It is not a width, a height, or a maximum side. The pipeline uses the square of that value as the target area and derives width and height, keeping the reference aspect ratio when conditioning.

Use ``--output-size`` when you need explicit dimensions. It cannot be combined with ``--qwen21-resolution``. If you omit both, the output is 1024x1024, with or without a reference. ``--qwen21-no-kv-cache`` disables the prefix key/value cache. That cache is on by default.

The Turbo checkpoint supplies a short sigma schedule. Run it with that schedule, not the base checkpoint's 40 steps.

Qwen-Image 2.1 also supports LoRAs, a GGUF transformer through ``--transformer``, PyTorch latent output and input, and FlowMatch cooperative denoising.

``--max-sequence-length`` is not supported.

* `Basic text-to-image <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image_21/basic/config.dgen>`_
* `Image-conditioned generation <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image_21/image_conditioned/config.dgen>`_
* `Turbo checkpoint <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image_21/turbo/config.dgen>`_
* `LoRA <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image_21/lora/config.dgen>`_
* `GGUF transformer <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image_21/gguf/transformer-config.dgen>`_
* `Cooperative denoising <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/latents_interchange/qwen_image_21/cooperative-denoising-config.dgen>`_

Krea 2
------

``--model-type krea2`` is text-to-image only. There is no image-seed editing, no inpaint, and no ControlNet. ``krea/Krea-2-Raw`` and ``krea/Krea-2-Turbo`` are gated.

The two checkpoints use different sampling defaults:

* ``krea/Krea-2-Raw`` uses 28 steps and guidance 4.5. A negative prompt goes after ``;`` in the prompt.
* ``krea/Krea-2-Turbo`` is distilled. It uses 8 steps and guidance 0. It does not take a negative prompt. Use those short-step settings, not the Raw defaults.

The Raw, Turbo, LoRA, and cooperative-denoising examples set ``--output-size 1024``. The GGUF transformer example omits it, and this family still defaults to 1024.

Krea 2 supports transformer LoRAs and a GGUF transformer with ``--transformer``. It also supports PyTorch latent output and input, and FlowMatch cooperative denoising. The cooperative-denoising example uses the Raw model.

* `Raw checkpoint <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/krea2/raw/config.dgen>`_
* `Turbo checkpoint <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/krea2/turbo/config.dgen>`_
* `Turbo LoRA <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/krea2/lora/turbo-config.dgen>`_
* `GGUF transformer <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/krea2/gguf/transformer-config.dgen>`_
* `Raw cooperative denoising <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/latents_interchange/krea2/cooperative-denoising-config.dgen>`_

Kandinsky 5 Image
-----------------

``--model-type kandinsky5-image`` is text to image or instruction editing, depending on the checkpoint.

The examples use ``Kandinsky-5.0-T2I-Lite-sft-Diffusers`` for generation and ``Kandinsky-5.0-I2I-Lite-sft-Diffusers`` for editing.

For editing, pass the source image in ``--image-seeds`` and describe the change in the prompt. The image is a condition, not an img2img strength. There is no inpaint and no ControlNet.

A negative prompt goes after ``;`` in the prompt. The defaults are 50 steps and guidance 3.5. ``--max-sequence-length`` adjusts the text token limit. The default is 512 for text to image and 1024 for editing.

The examples use ``bfloat16`` and sequential CPU offload. The text-to-image example uses ``--output-size 1024``.

Kandinsky 5 Image supports PyTorch latent output and input, and FlowMatch cooperative denoising. ``--transformer`` can replace the image transformer, including with a GGUF file. Text to image and editing have separate GGUF files. The Kandinsky 5 Video GGUF is a different transformer.

* `Text-to-image <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/kandinsky5/text_to_image/config.dgen>`_
* `Image editing <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/kandinsky5/image_edit/config.dgen>`_
* `Text-to-image GGUF transformer <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/kandinsky5/gguf/text-to-image-config.dgen>`_
* `Image editing GGUF transformer <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/kandinsky5/gguf/image-edit-config.dgen>`_
* `Kandinsky 5 Image cooperative denoising <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/latents_interchange/kandinsky5_image/cooperative-denoising-config.dgen>`_

Qwen-Image Edit
---------------

``--model-type qwen-image-edit`` is an instruction edit. The image seed is
required. There is no strength.

* ``Qwen/Qwen-Image-Edit`` takes one image.
* ``Qwen/Qwen-Image-Edit-2509`` is edit-plus. ``images: a.png, b.png`` passes
  both images in one call. Edit-plus has no inpaint.
* A mask on the original edit checkpoint selects edit-inpaint. Strength
  applies only to that inpaint.

``--guidance-scales`` is still true CFG. ``--qwen-guidance-scale`` is the same distilled guidance as on `Qwen-Image`_. Edit-inpaint passes ``--inpaint-crop`` with one padding integer, and without feathering or masked paste, as ``padding_mask_crop``. The pipeline then crops and pastes. A two-sided or four-sided padding, a feather, or masked paste stays on dgenerate's crop.

See `examples/qwen_image/edit/base-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/edit/base-config.dgen>`_,
`examples/qwen_image/edit_plus/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/edit_plus/config.dgen>`_,
and `examples/qwen_image/edit_inpaint/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/edit_inpaint/config.dgen>`_.

Qwen-Image Layered
------------------

``--model-type qwen-image-layered`` is ``Qwen/Qwen-Image-Layered``. One image in, one file per layer out. ``--qwen-guidance-scale`` is the same distilled guidance as on `Qwen-Image`_.

``--qwen-layered-layers`` defaults to 4. ``--qwen-layered-resolution`` is 640 or 1024, and defaults to 640. ``--qwen-layered-cfg-normalize`` and ``--qwen-layered-use-en-prompt`` are off unless you set them.

The layered transformer has an extra ``addition_t_embedding`` and 3D position embeddings. A layered GGUF is recognized from that embedding and loaded with the layered config. A Qwen-Image GGUF is not a substitute.

See `examples/qwen_image/layered/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/layered/config.dgen>`_
and `examples/qwen_image/gguf/layered-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/qwen_image/gguf/layered-config.dgen>`_.

HunyuanImage 2.1
----------------

``--model-type hyimage-21`` is text to image on ``hunyuanvideo-community/HunyuanImage-2.1-Diffusers``.

The examples use 50 steps, guidance 3.5, ``bfloat16``, and ``--output-size 2048``. There is no image seed. Width and height snap to 32.

The distilled checkpoint stays ``hyimage-21`` and uses guidance 3.25 as distilled guidance.

``--model-type hyimage-21-refiner`` is ``hunyuanvideo-community/HunyuanImage-2.1-Refiner-Diffusers``. Its image seed is a condition image, with no strength. The example uses 4 steps and guidance 3.25.

See `examples/hyimage_21/basic/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/hyimage_21/basic/config.dgen>`_
and `examples/hyimage_21/refiner/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/hyimage_21/refiner/config.dgen>`_.

MiniMax-H3-Image
----------------

``--model-type minimax-h3-image`` is ``MiniMaxAI/MiniMax-H3-Image``. One modular pipeline does text to image and reference editing.

Guidance is distilled. The checkpoint samples six steps, and the transformer has one output head per step, so omit ``--inference-steps``, ``--sigmas``, ``--timesteps``, ``--guidance-scales``, and a negative prompt. ``--scheduler MiniMaxH3Scheduler`` overlays that checkpoint scheduler. The six-step sigma grid stays fixed.

Latents interchange is not supported. Those six steps and their output heads are fixed, so a saved latent cannot be resumed by another stage. Omit the tensor values of ``--image-format`` (``pt``, ``pth``, and ``safetensors``), ``latents:``, ``--denoising-start``, and ``--denoising-end``.

The default size is 2048. Width and height are multiples of 32. A request smaller than 2048×2048 is generated on a larger canvas of the same aspect ratio and resized back to the requested size.

``--image-seeds`` are reference images, with no mask and no strength. Several references use the ``images:`` prefix and are one generation, for example ``images: a.png, b.png``. They may differ in size. The checkpoint resizes each one. The prompt refers to them in order as Picture 1, Picture 2, and so on. The prompt is encoded verbatim.
``--pipeline-prompt-enhance`` rewrites it first, in the language of the prompt. With reference images the rewrite keeps the Picture 1, Picture 2 labels.

Cache-DiT caches ``transformer_blocks``. ``--spectrum`` forecasts that packed state and skips the block stack. The output head for the current step still runs. On these six steps the default schedule warms up for 2 and forecasts 2.

See `examples/minimax_h3_image/text_to_image/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/minimax_h3_image/text_to_image/config.dgen>`_,
`examples/minimax_h3_image/references/one-reference-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/minimax_h3_image/references/one-reference-config.dgen>`_,
`examples/minimax_h3_image/references/two-references-config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/minimax_h3_image/references/two-references-config.dgen>`_,
`examples/minimax_h3_image/gguf/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/minimax_h3_image/gguf/config.dgen>`_,
`examples/minimax_h3_image/comfy_quant/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/minimax_h3_image/comfy_quant/config.dgen>`_,
and `examples/minimax_h3_image/spectrum/config.dgen <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/minimax_h3_image/spectrum/config.dgen>`_.

Hunyuan-DiT
-----------

``--model-type hydit`` is Hunyuan-DiT text to image on ``Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers``. Public. This is not HunyuanVideo and not HunyuanImage 2.1.

The examples use 50 steps, guidance 5, ``float16``, and ``--output-size 1024``. Width and height snap to 16. Offload flags and ``--quantizer`` are accepted. ``--transformer`` can replace the DiT, including a GGUF file. ControlNet, IP-Adapter, and LoRA are supported.

* `Basic text-to-image <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/hydit/basic/config.dgen>`_
* `GGUF transformer <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/hydit/gguf/config.dgen>`_
* `ControlNet <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/hydit/controlnet/canny-config.dgen>`_
* `LoRA <https://github.com/Teriks/dgenerate/blob/@REVISION/examples/hydit/lora/config.dgen>`_
