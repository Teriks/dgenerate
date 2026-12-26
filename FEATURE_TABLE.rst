Diffusion Model Feature Support Tables
======================================

   * ``--model-type sd`` (Stable Diffusion 1.5 - 2.*)
   * ``--model-type pix2pix`` (Stable Diffusion 1.5 - 2.* - Pix2Pix)
   * ``--model-type sdxl`` (Stable Diffusion XL)
   * ``--model-type kolors`` (Kolors)
   * ``--model-type if`` (DeepFloyd IF Stage 1, gated)
   * ``--model-type ifs`` (DeepFloyd IF Stage 2, gated)
   * ``--model-type ifs-img2img`` (DeepFloyd IF Stage 2 - Img2Img, gated)
   * ``--model-type sdxl-pix2pix`` (Stable Diffusion XL - Pix2Pix)
   * ``--model-type upscaler-x2`` (Stable Diffusion x2 Upscaler)
   * ``--model-type upscaler-x4`` (Stable Diffusion x4 Upscaler)
   * ``--model-type s-cascade`` (Stable Cascade)
   * ``--model-type sd3`` (Stable Diffusion 3 and 3.5)
   * ``--model-type sd3-pix2pix`` (Stable Diffusion 3 - Pix2Pix [`UltraEdit <https://github.com/HaozheZhao/UltraEdit>`_])
   * ``--model-type flux`` (Flux.1; ``FLUX.1-dev`` is gated)
   * ``--model-type flux-fill`` (Flux.1 Fill - Infill / Outfill; ``FLUX.1-Fill-dev`` is gated)
   * ``--model-type flux-kontext`` (Flux.1 Kontext - Pix2Pix-like editing; ``FLUX.1-Kontext-dev`` is gated)
   * ``--model-type flux2`` (Flux.2 and Flux.2 Klein)
   * ``--model-type flux2-klein-kv`` (Flux.2 Klein KV)
   * ``--model-type flux3`` (FLUX.3 Image Klein)
   * ``--model-type z-image`` (Z-Image)
   * ``--model-type z-image-omni`` (Z-Image Omni; checkpoint not on Hugging Face yet)
   * ``--model-type qwen-image`` (Qwen-Image)
   * ``--model-type qwen-image-edit`` (Qwen-Image Edit and Edit-Plus)
   * ``--model-type qwen-image-layered`` (Qwen-Image Layered)
   * ``--model-type qwen-image-21`` (Qwen-Image 2.1)
   * ``--model-type krea2`` (Krea 2)
   * ``--model-type kandinsky5-image`` (Kandinsky 5.0 Image)
   * ``--model-type hydit`` (Hunyuan-DiT)
   * ``--model-type hyimage-21`` (HunyuanImage 2.1)
   * ``--model-type hyimage-21-refiner`` (HunyuanImage 2.1 Refiner)
   * ``--model-type minimax-h3-image`` (MiniMax-H3-Image)
   * ``--model-type ltx2`` (LTX-2 / LTX-2.5, see `Video Model Feature Support`_)
   * ``--model-type ltx-video`` (LTX-Video, see `Video Model Feature Support`_)
   * ``--model-type wan`` (Wan 2.1 / 2.2 - T2V, I2V, FLF2V, V2V, VACE, see `Video Model Feature Support`_)
   * ``--model-type wan-animate`` (Wan-Animate, see `Video Model Feature Support`_)
   * ``--model-type wan-animate-2`` (Wan-Animate-2, see `Video Model Feature Support`_)
   * ``--model-type hyvideo-15`` (HunyuanVideo 1.5, see `Video Model Feature Support`_)
   * ``--model-type motif-video`` (Motif-Video, see `Video Model Feature Support`_)
   * ``--model-type kandinsky5-video`` (Kandinsky 5.0 Video, see `Video Model Feature Support`_)
   * ``--model-type kandinsky6-video`` (Kandinsky 6.0 Video, see `Video Model Feature Support`_)
   * ``--model-type minimax-h3-video`` (MiniMax-H3 video and audio, see `Video Model Feature Support`_)

.. list-table:: Generation modes by ``--model-type``
   :widths: 40 10 10 10
   :header-rows: 1

   * - Model Type
     - Txt2Img
     - Img2Img
     - Inpainting

   * - ``sd``
     - ✅
     - ✅
     - ✅

   * - ``pix2pix``
     - ❌
     - ✅
     - 🚧

   * - ``sdxl``
     - ✅
     - ✅
     - ✅

   * - ``kolors``
     - ✅
     - ✅
     - ✅

   * - ``if``
     - ✅
     - ✅
     - ✅

   * - ``ifs``
     - ❌
     - ✅
     - ✅

   * - ``ifs-img2img``
     - ❌
     - ✅
     - ❌

   * - ``sdxl-pix2pix``
     - ❌
     - ✅
     - 🚧

   * - ``upscaler-x2``
     - ❌
     - ✅
     - ❌

   * - ``upscaler-x4``
     - ❌
     - ✅
     - ❌

   * - ``s-cascade``
     - ✅
     - ✅
     - ❌

   * - ``sd3``
     - ✅
     - ✅
     - ✅

   * - ``sd3-pix2pix``
     - ❌
     - ✅
     - ✅

   * - ``flux``
     - ✅
     - ✅
     - ✅

   * - ``flux-fill``
     - ❌
     - ❌
     - ✅

   * - ``flux-kontext``
     - ❌
     - ✅
     - ✅

   * - ``flux2``
     - ✅
     - ❌
     - 🚧

   * - ``flux2-klein-kv``
     - ✅
     - ❌
     - ❌

   * - ``flux3``
     - ✅
     - ❌
     - ❌

   * - ``z-image``
     - ✅
     - ✅
     - ✅

   * - ``z-image-omni``
     - ✅
     - ❌
     - ❌

   * - ``qwen-image``
     - ✅
     - ✅
     - ✅

   * - ``qwen-image-edit``
     - ✅
     - ❌
     - 🚧

   * - ``qwen-image-layered``
     - ✅
     - ❌
     - ❌

   * - ``qwen-image-21``
     - ✅
     - ❌
     - ❌

   * - ``hydit``
     - ✅
     - ❌
     - ❌

   * - ``hyimage-21``
     - ✅
     - ❌
     - ❌

   * - ``hyimage-21-refiner``
     - ✅
     - ❌
     - ❌

   * - ``krea2``
     - ✅
     - ❌
     - ❌

   * - ``kandinsky5-image``
     - ✅
     - ✅
     - ❌

   * - ``minimax-h3-image``
     - ✅
     - ❌
     - ❌

.. list-table:: Guidance by ``--model-type``
   :widths: 28 8 8 10 8 10
   :header-rows: 1

   * - Model Type
     - LoRA
     - Textual Inversions
     - Control LoRA (``--control-loras``)
     - ControlNet
     - Perturbed Attention Guidance (PAG)

   * - ``sd``
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

   * - ``pix2pix``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌

   * - ``sdxl``
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

   * - ``kolors``
     - ✅
     - ❌
     - ❌
     - ✅
     - ✅

   * - ``if``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``ifs``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``ifs-img2img``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``sdxl-pix2pix``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌

   * - ``upscaler-x2``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``upscaler-x4``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌

   * - ``s-cascade``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``sd3``
     - ✅
     - ❌
     - ❌
     - ✅
     - ✅

   * - ``sd3-pix2pix``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``flux``
     - ✅
     - ✅
     - ✅
     - ✅
     - ❌

   * - ``flux-fill``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌

   * - ``flux-kontext``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌

   * - ``flux2``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``flux2-klein-kv``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``flux3``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``z-image``
     - ✅
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``z-image-omni``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``qwen-image``
     - ✅
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``qwen-image-edit``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``qwen-image-layered``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``qwen-image-21``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``hydit``
     - ✅
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``hyimage-21``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``hyimage-21-refiner``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``krea2``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``kandinsky5-image``
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``minimax-h3-image``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

.. list-table:: Adapters by ``--model-type``
   :widths: 40 10 10
   :header-rows: 1

   * - Model Type
     - T2I Adapter
     - IP Adapter

   * - ``sd``
     - ✅
     - ✅

   * - ``pix2pix``
     - ❌
     - ✅

   * - ``sdxl``
     - ✅
     - ✅

   * - ``kolors``
     - ❌
     - ✅

   * - ``if``
     - ❌
     - ❌

   * - ``ifs``
     - ❌
     - ❌

   * - ``ifs-img2img``
     - ❌
     - ❌

   * - ``sdxl-pix2pix``
     - ❌
     - ❌

   * - ``upscaler-x2``
     - ❌
     - ❌

   * - ``upscaler-x4``
     - ❌
     - ❌

   * - ``s-cascade``
     - ❌
     - ❌

   * - ``sd3``
     - ❌
     - ✅

   * - ``sd3-pix2pix``
     - ❌
     - ❌

   * - ``flux``
     - ❌
     - ✅

   * - ``flux-fill``
     - ❌
     - ❌

   * - ``flux-kontext``
     - ❌
     - ✅

   * - ``flux2``
     - ❌
     - ❌

   * - ``flux2-klein-kv``
     - ❌
     - ❌

   * - ``flux3``
     - ❌
     - ❌

   * - ``z-image``
     - ❌
     - ❌

   * - ``z-image-omni``
     - ❌
     - ❌

   * - ``qwen-image``
     - ❌
     - ❌

   * - ``qwen-image-edit``
     - ❌
     - ❌

   * - ``qwen-image-layered``
     - ❌
     - ❌

   * - ``qwen-image-21``
     - ❌
     - ❌

   * - ``hydit``
     - ❌
     - ✅

   * - ``hyimage-21``
     - ❌
     - ❌

   * - ``hyimage-21-refiner``
     - ❌
     - ❌

   * - ``krea2``
     - ❌
     - ❌

   * - ``kandinsky5-image``
     - ❌
     - ❌

   * - ``minimax-h3-image``
     - ❌
     - ❌

.. list-table:: Prompt enhancement by ``--model-type``
   :widths: 40 10 10 10
   :header-rows: 1

   * - Model Type
     - sd-embed Prompt Weighting
     - compel Prompt Weighting
     - llm4gen Prompt Weighting

   * - ``sd``
     - ✅
     - ✅
     - ✅

   * - ``pix2pix``
     - ✅
     - ✅
     - ✅

   * - ``sdxl``
     - ✅
     - ✅
     - ❌

   * - ``kolors``
     - ❌
     - ❌
     - ❌

   * - ``if``
     - ❌
     - ❌
     - ❌

   * - ``ifs``
     - ❌
     - ❌
     - ❌

   * - ``ifs-img2img``
     - ❌
     - ❌
     - ❌

   * - ``sdxl-pix2pix``
     - ✅
     - ✅
     - ❌

   * - ``upscaler-x2``
     - ❌
     - ❌
     - ❌

   * - ``upscaler-x4``
     - ✅
     - ✅
     - ❌

   * - ``s-cascade``
     - ✅
     - ✅
     - ❌

   * - ``sd3``
     - ✅
     - ❌
     - ❌

   * - ``sd3-pix2pix``
     - ✅
     - ❌
     - ❌

   * - ``flux``
     - ✅
     - ✅
     - ❌

   * - ``flux-fill``
     - ✅
     - ✅
     - ❌

   * - ``flux-kontext``
     - ✅
     - ✅
     - ❌

   * - ``flux2``
     - ❌
     - ❌
     - ❌

   * - ``flux2-klein-kv``
     - ❌
     - ❌
     - ❌

   * - ``flux3``
     - ❌
     - ❌
     - ❌

   * - ``z-image``
     - ❌
     - ❌
     - ❌

   * - ``z-image-omni``
     - ❌
     - ❌
     - ❌

   * - ``qwen-image``
     - ❌
     - ❌
     - ❌

   * - ``qwen-image-edit``
     - ❌
     - ❌
     - ❌

   * - ``qwen-image-layered``
     - ❌
     - ❌
     - ❌

   * - ``qwen-image-21``
     - ❌
     - ❌
     - ❌

   * - ``hydit``
     - ❌
     - ❌
     - ❌

   * - ``hyimage-21``
     - ❌
     - ❌
     - ❌

   * - ``hyimage-21-refiner``
     - ❌
     - ❌
     - ❌

   * - ``krea2``
     - ❌
     - ❌
     - ❌

   * - ``kandinsky5-image``
     - ❌
     - ❌
     - ❌

   * - ``minimax-h3-image``
     - ❌
     - ❌
     - ❌

.. list-table:: ``--pipeline-prompt-enhance`` rewrite language by ``--model-type``
   :widths: 40 12
   :header-rows: 1

   * - Model Type
     - Respond in user's language

   * - ``flux2``
     - ✅

   * - ``flux2-klein-kv``
     - ✅

   * - ``flux3``
     - ❌

   * - ``z-image``
     - ❌

   * - ``z-image-omni``
     - ❌

   * - ``qwen-image``
     - ✅

   * - ``qwen-image-edit``
     - ✅

   * - ``qwen-image-layered``
     - ✅

   * - ``qwen-image-21``
     - ✅

   * - ``hyimage-21``
     - ✅

   * - ``hyimage-21-refiner``
     - ✅

   * - ``kandinsky5-image``
     - ✅

   * - ``kandinsky5-video``
     - ✅

   * - ``minimax-h3-video``
     - ✅

   * - ``minimax-h3-image``
     - ✅

   * - ``kandinsky6-video``
     - ❌

   * - ``krea2``
     - ❌

   * - ``ltx2``
     - ❌

Any ``--pipeline-prompt-enhance-*`` option, including ``--pipeline-prompt-enhance-seeds``,
turns prompt enhancement on with the built-in system prompt when
``--pipeline-prompt-enhance`` itself is omitted. ``flux3`` and ``kandinsky6-video``
accept one system prompt on that flag for the generation, and their
``--pipeline-prompt-enhance-*`` sampling options apply to that rewrite.
``--prompt-upsampler`` uses its own URI, with the
same arguments as ``--transformer`` plus ``mmproj``, and loads a causal or image-to-text model.
It turns enhancement on by itself and replaces the default upsampler for
``ltx2`` and ``flux3``.

When the built-in system prompt is used, a ✅ row means dgenerate asks the loaded
text encoder to rewrite in the same language as the user's prompt (with checks that
drop back to the original prompt when the rewrite is in the wrong language). ❌ means
the rewrite targets an English caption: ``z-image``, ``z-image-omni``, and ``krea2``
use that policy directly; ``ltx2`` uses the Gemma prompt enhancer, which is oriented
toward English shot descriptions. ``flux3`` and ``kandinsky6-video`` do not use that
rewriter. ``flux3`` loads its Qwen3.5 prompt upsampler only when enhancement is on.
With no system prompt the upsampler keeps its own, and with no sampling options it
decodes greedily. A value on ``--pipeline-prompt-enhance`` replaces that system
prompt for the generation. ``kandinsky6-video`` turns on the pipeline's
``expand_prompts`` rewrite with the loaded Qwen2.5-VL encoder, including the first
frame when one was given. A value replaces that expansion instruction for the
generation. Temperature, top-p, top-k, presence penalty, token limits, seeds, and
GPU headroom apply to both rewrites when set. Both show a token counter while they
write, then log the rewritten prompt. With CPU offload, the rewrite keeps on the GPU only the layers that fit in
free dedicated memory. ``flux3`` does not load the upsampler at all when the flag
is omitted. Kandinsky 6 still loads its text encoder, because denoising uses it.

.. list-table:: Generation features by ``--model-type``
   :widths: 25 12 16 22 18 28 24 12 24 24 24 20
   :header-rows: 1

   * - Model Type
     - DyPE
     - Cache-DiT
     - ADetailer
     - FreeU
     - Hi-Diffusion
     - DeepCache
     - Microsoft RAS
     - SADA
     - TeaCache
     - Spectrum
     - RegionE

   * - ``sd``
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌

   * - ``pix2pix``
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``sdxl``
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅
     - ❌
     - ✅
     - ❌
     - ✅
     - ❌

   * - ``kolors``
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅
     - ❌
     - ✅
     - ❌
     - ✅
     - ❌

   * - ``if``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``ifs``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``ifs-img2img``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``sdxl-pix2pix``
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``upscaler-x2``
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``upscaler-x4``
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``s-cascade``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``sd3``
     - ❌
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``sd3-pix2pix``
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``flux``
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ❌

   * - ``flux-fill``
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ❌

   * - ``flux-kontext``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅

   * - ``flux2``
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``flux2-klein-kv``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``flux3``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``z-image``
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``z-image-omni``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``qwen-image``
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``qwen-image-edit``
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ✅

   * - ``qwen-image-layered``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``qwen-image-21``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``hydit``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``hyimage-21``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``hyimage-21-refiner``
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``krea2``
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``kandinsky5-image``
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

   * - ``minimax-h3-image``
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌

Video Model Feature Support
---------------------------

Every video model type (``ltx2``, ``ltx-video``, ``wan``, ``wan-animate``, ``wan-animate-2``,
``hyvideo-15``, ``motif-video``, ``kandinsky5-video``, ``kandinsky6-video``, and
``minimax-h3-video``) generates a whole
clip in one pipeline call. Clip length and frame rate are the shared ``--video-lengths``
and ``--video-fps`` options. ``--video-lengths`` cannot be used with ``wan-animate``,
``wan-animate-2``, or Wan video-to-video, where the output follows the input clip.
``minimax-h3-video`` always generates at 24 fps.

``--model-type ltx2`` is LTX-2 / LTX-2.5 (``LTX2Pipeline``) and ``ltx-video`` is the
earlier LTX-Video (``LTXPipeline``). The checkpoint's ``model_index.json`` must
match the model type.

.. list-table:: Features by video model
   :widths: 34 8 8 8 10 10 10 10 10 10 10
   :header-rows: 1

   * - Feature
     - LTX-2 / LTX-2.5 (``ltx2``)
     - LTX-Video (``ltx-video``)
     - Wan (``wan``)
     - Wan-Animate (``wan-animate``)
     - Wan-Animate-2 (``wan-animate-2``)
     - HunyuanVideo 1.5 (``hyvideo-15``)
     - Motif-Video (``motif-video``)
     - Kandinsky 5.0 Video (``kandinsky5-video``)
     - Kandinsky 6.0 Video (``kandinsky6-video``)
     - MiniMax-H3 (``minimax-h3-video``)

   * - Text to video
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

   * - Image to video
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

   * - First / last frame images
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅

   * - First / last frame (``last-frame=``)
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅

   * - Video conditioning
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅

   * - Separate first / last frame processors
     - ✅
     - ✅
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅

   * - Video to video
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - VACE (``control=`` / ``mask=`` / ``reference=``)
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - Character animation (``wan-pose=`` / ``wan-face=``)
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``wan-driving=`` as the motion clip
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ``wan-driving=`` preprocess (openpose + yolo)
     - ❌
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - IC-LoRA control
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - LoRA with IC-LoRA
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - Length predicted from prompt
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - Audio output
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅
     - ✅

   * - ``--sigmas``
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

   * - ``--timesteps``
     - ✅
     - ✅
     - ✅
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ❌

   * - Audio guidance
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - LoRA
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ❌
     - ✅

   * - Control LoRA (``--control-loras``)
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - ControlNet (``--control-nets``)
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ✅

   * - Quantization / GGUF
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

   * - Replacement transformer (``--transformer``)
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

   * - Cache-DiT
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ❌
     - ✅
     - ✅
     - ✅

   * - MoE second transformer
     - ❌
     - ❌
     - ✅
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌
     - ❌

   * - Spectrum
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

   * - DyPE
     - ❌
     - ❌
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ❌
     - ✅
     - ❌

   * - Torch compile
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅
     - ✅

LTX does not support ControlNets, adapters, textual inversions, prompt weighters, or inpainting.
LTX supports Cache-DiT and ``--torch-compile``, but not Spectrum or DyPE. GGUF transformers
are tested with LTX-Video. LTX video conditioning covers first and last frames, conditions at other
frames (``ltx-index=`` and ``++``), and, on ``ltx2``, IC-LoRA.
``--loras`` loads Diffusers-format LoRAs. ``--ltx-ic-lora`` is separate and can be fused with ``--loras``.

No video model accepts ``--control-loras``. ``--control-nets`` is MiniMax-H3-Fun-Controlnet-Union-2.0 on ``minimax-h3-video`` only. ``--loras`` is supported on every video model type except ``kandinsky6-video``, which has no published LoRA loader.

``--sigmas`` and ``--timesteps`` need a scheduler that takes them: Wan's default
``UniPCMultistepScheduler`` takes sigmas only, ``FlowMatchEulerDiscreteScheduler`` takes both.
``wan-animate`` only runs ``UniPCMultistepScheduler``. ``minimax-h3-video`` takes sigmas only.
Distilled Kandinsky 6 checkpoints use PiFlow, which takes neither. Wan accepts
``FlowMatchEulerDiscreteScheduler`` (``shift`` and ``use-dynamic-shifting``) and the checkpoint
scheduler ``UniPCMultistepScheduler`` (``flow-shift``). A Wan 2.2 LoRA URI can set
``component=transformer_2`` to load onto the low-noise expert. ``wan-animate-2`` expects a
character still plus a driving clip. Wan-Animate-2 compiles its transformer
on every load, with or without ``--torch-compile``; ``DGENERATE_TORCH_COMPILE=0`` turns that off.

HunyuanVideo 1.5 supports text-to-video and single-image-to-video. ``--loras`` accepts
Diffusers, original, Comfy, and Musubi layouts. LightX2V files also merge ``.diff`` and
``.diff_b`` weight updates, including the condition-type embedding. Motif-Video supports
text-to-video and first-frame image-to-video; ``--loras`` accepts Diffusers and Musubi
layouts. Kandinsky 5.0 Video has Lite and Pro
checkpoints for text-to-video and image-to-video. GGUF transformer replacement is available for these
pipelines. Published Kandinsky 5.0 Video GGUF checkpoints include T2V Pro, Lite T2V and I2V, and
distilled Pro. The Z-Image-Omni-Base checkpoint for ``z-image-omni`` is not on Hugging Face yet.
HunyuanVideo 1.5, Motif-Video, and Kandinsky 5.0 Video do not return audio in dgenerate.

``minimax-h3-video`` is MiniMax-H3. One denoising loop writes the video and a stereo
soundtrack. No image seed is text to video. A still and ``last-frame=`` are
keyframes. ``reference=`` takes images, video clips, and audio. It loads the reference
transformer and cannot be combined with a keyframe. Guidance is distilled. ``--transformer`` loads a Diffusers
transformer, a ComfyUI safetensors file, or a GGUF.

Flow Image Model Notes
----------------------

``flux2``, ``flux2-klein-kv``, ``flux3``, ``minimax-h3-image``, ``z-image-omni``, ``qwen-image-edit``, and
``qwen-image-layered`` take an ``--image-seeds`` value with no mask as a
condition image. That is the Txt2Img column above. There is no img2img
strength. The Z-Image-Omni-Base checkpoint is not on Hugging Face yet.

``flux2`` inpainting is Flux.2 Klein only. Full Flux.2 has no inpaint pipeline.

``flux3`` is FLUX.3 Image Klein, distilled and base. ``--image-seeds`` are
reference images, up to 10, with no mask and no strength. One reference keeps
its own size unless ``--output-size`` is set. Distilled
``black-forest-labs/flux-3-image-klein`` uses 16 steps and guidance 1, and a
negative prompt is ignored. Base ``black-forest-labs/flux-3-image-klein-base``
uses 50 steps and guidance 3.5. Omit ``--scheduler``; the modular pipeline
keeps the checkpoint scheduler. ``--loras`` accepts Diffusers-format LoRAs
trained on Klein Base, and the same file loads on the distilled checkpoint.
A Comfy-layout GGUF on ``--transformer`` is renamed onto
``Flux3Transformer2DModel``. Pair a distilled GGUF with the distilled
repository and a base GGUF with the base repository. The Qwen3.5 prompt
upsampler loads only when ``--pipeline-prompt-enhance`` or
``--prompt-upsampler`` is set. Saved latents are unpatchified denoise-space
tensors in the Flux.2 layout, so cooperative denoising continues them with
``latents:``. Examples are under ``examples/flux3``.

``minimax-h3-image`` is MiniMax-H3-Image, ``MiniMaxAI/MiniMax-H3-Image``.
It writes one still image. Guidance is distilled, and the checkpoint samples
a fixed 6-step schedule, so omit ``--guidance-scales``, a negative prompt,
``--scheduler``, and ``--inference-steps``. The default size is 2048 and both
sides are multiples of 32. A request smaller than 2048×2048 is generated on a
larger canvas of the same aspect ratio and resized back. ``--image-seeds``
are reference images, with no mask and no strength. The prompt names them
Picture 1, Picture 2, and so on, and is encoded verbatim. Cache-DiT caches
``transformer_blocks`` with ``Pattern_3``. Examples are under
``examples/minimax_h3_image``.

``qwen-image-edit`` inpainting is the edit pipeline with a mask. Edit-Plus has
no inpaint pipeline.

RegionE is supported on ``flux-kontext`` and ``qwen-image-edit`` (including Edit-Plus)
when the loaded pipeline is not an inpaint class. See ``examples/flux/regione`` and
``examples/qwen_image/regione``.

``qwen-image-21`` accepts optional reference images but has no img2img or inpaint
pipeline. ``hyimage-21`` is text-to-image only. ``hyimage-21-refiner`` requires
``--image-seeds`` as the image to refine; that is not img2img strength. ``krea2`` is
text-to-image only. ``kandinsky5-image`` supports text-to-image and image-to-image
editing, but not inpainting. ``hydit``, ``hyimage-21``, ``hyimage-21-refiner``, ``qwen-image-21``, ``krea2``,
``kandinsky5-image``, and ``flux3`` support latent interchange and cooperative denoising; see their
examples under ``examples/latents_interchange``.

``hydit`` (Hunyuan-DiT) is text-to-image only. It supports LoRA, HunyuanDiT ControlNet
(Canny, Depth, and Pose Diffusers checkpoints), and one Tencent IP-Adapter
(``Tencent-Hunyuan/IP-Adapter``). The IP-Adapter CLIP image encoder is loaded from that
repo when needed. It does not support img2img, inpainting, prompt weighters, Spectrum,
Cache-DiT, or DyPE.

``--control-loras`` is supported for ``sd``, ``sdxl``, and ``flux`` only. It is mutually
exclusive with ``--control-nets`` and ``--t2i-adapters``. Several Control LoRAs share one
control image from ``--image-seeds``.

ControlNet on ``z-image`` and ``qwen-image`` is text-to-image and inpaint.
``z-image`` accepts one union model. ``qwen-image`` can take more than one.
``hydit`` ControlNet is text-to-image only.

The model-specific rows above show LoRA, Cache-DiT, DyPE, and Spectrum support. In particular,
``qwen-image-21`` and ``hyimage-21`` (including the refiner) support Spectrum but not
Cache-DiT or DyPE; ``kandinsky5-image`` supports Cache-DiT and Spectrum but not DyPE;
``krea2`` and ``flux3`` support all three;
``minimax-h3-image`` supports Cache-DiT and Spectrum but not DyPE.
These flow image models do not support textual inversions,
IP adapters, T2I adapters, prompt weighters, PAG, DeepCache, TeaCache, SADA, Microsoft RAS,
or Hi-Diffusion, except where noted for ``hydit`` above.

``flux`` textual inversions load on text-to-image. Img2img, inpaint, and
ControlNet reject them. ``flux-fill`` and ``flux-kontext`` still accept
textual inversions.

``flux`` text-to-image, img2img, inpaint, Kontext, and ControlNet
text-to-image accept a negative prompt when ``--flux-true-cfg-scales`` is
greater than 1. ``--guidance-scales`` stays the distilled guidance. Omitting
``--flux-true-cfg-scales`` leaves the pipeline default of 1, which ignores a
negative prompt. Flux Fill, Flux Control LoRA, and Flux ControlNet img2img
or inpaint do not accept true CFG.

PAG Support Caveats
-------------------

PAG is supported for txt2img without ControlNets on every model type marked in the
PAG column above, but there are some edge cases in which PAG is not supported.

There is no support for using T2I Adapters with PAG.

Stable Diffusion 3 does not currently support PAG with ControlNets at all, or in inpaint mode.

Stable Diffusion XL does not support PAG in (inpaint + ControlNets) mode, or with ControlNet Union models.

Stable Diffusion 1.5 - 2.* does not support PAG in img2img, inpaint, or (img2img + ControlNets) mode.
It does however support PAG in (inpaint + ControlNets) mode.

Kolors only supports PAG in txt2img mode, without ControlNets.

Generation Feature Notes
------------------------

FreeU parameters differ by model type and can be specified using the ``--freeu-params`` option. The recommended parameters for SD1.4, SD1.5, SD2.1, and SDXL can be reviewed `here <https://github.com/ChenyangSi/FreeU?tab=readme-ov-file#parameters>`__. Kolors is compatible with FreeU's SDXL settings.

``--torch-compile`` compiles repeated denoiser, ControlNet, and VAE decoder blocks. Module names on that option limit the set; with no names the default set is used. ``prompt_upsampler`` and ``prompt_enhancer`` are aliases for the FLUX.3 upsampler or the LTX Gemma enhancer. ``compile=true`` on ``--unet``, ``--vae``, ``--text-encoders``, ``--control-nets``, ``--transformer``, or ``--prompt-upsampler`` compiles that module even when the option is omitted. ``--image-encoder`` has no ``compile`` argument. Name ``image_encoder`` on ``--torch-compile`` instead. The first use of each waits while the graph builds. A later change of resolution or frame count compiles once more, then reuses that graph. A compiled prompt upsampler is still layer-split, so its first ``generate()`` can build the graph again. CUDA and XPU need Triton. On macOS, PyTorch 2.13 and newer compile these blocks to a Metal kernel. CPU needs the C++ compiler that Torch Inductor uses, which is MSVC ``cl`` on Windows. Without these the blocks stay eager, and dgenerate warns. Quantized weights stay eager, and dgenerate warns. The LTX diffusion decoder stays eager. Weights streamed from disk skip ``--torch-compile``, including a URI ``compile=true``. Wan-Animate-2 compiles its transformer and VAE blocks on every load and ignores module names on ``--torch-compile`` and a URI ``compile=true``. ``DGENERATE_TORCH_COMPILE=0`` leaves every model eager, including Wan-Animate-2.

Faster generation speeds can be achieved by using Cache-DiT, DeepCache, Microsoft RAS, SADA, TeaCache, Spectrum, or RegionE, but may lead to reduced image quality. The default values for each of these features are conservative, providing some speed increases without major impacts on quality.

The DeepCache branch ID and interval can be specified with the ``--deep-cache-branch-ids`` and ``--deep-cache-intervals`` options. Benchmarks for different parameters can be reviewed `here <https://huggingface.co/docs/diffusers/main/en/optimization/deepcache#benchmark>`__.

Microsoft Region-Adaptive Sampling (RAS) has numerous configurable options that can be reviewed `here <https://github.com/microsoft/ras?tab=readme-ov-file#customize-hyperparameters>`__. Omitted ``--ras-error-reset-steps`` is the single pattern ``12,22``. An omitted ``--ras-end-steps`` follows the step count the pipeline actually runs, which is 28 for Stable Diffusion 3 when ``--inference-steps`` is omitted. ``--ras-index-fusion`` is not compatible with SD3.5.

The TeaCache threshold can be specified with the ``--tea-cache-rel-l1-thresholds`` parameter. Information about this parameter can be reviewed `here <https://github.com/ali-vilab/TeaCache/blob/main/TeaCache4FLUX/README.md>`__.

SADA cannot be combined with Hi-Diffusion, DeepCache, TeaCache, Spectrum, Cache-DiT, DyPE, or RegionE.

DyPE (``--dype``) adapts spatial RoPE frequencies during denoising. Use ``--dype-methods`` to try ``yarn`` (default), ``ntk``, or the ``base`` RoPE baseline as combinatoric values. The Flux.1 and Qwen-Image adapters follow the upstream architecture; Flux.1 Fill / Kontext, Qwen-Image Edit / Layered, Flux.2, FLUX.3, Z-Image, Wan, Wan-Animate, Wan-Animate-2, Krea 2, HunyuanVideo 1.5, Motif-Video, and Kandinsky 6 are experimental adapters. FLUX.3 uses the Flux.2 position-id contract. Reference long-side defaults are 1024 pixels for Flux.1, Flux.2, FLUX.3, Krea 2, and Z-Image, 1328 for Qwen-Image, 864 for Kandinsky 6, 832 for Wan and Motif-Video, and 640 for HunyuanVideo 1.5. ``--dype-mscales`` controls the ``yarn`` method's attention magnitude scale: ``constant`` (default), ``decay``, or ``off``. Use ``decay`` or ``off`` if ``yarn`` produces a fine repeating texture, as it does with FLUX.1-dev. ``--dype-axis-scalings`` controls non-square images: ``shared`` (default) applies the long side's scaling to both axes, as ComfyUI-DyPE does; ``independent`` scales each axis separately, as upstream DyPE does. DyPE cannot be combined with Cache-DiT, TeaCache, Spectrum, SADA, or RegionE, because those features reuse or skip denoiser work from an earlier step. See the `DyPE source <https://github.com/guyyariv/DyPE>`__ and the vendored adapter notes under ``dgenerate/extras/dype``.



RegionE (``--regione``) accelerates instruction-based image editing on ``--model-type flux-kontext`` and ``qwen-image-edit`` by partitioning edited and unchanged regions. It requires an input image in ``--image-seeds`` and a non-inpaint pipeline (Kontext inpaint and Qwen-Image-Edit inpaint are rejected). RegionE always runs 28 inference steps. Omitting ``--inference-steps`` uses 28. Any other explicit count is changed to 28, with a warning. Pipeline-specific defaults apply to ``--regione-warmup-steps``, ``--regione-post-steps``, ``--regione-refresh-steps``, ``--regione-thresholds``, ``--regione-cache-thresholds``, and ``--regione-erosion-dilation``. RegionE cannot be combined with Cache-DiT, DyPE, TeaCache, Spectrum, SADA, Microsoft RAS, or ADetailer, and it does not support model CPU offloading or group offloading. Examples are under ``examples/flux/regione`` and ``examples/qwen_image/regione``. See `RegionE <https://github.com/Peyton-Chen/RegionE>`__.

Spectrum (``--spectrum``) forecasts denoiser block outputs and skips those blocks on later steps. Transformers skip their blocks. SDXL and Kolors skip the UNet down, mid, and up blocks and still run the output convolution. It is supported on SD3, SDXL, Kolors, Flux.1, Flux.2, FLUX.3, Z-Image, Qwen-Image (including 2.1), HunyuanImage 2.1 (base and refiner), Krea 2, Kandinsky 5.0 Image and Video, Kandinsky 6, Wan, Wan-Animate, Wan-Animate-2, HunyuanVideo 1.5, Motif-Video, MiniMax-H3, and MiniMax-H3-Image. The default window is ``2``. At 50 or more steps the default flex is ``0.75``, the paper's moderate schedule. Shorter runs, and runs with classifier-free guidance above 1, default to flex ``0``. ``--spectrum-flex-windows 3`` is the paper's aggressive schedule. Details are at `Spectrum <https://github.com/hanjq17/Spectrum>`__.