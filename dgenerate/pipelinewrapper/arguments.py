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
import collections.abc
import typing

import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.prompt as _prompt
import dgenerate.textprocessing as _textprocessing
import dgenerate.types as _types


class GenerationArguments(_types.SetFromMixin):
    """
    Arguments for one :py:class:`.PipelineWrapper` call.
    """
    prompt: _prompt.OptionalPrompt = None
    """
    Primary prompt
    """

    second_prompt: _prompt.OptionalPrompt = None
    """
    Secondary Prompt for SDXL, SD3, Flux.
    """

    second_model_prompt: _prompt.OptionalPrompt = None
    """
    Primary prompt for SDXL Refiner or Stable Cascade Decoder.
    """

    second_model_second_prompt: _prompt.OptionalPrompt = None
    """
    Secondary Prompt for SDXL Refiner, the Stable Cascade Decoder does not support this argument.
    """

    third_prompt: _prompt.OptionalPrompt = None
    """
    Tertiary Prompt for SD3.
    """

    scheduler_uri: _types.OptionalUri = None
    """
    Primary model scheduler URI
    """

    second_model_scheduler_uri: _types.OptionalUri = None
    """
    SDXL refiner / Stable Cascade Decoder scheduler URI. If not specified, those
    secondary models default to :py:attr:`GenerationArguments.scheduler_uri`.
    ``--model-type minimax-h3-video`` uses this field as the audio scheduler and
    does not inherit ``--scheduler``.
    """

    prompt_weighter_uri: _types.OptionalUri = None
    """
    Default prompt weighter plugin to use for all models.
    """

    second_model_prompt_weighter_uri: _types.OptionalUri = None
    """
    The URI of a prompt-weighter implementation supported by dgenerate 
    to use with the SDXL refiner or Stable Cascade Decoder.
    
    Defaults to :py:attr:`GenerationArguments.prompt_weighter_uri` if not specified.
    
    This corresponds to the ``--second-model-prompt-weighter`` argument of the dgenerate command line tool.
    """

    latents_processors: _types.OptionalUris = None
    """
    One or more latents processor URI strings for processing raw input latents before pipeline execution.
    
    These processors are applied to latents provided through the :py:attr:`GenerationArguments.latents` 
    argument (raw latents used as noise initialization). The processors are applied in sequence
    before the latents are passed to the diffusion pipeline.
    """

    latents_post_processors: _types.OptionalUris = None
    """
    One or more latents processor URI strings for processing output latents when outputting to latents.
    
    These processors are applied to latents when :py:attr:`GenerationArguments.output_latents` is `True`. 
    The processors are applied in sequence after the diffusion pipeline generates the latents 
    but before they are returned in the result.
    """

    img2img_latents_processors: _types.OptionalUris = None
    """
    One or more latents processor URI strings for processing ``img2img`` latents before pipeline execution.
    
    These processors are applied to latent tensors provided through the :py:attr:`GenerationArguments.images` 
    argument when doing ``img2img`` with tensor inputs. The processors are applied in sequence and may occur 
    before VAE decoding (for models that decode ``img2img`` latents) or before direct pipeline usage.
    """

    decoded_latents_image_processor_uris: _types.OptionalUris = None
    """
    One or more image processor URI strings for processing images decoded from incoming latents.
    
    These processors are applied to images that are decoded from latent tensors provided through the 
    :py:attr:`GenerationArguments.images` argument when doing ``img2img`` with tensor inputs. The processors 
    are applied in sequence after VAE decoding but before the images are used in the pipeline.
    
    The processing flow is: decoded images → pre-resize processing → resize to user dimensions → post-resize processing.
    This allows both preprocessing the raw decoded images and postprocessing after they are resized to the target dimensions.
    
    If no processors are specified, images are simply resized to user dimensions without additional processing.
    """

    vae_slicing: bool = False
    """
    Enable VAE slicing?
    """

    vae_tiling: bool = False
    """
    Enable VAE tiling?
    """

    images: _types.OptionalImagesOrTensors = None
    """
    Images or tensors for img2img operations, or the base for inpainting operations.

    On model types where a seed image is a condition image, an unmasked
    ``images`` value is treated as :py:attr:`.GenerationArguments.reference_images`
    when ``reference_images`` is unset. See
    :py:func:`dgenerate.pipelinewrapper.model_type_image_is_condition`.
    
    All inputs must be either PIL Images or torch Tensors - mixing both types in the same sequence is not supported.
    
    When tensors are provided, they represent latent space data and bypass VAE encoding.
    Tensor inputs cannot be resized or processed with image processors.
    
    All input images involved in a generation except for ``ip_adapter_images`` must match in dimension,
    except when several images in one seed are independent references. Stable Cascade, Qwen edit,
    Qwen-Image 2.1, Flux.2, FLUX.3, and MiniMax-H3-Image accept those images at different sizes.
    An img2img batch still has to match.
    
    Incoming images are resized to the pixel alignment the model requires: 8 for most models,
    16 for Stable Diffusion 3, HunyuanDiT, Flux.2, FLUX.3, Z-Image, Qwen-Image, Krea 2, and Kandinsky 5,
    and 32 for Qwen-Image 2.1, HunyuanImage 2.1, and MiniMax-H3-Image.
    Stable Cascade images are used as an image prompt and are not resized.
    
    All other pipelines interpret multiple image inputs as a batching request.
    """

    latents: _types.OptionalTensors = None
    """
    Noisy latents to serve as a starting point for generation, this should be a list of tensors
    in the format ``[C, H, W]`` or ``[B, C, H, W]``, A list of tensors
    with a batch dimension will be concatenated intelligently.
    """

    mask_images: _types.OptionalImages = None
    """
    Mask images for inpainting operations.
    
    The amount of img2img ``images`` must be equal to the amount of ``mask_images`` supplied.
    
    Note: Mask images are always PIL Images, tensor masks are not supported.
    
    All input images involved in a generation except for ``ip_adapter_images`` must match in dimension.
    
    Incoming mask images are resized to the pixel alignment the model requires: 8 for most models,
    16 for Stable Diffusion 3, HunyuanDiT, Flux.2, FLUX.3, Z-Image, Qwen-Image, Krea 2, and Kandinsky 5,
    and 32 for Qwen-Image 2.1, HunyuanImage 2.1, and MiniMax-H3-Image.
    """

    inpaint_crop: bool = False
    """
    Enable cropping to mask bounds for inpainting. When enabled, input images will be
    automatically cropped to the bounds of their masks (plus any padding) before processing, 
    then the generated result will be pasted back onto the original uncropped image. This 
    allows inpainting at higher effective resolutions for better quality results.
    
    Batching Behavior:
    
    - Cannot be used with multiple input images/masks in the same call
    - Each image/mask pair must be processed individually as different masks may have different crop bounds
    - However, ``batch_size`` > 1 is supported for generating multiple variations of a single crop
    - Multiple images require separate pipeline calls, not batch processing
    
    Auto-enabling:
    
    This is automatically enabled when :py:attr:`GenerationArguments.inpaint_crop_padding`, 
    :py:attr:`GenerationArguments.inpaint_crop_feather`, or :py:attr:`GenerationArguments.inpaint_crop_masked` 
    are specified.
    """

    inpaint_crop_padding: int | tuple[int, int] | tuple[int, int, int, int] | None = None
    """
    Padding values to use around mask bounds when inpaint_crop is enabled.
    
    Supported formats:
    
    - int: Same padding on all sides
    - tuple[int, int]: (horizontal, vertical) padding  
    - tuple[int, int, int, int]: (left, top, right, bottom) padding
    
    Specifying this value automatically enables :py:attr:`GenerationArguments.inpaint_crop` if it is not already enabled.
    Default value when :py:attr:`GenerationArguments.inpaint_crop` is enabled but no padding is specified: 32 pixels.
    
    Note: Inpaint crop cannot be used with multiple input images. See :py:attr:`GenerationArguments.inpaint_crop` for batching details.
    """

    inpaint_crop_masked: bool = False
    """
    When inpaint_crop is enabled, use the mask when pasting the generated result back 
    onto the original image. This means only the masked areas will be replaced. 
    Cannot be used together with :py:attr:`GenerationArguments.inpaint_crop_feather`.
    
    Specifying this value automatically enables :py:attr:`GenerationArguments.inpaint_crop` if it is not already enabled.
    
    Note: Inpaint crop cannot be used with multiple input images. See :py:attr:`GenerationArguments.inpaint_crop` for batching details.
    """

    inpaint_crop_feather: int | None = None
    """
    Feather value to use when pasting the generated result back onto the original 
    image when :py:attr:`GenerationArguments.inpaint_crop` is enabled. Feathering creates smooth transitions from 
    opaque to transparent. Cannot be used together with :py:attr:`GenerationArguments.inpaint_crop_masked`.
    
    Specifying this value automatically enables :py:attr:`GenerationArguments.inpaint_crop` if it is not already enabled.
    
    Note: Inpaint crop cannot be used with multiple input images. See :py:attr:`GenerationArguments.inpaint_crop` for batching details.
    """

    reference_images: _types.OptionalImages = None
    """
    Reference images for Flux.2, and for the other model types where a seed image
    is a condition image. See :py:func:`dgenerate.pipelinewrapper.model_type_image_is_condition`.

    Text-to-image passes these as ``image``. They are not an img2img init and
    there is no strength. Klein inpaint passes these as ``image_reference``,
    next to the init image and mask. A video reference is zipped with the
    init clip; a still is repeated.
    """

    control_images: _types.OptionalImages = None
    """
    ControlNet guidance images to use if ``controlnet_uris`` were given to the 
    constructor of :py:class:`.PipelineWrapper`.
    
    Note: Control images must be PIL Images, tensors are not supported since ControlNet/T2I-Adapter 
    operate in pixel space.
    
    All input images involved in a generation must match in dimension.
    
    Incoming ControlNet images are resized to the pixel alignment the model requires: 8 for most models,
    16 for Stable Diffusion 3, HunyuanDiT, Flux.2, FLUX.3, Z-Image, Qwen-Image, Krea 2, and Kandinsky 5,
    and 32 for Qwen-Image 2.1, HunyuanImage 2.1, and MiniMax-H3-Image.
    """

    ip_adapter_images: _types.OptionalImagesSequence = None
    """
    IP Adapter images to use if ``ip_adapter_uris`` were given to the
    constructor of :py:class:`.PipelineWrapper`.
    
    Note: IP Adapter images must be PIL Images, tensors are not supported since IP-Adapter 
    operates in pixel space.
    
    This should be a list of ``Sequence[PIL.Image]``
    
    Each list entry corresponds to an IP adapter URI.
    
    Multiple IP Adapter URIs can be provided, each IP Adapter can get its own set of images.
    
    Incoming IP Adapter images are aligned by 8 automatically.
    """

    floyd_image: _types.OptionalImageOrTensor = None
    """
    The output image or tensor of the last stage when performing img2img or 
    inpainting generation with Deep Floyd. When performing txt2img 
    generation :py:attr:`GenerationArguments.images` is used.
    
    When a tensor is provided, it is the image tensor output of the previous Floyd stage,
    and it is passed to the pipeline unchanged. Deep Floyd works in pixel space and has no VAE.
    
    Incoming floyd images that are not tensors will be automatically aligned by 8.
    """

    width: _types.OptionalInteger = None
    """
    Output image width.
    
    Values that are not aligned are rounded down to the alignment the model requires:
    8 for most models, 16 for Stable Diffusion 3, HunyuanDiT, Flux.2, FLUX.3, Z-Image,
    Qwen-Image, Krea 2, and Kandinsky 5, 32 for Qwen-Image 2.1, HunyuanImage 2.1,
    and MiniMax-H3-Image, and 128 for Stable Cascade. Video models round to their
    VAE alignment.
    A warning is issued to ``stdout`` via :py:mod:`dgenerate.messages` when the value is changed.
    """

    height: _types.OptionalInteger = None
    """
    Output image height.
    
    Values that are not aligned are rounded down to the alignment the model requires:
    8 for most models, 16 for Stable Diffusion 3, HunyuanDiT, Flux.2, FLUX.3, Z-Image,
    Qwen-Image, Krea 2, and Kandinsky 5, 32 for Qwen-Image 2.1, HunyuanImage 2.1,
    and MiniMax-H3-Image, and 128 for Stable Cascade. Video models round to their
    VAE alignment.
    A warning is issued to ``stdout`` via :py:mod:`dgenerate.messages` when the value is changed.
    """

    aspect_correct: bool = False
    """
    When resizing input images according to :py:attr:`GenerationArguments.width` 
    and :py:attr:`GenerationArguments.height`, should the resize be aspect correct?
    """

    batch_size: _types.OptionalInteger = None
    """
    Number of images to produce in a single generation step on the same GPU.
    """

    flux2_caption_upsample_temperature: _types.OptionalFloat = None
    """
    Full Flux.2 caption upsampling temperature. Omitted leaves it off.
    Klein does not accept this argument.
    """

    flux2_text_encoder_out_layers: _types.OptionalIntegers = None
    """
    Flux.2 hidden-state layers to read. Omitted keeps the pipeline default,
    ``(10, 20, 30)`` for full Flux.2 and ``(9, 18, 27)`` for Klein.
    """

    z_image_cfg_normalization: _types.OptionalBoolean = None
    """
    Enable Z-Image classifier-free guidance normalization. Omitted leaves it off.
    """

    z_image_cfg_truncation: _types.OptionalFloat = None
    """
    Z-Image classifier-free guidance truncation. Omitted keeps ``1``.
    """

    qwen_guidance_scale: _types.OptionalFloat = None
    """
    Qwen-Image distilled guidance embedded in the transformer.
    Omitted leaves it unset. ``--guidance-scales`` remains true CFG.
    """

    flux_true_cfg_scale: _types.OptionalFloat = None
    """
    Flux.1 true classifier-free guidance scale.
    Omitted leaves the pipeline default of 1, which ignores a negative prompt.
    True CFG runs only when this value is greater than 1 and a negative prompt
    is present. ``--guidance-scales`` remains the distilled guidance scale.
    """

    qwen21_resolution: _types.OptionalInteger = None
    """Target-side length used by Qwen-Image 2.1 to infer output dimensions."""

    qwen21_use_kv_cache: _types.OptionalBoolean = None
    """Use Qwen-Image 2.1's step-invariant prefix KV cache (enabled by default)."""

    qwen_layered_layers: _types.OptionalInteger = None
    """
    Qwen-Image layered output count. Omitted keeps 4.
    """

    qwen_layered_resolution: _types.OptionalInteger = None
    """
    Qwen-Image layered resolution. Omitted keeps 640.
    """

    qwen_layered_cfg_normalize: _types.OptionalBoolean = None
    """
    Enable Qwen-Image layered CFG normalization. Omitted leaves it off.
    """

    qwen_layered_use_en_prompt: _types.OptionalBoolean = None
    """
    Ask Qwen-Image layered to use an English prompt. Omitted leaves it off.
    """

    max_sequence_length: _types.OptionalInteger = None
    """
    Max number of prompt tokens sent to the text encoder.
    
    For Stable Diffusion 3 and Flux this is the T5 encoder. Those models default
    to 256 and 512 respectively, and the allowed range is 1 to 512.
    
    For LTX-2 this is Gemma. Omitting it leaves the pipeline default of 1024.
    The allowed range is 1 to 1024.
    
    For LTX-Video this is the T5 encoder, and the allowed range is 1 to 512.
    
    Wan and the flow-image model types accept this too, except Qwen-Image 2.1.
    
    High values result in more resource usage and processing time.
    """

    sdxl_refiner_edit: _types.OptionalBoolean = None
    """
    Force the SDXL refiner to operate in edit mode instead of cooperative denoising mode.
    """

    seed: _types.OptionalInteger = None
    """
    An integer to serve as an RNG seed.
    """

    image_seed_strength: _types.OptionalFloat = None
    """
    Image seed strength, which relates to how much an img2img source (**image** attribute)
    is used during generation. Between 0.001 (close to zero but not 0) and 1.0, the closer to
    1.0 the less the image is used for generation, IE. the more creative freedom the AI has.
    """

    sdxl_t2i_adapter_factor: _types.OptionalFloat = None
    """
    SDXL specific T2I adapter factor, this controls the amount of time-steps for which a T2I adapter applies
    guidance to an image, this is a value between 0.0 and 1.0. A value of 0.5 for example
    indicates that the T2I adapter is only active for half the amount of time-steps it takes
    to completely render an image. 
    """

    upscaler_noise_level: _types.OptionalInteger = None
    """
    Upscaler noise level for the :py:attr:`dgenerate.pipelinewrapper.ModelType.UPSCALER_X4`,
    :py:attr:`dgenerate.pipelinewrapper.ModelType.IFS`, and
    :py:attr:`dgenerate.pipelinewrapper.ModelType.IFS_IMG2IMG` model types.
    
    Defaults to 20 for ``upscaler-x4``, 250 for ``ifs`` and ``ifs-img2img``, and 0 for ``ifs`` inpainting.
    """

    sdxl_high_noise_fraction: _types.OptionalFloat = None
    """
    SDXL high noise fraction. This proportion of timesteps/inference steps are handled by the primary model,
    while the inverse proportion is handled by the SDXL refiner model.
    
    When the refiner is operating in edit mode the number of total inference steps
    for the refiner will be calculated in a different manner, currently the
    refiner operates in edit mode during generations involving ControlNets,
    T2I Adapters, adetailer, or inpainting, and when
    :py:attr:`.GenerationArguments.sdxl_refiner_edit` is enabled.
    
    In edit mode, the refiner uses img2img with an image seed strength
    to add details to the image instead of cooperative denoising, this image 
    seed strength is calculated as (1.0 - :py:attr:`.GenerationArguments.sdxl_high_noise_fraction`), and the 
    number of inference steps for the refiner is then calculated as 
    (image_seed_strength * inference_steps).
    """

    second_model_inference_steps: _types.OptionalInteger = None
    """
    Override the default amount of inference steps performed by the SDXL refiner or Stable Cascade decoder.
    """

    second_model_guidance_scale: _types.OptionalFloat = None
    """
    Override the guidance scale used by the SDXL refiner or Stable Cascade decoder.
    """

    sdxl_refiner_sigmas: collections.abc.Sequence[float] | str | None = None
    """
    Sigma values, this is supported when using a 
    :py:attr:`GenerationArguments.second_model_scheduler_uri` that supports 
    setting sigmas.
    
    These sigma values control the noise schedule specifically for the SDXL 
    refiner's diffusion process, allowing for customized denoising behavior
    during the refinement stage. This can be particularly useful for fine-tuning
    the level of detail and quality in the refined image.
    
    Format: A list of floating point values in descending order, typically ranging 
    from higher values (more noise) to lower values (less noise).
    
    Or: a string expression involving sigmas from the selected scheduler such as ``sigmas * 0.95``,
    sigmas will be represented as a numpy array, numpy is available through the namespace ``np``, 
    this uses asteval.
    """

    sdxl_refiner_guidance_rescale: _types.OptionalFloat = None
    """
    Guidance rescale value for the SDXL refiner. When omitted, the refiner uses its pipeline default.
    :py:attr:`.GenerationArguments.guidance_rescale` is not passed to the refiner.
    """

    sdxl_aesthetic_score: _types.OptionalFloat = None
    """
    Optional, defaults to 6.0. This argument is used for img2img and inpainting operations only.
    Used to simulate an aesthetic score of the generated image by influencing the positive text condition.
    Part of SDXL's micro-conditioning as explained in section 2.2 of https://huggingface.co/papers/2307.01952.
    """

    sdxl_original_size: _types.OptionalSize = None
    """
    Optional SDXL conditioning parameter. 
    If :py:attr:`.GenerationArguments.sdxl_original_size` is not the same as :py:attr:`.GenerationArguments.sdxl_target_size` 
    the image will appear to be down- or up-sampled. :py:attr:`.GenerationArguments.sdxl_original_size` defaults to ``(width, height)`` 
    if not specified or the size of any input images provided. Part of SDXL's micro-conditioning as explained in section 2.2 of 
    https://huggingface.co/papers/2307.01952.
    """

    sdxl_target_size: _types.OptionalSize = None
    """
    Optional SDXL conditioning parameter.
    For most cases, :py:attr:`.GenerationArguments.sdxl_target_size` should be set to the desired height and width of the generated image. If
    not specified it will default to ``(width, height)`` or the size of any input images provided. Part of SDXL's 
    micro-conditioning as explained in section 2.2 of https://huggingface.co/papers/2307.01952.
    """

    sdxl_crops_coords_top_left: _types.OptionalCoordinate = None
    """
    Optional SDXL conditioning parameter.
    :py:attr:`.GenerationArguments.sdxl_crops_coords_top_left` can be used to generate an image that appears to be "cropped" from the position
    :py:attr:`.GenerationArguments.sdxl_crops_coords_top_left` downwards. Favorable, well-centered images are usually achieved by setting
    :py:attr:`.GenerationArguments.sdxl_crops_coords_top_left` to (0, 0). Part of SDXL's micro-conditioning as explained in section 2.2 of
    https://huggingface.co/papers/2307.01952.
    """

    sdxl_negative_aesthetic_score: _types.OptionalFloat = None
    """
    Negative influence version of :py:attr:`.GenerationArguments.sdxl_aesthetic_score`
    """

    sdxl_negative_original_size: _types.OptionalSize = None
    """
    This value is only supported for certain :py:class:`dgenerate.pipelinewrapper.PipelineWrapper`
    configurations, an error will be produced when it is unsupported. It is not known to be supported
    by ``pix2pix``.
    
    Optional SDXL conditioning parameter.
    To negatively condition the generation process based on a specific image resolution. Part of SDXL's
    micro-conditioning as explained in section 2.2 of
    https://huggingface.co/papers/2307.01952. For more
    information, refer to this issue thread: https://github.com/huggingface/diffusers/issues/4208.
    """

    sdxl_negative_target_size: _types.OptionalSize = None
    """
    This value is only supported for certain :py:class:`dgenerate.pipelinewrapper.PipelineWrapper`
    configurations, an error will be produced when it is unsupported. It is not known to be supported
    by ``pix2pix``.
    
    Optional SDXL conditioning parameter.
    To negatively condition the generation process based on a target image resolution. It should be as same
    as the :py:attr:`.GenerationArguments.sdxl_target_size` for most cases. Part of SDXL's micro-conditioning as 
    explained in section 2.2 of https://huggingface.co/papers/2307.01952.
    For more information, refer to this issue thread: https://github.com/huggingface/diffusers/issues/4208.
    """

    sdxl_negative_crops_coords_top_left: _types.OptionalCoordinate = None
    """
    Negative influence version of :py:attr:`.GenerationArguments.sdxl_crops_coords_top_left`
    """

    sdxl_refiner_aesthetic_score: _types.OptionalFloat = None
    """
    SDXL refiner value, omitted leaves the refiner pipeline default. The refiner does not receive :py:attr:`.GenerationArguments.sdxl_aesthetic_score`
    """

    sdxl_refiner_original_size: _types.OptionalSize = None
    """
    SDXL refiner value, omitted leaves the refiner pipeline default. The refiner does not receive :py:attr:`.GenerationArguments.sdxl_original_size`
    """

    sdxl_refiner_target_size: _types.OptionalSize = None
    """
    SDXL refiner value, omitted leaves the refiner pipeline default. The refiner does not receive :py:attr:`.GenerationArguments.sdxl_target_size`
    """

    sdxl_refiner_crops_coords_top_left: _types.OptionalCoordinate = None
    """
    SDXL refiner value, omitted leaves the refiner pipeline default. The refiner does not receive :py:attr:`.GenerationArguments.sdxl_crops_coords_top_left`
    """

    sdxl_refiner_negative_aesthetic_score: _types.OptionalFloat = None
    """
    SDXL refiner value, omitted leaves the refiner pipeline default. The refiner does not receive :py:attr:`.GenerationArguments.sdxl_negative_aesthetic_score`
    """

    sdxl_refiner_negative_original_size: _types.OptionalSize = None
    """
    SDXL refiner value, omitted leaves the refiner pipeline default. The refiner does not receive :py:attr:`.GenerationArguments.sdxl_negative_original_size`
    """

    sdxl_refiner_negative_target_size: _types.OptionalSize = None
    """
    SDXL refiner value, omitted leaves the refiner pipeline default. The refiner does not receive :py:attr:`.GenerationArguments.sdxl_negative_target_size`
    """

    sdxl_refiner_negative_crops_coords_top_left: _types.OptionalCoordinate = None
    """
    SDXL refiner value, omitted leaves the refiner pipeline default. The refiner does not receive :py:attr:`.GenerationArguments.sdxl_negative_crops_coords_top_left`
    """

    guidance_scale: _types.OptionalFloat = None
    """
    A higher guidance scale value encourages the model to generate images closely linked to the text
    :py:attr:`.GenerationArguments.prompt` at the expense of lower image quality. Guidance scale is enabled
    when :py:attr:`.GenerationArguments.guidance_scale`  > 1

    For LTX-2, omitted guidance becomes ``1`` on a distilled checkpoint, or video
    ``3`` with audio ``7`` on a full checkpoint. Values you set are used as written.
    Setting :py:attr:`.GenerationArguments.sigmas` leaves guidance unchanged.
    """

    sigmas: collections.abc.Sequence[float] | str | None = None
    """
    Sigma values, this is supported when using 
    a :py:attr:`GenerationArguments.scheduler_uri` that supports setting sigmas.
    
    Sigma values control the noise schedule in the diffusion process, allowing for 
    fine-grained control over how noise is added and removed during image generation.
    Custom sigma values can be used to achieve specific artistic effects or to 
    optimize the generation process for particular types of images.
    
    Format: A list of floating point values in descending order, typically ranging 
    from higher values (more noise) to lower values (less noise).
    
    Or: a string expression involving sigmas from the selected scheduler such as ``sigmas * 0.95``,
    sigmas will be represented as a numpy array, numpy is available through the namespace ``np``,
    this uses asteval.

    For LTX this replaces the automatic schedule. The step count becomes the length of the
    result. In expression form, ``sigmas`` is the distilled 8-value table when the scheduler
    has no dynamic shifting, or the ``set_timesteps`` schedule otherwise.

    For Flux.1 (including Fill and Kontext), Flux.2, FLUX.3, Z-Image, Qwen-Image
    (including edit and layered), Krea 2, and HunyuanImage, an expression's
    ``sigmas`` value is the evenly spaced schedule from 1 down to ``1 / steps``.
    The pipeline builds its timesteps from that result, including any
    resolution-dependent shift. Qwen-Image 2.1 uses the checkpoint's
    ``sample_sigmas`` list when one is configured, and that same schedule otherwise.
    """

    freeu_params: typing.Optional[tuple[float, float, float, float]] = None
    """
    FreeU is a technique for improving image quality by re-balancing the contributions from 
    the UNet's skip connections and backbone feature maps.
    
    This can be used with no cost to performance, to potentially improve image quality.
    
    This argument can be used to specify The FreeU parameters: s1, s2, b1, and b2 in that order.
    
    This argument only applies to models that utilize a UNet: SD1.5/2, SDXL, Kolors,
    ``pix2pix``, ``sdxl-pix2pix``, ``upscaler-x2``, and ``upscaler-x4``.
    
    See: https://huggingface.co/docs/diffusers/main/en/using-diffusers/freeu
    
    And: https://github.com/ChenyangSi/FreeU
    """

    sdxl_refiner_freeu_params: typing.Optional[tuple[float, float, float, float]] = None
    """
    FreeU parameters for the SDXL refiner
    
    See: :py:attr:`GenerationArguments.freeu_params` for clarification.
    """

    hi_diffusion: bool = False
    """
    Activate HiDiffusion for the primary model? 
            
    This can increase the resolution at which the model can
    output images while retaining quality with no overhead, and 
    possibly improved performance.
    
    See: https://github.com/megvii-research/HiDiffusion
    
    This is supported for: ``--model-type sd, sdxl, and kolors``.
    """

    hi_diffusion_no_win_attn: _types.OptionalBoolean = None
    """
    Disable window attention when using HiDiffusion for the primary model?
    
    This disables the MSW-MSA (Modified Shifted Window Multi-Head Self-Attention) component of HiDiffusion.
    
    See: https://github.com/megvii-research/HiDiffusion
    
    This is supported for: ``--model-type sd, sdxl, and kolors``.
    """

    hi_diffusion_no_raunet: _types.OptionalBoolean = None
    """
    Disable RAU-Net when using HiDiffusion for the primary model?
    
    This disables the Resolution-Aware U-Net component of HiDiffusion.
    
    See: https://github.com/megvii-research/HiDiffusion
    
    This is supported for: ``--model-type sd, sdxl, and kolors``.
    """

    sada_max_downsample: _types.OptionalInteger = None
    """
    SADA maximum downsample factor for the primary model.
    
    Controls the maximum downsample factor in the SADA algorithm. 
    Lower values can improve quality but may reduce speedup.
    
    Model-specific defaults:
    
    - SD/SD2: 1
    - SDXL/Kolors: 2
    - Flux: 0
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    SADA is not compatible with HiDiffusion, DeepCache, TeaCache, Spectrum, RegionE,
    DyPE, or Cache-DiT.
    """

    sada_sx: _types.OptionalInteger = None
    """
    SADA spatial downsample factor X for the primary model.
    
    Controls the spatial downsample factor in the X dimension.
    Higher values can increase speedup but may affect quality.
    
    Model-specific defaults:
    
    - SD/SD2: 3
    - SDXL/Kolors: 3
    - Flux: 0 (not used)
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    sada_sy: _types.OptionalInteger = None  
    """
    SADA spatial downsample factor Y for the primary model.
    
    Controls the spatial downsample factor in the Y dimension.
    Higher values can increase speedup but may affect quality.
    
    Model-specific defaults:
    
    - SD/SD2: 3
    - SDXL/Kolors: 3
    - Flux: 0 (not used)
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    sada_acc_range: _types.OptionalRange = None
    """
    SADA acceleration range start / end step for the primary model.
    
    Defines the start and end step of SADA acceleration. 
    
    Starting step must be at least 3 as SADA leverages third-order dynamics.
    
    Defaults to [10,47] at 50 steps, scaled to the inference step count.
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    sada_lagrange_term: _types.OptionalInteger = None
    """
    SADA Lagrangian interpolation terms for the primary model.
    
    Number of terms to use in Lagrangian interpolation. 
    Set to 0 to disable Lagrangian interpolation.
    
    Model-specific defaults:
    
    - SD/SD2: 4
    - SDXL/Kolors: 4
    - Flux: 3
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    sada_lagrange_int: _types.OptionalInteger = None
    """
    SADA Lagrangian interpolation interval for the primary model.
    
    Interval for Lagrangian interpolation. Must be compatible with 
    sada_lagrange_step (lagrange_step % lagrange_int == 0).
    
    Model-specific defaults:
    
    - SD/SD2: 4
    - SDXL/Kolors: 4
    - Flux: 4
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    sada_lagrange_step: _types.OptionalInteger = None
    """
    SADA Lagrangian interpolation step for the primary model.
    
    Step value for Lagrangian interpolation. Must be compatible with 
    sada_lagrange_int (lagrange_step % lagrange_int == 0).
    
    Model-specific defaults at 50 steps, scaled to the inference step count:
    
    - SD/SD2: 24
    - SDXL/Kolors: 24
    - Flux: 20
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    sada_max_fix: _types.OptionalInteger = None
    """
    SADA maximum fixed memory for the primary model.
    
    Maximum amount of fixed memory to use in SADA optimization.
    
    Model-specific defaults:
    
    - SD/SD2: 5120 (5 * 1024)
    - SDXL/Kolors: 10240 (10 * 1024)
    - Flux: 0
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    sada_max_interval: _types.OptionalInteger = None
    """
    SADA maximum interval for optimization for the primary model.
    
    Maximum interval between optimizations in the SADA algorithm.
    
    Defaults to 4.
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any SADA parameter implies that SADA is enabled.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    sada: bool = False
    """
    Enable SADA (Stability-guided Adaptive Diffusion Acceleration) with default parameters for the primary model.
    
    This is equivalent to setting all SADA parameters to their default values.
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    """

    tea_cache: bool = False
    """
    Activate TeaCache for the primary model?
    
    This is supported for Flux, TeaCache uses a novel caching mechanism 
    in the forward pass of the flux transformer to reduce the amount of
    computation needed to generate an image, this can speed up inference
    with small amounts of quality loss.
    
    See: https://github.com/ali-vilab/TeaCache
    
    Also see: :py:attr:`GenerationArguments.tea_cache_rel_l1_threshold`
    
    This is supported for: ``--model-type flux, flux-fill, flux-kontext``.
    
    """

    cache_dit: bool = False
    """
    Enable Cache-DiT's default cache acceleration for supported Diffusers DiT pipelines.

    Cache-DiT supports image, video, and audio transformer pipelines such as Flux,
    Wan, Wan-Animate, Wan-Animate-2, Stable Diffusion 3, and Qwen-Image. The
    package's default cache settings are used. This cannot be combined with
    TeaCache, Spectrum, SADA, RegionE, RAS, or DyPE.

    See: https://cache-dit.readthedocs.io/en/latest/
    """

    dype: bool = False
    """
    Enable DyPE's positional scaling methods for supported transformer pipelines.

    This adapts spatial positional frequencies during denoising to support
    generation above the model's reference resolution. It is opt-in and does
    not add a package dependency.

    Flux.1 and Qwen-Image use the upstream architectures. Flux Fill/Kontext,
    Qwen Edit/Layered, Flux.2, FLUX.3, Krea 2, Z-Image, Wan, HunyuanVideo 1.5,
    Motif-Video, and Kandinsky 6 are experimental adapters. FLUX.3 uses the Flux.2 position-id contract.
    Kandinsky 6 scales height and width and leaves the time axis alone.

    DyPE cannot be combined with Cache-DiT, TeaCache, Spectrum, SADA, or RegionE.
    Those features reuse or skip denoiser work from an earlier step, which
    would keep positional frequencies from the wrong timestep.
    """

    dype_method: _types.OptionalString = None
    """
    Position encoding method for DyPE: ``yarn`` (the default), ``ntk``, or
    ``base`` (the unmodified RoPE baseline).

    Supplying any value implies that :py:attr:`GenerationArguments.dype` is enabled.
    """

    dype_base_resolution: _types.OptionalInteger = None
    """
    Reference long-side resolution in pixels used by DyPE to determine when
    positional scaling begins. Defaults to 1024 for Flux/Flux.2/FLUX.3/Krea 2/Z-Image,
    1328 for Qwen-Image, 864 for Kandinsky 6, 832 for Wan and Motif-Video, and 640 for
    HunyuanVideo 1.5. Must be at least 16 pixels.

    Supplying any value implies that :py:attr:`GenerationArguments.dype` is enabled.
    """

    dype_mscale: _types.OptionalString = None
    """
    YARN attention magnitude scale mode for DyPE: ``constant`` (the default,
    upstream DyPE's fixed scale), ``decay`` (fades the scale out as denoising
    progresses), or ``off``. Only affects the ``yarn`` method.

    Supplying any value implies that :py:attr:`GenerationArguments.dype` is enabled.
    """

    dype_axis_scaling: _types.OptionalString = None
    """
    Spatial axis scaling mode for DyPE on non-square images: ``shared`` (the
    default, one image-wide factor for NTK and magnitude scaling, per-axis
    linear interpolation) or ``independent`` (upstream DyPE's per-axis
    scaling). Square images are unaffected.

    Supplying any value implies that :py:attr:`GenerationArguments.dype` is enabled.
    """

    tea_cache_rel_l1_threshold: _types.OptionalFloat = None
    """
    TeaCache relative L1 threshold when :py:attr:`GenerationArguments.tea_cache` is enabled.
    
    Higher values mean more speedup.
    
    Defaults to 0.6 (2.0x speedup). 0.25 for 1.5x speedup, 0.4 for 1.8x speedup, 
    0.6 for 2.0x speedup, 0.8 for 2.25x speedup
    
    See: https://github.com/ali-vilab/TeaCache
    
    Supplying any value implies that :py:attr:`GenerationArguments.tea_cache` is enabled.
    
    This is supported for: ``--model-type flux, flux-fill, flux-kontext``.
    """

    spectrum: bool = False
    """
    Activate Spectrum for the primary model?

    Spectrum forecasts denoiser block outputs with Chebyshev polynomials and
    skips those blocks on later steps. Embeddings and the final projection
    still run.

    See: https://github.com/hanjq17/Spectrum

    This is supported for the model types listed by
    :py:data:`dgenerate.pipelinewrapper.enums.SPECTRUM_MODEL_TYPES`.
    """

    spectrum_weight: _types.OptionalFloat = None
    """
    Spectrum Chebyshev blend weight.

    ``1`` uses only the Chebyshev forecast. ``0`` uses only the last-step
    Taylor step. Defaults to 0.5.

    Supplying a value implies that :py:attr:`GenerationArguments.spectrum` is enabled.
    """

    spectrum_order: _types.OptionalInteger = None
    """
    Spectrum Chebyshev polynomial count ``M``, not counting ``T_0``.

    Defaults to 4.

    Supplying a value implies that :py:attr:`GenerationArguments.spectrum` is enabled.
    """

    spectrum_lambda: _types.OptionalFloat = None
    """
    Spectrum ridge penalty.

    Defaults to 0.1.

    Supplying a value implies that :py:attr:`GenerationArguments.spectrum` is enabled.
    """

    spectrum_warmup_steps: _types.OptionalInteger = None
    """
    Leading full denoiser passes before Spectrum may predict a step.

    When omitted, 50 or more steps use 5, 9 to 49 steps use 4, 5 to 8 steps
    use 2, and 4 or fewer stay on a real pass every step. Shown as ``auto``
    until the step count is known.

    Supplying a value implies that :py:attr:`GenerationArguments.spectrum` is enabled.
    """

    spectrum_window_size: _types.OptionalFloat = None
    """
    Initial Spectrum skip interval.

    ``2`` predicts every other eligible step. Values below 2 do not skip.
    Defaults to 2.

    Supplying a value implies that :py:attr:`GenerationArguments.spectrum` is enabled.
    """

    spectrum_flex_window: _types.OptionalFloat = None
    """
    Amount added to the Spectrum skip interval after each full pass.

    ``0`` keeps the interval fixed. ``0.75`` is the moderate schedule and ``3``
    is the aggressive one. When omitted, flex is 0.75 at 50 or more steps and
    0 on a shorter run or when classifier-free guidance is above 1. Shown as
    ``auto`` until that is known.

    Supplying a value implies that :py:attr:`GenerationArguments.spectrum` is enabled.
    """

    regione: bool = False
    """
    Enable RegionE region-aware acceleration for instruction-based image editing.

    RegionE partitions edited and unchanged regions to skip redundant denoising.
    The implementation is vendored under :mod:`dgenerate.extras.regione`.
    RegionE always runs 28 inference steps. Any other step count is changed to
    28 with a warning.
    An input image is required.

    See: https://github.com/Peyton-Chen/RegionE

    This is supported for: ``--model-type flux-kontext`` and ``qwen-image-edit``.
    Inpaint pipeline variants are not supported. Cannot be combined with TeaCache,
    Cache-DiT, Spectrum, DyPE, SADA, RAS, adetailer, model CPU offload, or group offload.
    """

    regione_warmup_step: _types.OptionalInteger = None
    """
    RegionE warmup steps before region partitioning.

    Defaults depend on the loaded pipeline (see RegionE upstream presets).

    Supplying a value implies that :py:attr:`GenerationArguments.regione` is enabled.
    """

    regione_post_step: _types.OptionalInteger = None
    """
    RegionE trailing full denoising steps.

    Supplying a value implies that :py:attr:`GenerationArguments.regione` is enabled.
    """

    regione_refresh_step: _types.OptionalInteger = None
    """
    RegionE step at which the edit mask is refreshed.

    Supplying a value implies that :py:attr:`GenerationArguments.regione` is enabled.
    """

    regione_threshold: _types.OptionalFloat = None
    """
    RegionE partition threshold for separating edited and unchanged regions.

    Supplying a value implies that :py:attr:`GenerationArguments.regione` is enabled.
    """

    regione_cache_threshold: _types.OptionalFloat = None
    """
    RegionE adaptive velocity-decay cache threshold for edited regions.

    Supplying a value implies that :py:attr:`GenerationArguments.regione` is enabled.
    """

    regione_erosion_dilation: _types.OptionalBoolean = None
    """
    Whether RegionE morphologically erodes/dilates the region mask.

    Defaults to true when :py:attr:`GenerationArguments.regione` is enabled.

    Supplying a value implies that :py:attr:`GenerationArguments.regione` is enabled.
    """

    ras: bool = False
    """
    Activate RAS (Region-Adaptive Sampling) for the primary model? 
            
    This can increase inference speed with SD3.
    
    See: https://github.com/microsoft/ras
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_index_fusion: _types.OptionalBoolean = None
    """
    Enable index fusion in RAS (Region-Adaptive Sampling) for the primary model?
    
    This can improve attention computation in RAS for SD3.
    
    See: https://github.com/microsoft/ras
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``, (but not for SD3.5 models)
    """

    ras_sample_ratio: _types.OptionalFloat = None
    """
    Average sample ratio for each RAS step.
    
    For instance, setting this to 0.5 on a sequence of 4096 tokens will result in 
    the noise of averagely 2048 tokens to be updated during each RAS step. Must be between 0.0 and 1.0.
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_high_ratio: _types.OptionalFloat = None
    """
    Ratio of high value tokens to be cached in RAS.
    
    Based on the metric selected, the ratio of the high value chosen to be cached.
    Default value is 1.0, but can be set between 0.0 and 1.0 to balance the sample ratio
    between the main subject and the background.
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_starvation_scale: _types.OptionalFloat = None
    """
    Starvation scale for RAS patch selection.
    
    RAS tracks how often a token is dropped and incorporates this count as a scaling factor in the
    metric for selecting tokens. This scale factor prevents excessive blurring or noise in the 
    final generated image. Larger scaling factor will result in more uniform sampling.
    Usually set between 0.0 and 1.0.
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_error_reset_steps: _types.OptionalIntegers = None
    """
    Dense sampling steps to reset accumulated error in RAS.
    
    The dense sampling steps inserted between the RAS steps to reset the accumulated error.
    A list of step numbers, e.g. [12, 22].
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_start_step: _types.OptionalInteger = None
    """
    Starting step for RAS (Region-Adaptive Sampling).
    
    This controls when RAS begins applying its sampling strategy. 
    Must be greater than or equal to 1.
    
    Defaults to 4 if not specified.
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_end_step: _types.OptionalInteger = None
    """
    Ending step for RAS (Region-Adaptive Sampling).
    
    This controls when RAS stops applying its sampling strategy. 
    Must be greater than or equal to 1.
    
    Defaults to the number of inference steps if not specified.
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_metric: _types.OptionalString = None
    """
    Metric to use for RAS (Region-Adaptive Sampling).
    
    This controls how RAS measures the importance of tokens for caching.
    Valid values are "std" (standard deviation) or "l2norm" (L2 norm).
    Defaults to "std".
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_skip_num_step: _types.OptionalInteger = None
    """
    Skip steps for RAS (Region-Adaptive Sampling). Controls how many tokens the skipped
    token count changes by at each change.
    The actual number of tokens skipped will be rounded down to the nearest multiple of 64 to ensure
    efficient memory access patterns for attention computation. 
    
    When used with :py:attr:`GenerationArguments.ras_skip_num_step_length` greater than 0, this 
    value determines how the number of skipped tokens changes over time.
    
    Positive values will increase the number of skipped tokens over time, while negative values will
    decrease it. 
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    ras_skip_num_step_length: _types.OptionalInteger = None
    """
    Skip step lengths for RAS (Region-Adaptive Sampling). Controls how many steps each skipped
    token count is held for. When set to 0, static dropping is used where the number of skipped tokens remains
    constant throughout the generation process. 
    
    When greater than 0, dynamic dropping is enabled where the number of skipped tokens varies over 
    time based on :py:attr:`GenerationArguments.ras_skip_num_step`. 
    
    The number of skipped tokens changes every :py:attr:`GenerationArguments.ras_skip_num_step_length` steps. 
    
    Supplying any value implies that :py:attr:`GenerationArguments.ras` is enabled.
    
    This is supported for: ``--model-type sd3`` and ``sd3-pix2pix``.
    """

    pag_scale: _types.OptionalFloat = None
    """
    Perturbed attention guidance scale.
    """

    pag_adaptive_scale: _types.OptionalFloat = None
    """
    Adaptive perturbed attention guidance scale.
    """

    pag_applied_layers: _types.OptionalStrings = None
    """
    Attention layer names perturbed together by PAG on the main model.
    """

    sdxl_refiner_pag_scale: _types.OptionalFloat = None
    """
    Perturbed attention guidance scale for the SDXL refiner.
    """

    sdxl_refiner_pag_adaptive_scale: _types.OptionalFloat = None
    """
    Adaptive perturbed attention guidance scale for the SDXL refiner.
    """

    sdxl_refiner_pag_applied_layers: _types.OptionalStrings = None
    """
    Attention layer names perturbed together by PAG on the SDXL refiner.
    """

    image_guidance_scale: _types.OptionalFloat = None
    """
    This value is only relevant for ``pix2pix`` :py:class:`dgenerate.pipelinewrapper.ModelType`.
    
    Image guidance scale is to push the generated image towards the initial image :py:attr:`.GenerationArguments.images`. 
    Image guidance scale is enabled by setting :py:attr:`.GenerationArguments.image_guidance_scale` > 1. Higher image 
    guidance scale encourages to generate images that are closely linked to the source image :py:attr:`.GenerationArguments.images`, 
    usually at the expense of lower image quality.
    """

    guidance_rescale: _types.OptionalFloat = None
    """
    This value is only supported for certain :py:class:`dgenerate.pipelinewrapper.PipelineWrapper`
    configurations, an error will be produced when it is unsupported.
    
    Guidance rescale factor proposed by `Common Diffusion Noise Schedules and Sample Steps are
    Flawed <https://arxiv.org/pdf/2305.08891.pdf>`_. It is defined as ``φ`` in equation 16 of that paper.
    Guidance rescale factor should fix overexposure when using zero terminal SNR.
    """

    video_length: _types.OptionalFloat = None
    """
    Requested clip length in seconds for video model types.

    ``None`` leaves the length to the model: LTX-2.5's duration head,
    or Wan's pipeline default.
    """

    video_fps: _types.OptionalFloat = None
    """
    Frame rate of a generated video clip.
    """

    ltx_audio_guidance_scale: _types.OptionalFloat = None
    """
    Audio CFG scale for ``--model-type ltx2``.

    ``None`` copies :py:attr:`.GenerationArguments.guidance_scale` when that is
    set. When both are omitted, a distilled checkpoint uses ``1`` and a full
    checkpoint uses ``7``.
    """

    ltx_audio_guidance_rescale: _types.OptionalFloat = None
    """
    Audio guidance rescale for ``--model-type ltx2``.

    ``None`` copies :py:attr:`.GenerationArguments.guidance_rescale` when that
    is set, otherwise the pipeline default ``0.7`` is left in place.
    """

    timesteps: collections.abc.Sequence[int] | str | None = None
    """
    Explicit timestep values, or an expression that transforms the scheduler's
    default timestep array (available to the expression as ``timesteps``).
    Values are passed in order to the pipeline's ``timesteps`` argument.
    Their count determines the inference-step count and overrides ``inference_steps``.
    Leave unset to use the scheduler-generated schedule.
    Mutually exclusive with ``sigmas``.
    """

    ltx_stg_scale: _types.OptionalFloat = None
    """
    Video spatio-temporal guidance scale for LTX-2. ``0`` disables it.
    """

    ltx_audio_stg_scale: _types.OptionalFloat = None
    """
    Audio spatio-temporal guidance scale for LTX-2. ``None`` copies
    :py:attr:`.GenerationArguments.ltx_stg_scale`.
    """

    ltx_modality_scale: _types.OptionalFloat = None
    """
    Video modality-isolation guidance scale for LTX-2. ``1`` disables it.
    """

    ltx_audio_modality_scale: _types.OptionalFloat = None
    """
    Audio modality-isolation guidance scale for LTX-2. ``None`` copies
    :py:attr:`.GenerationArguments.ltx_modality_scale`.
    """

    ltx_stg_blocks: _types.OptionalIntegers = None
    """
    Transformer block indices for spatio-temporal guidance. LTX-2.5 uses ``[28]``.
    """

    ltx_use_cross_timestep: _types.OptionalBoolean = None
    """
    LTX-2.3/2.5 cross-modality timestep. ``False`` is the LTX-2.0 behavior.
    ``None`` leaves the pipeline default, which is on.
    """

    ltx_latent_upscale: _types.OptionalBoolean | _types.OptionalUri = None
    """
    Run the LTX-2 two-stage pass in this generation: half-resolution denoise,
    latent upscale, then a short full-resolution refine.
    If a URI is provided, it is used as the latent upsampler model.
    """

    ltx_latent_upscale_mode: str = 'spatial'
    """
    LTX latent upscaling mode: ``spatial`` doubles width/height; ``temporal``
    runs DFR temporal refinement rounds after the spatial DFR stages.
    """

    ltx_temporal_upscale_rounds: int = 1
    """
    Number of temporal DFR rounds (1 doubles frames; 2 quadruples them).
    """

    ltx_stage_sigmas: collections.abc.Sequence[float] | str | None = None
    """
    Sigma schedule for the LTX-2 refine stage. ``None`` uses the published
    3-value stage-2 table.
    """

    ltx_noise_scale: _types.OptionalFloat = None
    """
    Noise mixed back into the upscaled latents before the refine stage.
    ``None`` uses the first stage-2 sigma.
    """

    ltx_stage_guidance_scale: _types.OptionalFloat = None
    """
    Video guidance for the LTX-2 refine stage. ``None`` is unguided (``1``).
    """

    ltx_stage_audio_guidance_scale: _types.OptionalFloat = None
    """
    Audio guidance for the LTX-2 refine stage. ``None`` copies the stage video
    guidance, which defaults to ``1``.
    """

    ltx_stage_lora_uris: _types.OptionalUris = None
    """
    LoRAs loaded only for the LTX-2 refine stage, then removed.
    """

    ltx_video_decoder: _types.OptionalString = None
    """
    ``diffusion`` decodes the clip with the LTX-2 diffusion decoder.
    ``None`` uses the convolutional VAE.
    """

    ltx_diffusion_decoder: _types.OptionalString = None
    """
    Optional URI for the LTX-2 diffusion decoder. When omitted, it is loaded
    from the main checkpoint's ``diffusion_decoder`` subfolder.
    """

    ltx_diffusion_decode_tile: _types.OptionalString = None
    """
    Diffusion-decoder tile as ``WIDTHxHEIGHTxFRAMES``. ``None`` uses the
    built-in tile when NATTEN is unavailable.
    """

    ltx_decode_timestep: _types.OptionalFloat = None
    """
    Timestep passed to the LTX video decode.
    """

    ltx_decode_noise_scale: _types.OptionalFloat = None
    """
    Noise scale passed to the LTX video decode.
    """

    ltx_image_crf: _types.OptionalInteger = None
    """
    H.264 CRF used to recompress an LTX conditioning still before the VAE encode.
    ``None`` leaves the pipeline default. ``0`` skips recompression.
    """

    ltx_video_min_seconds: _types.OptionalFloat = None
    """
    Lower bound for the LTX-2.5 duration head on this generation. One entry
    from ``--ltx-video-min-seconds``, aligned with ``ltx_video_max_seconds``.
    Ignored when a length is set.
    """

    ltx_video_max_seconds: _types.OptionalFloat = None
    """
    Upper bound for the LTX-2.5 duration head on this generation. One entry
    from ``--ltx-video-max-seconds``, aligned with ``ltx_video_min_seconds``.
    Ignored when a length is set.
    """

    pipeline_prompt_enhance: bool | str | None = None
    """
    Image families rewrite with the loaded text encoder. LTX-2 loads the
    optional Gemma prompt enhancer. ``True`` selects the built-in system prompt.
    A string is that system prompt. Any ``--pipeline-prompt-enhance-*`` option
    turns enhancement on with the built-in system prompt when this field is
    omitted. Generation sampling and limits are set with
    :py:attr:`pipeline_prompt_enhance_temperature` and the other
    ``pipeline_prompt_enhance_*`` fields on this class.
    ``flux3`` and ``kandinsky6-video`` accept ``True`` or one system-prompt
    string for that generation. Their sampling fields apply to that rewrite.
    ``flux3`` then runs its Qwen3.5 prompt upsampler, which is not loaded when
    this field is omitted. ``kandinsky6-video`` turns on the pipeline's
    ``expand_prompts`` rewrite. Both show a token counter, then log the rewritten prompt.
    """

    pipeline_prompt_enhance_seed: _types.OptionalInteger = None
    """
    Seed for this generation's prompt rewrite. ``None`` uses :py:attr:`seed`.
    """

    pipeline_prompt_enhance_temperature: _types.OptionalFloat = None
    """
    Sampling temperature for this generation's ``--pipeline-prompt-enhance``
    rewrite, from ``--pipeline-prompt-enhance-temperature``. ``None`` keeps the
    default for the pipeline model type.
    """

    pipeline_prompt_enhance_top_p: _types.OptionalFloat = None
    """
    Nucleus ``top_p`` for this generation's prompt rewrite, from
    ``--pipeline-prompt-enhance-top-p``. When set, must be greater than 0 and
    at most 1. ``None`` keeps the model-type default.
    """

    pipeline_prompt_enhance_top_k: _types.OptionalInteger = None
    """
    Top-k sampling for this generation's prompt rewrite, from
    ``--pipeline-prompt-enhance-top-k``. ``0`` turns top-k off. ``None`` keeps
    the model-type default.
    """

    pipeline_prompt_enhance_presence_penalty: _types.OptionalFloat = None
    """
    Presence penalty for this generation's prompt rewrite, from
    ``--pipeline-prompt-enhance-presence-penalty``. ``None`` keeps the
    model-type default.
    """

    pipeline_prompt_enhance_max_new_tokens: _types.OptionalInteger = None
    """
    Maximum new tokens for this generation's prompt rewrite, from
    ``--pipeline-prompt-enhance-max-new-tokens``. ``None`` keeps the default
    cap for the pipeline model type.
    """

    pipeline_prompt_enhance_min_new_tokens: _types.OptionalInteger = None
    """
    Minimum new tokens before end-of-sequence on this generation's rewrite,
    from ``--pipeline-prompt-enhance-min-new-tokens``. ``None`` keeps the
    default floor for the pipeline model type.
    """

    pipeline_prompt_enhance_gpu_headroom: _types.OptionalFloat = None
    """
    GiB of free GPU memory to leave unused when splitting the text encoder for
    ``--pipeline-prompt-enhance``, from ``--pipeline-prompt-enhance-gpu-headroom``.
    ``None`` leaves 2 GiB on top of 10 percent of free memory.
    """

    prompt_upsampler: _types.OptionalString = None
    """
    Separate ``--prompt-upsampler`` URI. When set, enhancement
    loads this model instead of the pipeline default. ``--prompt-upsampler``.
    """

    ltx_condition_index: _types.OptionalInteger = None
    """
    Latent frame of the primary ``--image-seeds`` path, from ``ltx-index``.

    ``None`` starts that path at latent frame 0. ``-1`` is the last latent
    frame. See :py:attr:`dgenerate.mediainput.ImageSeedParseResult.ltx_condition_index`.
    """

    ltx_condition_strength: _types.OptionalFloat = None
    """
    Weight of the primary ``--image-seeds`` path, from ``strength``.

    ``None`` means the keyword was omitted. LTX then uses
    ``image_seed_strength`` when that was set, otherwise ``1``.
    """

    ltx_extra_conditions: list | None = None
    """
    Conditions after the primary path in one ``--image-seeds`` value.

    Each item is ``(frames, ltx_index, ltx_strength)``. ``frames`` is one
    image, or a list of frames when the file is a video. The groups were
    separated by ``++`` and each one included ``ltx-index``.
    """

    wan_low_noise_guidance_scale: _types.OptionalFloat = None
    """
    Low-noise expert CFG for Wan 2.2 MoE, from ``--wan-low-noise-guidance-scales``.
    """

    wan_boundary_ratio: _types.OptionalFloat = None
    """
    MoE expert switch point, from ``--wan-boundary-ratios``.
    """

    wan_expand_timesteps: _types.OptionalBoolean = None
    """
    Per-token timestep expansion, from ``--wan-expand-timesteps``.
    """

    wan_conditioning_scale: float | collections.abc.Sequence[float] | None = None
    """
    VACE conditioning scale, from ``--wan-conditioning-scales``.
    """

    wan_animate_mode: _types.OptionalString = None
    """
    Wan-Animate mode, ``animate`` or ``replace``.
    """

    wan_segment_frame_length: _types.OptionalInteger = None
    """
    Frames per segment for Wan-Animate and Wan-Animate-2.

    From ``--wan-segment-frame-lengths``. The value is ``4N+1``. Wan-Animate
    defaults to 77. Wan-Animate-2 defaults to 81.
    """

    wan_prev_segment_frames: _types.OptionalInteger = None
    """
    Overlap frames carried into the next segment for Wan-Animate and Wan-Animate-2.

    From ``--wan-prev-segment-frames``. Both default to 1.
    """

    wan_motion_encode_batch_size: _types.OptionalInteger = None
    """
    Batch size for the Wan-Animate motion encoder.

    From ``--wan-motion-encode-batch-size``. This applies to Wan-Animate.
    Wan-Animate-2 does not use this value.
    """

    wan_animate_preprocess: _types.OptionalBoolean = None
    """
    Derive pose and face frames from :py:attr:`wan_driving_video_frames`.

    One frame is produced for each driving frame. Pose is ``openpose``. Face is
    a square crop around the detected face. A clip already given in
    :py:attr:`wan_pose_video_frames` or :py:attr:`wan_face_video_frames` is kept.
    """

    wan_animate_preprocess_output: _types.OptionalBoolean = None
    """
    Write the derived pose and face clips next to the generation output.

    From ``--wan-animate-preprocess-output``. The clips are written only
    when this is enabled. Their names come from
    :py:attr:`wan_animate_preprocess_output_name`.
    """

    wan_animate_preprocess_output_dir: _types.OptionalPath = None
    """
    Directory that receives the derived pose and face mp4 files.

    Used when :py:attr:`wan_animate_preprocess_output` is enabled. The render
    loop sets this from ``--output-path``, which defaults to ``output``.
    When this is left unset, the writer uses ``output``.
    """

    wan_animate_preprocess_output_name: _types.OptionalName = None
    """
    Filename stem for the derived pose and face mp4 files.

    Used when :py:attr:`wan_animate_preprocess_output` is enabled.
    ``motion.mp4`` produces ``motion.wan-pose.mp4`` and ``motion.wan-face.mp4``
    in :py:attr:`wan_animate_preprocess_output_dir`. A missing value uses the
    stem ``wan-animate``. A path is reduced to its filename stem and is not
    opened. The frames are :py:attr:`wan_driving_video_frames`.
    """

    end_images: _types.OptionalImages = None
    """
    Last-frame conditioning image for LTX, from the image seed ``last-frame`` argument.
    """

    reference_media_paths: list | None = None
    """
    Ordered MiniMax-H3 ``reference=`` media. A string is a file path. A dict is
    media already decoded and run through ``--reference-image-processors``.
    """

    audio_latents: typing.Any = None
    """
    Pre-generated MiniMax-H3 audio noise from the image seed ``audio-latents`` argument.
    """

    video_frames: _types.OptionalImages = None
    """
    Leading conditioning clip for LTX, used when the image seed path is a video
    or animated image. The generated clip continues from these frames.
    """

    end_video_frames: _types.OptionalImages = None
    """
    Trailing conditioning clip for LTX, used when the image seed ``last-frame`` argument
    is a video or animated image. The generated clip leads into these frames.
    """

    reference_video_frames: _types.OptionalImages = None
    """
    IC-LoRA reference clip for LTX-2, from the image seed ``control`` argument.
    The frames are not placed in the output. An IC-LoRA loaded with ``--ltx-ic-lora``
    reads them as guidance, for example canny edges, depth, or pose.
    """

    wan_pose_video_frames: _types.OptionalImages = None
    """
    Wan-Animate pose skeleton clip, from the image seed ``wan-pose`` argument.
    """

    wan_face_video_frames: _types.OptionalImages = None
    """
    Wan-Animate cropped face clip, from the image seed ``wan-face`` argument.
    """

    wan_background_video_frames: _types.OptionalImages = None
    """
    Wan-Animate background clip, from the image seed ``wan-background`` argument.
    Used in ``replace`` mode.
    """

    mask_video_frames: _types.OptionalImages = None
    """
    Subject mask clip for Wan-Animate replace mode or Wan VACE, from ``mask=``.
    """

    wan_driving_video_frames: _types.OptionalImages = None
    """
    Frames of the ``wan-driving=`` clip.

    Set these before calling the wrapper. The render loop fills them from the
    image seed. Wan-Animate-2 uses them as the motion source. Wan-Animate
    preprocessing derives pose and face frames from them.
    """

    wan_driving_video_fps: _types.OptionalFloat = None
    """
    Frame rate of :py:attr:`wan_driving_video_frames`, in frames per second.

    Wan-Animate-2 passes this as ``driving_video_fps`` and resamples the driving
    frames to the output frame rate. The render loop sets it from a video or
    animated image. A still image leaves it unset, and every loaded frame is
    kept. The derived pose and face files are written at 16 fps.
    """

    vace_video_frames: _types.OptionalImages = None
    """
    Wan VACE control clip, from the image seed ``control`` argument.
    """

    vace_mask_frames: _types.OptionalImages = None
    """
    Wan VACE mask clip, from the image seed ``mask`` argument.
    """

    vace_reference_images: _types.OptionalImages = None
    """
    Wan VACE reference stills, from the image seed ``reference`` argument.
    """

    minimax_control_frames: _types.OptionalImages = None
    """
    MiniMax-H3 Fun control clip, from ``--image-seeds`` when ``--control-nets`` is set.
    """

    minimax_inpaint_frames: _types.OptionalImages = None
    """
    Source clip kept outside the inpaint mask for MiniMax-H3 ``--control-nets``.
    """

    minimax_mask_frames: _types.OptionalImages = None
    """
    Inpaint mask for MiniMax-H3 ``--control-nets``. White is regenerated.
    """

    inference_steps: _types.OptionalInteger = None
    """
    The number of denoising steps. More denoising steps usually lead to a higher quality image
    at the expense of slower inference.

    For LTX this is sent to the pipeline only when the scheduler has dynamic
    shifting and neither :py:attr:`.GenerationArguments.timesteps` nor
    :py:attr:`.GenerationArguments.sigmas` is set. Without dynamic shifting, the
    distilled 8-value table is linearly resampled to this many steps, and an
    omitted value keeps the table. ``timesteps`` and ``sigmas`` overwrite the
    step count to the length of the resulting list.
    """

    clip_skip: _types.OptionalInteger = None
    """
    Number of layers to be skipped from CLIP while computing the prompt embeddings. A value of 1 means that
    the output of the pre-final layer will be used for computing the prompt embeddings. Only supported for 
    ``model_type`` values ``sd``, ``sdxl``, and ``sd3``, including with ``controlnet_uris`` defined.
    """

    sdxl_refiner_clip_skip: _types.OptionalInteger = None
    """
    Clip skip override value for the SDXL refiner, which normally defaults to that of 
    :py:attr:`.GenerationArguments.clip_skip` when it is defined.
    """

    adetailer_class_filter: _types.OptionalIntegersAndStringsBag = None
    """
    A collection of class IDs and/or class names that indicates what YOLO detection classes to keep.
    This filter is applied before index-filter. Detections that don't match any of the 
    specified classes will be ignored. Integers are treated as ID's, strings are treated
    as names.
    """
    
    adetailer_index_filter: _types.OptionalIntegersBag = None
    """
    A list of index values that indicates what YOLO detection indices to keep, 
    the index values start at zero. Detections are sorted by the top left corner of their
    bounding box, first from left to right, then from top to bottom, then by confidence
    (descending).
    Inpainting will only be performed on the specified detection indices, if no indices 
    are specified, then inpainting will be performed on all detections.
    This filter is applied after class-filter.
    """

    adetailer_model_masks: _types.OptionalBoolean = None
    """
    Indicates that masks generated by the model itself should be preferred over 
    masks generated from the detection bounding box. If this is ``True``, and the model itself
    returns mask data, :py:attr:`GenerationArguments.adetailer_mask_shape` and
    :py:attr:`GenerationArguments.adetailer_detector_padding` will be ignored.
    :py:attr:`GenerationArguments.adetailer_mask_padding` still applies.
    """

    adetailer_mask_shape: _types.OptionalName = None
    """
    This indicates what mask shape adetailer should attempt to draw around a detected feature,
    the default value is "rectangle". You may also specify "circle" to generate a circular
    mask, which might be helpful for achieving better blending.
    """

    adetailer_detector_padding: _types.OptionalPadding = None
    """
    This value specifies the amount of padding
    that will be added to the detection rectangle which is used to
    generate a masked area. The default is 0, you can make the mask
    area around the detected feature larger with positive padding
    and smaller with negative padding.
    
    Example:
    
    32 (32px Uniform, all sides)
    
    (10, 20) (10px Horizontal, 20px Vertical)
    
    (10, 20, 30, 40) (10px Left, 20px Top, 30px Right, 40px Bottom)
    
    Defaults to 0.
    """

    adetailer_mask_padding: _types.OptionalPadding = None
    """
    This value indicates how much padding to place around the masked 
    area when cropping out the image to be inpainted, this value must be large
    enough to accommodate any feathering on the edge of the mask caused
    by :py:attr:`.GenerationArguments.adetailer_mask_blur` or 
    :py:attr:`.GenerationArguments.adetailer_mask_dilation` for the best result.
    
    Example:
    
    32 (32px Uniform, all sides)
    
    (10, 20) (10px Horizontal, 20px Vertical)
    
    (10, 20, 30, 40) (10px Left, 20px Top, 30px Right, 40px Bottom)
    
    Defaults to 32.
    """

    adetailer_mask_blur: _types.OptionalInteger = None
    """
    Indicates the level of gaussian blur to apply
    to the inpaint mask generated by adetailer, which can help with 
    smooth blending of the inpainted feature. Defaults to 4.
    """

    adetailer_mask_dilation: _types.OptionalInteger = None
    """
    Indicates the amount of dilation applied to the generated adetailer inpaint mask, 
    see: cv2.dilate. Defaults to 4.
    """

    adetailer_size: _types.OptionalInteger = None
    """
    Target size for processing detected areas.
    When specified, detected areas will always be scaled to this target size (with aspect ratio preserved)
    for processing, then scaled back to the original size for compositing.
    This can significantly improve detail quality for small detected features like faces or hands,
    or reduce processing time for overly large detected areas.
    The scaling is based on the larger dimension (width or height) of the detected area.
    The optimal resampling method is automatically selected for both upscaling and downscaling.
    Must be an integer greater than 1. Defaults to none (process at native resolution).
    """

    deep_cache: bool = False
    """
    Enable DeepCache acceleration for the main model? DeepCache caches the intermediate 
    UNet block outputs to speed up the diffusion process. This is beneficial for 
    higher inference steps.
    
    This is supported for Stable Diffusion, Stable Diffusion XL,
    Stable Diffusion Upscaler X4, Kolors, and Pix2Pix variants.
    """

    deep_cache_interval: _types.OptionalInteger = None
    """
    Controls the frequency of caching intermediate outputs in DeepCache 
    for the main model. 
    
    This value must be greater than zero.
    
    This is supported for Stable Diffusion, Stable Diffusion XL,
    Stable Diffusion Upscaler X4, Kolors, and Pix2Pix variants.
    
    Supplying any value implies that :py:attr:`GenerationArguments.deep_cache` is enabled.
    
    Defaults to 5.
    """

    deep_cache_branch_id: _types.OptionalInteger = None
    """
    Controls which branch ID DeepCache should operate on in the UNet 
    for the main model. 
    
    This value must be greater than or equal to 0.
    
    This is supported for Stable Diffusion, Stable Diffusion XL,
    Stable Diffusion Upscaler X4, Kolors, and Pix2Pix variants.
    
    Supplying any value implies that :py:attr:`GenerationArguments.deep_cache` is enabled.
    
    Defaults to 1.
    """

    sdxl_refiner_deep_cache: _types.OptionalBoolean = None
    """
    Enable DeepCache acceleration for the SDXL Refiner?
    
    This is supported for Stable Diffusion XL and Kolors based models.
    """

    sdxl_refiner_deep_cache_interval: _types.OptionalInteger = None
    """
    Controls the frequency of caching intermediate outputs in DeepCache 
    for the SDXL Refiner. 
    
    This value must be greater than zero.
    
    This is supported for Stable Diffusion XL and Kolors based models.
    
    Supplying any value implies that :py:attr:`GenerationArguments.sdxl_refiner_deep_cache` is enabled.
    
    Defaults to 5.
    """

    sdxl_refiner_deep_cache_branch_id: _types.OptionalInteger = None
    """
    Controls which branch ID DeepCache should operate on in the UNet 
    for the SDXL Refiner.
    
    This value must be greater than or equal to 0.
    
    This is supported for Stable Diffusion XL and Kolors based models.
    
    Supplying any value implies that :py:attr:`GenerationArguments.sdxl_refiner_deep_cache` is enabled.
    
    Defaults to 1.
    """

    output_latents: bool = False
    """
    Whether to output raw latent tensors instead of decoded PIL Images.
    
    When ``True``, the pipeline will return raw latent tensors instead of decoded images.
    This is useful for saving latent representations or for chaining multiple pipeline operations.
    
    Defaults to False (outputs PIL Images).
    """

    denoising_start: _types.OptionalFloat = None
    """
    Denoising should start at this fraction of total timesteps (0.0 to 1.0).
    
    This is useful for continuing denoising on noisy latents generated with :py:attr:`GenerationArguments.denoising_end`
    
    Scheduler Compatibility:
    
    * SD 1.5 models: Only stateless schedulers are supported (``EulerDiscreteScheduler``, 
      ``LMSDiscreteScheduler``, ``EDMEulerScheduler``, ``DPMSolverMultistepScheduler``, 
      ``DDIMScheduler``, ``DDPMScheduler``, ``PNDMScheduler``)
    * SDXL and Kolors models: All schedulers supported via native denoising_start/denoising_end
      (Kolors pipelines without native support use scheduler slicing)
    * SD3 / Flux.1 / Flux.2 / FLUX.3 / flow-image models: FlowMatchEulerDiscreteScheduler supported
    """

    denoising_end: _types.OptionalFloat = None
    """
    Denoising should end at this fraction of total timesteps (0.0 to 1.0).
    
    This is useful for generating noisy latents that can be saved and passed to other models.
    
    Scheduler Compatibility:
    
    * SD 1.5 models: Only stateless schedulers are supported (``EulerDiscreteScheduler``, 
      ``LMSDiscreteScheduler``, ``EDMEulerScheduler``, ``DPMSolverMultistepScheduler``, 
      ``DDIMScheduler``, ``DDPMScheduler``, ``PNDMScheduler``)
    * SDXL and Kolors models: All schedulers supported via native denoising_start/denoising_end
      (Kolors pipelines without native support use scheduler slicing)
    * SD3 / Flux.1 / Flux.2 / FLUX.3 / flow-image models: FlowMatchEulerDiscreteScheduler supported
    """

    @staticmethod
    def prompt_embedded_arg_checker(name: str, value: typing.Any):
        """
        Checks if a class member / value is forbidden to use
        with a prompt embedded argument specification.

        :param name: the argument name
        :param value: the argument value
        """
        return 'prompt' in name

    def get_pipeline_wrapper_kwargs(self):
        """
        Get the arguments dictionary needed to call :py:class:`.PipelineWrapper`

        :return: dictionary of argument names with values
        """
        pipeline_args = {}
        for attr, hint in _types.get_type_hints(self).items():
            val = getattr(self, attr)
            if not attr.startswith('_') and not (callable(val) or val is None):
                pipeline_args[attr] = val
        return pipeline_args

    def determine_pipeline_type(self):
        """
        Determine the :py:class:`dgenerate.pipelinewrapper.PipelineType` needed to utilize these arguments.

        :return: :py:class:`dgenerate.pipelinewrapper.PipelineType`
        """
        if self.images is not None and self.mask_images is not None:
            # Inpainting is handled by INPAINT type
            return _enums.PipelineType.INPAINT

        if self.images is not None:
            return _enums.PipelineType.IMG2IMG

        # All other situations handled by TXT2IMG type
        return _enums.PipelineType.TXT2IMG

    @staticmethod
    def _describe_prompt(prompt_format, prompt: _prompt.Prompt, pos_title, neg_title, weighter_title=None):
        if prompt is None:
            return

        if weighter_title and prompt.weighter:
            prompt_format.append(f'{weighter_title}: "{prompt.weighter}"')

        prompt_wrap_width = _textprocessing.long_text_wrap_width()
        prompt_val = prompt.positive
        if prompt_val:
            header = f'{pos_title}: '
            prompt_val = \
                _textprocessing.wrap(
                    prompt_val,
                    width=prompt_wrap_width - len(header),
                    subsequent_indent=' ' * len(header))
            prompt_format.append(f'{header}"{prompt_val}"')

        prompt_val = prompt.negative
        if prompt_val:
            header = f'{neg_title}: '
            prompt_val = \
                _textprocessing.wrap(
                    prompt_val,
                    width=prompt_wrap_width - len(header),
                    subsequent_indent=' ' * len(header))
            prompt_format.append(f'{header}"{prompt_val}"')

    def _sada_enabled(self) -> bool:
        if self.sada:
            return True
        return any(getattr(self, name) is not None for name in (
            'sada_max_downsample', 'sada_sx', 'sada_sy', 'sada_acc_range',
            'sada_lagrange_term', 'sada_lagrange_int', 'sada_lagrange_step',
            'sada_max_fix', 'sada_max_interval'))

    def _sada_or_auto(self, value):
        if value is not None:
            return value
        if self._sada_enabled():
            return 'auto'
        return None

    def _spectrum_enabled(self) -> bool:
        if self.spectrum:
            return True
        return any(getattr(self, name) is not None for name in (
            'spectrum_weight', 'spectrum_order', 'spectrum_lambda',
            'spectrum_warmup_steps', 'spectrum_window_size', 'spectrum_flex_window'))

    def _spectrum_or_auto(self, value):
        """Concrete Spectrum value, or ``auto`` when the step count or guidance is still omitted."""
        if value is not None:
            return value
        if self._spectrum_enabled():
            return 'auto'
        return None

    def describe_pipeline_wrapper_args(self, model_type=None, *, refiner=False,
                                       image_seed=None, control_guidance=False,
                                       adetailer=False) -> str:
        """
        Describe the pipeline wrapper arguments in a pretty, human-readable way, with word wrapping
        depending on console size or a maximum length depending on what stdout currently is.

        :param model_type: When given, feature-parameter defaults (SADA, PAG,
            RegionE thresholds, and similar) are applied on a copy used only for
            the description; the arguments object itself is not changed.
            Omitted inference steps and guidance scale are not filled; they are
            shown as ``auto``. Spectrum warmup and flex are ``auto`` until the
            step count, and guidance when it changes the schedule, are known.
            Krea 2 Turbo and Raw share ``--model-type krea2``. Which schedule
            applies is the loaded checkpoint's ``is_distilled`` flag, so an
            omitted step count, guidance scale, warmup, and flex stay ``auto``
            in this text. Numeric guidance and step counts are chosen later
            when the pipeline wrapper or video pipeline runs the step.
        :param refiner: An SDXL or Kolors refiner is loaded. Used for the high-noise
            fraction default.
        :param image_seed: Parsed ``--image-seeds`` entry for this step, when one
            exists. An omitted img2img or Wan video-to-video strength is shown as 0.8.
            Floyd ``ifs`` shows noise level 250, or 0 when the seed has a mask.
        :param control_guidance: This seed is a control-only guidance image.
        :param adetailer: ADetailer is generating the inpaint mask.
        :return: description string.
        """
        if model_type is not None:
            import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
            shown = GenerationArguments()
            shown.set_from(self)
            _featuredefaults.apply_known_defaults(
                shown, model_type, refiner=refiner, image_seed=image_seed,
                control_guidance=control_guidance, adetailer=adetailer)
            return shown.describe_pipeline_wrapper_args()
        prompt_format = []
        GenerationArguments._describe_prompt(
            prompt_format, self.prompt,
            "Prompt",
            "Negative Prompt",
            "Prompt Weighter")

        GenerationArguments._describe_prompt(
            prompt_format, self.second_prompt,
            "Secondary Prompt",
            "Secondary Negative Prompt")

        GenerationArguments._describe_prompt(
            prompt_format, self.third_prompt,
            "Tertiary Prompt",
            "Tertiary Negative Prompt")

        GenerationArguments._describe_prompt(
            prompt_format, self.second_model_prompt,
            "Second Model Prompt",
            "Second Model Negative Prompt")

        GenerationArguments._describe_prompt(
            prompt_format, self.second_model_second_prompt,
            "Second Model Second Prompt",
            "Second Model Second Negative Prompt")

        prompt_format = '\n'.join(prompt_format)
        if prompt_format:
            prompt_format = '\n' + prompt_format

        inputs = []

        def format_freeu(params: tuple):
            if params is not None:
                return f"s1={params[0]}, s2={params[1]}, b1={params[2]}, b2={params[3]}"
            return None

        def format_pag_layers(layers):
            if layers:
                return ', '.join(layers)
            return None

        def format_size(size: tuple):
            if size is not None:
                return _textprocessing.format_size(size)
            return None

        descriptions = [
            (self.inference_steps if self.inference_steps is not None else 'auto',
             "Inference Steps:"),
            (self.guidance_scale if self.guidance_scale is not None else 'auto',
             "Guidance Scale:"),
            (self.flux_true_cfg_scale, "Flux True CFG Scale:"),
            (self.scheduler_uri, "Scheduler:"),
            (self.second_model_scheduler_uri, "Second Model Scheduler:"),
            (self.seed, "Seed:"),
            (self.pipeline_prompt_enhance_seed, "Pipeline Prompt Enhance Seed:"),
            (self.clip_skip, "Clip Skip:"),
            (self.sdxl_refiner_clip_skip, "SDXL Refiner Clip Skip:"),
            (self.image_seed_strength, "Image Seed Strength:"),
            (self.inpaint_crop_padding, "Inpaint Crop Padding:"),
            (self.inpaint_crop_feather, "Inpaint Crop Feather:"),
            (self.upscaler_noise_level, "Upscaler Noise Level:"),
            (self.second_model_inference_steps, 'Second Model Inference Steps:'),
            (self.second_model_guidance_scale, 'Second Model Guidance Scale:'),
            (format_freeu(self.freeu_params), 'FreeU Params:'),
            (format_freeu(self.sdxl_refiner_freeu_params), "SDXL Refiner FreeU Params:"),
            (self.sdxl_high_noise_fraction, "SDXL High Noise Fraction:"),
            (self.sdxl_t2i_adapter_factor, "SDXL T2I Adapter Factor:"),
            (self.sdxl_refiner_pag_scale, 'SDXL Refiner PAG Scale:'),
            (self.sdxl_refiner_pag_adaptive_scale, 'SDXL Refiner PAG Adaptive Scale:'),
            (format_pag_layers(self.sdxl_refiner_pag_applied_layers),
             'SDXL Refiner PAG Applied Layers:'),
            (self.sdxl_refiner_guidance_rescale, "SDXL Refiner Guidance Rescale:"),
            (self.sdxl_refiner_sigmas, "SDXL Refiner Sigmas:"),
            (self.sdxl_aesthetic_score, "SDXL Aesthetic Score:"),
            (format_size(self.sdxl_original_size), "SDXL Original Size:"),
            (format_size(self.sdxl_target_size), "SDXL Target Size:"),
            (format_size(self.sdxl_crops_coords_top_left), "SDXL Top Left Crop Coords:"),
            (self.sdxl_negative_aesthetic_score, "SDXL Negative Aesthetic Score:"),
            (format_size(self.sdxl_negative_original_size), "SDXL Negative Original Size:"),
            (format_size(self.sdxl_negative_target_size), "SDXL Negative Target Size:"),
            (format_size(self.sdxl_negative_crops_coords_top_left), "SDXL Negative Top Left Crop Coords:"),
            (self.sdxl_refiner_aesthetic_score, "SDXL Refiner Aesthetic Score:"),
            (format_size(self.sdxl_refiner_original_size), "SDXL Refiner Original Size:"),
            (format_size(self.sdxl_refiner_target_size), "SDXL Refiner Target Size:"),
            (format_size(self.sdxl_refiner_crops_coords_top_left), "SDXL Refiner Top Left Crop Coords:"),
            (self.sdxl_refiner_negative_aesthetic_score, "SDXL Refiner Negative Aesthetic Score:"),
            (format_size(self.sdxl_refiner_negative_original_size), "SDXL Refiner Negative Original Size:"),
            (format_size(self.sdxl_refiner_negative_target_size), "SDXL Refiner Negative Target Size:"),
            (format_size(self.sdxl_refiner_negative_crops_coords_top_left),
             "SDXL Refiner Negative Top Left Crop Coords:"),
            (self.pag_scale, "PAG Scale:"),
            (self.pag_adaptive_scale, "PAG Adaptive Scale:"),
            (format_pag_layers(self.pag_applied_layers), "PAG Applied Layers:"),
            (self.sigmas, "Sigmas:"),
            (self.dype_method, "DyPE Position Encoding Method:"),
            (self.dype_base_resolution, "DyPE Base Resolution:"),
            (self.dype_mscale, "DyPE YARN Magnitude Scale:"),
            (self.dype_axis_scaling, "DyPE Axis Scaling:"),
            (self.tea_cache_rel_l1_threshold, "TeaCache Relative L1 Threshold:"),
            (self.spectrum_weight, "Spectrum Blend Weight:"),
            (self.spectrum_order, "Spectrum Chebyshev Order:"),
            (self.spectrum_lambda, "Spectrum Ridge Penalty:"),
            (self._spectrum_or_auto(self.spectrum_warmup_steps), "Spectrum Warmup Steps:"),
            (self.spectrum_window_size, "Spectrum Window Size:"),
            (self._spectrum_or_auto(self.spectrum_flex_window), "Spectrum Flex Window:"),
            (self.regione_warmup_step, "RegionE Warmup Steps:"),
            (self.regione_post_step, "RegionE Post Steps:"),
            (self.regione_refresh_step, "RegionE Refresh Step:"),
            (self.regione_threshold, "RegionE Threshold:"),
            (self.regione_cache_threshold, "RegionE Cache Threshold:"),
            (self.regione_erosion_dilation, "RegionE Erosion/Dilation:"),
            (self.image_guidance_scale, "Image Guidance Scale:"),
            (self.guidance_rescale, "Guidance Rescale:"),
            (self.video_length, "Video Length (seconds):"),
            (self.video_fps, "Video FPS:"),
            (self.ltx_audio_guidance_scale, "Audio Guidance Scale:"),
            (self.ltx_audio_guidance_rescale, "Audio Guidance Rescale:"),
            (self.ltx_stg_scale, "STG Scale:"),
            (self.ltx_audio_stg_scale, "Audio STG Scale:"),
            (self.ltx_modality_scale, "Modality Scale:"),
            (self.ltx_audio_modality_scale, "Audio Modality Scale:"),
            (self.ltx_stg_blocks, "STG Blocks:"),
            (self.ltx_latent_upscale, "Latent Upscale:"),
            (self.ltx_stage_sigmas, "Stage Sigmas:"),
            (self.ltx_noise_scale, "Noise Scale:"),
            (self.ltx_stage_guidance_scale, "Stage Guidance Scale:"),
            (self.ltx_stage_audio_guidance_scale, "Stage Audio Guidance Scale:"),
            (self.ltx_video_decoder, "Video Decoder:"),
            (self.ltx_diffusion_decode_tile, "Decode Tile:"),
            (self.ltx_image_crf, "Image CRF:"),
            (self.prompt_upsampler, "Prompt Upsampler:"),
            (self.pipeline_prompt_enhance, "Pipeline Prompt Enhance:"),
            (self.wan_low_noise_guidance_scale, "Wan Low-Noise Guidance Scale:"),
            (self.wan_boundary_ratio, "Wan Boundary Ratio:"),
            (self.wan_animate_mode, "Wan-Animate Mode:"),
            (self.wan_segment_frame_length, "Wan Segment Frame Length:"),
            (self.adetailer_class_filter, "Adetailer Class Filter:"),
            (self.adetailer_index_filter, "Adetailer Index Filter:"),
            (self.adetailer_mask_shape, "Adetailer Mask Shape:"),
            (format_size(self.adetailer_detector_padding), "Adetailer Detector Padding:"),
            (format_size(self.adetailer_mask_padding), "Adetailer Mask Padding:"),
            (self.adetailer_mask_blur, "Adetailer Mask Blur:"),
            (self.adetailer_mask_dilation, "Adetailer Mask Dilation:"),
            (self.adetailer_size, "Adetailer Processing Size:"),
            (self.ras_sample_ratio, "RAS Sample Ratio:"),
            (self.ras_high_ratio, "RAS High Ratio:"),
            (self.ras_starvation_scale, "RAS Starvation Scale:"),
            (self.ras_error_reset_steps, "RAS Error Reset Steps:"),
            (self.ras_start_step, "RAS Start Step:"),
            (self.ras_end_step, "RAS End Step:"),
            (self.ras_metric, "RAS Metric:"),
            (self.ras_skip_num_step, "RAS Skip Num Step:"),
            (self.ras_skip_num_step_length, "RAS Skip Num Step Length:"),
            (self.deep_cache_interval, "DeepCache Interval:"),
            (self.deep_cache_branch_id, "DeepCache Branch ID:"),
            (self.sdxl_refiner_deep_cache_interval, "SDXL Refiner DeepCache Interval:"),
            (self.sdxl_refiner_deep_cache_branch_id, "SDXL Refiner DeepCache Branch ID:"),
            (self.sada_max_downsample, "SADA Max Downsample:"),
            (self.sada_sx, "SADA SX:"),
            (self.sada_sy, "SADA SY:"),
            (self._sada_or_auto(self.sada_acc_range), "SADA Acc Range:"),
            (self.sada_lagrange_term, "SADA Lagrange Term:"),
            (self.sada_lagrange_int, "SADA Lagrange Int:"),
            (self._sada_or_auto(self.sada_lagrange_step), "SADA Lagrange Step:"),
            (self.sada_max_fix, "SADA Max Fix:"),
            (self.sada_max_interval, "SADA Max Interval:")
        ]

        if self.ltx_latent_upscale:
            descriptions.append((self.ltx_latent_upscale_mode, "Latent Upscale Mode:"))
            if self.ltx_latent_upscale_mode == 'temporal':
                descriptions.append((self.ltx_temporal_upscale_rounds, "Temporal Upscale Rounds:"))

        if not self.prompt.weighter:
            descriptions.append(
                (self.prompt_weighter_uri, 'Prompt Weighter:'))

        if not self.second_model_prompt or not self.second_model_prompt.weighter:
            descriptions.append(
                (self.second_model_prompt_weighter_uri, 'Second Model Prompt Weighter:'))

        for val, desc in descriptions:
            if val is not None:
                if not isinstance(val, str) and isinstance(val, collections.abc.Iterable):
                    inputs.append(desc + ' ' + repr(list(val)))
                else:
                    inputs.append(desc + ' ' + str(val))

        inputs = '\n'.join(inputs)

        return inputs + prompt_format
