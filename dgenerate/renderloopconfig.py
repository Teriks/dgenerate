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
import copy
import pathlib
import random
import typing

import dgenerate.hfhub as _hfhub
import dgenerate.image as _image
import dgenerate.mediainput as _mediainput
import dgenerate.mediaoutput as _mediaoutput
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.pipelinewrapper.promptenhance as _promptenhance
import dgenerate.prompt as _prompt
import dgenerate.promptupscalers as _promptupscalers
import dgenerate.promptweighters as _promptweighters
import dgenerate.textprocessing as _textprocessing
import dgenerate.torchutil as _torchutil
import dgenerate.types as _types

IMAGE_PROCESSOR_SEP = '+'
"""
The character that is used to separate image processor chains
when specifying processors for individual images in a group
of input images. This is also used for latents processors.
"""


def _iterate_diffusion_args(**kwargs) -> collections.abc.Iterator[_pipelinewrapper.GenerationArguments]:
    def _list_or_list_of_none(val: typing.Any) -> typing.List[typing.Any]:
        return val if val else [None]

    yield from _types.iterate_attribute_combinations(
        [(arg_name, _list_or_list_of_none(value)) for arg_name, value in kwargs.items()],
        _pipelinewrapper.GenerationArguments)


def _prefixed_arguments_in_use(config, prefix: str) -> list[str]:
    """
    Config fields with ``prefix`` whose value is not the class default.

    A default of ``False`` still counts as unused. ``--ltx-no-cross-timestep``
    stores ``False`` over a default of ``None``, and that is in use.
    """
    names = {}
    for cls in reversed(config.__class__.__mro__):
        names.update(vars(cls))
    return [
        name for name, default in names.items()
        if name.startswith(prefix) and getattr(config, name, default) != default
    ]


def _ltx_arguments_in_use(config) -> list[str]:
    return _prefixed_arguments_in_use(config, 'ltx_')


def _wan_arguments_in_use(config) -> list[str]:
    return _prefixed_arguments_in_use(config, 'wan_')


_WAN_ANIMATE_1_ONLY_FIELDS = frozenset({
    'wan_animate_mode',
    'wan_motion_encode_batch_sizes',
    'wan_animate_preprocess',
    'wan_animate_preprocess_output',
    'wan_pose_image_processors',
    'wan_face_image_processors',
    'wan_background_image_processors',
})

_WAN_ANIMATE_SHARED_FIELDS = frozenset({
    'wan_segment_frame_lengths',
    'wan_prev_segment_frames',
    'wan_driving_image_processors',
})

_WAN_ANIMATE_ONLY_FIELDS = _WAN_ANIMATE_1_ONLY_FIELDS | _WAN_ANIMATE_SHARED_FIELDS

_WAN_NOT_ANIMATE_2_FIELDS = _WAN_ANIMATE_1_ONLY_FIELDS | frozenset({
    'wan_low_noise_guidance_scales',
    'wan_boundary_ratios',
    'wan_expand_timesteps',
    'wan_second_transformer_uri',
})

_WAN_PLAIN_ONLY_FIELDS = frozenset({
    'wan_conditioning_scales',
    'wan_second_transformer_uri',
})


def gen_seeds(n: int) -> list[int]:
    """
    Generate a list of N random seed integers

    :param n: number of seeds to generate
    :return: list of integer seeds
    """
    return [random.randint(0, 99999999999999) for _ in range(0, n)]


class RenderLoopConfigError(Exception):
    """
    Raised by :py:meth:`.RenderLoopConfig.check` on configuration errors.
    """
    pass


class RenderLoopConfig(_types.SetFromMixin):
    """
    This object represents configuration for :py:class:`RenderLoop`.

    It nearly directly maps to dgenerate's command line arguments.

    Omitted ``guidance_scales`` and ``inference_steps`` stay ``None`` on the
    config; generation-step text shows **auto** and the pipeline wrapper resolves
    them in :meth:`~dgenerate.pipelinewrapper.wrapper.PipelineWrapper._get_pipeline_defaults`
    once the model is loaded. :meth:`fill_defaults` materializes other omitted lists (feature
    parameters, RegionE step count, and similar) but not guidance or step counts.
    :meth:`check` validates the configuration and may normalize a few fields
    (for example blank ``pipeline_prompt_enhance`` text) without applying those
    defaults. :py:class:`RenderLoop` calls :meth:`check` and then
    :meth:`fill_defaults` on its internal copy before generation.

    See subclass :py:class:`dgenerate.arguments.DgenerateArguments`
    """

    model_path: _types.OptionalPath = None
    """
    Primary diffusion model path, ``model_path`` argument of dgenerate command line tool.
    """

    subfolder: _types.OptionalPath = None
    """
    Primary model subfolder argument, ``--subfolder`` argument of dgenerate command line tool.
    """

    original_config: _types.OptionalPath = None
    """
    This option can be used to supply an original LDM config .yaml file that was provided with a single file checkpoint.
    """

    second_model_original_config: _types.OptionalPath = None
    """
    This option can be used to supply an original LDM config .yaml file that was provided with a single file checkpoint 
    for the secondary model, i.e. the SDXL Refiner or Stable Cascade Decoder.
    """

    cache_dit_config: _types.OptionalPath = None
    """
    Optional Cache-DiT YAML configuration. Its native Cache-DiT sections configure cache policies,
    calibrators, parallelism, attention backends, and quantization. A ``layerwise_offload`` section
    can configure offload per pipeline component.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_cache_dit_enabled` is ``True``.

    Corresponds to ``--cache-dit-config``.
    """

    sdxl_refiner_uri: _types.OptionalUri = None
    """
    SDXL Refiner model URI, ``--sdxl-refiner`` argument of dgenerate command line tool.
    """

    sdxl_refiner_edit: _types.OptionalBoolean = None
    """
    Force the SDXL refiner to operate in edit mode instead of cooperative denoising mode.
    """

    batch_size: _types.OptionalInteger = None
    """
    Image generation batch size, ``--batch-size`` argument of dgenerate command line tool.
    """

    batch_grid_size: _types.OptionalSize = None
    """
    Optional image grid size specification for when **batch_size** is greater than one.
    This is the ``--batch-grid-size`` argument of the dgenerate command line tool.
    """

    prompt_weighter_uri: _types.OptionalUri = None
    """
    The URI of a prompt-weighter implementation supported by dgenerate.
    
    This corresponds to the ``--prompt-weighter`` argument of the dgenerate command line tool.
    """

    second_model_prompt_weighter_uri: _types.OptionalUri = None
    """
    The URI of a prompt-weighter implementation supported by dgenerate to 
    use with the SDXL refiner or Stable Cascade decoder.
    
    Defaults to :py:attr:`RenderLoopConfig.prompt_weighter_uri` if not specified.
    
    This corresponds to the ``--second-model-prompt-weighter`` argument of the dgenerate command line tool.
    """

    prompt_upscaler_uri: _types.OptionalUriOrUris = None
    """
    The URI of a prompt-upscaler implementation supported by dgenerate.
    
    This may also be a list of URIs, the prompt upscalers will be chained together sequentially.
    
    This corresponds to the ``--prompt-upscaler`` argument of the dgenerate command line tool.
    """

    second_model_prompt_upscaler_uri: _types.OptionalUriOrUris = None
    """
    The URI of a prompt-upscaler implementation supported by dgenerate to 
    use with the SDXL refiner or Stable Cascade decoder.
    
    Defaults to :py:attr:`RenderLoopConfig.prompt_upscaler_uri` if not specified.
    
    This may also be a list of URIs, the prompt upscalers will be chained together sequentially.
    
    This corresponds to the ``--second-model-prompt-upscaler`` argument of the dgenerate command line tool.
    """

    second_prompt_upscaler_uri: _types.OptionalUriOrUris = None
    """
    The URI of a prompt-upscaler implementation supported by dgenerate
    that applies to :py:attr:`RenderLoopConfig.second_prompts`
    
    Defaults to :py:attr:`RenderLoopConfig.prompt_upscaler_uri` if not specified.
    
    This may also be a list of URIs, the prompt upscalers will be chained together sequentially.
    
    This corresponds to the ``--second-prompt-upscaler`` argument of the dgenerate command line tool.
    """

    second_model_second_prompt_upscaler_uri: _types.OptionalUriOrUris = None
    """
    The URI of a prompt-upscaler implementation supported by dgenerate to 
    use with the SDXL refiner ``--second-prompts`` value. 
    
    Or rather :py:attr:`RenderLoopConfig.second_model_second_prompts`
    
    Defaults to :py:attr:`RenderLoopConfig.prompt_upscaler_uri` if not specified.
    
    This may also be a list of URIs, the prompt upscalers will be chained together sequentially.
    
    This corresponds to the ``--second-model-second-prompt-upscaler`` argument of the 
    dgenerate command line tool.
    """

    third_prompt_upscaler_uri: _types.OptionalUriOrUris = None
    """
    The URI of a prompt-upscaler implementation supported by dgenerate
    that applies to :py:attr:`RenderLoopConfig.third_prompts`
    
    Defaults to :py:attr:`RenderLoopConfig.prompt_upscaler_uri` if not specified.
    
    This may also be a list of URIs, the prompt upscalers will be chained together sequentially.
    
    This corresponds to the ``--third-prompt-upscaler`` argument of the dgenerate command line tool.
    """

    prompts: _prompt.Prompts
    """
    List of prompt objects, this corresponds to the ``--prompts`` argument of the dgenerate
    command line tool.
    """

    flux2_caption_upsample_temperature: _types.OptionalFloat = None
    """
    ``--flux2-caption-upsample-temperature``. Full Flux.2 only.
    """

    flux2_text_encoder_out_layers: _types.OptionalIntegers = None
    """
    ``--flux2-text-encoder-out-layers``. Flux.2 and Klein.
    """

    z_image_cfg_normalization: _types.OptionalBoolean = None
    """
    ``--z-image-cfg-normalization``.
    """

    z_image_cfg_truncation: _types.OptionalFloat = None
    """
    ``--z-image-cfg-truncation``.
    """

    qwen_guidance_scale: _types.OptionalFloat = None
    """
    ``--qwen-guidance-scale``. Embedded Qwen-Image guidance.
    """

    flux_true_cfg_scales: _types.OptionalFloats = None
    """
    ``--flux-true-cfg-scales``. Flux.1 true classifier-free guidance.
    ``None`` leaves the pipeline default of 1, which ignores a negative prompt.
    """

    qwen21_resolution: _types.OptionalInteger = None
    """
    ``--qwen21-resolution``. Target side length for Qwen-Image 2.1 output resolution inference.
    """

    qwen21_use_kv_cache: _types.OptionalBoolean = None
    """
    Enable Qwen-Image 2.1's prefix KV cache; omitted keeps it enabled.
    ``--qwen21-no-kv-cache`` sets this to ``False``.
    """

    qwen_layered_layers: _types.OptionalInteger = None
    """
    ``--qwen-layered-layers``. Layer count for Qwen-Image layered.
    """

    qwen_layered_resolution: _types.OptionalInteger = None
    """
    ``--qwen-layered-resolution``.
    """

    qwen_layered_cfg_normalize: _types.OptionalBoolean = None
    """
    ``--qwen-layered-cfg-normalize``.
    """

    qwen_layered_use_en_prompt: _types.OptionalBoolean = None
    """
    ``--qwen-layered-use-en-prompt``.
    """

    max_sequence_length: _types.OptionalInteger = None
    """
    Max number of prompt tokens sent to the text encoder.
    
    For Stable Diffusion 3 and Flux.1 this is the T5 encoder. Those models default
    to 256 and 512 respectively, and the allowed range is 1 to 512. Stable Diffusion 3
    does not accept this with ControlNet models.
    
    For ``--model-type ltx2`` this is Gemma. Omitting it leaves the pipeline
    default of 1024. The allowed range is 1 to 1024.

    The allowed range is 1 to 1024 for Qwen-Image (including edit and layered) and
    Kandinsky 5 Image, and 1 to 512 for LTX-Video, Wan, and the other flow image
    models that accept it. Qwen-Image 2.1 does not accept it.
    
    High values result in more resource usage and processing time.
    """

    second_prompts: _prompt.OptionalPrompts = None
    """
    Optional list of SDXL, SD3, and Flux.1 secondary prompts, this corresponds to the ``--second-prompts`` argument
    of the dgenerate command line tool.
    """

    third_prompts: _prompt.OptionalPrompts = None
    """
    Optional list of SD3 tertiary prompts, this corresponds to the ``--third-prompts`` argument
    of the dgenerate command line tool. Flux does not support this argument.
    """

    sdxl_t2i_adapter_factors: _types.OptionalFloats = None
    """
    Optional list of SDXL specific T2I adapter factors to try, this controls the amount of time-steps for 
    which a T2I adapter applies guidance to an image, this is a value between 0.0 and 1.0. A value of 0.5 
    for example indicates that the T2I adapter is only active for half the amount of time-steps it takes
    to completely render an image. 
    """

    second_model_prompts: _prompt.OptionalPrompts = None
    """
    Optional list of SDXL refiner or Stable Cascade decoder prompt overrides, 
    this corresponds to the ``--second-model-prompts`` argument of the dgenerate 
    command line tool.
    """

    second_model_second_prompts: _prompt.OptionalPrompts = None
    """
    Optional list of SDXL refiner secondary prompt overrides, this 
    corresponds to the ``--second-model-second-prompts`` argument of the 
    dgenerate command line tool. The Stable Cascade Decoder does not 
    support this argument.
    """

    seeds: _types.Integers
    """
    List of integer seeds, this corresponds to the ``--seeds`` argument of 
    the dgenerate command line tool.
    """

    seeds_to_images: bool = False
    """
    Should :py:attr:`RenderLoopConfig.seeds` be interpreted as seeds for each
    image input instead of combinatorial? this includes control images.
    """

    guidance_scales: _types.OptionalFloats = None
    """
    List of floating point guidance scales, this corresponds to the ``--guidance-scales`` argument 
    of the dgenerate command line tool.

    ``None`` omits the option; generation-step text shows **auto**. Values are
    resolved when the step runs (image models:
    :meth:`~dgenerate.pipelinewrapper.wrapper.PipelineWrapper._get_pipeline_defaults`
    after the pipeline is loaded; video models:
    :mod:`dgenerate.pipelinewrapper.videopipelines`). :meth:`fill_defaults` does
    not fill this list.
    """

    sigmas: typing.Optional[collections.abc.Sequence[collections.abc.Sequence[float] | str]] = None
    """
    One or more lists of sigma values to try. This is supported
    when using a :py:attr:`RenderLoopConfig.scheduler_uri` that supports 
    setting sigmas.
    
    Or: string expressions involving sigmas from the selected scheduler such as ``sigmas * 0.95``,
    sigmas will be represented as a numpy array, numpy is available through the namespace ``np``, 
    this uses ``asteval``.

    For Flux.1 (including Fill and Kontext), Flux.2, FLUX.3, Z-Image, Qwen-Image
    (including edit and layered), Krea 2, HunyuanImage, HunyuanVideo 1.5, and
    LTX-Video, an expression's
    ``sigmas`` value is the evenly spaced schedule from 1 down to ``1 / steps``.
    The pipeline builds its timesteps from that result, including any
    resolution-dependent shift. Qwen-Image 2.1 uses the checkpoint's
    ``sample_sigmas`` list when one is configured, and that same schedule otherwise.
    
    Lists of floats and strings representing expressions can be intermixed.
    
    Sigma values control the noise schedule in the diffusion process, allowing for 
    fine-grained control over how noise is added and removed during image generation.
    
    This corresponds to the ``--sigmas`` command line argument, which accepts 
    multiple comma-separated lists of floating point values, or singular values,
    or expressions denoted with: ``expr: ...``.
    
    You do not need to specify ``expr:`` when passing this value in the library,
    simply pass a string instead of a list of floats.
    
    Example: ``[[1.0,2.0,3.0], 'sigmas * 0.95']``
    """

    inference_steps: _types.OptionalIntegers = None
    """
    List of inference steps values, this corresponds to the ``--inference-steps`` argument of the
    dgenerate command line tool.

    ``None`` omits the option; generation-step text shows **auto**. Values are
    resolved when the step runs (image models:
    :meth:`~dgenerate.pipelinewrapper.wrapper.PipelineWrapper._get_pipeline_defaults`;
    video models: :mod:`dgenerate.pipelinewrapper.videopipelines`). With RegionE
    enabled, :meth:`fill_defaults` normalizes an omitted list to ``[28]``.
    """

    video_lengths: _types.OptionalFloats = None
    """
    Clip lengths in seconds for video model types. Each value is a factor in the
    generation step product. ``None`` lets the model choose: LTX-2.5 uses its
    duration head, Wan uses its pipeline default. Rejected for Wan
    video-to-video and Wan-Animate.

    This corresponds to the ``--video-lengths`` argument of the dgenerate command line tool.
    """

    video_fps: _types.OptionalFloats = None
    """
    Frame rates for video model types. Each value is a factor in the generation
    step product. When omitted this defaults to ``[24]`` for LTX, Motif-Video,
    Kandinsky 5 Video, Kandinsky 6 Video, MiniMax-H3, and Wan-Animate-2; ``[15]``
    for HunyuanVideo 1.5; ``[16]`` for Wan; and ``[30]`` for Wan-Animate.

    This corresponds to the ``--video-fps`` argument of the dgenerate command line tool.
    """

    timesteps: typing.Optional[
        collections.abc.Sequence[collections.abc.Sequence[int] | str]] = None
    """
    Optional explicit denoising timestep schedules. Each schedule can be a
    sequence of non-negative integers or an ``expr:`` expression evaluated
    against the scheduler's default timestep array (named ``timesteps`` in
    the expression). Values are passed in order to the pipeline's
    ``timesteps`` argument, or substituted inside the scheduler's
    ``set_timesteps`` when the pipeline has no such argument. The resulting
    schedule length determines the inference-step count for that invocation,
    overriding ``--inference-steps``. Do not combine it with ``--sigmas``.
    When omitted, the scheduler generates the timestep schedule. Requires a
    scheduler whose ``set_timesteps`` accepts ``timesteps``.

    This corresponds to the ``--timesteps`` command-line argument.
    """

    ltx_audio_guidance_scales: _types.OptionalFloats = None
    """
    Audio CFG scales for ``--model-type ltx2``. Each value is a factor in the
    generation step product. ``None`` copies the video guidance that will be
    sent, except the unused default ``5`` on a full scheduler, which uses
    audio ``7``.

    This corresponds to the ``--ltx-audio-guidance-scales`` argument of the
    dgenerate command line tool.
    """

    ltx_audio_guidance_rescales: _types.OptionalFloats = None
    """
    Audio guidance rescale factors for ``--model-type ltx2``. Each value is a
    factor in the generation step product. ``None`` copies ``--guidance-rescales``
    when that is set, otherwise the pipeline default ``0.7`` is left in place.

    This corresponds to the ``--ltx-audio-guidance-rescales`` argument of the
    dgenerate command line tool.
    """

    ltx_stg_scales: _types.OptionalFloats = None
    """
    Video spatio-temporal guidance scales for LTX-2. ``0`` disables STG.
    Omitted, full checkpoints default to ``1`` and distilled checkpoints default to ``0``.
    """

    ltx_audio_stg_scales: _types.OptionalFloats = None
    """
    Audio spatio-temporal guidance scales for LTX-2. Can be set on its own without
    ``ltx_stg_scales``; ``None`` copies ``ltx_stg_scales`` (or the checkpoint default).
    """

    ltx_modality_scales: _types.OptionalFloats = None
    """
    Video modality-isolation guidance scales for LTX-2. ``1`` disables it.
    Omitted, full checkpoints default to ``3`` and distilled checkpoints default to ``1``.
    """

    ltx_audio_modality_scales: _types.OptionalFloats = None
    """
    Audio modality-isolation guidance scales for LTX-2. Can be set on its own without
    ``ltx_modality_scales``; ``None`` copies ``ltx_modality_scales`` (or the checkpoint default).
    """

    ltx_stg_blocks: typing.Optional[collections.abc.Sequence[collections.abc.Sequence[int]]] = None
    """
    Transformer blocks where spatio-temporal guidance skips self-attention.
    Each entry is a list of block indices, and each entry is tried in turn.
    Block ``28`` is used when this is omitted and video or audio STG is enabled.
    """

    ltx_use_cross_timestep: _types.OptionalBoolean = None
    """
    ``False`` selects the LTX-2.0 cross-modality timestep. ``None`` leaves it on.
    ``--ltx-no-cross-timestep`` sets this to ``False``.
    """

    ltx_latent_upscale: bool | str = False
    """
    Run the LTX-2 half-resolution pass, latent upscale, and refine inside one generation.
    A URI string selects a latent upsampler other than the main checkpoint's.
    :py:attr:`RenderLoopConfig.output_size` must be set.
    """

    ltx_latent_upscale_mode: str = 'spatial'
    """
    Latent upscale mode, ``spatial`` or ``temporal``. ``temporal`` needs
    :py:attr:`RenderLoopConfig.ltx_latent_upscale`.
    """

    ltx_temporal_upscale_rounds: int = 1
    """
    Number of temporal latent upscale rounds, ``1`` or ``2``. ``2`` needs
    :py:attr:`RenderLoopConfig.ltx_latent_upscale_mode` to be ``temporal``.
    """

    ltx_stage_sigmas: typing.Optional[collections.abc.Sequence[collections.abc.Sequence[float] | str]] = None
    """
    Refine-stage sigma schedules. ``None`` uses the published 3-value table.
    """

    ltx_noise_scales: _types.OptionalFloats = None
    """
    Noise mixed into the upscaled latents. ``None`` uses the first refine sigma.
    """

    ltx_stage_guidance_scales: _types.OptionalFloats = None
    """
    Video guidance for the refine stage. ``None`` is ``1``.
    """

    ltx_stage_audio_guidance_scales: _types.OptionalFloats = None
    """
    Audio guidance for the refine stage. ``None`` copies the stage video guidance.
    """

    ltx_stage_lora_uris: _types.OptionalUris = None
    """
    LoRAs applied only during the refine stage. ``--ltx-stage-loras``.
    """

    ltx_video_decoder: _types.OptionalName = None
    """
    ``diffusion`` uses the LTX-2 diffusion decoder. ``conv`` or ``None`` uses the convolutional VAE.
    """

    ltx_diffusion_decoder: _types.OptionalString = None
    """
    URI for a diffusion decoder separate from the main LTX checkpoint.
    """

    ltx_diffusion_decode_tile: _types.OptionalString = None
    """
    Diffusion-decoder tile as ``WIDTHxHEIGHTxFRAMES``. ``None`` uses the
    built-in tile when NATTEN is unavailable.
    """

    ltx_decode_timesteps: _types.OptionalFloats = None
    """
    Decode timesteps for the LTX video decode.
    """

    ltx_decode_noise_scales: _types.OptionalFloats = None
    """
    Decode noise scales for the LTX video decode.
    """

    ltx_image_crfs: _types.OptionalIntegers = None
    """
    H.264 CRF values for recompressing an LTX conditioning still.
    """

    ltx_video_min_seconds: _types.OptionalFloats = None
    """
    Lower bounds for the LTX-2.5 duration head. Aligned by position with
    ``ltx_video_max_seconds``: ``[2, 4]`` with ``[6, 8]`` is two clips.
    """

    ltx_video_max_seconds: _types.OptionalFloats = None
    """
    Upper bounds for the LTX-2.5 duration head. Aligned by position with
    ``ltx_video_min_seconds``.
    """

    pipeline_prompt_enhance: bool | str | None = None
    """
    Rewrite the prompt before denoising.

    Image families use the loaded text encoder. LTX-2 loads the optional
    Gemma prompt enhancer. ``True`` selects the built-in system prompt.
    A string is that system prompt. ``--pipeline-prompt-enhance``.
    Sampling, length limits, and GPU headroom for that rewrite are set with
    the ``--pipeline-prompt-enhance-*`` options documented on the fields
    below.
    """

    pipeline_prompt_enhance_seeds: _types.OptionalIntegers = None
    """
    Seeds for prompt enhancement. Each value is tried with the other arguments.
    When omitted, enhancement uses :py:attr:`seeds`.
    ``--pipeline-prompt-enhance-seeds`` or ``--pipeline-prompt-enhance-gen-seeds``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pipeline_prompt_enhance_enabled` is ``True``.
    """

    pipeline_prompt_enhance_temperature: _types.OptionalFloat = None
    """
    Sampling temperature for one ``--pipeline-prompt-enhance`` rewrite.

    Image families sample with the loaded text encoder. LTX-2 passes the
    value to the Gemma enhancer or text-encoder fallback. ``None`` keeps the
    default for that ``--model-type`` (and text encoder on Flux.2).
    ``--pipeline-prompt-enhance-temperature``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pipeline_prompt_enhance_enabled` is ``True``.
    """

    pipeline_prompt_enhance_top_p: _types.OptionalFloat = None
    """
    Nucleus ``top_p`` for ``--pipeline-prompt-enhance``.

    When set, the value must be greater than 0 and at most 1. ``None`` keeps
    the model-type default. ``--pipeline-prompt-enhance-top-p``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pipeline_prompt_enhance_enabled` is ``True``.
    """

    pipeline_prompt_enhance_top_k: _types.OptionalInteger = None
    """
    Top-k sampling for ``--pipeline-prompt-enhance``.

    ``0`` turns top-k off. ``None`` keeps the model-type default.
    ``--pipeline-prompt-enhance-top-k``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pipeline_prompt_enhance_enabled` is ``True``.
    """

    pipeline_prompt_enhance_presence_penalty: _types.OptionalFloat = None
    """
    Presence penalty for ``--pipeline-prompt-enhance`` token sampling.

    ``None`` keeps the model-type default.
    ``--pipeline-prompt-enhance-presence-penalty``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pipeline_prompt_enhance_enabled` is ``True``.
    """

    pipeline_prompt_enhance_max_new_tokens: _types.OptionalInteger = None
    """
    Maximum new tokens for one ``--pipeline-prompt-enhance`` rewrite.

    ``None`` keeps the default cap for that ``--model-type``.
    ``--pipeline-prompt-enhance-max-new-tokens``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pipeline_prompt_enhance_enabled` is ``True``.
    """

    pipeline_prompt_enhance_min_new_tokens: _types.OptionalInteger = None
    """
    Minimum new tokens before end-of-sequence is allowed.

    ``None`` keeps the default floor for that ``--model-type``.
    ``--pipeline-prompt-enhance-min-new-tokens``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pipeline_prompt_enhance_enabled` is ``True``.
    """

    pipeline_prompt_enhance_gpu_headroom: _types.OptionalFloat = None
    """
    GiB of free GPU memory left unused when the text encoder is split across
    GPU and CPU for ``--pipeline-prompt-enhance``, on top of 10 percent of
    free memory.

    ``None`` leaves 2 GiB. Raise it when the rewrite runs out of memory.
    Lower it to keep more encoder layers on the GPU.
    ``--pipeline-prompt-enhance-gpu-headroom``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pipeline_prompt_enhance_enabled` is ``True``.
    """

    prompt_upsampler: _types.OptionalString = None
    """
    Separate ``--prompt-upsampler`` URI. Setting it turns
    enhancement on and replaces the default model. ``--prompt-upsampler``.
    ``--model-type ltx2`` defaults to ``google/gemma-4-E2B-it``.
    ``--model-type flux3`` defaults to the checkpoint Qwen3.5 upsampler.
    """

    wan_low_noise_guidance_scales: _types.OptionalFloats = None
    """
    Low-noise expert CFG scales for Wan 2.2 MoE. ``None`` copies
    ``--guidance-scales``. ``--wan-low-noise-guidance-scales``.
    """

    wan_boundary_ratios: _types.OptionalFloats = None
    """
    MoE expert switch points for Wan 2.2. ``None`` keeps the checkpoint value.
    ``--wan-boundary-ratios``.
    """

    wan_expand_timesteps: _types.OptionalBoolean = None
    """
    Per-token timestep expansion. ``None`` keeps the checkpoint value.
    ``--wan-expand-timesteps``.
    """

    wan_conditioning_scales: typing.Optional[
        collections.abc.Sequence[float | collections.abc.Sequence[float]]] = None
    """
    VACE conditioning scales, one scalar or per-layer list per generation
    step. ``--wan-conditioning-scales``.
    """

    wan_animate_mode: _types.OptionalName = None
    """
    Wan-Animate mode, ``animate`` or ``replace``. ``--wan-animate-mode``.
    """

    wan_segment_frame_lengths: _types.OptionalIntegers = None
    """
    Wan-Animate segment lengths. Each value must be ``4N+1``.
    ``--wan-segment-frame-lengths``.
    """

    wan_prev_segment_frames: _types.OptionalIntegers = None
    """
    Previous-segment overlap frames for Wan-Animate.
    ``--wan-prev-segment-frames``.
    """

    wan_motion_encode_batch_sizes: _types.OptionalIntegers = None
    """
    Motion-encoder batch sizes for Wan-Animate.
    ``--wan-motion-encode-batch-size``. Wan-Animate-2 does not use this.
    """

    wan_animate_preprocess: bool = False
    """
    Derive ``wan-pose=`` and ``wan-face=`` from ``wan-driving=``.
    ``--wan-animate-preprocess``.
    """

    wan_animate_preprocess_output: bool = False
    """
    Write the pose and face clips derived by ``--wan-animate-preprocess``
    to ``--output-path``. ``--wan-animate-preprocess-output``.
    """

    clip_skips: _types.OptionalIntegers = None
    """
    List of clip skip values. Clip skip is the number of layers to be skipped from CLIP while computing the 
    prompt embeddings. A value of 1 means that the output of the pre-final layer will be used for computing 
    the prompt embeddings. Only supported for ``model_type`` values ``sd``, ``sdxl``, ``sd3``, and
    ``sd3-pix2pix``, including with ``controlnet_uris`` defined, unless ``prompt_weighter_uri`` names
    a prompt weighter that handles clip skip for another model type.
    """

    sdxl_refiner_clip_skips: _types.OptionalIntegers = None
    """
    Clip skip override values for the SDXL refiner, which normally defaults to the clip skip 
    value for the main model when it is defined.
    """

    image_seeds: _types.OptionalUris = None
    """
    List of ``--image-seeds`` URI strings.
    """

    parsed_image_seeds: _mediainput.OptionalParsedImageSeeds = None
    """
    The results of parsing URIs mentioned in :py:attr:`.RenderLoopConfig.image_seeds`, 
    will only be available if :py:meth:`.RenderLoopConfig.check` has been called.
    """

    image_seed_strengths: _types.OptionalFloats = None
    """
    Optional list of floating point image seed strengths, this corresponds to the ``--image-seed-strengths`` argument
    of the dgenerate command line tool.
    """

    upscaler_noise_levels: _types.OptionalIntegers = None
    """
    Optional list of integer upscaler noise levels, this corresponds to the ``--upscaler-noise-levels`` argument
    of the dgenerate command line tool that is used for the :py:attr:`dgenerate.pipelinewrapper.ModelType.UPSCALER_X4`
    and Deep Floyd ``ifs*`` model types only.
    """

    guidance_rescales: _types.OptionalFloats = None
    """
    List of floating point guidance rescale values which are supported by some pipelines, (there will be an
    error if it is unsupported upon running), this corresponds to the ``--guidance-rescales`` argument of 
    the dgenerate command line tool.
    """

    image_guidance_scales: _types.OptionalFloats = None
    """
    Optional list of floating point image guidance scales, used for pix2pix model types, this corresponds
    to the ``--image-guidance-scales`` argument of the dgenerate command line tool.
    """

    s_cascade_decoder_uri: _types.OptionalUri = None
    """
    Stable Cascade decoder model URI, ``--s-cascade-decoder`` argument of dgenerate command line tool.
    """

    sdxl_high_noise_fractions: _types.OptionalFloats = None
    """
    Optional list of SDXL refiner high noise fractions (floats), this value is the fraction of inference steps
    that the base model handles, the inverse proportion of the provided fraction is handled by the refiner model.
    This corresponds to the ``--sdxl-high-noise-fractions`` argument of the dgenerate command line tool.
    """

    second_model_inference_steps: _types.OptionalIntegers = None
    """
    Optional list of inference steps value overrides for the SDXL refiner or Stable Cascade decoder, this corresponds 
    to the ``--second-model-inference-steps`` argument of the dgenerate command line tool.
    """

    second_model_guidance_scales: _types.OptionalFloats = None
    """
    Optional list of guidance scale value overrides for the SDXL refiner or Stable Cascade decoder, 
    this corresponds to the ``--second-model-guidance-scales`` argument of the dgenerate command line tool.
    """

    sdxl_refiner_sigmas: typing.Optional[collections.abc.Sequence[collections.abc.Sequence[float] | str]] = None
    """
    One or more lists of sigma values to try with the SDXL refiner. This is supported
    when using a :py:attr:`RenderLoopConfig.second_model_scheduler_uri` that supports 
    setting sigmas.
    
    Or: string expressions involving sigmas from the selected scheduler such as ``sigmas * 0.95``,
    sigmas will be represented as a numpy array, numpy is available through the namespace ``np``, 
    this uses ``asteval``.
    
    Lists of floats and strings representing expressions can be intermixed.
    
    Sigma values control the noise schedule in the diffusion process, allowing for 
    fine-grained control over how noise is added and removed during image generation.
    
    This corresponds to the ``--sdxl-refiner-sigmas`` command line argument, which accepts 
    multiple comma-separated lists of floating point values, or singular values,
    or expressions denoted with: ``expr: ...``.
    
    You do not need to specify ``expr:`` when passing this value in the library,
    simply pass a string instead of a list of floats.
    
    Example: ``[[1.0,2.0,3.0], 'sigmas * 0.95']``
    """

    sdxl_refiner_guidance_rescales: _types.OptionalFloats = None
    """
    Optional list of guidance rescale value overrides for the SDXL refiner, 
    this corresponds to the ``--sdxl-refiner-guidance-rescales`` argument of the dgenerate command line tool.
    """

    sdxl_aesthetic_scores: _types.OptionalFloats = None
    """
    Optional list of SDXL aesthetic-score conditioning values, this corresponds 
    to the ``--sdxl-aesthetic-scores`` argument of the dgenerate command line tool.
    """

    sdxl_original_sizes: _types.OptionalSizes = None
    """
    Optional list of SDXL original-size micro-conditioning parameters, this corresponds 
    to the ``--sdxl-original-sizes`` argument of the dgenerate command line tool.
    """

    sdxl_target_sizes: _types.OptionalSizes = None
    """
    Optional list of SDXL target-size micro-conditioning parameters, this corresponds 
    to the ``--sdxl-target-sizes`` argument of the dgenerate command line tool.
    """

    sdxl_crops_coords_top_left: _types.OptionalCoordinates = None
    """
    Optional list of SDXL top-left-crop-coords micro-conditioning parameters, this corresponds 
    to the ``--sdxl-crops-coords-top-left`` argument of the dgenerate command line tool.
    """

    sdxl_negative_aesthetic_scores: _types.OptionalFloats = None
    """
    Optional list of negative influence SDXL aesthetic-score conditioning values, 
    this corresponds to the ``--sdxl-negative-aesthetic-scores`` argument of the dgenerate
    command line tool.
    """

    sdxl_negative_original_sizes: _types.OptionalSizes = None
    """
    Optional list of negative influence SDXL original-size micro-conditioning parameters, 
    this corresponds to the ``--sdxl-negative-original-sizes`` argument of the dgenerate command 
    line tool.
    """

    sdxl_negative_target_sizes: _types.OptionalSizes = None
    """
    Optional list of negative influence SDXL target-size micro-conditioning parameters, 
    this corresponds to the ``--sdxl-negative-target-sizes`` argument of the dgenerate 
    command line tool.
    """

    sdxl_negative_crops_coords_top_left: _types.OptionalCoordinates = None
    """
    Optional list of negative influence SDXL top-left crop coords micro-conditioning parameters, 
    this corresponds to the ``--sdxl-negative-crops-coords-top-left`` argument of the dgenerate 
    command line tool.
    """

    sdxl_refiner_aesthetic_scores: _types.OptionalFloats = None
    """
    Optional list of SDXL-refiner override aesthetic-score conditioning values, this 
    corresponds to the ``--sdxl-refiner-aesthetic-scores`` argument of the dgenerate command 
    line tool.
    """

    sdxl_refiner_original_sizes: _types.OptionalSizes = None
    """
    Optional list of SDXL-refiner override original-size micro-conditioning parameters, 
    this corresponds to the ``--sdxl-refiner-original-sizes`` argument of the dgenerate command line tool.
    """

    sdxl_refiner_target_sizes: _types.OptionalSizes = None
    """
    Optional list of SDXL-refiner override target-size micro-conditioning parameters, this 
    corresponds to the ``--sdxl-refiner-target-sizes`` argument of the dgenerate command line tool.
    """

    sdxl_refiner_crops_coords_top_left: _types.OptionalCoordinates = None
    """
    Optional list of SDXL-refiner override top-left-crop-coords micro-conditioning parameters, this 
    corresponds to the ``--sdxl-refiner-crops-coords-top-left`` argument of the dgenerate command line tool.
    """

    sdxl_refiner_negative_aesthetic_scores: _types.OptionalFloats = None
    """
    Optional list of negative influence SDXL-refiner override aesthetic-score conditioning values, 
    this corresponds to the ``--sdxl-refiner-negative-aesthetic-scores`` argument of the dgenerate
    command line tool.
    """

    sdxl_refiner_negative_original_sizes: _types.OptionalSizes = None
    """
    Optional list of negative influence SDXL-refiner override original-size micro-conditioning 
    parameters, this corresponds to the ``--sdxl-refiner-negative-original-sizes`` argument of 
    the dgenerate command line tool.
    """

    sdxl_refiner_negative_target_sizes: _types.OptionalSizes = None
    """
    Optional list of negative influence SDXL-refiner override target-size micro-conditioning 
    parameters, this corresponds to the ``--sdxl-refiner-negative-target-sizes`` argument of 
    the dgenerate command line tool.
    """

    sdxl_refiner_negative_crops_coords_top_left: _types.OptionalCoordinates = None
    """
    Optional list of negative influence SDXL-refiner top-left crop coords micro-conditioning parameters, 
    this corresponds to the ``--sdxl-refiner-negative-crops-coords-top-left`` argument of the dgenerate 
    command line tool.
    """

    unet_uri: _types.OptionalUri = None
    """
    Optional user specified UNet URI, this corresponds to the ``--unet`` argument of the dgenerate command line tool.
    """

    second_model_unet_uri: _types.OptionalUri = None
    """
    Optional user specified second UNet URI, this corresponds to the ``--second-model-unet`` argument of the dgenerate 
    command line tool. This UNet uri will be used for the SDXL refiner or Stable Cascade decoder model.
    """

    transformer_uri: _types.OptionalUri = None
    """
    Optional replacement transformer URI, ``--transformer`` argument of the
    dgenerate command line tool.
    """

    wan_second_transformer_uri: _types.OptionalUri = None
    """
    Optional second Wan MoE transformer URI, ``--wan-second-transformer``.
    The low-noise expert that takes over below ``--wan-boundary-ratios``.
    """

    vae_uri: _types.OptionalUri = None
    """
    Optional user specified VAE URI, this corresponds to the ``--vae`` argument of the dgenerate command line tool.
    """

    vae_tiling: bool = False
    """
    Enable VAE tiling? ``--vae-tiling``
    """

    vae_slicing: bool = False
    """
    Enable VAE slicing? ``--vae-slicing``
    """

    lora_uris: _types.OptionalUris = None
    """
    Optional user specified LoRA URIs, this corresponds to the ``--loras`` argument 
    of the dgenerate command line tool.
    """

    lora_fuse_scale: _types.OptionalFloat = None
    """
    Optional global LoRA fuse scale, this corresponds to the ``--lora-fuse-scale`` argument
    of the dgenerate command line tool.
    
    LoRA weights are merged into the main model at this scale. 
     
    When specifying multiple LoRA models, they are fused together into one set of 
    weights using their individual scale values, after which they are fused into the 
    main model at this scale value. 
    
    The default value when ``None`` is specified is ``1.0``.
    """

    lora_disk_fuse: bool = False
    """
    Fuse LoRAs into a full-precision copy before ``--quantizer``. This corresponds to
    ``--lora-disk-fuse``. The default keeps the LoRA active on the quantized weights.
    """

    ltx_ic_lora_uri: _types.OptionalUri = None
    """
    Optional IC-LoRA URI for LTX-2, this corresponds to the ``--ltx-ic-lora`` argument
    of the dgenerate command line tool. The IC-LoRA reads the image seed control clip
    as its reference video.
    """

    image_encoder_uri: _types.OptionalUri = None
    """
    Optional user specified Image Encoder URI when using IP Adapter models or Stable Cascade.
    This corresponds to the ``--image-encoder`` argument of the dgenerate command line tool.
    
    If none of your specified ``--ip-adapters`` URIs point to a model which contains an Image Encoder
    model, you will need to specify one manually using this argument.
    """

    ip_adapter_uris: _types.OptionalUris = None
    """
    Optional user specified IP Adapter URIs, this corresponds to the ``--ip-adapters`` argument 
    of the dgenerate command line tool.
    """

    textual_inversion_uris: _types.OptionalUris = None
    """
    Optional user specified Textual Inversion URIs, this corresponds to the ``--textual-inversions``
    argument of the dgenerate command line tool.
    """

    text_encoder_uris: _types.OptionalUris = None
    """
    Optional user specified Text Encoder URIs, this corresponds to the ``--text-encoders``
    argument of the dgenerate command line tool.
    """

    second_model_text_encoder_uris: _types.OptionalUris = None
    """
    Optional user specified Text Encoder URIs, this corresponds to the ``--second-model-text-encoders``
    argument of the dgenerate command line tool. This specifies text encoders for the SDXL
    refiner or Stable Cascade decoder.
    """

    controlnet_uris: _types.OptionalUris = None
    """
    Optional user specified ControlNet URIs, this corresponds to the ``--control-nets`` argument
    of the dgenerate command line tool.
    """

    control_lora_uris: _types.OptionalUris = None
    """
    Optional Control LoRA URIs, corresponding to ``--control-loras``.
    """

    control_lora_fuse_scale: _types.OptionalFloat = None
    """
    Optional ``--control-lora-fuse-scale``. ``None`` uses 1.0.
    """

    t2i_adapter_uris: _types.OptionalUris = None
    """
    Optional user specified T2IAdapter URIs, this corresponds to the ``--t2i-adapters`` argument
    of the dgenerate command line tool.
    """

    quantizer_uri: _types.OptionalUri = None
    """
    Global quantizer URI for main pipeline, this corresponds to the ``--quantizer`` argument 
    of the dgenerate command line tool.
    
    The quantization backend and settings specified by this URI will be used globally 
    on the most appropriate models associated with the main diffusion pipeline.
    """

    quantizer_map: _types.OptionalStrings = None
    """
    Collection of pipeline submodule names to which quantization should be applied when
    :py:attr:`RenderLoopConfig.quantizer_uri` is provided. Valid values 
    include: ``unet``, ``transformer``, ``transformer_2``, ``transformer_ref``, ``text_encoder``,
    ``text_encoder_2``, ``text_encoder_3``, ``image_encoder``, ``controlnet``, ``connectors``.
    If ``None``, all supported modules except ControlNet models will be quantized.
    """

    second_model_quantizer_uri: _types.OptionalUri = None
    """
    Global quantizer URI for secondary pipeline (SDXL Refiner or Stable Cascade decoder), 
    this corresponds to the ``--second-model-quantizer`` argument of the dgenerate command line tool.
    
    The quantization backend and settings specified by this URI will be used globally 
    on the most appropriate models associated with the secondary diffusion pipeline 
    (SDXL Refiner, Stable Cascade Decoder).
    """

    second_model_quantizer_map: _types.OptionalStrings = None
    """
    Collection of secondary pipeline submodule names to which quantization should be applied when
    :py:attr:`RenderLoopConfig.second_model_quantizer_uri` is provided. Valid values 
    include: ``unet``, ``transformer``, ``transformer_2``, ``transformer_ref``, ``text_encoder``,
    ``text_encoder_2``, ``text_encoder_3``, ``image_encoder``, ``controlnet``, ``connectors``.
    If ``None``, all supported modules except ControlNet models will be quantized.
    """

    scheduler_uri: _types.OptionalUriOrUris = None
    """
    Optional primary model scheduler/sampler class name specification, this corresponds to the ``--scheduler``
    argument of the dgenerate command line tool. Setting this to 'help' will yield a help message to stdout
    describing scheduler names compatible with the current configuration upon running. Passing 'helpargs' will
    yield a help message with a list of overridable arguments for each scheduler and their typical defaults.
    
    This may be a list of schedulers, indicating to try each scheduler in turn.
    """

    freeu_params: typing.Optional[collections.abc.Sequence[tuple[float, float, float, float]]] = None
    """
    FreeU is a technique for improving image quality by re-balancing the contributions from 
    the UNet's skip connections and backbone feature maps.
    
    This can be used with no cost to performance, to potentially improve image quality.
    
    This argument can be used to specify the FreeU parameters: s1, s2, b1, and b2 in that order.
    
    You can specify the FreeU parameters as a list / sequence of tuples that will be
    tried in turn for generation.
    
    This is supported for: ``--model-type sd, pix2pix, sdxl, sdxl-pix2pix, kolors, upscaler-x2, upscaler-x4``.
    
    See: https://huggingface.co/docs/diffusers/main/en/using-diffusers/freeu
    
    And: https://github.com/ChenyangSi/FreeU
    """

    sdxl_refiner_freeu_params: typing.Optional[collections.abc.Sequence[tuple[float, float, float, float]]] = None
    """
    List / sequence of FreeU parameters to try for the SDXL refiner.
    
    See: :py:attr:`RenderLoopConfig.freeu_params` for clarification.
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

    sada: bool = False
    """
    Enable SADA (Stability-guided Adaptive Diffusion Acceleration) with default parameters for the primary model.
    
    Specifying this alone is equivalent to setting all SADA parameters to their model-specific default values:

    - SD/SD2: ``sada_max_downsamples=1``, ``sada_sxs=3``, ``sada_sys=3``, ``sada_lagrange_terms=4``, ``sada_lagrange_ints=4``, ``sada_lagrange_steps=24``, ``sada_max_fixes=5120``
    - SDXL/Kolors: ``sada_max_downsamples=2``, ``sada_sxs=3``, ``sada_sys=3``, ``sada_lagrange_terms=4``, ``sada_lagrange_ints=4``, ``sada_lagrange_steps=24``, ``sada_max_fixes=10240``
    - Flux: ``sada_max_downsamples=0``, ``sada_lagrange_terms=3``, ``sada_lagrange_ints=4``, ``sada_lagrange_steps=20``, ``sada_max_fixes=0``
    
    The ``sada_lagrange_steps`` values above are for 50 inference steps. When omitted, it is scaled to the
    inference step count, along with ``sada_acc_ranges``.

    SADA is not compatible with HiDiffusion, DeepCache, TeaCache, Spectrum, RegionE, Cache-DiT, or DyPE.
    """

    sada_max_downsamples: _types.OptionalIntegers = None
    """
    SADA maximum downsample factor for the primary model.
    
    Controls the maximum downsample factor in the SADA algorithm. 
    Lower values can improve quality but may reduce speedup.
    
    Model-specific defaults:
    
    - SD/SD2: 1
    - SDXL/Kolors: 2
    - Flux: 0
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """

    sada_sxs: _types.OptionalIntegers = None
    """
    SADA spatial downsample factor X for the primary model.
    
    Controls the spatial downsample factor in the X dimension.
    Higher values can increase speedup but may affect quality.
    
    Model-specific defaults:
    
    - SD/SD2: 3
    - SDXL/Kolors: 3
    - Flux: 0 (not used)
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """

    sada_sys: _types.OptionalIntegers = None
    """
    SADA spatial downsample factor Y for the primary model.
    
    Controls the spatial downsample factor in the Y dimension.
    Higher values can increase speedup but may affect quality.
    
    Model-specific defaults:
    
    - SD/SD2: 3
    - SDXL/Kolors: 3
    - Flux: 0 (not used)
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """

    sada_acc_ranges: _types.OptionalRanges = None
    """
    SADA acceleration range start / end steps for the primary model.
    
    Defines the starting / ending step for SADA acceleration. 
    
    Starting step must be at least 3 as SADA leverages third-order dynamics.
    
    Defaults to ``[[10, 47]]`` at 50 inference steps, and is scaled to other step counts.
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """

    sada_lagrange_terms: _types.OptionalIntegers = None
    """
    SADA Lagrangian interpolation terms for the primary model.
    
    Number of terms to use in Lagrangian interpolation. 
    Set to 0 to disable Lagrangian interpolation.
    
    Model-specific defaults:
    
    - SD/SD2: 4
    - SDXL/Kolors: 4
    - Flux: 3
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """

    sada_lagrange_ints: _types.OptionalIntegers = None
    """
    SADA Lagrangian interpolation interval for the primary model.
    
    Interval for Lagrangian interpolation. Must be compatible with 
    sada_lagrange_steps (lagrange_step % lagrange_int == 0).
    
    Model-specific defaults:
    
    - SD/SD2: 4
    - SDXL/Kolors: 4
    - Flux: 4
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """

    sada_lagrange_steps: _types.OptionalIntegers = None
    """
    SADA Lagrangian interpolation step for the primary model.
    
    Step value for Lagrangian interpolation. Must be compatible with 
    sada_lagrange_ints (lagrange_step % lagrange_int == 0).
    
    Model-specific defaults at 50 inference steps, scaled to other step counts:
    
    - SD/SD2: 24
    - SDXL/Kolors: 24
    - Flux: 20
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """

    sada_max_fixes: _types.OptionalIntegers = None
    """
    SADA maximum fixed memory for the primary model.
    
    Maximum amount of fixed memory to use in SADA optimization.
    
    Model-specific defaults:
    
    - SD/SD2: 5120 (5 * 1024)
    - SDXL/Kolors: 10240 (10 * 1024)
    - Flux: 0
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """

    sada_max_intervals: _types.OptionalIntegers = None
    """
    SADA maximum interval for optimization for the primary model.
    
    Maximum interval between optimizations in the SADA algorithm.
    
    Defaults to 4.
    
    See: https://github.com/Ting-Justin-Jiang/sada-icml
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sada_enabled` is ``True``.
    
    This is supported for: ``--model-type sd, sdxl, kolors, flux, flux-fill, flux-kontext``.
    
    Each value supplied will be tried in turn.
    """


    tea_cache: bool = False
    """
    Activate TeaCache for the primary model?
    
    This is supported for Flux, teacache uses a novel caching mechanism 
    in the forward pass of the flux transformer to reduce the amount of
    computation needed to generate an image, this can speed up inference
    with small amounts of quality loss.
    
    See: https://github.com/ali-vilab/TeaCache
    
    Also see: :py:attr:`RenderLoopConfig.tea_cache_rel_l1_thresholds`
    
    This is supported for: ``--model-type flux, flux-fill, flux-kontext``.
    """

    cache_dit: bool = False
    """
    Enable Cache-DiT's default cache acceleration for supported Diffusers DiT pipelines.

    Cache-DiT supports image, video, and audio transformer pipelines such as Flux,
    Wan, Stable Diffusion 3, and Qwen-Image. The package's default cache settings
    are used. This cannot be combined with TeaCache, Spectrum, RegionE, SADA, RAS, or DyPE.

    See: https://cache-dit.readthedocs.io/en/latest/
    """

    dype: bool = False
    """
    Enable DyPE's positional scaling methods for supported transformer pipelines.

    Flux.1 and Qwen-Image use the upstream architectures. Flux Fill/Kontext,
    Qwen Edit/Layered, Flux.2, FLUX.3, Krea 2, Z-Image, Wan, HunyuanVideo 1.5,
    Motif-Video, and Kandinsky 6 Video use experimental adapters.

    DyPE cannot be combined with Cache-DiT, TeaCache, Spectrum, RegionE, or SADA.
    """

    dype_methods: _types.OptionalStrings = None
    """
    DyPE position encoding methods to try in turn: ``yarn`` (the default),
    ``ntk``, or ``base`` (the unmodified RoPE baseline).

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_dype_enabled` is ``True``.
    """

    dype_base_resolutions: _types.OptionalIntegers = None
    """
    Reference long-side resolutions in pixels for DyPE. Defaults to 1024 for
    Flux/Flux.2/FLUX.3/Krea 2/Z-Image, 1328 for Qwen-Image, 832 for Wan and
    Motif-Video, 864 for Kandinsky 6 Video, and 640 for HunyuanVideo 1.5. Values must be
    at least 16 pixels. Each value supplied will be tried in turn.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_dype_enabled` is ``True``.
    """

    dype_mscales: _types.OptionalStrings = None
    """
    DyPE YARN attention magnitude scale modes to try in turn: ``constant``
    (the default, upstream DyPE's fixed scale), ``decay`` (fades the scale out
    as denoising progresses), or ``off``. Only affects the ``yarn`` method.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_dype_enabled` is ``True``.
    """

    dype_axis_scalings: _types.OptionalStrings = None
    """
    DyPE spatial axis scaling modes for non-square images to try in turn:
    ``shared`` (the default, one image-wide factor for NTK and magnitude
    scaling, per-axis linear interpolation) or ``independent`` (upstream DyPE's
    per-axis scaling). Square images are unaffected.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_dype_enabled` is ``True``.
    """

    tea_cache_rel_l1_thresholds: _types.OptionalFloats = None
    """
    TeaCache relative L1 thresholds to try when :py:attr:`RenderLoopConfig.tea_cache` is enabled.
            
    This should be one or more float values between 0.0 and 1.0, each value will be tried in turn.
    Higher values mean more speedup.

    Defaults to 0.6 (2.0x speedup). 0.25 for 1.5x speedup, 0.4 for 1.8x speedup, 
    0.6 for 2.0x speedup, 0.8 for 2.25x speedup

    See: https://github.com/ali-vilab/TeaCache
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_tea_cache_enabled` is ``True``.

    This is supported for: ``--model-type flux, flux-fill, flux-kontext``.
    """

    spectrum: bool = False
    """
    Activate Spectrum for the primary model?

    Spectrum forecasts denoiser block outputs with Chebyshev polynomials and
    skips those blocks on later steps. Embeddings and the final projection
    still run. This speeds up sampling and can soften fine detail.

    See: https://github.com/hanjq17/Spectrum

    This is supported for: ``--model-type`` values listed by
    :py:data:`dgenerate.pipelinewrapper.enums.SPECTRUM_MODEL_TYPES`.
    """

    spectrum_weights: _types.OptionalFloats = None
    """
    Spectrum Chebyshev blend weights to try when :py:attr:`RenderLoopConfig.spectrum` is enabled.

    ``1`` uses only the Chebyshev forecast. ``0`` uses only the last-step Taylor
    step. Each value is tried in turn. Defaults to 0.5.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_spectrum_enabled` is ``True``.
    """

    spectrum_orders: _types.OptionalIntegers = None
    """
    Spectrum Chebyshev polynomial counts to try.

    This is ``M`` in the paper. Each value is tried in turn. Defaults to 4.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_spectrum_enabled` is ``True``.
    """

    spectrum_lambdas: _types.OptionalFloats = None
    """
    Spectrum ridge penalties to try.

    Each value is tried in turn. Defaults to 0.1.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_spectrum_enabled` is ``True``.
    """

    spectrum_warmup_steps: _types.OptionalIntegers = None
    """
    Leading full denoiser passes before Spectrum may predict a step.

    Each value is tried in turn. The default follows the inference step count: 5 at
    50 steps or more, 4 at 9 to 49 steps, and 2 at 5 to 8 steps. At 4 steps or fewer
    every step is a full pass.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_spectrum_enabled` is ``True``.
    """

    spectrum_window_sizes: _types.OptionalFloats = None
    """
    Initial Spectrum skip intervals to try.

    ``2`` predicts every other eligible step. Values below 2 do not skip.
    Each value is tried in turn. Defaults to 2.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_spectrum_enabled` is ``True``.
    """

    spectrum_flex_windows: _types.OptionalFloats = None
    """
    Amounts added to the Spectrum skip interval after each full pass.

    ``0`` keeps the interval fixed. ``0.75`` is the moderate schedule and ``3``
    is the aggressive one. Each value is tried in turn. Defaults to 0.75 at 50
    inference steps or more, and to 0 below that or when classifier-free guidance
    is above 1.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_spectrum_enabled` is ``True``.
    """

    regione: bool = False
    """
    Enable RegionE region-aware acceleration for instruction-based image editing.

    See: https://github.com/Peyton-Chen/RegionE

    RegionE always runs 28 inference steps. Omitting inference steps uses 28.
    Any other step count is changed to 28 with a warning.
    An input image is required. Supported for
    ``--model-type flux-kontext`` and ``qwen-image-edit`` (not inpaint variants).
    """

    regione_warmup_steps: _types.OptionalIntegers = None
    """
    RegionE warmup steps to try when :py:attr:`RenderLoopConfig.regione` is enabled.

    Each value is tried in turn. Pipeline-specific defaults apply when unset.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_regione_enabled` is ``True``.
    """

    regione_post_steps: _types.OptionalIntegers = None
    """
    RegionE trailing full denoising steps to try.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_regione_enabled` is ``True``.
    """

    regione_refresh_steps: _types.OptionalIntegers = None
    """
    RegionE mask refresh steps to try.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_regione_enabled` is ``True``.
    """

    regione_thresholds: _types.OptionalFloats = None
    """
    RegionE region partition thresholds to try.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_regione_enabled` is ``True``.
    """

    regione_cache_thresholds: _types.OptionalFloats = None
    """
    RegionE velocity-decay cache thresholds to try.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_regione_enabled` is ``True``.
    """

    regione_erosion_dilation: _types.OptionalBoolean = None
    """
    Whether RegionE morphologically erodes/dilates the region mask.

    Supplying any value implies that :py:meth:`RenderLoopConfig.is_regione_enabled` is ``True``.
    """

    deep_cache: bool = False
    """
    Activate DeepCache for the main model?
    
    DeepCache caches intermediate UNet block outputs to speed up
    the diffusion process. This is beneficial for higher inference steps.
                  
    See: https://github.com/horseee/DeepCache
    
    This is supported for Stable Diffusion, Stable Diffusion XL,
    Stable Diffusion Upscaler X4, Kolors, and Pix2Pix variants.
    """

    deep_cache_intervals: _types.OptionalIntegers = None
    """
    Cache intervals to try for DeepCache for the main model.
    
    Controls how frequently the attention layers are cached during
    the diffusion process. Lower values cache more frequently, potentially
    resulting in more speedup but using more memory.
    
    This value must be greater than zero.
    
    Each value supplied will be tried in turn.
    
    This is supported for Stable Diffusion, Stable Diffusion XL,
    Stable Diffusion Upscaler X4, Kolors, and Pix2Pix variants.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_deep_cache_enabled` is ``True``.
    
    (default: 5)
    """

    deep_cache_branch_ids: _types.OptionalIntegers = None
    """
    Branch IDs to try for DeepCache for the main model.
    
    Controls which branches of the UNet attention blocks the caching
    is applied to. Advanced usage only.
    
    This value must be greater than or equal to 0.
    
    Each value supplied will be tried in turn.
    
    This is supported for Stable Diffusion, Stable Diffusion XL,
    Stable Diffusion Upscaler X4, Kolors, and Pix2Pix variants.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_deep_cache_enabled` is ``True``.
    
    (default: 1)
    """

    sdxl_refiner_deep_cache: _types.OptionalBoolean = None
    """
    Activate DeepCache for the SDXL Refiner?
    
    See: :py:attr:`RenderLoopConfig.deep_cache`
    
    This is supported for Stable Diffusion XL and Kolors based models.
    """

    sdxl_refiner_deep_cache_intervals: _types.OptionalIntegers = None
    """
    Cache intervals to try for DeepCache for the SDXL Refiner.
    
    Controls how frequently the attention layers are cached during
    the diffusion process. Lower values cache more frequently, potentially
    resulting in more speedup but using more memory.
    
    This value must be greater than zero.
    
    Each value supplied will be tried in turn.
    
    This is supported for Stable Diffusion XL and Kolors based models.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sdxl_refiner_deep_cache_enabled` is ``True``.
    
    (default: 5)
    """

    sdxl_refiner_deep_cache_branch_ids: _types.OptionalIntegers = None
    """
    Branch IDs to try for DeepCache for the SDXL Refiner.
    
    Controls which branches of the UNet attention blocks the caching
    is applied to. Advanced usage only.
    
    This value must be greater than or equal to 0.
    
    Each value supplied will be tried in turn.
    
    This is supported for Stable Diffusion XL and Kolors based models.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sdxl_refiner_deep_cache_enabled` is ``True``.
    
    (default: 1)
    """

    ras: bool = False
    """
    Activate RAS (Region-Adaptive Sampling) for the primary model? 
            
    This can increase inference speed with SD3.
    
    See: https://github.com/microsoft/ras
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    """

    ras_index_fusion: _types.OptionalBoolean = None
    """
    Enable index fusion in RAS (Region-Adaptive Sampling) for the primary model?
    
    This can improve attention computation in RAS for SD3.
    
    See: https://github.com/microsoft/ras
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``, (but not for SD3.5 models)
    """

    ras_sample_ratios: _types.OptionalFloats = None
    """
    Sample ratios to try for RAS (Region-Adaptive Sampling).
    
    For instance, setting this to 0.5 on a sequence of 4096 tokens will result in the 
    noise of averagely 2048 tokens to be updated during each RAS step. Must be between 0 and 1.
    
    Each value will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    """

    ras_high_ratios: _types.OptionalFloats = None
    """
    High ratios to try for RAS (Region-Adaptive Sampling).
    
    Based on the metric selected, the ratio of the high value chosen to be cached.
    Default value is 1.0, but can be set between 0 and 1 to balance the sample ratio 
    between the main subject and the background.
    
    Each value will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    """

    ras_starvation_scales: _types.OptionalFloats = None
    """
    Starvation scales to try for RAS (Region-Adaptive Sampling).
    
    RAS tracks how often a token is dropped and incorporates this count as a scaling factor in the
    metric for selecting tokens. This scale factor prevents excessive blurring or noise in the 
    final generated image. Larger scaling factor will result in more uniform sampling.
    Usually set between 0.0 and 1.0.
    
    Each value will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    """

    ras_metrics: _types.OptionalStrings = None
    """
    One or more RAS metrics to try.
    
    This controls how RAS measures the importance of tokens for caching.
    Valid values are "std" (standard deviation) or "l2norm" (L2 norm).
    Defaults to "std".
    
    Each value will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    """

    ras_error_reset_steps: typing.Optional[collections.abc.Sequence[_types.Integers]] = None
    """
    Error reset step patterns to try for RAS (Region-Adaptive Sampling).
    
    The dense sampling steps inserted between the RAS steps to reset the accumulated error.
    Should be a list of lists of step numbers, e.g. [[12, 22], ...].
    
    Each list will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    """

    ras_start_steps: _types.OptionalIntegers = None
    """
    Starting steps to try for RAS (Region-Adaptive Sampling).
    
    This controls when RAS begins applying its sampling strategy.
    Must be greater than or equal to 1.
    Defaults to 4 if not specified.
    
    Each value will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    """

    ras_end_steps: _types.OptionalIntegers = None
    """
    Ending steps to try for RAS (Region-Adaptive Sampling).
    
    This controls when RAS stops applying its sampling strategy.
    Must be greater than or equal to 1.
    Defaults to the number of inference steps if not specified.
    
    Each value will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    """

    ras_skip_num_steps: _types.OptionalIntegers = None
    """
    Skip steps to try for RAS (Region-Adaptive Sampling).
    
    This controls how many tokens the skipped token count changes by at each change.
    
    The actual number of tokens skipped will be rounded down to the nearest multiple of 64.
    This ensures efficient memory access patterns for the attention computation.
    
    When used with :py:attr:`RenderLoopConfig.ras_skip_num_step_lengths` > 0, this value determines 
    how much to increase/decrease the number of skipped tokens over time. A positive value will 
    increase the number of skipped tokens, while a negative value will decrease it.
    
    Each value will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    
    (default: 0)
    """

    ras_skip_num_step_lengths: _types.OptionalIntegers = None
    """
    Skip step lengths to try for RAS (Region-Adaptive Sampling).
    
    This controls how many steps each skipped token count is held for.
    Must be greater than or equal to 0.
    
    When set to 0, static dropping is used where the same number of tokens are skipped
    at each step (except for error reset steps and steps before :py:attr:`RenderLoopConfig.ras_start_steps`).
    
    When greater than 0, dynamic dropping is used where the number of skipped tokens
    varies over time based on :py:attr:`RenderLoopConfig.ras_skip_num_steps`. The number of skipped tokens
    changes every :py:attr:`RenderLoopConfig.ras_skip_num_step_lengths` steps.
    
    Each value will be tried in turn.
    
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_ras_enabled` is ``True``.
    
    This is supported for: ``--model-type sd3, sd3-pix2pix``.
    
    (default: 0)
    """

    pag: bool = False
    """
    Use perturbed attention guidance?
    """

    pag_scales: _types.OptionalFloats = None
    """
    List of floating point perturbed attention guidance scales, this 
    corresponds to the ``--pag-scales`` argument of the dgenerate command line tool.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pag_enabled` is ``True``.
    """

    pag_adaptive_scales: _types.OptionalFloats = None
    """
    List of floating point adaptive perturbed attention guidance scales, this
    corresponds to the ``--pag-adaptive-scales`` argument of the dgenerate command line tool.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pag_enabled` is ``True``.
    """

    pag_applied_layers: list[list[str]] | None = None
    """
    PAG attention layer sets for the main model. Each entry is one set of layer
    names applied together. Corresponds to ``--pag-applied-layers``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_pag_enabled` is ``True``.
    """

    sdxl_refiner_pag: _types.OptionalBoolean = None
    """
    Use perturbed attention guidance in the SDXL refiner?
    """

    sdxl_refiner_pag_scales: _types.OptionalFloats = None
    """
    List of floating point perturbed attention guidance scales to try with the SDXL refiner,
    this corresponds to the ``--sdxl-refiner-pag-scales`` argument of the dgenerate command line tool.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sdxl_refiner_pag_enabled` is ``True``.
    """

    sdxl_refiner_pag_adaptive_scales: _types.OptionalFloats = None
    """
    List of floating point adaptive perturbed attention guidance scales to try with the SDXL refiner, 
    this corresponds to the ``--sdxl-refiner-pag-adaptive-scales`` argument of the dgenerate command line tool.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sdxl_refiner_pag_enabled` is ``True``.
    """

    sdxl_refiner_pag_applied_layers: list[list[str]] | None = None
    """
    PAG attention layer sets for the SDXL refiner. Each entry is one set of layer
    names applied together. Corresponds to ``--sdxl-refiner-pag-applied-layers``.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_sdxl_refiner_pag_enabled` is ``True``.
    """

    second_model_scheduler_uri: _types.OptionalUriOrUris = None
    """
    Optional SDXL Refiner / Stable Cascade Decoder model scheduler/sampler class name specification, 
    this corresponds to the ``--second-model-scheduler`` argument of the dgenerate command line tool. 
    Setting this to 'help' will yield a help message to stdout describing scheduler names compatible 
    with the current configuration upon running. Passing 'helpargs' will yield a help message with a 
    list of overridable arguments for each scheduler and their typical defaults.
    
    This may be a list of schedulers, indicating to try each scheduler in turn.
    """

    safety_checker: bool = False
    """
    Enable safety checker? ``--safety-checker``
    """

    model_type: _pipelinewrapper.ModelType = _pipelinewrapper.ModelType.SD
    """
    Corresponds to the ``--model-type`` argument of the dgenerate command line tool.
    """

    device: _types.Name = _torchutil.default_device()
    """
    Processing device specification, for example "cuda" or "cuda:N" where N is an 
    alternate GPU id as reported by nvidia-smi if you want to specify a specific GPU.
    This corresponds to the ``--device`` argument of the dgenerate command line tool.

    The default device on MacOS is "mps".
    
    "xpu" is an option for intel GPUs, for which device indices are also supported.
    """

    dtype: _pipelinewrapper.DataType = _pipelinewrapper.DataType.AUTO
    """
    Primary model data type specification, IE: floating point precision. Default is auto selection.
    Lower precision datatypes result in less GPU memory usage.
    This corresponds to the ``--dtype`` argument of the dgenerate command line tool.
    """

    revision: _types.Name = 'main'
    """
    Repo revision selector for the main model when loading from a huggingface repository.
    This corresponds to the ``--revision`` argument of the dgenerate command line tool.
    """

    variant: _types.OptionalName = None
    """
    Primary model weights variant string.
    This corresponds to the ``--variant`` argument of the dgenerate command line tool.
    """

    output_size: _types.OptionalSize = None
    """
    Desired output size. The command line rejects sizes that are not aligned by 8.
    When set directly, an unaligned size is rounded down to the alignment the model
    requires and a warning is issued. Models that need more than 8 also round
    8-aligned sizes this way: 16 for Stable Diffusion 3, HunyuanDiT, Flux.2, FLUX.3,
    Z-Image, Qwen-Image, Krea 2, and Kandinsky 5; 32 for Qwen-Image 2.1,
    HunyuanImage 2.1, and MiniMax-H3-Image; 128 for Stable Cascade. Video models
    use their VAE alignment.
    This corresponds to the ``--output-size`` argument of the dgenerate command line tool.
    """

    no_aspect: bool = False
    """
    Should Seed, Mask, and Control guidance images specified in :py:attr:`.RenderLoopConfig.image_seeds`
    definitions (``--image-seeds``) have their aspect ratio ignored when being resized to 
    :py:attr:`.RenderLoopConfig.output_size` (``--output-size``) ?
    """

    preview: _types.OptionalInteger = None
    """
    Show a live preview window of each generation, refreshed every this many scheduler steps.
    ``None`` disables the preview. Library code can receive the previews instead with
    :py:func:`dgenerate.pipelinewrapper.preview_context`.
    This corresponds to the ``--preview`` argument of the dgenerate command line tool.
    """

    output_path: _types.Path = 'output'
    """
    Render loop write folder, where images and animations will be written.
    This corresponds to the ``--output-path`` argument of the dgenerate command line tool.
    """

    output_prefix: _types.OptionalString = None
    """
    Output filename prefix, add an optional prefix string to all written files.
    This corresponds to the ``--output-prefix`` argument of the dgenerate command line tool.
    """

    output_overwrite: bool = False
    """
    Allow overwrites of files? or avoid this with a file suffix in a multiprocess safe manner?
    This corresponds to the ``--output-overwrite`` argument of the dgenerate command line tool.
    """

    output_configs: bool = False
    """
    Output a config text file next to every generated image or animation? this file will contain configuration
    that is pipeable to dgenerate stdin, which will reproduce said file.
    This corresponds to the ``--output-configs`` argument of the dgenerate command line tool.
    """

    output_metadata: bool = False
    """
    Write config text to the metadata of all written images? this data is not written to
    animated files, only PNGs and JPEGs. This corresponds to the ``--output-metadata``
    argument of the dgenerate command line tool.
    """

    output_auto1111_metadata: bool = False
    """
    Write Automatic1111 compatible metadata to the metadata of all written images?
    this data is not written to animated files, only PNGs and JPEGs.
    This corresponds to the ``--output-auto1111-metadata`` argument of the dgenerate
    command line tool.
    """

    animation_format: _types.Name = 'mp4'
    """
    Format for any rendered animations, see: :py:func:`dgenerate.mediaoutput.get_supported_animation_writer_formats`.
    This value may also be set to 'frames' to indicate that only individual frames should be output and no animation file coalesced.
    This corresponds to the ``--animation-format`` argument of the dgenerate command line tool.
    """

    image_format: _types.Name = 'png'
    """
    Format for any images that are written including animation frames.
    
    The tensor formats "pt", "pth", and "safetensors" write raw latents instead of images.

    Anything other than "png", "jpg", or "jpeg" is not compatible with ``output_metadata=True`` 
    or ``output_auto1111_metadata=True``, and a :py:exc:`.RenderLoopConfigError` will be raised 
    upon running the render loop if either is ``True`` and this value is not one of those 
    mentioned formats.
    """

    no_frames: bool = False
    """
    Should individual frames not be output when rendering an animation? defaults to False.
    This corresponds to the ``--no-frames`` argument of the dgenerate command line tool.
    Using this option when :py:attr:`RenderLoopConfig.animation_format` is equal to ``"frames"`` will
    cause a :py:exc:`RenderLoopConfigError` to be raised.
    """

    frame_start: _types.Integer = 0
    """
    First frame of the frame slice for any rendered animations, zero-indexed and inclusive.
    This corresponds to the ``--frame-start`` argument of the dgenerate command line tool.
    """

    frame_end: _types.OptionalInteger = None
    """
    Optional last frame of the frame slice for any rendered animations, zero-indexed and inclusive.
    This corresponds to the ``--frame-end`` argument of the dgenerate command line tool.
    """

    auth_token: _types.OptionalString = None
    """
    Optional huggingface API token which will allow the download of restricted repositories 
    that your huggingface account has been granted access to.
    This corresponds to the ``--auth-token`` argument of the dgenerate command line tool.
    """

    seed_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--seed-image-processors`` argument of the dgenerate command line tool verbatim.
    """

    mask_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--mask-image-processors`` argument of the dgenerate command line tool verbatim.
    """

    control_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--control-image-processors`` argument of the dgenerate command line tool verbatim,
    including the grouping syntax using the "+" symbol, the plus symbol should be used as its own list element,
    IE: it is a token.
    """

    last_frame_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--last-frame-image-processors`` argument of the dgenerate command line tool.
    """

    reference_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--reference-image-processors`` argument of the dgenerate command line tool.
    """

    adapter_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--adapter-image-processors`` argument of the dgenerate command line tool.
    """

    wan_pose_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--wan-pose-image-processors`` argument of the dgenerate command line tool.
    """

    wan_face_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--wan-face-image-processors`` argument of the dgenerate command line tool.
    """

    wan_driving_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--wan-driving-image-processors`` argument of the dgenerate command line tool.
    """

    wan_background_image_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--wan-background-image-processors`` argument of the dgenerate command line tool.
    """

    post_processors: _types.OptionalUris = None
    """
    Corresponds to the ``--post-processors`` argument of the dgenerate command line tool verbatim.
    """

    offline_mode: bool = False
    """
    Avoid ever connecting to the internet to download anything? this can be used if 
    all your models / media are cached or if you are only ever using resources that exist 
    on disk already. Corresponds to the ``--offline-mode`` argument of the dgenerate command line tool.
    """

    model_cpu_offload: bool = False
    """
    Force model cpu offloading for the main pipeline, this may reduce memory consumption
    and allow large models to run when they would otherwise not fit in your GPUs VRAM. 
    Inference will be slower. Mutually exclusive with :py:attr:`RenderLoopConfig.model_sequential_offload`
    and :py:attr:`RenderLoopConfig.model_group_offload`
    """

    model_sequential_offload: bool = False
    """
    Force sequential model offloading for the main pipeline, this may drastically reduce memory consumption
    and allow large models to run when they would otherwise not fit in your GPUs VRAM. 
    Inference will be much slower. Mutually exclusive with :py:attr:`RenderLoopConfig.model_cpu_offload`
    and :py:attr:`RenderLoopConfig.model_group_offload`
    """

    model_group_offload: bool = False
    """
    Offload the main pipeline one layer group at a time. Weights stay in CPU memory, so the
    pipeline cache still counts them. Quantized modules stay where they were loaded.
    Mutually exclusive with :py:attr:`RenderLoopConfig.model_cpu_offload` and
    :py:attr:`RenderLoopConfig.model_sequential_offload`
    """

    torch_compile: bool | collections.abc.Sequence[str] = False
    """
    ``True`` compiles the UNet or transformer, ControlNet, and the VAE.
    A sequence of module names compiles only those. ``False`` leaves the
    pipeline eager. Wan-Animate-2 compiles its transformer and VAE blocks on
    every load, with or without this value. ``DGENERATE_TORCH_COMPILE=0`` leaves
    every model eager, including Wan-Animate-2. Quantized modules and models with
    no repeated blocks stay eager. TorchDynamo, Inductor, and Triton stay quiet
    unless ``-v/--verbose`` is set. Compile errors still print.
    ``compile=true`` on a submodel URI compiles that module even when this is
    ``False``, and even when a name list omits it. ``prompt_upsampler`` and
    ``prompt_enhancer`` are aliases. Weights streamed from disk skip this
    value, including a URI ``compile=true``. Wan-Animate-2 ignores a name list
    and a URI ``compile=true``.
    """

    second_model_cpu_offload: _types.OptionalBoolean = None
    """
    Force model cpu offloading for the SDXL refiner or Stable Cascade decoder pipeline, 
    this may reduce memory consumption and allow large models to run when they would 
    otherwise not fit in your GPUs VRAM. Inference will be slower. Mutually exclusive 
    with :py:attr:`RenderLoopConfig.second_model_sequential_offload`
    and :py:attr:`RenderLoopConfig.second_model_group_offload`
    """

    second_model_sequential_offload: _types.OptionalBoolean = None
    """
    Force sequential model offloading for the SDXL refiner or Stable Cascade decoder pipeline,
    this may drastically reduce memory consumption and allow large models to run when they 
    would otherwise not fit in your GPUs VRAM. Inference will be much slower. Mutually exclusive
    with :py:attr:`RenderLoopConfig.second_model_cpu_offload` and
    :py:attr:`RenderLoopConfig.second_model_group_offload`
    """

    second_model_group_offload: _types.OptionalBoolean = None
    """
    Offload the SDXL refiner or Stable Cascade decoder pipeline one layer group at a time.
    Quantized modules stay where they were loaded. Mutually exclusive with
    :py:attr:`RenderLoopConfig.second_model_cpu_offload` and
    :py:attr:`RenderLoopConfig.second_model_sequential_offload`
    """

    adetailer_class_filter: _types.OptionalIntegersAndStringsBag = None
    """
    A collection of class IDs and/or class names that indicates what YOLO detection classes to keep.
    This filter is applied before index-filter. Detections that don't match any of the 
    specified classes will be ignored. Integers are treated as IDs, strings are treated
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

    adetailer_detector_uris: _types.OptionalUris = None
    """
    One or more adetailer YOLO detector model URIs. Corresponds directly to --adetailer-detectors.
    
    Specification of this argument enables the adetailer inpainting algorithm and requires the
    use of :py:attr:`.RenderLoopConfig.image_seeds`
    """

    adetailer_model_masks: _types.OptionalBoolean = None
    """
    Indicates that masks generated by the model itself should be preferred over 
    masks generated from the detection bounding box. If this is ``True``, and the model itself
    returns mask data, :py:attr:`.RenderLoopConfig.adetailer_mask_shapes` and 
    :py:attr:`.RenderLoopConfig.adetailer_detector_paddings` will be ignored.
    :py:attr:`.RenderLoopConfig.adetailer_mask_paddings` still applies.
    """

    adetailer_mask_shapes: _types.OptionalNames = None
    """
    One or more adetailer mask shapes to try.
    
    This indicates what mask shape adetailer should attempt to draw around a detected feature,
    the default value is "rectangle". You may also specify "circle" to generate a circular
    mask, which might be helpful for achieving better blending.
    
    Valid values are: ("r", "rect", "rectangle"), or ("c", "circle", "ellipse")
    """

    adetailer_detector_paddings: _types.OptionalPaddings = None
    """
    One or more adetailer detector padding values.
    
    This value specifies the amount of padding
    that will be added to the detection rectangle which is used to
    generate a masked area. The default is 0, you can make the mask
    area around the detected feature larger with positive padding
    and smaller with negative padding.
    
    Example:

    32 (32px Uniform, all sides)

    (10, 20) (10px Horizontal, 20px Vertical)

    (10, 20, 30, 40) (10px Left, 20px Top, 30px Right, 40px Bottom)

    Defaults to [0].
    """

    adetailer_mask_paddings: _types.OptionalPaddings = None
    """
    One or more adetailer mask padding values.
    
    This value indicates how much padding to place around the masked 
    area when cropping out the image to be inpainted, this value must be large
    enough to accommodate any feathering on the edge of the mask caused
    by :py:attr:`.RenderLoopConfig.adetailer_mask_blurs` or 
    :py:attr:`.RenderLoopConfig.adetailer_mask_dilations` for 
    the best result.

    Example:

    32 (32px Uniform, all sides)

    (10, 20) (10px Horizontal, 20px Vertical)

    (10, 20, 30, 40) (10px Left, 20px Top, 30px Right, 40px Bottom)

    Defaults to [32].
    """

    adetailer_mask_blurs: _types.OptionalIntegers = None
    """
    Indicates the level of gaussian blur to apply
    to the inpaint mask generated by adetailer, which can help with 
    smooth blending of the inpainted feature. Defaults to [4].
    """

    adetailer_mask_dilations: _types.OptionalIntegers = None
    """
    Indicates the amount of dilation applied to the generated adetailer inpaint mask, 
    see: cv2.dilate. Defaults to [4].
    """

    adetailer_sizes: _types.OptionalIntegers = None
    """
    One or more target sizes for processing detected areas.
    When specified, detected areas will always be scaled to this target size (with aspect ratio preserved)
    for processing, then scaled back to the original size for compositing.
    This can significantly improve detail quality for small detected features like faces or hands,
    or reduce processing time for overly large detected areas.
    The scaling is based on the larger dimension (width or height) of the detected area.
    The optimal resampling method is automatically selected for both upscaling and downscaling.
    Each value must be an integer greater than 1. Defaults to none (process at native resolution).
    """

    adetailer_crop_control_image: _types.OptionalBoolean = None
    """
    Should adetailer crop any control image the same way that it crops the mask?
    
    This is only relevant when using adetailer with ControlNet models.
    
    When enabled, control images will be cropped to match the detected region
    before being passed to the inpainting pipeline. This can help ensure that
    the control guidance is properly aligned with the area being inpainted.
    
    When disabled (default), control images will be resized to match the
    cropped region size without cropping.
    
    This corresponds to the ``--adetailer-crop-control-image`` argument of the dgenerate command line tool.
    """

    inpaint_crop: bool = False
    """
    Enable cropping to mask bounds for inpainting. When enabled, input images will be
    automatically cropped to the bounds of their masks (plus any padding) before processing, 
    then the generated result will be pasted back onto the original uncropped image. This 
    allows inpainting at higher effective resolutions for better quality results.
    
    Note: Inpaint crop cannot be used with multiple input images. Each image/mask pair must 
    be processed individually for optimal cropping, as different masks may have different bounds.
    However, ``batch_size`` > 1 is supported for generating multiple variations of a single crop.
    
    This corresponds to the ``--inpaint-crop`` argument of the dgenerate command line tool.
    """

    inpaint_crop_paddings: _types.OptionalPaddings = None
    """
    One or more padding values to use around mask bounds for inpaint cropping. Each value will be 
    tried in turn (combinatorial).
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_inpaint_crop_enabled` is ``True``.
    
    Each value can be:

    - An integer, e.g. ``32``, for uniform padding on all sides
    - A tuple ``(horizontal, vertical)``, e.g. ``(10, 20)``
    - A tuple ``(left, top, right, bottom)``, e.g. ``(5, 10, 5, 15)``

    The default is 32 pixels on all sides.
    
    This corresponds to the ``--inpaint-crop-paddings`` argument of the dgenerate command line tool.
    """

    inpaint_crop_masked: bool = False
    """
    Use the mask when pasting the generated result back onto the original image for inpaint 
    cropping. This means only the masked areas will be replaced. Cannot be used together with 
    :py:attr:`RenderLoopConfig.inpaint_crop_feathers`.
    ``True`` implies that :py:meth:`RenderLoopConfig.is_inpaint_crop_enabled` is ``True``.
    
    This corresponds to the ``--inpaint-crop-masked`` argument of the dgenerate command line tool.
    """

    inpaint_crop_feathers: _types.OptionalIntegers = None
    """
    One or more feather values to use when pasting the generated result back onto the 
    original image for inpaint cropping.
    Supplying any value implies that :py:meth:`RenderLoopConfig.is_inpaint_crop_enabled` is ``True``.
    Each value will be tried in turn (combinatorial). 
    Feathering creates smooth transitions from opaque to transparent. Cannot be used together 
    with :py:attr:`RenderLoopConfig.inpaint_crop_masked`.
    
    This corresponds to the ``--inpaint-crop-feathers`` argument of the dgenerate command line tool.
    """

    latents: _types.OptionalTensors = None
    """
    Optional list of tensors containing noisy latents to use as starting points for diffusion.
    These latents can be generated by using --denoising-end with --image-format pt/pth/safetensors to save 
    intermediate noisy latents from a previous generation. This allows for advanced workflows where you can 
    pass partially denoised latents between different models or generation stages.
    """

    latents_processors: _types.OptionalUris = None
    """
    One or more latents processor URI strings for processing raw input latents before pipeline execution.
    
    These processors are applied to latents provided through the :py:attr:`RenderLoopConfig.latents` 
    argument (raw latents used as noise initialization). The processors are applied in sequence
    before the latents are passed to the diffusion pipeline.
    
    This corresponds to the ``--latents-processors`` argument of the dgenerate command line tool.
    """

    latents_post_processors: _types.OptionalUris = None
    """
    One or more latents processor URI strings for processing output latents when outputting to latents.
    
    These processors are applied to latents when :py:attr:`RenderLoopConfig.image_format` is set to a 
    tensor format (pt, pth, safetensors). The processors are applied in sequence after the diffusion 
    pipeline generates the latents but before they are returned in the result.
    
    This corresponds to the ``--latents-post-processors`` argument of the dgenerate command line tool.
    """

    img2img_latents_processors: _types.OptionalUris = None
    """
    One or more latents processor URI strings for processing img2img latents before pipeline execution.
    
    These processors are applied to latent tensors provided through the :py:attr:`RenderLoopConfig.image_seeds` 
    argument when doing img2img with tensor inputs. The processors are applied in sequence and may occur 
    before VAE decoding (for models that decode img2img latents) or before direct pipeline usage.
    
    This corresponds to the ``--img2img-latents-processors`` argument of the dgenerate command line tool.
    """

    denoising_start: _types.OptionalFloat = None
    """
    Denoising should start at this fraction of total timesteps (0.0 to 1.0).
    
    This is useful for continuing denoising on noisy latents generated with :py:attr:`RenderLoopConfig.denoising_end`
    
    Scheduler Compatibility:
    
    * SD 1.5 models: Only stateless schedulers are supported (``EulerDiscreteScheduler``, 
      ``LMSDiscreteScheduler``, ``EDMEulerScheduler``, ``DPMSolverMultistepScheduler``, 
      ``DDIMScheduler``, ``DDPMScheduler``, ``PNDMScheduler``)
    * SDXL and Kolors models: All schedulers supported via native denoising_start/denoising_end
    * SD3, Flux.1, Flux.2, FLUX.3, Qwen-Image, Qwen-Image 2.1, Krea 2, HunyuanImage 2.1, Kandinsky 5 Image, and Z-Image:
      FlowMatchEulerDiscreteScheduler supported
    
    This corresponds to the ``--denoising-start`` argument of the dgenerate command line tool.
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
    * SD3, Flux.1, Flux.2, FLUX.3, Qwen-Image, Qwen-Image 2.1, Krea 2, HunyuanImage 2.1, Kandinsky 5 Image, and Z-Image:
      FlowMatchEulerDiscreteScheduler supported
    
    This corresponds to the ``--denoising-end`` argument of the dgenerate command line tool.
    """

    def __init__(self):
        self.guidance_scales = None
        self.inference_steps = None
        self.prompts = [_prompt.Prompt()]
        self.seeds = gen_seeds(1)

    def _check(self, attribute_namer: typing.Optional[typing.Callable[[str], str]] = None):
        """
        Check the configuration for type and logical usage errors.

        This may modify the configuration (for example normalizing blank
        ``pipeline_prompt_enhance`` text). It does not fill omitted guidance,
        step counts, or optimization parameters; call :meth:`fill_defaults` after
        a successful check to materialize feature-parameter lists (not guidance
        or inference steps).

        :param attribute_namer: Callable for naming attributes mentioned in exception messages
        """
        # Create attribute namer function for consistent error reporting
        a_namer = self._create_attribute_namer(attribute_namer)

        self._validate_type_constraints(a_namer)
        if not self.seeds:
            raise RenderLoopConfigError(
                f'{a_namer("seeds")} must contain at least one seed.')
        if not self.prompts:
            raise RenderLoopConfigError(
                f'{a_namer("prompts")} must contain at least one prompt.')
        self._check_pipeline_prompt_enhance(a_namer)

        # Setup help mode and validate help-related arguments
        help_mode = self._check_help_arguments(a_namer)

        # Check model-specific optimization features
        self._check_optimization_features(a_namer)

        # Check second model arguments compatibility
        self._check_second_model_compatibility(a_namer)

        # Check configuration files compatibility
        self._check_configuration_files_compatibility(a_namer)

        # Check adetailer compatibility
        self._check_adetailer_compatibility(a_namer)

        # Check inpaint crop compatibility
        self._check_inpaint_crop_compatibility(a_namer)

        # Check image seeds requirements for certain model types
        self._check_image_seeds_requirements(a_namer, help_mode)

        # Check output-related arguments
        self._check_output_arguments(a_namer)

        # Check prompt weighters
        self._check_prompt_weighters(a_namer)

        # Check other general compatibility issues
        self._check_general_compatibility(a_namer)

        # Check model-specific requirements and restrictions
        self._check_model_specific_requirements(a_namer)

        # Process image seeds if present
        self._process_image_seeds(a_namer, help_mode)

    def _create_attribute_namer(self, attribute_namer: typing.Optional[typing.Callable[[str], str]]) -> typing.Callable[
        [str], str]:
        """Create a function to standardize attribute naming in error messages."""

        def a_namer(attr_name: str) -> str:
            if attribute_namer:
                return attribute_namer(attr_name)
            return f'{self.__class__.__name__}.{attr_name}'

        return a_namer

    def _validate_type_constraints(self, a_namer: typing.Callable[[str], str]):
        """Validate type constraints on configuration attributes."""
        try:
            _types.type_check_struct(self, a_namer)
        except ValueError as e:
            raise RenderLoopConfigError(e) from e

    def _check_pipeline_prompt_enhance(self, a_namer: typing.Callable[[str], str]):
        self.pipeline_prompt_enhance = _promptenhance.normalize_pipeline_prompt_enhance_flag(
            self.pipeline_prompt_enhance)
        if isinstance(self.pipeline_prompt_enhance, str):
            try:
                _promptenhance.check_system_prompt_file(self.pipeline_prompt_enhance)
            except _pipelinewrapper.UnsupportedPipelineConfigError as error:
                raise RenderLoopConfigError(str(error)) from error
        if self.prompt_upsampler:
            try:
                separate = (
                    _pipelinewrapper.model_type_is_ltx2(self.model_type)
                    or _pipelinewrapper.model_type_is_flux3(self.model_type))
            except Exception:
                separate = False
            if not separate:
                raise RenderLoopConfigError(
                    f'{a_namer("prompt_upsampler")} is supported for --model-type '
                    'ltx2 and flux3. Models that rewrite with the diffusion text '
                    'encoder do not take a separate upsampler.')
            try:
                _pipelinewrapper.uris.PromptUpsamplerUri.parse(self.prompt_upsampler)
            except _pipelinewrapper.uris.InvalidPromptUpsamplerUriError as e:
                raise RenderLoopConfigError(
                    f'{a_namer("prompt_upsampler")}: {e}') from e
        overrides = _promptenhance.PromptEnhanceOverrides.from_args(self)
        try:
            _promptenhance.check_generation_overrides(overrides, a_namer, self.model_type)
        except _pipelinewrapper.UnsupportedPipelineConfigError as error:
            raise RenderLoopConfigError(str(error)) from error
        if not self.is_pipeline_prompt_enhance_enabled():
            return
        try:
            supported = _pipelinewrapper.model_type_supports_pipeline_prompt_enhance(self.model_type)
        except ValueError:
            supported = False
        if not supported:
            raise RenderLoopConfigError(
                f'{a_namer("pipeline_prompt_enhance")} is only supported for '
                f'--model-type {_textprocessing.oxford_comma(_pipelinewrapper.PIPELINE_PROMPT_ENHANCE_MODEL_TYPES, "and")}.')

    def _check_help_arguments(self, a_namer: typing.Callable[[str], str]) -> bool:
        """Check help-related arguments for validity."""
        schedulers = [self.scheduler_uri] if \
            isinstance(self.scheduler_uri, (_types.Uri, type(None))) else self.scheduler_uri
        scheduler_help = any(_pipelinewrapper.scheduler_is_help(s) for s in schedulers)

        second_model_schedulers = [self.second_model_scheduler_uri] if \
            isinstance(self.second_model_scheduler_uri, (_types.Uri, type(None))) else self.second_model_scheduler_uri
        second_model_scheduler_help = any(_pipelinewrapper.scheduler_is_help(s) for s in second_model_schedulers)

        text_encoder_help = _pipelinewrapper.text_encoder_is_help(self.text_encoder_uris)
        second_model_text_encoder_help = _pipelinewrapper.text_encoder_is_help(self.second_model_text_encoder_uris)

        help_mode = scheduler_help or \
                    second_model_scheduler_help or \
                    text_encoder_help or \
                    second_model_text_encoder_help

        if scheduler_help and len(schedulers) > 1:
            raise RenderLoopConfigError(
                f'You cannot specify "help" or "helpargs" to {a_namer("scheduler_uri")} '
                f'with multiple values involved.'
            )

        if second_model_scheduler_help and len(second_model_schedulers) > 1:
            raise RenderLoopConfigError(
                f'You cannot specify "help" or "helpargs" to {a_namer("second_model_scheduler_uri")} '
                f'with multiple values involved.'
            )

        if text_encoder_help and len(self.text_encoder_uris) > 1:
            raise RenderLoopConfigError(
                f'You cannot specify "help" or "helpargs" to {a_namer("text_encoder_uris")} '
                f'with multiple values involved.'
            )

        if second_model_text_encoder_help and len(self.second_model_text_encoder_uris) > 1:
            raise RenderLoopConfigError(
                f'You cannot specify "help" or "helpargs" to {a_namer("second_model_text_encoder_uris")} '
                f'with multiple values involved.'
            )

        return help_mode

    def _check_optimization_features(self, a_namer: typing.Callable[[str], str]):
        """Check optimization features compatibility with the selected model type."""
        cache_dit_enabled = self.is_cache_dit_enabled()
        dype_enabled = self.is_dype_enabled()

        try:
            self.torch_compile = _pipelinewrapper.normalize_torch_compile(self.torch_compile)
        except _pipelinewrapper.UnsupportedPipelineConfigError as error:
            raise RenderLoopConfigError(
                f'{a_namer("torch_compile")}: {error}') from error

        if self.quantizer_map and not self.quantizer_uri:
            raise RenderLoopConfigError(
                f'{a_namer("quantizer_map")} cannot be used without {a_namer("quantizer_uri")}'
            )

        if self.second_model_quantizer_map and not self.second_model_quantizer_uri:
            raise RenderLoopConfigError(
                f'{a_namer("second_model_quantizer_map")} cannot be '
                f'used without {a_namer("second_model_quantizer_uri")}'
            )

        # Check TeaCache compatibility
        tea_cache_enabled = self.is_tea_cache_enabled()
        if tea_cache_enabled and not _pipelinewrapper.model_type_supports_tea_cache(self.model_type):
            raise RenderLoopConfigError(
                f'{a_namer("tea_cache")} and related arguments are only '
                f'compatible with {a_namer("model_type")} '
                f'{_textprocessing.oxford_comma(_pipelinewrapper.TEA_CACHE_MODEL_TYPES, "and")}.'
            )
        if tea_cache_enabled and self.model_cpu_offload:
            raise RenderLoopConfigError(
                f'{a_namer("model_cpu_offload")} is not compatible '
                f'with {a_namer("tea_cache")} and related arguments.'
            )
        if tea_cache_enabled and self.model_group_offload:
            raise RenderLoopConfigError(
                f'{a_namer("model_group_offload")} is not compatible '
                f'with {a_namer("tea_cache")} and related arguments.'
            )

        regione_enabled = self.is_regione_enabled()
        if regione_enabled and not _pipelinewrapper.model_type_supports_regione(self.model_type):
            raise RenderLoopConfigError(
                f'{a_namer("regione")} and related arguments are only supported for '
                f'--model-type {_textprocessing.oxford_comma(_pipelinewrapper.REGIONE_MODEL_TYPES, "and")}.'
            )
        if regione_enabled and not self.image_seeds:
            raise RenderLoopConfigError(
                f'{a_namer("regione")} requires at least one input image in {a_namer("image_seeds")}.'
            )

        spectrum_enabled = self.is_spectrum_enabled()
        if spectrum_enabled and not _pipelinewrapper.model_type_supports_spectrum(self.model_type):
            raise RenderLoopConfigError(
                f'{a_namer("spectrum")} is only supported for '
                f'--model-type {_textprocessing.oxford_comma(_pipelinewrapper.SPECTRUM_MODEL_TYPES, "and")}.'
            )
        if spectrum_enabled and tea_cache_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("spectrum")} cannot be used with {a_namer("tea_cache")}.'
            )

        # Check RAS compatibility
        ras_enabled = self.is_ras_enabled()
        if ras_enabled and not _pipelinewrapper.model_type_supports_ras(self.model_type):
            raise RenderLoopConfigError(
                f'{a_namer("ras")} and related arguments are only '
                f'compatible with {a_namer("model_type")} '
                f'{_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.'
            )
        if ras_enabled and self.model_cpu_offload:
            raise RenderLoopConfigError(
                f'{a_namer("model_cpu_offload")} is not compatible '
                f'with {a_namer("ras")} and related arguments.'
            )
        if ras_enabled and self.model_group_offload:
            raise RenderLoopConfigError(
                f'{a_namer("model_group_offload")} is not compatible '
                f'with {a_namer("ras")} and related arguments.'
            )
        if self.ras_index_fusion and self.model_sequential_offload:
            raise RenderLoopConfigError(
                f'{a_namer("ras_index_fusion")} is not compatible '
                f'with {a_namer("model_sequential_offload")}.'
            )
        if self.ras_index_fusion and self.model_group_offload:
            raise RenderLoopConfigError(
                f'{a_namer("ras_index_fusion")} is not compatible '
                f'with {a_namer("model_group_offload")}.'
            )

        if self.ras_index_fusion and (
                self.quantizer_uri or (self.unet_uri and _pipelinewrapper.UNetUri.parse(self.unet_uri).quantizer)
        ):
            raise RenderLoopConfigError(
                f'{a_namer("ras_index_fusion")} is not supported for RAS when UNet quantization is enabled, '
                f'quantize the text encoders individually using {a_namer("text_encoder_uris")}')

        if self.hi_diffusion:
            if not _pipelinewrapper.model_type_supports_hi_diffusion(self.model_type):
                raise RenderLoopConfigError(
                    f'{a_namer("hi_diffusion")} is only supported for '
                    f'{a_namer("model_type")} '
                    f'{_textprocessing.oxford_comma(_pipelinewrapper.HI_DIFFUSION_MODEL_TYPES, "and")}.'
                )

            if self.t2i_adapter_uris:
                raise RenderLoopConfigError(
                    f'{a_namer("hi_diffusion")} is not supported with {a_namer("t2i_adapter_uris")}'
                )
        else:
            if self.hi_diffusion_no_win_attn is not None:
                raise RenderLoopConfigError(
                    f'{a_namer("hi_diffusion_no_win_attn")} is only supported when {a_namer("hi_diffusion")} is enabled.'
                )
            if self.hi_diffusion_no_raunet is not None:
                raise RenderLoopConfigError(
                    f'{a_namer("hi_diffusion_no_raunet")} is only supported when {a_namer("hi_diffusion")} is enabled.'
                )

        # Check DeepCache compatibility first (needed for SADA validation)
        deep_cache_enabled = self.is_deep_cache_enabled()
        if spectrum_enabled and deep_cache_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("spectrum")} cannot be used with {a_namer("deep_cache")}.'
            )
        if spectrum_enabled and ras_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("spectrum")} cannot be used with {a_namer("ras")}.'
            )
        if spectrum_enabled and self.hi_diffusion:
            raise RenderLoopConfigError(
                f'{a_namer("spectrum")} cannot be used with {a_namer("hi_diffusion")}.'
            )

        # Check SADA compatibility
        sada_enabled = self.is_sada_enabled()
        if regione_enabled and tea_cache_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("regione")} cannot be used with {a_namer("tea_cache")}.')
        if regione_enabled and spectrum_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("regione")} cannot be used with {a_namer("spectrum")}.')
        if regione_enabled and sada_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("regione")} cannot be used with {a_namer("sada")}.')
        if regione_enabled and ras_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("regione")} cannot be used with {a_namer("ras")}.')
        if regione_enabled and cache_dit_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("regione")} cannot be used with {a_namer("cache_dit")}.')
        if regione_enabled and dype_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("regione")} cannot be used with {a_namer("dype")}.')
        if regione_enabled and self.adetailer_detector_uris:
            raise RenderLoopConfigError(
                f'{a_namer("regione")} cannot be used with {a_namer("adetailer_detector_uris")}.')
        if regione_enabled and self.model_cpu_offload:
            raise RenderLoopConfigError(
                f'{a_namer("model_cpu_offload")} is not compatible with {a_namer("regione")}.')
        if regione_enabled and self.model_group_offload:
            raise RenderLoopConfigError(
                f'{a_namer("model_group_offload")} is not compatible with {a_namer("regione")}.')
        if sada_enabled and not _pipelinewrapper.model_type_supports_sada(self.model_type):
            raise RenderLoopConfigError(
                f'SADA arguments are only supported for '
                f'--model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.'
            )

        if sada_enabled and tea_cache_enabled:
            raise RenderLoopConfigError(
                f'SADA cannot be used simultaneously with {a_namer("tea_cache")} and related arguments.'
            )

        if sada_enabled and spectrum_enabled:
            raise RenderLoopConfigError(
                f'SADA cannot be used simultaneously with {a_namer("spectrum")}.'
            )

        if sada_enabled and deep_cache_enabled:
            raise RenderLoopConfigError(
                f'SADA cannot be used simultaneously with {a_namer("deep_cache")} and related arguments.'
            )

        if sada_enabled and self.hi_diffusion:
            raise RenderLoopConfigError(
                f'SADA cannot be used simultaneously with {a_namer("hi_diffusion")}'
            )

        # Validate SADA Lagrangian interpolation parameters
        if sada_enabled and self.sada_lagrange_terms and any(term != 0 for term in self.sada_lagrange_terms):
            if not self.sada_lagrange_ints or not self.sada_lagrange_steps:
                raise RenderLoopConfigError(
                    f'When using SADA Lagrangian interpolation ({a_namer("sada_lagrange_terms")} != 0), '
                    f'both {a_namer("sada_lagrange_ints")} and {a_namer("sada_lagrange_steps")} must be specified'
                )

            # Check compatibility for each combination
            for lagrange_int in self.sada_lagrange_ints or []:
                for lagrange_step in self.sada_lagrange_steps or []:
                    if lagrange_step % lagrange_int != 0:
                        raise RenderLoopConfigError(
                            f'SADA {a_namer("sada_lagrange_steps")} ({lagrange_step}) must be '
                            f'divisible by {a_namer("sada_lagrange_ints")} ({lagrange_int})'
                        )

        if deep_cache_enabled and not _pipelinewrapper.model_type_supports_deep_cache(self.model_type):
            raise RenderLoopConfigError(
                f'{a_namer("deep_cache")} and related arguments are only '
                f'supported for {a_namer("model_type")} '
                f'{_textprocessing.oxford_comma(_pipelinewrapper.DEEP_CACHE_MODEL_TYPES, "and")}.'
            )

        # Check FreeU compatibility
        if self.freeu_params is not None:
            if not _pipelinewrapper.model_type_supports_freeu(self.model_type):
                raise RenderLoopConfigError(
                    f'{a_namer("freeu_params")} not supported with '
                    f'{a_namer("model_type")} {_pipelinewrapper.get_model_type_string(self.model_type)}.'
                )

        if self.dype_methods:
            invalid_dype_methods = [
                method for method in self.dype_methods
                if method not in _pipelinewrapper.constants.DYPE_METHODS]
            if invalid_dype_methods:
                raise RenderLoopConfigError(
                    f'{a_namer("dype_methods")} values must be one of: '
                    f'{", ".join(_pipelinewrapper.constants.DYPE_METHODS)}.')
        if self.dype_mscales:
            invalid_dype_mscales = [
                mscale for mscale in self.dype_mscales
                if mscale not in _pipelinewrapper.constants.DYPE_MSCALES]
            if invalid_dype_mscales:
                raise RenderLoopConfigError(
                    f'{a_namer("dype_mscales")} values must be one of: '
                    f'{", ".join(_pipelinewrapper.constants.DYPE_MSCALES)}.')
        if self.dype_axis_scalings:
            invalid_dype_axis_scalings = [
                axis_scaling for axis_scaling in self.dype_axis_scalings
                if axis_scaling not in _pipelinewrapper.constants.DYPE_AXIS_SCALINGS]
            if invalid_dype_axis_scalings:
                raise RenderLoopConfigError(
                    f'{a_namer("dype_axis_scalings")} values must be one of: '
                    f'{", ".join(_pipelinewrapper.constants.DYPE_AXIS_SCALINGS)}.')
        if self.dype_base_resolutions and any(
                resolution < 16 for resolution in self.dype_base_resolutions):
            raise RenderLoopConfigError(
                f'{a_namer("dype_base_resolutions")} values must be at least 16 pixels.')

        if dype_enabled and not _pipelinewrapper.model_type_supports_dype(self.model_type):
            raise RenderLoopConfigError(
                f'{a_namer("dype")} is supported for {a_namer("model_type")} '
                f'{_textprocessing.oxford_comma(_pipelinewrapper.DYPE_MODEL_TYPES, "and")}.')

        if cache_dit_enabled and (
                _pipelinewrapper.get_model_type_string(self.model_type)
                not in _pipelinewrapper.CACHE_DIT_MODEL_TYPES):
            raise RenderLoopConfigError(
                f'{a_namer("cache_dit")} is only supported for {a_namer("model_type")} '
                f'{_textprocessing.oxford_comma(_pipelinewrapper.CACHE_DIT_MODEL_TYPES, "and")}.')

        if dype_enabled and cache_dit_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("dype")} cannot be used with {a_namer("cache_dit")}.')
        if dype_enabled and tea_cache_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("dype")} cannot be used with {a_namer("tea_cache")}.')
        if dype_enabled and spectrum_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("dype")} cannot be used with {a_namer("spectrum")}.')
        if dype_enabled and regione_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("dype")} cannot be used with {a_namer("regione")}.')
        if dype_enabled and sada_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("dype")} cannot be used with {a_namer("sada")}.')

        if cache_dit_enabled and tea_cache_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("cache_dit")} cannot be used with {a_namer("tea_cache")}.')
        if cache_dit_enabled and regione_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("cache_dit")} cannot be used with {a_namer("regione")}.')
        if cache_dit_enabled and spectrum_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("cache_dit")} cannot be used with {a_namer("spectrum")}.')
        if cache_dit_enabled and sada_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("cache_dit")} cannot be used with {a_namer("sada")}.')
        if cache_dit_enabled and ras_enabled:
            raise RenderLoopConfigError(
                f'{a_namer("cache_dit")} cannot be used with {a_namer("ras")}.')

    def _check_second_model_compatibility(self, a_namer: typing.Callable[[str], str]):
        """Check compatibility of second model arguments with the primary model type."""
        # MiniMax-H3 has no second model. It uses the second model scheduler
        # argument for its audio scheduler, and accepts no other second model argument.
        scheduler_is_audio = _pipelinewrapper.model_type_is_minimax_h3(self.model_type)

        # Check if second model arguments are valid for the primary model type
        if not (_pipelinewrapper.model_type_is_sdxl_family(self.model_type) or
                _pipelinewrapper.model_type_is_kolors(self.model_type) or
                _pipelinewrapper.model_type_is_s_cascade_family(self.model_type)):
            errors = []
            for arg in self._non_null_second_model_arguments():
                if scheduler_is_audio and arg == 'second_model_scheduler_uri':
                    continue
                errors.append(
                    f'Cannot use {a_namer(arg)} with '
                    f'{a_namer("model_type")} '
                    f'{_pipelinewrapper.get_model_type_string(self.model_type)}'
                )
            if errors:
                raise RenderLoopConfigError('\n'.join(errors))

        # Check if second model scheduler and text encoder are valid
        if not self.sdxl_refiner_uri and not self.s_cascade_decoder_uri:
            if self.second_model_scheduler_uri and not scheduler_is_audio:
                raise RenderLoopConfigError(
                    f'Cannot use {a_namer("second_model_scheduler_uri")} if {a_namer("sdxl_refiner_uri")} '
                    f'or {a_namer("s_cascade_decoder_uri")} is not specified.')
            if self.second_model_text_encoder_uris:
                raise RenderLoopConfigError(
                    f'Cannot use {a_namer("second_model_text_encoder_uris")} if {a_namer("sdxl_refiner_uri")} '
                    f'or {a_namer("s_cascade_decoder_uri")} is not specified.')

    def _check_configuration_files_compatibility(self, a_namer: typing.Callable[[str], str]):
        """Check compatibility of configuration files with model types."""
        if self.model_path is None:
            raise RenderLoopConfigError(
                f'{a_namer("model_path")} must be specified')

        if self.cache_dit_config and not pathlib.Path(self.cache_dit_config).is_file():
            raise RenderLoopConfigError(
                f'{a_namer("cache_dit_config")} does not name a readable file: '
                f'{self.cache_dit_config}')

        # Check original config compatibility
        if not _hfhub.is_single_file_model_load(self.model_path):
            if self.original_config:
                raise RenderLoopConfigError(
                    f'You cannot specify {a_namer("original_config")} when the main '
                    f'model is not a a single file checkpoint.'
                )

        # Check second model original config compatibility
        if self.second_model_original_config:
            if not self.sdxl_refiner_uri and not self.s_cascade_decoder_uri:
                raise RenderLoopConfigError(
                    f'You cannot specify {a_namer("second_model_original_config")} '
                    f'without {a_namer("sdxl_refiner_uri")} or {a_namer("s_cascade_decoder_uri")}.'
                )

            if self.sdxl_refiner_uri and \
                    not _hfhub.is_single_file_model_load(
                        _pipelinewrapper.uris.SDXLRefinerUri.parse(self.sdxl_refiner_uri).model):
                raise RenderLoopConfigError(
                    f'You cannot specify {a_namer("second_model_original_config")} '
                    f'when the {a_namer("sdxl_refiner_uri")} model is not a '
                    f'single file checkpoint.'
                )
            if self.s_cascade_decoder_uri and \
                    not _hfhub.is_single_file_model_load(
                        _pipelinewrapper.uris.SCascadeDecoderUri.parse(self.s_cascade_decoder_uri).model):
                raise RenderLoopConfigError(
                    f'You cannot specify {a_namer("second_model_original_config")} '
                    f'when the {a_namer("s_cascade_decoder_uri")} model is not a '
                    f'single file checkpoint.'
                )

    def _check_adetailer_compatibility(self, a_namer: typing.Callable[[str], str]):
        """Check compatibility of ADetailer-related arguments."""
        adetailer_args_used = list(self._non_null_attr_that_start_with('adetailer'))

        if not self.adetailer_detector_uris and adetailer_args_used:
            bad_adetailer_args = _textprocessing.oxford_comma(
                [a_namer(a) for a in adetailer_args_used if a != "adetailer_detector_uris"], "or")
            raise RenderLoopConfigError(
                f'May not use {bad_adetailer_args} without {a_namer("adetailer_detector_uris")}.')

        if self.adetailer_detector_uris and not _pipelinewrapper.model_type_supports_adetailer(self.model_type):
            raise RenderLoopConfigError(
                f'{a_namer("adetailer_detector_uris")} is only compatible with '
                f'{a_namer("model_type")} {", ".join(_pipelinewrapper.ADETAILER_INPAINT_MODEL_TYPES)}. '
                f'{_pipelinewrapper.ADETAILER_NO_INPAINT}')

        if self.adetailer_detector_uris and self.is_output_latents():
            raise RenderLoopConfigError(
                f'Outputting latents with {a_namer("image_format")} {self.image_format} '
                f'is not supported with {a_namer("adetailer_detector_uris")}'
            )

        if self.adetailer_mask_shapes:
            for shape in self.adetailer_mask_shapes:
                try:
                    parsed_shape = _textprocessing.parse_basic_mask_shape(shape)
                except ValueError:
                    parsed_shape = None

                if parsed_shape is None or parsed_shape not in {
                    _textprocessing.BasicMaskShape.RECTANGLE,
                    _textprocessing.BasicMaskShape.ELLIPSE
                }:
                    raise RenderLoopConfigError(
                        f'Unknown {a_namer("adetailer_mask_shapes")} value: {shape}')

    def _check_inpaint_crop_compatibility(self, a_namer: typing.Callable[[str], str]):
        """Check compatibility of inpaint crop arguments."""
        inpaint_crop_enabled = self.is_inpaint_crop_enabled()

        if inpaint_crop_enabled and self.no_aspect:
            raise RenderLoopConfigError(
                f'{a_namer("inpaint_crop")} is not compatible with {a_namer("no_aspect")}'
            )

        # Check if inpaint crop is used without mask inputs
        if inpaint_crop_enabled and not self.image_seeds:
            raise RenderLoopConfigError(
                f'{a_namer("inpaint_crop")} requires {a_namer("image_seeds")} to be specified '
                f'with mask images for inpainting.')

        # Check mutual exclusivity of masked and feathered modes
        if self.inpaint_crop_masked and self.inpaint_crop_feathers:
            raise RenderLoopConfigError(
                f'{a_namer("inpaint_crop_masked")} and {a_namer("inpaint_crop_feathers")} '
                f'are mutually exclusive options.')

        # Check compatibility with latent output
        if inpaint_crop_enabled and self.is_output_latents():
            raise RenderLoopConfigError(
                f'Outputting latents with {a_namer("image_format")} {self.image_format} '
                f'is not supported with {a_namer("inpaint_crop")}')

    def _check_image_seeds_requirements(self, a_namer: typing.Callable[[str], str], help_mode: bool):
        """Verify requirements for image seeds based on model type."""
        if not self.image_seeds:
            args_help = help_mode

            if _pipelinewrapper.model_type_is_video_family(self.model_type) and not args_help:
                import dgenerate.pipelinewrapper.videopipelines as _videopipelines
                try:
                    _videopipelines.classify_video_seed(self.model_type, None)
                except _pipelinewrapper.UnsupportedPipelineConfigError as e:
                    raise RenderLoopConfigError(str(e)) from e

            # Check if model type requires image seeds
            if _pipelinewrapper.model_type_is_floyd_ifs_family(self.model_type) and not args_help:
                raise RenderLoopConfigError(
                    f'you cannot specify Deep Floyd IF super-resolution '
                    f'({a_namer("model_type")} "{self.model_type})" without {a_namer("image_seeds")}'
                )

            if _pipelinewrapper.model_type_is_upscaler_family(self.model_type) and not args_help:
                raise RenderLoopConfigError(
                    f'you cannot specify an upscaler model '
                    f'({a_namer("model_type")} "{self.model_type})" without {a_namer("image_seeds")}.'
                )

            if _pipelinewrapper.model_type_is_pix2pix_family(self.model_type) and not args_help:
                raise RenderLoopConfigError(
                    f'you cannot specify a pix2pix model '
                    f'({a_namer("model_type")} "{self.model_type})" without {a_namer("image_seeds")}.'
                )

            if _pipelinewrapper.model_type_is_flux_fill(self.model_type):
                raise RenderLoopConfigError(
                    f'you cannot use {a_namer("model_type")} '
                    f'flux-fill without {a_namer("image_seeds")}.'
                )

            if (_pipelinewrapper.model_type_is_qwen_image_edit(self.model_type)
                    or _pipelinewrapper.model_type_is_qwen_image_layered(self.model_type)) \
                    and not args_help:
                raise RenderLoopConfigError(
                    f'you cannot use {a_namer("model_type")} '
                    f'{_pipelinewrapper.get_model_type_string(self.model_type)} '
                    f'without {a_namer("image_seeds")}.'
                )

            if _pipelinewrapper.model_type_is_hyimage_21_refiner(self.model_type) and not args_help:
                raise RenderLoopConfigError(
                    f'you cannot use {a_namer("model_type")} hyimage-21-refiner '
                    f'without {a_namer("image_seeds")}.'
                )

            # Check arguments that require image seeds
            if self.adetailer_detector_uris:
                raise RenderLoopConfigError(
                    f'You cannot specify {a_namer("adetailer_detector_uris")} '
                    f'without {a_namer("image_seeds")}.'
                )

            if self.image_seed_strengths:
                raise RenderLoopConfigError(
                    f'you cannot specify {a_namer("image_seed_strengths")} '
                    f'without {a_namer("image_seeds")}.')

            if self.seeds_to_images:
                raise RenderLoopConfigError(
                    f'{a_namer("seeds_to_images")} cannot be specified '
                    f'without {a_namer("image_seeds")}.')

            if self.controlnet_uris:
                raise RenderLoopConfigError(
                    f'you cannot specify {a_namer("controlnet_uris")} '
                    f'without {a_namer("image_seeds")}.')

            if self.control_lora_uris:
                raise RenderLoopConfigError(
                    f'you cannot specify {a_namer("control_lora_uris")} '
                    f'without {a_namer("image_seeds")}.')

            if self.t2i_adapter_uris:
                raise RenderLoopConfigError(
                    f'you cannot specify {a_namer("t2i_adapter_uris")} '
                    f'without {a_namer("image_seeds")}.')

            if self.ip_adapter_uris:
                raise RenderLoopConfigError(
                    f'you cannot specify {a_namer("ip_adapter_uris")} '
                    f'without {a_namer("image_seeds")}.')

            # Check image processor arguments without image seeds
            invalid_self = []
            for processor_self in self._non_null_attr_that_end_with('image_processors'):
                invalid_self.append(
                    f'you cannot specify {a_namer(processor_self)} '
                    f'without {a_namer("image_seeds")}.')

            # check for latents processors without any possible latents input
            for processor_self in self._non_null_attr_that_end_with('latents_processors'):
                invalid_self.append(
                    f'you cannot specify {a_namer(processor_self)} '
                    f'without {a_namer("image_seeds")}.')

            if invalid_self:
                raise RenderLoopConfigError('\n'.join(invalid_self))

            if not _pipelinewrapper.model_type_is_video_family(self.model_type):
                # Check pipeline class compatibility
                try:
                    _pipelinewrapper.get_pipeline_class(
                        model_type=self.model_type,
                        pipeline_type=_pipelinewrapper.PipelineType.TXT2IMG,
                        unet_uri=self.unet_uri,
                        transformer_uri=self.transformer_uri,
                        vae_uri=self.vae_uri,
                        lora_uris=self.lora_uris,
                        image_encoder_uri=self.image_encoder_uri,
                        ip_adapter_uris=self.ip_adapter_uris,
                        textual_inversion_uris=self.textual_inversion_uris,
                        controlnet_uris=self.controlnet_uris,
                        control_lora_uris=self.control_lora_uris,
                        t2i_adapter_uris=self.t2i_adapter_uris,
                        pag=self.is_pag_enabled(),
                        help_mode=help_mode
                    )
                except _pipelinewrapper.UnsupportedPipelineConfigError as e:
                    raise RenderLoopConfigError(str(e)) from e

    def _check_output_arguments(self, a_namer: typing.Callable[[str], str]):
        """Check output-related arguments for compatibility."""
        if self.output_size is not None and self.qwen21_resolution is not None:
            raise RenderLoopConfigError(
                f'Cannot specify both {a_namer("output_size")} and '
                f'{a_namer("qwen21_resolution")}.')

        # Check output prefix
        if self.output_prefix:
            if '/' in self.output_prefix or '\\' in self.output_prefix:
                raise RenderLoopConfigError(
                    f'{a_namer("output_prefix")} value may not contain slash characters.')

        # Check frame start/end
        if self.frame_end is not None and self.frame_start > self.frame_end:
            raise RenderLoopConfigError(
                f'{a_namer("frame_start")} must be less than or equal to {a_namer("frame_end")}')

        # Clean and validate animation and image formats
        self.animation_format = self.animation_format.strip().lower()
        self.image_format = self.image_format.strip().lower()

        if self.animation_format not in _mediaoutput.get_supported_animation_writer_formats() + ['frames']:
            raise RenderLoopConfigError(
                f'Unsupported {a_namer("animation_format")} value "{self.animation_format}". Must be one of '
                f'{_textprocessing.oxford_comma(_mediaoutput.get_supported_animation_writer_formats(), "or")}')

        # Check if it's a supported image format or tensor format
        supported_image_formats = _mediaoutput.get_supported_static_image_formats()
        supported_tensor_formats = _mediaoutput.get_supported_tensor_formats()
        all_supported_formats = supported_image_formats + supported_tensor_formats

        if self.image_format not in all_supported_formats:
            raise RenderLoopConfigError(
                f'Unsupported {a_namer("image_format")} value "{self.image_format}". Must be one of '
                f'{_textprocessing.oxford_comma(all_supported_formats, "or")}')

        if self.preview is not None and self.preview < 1:
            raise RenderLoopConfigError(
                f'{a_namer("preview")} must be greater than or equal to 1.')

        if self.output_metadata and self.output_auto1111_metadata:
            raise RenderLoopConfigError(
                f'{a_namer("output_metadata")} and {a_namer("output_auto1111_metadata")} '
                f'are mutually exclusive and cannot be used simultaneously.')

        # Only check metadata compatibility for actual image formats, not tensor formats
        if not self.is_output_latents():
            if self.latents_post_processors:
                raise RenderLoopConfigError(
                    f'Cannot specify {a_namer("latents_post_processors")} when {a_namer("image_format")} is not a '
                    f'tensor format such as: '
                    f'{_textprocessing.oxford_comma(_mediainput.get_supported_tensor_formats(), "or")}'
                )

            if self.image_format not in {"png", "jpg", "jpeg"}:
                if self.output_metadata or self.output_auto1111_metadata:
                    prop_name = 'output_metadata' if self.output_metadata else 'output_auto1111_metadata'
                    raise RenderLoopConfigError(
                        f'{a_namer("image_format")} value "{self.image_format}" is '
                        f'unsupported when {a_namer(prop_name)} is enabled. '
                        f'Only "png", "jpg", and "jpeg" formats are supported with {a_namer(prop_name)}.')

        # Tensor formats don't support metadata
        if self.is_output_latents() and (self.output_metadata or self.output_auto1111_metadata):
            prop_name = 'output_metadata' if self.output_metadata else 'output_auto1111_metadata'
            raise RenderLoopConfigError(
                f'{a_namer(prop_name)} is not supported when outputting latents. '
                f'Tensor formats ({", ".join(_mediaoutput.get_supported_tensor_formats())}) do not support metadata.')

        if self.animation_format == 'frames' and self.no_frames:
            raise RenderLoopConfigError(
                f'Cannot specify {a_namer("no_frames")} when {a_namer("animation_format")} is set to "frames"')

    def _check_prompt_weighters(self, a_namer: typing.Callable[[str], str]):
        """Check prompt weighter compatibility."""
        if self.prompt_weighter_uri is not None \
                and not _promptweighters.prompt_weighter_exists(self.prompt_weighter_uri):
            raise RenderLoopConfigError(
                f'Unknown prompt weighter implementation: {_promptweighters.prompt_weighter_name_from_uri(self.prompt_weighter_uri)}, '
                f'must be one of: {_textprocessing.oxford_comma(_promptweighters.prompt_weighter_names(), "or")}')

        if self.second_model_prompt_weighter_uri is not None \
                and not _promptweighters.prompt_weighter_exists(self.second_model_prompt_weighter_uri):
            raise RenderLoopConfigError(
                f'Unknown prompt weighter implementation for secondary model: '
                f'{_promptweighters.prompt_weighter_name_from_uri(self.second_model_prompt_weighter_uri)}, '
                f'must be one of: {_textprocessing.oxford_comma(_promptweighters.prompt_weighter_names(), "or")}')

    def _check_general_compatibility(self, a_namer: typing.Callable[[str], str]):
        """Check general configuration compatibility."""
        # Check T2I adapter factors
        if self.sdxl_t2i_adapter_factors and not self.t2i_adapter_uris:
            raise RenderLoopConfigError(
                f'You may not specify {a_namer("sdxl_t2i_adapter_factors")} '
                f'without {a_namer("t2i_adapter_uris")}.')

        # Check data type
        supported_dtypes = _pipelinewrapper.supported_data_type_strings()
        if self.dtype not in _pipelinewrapper.supported_data_type_enums():
            raise RenderLoopConfigError(
                f'{a_namer("dtype")} must be {_textprocessing.oxford_comma(supported_dtypes, "or")}')

        # Check batch size
        if self.batch_size is not None and self.batch_size < 1:
            raise RenderLoopConfigError(
                f'{a_namer("batch_size")} must be greater than or equal to 1.')

        # Check model type
        if self.model_type not in _pipelinewrapper.supported_model_type_enums():
            supported_model_types = _textprocessing.oxford_comma(_pipelinewrapper.supported_model_type_strings(), "or")
            raise RenderLoopConfigError(
                f'{a_namer("model_type")} must be one of: {supported_model_types}')

        # Check device
        if not _torchutil.is_valid_device_string(self.device):
            raise RenderLoopConfigError(
                f'{a_namer("device")} {_torchutil.invalid_device_message(self.device, cap=False)}')

        # Check model offload options
        main_offload = [name for name in (
            'model_cpu_offload', 'model_sequential_offload', 'model_group_offload')
            if getattr(self, name)]
        if len(main_offload) > 1:
            raise RenderLoopConfigError(
                f'{a_namer(main_offload[0])} and {a_namer(main_offload[1])} '
                f'may not be enabled simultaneously.')

        second_offload = [name for name in (
            'second_model_cpu_offload', 'second_model_sequential_offload',
            'second_model_group_offload') if getattr(self, name)]
        if len(second_offload) > 1:
            raise RenderLoopConfigError(
                f'{a_namer(second_offload[0])} and {a_namer(second_offload[1])} '
                f'may not be enabled simultaneously.')

        # Check model path is specified
        if self.model_path is None:
            raise RenderLoopConfigError(
                f'{a_namer("model_path")} must be specified')

        # Check clip skip compatibility
        if self.clip_skips:
            if (
                    not _pipelinewrapper.model_type_is_sd(self.model_type) and
                    not _pipelinewrapper.model_type_is_sdxl(self.model_type) and
                    not _pipelinewrapper.model_type_is_sd3(self.model_type) and
                    not _pipelinewrapper.model_type_is_sd3_pix2pix(self.model_type) and
                    self.prompt_weighter_uri is None and
                    not any(getattr(p, 'weighter', None) for p in (self.prompts or []))
            ):
                # prompt weighter may be able to handle clip skips
                # when the pipeline cannot, such is the case for StableCascade
                raise RenderLoopConfigError(
                    f'you cannot specify {a_namer("clip_skips")} for '
                    f'{a_namer("model_type")} values other than '
                    f'"sd", "sdxl", "sd3", or "sd3-pix2pix" when a '
                    f'{a_namer("prompt_weighter_uri")} is not specified, '
                    f'either as an argument or as "<weighter: ...>" in the prompt.')

        # Check tensor output compatibility with batch grid
        if self.batch_grid_size is not None and self.is_output_latents():
            raise RenderLoopConfigError(
                f'{a_namer("batch_grid_size")} cannot be used with latents output formats '
                f'(pt, pth, safetensors). Image grids can only be created from decoded images, '
                f'not raw latents tensors. Use a standard image format such as "png" or "jpg" instead.')

    def _check_model_specific_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check specific requirements for different model types."""
        self._check_video_model_requirements(a_namer)
        self._check_timesteps_requirements(a_namer)
        self._check_stable_cascade_requirements(a_namer)
        self._check_upscaler_requirements(a_namer)
        self._check_pix2pix_requirements(a_namer)
        self._check_transformer_compatibility(a_namer)
        self._check_flux_model_requirements(a_namer)
        self._check_prefixed_flow_options(a_namer)
        self._check_flow_image_model_requirements(a_namer)
        self._check_hydit_model_requirements(a_namer)
        self._check_sd3_model_requirements(a_namer)
        self._check_sdxl_model_requirements(a_namer)
        self._check_floyd_requirements(a_namer)

    def _check_video_model_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check video model types and set their length, fps, and step defaults."""
        if self.video_lengths:
            for value in self.video_lengths:
                if float(value) <= 0:
                    raise RenderLoopConfigError(
                        f'{a_namer("video_lengths")} must be greater than 0. Got {value}.')
        if self.video_fps:
            for value in self.video_fps:
                if float(value) <= 0:
                    raise RenderLoopConfigError(
                        f'{a_namer("video_fps")} must be greater than 0. Got {value}.')

        if not _pipelinewrapper.model_type_is_video_family(self.model_type):
            if self.video_lengths:
                raise RenderLoopConfigError(
                    f'{a_namer("video_lengths")} is only supported for video model types.')
            if self.video_fps:
                raise RenderLoopConfigError(
                    f'{a_namer("video_fps")} is only supported for video model types.')
            for name in _ltx_arguments_in_use(self):
                raise RenderLoopConfigError(
                    f'{a_namer(name)} is only supported for the ltx2 and ltx-video model types.')
            for name in _wan_arguments_in_use(self):
                raise RenderLoopConfigError(
                    f'{a_namer(name)} is only supported for the wan, wan-animate, and '
                    f'wan-animate-2 video model types.')
            return

        if _pipelinewrapper.model_type_is_ltx_family(self.model_type):
            for name in _wan_arguments_in_use(self):
                raise RenderLoopConfigError(
                    f'{a_namer(name)} is only supported for the wan, wan-animate, and '
                    f'wan-animate-2 video model types.')
            self._check_ltx_requirements(a_namer)
        elif _pipelinewrapper.model_type_is_wan(self.model_type):
            for name in _ltx_arguments_in_use(self):
                raise RenderLoopConfigError(
                    f'{a_namer(name)} is only supported for the ltx2 and ltx-video model types.')
            for name in _wan_arguments_in_use(self):
                if name in _WAN_ANIMATE_ONLY_FIELDS:
                    raise RenderLoopConfigError(
                        f'{a_namer(name)} is only supported for --model-type wan-animate.')
            self._check_wan_requirements(a_namer)
        elif _pipelinewrapper.model_type_is_wan_animate(self.model_type):
            for name in _ltx_arguments_in_use(self):
                raise RenderLoopConfigError(
                    f'{a_namer(name)} is only supported for the ltx2 and ltx-video model types.')
            for name in _wan_arguments_in_use(self):
                if name in _WAN_PLAIN_ONLY_FIELDS:
                    raise RenderLoopConfigError(
                        f'{a_namer(name)} is only supported for --model-type wan.')
            self._check_wan_animate_requirements(a_namer)
        elif _pipelinewrapper.model_type_is_wan_animate_2(self.model_type):
            for name in _ltx_arguments_in_use(self):
                raise RenderLoopConfigError(
                    f'{a_namer(name)} is only supported for the ltx2 and ltx-video model types.')
            for name in _wan_arguments_in_use(self):
                if name in _WAN_PLAIN_ONLY_FIELDS or name in _WAN_NOT_ANIMATE_2_FIELDS:
                    raise RenderLoopConfigError(
                        f'{a_namer(name)} cannot be used with --model-type wan-animate-2.')
            self._check_wan_animate_2_requirements(a_namer)
        else:
            for name in _ltx_arguments_in_use(self):
                raise RenderLoopConfigError(
                    f'{a_namer(name)} is only supported for the ltx2 and ltx-video model types.')
            for name in _wan_arguments_in_use(self):
                raise RenderLoopConfigError(
                    f'{a_namer(name)} is only supported for wan video model types.')
        self._check_video_shared_requirements(a_namer)

    def _check_timesteps_requirements(self, a_namer: typing.Callable[[str], str]):
        if self.timesteps:
            if self.sigmas:
                raise RenderLoopConfigError(
                    f'{a_namer("timesteps")} cannot be combined with {a_namer("sigmas")}.')
            for schedule in self.timesteps:
                if isinstance(schedule, str):
                    if not schedule.strip():
                        raise RenderLoopConfigError(
                            f'{a_namer("timesteps")} expression cannot be empty.')
                    continue
                if not schedule or any(int(step) < 0 for step in schedule):
                    raise RenderLoopConfigError(
                        f'{a_namer("timesteps")} must contain non-empty, non-negative schedules.')
            if (_pipelinewrapper.model_type_is_s_cascade_family(self.model_type)
                    and not _pipelinewrapper.model_type_is_s_cascade_decoder(self.model_type)):
                raise RenderLoopConfigError(
                    f'{a_namer("timesteps")} is not supported for this model type.')

    def _check_ltx_requirements(self, a_namer: typing.Callable[[str], str]):
        if _pipelinewrapper.model_type_is_ltx_video(self.model_type):
            ltx2_only = (
                ('ltx_ic_lora_uri', self.ltx_ic_lora_uri),
                ('ltx_audio_guidance_scales', self.ltx_audio_guidance_scales),
                ('ltx_audio_guidance_rescales', self.ltx_audio_guidance_rescales),
                ('ltx_audio_stg_scales', self.ltx_audio_stg_scales),
                ('ltx_audio_modality_scales', self.ltx_audio_modality_scales),
                ('ltx_stg_scales', self.ltx_stg_scales),
                ('ltx_stg_blocks', self.ltx_stg_blocks),
                ('ltx_modality_scales', self.ltx_modality_scales),
                ('ltx_latent_upscale', self.ltx_latent_upscale),
                ('ltx_video_decoder', self.ltx_video_decoder == 'diffusion'),
                ('ltx_diffusion_decoder', self.ltx_diffusion_decoder),
                ('ltx_diffusion_decode_tile', self.ltx_diffusion_decode_tile),
                ('prompt_upsampler', self.prompt_upsampler),
                ('ltx_image_crfs', self.ltx_image_crfs),
                ('ltx_use_cross_timestep', self.ltx_use_cross_timestep is False),
                ('ltx_video_min_seconds', self.ltx_video_min_seconds),
                ('ltx_video_max_seconds', self.ltx_video_max_seconds),
            )
            for name, value in ltx2_only:
                if value:
                    raise RenderLoopConfigError(
                        f'{a_namer(name)} is only supported for --model-type ltx2.')

        if self.ltx_ic_lora_uri:
            try:
                _pipelinewrapper.uris.ICLoRAUri.parse(self.ltx_ic_lora_uri)
            except _pipelinewrapper.uris.InvalidLoRAUriError as e:
                raise RenderLoopConfigError(f'{a_namer("ltx_ic_lora_uri")}: {e}') from e
            if not self.image_seeds:
                raise RenderLoopConfigError(
                    f'{a_namer("ltx_ic_lora_uri")} needs a control clip in {a_namer("image_seeds")}, '
                    f'for example {a_namer("image_seeds")} "control.mp4".')

        if _pipelinewrapper.model_type_is_ltx_family(self.model_type):
            if self.max_sequence_length is not None:
                # LTX-2 encodes prompts with Gemma, LTX-Video with T5
                if _pipelinewrapper.model_type_is_ltx2(self.model_type):
                    limit, name = 1024, 'ltx2'
                else:
                    limit, name = 512, 'ltx-video'
                if self.max_sequence_length < 1 or self.max_sequence_length > limit:
                    raise RenderLoopConfigError(
                        f'{a_namer("max_sequence_length")} must be greater than or equal '
                        f'to 1 and less than or equal to {limit} for {name}.')

        if self.ltx_latent_upscale and self.output_size is None:
            raise RenderLoopConfigError(
                f'{a_namer("ltx_latent_upscale")} needs {a_namer("output_size")}. '
                f'That size is the finished clip. The first pass uses half of each side.')

        if self.ltx_latent_upscale_mode not in ('spatial', 'temporal'):
            raise RenderLoopConfigError(
                f'{a_namer("ltx_latent_upscale_mode")} must be "spatial" or "temporal".')
        if self.ltx_temporal_upscale_rounds not in (1, 2):
            raise RenderLoopConfigError(
                f'{a_namer("ltx_temporal_upscale_rounds")} must be 1 or 2.')
        if self.ltx_latent_upscale_mode != 'spatial' and not self.ltx_latent_upscale:
            raise RenderLoopConfigError(
                f'{a_namer("ltx_latent_upscale_mode")} needs {a_namer("ltx_latent_upscale")}.')
        if self.ltx_temporal_upscale_rounds != 1 and self.ltx_latent_upscale_mode != 'temporal':
            raise RenderLoopConfigError(
                f'{a_namer("ltx_temporal_upscale_rounds")} applies only to temporal mode.')

        if isinstance(self.ltx_latent_upscale, str):
            try:
                _pipelinewrapper.uris.LTXLatentUpsamplerUri.parse(self.ltx_latent_upscale)
            except _pipelinewrapper.uris.InvalidLTXLatentUpsamplerUriError as e:
                raise RenderLoopConfigError(f'{a_namer("ltx_latent_upscale")}: {e}') from e

        refine_without_upscale = (
            ('ltx_stage_sigmas', self.ltx_stage_sigmas),
            ('ltx_noise_scales', self.ltx_noise_scales),
            ('ltx_stage_guidance_scales', self.ltx_stage_guidance_scales),
            ('ltx_stage_audio_guidance_scales', self.ltx_stage_audio_guidance_scales),
            ('ltx_stage_lora_uris', self.ltx_stage_lora_uris),
        )
        if not self.ltx_latent_upscale:
            for name, value in refine_without_upscale:
                if value:
                    raise RenderLoopConfigError(
                        f'{a_namer(name)} is the refine stage of {a_namer("ltx_latent_upscale")}.')

        if self.ltx_stage_lora_uris:
            for uri in self.ltx_stage_lora_uris:
                try:
                    _pipelinewrapper.uris.LoRAUri.parse(uri)
                except _pipelinewrapper.uris.InvalidLoRAUriError as e:
                    raise RenderLoopConfigError(f'{a_namer("ltx_stage_lora_uris")}: {e}') from e

        if self.ltx_video_decoder not in (None, 'conv', 'diffusion'):
            raise RenderLoopConfigError(
                f'{a_namer("ltx_video_decoder")} must be "conv" or "diffusion". '
                f'Got {self.ltx_video_decoder!r}.')

        if self.ltx_diffusion_decode_tile and self.ltx_video_decoder != 'diffusion':
            raise RenderLoopConfigError(
                f'{a_namer("ltx_diffusion_decode_tile")} applies when '
                f'{a_namer("ltx_video_decoder")} is "diffusion".')

        if self.ltx_diffusion_decoder:
            if self.ltx_video_decoder != 'diffusion':
                raise RenderLoopConfigError(
                    f'{a_namer("ltx_diffusion_decoder")} needs '
                    f'{a_namer("ltx_video_decoder")} "diffusion".')
            try:
                _pipelinewrapper.uris.LTXDiffusionDecoderUri.parse(self.ltx_diffusion_decoder)
            except _pipelinewrapper.uris.InvalidLTXDiffusionDecoderUriError as e:
                raise RenderLoopConfigError(
                    f'{a_namer("ltx_diffusion_decoder")}: {e}') from e

        if self.ltx_video_min_seconds or self.ltx_video_max_seconds:
            if self.video_lengths:
                raise RenderLoopConfigError(
                    f'{a_namer("ltx_video_min_seconds")} and {a_namer("ltx_video_max_seconds")} '
                    f'apply when {a_namer("video_lengths")} is omitted and the duration head '
                    f'chooses the length.')
            lows = list(self.ltx_video_min_seconds or [1.0])
            highs = list(self.ltx_video_max_seconds or [20.0])
            if len(lows) != len(highs):
                raise RenderLoopConfigError(
                    f'{a_namer("ltx_video_min_seconds")} and {a_namer("ltx_video_max_seconds")} '
                    f'are paired. Got {len(lows)} lower bound(s) and {len(highs)} upper bound(s).')
            for low, high in zip(lows, highs):
                if float(low) >= float(high):
                    raise RenderLoopConfigError(
                        f'{a_namer("ltx_video_min_seconds")} must be less than '
                        f'{a_namer("ltx_video_max_seconds")}. Got {low} and {high}.')

        if self.ltx_image_crfs:
            for value in self.ltx_image_crfs:
                if int(value) < 0:
                    raise RenderLoopConfigError(
                        f'{a_namer("ltx_image_crfs")} must be greater than or equal to 0.')

        if self.mask_image_processors:
            raise RenderLoopConfigError(
                f'{a_namer("mask_image_processors")} cannot be used with --model-type ltx2 or ltx-video.')

    def _check_wan_requirements(self, a_namer: typing.Callable[[str], str]):
        self._check_wan_common(a_namer, max_sequence=512)

    def _check_wan_animate_requirements(self, a_namer: typing.Callable[[str], str]):
        if self.wan_animate_mode not in (None, 'animate', 'replace'):
            raise RenderLoopConfigError(
                f'{a_namer("wan_animate_mode")} must be "animate" or "replace". '
                f'Got {self.wan_animate_mode!r}.')
        if self.wan_segment_frame_lengths:
            for value in self.wan_segment_frame_lengths:
                if (int(value) - 1) % 4:
                    raise RenderLoopConfigError(
                        f'{a_namer("wan_segment_frame_lengths")} must be 4N+1. Got {value}.')
        if self.video_lengths:
            raise RenderLoopConfigError(
                f'{a_namer("video_lengths")} cannot be used with --model-type wan-animate. '
                f'The output length follows the pose clip.')
        if not self.image_seeds:
            raise RenderLoopConfigError(
                f'--model-type wan-animate needs a character image in {a_namer("image_seeds")}.')
        joined = ' '.join(str(seed) for seed in self.image_seeds)
        has_pose_face = 'wan-pose=' in joined and 'wan-face=' in joined
        has_driving = 'wan-driving=' in joined
        has_custom_derive = bool(self.wan_pose_image_processors and self.wan_face_image_processors)
        if not (has_pose_face or has_driving):
            raise RenderLoopConfigError(
                f'--model-type wan-animate needs wan-pose= and wan-face= clips in '
                f'{a_namer("image_seeds")}, or wan-driving= with --wan-animate-preprocess '
                f'or {a_namer("wan_pose_image_processors")} and {a_namer("wan_face_image_processors")}.')
        if has_driving and not has_pose_face and not self.wan_animate_preprocess and not has_custom_derive:
            raise RenderLoopConfigError(
                'wan-driving= needs --wan-animate-preprocess, or both '
                f'{a_namer("wan_pose_image_processors")} and {a_namer("wan_face_image_processors")}, '
                'unless wan-pose= and wan-face= are also set.')
        self._check_wan_common(a_namer, max_sequence=512)

    def _check_wan_animate_2_requirements(self, a_namer: typing.Callable[[str], str]):
        if self.wan_segment_frame_lengths:
            for value in self.wan_segment_frame_lengths:
                if (int(value) - 1) % 4:
                    raise RenderLoopConfigError(
                        f'{a_namer("wan_segment_frame_lengths")} must be 4N+1. Got {value}.')
        if self.video_lengths:
            raise RenderLoopConfigError(
                f'{a_namer("video_lengths")} cannot be used with --model-type wan-animate-2. '
                f'The output length follows the driving clip.')
        if not self.image_seeds:
            raise RenderLoopConfigError(
                f'--model-type wan-animate-2 needs a character image and wan-driving= '
                f'in {a_namer("image_seeds")}.')
        joined = ' '.join(str(seed) for seed in self.image_seeds)
        if 'wan-driving=' not in joined:
            raise RenderLoopConfigError(
                f'--model-type wan-animate-2 needs wan-driving= in {a_namer("image_seeds")}. '
                f'The driving clip is the motion source.')
        if 'wan-pose=' in joined or 'wan-face=' in joined or 'wan-background=' in joined:
            raise RenderLoopConfigError(
                'wan-pose=, wan-face=, and wan-background= are for --model-type wan-animate. '
                '--model-type wan-animate-2 reads the motion from wan-driving=.')
        self._check_wan_common(a_namer, max_sequence=512)

    def _check_wan_common(self, a_namer: typing.Callable[[str], str], max_sequence: int):
        if self.max_sequence_length is not None:
            if self.max_sequence_length < 1 or self.max_sequence_length > max_sequence:
                raise RenderLoopConfigError(
                    f'{a_namer("max_sequence_length")} must be greater than or equal '
                    f'to 1 and less than or equal to {max_sequence} for '
                    f'{_pipelinewrapper.get_model_type_string(self.model_type)}.')
        if self.wan_second_transformer_uri:
            try:
                _pipelinewrapper.uris.TransformerUri.parse(self.wan_second_transformer_uri)
            except _pipelinewrapper.uris.InvalidTransformerUriError as e:
                raise RenderLoopConfigError(
                    f'{a_namer("wan_second_transformer_uri")}: {e}') from e
        if self.wan_boundary_ratios:
            for value in self.wan_boundary_ratios:
                if float(value) < 0 or float(value) > 1:
                    raise RenderLoopConfigError(
                        f'{a_namer("wan_boundary_ratios")} must be between 0 and 1. Got {value}.')

    def _check_video_shared_requirements(self, a_namer: typing.Callable[[str], str]):
        if self.batch_size is not None and self.batch_size > 1:
            raise RenderLoopConfigError(
                f'{a_namer("batch_size")} is not supported for video model types. '
                f'One argument combination writes one clip.')

        if self.is_output_latents():
            raise RenderLoopConfigError(
                f'Video model types write a clip, not latents. Change {a_namer("image_format")}.')

        if self.quantizer_map:
            if _pipelinewrapper.model_type_is_wan_family(self.model_type):
                # Wan VAE stays float32; quantizing it fights the default cast
                # and breaks AutoencoderKLWan.
                video_quant_names = {
                    'transformer', 'transformer_2', 'text_encoder',
                    'text_encoder_2', 'image_encoder',
                }
                allowed = ('transformer, transformer_2, text_encoder, '
                           'text_encoder_2, or image_encoder')
            elif _pipelinewrapper.model_type_is_minimax_h3(self.model_type):
                video_quant_names = {
                    'transformer', 'transformer_ref', 'text_encoder', 'controlnet'}
                allowed = 'transformer, transformer_ref, text_encoder, or controlnet'
            else:
                video_quant_names = {
                    'transformer', 'text_encoder', 'connectors'
                }
                allowed = 'transformer, text_encoder, or connectors'
                if (_pipelinewrapper.model_type_is_hyvideo_15(self.model_type)
                        or _pipelinewrapper.model_type_is_kandinsky5_video(self.model_type)
                        or _pipelinewrapper.model_type_is_kandinsky6_video(self.model_type)):
                    video_quant_names = {'transformer', 'text_encoder', 'text_encoder_2'}
                    allowed = 'transformer, text_encoder, or text_encoder_2'
            unknown = [name for name in self.quantizer_map if name not in video_quant_names]
            if unknown:
                raise RenderLoopConfigError(
                    f'{a_namer("quantizer_map")} value {unknown[0]!r} cannot be used with '
                    f'--model-type {_pipelinewrapper.get_model_type_string(self.model_type)}. '
                    f'Use {allowed}.')

        blocked = (
            ('controlnet_uris', self.controlnet_uris),
            ('control_lora_uris', self.control_lora_uris),
            ('t2i_adapter_uris', self.t2i_adapter_uris),
            ('ip_adapter_uris', self.ip_adapter_uris),
            ('textual_inversion_uris', self.textual_inversion_uris),
            ('unet_uri', self.unet_uri),
            ('image_encoder_uri', self.image_encoder_uri),
            ('sdxl_refiner_uri', self.sdxl_refiner_uri),
            ('s_cascade_decoder_uri', self.s_cascade_decoder_uri),
            ('second_model_text_encoder_uris', self.second_model_text_encoder_uris),
            ('adetailer_detector_uris', self.adetailer_detector_uris),
            ('prompt_weighter_uri', self.prompt_weighter_uri),
            ('second_prompts', self.second_prompts),
            ('third_prompts', self.third_prompts),
            ('second_prompt_upscaler_uri', self.second_prompt_upscaler_uri),
            ('third_prompt_upscaler_uri', self.third_prompt_upscaler_uri),
            ('clip_skips', self.clip_skips),
            ('pag', self.pag),
            ('pag_scales', self.pag_scales),
            ('pag_adaptive_scales', self.pag_adaptive_scales),
            ('pag_applied_layers', self.pag_applied_layers),
            ('hi_diffusion', self.hi_diffusion),
            ('tea_cache', self.tea_cache),
            ('deep_cache', self.deep_cache),
            ('sada', self.sada),
            ('ras', self.ras),
            ('inpaint_crop', self.inpaint_crop),
            ('inpaint_crop_paddings', self.inpaint_crop_paddings),
            ('inpaint_crop_masked', self.inpaint_crop_masked),
            ('inpaint_crop_feathers', self.inpaint_crop_feathers),
            ('latents', self.latents),
            ('latents_processors', self.latents_processors),
            ('latents_post_processors', self.latents_post_processors),
            ('img2img_latents_processors', self.img2img_latents_processors),
            ('denoising_start', self.denoising_start),
            ('denoising_end', self.denoising_end),
            ('batch_grid_size', self.batch_grid_size),
            ('safety_checker', self.safety_checker),
            ('original_config', self.original_config),
            ('freeu_params', self.freeu_params),
        )
        for name, value in blocked:
            if not value:
                continue
            if name == 'controlnet_uris':
                if _pipelinewrapper.model_type_is_minimax_h3(self.model_type):
                    continue
                raise RenderLoopConfigError(
                    f'{a_namer(name)} cannot be used with --model-type '
                    f'{_pipelinewrapper.get_model_type_string(self.model_type)}.')
            raise RenderLoopConfigError(
                f'{a_namer(name)} cannot be used with video model types.')

        if _pipelinewrapper.model_type_is_kandinsky6_video(self.model_type) and self.lora_uris:
            raise RenderLoopConfigError(
                f'{a_namer("lora_uris")} is not supported for --model-type kandinsky6-video.')

        if self.vae_tiling:
            raise RenderLoopConfigError(
                f'{a_namer("vae_tiling")} cannot be used with video model types. '
                f'Video models always tile the video VAE; that flag is ignored.')

        schedulers = self.scheduler_uri
        if isinstance(schedulers, str) or schedulers is None:
            schedulers = [schedulers]
        allowed = _pipelinewrapper.compatible_scheduler_names(self.model_type)
        if _pipelinewrapper.model_type_is_wan_animate(self.model_type):
            family = 'Wan-Animate'
            extra = ''
        elif _pipelinewrapper.model_type_is_wan_animate_2(self.model_type):
            family = 'Wan-Animate-2'
            extra = ''
        elif _pipelinewrapper.model_type_is_wan(self.model_type):
            family = 'Wan'
            extra = (
                ' including shift and use-dynamic-shifting on '
                'FlowMatchEulerDiscreteScheduler (3.0 for 480p, 5.0 for 720p), '
                'and flow-shift on UniPCMultistepScheduler.'
            )
        elif _pipelinewrapper.model_type_is_hyvideo_15(self.model_type):
            family = 'HunyuanVideo 1.5'
            extra = ''
        elif _pipelinewrapper.model_type_is_motif_video(self.model_type):
            family = 'Motif-Video'
            extra = ''
        elif _pipelinewrapper.model_type_is_kandinsky5_video(self.model_type):
            family = 'Kandinsky 5.0 Video'
            extra = ''
        elif _pipelinewrapper.model_type_is_kandinsky6_video(self.model_type):
            family = 'Kandinsky 6'
            extra = ''
        elif _pipelinewrapper.model_type_is_minimax_h3(self.model_type):
            family = 'MiniMax-H3'
            if self.video_fps:
                for value in self.video_fps:
                    if float(value) != 24:
                        raise RenderLoopConfigError(
                            f'{a_namer("video_fps")} for minimax-h3-video must be 24. '
                            f'Got {value}.')
            if self.video_lengths:
                for value in self.video_lengths:
                    seconds = float(value)
                    if seconds < 5 or seconds > 15:
                        raise RenderLoopConfigError(
                            f'{a_namer("video_lengths")} for minimax-h3-video must be '
                            f'from 5 to 15 seconds. Got {value}.')
            extra = (
                ' --scheduler overlays the video scheduler and '
                '--second-model-scheduler overlays the audio scheduler.'
            )
        else:
            family = 'LTX'
            extra = ' including URI arguments such as shift and use-dynamic-shifting.'
        for item in schedulers:
            if not item or _pipelinewrapper.scheduler_is_help(str(item)):
                continue
            token = str(item).split(';', 1)[0].strip()
            if any(name.startswith(token) for name in allowed):
                continue
            raise RenderLoopConfigError(
                f'{a_namer("scheduler_uri")} value {token!r} cannot be used with video model types. '
                f'{family} accepts {_textprocessing.oxford_comma(sorted(allowed), "or")},{extra} '
                f'Omitting --scheduler keeps the checkpoint scheduler.')

        if self.seed_image_processors and \
                self.seed_image_processors.count(IMAGE_PROCESSOR_SEP) > 1:
            raise RenderLoopConfigError(
                f'Video models accept at most two {a_namer("seed_image_processors")} chains, '
                f'one for the opening image seed media and one for last-frame=.')

        for name in (
                'last_frame_image_processors',
                'wan_pose_image_processors',
                'wan_face_image_processors',
                'wan_driving_image_processors',
                'wan_background_image_processors',
        ):
            value = getattr(self, name)
            if value and value.count(IMAGE_PROCESSOR_SEP) > 0:
                raise RenderLoopConfigError(
                    f'{a_namer(name)} accepts one processor chain.')

    def _check_floyd_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check Floyd model specific requirements."""
        if _pipelinewrapper.model_type_is_floyd_family(self.model_type):
            if self.is_output_latents():
                raise RenderLoopConfigError(
                    f'Outputting latents with {a_namer("image_format")} {self.image_format} '
                    f'is not supported with Deep Floyd model types.'
                )

    def _check_stable_cascade_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check Stable Cascade specific requirements."""
        if _pipelinewrapper.model_type_is_s_cascade_decoder(self.model_type):
            raise RenderLoopConfigError(
                f'Stable Cascade decoder {a_namer("model_type")} may not be used as the primary model.')

        if (_pipelinewrapper.model_type_is_s_cascade_family(self.model_type)
                and not _pipelinewrapper.model_type_is_s_cascade_decoder(self.model_type)):
            if self.hi_diffusion:
                raise RenderLoopConfigError(
                    f'{a_namer("hi_diffusion")} is not supported with Stable Cascade.'
                )

        elif self.s_cascade_decoder_uri:
            raise RenderLoopConfigError(
                f'{a_namer("s_cascade_decoder_uri")} may only be used with "s-cascade"')

    def _check_upscaler_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check upscaler model specific requirements."""
        if not _pipelinewrapper.model_type_is_upscaler_family(self.model_type) \
                and not _pipelinewrapper.model_type_is_floyd_ifs_family(self.model_type):
            if self.upscaler_noise_levels:
                raise RenderLoopConfigError(
                    f'you cannot specify {a_namer("upscaler_noise_levels")} for a '
                    f'non upscaler model type, see: {a_namer("model_type")}.')
        elif (self.upscaler_noise_levels is not None
              and not _pipelinewrapper.model_type_is_upscaler_x4(self.model_type)
              and not _pipelinewrapper.model_type_is_floyd_ifs_family(self.model_type)):
            raise RenderLoopConfigError(
                f'you cannot specify {a_namer("upscaler_noise_levels")} for an upscaler '
                f'model type that is not "upscaler-x4" or "ifs-*", '
                f'see: {a_namer("model_type")}.')

    def _check_pix2pix_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check pix2pix model specific requirements."""
        if not _pipelinewrapper.model_type_is_pix2pix_family(self.model_type):
            if self.image_guidance_scales:
                raise RenderLoopConfigError(
                    f'argument {a_namer("image_guidance_scales")} only valid with '
                    f'pix2pix models, see: {a_namer("model_type")}.')

    def _check_transformer_compatibility(self, a_namer: typing.Callable[[str], str]):
        """Check transformer compatibility with the model type."""
        if self.transformer_uri:
            if not _pipelinewrapper.model_type_is_sd3_family(self.model_type) \
                    and not _pipelinewrapper.model_type_is_flux_family(self.model_type) \
                    and not _pipelinewrapper.model_type_is_flow_image_family(self.model_type) \
                    and not _pipelinewrapper.model_type_is_hydit(self.model_type) \
                    and not _pipelinewrapper.model_type_is_video_family(self.model_type):
                raise RenderLoopConfigError(
                    f'{a_namer("transformer_uri")} is only supported for '
                    f'{a_namer("model_type")} sd3, sd3-pix2pix, flux, flux-fill, '
                    f'flux-kontext, flux2, flux2-klein-kv, z-image, z-image-omni, '
                    f'qwen-image, qwen-image-edit, qwen-image-layered, qwen-image-21, '
                    f'krea2, kandinsky5-image, hydit, hyimage-21, hyimage-21-refiner, '
                    f'minimax-h3-image, ltx2, ltx-video, wan, wan-animate, wan-animate-2, '
                    f'hyvideo-15, motif-video, kandinsky5-video, kandinsky6-video, '
                    f'minimax-h3-video, and flux3.')

    def _check_flux_model_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check Flux model specific requirements."""
        if _pipelinewrapper.model_type_is_flux_family(self.model_type) and self.unet_uri:
            raise RenderLoopConfigError(
                f'{a_namer("unet_uri")} cannot be used with Flux.1 model types. '
                f'Use {a_namer("transformer_uri")} to replace the transformer.')
        if not _pipelinewrapper.model_type_is_flux_family(self.model_type):
            invalid_self = []
            for flux_self in self._non_null_attr_that_start_with('flux'):
                if flux_self.startswith('flux2'):
                    continue
                invalid_self.append(f'you cannot specify {a_namer(flux_self)} '
                                    f'for a non Flux model type, see: {a_namer("model_type")}.')
            if invalid_self:
                raise RenderLoopConfigError('\n'.join(invalid_self))
        else:
            if self.hi_diffusion:
                raise RenderLoopConfigError(
                    f'{a_namer("hi_diffusion")} is not supported with Flux.'
                )
            if self.max_sequence_length is not None:
                if self.max_sequence_length < 1 or self.max_sequence_length > 512:
                    raise RenderLoopConfigError(
                        f'{a_namer("max_sequence_length")} must be greater than or equal '
                        f'to 1 and less than or equal to 512.'
                    )
            if self.flux_true_cfg_scales:
                if not (_pipelinewrapper.model_type_is_flux(self.model_type)
                        or _pipelinewrapper.model_type_is_flux_kontext(self.model_type)):
                    raise RenderLoopConfigError(
                        f'{a_namer("flux_true_cfg_scales")} is only supported for '
                        f'--model-type flux and flux-kontext.')
                if self.control_lora_uris:
                    raise RenderLoopConfigError(
                        f'{a_namer("flux_true_cfg_scales")} cannot be used with '
                        f'{a_namer("control_lora_uris")}. Flux Control LoRA pipelines '
                        f'do not accept true CFG.')
                for scale in self.flux_true_cfg_scales:
                    if scale < 0:
                        raise RenderLoopConfigError(
                            f'{a_namer("flux_true_cfg_scales")} must be greater than or equal to 0.')

    def _check_prefixed_flow_options(self, a_namer: typing.Callable[[str], str]):
        """Reject a Flux.2, Z-Image, or Qwen option on the wrong model type."""
        groups = (
            (_pipelinewrapper.model_type_is_qwen_image_21, (
                'qwen21_resolution', 'qwen21_use_kv_cache',
            ), 'qwen-image-21'),
            (_pipelinewrapper.model_type_is_flux2, (
                'flux2_caption_upsample_temperature',
            ), 'flux2'),
            (_pipelinewrapper.model_type_is_flux2_family, (
                'flux2_text_encoder_out_layers',
            ), 'flux2 or flux2-klein-kv'),
            (_pipelinewrapper.model_type_is_z_image_family, (
                'z_image_cfg_normalization',
                'z_image_cfg_truncation',
            ), 'z-image or z-image-omni'),
            (_pipelinewrapper.model_type_is_qwen_image_family, (
                'qwen_guidance_scale',
            ), 'qwen-image, qwen-image-edit, or qwen-image-layered'),
            (_pipelinewrapper.model_type_is_qwen_image_layered, (
                'qwen_layered_layers',
                'qwen_layered_resolution',
                'qwen_layered_cfg_normalize',
                'qwen_layered_use_en_prompt',
            ), 'qwen-image-layered'),
        )
        for allowed, names, model_type in groups:
            if allowed(self.model_type):
                continue
            for name in names:
                if getattr(self, name) is not None:
                    raise RenderLoopConfigError(
                        f'{a_namer(name)} is only supported for --model-type {model_type}.')

        if self.flux2_caption_upsample_temperature is not None \
                and self.flux2_caption_upsample_temperature < 0:
            raise RenderLoopConfigError(
                f'{a_namer("flux2_caption_upsample_temperature")} must be greater than or equal to 0.')
        if self.z_image_cfg_truncation is not None and self.z_image_cfg_truncation < 0:
            raise RenderLoopConfigError(
                f'{a_namer("z_image_cfg_truncation")} must be greater than or equal to 0.')
        if self.qwen_guidance_scale is not None and self.qwen_guidance_scale < 0:
            raise RenderLoopConfigError(
                f'{a_namer("qwen_guidance_scale")} must be greater than or equal to 0.')
        if self.qwen21_resolution is not None and self.qwen21_resolution < 1:
            raise RenderLoopConfigError(
                f'{a_namer("qwen21_resolution")} must be greater than 0.')
        if self.qwen_layered_layers is not None and self.qwen_layered_layers < 1:
            raise RenderLoopConfigError(
                f'{a_namer("qwen_layered_layers")} must be greater than or equal to 1.')
        if self.qwen_layered_resolution is not None and self.qwen_layered_resolution not in (640, 1024):
            raise RenderLoopConfigError(
                f'{a_namer("qwen_layered_resolution")} must be 640 or 1024.')

    def _check_hydit_model_requirements(self, a_namer: typing.Callable[[str], str]):
        """Validate Hunyuan-DiT specific options."""
        if not _pipelinewrapper.model_type_is_hydit(self.model_type):
            return
        if self.unet_uri:
            raise RenderLoopConfigError(
                f'{a_namer("unet_uri")} cannot be used with --model-type hydit. '
                f'Use {a_namer("transformer_uri")} to replace the DiT.')
        if self.is_pag_enabled():
            raise RenderLoopConfigError(
                f'{a_namer("pag")} is not supported with --model-type hydit.')

    def _check_flow_image_model_requirements(self, a_namer: typing.Callable[[str], str]):
        """Validate adapter and interchange compatibility for flow-image families."""
        if not _pipelinewrapper.model_type_is_flow_image_family(self.model_type):
            return

        model_type = _pipelinewrapper.get_model_type_string(self.model_type)
        rejected = (
            ('t2i_adapter_uris', self.t2i_adapter_uris),
            ('ip_adapter_uris', self.ip_adapter_uris),
            ('unet_uri', self.unet_uri),
            ('prompt_weighter_uri', self.prompt_weighter_uri),
            ('clip_skips', self.clip_skips),
            ('second_prompts', self.second_prompts),
            ('third_prompts', self.third_prompts),
            ('pag', self.pag),
            ('pag_scales', self.pag_scales),
            ('pag_adaptive_scales', self.pag_adaptive_scales),
            ('pag_applied_layers', self.pag_applied_layers),
            ('sdxl_refiner_uri', self.sdxl_refiner_uri),
        )
        for name, value in rejected:
            if value:
                raise RenderLoopConfigError(
                    f'{a_namer(name)} cannot be used with --model-type {model_type}.')

        if self.control_lora_uris:
            raise RenderLoopConfigError(
                f'{a_namer("control_lora_uris")} cannot be used with --model-type {model_type}.')

        if self.controlnet_uris and not (
                _pipelinewrapper.model_type_is_z_image(self.model_type)
                or _pipelinewrapper.model_type_is_qwen_image(self.model_type)):
            raise RenderLoopConfigError(
                f'{a_namer("controlnet_uris")} cannot be used with --model-type {model_type}. '
                f'ControlNet is supported for z-image and qwen-image.')

        if _pipelinewrapper.model_type_is_z_image(self.model_type) and self.controlnet_uris:
            for uri in self.controlnet_uris:
                try:
                    parsed = _pipelinewrapper.uris.ControlNetUri.parse(
                        uri, model_type=_pipelinewrapper.ModelType.Z_IMAGE)
                except _pipelinewrapper.uris.InvalidControlNetUriError as e:
                    raise RenderLoopConfigError(
                        f'{a_namer("controlnet_uris")}: {e}') from e
                if parsed.start != 0.0 or parsed.end != 1.0:
                    raise RenderLoopConfigError(
                        'Z-Image ControlNet only accepts scale. '
                        f'{a_namer("controlnet_uris")} start and end are not pipeline arguments.')

        if _pipelinewrapper.model_type_is_qwen_image_21(self.model_type) \
                and self.max_sequence_length is not None:
            raise RenderLoopConfigError(
                f'{a_namer("max_sequence_length")} is not supported by Qwen-Image 2.1.')

        if self.max_sequence_length is not None:
            limit = 1024 if (
                _pipelinewrapper.model_type_is_qwen_image_family(self.model_type)
                or _pipelinewrapper.model_type_is_kandinsky5_image(self.model_type)
            ) else 512
            if self.max_sequence_length < 1 or self.max_sequence_length > limit:
                raise RenderLoopConfigError(
                    f'{a_namer("max_sequence_length")} must be from 1 to {limit} '
                    f'for --model-type {model_type}.')

    def _check_sd3_model_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check SD3 model specific requirements."""
        if not _pipelinewrapper.model_type_is_sd3_family(self.model_type):
            invalid_self = []
            for sd3_self in self._non_null_attr_that_start_with('sd3'):
                invalid_self.append(f'you cannot specify {a_namer(sd3_self)} '
                                    f'for a non SD3 model type, see: {a_namer("model_type")}.')
            if invalid_self:
                raise RenderLoopConfigError('\n'.join(invalid_self))
        else:
            if self.hi_diffusion:
                raise RenderLoopConfigError(
                    f'{a_namer("hi_diffusion")} is not supported with Stable Diffusion 3.'
                )

            if self.max_sequence_length is not None:
                if self.controlnet_uris:
                    raise RenderLoopConfigError(
                        f'{a_namer("max_sequence_length")} is not supported when '
                        f'{a_namer("controlnet_uris")} is specified.')

                if self.max_sequence_length < 1 or self.max_sequence_length > 512:
                    raise RenderLoopConfigError(
                        f'{a_namer("max_sequence_length")} must be greater than or equal '
                        f'to 1 and less than or equal to 512.'
                    )

            if self.unet_uri or self.second_model_unet_uri:
                raise RenderLoopConfigError(
                    f'Stable Diffusion 3 does not support the '
                    f'use of {a_namer("unet_uri")}/{a_namer("second_model_unet_uri")}.')

    def _check_sdxl_model_requirements(self, a_namer: typing.Callable[[str], str]):
        """Check SDXL model specific requirements."""
        # Check if we're using an SDXL or Kolors model
        is_sdxl_model = (_pipelinewrapper.model_type_is_sdxl_family(self.model_type) or
                         _pipelinewrapper.model_type_is_kolors(self.model_type))

        if not is_sdxl_model:
            # Not an SDXL model, check for incompatible arguments
            invalid_self = []
            for sdxl_self in self._non_null_attr_that_start_with('sdxl'):
                invalid_self.append(f'you cannot specify {a_namer(sdxl_self)} '
                                    f'for a non SDXL model type, see: {a_namer("model_type")}.')
            if invalid_self:
                raise RenderLoopConfigError('\n'.join(invalid_self))
            return

        # We have an SDXL or Kolors model, check refiner compatibility
        if not self.sdxl_refiner_uri:
            # No refiner specified, check for incompatible refiner-specific arguments
            invalid_self = []
            for sdxl_self in self._non_null_second_model_arguments('sdxl_refiner'):
                invalid_self.append(
                    f'you cannot specify {a_namer(sdxl_self)} '
                    f'without {a_namer("sdxl_refiner_uri")}.')

            # High noise fractions require a refiner
            if self.sdxl_high_noise_fractions is not None:
                invalid_self.append(
                    f'you cannot specify {a_namer("sdxl_high_noise_fractions")} '
                    f'without {a_namer("sdxl_refiner_uri")}.')

            if invalid_self:
                raise RenderLoopConfigError('\n'.join(invalid_self))

    def _process_image_seeds(self, a_namer: typing.Callable[[str], str], help_mode: bool):
        """Process image seeds and verify compatibility."""
        if not self.image_seeds:
            return

        # Video models accept a user value as the LTX condition strength when an
        # image seed omits strength=. They do not receive the img2img default of 0.8.
        no_seed_strength = (_pipelinewrapper.model_type_is_upscaler_family(self.model_type) or
                            _pipelinewrapper.model_type_is_pix2pix_family(self.model_type) or
                            _pipelinewrapper.model_type_is_s_cascade_family(self.model_type) or
                            _pipelinewrapper.model_type_is_flux_fill(self.model_type) or
                            _pipelinewrapper.model_type_is_flux_kontext(self.model_type))
        user_provided_image_seed_strengths = self.image_seed_strengths is not None

        if user_provided_image_seed_strengths and no_seed_strength:
            raise RenderLoopConfigError(
                f'{a_namer("image_seed_strengths")} '
                f'cannot be used with pix2pix, upscaler, stablecascade, flux-fill, or flux-kontext.')

        # Check upscaler noise level compatibility
        self._check_upscaler_requirements(a_namer)

        # Parse and validate each image seed URI
        parsed_image_seeds = []
        for uri in self.image_seeds:
            parsed_image_seeds.append(
                self._check_image_seed_uri(
                    uri=uri,
                    attribute_namer=a_namer))

        # Verify pipeline compatibility
        self._verify_pipeline_compatibility(
            parsed_image_seeds=parsed_image_seeds,
            help_mode=help_mode,
            a_namer=a_namer
        )

        # Check for additional compatibility issues
        self._check_adetailer_mask_compatibility(
            parsed_image_seeds=parsed_image_seeds,
            a_namer=a_namer
        )

        self._check_image_input_compatibility(
            parsed_image_seeds=parsed_image_seeds,
            user_provided_image_seed_strengths=user_provided_image_seed_strengths,
            a_namer=a_namer
        )

        # Store parsed image seeds
        self.parsed_image_seeds = parsed_image_seeds
        self._check_regione_image_seeds(parsed_image_seeds, a_namer)
        self._check_wan_video_to_video_lengths(parsed_image_seeds, a_namer)

    def _check_wan_video_to_video_lengths(self, parsed_image_seeds, a_namer):
        """Reject ``--video-lengths`` when a Wan seed is already known to be a clip."""
        if (not self.video_lengths
                or not _pipelinewrapper.model_type_is_wan(self.model_type)
                or not parsed_image_seeds):
            return
        for parsed in parsed_image_seeds:
            paths = list(parsed.images or [])
            if parsed.end_image:
                continue
            for path in paths:
                mimetype = _mediainput.guess_mimetype(path)
                if mimetype is not None and (
                        _mediainput.mimetype_is_video(mimetype)
                        or _mediainput.mimetype_is_animated_image(mimetype)):
                    raise RenderLoopConfigError(
                        f'{a_namer("video_lengths")} cannot be used with Wan video-to-video. '
                        f'The output length follows the input clip.')

    def _check_regione_image_seeds(self, parsed_image_seeds, a_namer):
        regione_enabled = self.is_regione_enabled()
        if not regione_enabled:
            return
        if any(seed.mask_images for seed in parsed_image_seeds):
            raise RenderLoopConfigError(
                f'{a_namer("regione")} does not support inpaint masks in {a_namer("image_seeds")}.')

    def _verify_pipeline_compatibility(self,
                                       parsed_image_seeds: typing.List[_mediainput.ImageSeedParseResult],
                                       help_mode: bool,
                                       a_namer: typing.Callable[[str], str]):
        """Verify that a pipeline can be built for the given configuration."""
        if _pipelinewrapper.model_type_is_video_family(self.model_type):
            return
        try:
            for image_seed in parsed_image_seeds:
                is_control_guidance_spec = \
                    (self.controlnet_uris or self.control_lora_uris or self.t2i_adapter_uris) and image_seed.is_single_spec

                if (_pipelinewrapper.model_type_image_is_condition(self.model_type)
                        and not _pipelinewrapper.model_type_is_kandinsky5_image(self.model_type)
                        and image_seed.images and not image_seed.mask_images
                        and not self.adetailer_detector_uris):
                    # Condition images. There is no img2img class.
                    pipeline_type = _pipelinewrapper.PipelineType.TXT2IMG
                elif image_seed.images and (self.adetailer_detector_uris or image_seed.mask_images):
                    pipeline_type = _pipelinewrapper.PipelineType.INPAINT
                elif image_seed.images and not is_control_guidance_spec:
                    pipeline_type = _pipelinewrapper.PipelineType.IMG2IMG
                else:
                    pipeline_type = _pipelinewrapper.PipelineType.TXT2IMG

                if (self.flux_true_cfg_scales
                        and self.controlnet_uris
                        and pipeline_type in (
                            _pipelinewrapper.PipelineType.IMG2IMG,
                            _pipelinewrapper.PipelineType.INPAINT)):
                    raise RenderLoopConfigError(
                        f'{a_namer("flux_true_cfg_scales")} cannot be used with '
                        f'{a_namer("controlnet_uris")} in img2img or inpaint mode. '
                        f'Flux ControlNet text-to-image accepts true CFG.')

                # Check if a class can handle the operation
                _pipelinewrapper.get_pipeline_class(
                    model_type=self.model_type,
                    pipeline_type=pipeline_type,
                    unet_uri=self.unet_uri,
                    transformer_uri=self.transformer_uri,
                    vae_uri=self.vae_uri,
                    lora_uris=self.lora_uris,
                    image_encoder_uri=self.image_encoder_uri,
                    ip_adapter_uris=self.ip_adapter_uris,
                    textual_inversion_uris=self.textual_inversion_uris,
                    controlnet_uris=self.controlnet_uris,
                    control_lora_uris=self.control_lora_uris,
                    t2i_adapter_uris=self.t2i_adapter_uris,
                    pag=self.is_pag_enabled(),
                    help_mode=help_mode
                )
        except _pipelinewrapper.UnsupportedPipelineConfigError as e:
            raise RenderLoopConfigError(str(e)) from e

    def _check_adetailer_mask_compatibility(self,
                                            parsed_image_seeds: typing.List[_mediainput.ImageSeedParseResult],
                                            a_namer: typing.Callable[[str], str]):
        """Check that adetailer is not used with manual inpaint masks."""
        if self.adetailer_detector_uris and any(p.mask_images is not None for p in parsed_image_seeds):
            raise RenderLoopConfigError(
                f'Cannot specify inpaint masks when using {a_namer("adetailer_detector_uris")}, inpaint masks '
                f'are generated automatically with this option.'
            )

    def _check_image_input_compatibility(self,
                                         parsed_image_seeds: typing.List[_mediainput.ImageSeedParseResult],
                                         user_provided_image_seed_strengths: bool,
                                         a_namer: typing.Callable[[str], str]):
        """Check compatibility of image inputs with model type and settings."""
        if all(p.images is None for p in parsed_image_seeds) and self.image_seed_strengths:
            raise RenderLoopConfigError(
                f'{a_namer("image_seed_strengths")} '
                f'cannot be used unless an img2img operation exists '
                f'in at least one {a_namer("image_seeds")} definition.')

        if any(p.reference_images for p in parsed_image_seeds):
            flux2 = _pipelinewrapper.model_type_is_flux2(self.model_type)
            wan = _pipelinewrapper.model_type_is_wan(self.model_type)
            minimax = _pipelinewrapper.model_type_is_minimax_h3(self.model_type)
            if not flux2 and not wan and not minimax:
                raise RenderLoopConfigError(
                    f'{a_namer("image_seeds")} reference= is only for --model-type flux2, wan, '
                    f'or minimax-h3-video.')
            if flux2 and any(p.reference_images and not p.mask_images for p in parsed_image_seeds):
                raise RenderLoopConfigError(
                    'reference= is the extra image next to a Flux.2 Klein inpaint. '
                    'Text-to-image references are the seed images themselves.')

        if self.controlnet_uris and _pipelinewrapper.model_type_is_video_family(self.model_type):
            if not _pipelinewrapper.model_type_is_minimax_h3(self.model_type):
                raise RenderLoopConfigError(
                    f'{a_namer("controlnet_uris")} is not supported for this video model. '
                    'minimax-h3-video accepts one MiniMax-H3 Fun control branch.')
            if len(self.controlnet_uris) != 1:
                raise RenderLoopConfigError(
                    'minimax-h3-video accepts one --control-nets model.')
            try:
                parsed_control = _pipelinewrapper.uris.ControlNetUri.parse(
                    self.controlnet_uris[0], _pipelinewrapper.ModelType.MINIMAX_H3)
            except _pipelinewrapper.uris.InvalidControlNetUriError as error:
                raise RenderLoopConfigError(
                    f'{a_namer("controlnet_uris")}: {error}') from error
            if (parsed_control.start != 0.0 or parsed_control.end != 1.0
                    or parsed_control.compile):
                raise RenderLoopConfigError(
                    'minimax-h3-video --control-nets accepts scale and quantizer. '
                    'start, end, mode, and compile are not used.')

        if (any(getattr(p, 'audio_latents', None) for p in parsed_image_seeds)
                and not _pipelinewrapper.model_type_is_minimax_h3(self.model_type)):
            raise RenderLoopConfigError(
                'The image seed argument "audio-latents" is only supported for '
                '--model-type minimax-h3-video.')

        if (_pipelinewrapper.model_type_image_is_condition(self.model_type)
                and not self.adetailer_detector_uris
                and user_provided_image_seed_strengths
                and any(p.images and not p.mask_images for p in parsed_image_seeds)):
            raise RenderLoopConfigError(
                f'{a_namer("image_seed_strengths")} cannot be used with these condition images. '
                f'There is no img2img strength.')

        # Check flux-fill compatibility
        if not all(p.mask_images is not None for p in parsed_image_seeds):
            if _pipelinewrapper.model_type_is_flux_fill(self.model_type) \
                    and not self.adetailer_detector_uris:
                raise RenderLoopConfigError(
                    f'Only inpainting {a_namer("image_seeds")} '
                    f'definitions can be used with {a_namer("model_type")} flux-fill.')

        # Check non-inpainting mode compatibility
        if all(p.mask_images is None for p in parsed_image_seeds):

            if _pipelinewrapper.model_type_is_ifs(self.model_type):
                if user_provided_image_seed_strengths:
                    raise RenderLoopConfigError(
                        f'{a_namer("image_seed_strengths")} '
                        f'cannot be used with {a_namer("model_type")} ifs '
                        f'when no inpainting is taking place in any image seed '
                        f'specification.')

            if self.is_inpaint_crop_enabled():
                raise RenderLoopConfigError(
                    f'All image seeds must be inpainting '
                    f'definitions when {a_namer("inpaint_crop")} or related arguments are used.'
                )

        # Check batching compatibility
        if self.is_inpaint_crop_enabled():
            for image_seed in parsed_image_seeds:
                if ((image_seed.images is not None and len(list(image_seed.images)) > 1) or
                        (image_seed.mask_images is not None and len(list(image_seed.mask_images)) > 1)):
                    raise RenderLoopConfigError(
                        f'Inpaint batching via {a_namer("image_seeds")} batching syntax is '
                        f'not supported with {a_namer("inpaint_crop")}, but you may '
                        f'use {a_namer("batch_size")}')

    def _check_image_seed_uri(self,
                              uri: str,
                              attribute_namer: typing.Callable[[str], str]) -> _mediainput.ImageSeedParseResult:
        """
        Check image seed URI for compatibility with the current configuration.
        
        :param uri: The URI to check
        :param attribute_namer: Function to name attributes in error messages
        :return: Parsed image seed result
        """
        a_namer = attribute_namer

        try:
            parsed = _mediainput.parse_image_seed_uri(uri)
        except _mediainput.ImageSeedError as e:
            raise RenderLoopConfigError(e) from e

        mask_part = 'mask=my-mask.png;' if parsed.mask_images else ''
        # ^ Used for nice messages about image seed keyword argument misuse

        # Check model-specific image seed requirements
        self._check_model_specific_image_seed_requirements(
            parsed=parsed,
            uri=uri,
            a_namer=a_namer
        )

        # Check adapter image compatibility
        self._check_adapter_image_compatibility(
            parsed=parsed,
            uri=uri,
            a_namer=a_namer
        )

        # Check image processor compatibility
        self._check_image_processor_compatibility(
            parsed=parsed,
            uri=uri,
            a_namer=a_namer
        )

        # Check latents processor compatibility
        self._check_latents_processor_compatibility(
            parsed=parsed,
            uri=uri,
            a_namer=a_namer
        )

        # Check adapter compatibility
        self._check_adapter_compatibility(
            parsed=parsed,
            uri=uri,
            a_namer=a_namer
        )

        # Check control guidance compatibility
        self._check_control_guidance_compatibility(
            parsed=parsed,
            uri=uri,
            a_namer=a_namer
        )

        # Check deep floyd compatibility
        self._check_floyd_compatibility(
            parsed=parsed,
            uri=uri,
            a_namer=a_namer,
            mask_part=mask_part
        )

        return parsed

    def _image_seed_strength_unsupported(self, parsed: _mediainput.ImageSeedParseResult) -> bool:
        """True when this seed's ``strength=`` keyword cannot affect generation.

        Video models use it as a condition weight. Img2img and inpaint use it
        as noise strength. Pix2pix, the upscalers, Stable Cascade, Flux Fill,
        Flux Kontext, and Floyd ``ifs`` without a mask do not. A condition
        image has no strength either, unless ``--adetailer-detectors`` turns
        that seed into inpaint.
        """
        model_type = self.model_type
        if _pipelinewrapper.model_type_is_video_family(model_type):
            return False
        if (_pipelinewrapper.model_type_is_upscaler_family(model_type)
                or _pipelinewrapper.model_type_is_pix2pix_family(model_type)
                or _pipelinewrapper.model_type_is_s_cascade_family(model_type)
                or _pipelinewrapper.model_type_is_flux_fill(model_type)
                or _pipelinewrapper.model_type_is_flux_kontext(model_type)):
            return True
        if (_pipelinewrapper.model_type_image_is_condition(model_type)
                and not self.adetailer_detector_uris
                and parsed.images and not parsed.mask_images):
            return True
        if _pipelinewrapper.model_type_is_ifs(model_type) and not parsed.mask_images:
            return True
        return False

    def _check_model_specific_image_seed_requirements(self,
                                                      parsed: _mediainput.ImageSeedParseResult,
                                                      uri: str,
                                                      a_namer: typing.Callable[[str], str]):
        """Check model-specific requirements for image seeds."""
        if (parsed.images is None and parsed.mask_images
                and not _pipelinewrapper.model_type_is_wan_family(self.model_type)):
            raise RenderLoopConfigError(
                'Cannot use "mask" without an image seed. '
                'mask= with only a control= clip is a Wan VACE input.')

        if parsed.end_image is not None and not _pipelinewrapper.model_type_is_video_family(self.model_type):
            raise RenderLoopConfigError(
                'The image seed argument "last-frame" is only supported for video model types.')

        if self.last_frame_image_processors and not _pipelinewrapper.model_type_is_video_family(self.model_type):
            raise RenderLoopConfigError(
                f'{a_namer("last_frame_image_processors")} is only supported for video model types.')

        if (parsed.ltx_condition_index is not None or parsed.ltx_extra_conditions) and (
                not _pipelinewrapper.model_type_is_ltx_family(self.model_type)):
            raise RenderLoopConfigError(
                'Image seed ltx-index and " ++ " conditions are only supported '
                'for --model-type ltx2 or ltx-video.')

        if (parsed.ltx_condition_strength is not None
                and self._image_seed_strength_unsupported(parsed)):
            raise RenderLoopConfigError(
                'Image seed strength= is not supported by --model-type '
                f'{_pipelinewrapper.get_model_type_string(self.model_type)}.')

        if _pipelinewrapper.model_type_is_video_family(self.model_type):
            import dgenerate.pipelinewrapper.videopipelines as _videopipelines
            ic_lora = bool(self.ltx_ic_lora_uri)
            try:
                _videopipelines.classify_video_seed(
                    self.model_type, parsed, ic_lora,
                    controlnet=bool(self.controlnet_uris))
            except _pipelinewrapper.UnsupportedPipelineConfigError as e:
                raise RenderLoopConfigError(str(e)) from e
            minimax_control = (
                bool(self.controlnet_uris)
                and _pipelinewrapper.model_type_is_minimax_h3(self.model_type))
            _, _, control = _videopipelines.video_seed_slots(
                parsed, ic_lora, control_guidance=minimax_control)
            if self.control_image_processors and control is None:
                if _pipelinewrapper.model_type_is_ltx_family(self.model_type):
                    raise RenderLoopConfigError(
                        f'{a_namer("control_image_processors")} runs on the IC-LoRA control clip, '
                        f'and {a_namer("image_seeds")} "{uri}" has none. '
                        f'Load an IC-LoRA with {a_namer("ltx_ic_lora_uri")}.')
                if minimax_control:
                    raise RenderLoopConfigError(
                        f'{a_namer("control_image_processors")} runs on the control video, '
                        f'and {a_namer("image_seeds")} "{uri}" has none.')
                raise RenderLoopConfigError(
                    f'{a_namer("control_image_processors")} runs on the image seed control= clip, '
                    f'and {a_namer("image_seeds")} "{uri}" has none.')
            if self.last_frame_image_processors and parsed.end_image is None:
                raise RenderLoopConfigError(
                    f'{a_namer("last_frame_image_processors")} runs on the image seed last-frame= clip, '
                    f'and {a_namer("image_seeds")} "{uri}" has none.')
            if self.wan_driving_image_processors and parsed.wan_driving_video is None:
                raise RenderLoopConfigError(
                    f'{a_namer("wan_driving_image_processors")} runs on the image seed wan-driving= clip, '
                    f'and {a_namer("image_seeds")} "{uri}" has none.')
            if self.wan_pose_image_processors and parsed.wan_pose_video is None and parsed.wan_driving_video is None:
                raise RenderLoopConfigError(
                    f'{a_namer("wan_pose_image_processors")} runs on wan-pose= or wan-driving=, '
                    f'and {a_namer("image_seeds")} "{uri}" has neither.')
            if self.wan_face_image_processors and parsed.wan_face_video is None and parsed.wan_driving_video is None:
                raise RenderLoopConfigError(
                    f'{a_namer("wan_face_image_processors")} runs on wan-face= or wan-driving=, '
                    f'and {a_namer("image_seeds")} "{uri}" has neither.')
            if self.wan_background_image_processors and parsed.wan_background_video is None:
                raise RenderLoopConfigError(
                    f'{a_namer("wan_background_image_processors")} runs on the image seed wan-background= clip, '
                    f'and {a_namer("image_seeds")} "{uri}" has none.')

        if _pipelinewrapper.model_type_is_s_cascade_family(self.model_type):
            if not parsed.is_single_spec:
                raise RenderLoopConfigError(
                    f'{a_namer("image_seeds")} configurations other than plain '
                    f'img2img are not supported for Stable Cascade.')

        if _pipelinewrapper.model_type_is_upscaler_family(self.model_type):
            if not parsed.is_single_spec:
                raise RenderLoopConfigError(
                    f'{a_namer("image_seeds")} configurations other than plain '
                    f'img2img are not supported for Stable Diffusion upscaler models.')

        if (_pipelinewrapper.model_type_is_sd(self.model_type)
                and parsed.latents and parsed.images and not parsed.mask_images
                and not self.controlnet_uris and not self.control_lora_uris):
            raise RenderLoopConfigError(
                'Raw latents (latents=) cannot be used with plain Stable Diffusion 1.5 / 2.x '
                'img2img because diffusers StableDiffusionImg2ImgPipeline ignores the latents '
                'argument. Use latents: for txt2img, or add a mask= for inpainting.')

        if (_pipelinewrapper.model_type_is_hyvideo_15(self.model_type)
                or _pipelinewrapper.model_type_is_motif_video(self.model_type)
                or _pipelinewrapper.model_type_is_kandinsky5_video(self.model_type)
                or _pipelinewrapper.model_type_is_kandinsky6_video(self.model_type)):
            if parsed.images:
                mimetype = _mediainput.guess_mimetype(parsed.images[0])
                if mimetype is not None and (
                        _mediainput.mimetype_is_video(mimetype)
                        or _mediainput.mimetype_is_animated_image(mimetype)):
                    raise RenderLoopConfigError(
                        f'{_pipelinewrapper.get_model_type_string(self.model_type)} accepts '
                        f'one still condition image, not a video or animated image: "{parsed.images[0]}".')

        if _pipelinewrapper.model_type_is_sdxl_family(self.model_type):
            if self.denoising_start is not None and self.denoising_start != 0.0:
                if not parsed.images:
                    raise RenderLoopConfigError(
                        f'{a_namer("denoising_start")} may not be used with SDXL and an '
                        f'{a_namer("image_seeds")} URI that does not contain an img2img image source, '
                        f'if you are trying to refine latents, pass them in as a normal img2img definition.')

    def _check_adapter_image_compatibility(self,
                                           parsed: _mediainput.ImageSeedParseResult,
                                           uri: str,
                                           a_namer: typing.Callable[[str], str]):
        """Check compatibility of adapter images with IP adapters."""
        if parsed.adapter_images:
            if not self.ip_adapter_uris:
                raise RenderLoopConfigError(
                    f'You may not use IP Adapter images in your {a_namer("image_seeds")} specification '
                    f'without specifying {a_namer("ip_adapter_uris")}.')

            number_of_ip_adapter_image_groups = len(parsed.adapter_images)
            number_of_ip_adapter_uris = len(self.ip_adapter_uris)

            if len(parsed.adapter_images) != number_of_ip_adapter_uris:
                raise RenderLoopConfigError(
                    f'The amount of IP Adapter image groups in your {a_namer("image_seeds")} specification "{uri}" '
                    f'must equal the number of {a_namer("ip_adapter_uris")} supplied. You have supplied '
                    f'{number_of_ip_adapter_image_groups} IP Adapter image groups for {number_of_ip_adapter_uris} IP '
                    f'Adapter models.')

    def _check_latents_processor_compatibility(self,
                                               parsed: _mediainput.ImageSeedParseResult,
                                               uri: str,
                                               a_namer: typing.Callable[[str], str]):
        if self.img2img_latents_processors:
            if not parsed.images or not any(_mediainput.is_tensor_file(i) for i in parsed.images):
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" does not '
                    f'contain any tensor file (latents) img2img inputs, therefore '
                    f'{a_namer("img2img_latents_processors")} cannot be used.'
                )

            num_img2img_latents = len(parsed.images) if parsed.images is not None else 0

            latents_processor_chain_count = \
                (sum(1 for p in self.img2img_latents_processors if
                     p == _pipelinewrapper.constants.LATENTS_PROCESSOR_SEP) + 1)

            if latents_processor_chain_count > num_img2img_latents:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_img2img_latents} '
                    f'tensor file (latents) img2img image sources, and you have specified {latents_processor_chain_count} '
                    f'{a_namer("img2img_latents_processors")} actions / action chains. The amount of processors '
                    f'must not exceed the amount of inputs.'
                )

        if self.latents_processors:
            if not parsed.latents:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" does not '
                    f'contain any raw latents tensor file inputs, therefore '
                    f'{a_namer("latents_processors")} cannot be used.'
                )

            num_latents = len(parsed.latents) if parsed.latents is not None else 0

            latents_processor_chain_count = \
                (sum(1 for p in self.latents_processors if
                     p == _pipelinewrapper.constants.LATENTS_PROCESSOR_SEP) + 1)

            if latents_processor_chain_count > num_latents:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_latents} '
                    f'tensor file (raw latents) inputs, and you have specified {latents_processor_chain_count} '
                    f'{a_namer("latents_processors")} actions / action chains. The amount of processors '
                    f'must not exceed the amount of inputs.'
                )

    def _check_image_processor_compatibility(self,
                                             parsed: _mediainput.ImageSeedParseResult,
                                             uri: str,
                                             a_namer: typing.Callable[[str], str]):
        """Check compatibility of image processors with available images."""
        if self.seed_image_processors and not _pipelinewrapper.model_type_is_video_family(self.model_type):
            num_img2img_images = len(parsed.images) if parsed.images is not None else 0

            seed_processor_chain_count = \
                (sum(1 for p in self.seed_image_processors if p == IMAGE_PROCESSOR_SEP) + 1)

            if seed_processor_chain_count > num_img2img_images:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_img2img_images} '
                    f'img2img image sources, and you have specified {seed_processor_chain_count} '
                    f'{a_namer("seed_image_processors")} actions / action chains. The amount of processors '
                    f'must not exceed the amount of img2img images.'
                )

        if self.mask_image_processors:
            num_mask_images = len(parsed.mask_images) if parsed.mask_images is not None else 0

            mask_processor_chain_count = \
                (sum(1 for p in self.mask_image_processors if p == IMAGE_PROCESSOR_SEP) + 1)

            if mask_processor_chain_count > num_mask_images:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_mask_images} '
                    f'inpaint mask image sources, and you have specified {mask_processor_chain_count} '
                    f'{a_namer("mask_image_processors")} actions / action chains. The amount of processors '
                    f'must not exceed the amount of inpaint mask images.'
                )

        if self.reference_image_processors:
            num_reference_images = len(parsed.reference_images) if parsed.reference_images is not None else 0
            reference_processor_chain_count = \
                (sum(1 for p in self.reference_image_processors if p == IMAGE_PROCESSOR_SEP) + 1)
            if reference_processor_chain_count > num_reference_images:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_reference_images} '
                    f'reference image sources, and you have specified {reference_processor_chain_count} '
                    f'{a_namer("reference_image_processors")} actions / action chains. The amount of processors '
                    f'must not exceed the amount of reference images.'
                )

        if self.adapter_image_processors:
            num_adapter_groups = len(parsed.adapter_images) if parsed.adapter_images is not None else 0
            adapter_processor_chain_count = \
                (sum(1 for p in self.adapter_image_processors if p == IMAGE_PROCESSOR_SEP) + 1)
            if adapter_processor_chain_count > num_adapter_groups:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_adapter_groups} '
                    f'IP adapter image groups, and you have specified {adapter_processor_chain_count} '
                    f'{a_namer("adapter_image_processors")} actions / action chains. The amount of processors '
                    f'must not exceed the amount of adapter groups.'
                )

    def _check_adapter_compatibility(self,
                                     parsed: _mediainput.ImageSeedParseResult,
                                     uri: str,
                                     a_namer: typing.Callable[[str], str]):
        """Check T2I adapter or ControlNet compatibility with the image seeds."""
        control_image_paths = parsed.get_control_image_paths()
        num_control_images = len(control_image_paths) if control_image_paths is not None else 0

        if self.t2i_adapter_uris:
            adapter_with_control = (
                bool(parsed.adapter_images)
                and _pipelinewrapper.model_type_is_sdxl_family(self.model_type)
                and parsed.images is None
                and parsed.mask_images is None
                and parsed.floyd_image is None
                and parsed.reference_images is None
                and parsed.latents is None
                and bool(parsed.control_images))
            if not parsed.is_single_spec and not adapter_with_control:
                if parsed.images or parsed.mask_images:
                    raise RenderLoopConfigError(
                        f'You may not use img2img or inpainting in your {a_namer("image_seeds")} specification '
                        f'when using {a_namer("t2i_adapter_uris")} as it is not supported.')
                if parsed.adapter_images and _pipelinewrapper.model_type_is_sdxl_family(self.model_type):
                    raise RenderLoopConfigError(
                        f'Your {a_namer("image_seeds")} specification "{uri}" must also supply control= '
                        f'guidance images when combining IP Adapter images with {a_namer("t2i_adapter_uris")}.')
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" is not supported with '
                    f'{a_namer("t2i_adapter_uris")}.')

            if num_control_images != len(self.t2i_adapter_uris):
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_control_images} '
                    f'control guidance image sources, and you have specified {len(self.t2i_adapter_uris)} '
                    f'{a_namer("t2i_adapter_uris")} URIs. The amount of guidance image sources and the '
                    f'amount of T2I Adapter models must be equal.'
                )

        elif self.control_lora_uris:
            if control_image_paths is None:
                raise RenderLoopConfigError(
                    f'You must specify one control image in your {a_namer("image_seeds")} '
                    f'specification "{uri}" when using {a_namer("control_lora_uris")}.'
                )
            if num_control_images != 1:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_control_images} '
                    f'control images. {a_namer("control_lora_uris")} uses one control image, shared by '
                    f'every Control LoRA.')
            if not parsed.is_single_spec and parsed.control_images is None:
                images_str = ', '.join(parsed.images)
                raise RenderLoopConfigError(
                    f'You must specify a control image with the control argument '
                    f'IE: "my-seed.png;control=my-control.png" in your '
                    f'{a_namer("image_seeds")} "{uri}" when using {a_namer("control_lora_uris")}. '
                    f'If you want to use the control image alone, use {a_namer("image_seeds")} "{images_str}".')

        elif self.controlnet_uris:
            qwen_inpaint_image = (
                _pipelinewrapper.model_type_is_qwen_image(self.model_type)
                and parsed.images and parsed.mask_images and parsed.control_images is None)
            minimax_inpaint = (
                _pipelinewrapper.model_type_is_minimax_h3(self.model_type)
                and parsed.images and parsed.mask_images and not parsed.control_images)
            if qwen_inpaint_image or minimax_inpaint:
                if len(self.controlnet_uris) != 1:
                    if minimax_inpaint:
                        raise RenderLoopConfigError(
                            'minimax-h3-video inpaint uses one --control-nets model. '
                            'Add control= when you also pass a control video.')
                    raise RenderLoopConfigError(
                        'Qwen-Image ControlNet inpaint uses the seed image as the control image. '
                        f'Pass one {a_namer("controlnet_uris")} model, or add control= for each model.')
            elif not parsed.is_single_spec and parsed.control_images is None:
                images_str = ', '.join(parsed.images)
                raise RenderLoopConfigError(
                    f'You must specify a control image with the control argument '
                    f'IE: "my-seed.png;control=my-control.png" in your '
                    f'{a_namer("image_seeds")} "{uri}" when using {a_namer("controlnet_uris")} '
                    f'in order to use inpainting. If you want to use the control image alone '
                    f'without a mask, use {a_namer("image_seeds")} "{images_str}".')

            if control_image_paths is None and not qwen_inpaint_image and not minimax_inpaint:
                raise RenderLoopConfigError(
                    f'You must specify controlnet guidance images in your {a_namer("image_seeds")} '
                    f'specification "{uri}" (for example: "img2img;mask=my-mask.png;control=control1.png, control2.png") '
                    f'when using {a_namer("controlnet_uris")}'
                )

            if not qwen_inpaint_image and not minimax_inpaint and num_control_images != len(self.controlnet_uris):
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_control_images} '
                    f'control guidance image sources, and you have specified {len(self.controlnet_uris)} '
                    f'{a_namer("controlnet_uris")} URIs. The amount of guidance image sources and the '
                    f'amount of ControlNet models must be equal.'
                )

        if self.control_image_processors:
            control_processor_chain_count = \
                (sum(1 for p in self.control_image_processors if p == IMAGE_PROCESSOR_SEP) + 1)

            if control_processor_chain_count > num_control_images:
                raise RenderLoopConfigError(
                    f'Your {a_namer("image_seeds")} specification "{uri}" defines {num_control_images} '
                    f'control guidance image sources, and you have specified {control_processor_chain_count} '
                    f'{a_namer("control_image_processors")} actions / action chains. The amount of processors '
                    f'must not exceed the amount of control guidance images.'
                )

    def _check_control_guidance_compatibility(self,
                                              parsed: _mediainput.ImageSeedParseResult,
                                              uri: str,
                                              a_namer: typing.Callable[[str], str]):
        """Check control guidance compatibility."""
        is_control_guidance_spec = (
            self.controlnet_uris or self.control_lora_uris or self.t2i_adapter_uris
        ) and parsed.is_single_spec
        has_additional_control = parsed.control_images and not parsed.is_single_spec

        if has_additional_control and not self.controlnet_uris and not self.control_lora_uris \
                and not self.t2i_adapter_uris \
                and not _pipelinewrapper.model_type_is_video_family(self.model_type):
            raise RenderLoopConfigError(
                f'Cannot use the "control" argument in an image seed without '
                f'specifying {a_namer("controlnet_uris")}, {a_namer("control_lora_uris")}, '
                f'or {a_namer("t2i_adapter_uris")}.'
            )

        if is_control_guidance_spec and parsed.ltx_condition_strength is not None:
            raise RenderLoopConfigError(
                f'Cannot use image seed strength with a control guidance image '
                f'specification "{uri}". Strength applies to img2img and inpaint, '
                f'and to LTX conditions.')

        if is_control_guidance_spec and self.image_seed_strengths:
            raise RenderLoopConfigError(
                f'Cannot use {a_namer("image_seed_strengths")} with a control guidance image '
                f'specification "{uri}". IE: when {a_namer("controlnet_uris")} is specified and '
                f'your {a_namer("image_seeds")} specification has a single source or comma '
                f'separated list of sources.')

        if is_control_guidance_spec and self.upscaler_noise_levels:
            raise RenderLoopConfigError(
                f'Cannot use {a_namer("upscaler_noise_levels")} with a control guidance image '
                f'specification "{uri}". IE: when {a_namer("controlnet_uris")} is specified and '
                f'your {a_namer("image_seeds")} specification has a single source or comma '
                f'separated list of sources.')

    def _check_floyd_compatibility(self,
                                   parsed: _mediainput.ImageSeedParseResult,
                                   uri: str,
                                   a_namer: typing.Callable[[str], str],
                                   mask_part: str):
        """Check compatibility with Deep Floyd IF models."""
        if _pipelinewrapper.model_type_is_ifs_img2img(self.model_type) or \
                (parsed.mask_images and _pipelinewrapper.model_type_is_floyd_ifs_family(self.model_type)):

            if not parsed.floyd_image:
                raise RenderLoopConfigError(
                    f'You must specify a floyd image with the floyd argument '
                    f'IE: "my-seed.png;{mask_part}floyd=previous-stage-image.png" '
                    f'in your {a_namer("image_seeds")} "{uri}" to disambiguate this '
                    f'usage of Deep Floyd IF super-resolution.')

    def _normalized_schedulers(self) -> typing.Tuple[
        typing.List[typing.Optional[_types.Uri]], typing.List[typing.Optional[_types.Uri]]]:
        """
        Return normalized lists of schedulers and second model schedulers.
        
        Returns:
            A tuple containing two lists: (schedulers, second_model_schedulers)
        """
        schedulers = self.scheduler_uri
        second_model_schedulers = self.second_model_scheduler_uri

        if isinstance(schedulers, (_types.Uri, type(None))):
            schedulers = [schedulers]
        if isinstance(second_model_schedulers, (_types.Uri, type(None))):
            second_model_schedulers = [second_model_schedulers]
        return schedulers, second_model_schedulers

    def check(self, attribute_namer: typing.Optional[typing.Callable[[str], str]] = None):
        """
        Check the configuration for type and logical usage errors.

        This may modify the configuration (for example normalizing blank
        ``pipeline_prompt_enhance`` text). It does not fill omitted guidance,
        step counts, or optimization parameters; call :meth:`fill_defaults` after
        a successful check to materialize feature-parameter lists (not guidance
        or inference steps).

        :param attribute_namer: Callable for naming attributes mentioned in exception messages
        """
        try:
            self._check(attribute_namer)
        except (_pipelinewrapper.InvalidModelUriError,
                _pipelinewrapper.UnsupportedPipelineConfigError,
                _mediainput.ImageSeedParseError) as e:
            raise RenderLoopConfigError(e) from e

    def calculate_generation_steps(self) -> int:
        """
        Calculate the number of generation steps that this configuration results in.

        This factors in diffusion parameter combinations as well as scheduler combinations.

        :return: int
        """
        optional_factors = [
            self.second_model_prompts,
            self.second_model_second_prompts,
            self.second_prompts,
            self.third_prompts,
            self.image_guidance_scales,
            self.flux_true_cfg_scales,
            self.image_seeds,
            self.image_seed_strengths,
            self.sdxl_t2i_adapter_factors,
            self.clip_skips,
            self.sdxl_refiner_clip_skips,
            self.upscaler_noise_levels,
            self.guidance_rescales,
            self.freeu_params,
            self.sdxl_refiner_freeu_params,
            self.sdxl_high_noise_fractions,
            self.sdxl_aesthetic_scores,
            self.sdxl_original_sizes,
            self.sdxl_target_sizes,
            self.sdxl_crops_coords_top_left,
            self.sdxl_negative_aesthetic_scores,
            self.sdxl_negative_original_sizes,
            self.sdxl_negative_target_sizes,
            self.sdxl_negative_crops_coords_top_left,
            self.sdxl_refiner_aesthetic_scores,
            self.sdxl_refiner_original_sizes,
            self.sdxl_refiner_target_sizes,
            self.sdxl_refiner_crops_coords_top_left,
            self.sdxl_refiner_negative_aesthetic_scores,
            self.sdxl_refiner_negative_original_sizes,
            self.sdxl_refiner_negative_target_sizes,
            self.sdxl_refiner_negative_crops_coords_top_left,
            self.pag_scales,
            self.pag_adaptive_scales,
            self.pag_applied_layers,
            self.sdxl_refiner_pag_scales,
            self.sdxl_refiner_pag_adaptive_scales,
            self.sdxl_refiner_pag_applied_layers,
            self.inpaint_crop_paddings,
            self.inpaint_crop_feathers,
            self.second_model_inference_steps,
            self.second_model_guidance_scales,
            self.sdxl_refiner_guidance_rescales,
            self.adetailer_mask_shapes,
            self.adetailer_detector_paddings,
            self.adetailer_mask_paddings,
            self.adetailer_mask_blurs,
            self.adetailer_mask_dilations,
            self.adetailer_sizes,
            self.dype_methods,
            self.dype_base_resolutions,
            self.dype_mscales,
            self.dype_axis_scalings,
            self.tea_cache_rel_l1_thresholds,
            self.spectrum_weights,
            self.spectrum_orders,
            self.spectrum_lambdas,
            self.spectrum_warmup_steps,
            self.spectrum_window_sizes,
            self.spectrum_flex_windows,
            self.regione_warmup_steps,
            self.regione_post_steps,
            self.regione_refresh_steps,
            self.regione_thresholds,
            self.regione_cache_thresholds,
            self.ras_error_reset_steps,
            self.ras_high_ratios,
            self.ras_sample_ratios,
            self.ras_starvation_scales,
            self.ras_metrics,
            self.ras_start_steps,
            self.ras_end_steps,
            self.ras_skip_num_steps,
            self.ras_skip_num_step_lengths,
            self.deep_cache_intervals,
            self.deep_cache_branch_ids,
            self.sdxl_refiner_deep_cache_intervals,
            self.sdxl_refiner_deep_cache_branch_ids,
            self.sigmas,
            self.sdxl_refiner_sigmas,
            self.video_lengths,
            self.video_fps,
            self.timesteps,
            self.ltx_audio_guidance_scales,
            self.ltx_audio_guidance_rescales,
            self.ltx_stg_scales,
            self.ltx_audio_stg_scales,
            self.ltx_modality_scales,
            self.ltx_audio_modality_scales,
            self.ltx_stg_blocks,
            self.ltx_stage_sigmas,
            self.ltx_noise_scales,
            self.ltx_stage_guidance_scales,
            self.ltx_stage_audio_guidance_scales,
            self.ltx_decode_timesteps,
            self.ltx_decode_noise_scales,
            self.ltx_image_crfs,
            self.wan_low_noise_guidance_scales,
            self.wan_boundary_ratios,
            self.wan_conditioning_scales,
            self.wan_segment_frame_lengths,
            self.wan_prev_segment_frames,
            self.wan_motion_encode_batch_sizes,
            self.sada_max_downsamples,
            self.sada_sxs,
            self.sada_sys,
            self.sada_acc_ranges,
            self.sada_lagrange_terms,
            self.sada_lagrange_ints,
            self.sada_lagrange_steps,
            self.sada_max_fixes,
            self.sada_max_intervals
        ]

        schedulers, second_model_schedulers = self._normalized_schedulers()

        product = 1
        for lst in optional_factors:
            product *= max(0 if lst is None else len(lst), 1)

        bounds = self._duration_bound_pairs()
        return (product *
                (len(bounds) if bounds else 1) *
                len(self.prompts) *
                (len(self.seeds) if not self.seeds_to_images else 1) *
                (len(self.pipeline_prompt_enhance_seeds) if self.pipeline_prompt_enhance_seeds else 1) *
                (len(self.guidance_scales) if self.guidance_scales else 1) *
                (len(self.inference_steps) if self.inference_steps else 1) *
                len(schedulers) *
                len(second_model_schedulers))

    def copy(self) -> 'RenderLoopConfig':
        """
        Create a deep copy of this :py:class:`RenderLoopConfig` instance.
        
        :return: :py:class:`RenderLoopConfig` instance that is a deep copy of this instance.
        """
        new_config = RenderLoopConfig()

        def copy_value(value):
            # Prompt.copy is a static method, so a list of prompts cannot use
            # ``value.copy()``. Copy those objects instead of aliasing them.
            if isinstance(value, _prompt.Prompt):
                return _prompt.Prompt.copy(value)
            if isinstance(value, list):
                return [copy_value(item) for item in value]
            if isinstance(value, tuple):
                return tuple(copy_value(item) for item in value)
            if isinstance(value, dict):
                return {key: copy_value(item) for key, item in value.items()}
            if isinstance(value, set):
                return {copy_value(item) for item in value}
            if hasattr(value, 'copy') and callable(getattr(value, 'copy')):
                try:
                    return value.copy()
                except TypeError:
                    return value
            return value

        for attr_name, attr_value in self.__dict__.items():
            new_config.__dict__[attr_name] = copy_value(attr_value)

        if self.parsed_image_seeds is not None:
            new_config.parsed_image_seeds = copy.deepcopy(self.parsed_image_seeds)

        return new_config

    def fill_defaults(self, *, pipeline=None) -> 'RenderLoopConfig':
        """
        Fill omitted list fields using :mod:`dgenerate.pipelinewrapper.featuredefaults`.

        Enabled feature parameters (SADA, PAG, RegionE, video FPS, and similar)
        are set to the values shown in generation-step text. ``guidance_scales``
        and ``inference_steps`` stay omitted (**auto** in step text) except
        RegionE step normalization; numeric guidance and step counts are resolved
        when the step runs (image:
        :meth:`~dgenerate.pipelinewrapper.wrapper.PipelineWrapper._get_pipeline_defaults`;
        video: :mod:`dgenerate.pipelinewrapper.videopipelines`).

        Does not replace values the user already supplied. Call after
        :meth:`check` when ``parsed_image_seeds`` should inform img2img
        strength defaults. Returns ``self``.
        """
        import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults

        _featuredefaults.fill_render_loop_config_defaults(self, pipeline=pipeline)
        return self

    def apply_prompt_upscalers(self):
        """
        Apply requested prompt upscaling operations to all prompts in the configuration.

        This potentially modifies the configuration in place, specifically the prompt arguments.

        :raises dgenerate.promptupscalers.PromptUpscalerNotFoundError:
        :raises dgenerate.promptupscalers.PromptUpscalerArgumentError:
        :raises dgenerate.promptupscalers.PromptUpscalerProcessingError:
        """

        def upscale_prompts(prompts, default_upscaler_uri):
            return _promptupscalers.upscale_prompts(
                prompts=prompts,
                default_upscaler_uri=default_upscaler_uri,
                device=self.device,
                local_files_only=self.offline_mode,
                auth_token=self.auth_token
            )

        with _hfhub.auth_token_context(self.auth_token):
            self.prompts = upscale_prompts(self.prompts, self.prompt_upscaler_uri)

            if self.second_prompts:
                self.second_prompts = upscale_prompts(
                    self.second_prompts, _types.default(
                        self.second_prompt_upscaler_uri, self.prompt_upscaler_uri))

            if self.third_prompts:
                self.third_prompts = upscale_prompts(
                    self.third_prompts, _types.default(
                        self.third_prompt_upscaler_uri, self.prompt_upscaler_uri))

            if self.second_model_prompts:
                self.second_model_prompts = upscale_prompts(
                    self.second_model_prompts, _types.default(
                        self.second_model_prompt_upscaler_uri, self.prompt_upscaler_uri))

            if self.second_model_second_prompts:
                self.second_model_second_prompts = upscale_prompts(
                    self.second_model_second_prompts, _types.default(
                        self.second_model_second_prompt_upscaler_uri, self.prompt_upscaler_uri))

    def iterate_diffusion_args(self, **overrides) -> collections.abc.Iterator[_pipelinewrapper.GenerationArguments]:
        """
        Iterate over :py:class:`dgenerate.pipelinewrapper.GenerationArguments` argument objects using
        every combination of argument values provided for that object by this configuration.

        :param overrides: use key word arguments to override specific attributes of this object with a new list value.
        :return: an iterator over :py:class:`dgenerate.pipelinewrapper.GenerationArguments`
        """

        def ov(n: str, v: typing.Any) -> typing.Optional[typing.List[typing.Any]]:
            if not hasattr(_pipelinewrapper.GenerationArguments, n):
                # fat-fingered an argument name too many times :)
                raise AssertionError(
                    f'dgenerate.pipelinewrapper.GenerationArguments lacks property: {n}')

            if not (
                    _pipelinewrapper.model_type_is_sdxl_family(self.model_type) or
                    _pipelinewrapper.model_type_is_kolors(self.model_type)):
                if n.startswith('sdxl_'):
                    return None
            else:
                if n.startswith('sdxl_refiner_') and not self.sdxl_refiner_uri:
                    return None

            if not _pipelinewrapper.model_type_is_sd3_family(self.model_type):
                if n.startswith('sd3_'):
                    return None

            if not _pipelinewrapper.model_type_is_flux_family(self.model_type):
                if n.startswith('flux_'):
                    return None

            if not _pipelinewrapper.model_type_is_flux2_family(self.model_type):
                if n.startswith('flux2_'):
                    return None

            if not _pipelinewrapper.model_type_is_z_image_family(self.model_type):
                if n.startswith('z_image_'):
                    return None

            if not _pipelinewrapper.model_type_is_qwen_image_family(self.model_type):
                if n.startswith('qwen_'):
                    return None

            if not _pipelinewrapper.model_type_is_qwen_image_layered(self.model_type):
                if n.startswith('qwen_layered_'):
                    return None

            if not _pipelinewrapper.model_type_is_ltx_family(self.model_type):
                if n.startswith('ltx_'):
                    return None

            if not _pipelinewrapper.model_type_is_wan_family(self.model_type):
                if n.startswith('wan_'):
                    return None

            if not self.adetailer_detector_uris:
                if n.startswith('adetailer_'):
                    return None

            if n in overrides:
                return overrides[n]
            return v

        schedulers = [self.scheduler_uri] if \
            isinstance(self.scheduler_uri, (str, type(None))) else \
            self.scheduler_uri

        second_model_schedulers = [self.second_model_scheduler_uri] if \
            isinstance(self.second_model_scheduler_uri, (str, type(None))) else \
            self.second_model_scheduler_uri

        for arg in _iterate_diffusion_args(
                prompt=ov('prompt', self.prompts),
                prompt_weighter_uri=ov('prompt_weighter_uri', [self.prompt_weighter_uri]),
                vae_tiling=ov('vae_tiling', [self.vae_tiling]),
                vae_slicing=ov('vae_slicing', [self.vae_slicing]),
                scheduler_uri=ov('scheduler_uri', schedulers),
                second_model_scheduler_uri=
                ov('second_model_scheduler_uri', second_model_schedulers),
                second_model_prompt_weighter_uri=
                ov('second_model_prompt_weighter_uri', [self.second_model_prompt_weighter_uri]),
                second_prompt=ov('second_prompt', self.second_prompts),
                third_prompt=ov('third_prompt', self.third_prompts),
                second_model_prompt=ov('second_model_prompt', self.second_model_prompts),
                second_model_second_prompt=ov('second_model_second_prompt', self.second_model_second_prompts),
                max_sequence_length=ov('max_sequence_length', [self.max_sequence_length]),
                flux2_caption_upsample_temperature=ov(
                    'flux2_caption_upsample_temperature',
                    [self.flux2_caption_upsample_temperature]),
                flux2_text_encoder_out_layers=ov(
                    'flux2_text_encoder_out_layers',
                    [self.flux2_text_encoder_out_layers]),
                z_image_cfg_normalization=ov(
                    'z_image_cfg_normalization',
                    [self.z_image_cfg_normalization]),
                z_image_cfg_truncation=ov(
                    'z_image_cfg_truncation',
                    [self.z_image_cfg_truncation]),
                qwen_guidance_scale=ov(
                    'qwen_guidance_scale',
                    [self.qwen_guidance_scale]),
                flux_true_cfg_scale=ov(
                    'flux_true_cfg_scale',
                    self.flux_true_cfg_scales),
                qwen21_resolution=ov(
                    'qwen21_resolution', [self.qwen21_resolution]),
                qwen21_use_kv_cache=ov(
                    'qwen21_use_kv_cache', [self.qwen21_use_kv_cache]),
                qwen_layered_layers=ov(
                    'qwen_layered_layers',
                    [self.qwen_layered_layers]),
                qwen_layered_resolution=ov(
                    'qwen_layered_resolution',
                    [self.qwen_layered_resolution]),
                qwen_layered_cfg_normalize=ov(
                    'qwen_layered_cfg_normalize',
                    [self.qwen_layered_cfg_normalize]),
                qwen_layered_use_en_prompt=ov(
                    'qwen_layered_use_en_prompt',
                    [self.qwen_layered_use_en_prompt]),
                seed=ov('seed', self.seeds),
                clip_skip=ov('clip_skip', self.clip_skips),
                sdxl_refiner_clip_skip=ov('sdxl_refiner_clip_skip', self.sdxl_refiner_clip_skips),
                sdxl_t2i_adapter_factor=ov('sdxl_t2i_adapter_factor', self.sdxl_t2i_adapter_factors),
                image_seed_strength=ov('image_seed_strength', self.image_seed_strengths),
                guidance_scale=ov('guidance_scale', self.guidance_scales),
                freeu_params=ov('freeu_params', self.freeu_params),
                hi_diffusion=ov('hi_diffusion', [self.hi_diffusion]),
                hi_diffusion_no_win_attn=ov(
                    'hi_diffusion_no_win_attn', [self.hi_diffusion_no_win_attn]),
                hi_diffusion_no_raunet=ov(
                    'hi_diffusion_no_raunet', [self.hi_diffusion_no_raunet]),
                sada=ov('sada', [self.sada]),
                sada_max_downsample=ov('sada_max_downsample', self.sada_max_downsamples),
                sada_sx=ov('sada_sx', self.sada_sxs),
                sada_sy=ov('sada_sy', self.sada_sys),
                sada_acc_range=ov('sada_acc_range', self.sada_acc_ranges),
                sada_lagrange_term=ov('sada_lagrange_term', self.sada_lagrange_terms),
                sada_lagrange_int=ov('sada_lagrange_int', self.sada_lagrange_ints),
                sada_lagrange_step=ov('sada_lagrange_step', self.sada_lagrange_steps),
                sada_max_fix=ov('sada_max_fix', self.sada_max_fixes),
                sada_max_interval=ov('sada_max_interval', self.sada_max_intervals),
                tea_cache=ov('tea_cache', [self.tea_cache]),
                cache_dit=ov('cache_dit', [self.cache_dit]),
                dype=ov('dype', [self.dype]),
                dype_method=ov('dype_method', self.dype_methods),
                dype_base_resolution=ov('dype_base_resolution', self.dype_base_resolutions),
                dype_mscale=ov('dype_mscale', self.dype_mscales),
                dype_axis_scaling=ov('dype_axis_scaling', self.dype_axis_scalings),
                tea_cache_rel_l1_threshold=ov('tea_cache_rel_l1_threshold', self.tea_cache_rel_l1_thresholds),
                spectrum=ov('spectrum', [self.spectrum]),
                spectrum_weight=ov('spectrum_weight', self.spectrum_weights),
                spectrum_order=ov('spectrum_order', self.spectrum_orders),
                spectrum_lambda=ov('spectrum_lambda', self.spectrum_lambdas),
                spectrum_warmup_steps=ov('spectrum_warmup_steps', self.spectrum_warmup_steps),
                spectrum_window_size=ov('spectrum_window_size', self.spectrum_window_sizes),
                spectrum_flex_window=ov('spectrum_flex_window', self.spectrum_flex_windows),
                regione=ov('regione', [self.regione]),
                regione_warmup_step=ov('regione_warmup_step', self.regione_warmup_steps),
                regione_post_step=ov('regione_post_step', self.regione_post_steps),
                regione_refresh_step=ov('regione_refresh_step', self.regione_refresh_steps),
                regione_threshold=ov('regione_threshold', self.regione_thresholds),
                regione_cache_threshold=ov('regione_cache_threshold', self.regione_cache_thresholds),
                regione_erosion_dilation=ov(
                    'regione_erosion_dilation', [self.regione_erosion_dilation]),
                ras=ov('ras', [self.ras]),
                ras_index_fusion=ov('ras_index_fusion', [self.ras_index_fusion]),
                ras_sample_ratio=ov('ras_sample_ratio', self.ras_sample_ratios),
                ras_high_ratio=ov('ras_high_ratio', self.ras_high_ratios),
                ras_starvation_scale=ov('ras_starvation_scale', self.ras_starvation_scales),
                ras_error_reset_steps=ov('ras_error_reset_steps', self.ras_error_reset_steps),
                ras_metric=ov('ras_metric', self.ras_metrics),
                ras_start_step=ov('ras_start_step', self.ras_start_steps),
                ras_end_step=ov('ras_end_step', self.ras_end_steps),
                ras_skip_num_step=ov('ras_skip_num_step', self.ras_skip_num_steps),
                ras_skip_num_step_length=ov('ras_skip_num_step_length', self.ras_skip_num_step_lengths),
                deep_cache=ov('deep_cache', [self.deep_cache]),
                deep_cache_interval=ov('deep_cache_interval', self.deep_cache_intervals),
                deep_cache_branch_id=ov('deep_cache_branch_id', self.deep_cache_branch_ids),
                sdxl_refiner_deep_cache=ov('sdxl_refiner_deep_cache', [self.sdxl_refiner_deep_cache]),
                sdxl_refiner_deep_cache_interval=ov('sdxl_refiner_deep_cache_interval',
                                                    self.sdxl_refiner_deep_cache_intervals),
                sdxl_refiner_deep_cache_branch_id=ov('sdxl_refiner_deep_cache_branch_id',
                                                     self.sdxl_refiner_deep_cache_branch_ids),
                pag_scale=ov('pag_scale', self.pag_scales),
                pag_adaptive_scale=ov('pag_adaptive_scale', self.pag_adaptive_scales),
                pag_applied_layers=ov('pag_applied_layers', self.pag_applied_layers),
                image_guidance_scale=ov('image_guidance_scale', self.image_guidance_scales),
                guidance_rescale=ov('guidance_rescale', self.guidance_rescales),
                sigmas=ov('sigmas', self.sigmas),
                inference_steps=ov('inference_steps', self.inference_steps),
                video_length=ov('video_length', self.video_lengths),
                video_fps=ov('video_fps', self.video_fps),
                timesteps=ov('timesteps', self.timesteps),
                ltx_audio_guidance_scale=ov('ltx_audio_guidance_scale', self.ltx_audio_guidance_scales),
                ltx_audio_guidance_rescale=ov('ltx_audio_guidance_rescale', self.ltx_audio_guidance_rescales),
                ltx_stg_scale=ov('ltx_stg_scale', self.ltx_stg_scales),
                ltx_audio_stg_scale=ov('ltx_audio_stg_scale', self.ltx_audio_stg_scales),
                ltx_modality_scale=ov('ltx_modality_scale', self.ltx_modality_scales),
                ltx_audio_modality_scale=ov('ltx_audio_modality_scale', self.ltx_audio_modality_scales),
                ltx_stg_blocks=ov('ltx_stg_blocks', self.ltx_stg_blocks),
                ltx_use_cross_timestep=ov('ltx_use_cross_timestep', [self.ltx_use_cross_timestep]),
                ltx_latent_upscale=ov('ltx_latent_upscale', [self.ltx_latent_upscale]),
                ltx_latent_upscale_mode=ov('ltx_latent_upscale_mode', [self.ltx_latent_upscale_mode]),
                ltx_temporal_upscale_rounds=ov(
                    'ltx_temporal_upscale_rounds', [self.ltx_temporal_upscale_rounds]),
                ltx_stage_sigmas=ov('ltx_stage_sigmas', self.ltx_stage_sigmas),
                ltx_noise_scale=ov('ltx_noise_scale', self.ltx_noise_scales),
                ltx_stage_guidance_scale=ov('ltx_stage_guidance_scale', self.ltx_stage_guidance_scales),
                ltx_stage_audio_guidance_scale=ov(
                    'ltx_stage_audio_guidance_scale', self.ltx_stage_audio_guidance_scales),
                ltx_stage_lora_uris=ov('ltx_stage_lora_uris', [self.ltx_stage_lora_uris]),
                ltx_video_decoder=ov('ltx_video_decoder', [self.ltx_video_decoder]),
                ltx_diffusion_decoder=ov('ltx_diffusion_decoder', [self.ltx_diffusion_decoder]),
                ltx_diffusion_decode_tile=ov('ltx_diffusion_decode_tile', [self.ltx_diffusion_decode_tile]),
                ltx_decode_timestep=ov('ltx_decode_timestep', self.ltx_decode_timesteps),
                ltx_decode_noise_scale=ov('ltx_decode_noise_scale', self.ltx_decode_noise_scales),
                ltx_image_crf=ov('ltx_image_crf', self.ltx_image_crfs),
                prompt_upsampler=ov('prompt_upsampler', [self.prompt_upsampler]),
                pipeline_prompt_enhance=ov(
                    'pipeline_prompt_enhance', [self.pipeline_prompt_enhance]),
                pipeline_prompt_enhance_seed=ov(
                    'pipeline_prompt_enhance_seed', self.pipeline_prompt_enhance_seeds),
                pipeline_prompt_enhance_temperature=ov(
                    'pipeline_prompt_enhance_temperature',
                    [self.pipeline_prompt_enhance_temperature]),
                pipeline_prompt_enhance_top_p=ov(
                    'pipeline_prompt_enhance_top_p', [self.pipeline_prompt_enhance_top_p]),
                pipeline_prompt_enhance_top_k=ov(
                    'pipeline_prompt_enhance_top_k', [self.pipeline_prompt_enhance_top_k]),
                pipeline_prompt_enhance_presence_penalty=ov(
                    'pipeline_prompt_enhance_presence_penalty',
                    [self.pipeline_prompt_enhance_presence_penalty]),
                pipeline_prompt_enhance_max_new_tokens=ov(
                    'pipeline_prompt_enhance_max_new_tokens',
                    [self.pipeline_prompt_enhance_max_new_tokens]),
                pipeline_prompt_enhance_min_new_tokens=ov(
                    'pipeline_prompt_enhance_min_new_tokens',
                    [self.pipeline_prompt_enhance_min_new_tokens]),
                pipeline_prompt_enhance_gpu_headroom=ov(
                    'pipeline_prompt_enhance_gpu_headroom',
                    [self.pipeline_prompt_enhance_gpu_headroom]),
                wan_low_noise_guidance_scale=ov(
                    'wan_low_noise_guidance_scale', self.wan_low_noise_guidance_scales),
                wan_boundary_ratio=ov('wan_boundary_ratio', self.wan_boundary_ratios),
                wan_expand_timesteps=ov('wan_expand_timesteps', [self.wan_expand_timesteps]),
                wan_conditioning_scale=ov(
                    'wan_conditioning_scale', self.wan_conditioning_scales),
                wan_animate_mode=ov('wan_animate_mode', [self.wan_animate_mode]),
                wan_segment_frame_length=ov(
                    'wan_segment_frame_length', self.wan_segment_frame_lengths),
                wan_prev_segment_frames=ov(
                    'wan_prev_segment_frames', self.wan_prev_segment_frames),
                wan_motion_encode_batch_size=ov(
                    'wan_motion_encode_batch_size', self.wan_motion_encode_batch_sizes),
                wan_animate_preprocess=ov(
                    'wan_animate_preprocess', [self.wan_animate_preprocess]),
                wan_animate_preprocess_output=ov(
                    'wan_animate_preprocess_output', [self.wan_animate_preprocess_output]),
                wan_animate_preprocess_output_dir=ov(
                    'wan_animate_preprocess_output_dir',
                    [self.output_path] if self.wan_animate_preprocess_output else None),
                sdxl_high_noise_fraction=ov('sdxl_high_noise_fraction', self.sdxl_high_noise_fractions),
                second_model_inference_steps=ov('second_model_inference_steps', self.second_model_inference_steps),
                second_model_guidance_scale=ov('second_model_guidance_scale', self.second_model_guidance_scales),
                sdxl_refiner_sigmas=ov('sdxl_refiner_sigmas', self.sdxl_refiner_sigmas),
                sdxl_refiner_freeu_params=ov('sdxl_refiner_freeu_params', self.sdxl_refiner_freeu_params),
                sdxl_refiner_pag_scale=ov('sdxl_refiner_pag_scale', self.sdxl_refiner_pag_scales),
                sdxl_refiner_pag_adaptive_scale=ov('sdxl_refiner_pag_adaptive_scale',
                                                   self.sdxl_refiner_pag_adaptive_scales),
                sdxl_refiner_pag_applied_layers=ov(
                    'sdxl_refiner_pag_applied_layers', self.sdxl_refiner_pag_applied_layers),
                sdxl_refiner_guidance_rescale=ov('sdxl_refiner_guidance_rescale',
                                                 self.sdxl_refiner_guidance_rescales),
                upscaler_noise_level=ov('upscaler_noise_level', self.upscaler_noise_levels),
                sdxl_aesthetic_score=ov('sdxl_aesthetic_score', self.sdxl_aesthetic_scores),
                sdxl_original_size=ov('sdxl_original_size', self.sdxl_original_sizes),
                sdxl_target_size=ov('sdxl_target_size', self.sdxl_target_sizes),
                sdxl_crops_coords_top_left=ov('sdxl_crops_coords_top_left', self.sdxl_crops_coords_top_left),
                sdxl_negative_aesthetic_score=ov('sdxl_negative_aesthetic_score',
                                                 self.sdxl_negative_aesthetic_scores),
                sdxl_negative_original_size=ov('sdxl_negative_original_size', self.sdxl_negative_original_sizes),
                sdxl_negative_target_size=ov('sdxl_negative_target_size', self.sdxl_negative_target_sizes),
                sdxl_negative_crops_coords_top_left=ov('sdxl_negative_crops_coords_top_left',
                                                       self.sdxl_negative_crops_coords_top_left),
                sdxl_refiner_aesthetic_score=ov('sdxl_refiner_aesthetic_score', self.sdxl_refiner_aesthetic_scores),
                sdxl_refiner_original_size=ov('sdxl_refiner_original_size', self.sdxl_refiner_original_sizes),
                sdxl_refiner_target_size=ov('sdxl_refiner_target_size', self.sdxl_refiner_target_sizes),
                sdxl_refiner_crops_coords_top_left=ov('sdxl_refiner_crops_coords_top_left',
                                                      self.sdxl_refiner_crops_coords_top_left),
                sdxl_refiner_negative_aesthetic_score=ov('sdxl_refiner_negative_aesthetic_score',
                                                         self.sdxl_refiner_negative_aesthetic_scores),
                sdxl_refiner_negative_original_size=ov('sdxl_refiner_negative_original_size',
                                                       self.sdxl_refiner_negative_original_sizes),
                sdxl_refiner_negative_target_size=ov('sdxl_refiner_negative_target_size',
                                                     self.sdxl_refiner_negative_target_sizes),
                sdxl_refiner_negative_crops_coords_top_left=ov('sdxl_refiner_negative_crops_coords_top_left',
                                                               self.sdxl_refiner_negative_crops_coords_top_left),
                adetailer_class_filter=ov('adetailer_class_filter', [self.adetailer_class_filter]),
                adetailer_index_filter=ov('adetailer_index_filter', [self.adetailer_index_filter]),
                adetailer_mask_shape=ov('adetailer_mask_shape', self.adetailer_mask_shapes),
                adetailer_detector_padding=ov('adetailer_detector_padding', self.adetailer_detector_paddings),
                adetailer_mask_padding=ov('adetailer_mask_padding', self.adetailer_mask_paddings),
                adetailer_mask_blur=ov('adetailer_mask_blur', self.adetailer_mask_blurs),
                adetailer_mask_dilation=ov('adetailer_mask_dilation', self.adetailer_mask_dilations),
                adetailer_size=ov('adetailer_size', self.adetailer_sizes),
                adetailer_model_masks=ov('adetailer_model_masks', [self.adetailer_model_masks]),
                output_latents=ov('output_latents', [self.is_output_latents()]),
                denoising_start=ov('denoising_start', [self.denoising_start]),
                denoising_end=ov('denoising_end', [self.denoising_end]),
                latents=ov('latents', [self.latents]),
                latents_processors=ov('latents_processors', [self.latents_processors]),
                latents_post_processors=ov('latents_post_processors', [self.latents_post_processors]),
                img2img_latents_processors=ov(
                    'img2img_latents_processors',
                    [self.img2img_latents_processors]
                ),
                inpaint_crop=ov('inpaint_crop', [self.inpaint_crop]),
                inpaint_crop_padding=ov('inpaint_crop_padding', self.inpaint_crop_paddings),
                inpaint_crop_masked=ov('inpaint_crop_masked', [self.inpaint_crop_masked]),
                inpaint_crop_feather=ov('inpaint_crop_feather', self.inpaint_crop_feathers)
        ):
            if self.output_size is not None:
                arg.width = self.output_size[0]
                arg.height = self.output_size[1]
                arg.aspect_correct = not self.no_aspect

            arg.prompt.set_embedded_args_on(
                on_object=arg,
                forbidden_checker=_pipelinewrapper.GenerationArguments.prompt_embedded_arg_checker)

            self._stamp_implied_diffusion_args(arg)

            bounds = self._duration_bound_pairs()
            if not bounds:
                yield arg
                continue
            for low, high in bounds:
                clone = _pipelinewrapper.GenerationArguments()
                clone.set_from(arg)
                clone.ltx_video_min_seconds = low
                clone.ltx_video_max_seconds = high
                yield clone

    def _duration_bound_pairs(self):
        if not self.ltx_video_min_seconds and not self.ltx_video_max_seconds:
            return None
        lows = list(self.ltx_video_min_seconds or [1.0])
        highs = list(self.ltx_video_max_seconds or [20.0])
        return list(zip(lows, highs))

    def _stamp_implied_diffusion_args(self, arg):
        """Give one generation step the defaults a bare parent switch used to carry.

        ``--pag`` and ``--sdxl-refiner-pag`` have no field on
        :py:class:`~dgenerate.pipelinewrapper.GenerationArguments`. The pipeline
        wrapper enables PAG from a scale or a layer set, so a bare switch has
        to arrive as the default scales.
        """
        if (self.is_pag_enabled()
                and arg.pag_scale is None
                and arg.pag_adaptive_scale is None
                and not arg.pag_applied_layers):
            arg.pag_scale = _pipelinewrapper.constants.DEFAULT_PAG_SCALE
            arg.pag_adaptive_scale = _pipelinewrapper.constants.DEFAULT_PAG_ADAPTIVE_SCALE
        if (self.is_sdxl_refiner_pag_enabled()
                and arg.sdxl_refiner_pag_scale is None
                and arg.sdxl_refiner_pag_adaptive_scale is None
                and not arg.sdxl_refiner_pag_applied_layers):
            arg.sdxl_refiner_pag_scale = (
                _pipelinewrapper.constants.DEFAULT_SDXL_REFINER_PAG_SCALE)
            arg.sdxl_refiner_pag_adaptive_scale = (
                _pipelinewrapper.constants.DEFAULT_SDXL_REFINER_PAG_ADAPTIVE_SCALE)

    def is_pipeline_prompt_enhance_enabled(self) -> bool:
        """
        Prompt enhancement will run for this configuration.

        True when ``pipeline_prompt_enhance`` is set, or when enhance seeds
        or any enhance generation option is set.
        """
        return _promptenhance.pipeline_prompt_enhance_requested(self)

    def is_cache_dit_enabled(self) -> bool:
        """
        Cache-DiT will run for this configuration.

        True when ``cache_dit`` is set or ``cache_dit_config`` is set.
        """
        return bool(self.cache_dit or self.cache_dit_config is not None)

    def is_dype_enabled(self) -> bool:
        """
        DyPE will run for this configuration.

        True when ``dype`` is set or any DyPE sub-option is set.
        """
        return bool(self.dype or any((
            self.dype_methods, self.dype_base_resolutions,
            self.dype_mscales, self.dype_axis_scalings)))

    def is_tea_cache_enabled(self) -> bool:
        """
        TeaCache will run for this configuration.

        True when ``tea_cache`` is set or any TeaCache parameter is set.
        """
        return bool(self.tea_cache or any(self._non_null_attr_that_start_with('tea_cache_')))

    def is_spectrum_enabled(self) -> bool:
        """
        Spectrum will run for this configuration.

        True when ``spectrum`` is set or any Spectrum parameter is set.
        """
        return bool(self.spectrum or any(self._non_null_attr_that_start_with('spectrum_')))

    def is_regione_enabled(self) -> bool:
        """
        RegionE will run for this configuration.

        True when ``regione`` is set or any RegionE parameter is set.
        """
        return bool(self.regione or any(self._non_null_attr_that_start_with('regione_')))

    def is_ras_enabled(self) -> bool:
        """
        RAS will run for this configuration.

        True when ``ras`` is set or any RAS parameter is set.
        """
        return bool(self.ras or any(self._non_null_attr_that_start_with('ras_')))

    def is_deep_cache_enabled(self) -> bool:
        """
        DeepCache will run for the primary model.

        True when ``deep_cache`` is set or any primary DeepCache parameter is set.
        """
        return bool(self.deep_cache or any(self._non_null_attr_that_start_with('deep_cache_')))

    def is_sdxl_refiner_deep_cache_enabled(self) -> bool:
        """
        DeepCache will run for the SDXL refiner.

        True when ``sdxl_refiner_deep_cache`` is set or any refiner DeepCache
        parameter is set.
        """
        return bool(
            self.sdxl_refiner_deep_cache or any(
                self._non_null_attr_that_start_with('sdxl_refiner_deep_cache_')))

    def is_sada_enabled(self) -> bool:
        """
        SADA will run for this configuration.

        True when ``sada`` is set or any SADA parameter is set.
        """
        return bool(self.sada or any(self._non_null_attr_that_start_with('sada_')))

    def is_pag_enabled(self) -> bool:
        """
        Perturbed attention guidance will run for the primary model.

        True when ``pag`` is set or a scale, adaptive scale, or layer set is set.
        """
        return bool(
            self.pag or self.pag_scales or self.pag_adaptive_scales or self.pag_applied_layers)

    def is_sdxl_refiner_pag_enabled(self) -> bool:
        """
        Perturbed attention guidance will run for the SDXL refiner.

        True when ``sdxl_refiner_pag`` is set or a refiner scale, adaptive scale,
        or layer set is set.
        """
        return bool(
            self.sdxl_refiner_pag or self.sdxl_refiner_pag_scales
            or self.sdxl_refiner_pag_adaptive_scales
            or self.sdxl_refiner_pag_applied_layers)

    def is_inpaint_crop_enabled(self) -> bool:
        """
        Inpaint cropping will run for this configuration.

        True when ``inpaint_crop`` is set or padding, feathering, or masked
        pasting is set.
        """
        return bool(
            self.inpaint_crop or self.inpaint_crop_paddings
            or self.inpaint_crop_feathers or self.inpaint_crop_masked)

    def _non_null_attr_that_start_with(self, s: typing.Union[str, typing.List[str]]) -> typing.Iterator[str]:
        """
        Return an iterator of attribute names that start with the given prefix(es) and have non-None values.
        
        Args:
            s: A string prefix or list of string prefixes
            
        Returns:
            Iterator of attribute names that match the prefix(es) and have non-None values
        """
        if not isinstance(s, list):
            s = [s]
        return (a for a in dir(self) if any(a.startswith(k) for k in s) and getattr(self, a) is not None)

    def _non_null_attr_that_end_with(self, s: str) -> typing.Iterator[str]:
        """
        Return an iterator of attribute names that end with the given suffix and have non-None values.
        
        Args:
            s: A string suffix
            
        Returns:
            Iterator of attribute names that match the suffix and have non-None values
        """
        return (a for a in dir(self) if a.endswith(s) and getattr(self, a) is not None)

    def _non_null_second_model_arguments(self, prefix: typing.Optional[str] = None) -> typing.Iterator[str]:
        """
        Return an iterator of attribute names related to second models that have non-None values.
        
        Args:
            prefix: An optional prefix to further filter attributes
            
        Returns:
            Iterator of attribute names related to second models that have non-None values
        """

        def check(a: str) -> bool:
            if prefix and a.startswith(prefix):
                return True
            if a.startswith('second_model'):
                # short circuit and include
                # second model prompt arguments
                return True
            if a.startswith('second') and not \
                    (a.endswith('prompts') or a.endswith('prompt_upscaler_uri')):
                # reject primary model 'second_prompts' and `second_prompt_upscaler_uri`
                # and include everything else
                return True
            return False

        return (a for a in dir(self) if check(a) and getattr(self, a) is not None)

    def is_output_latents(self) -> bool:
        """
        Check if the current image_format results in outputting latents.
        
        :return: ``True`` if the image output format indicates to output latents.
        """
        return self.image_format in _mediaoutput.get_supported_tensor_formats()
