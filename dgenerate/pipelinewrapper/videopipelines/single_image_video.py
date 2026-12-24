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

"""
Hunyuan Video 1.5, Motif-Video, and Kandinsky 5 and 6 video.

These families share one call path: text-to-video, or image-to-video from a
single still image.
"""

from __future__ import annotations

import contextlib
import inspect

import numpy

import dgenerate.messages as _messages
import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.pipelines as _pipelines
import dgenerate.pipelinewrapper.sampling as _sampling
import dgenerate.types as _types
import dgenerate.pipelinewrapper.schedulers as _schedulers
import dgenerate.pipelinewrapper.videopipelines.media as _media
import dgenerate.pipelinewrapper.videopipelines.wan as _wan
import dgenerate.pipelinewrapper.videopipelines as _vp
import dgenerate.pipelinewrapper.videopipelines.hyvideo_lora as _hyvideo_lora
import dgenerate.pipelinewrapper.videopipelines.schedules as _schedules

_hyvideo_lora.install_hunyuan_video15_lora_loader()

HUNYUAN_VIDEO_15_SCHEDULER_NAMES = frozenset(_schedulers.compatible_scheduler_names('hyvideo-15'))
MOTIF_VIDEO_SCHEDULER_NAMES = frozenset(_schedulers.compatible_scheduler_names('motif-video'))
KANDINSKY5_VIDEO_SCHEDULER_NAMES = frozenset(_schedulers.compatible_scheduler_names('kandinsky5-video'))

# family: (text-to-video pipeline, image-to-video pipeline, transformer) Diffusers class names
_FAMILY_CLASSES = {
    'hyvideo-15': (
        'HunyuanVideo15Pipeline', 'HunyuanVideo15ImageToVideoPipeline',
        'HunyuanVideo15Transformer3DModel'),
    'motif-video': (
        'MotifVideoPipeline', 'MotifVideoImage2VideoPipeline',
        'MotifVideoTransformer3DModel'),
    'kandinsky5-video': (
        'Kandinsky5T2VPipeline', 'Kandinsky5I2VPipeline',
        'Kandinsky5Transformer3DModel'),
    'kandinsky6-video': (
        'Kandinsky6TI2VAPipeline', 'Kandinsky6TI2VAPipeline',
        'Kandinsky6Transformer3DModel'),
}

SINGLE_IMAGE_VIDEO_FAMILIES = frozenset(_FAMILY_CLASSES)
"""Video families served by this module."""

SINGLE_IMAGE_VIDEO_MODEL_TYPES = frozenset({
    _enums.ModelType.HUNYUAN_VIDEO_15,
    _enums.ModelType.MOTIF_VIDEO,
    _enums.ModelType.KANDINSKY5_VIDEO,
    _enums.ModelType.KANDINSKY6_VIDEO})
"""``--model-type`` values served by this module."""


def _park_modules_for_rewrite(pipe):
    """Move every module except the text encoder off the GPU for one rewrite.

    Offload hooks already keep their weights on CPU until a forward, so those
    modules are left alone. 8-bit bitsandbytes weights cannot move.
    """
    import torch

    import dgenerate.pipelinewrapper.util as _putil

    parked = []
    warned = False
    for name, module in _pipelines.get_pipeline_modules(pipe).items():
        if name.startswith('text_encoder') or name.startswith('tokenizer'):
            continue
        if module is None or not hasattr(module, 'parameters') or not hasattr(module, 'to'):
            continue
        if getattr(module, '_DGENERATE_ORIGINAL_TO_DISABLED', None) is not None or getattr(
                module, '_hf_hook', None) is not None:
            continue
        if _putil.is_loaded_in_8bit_bnb(module):
            if not warned:
                _messages.log(
                    f'{name}: 8-bit bitsandbytes weights stay on the GPU. '
                    'They cannot be moved for the rewrite.')
                warned = True
            continue
        try:
            current = next(module.parameters()).device
        except StopIteration:
            continue
        if current.type == 'cpu':
            continue
        module.to('cpu')
        parked.append((module, current))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return parked


def _restore_parked_modules(parked):
    import torch

    for module, device in parked:
        module.to(device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _family_classes(family):
    classes = _FAMILY_CLASSES.get(family)
    if classes is None:
        raise _pipelines.UnsupportedPipelineConfigError(f'Unknown video family {family!r}.')
    return classes


def _single_image_video_pipeline_class(family, mode):
    import diffusers
    text_to_video, image_to_video, _ = _family_classes(family)
    return getattr(diffusers, image_to_video if mode == 'image-to-video' else text_to_video)


def _single_image_video_transformer_class(family):
    import diffusers
    return getattr(diffusers, _family_classes(family)[2])


def _classify_single_image_video_seed(model_type, parsed):
    if parsed is not None and parsed.mask_images and _enums.model_type_is_kandinsky6_video(model_type):
        raise _pipelines.UnsupportedPipelineConfigError(
            'kandinsky6-video does not accept inpaint masks. '
            'One still image is the first frame.')
    if parsed is None:
        return 'text-to-video'
    # Checked before the image count, because these slots can stand alone.
    if parsed.end_image or parsed.reference_images or parsed.control_images:
        raise _pipelines.UnsupportedPipelineConfigError(
            f'{_enums.get_model_type_string(model_type)} accepts only a single image condition. '
            f'It does not read last-frame=, reference=, or control=.')
    if not parsed.images:
        return 'text-to-video'
    if parsed.multi_image_mode or len(parsed.images) != 1:
        raise _pipelines.UnsupportedPipelineConfigError(
            f'{_enums.get_model_type_string(model_type)} accepts one still condition image.')
    return 'image-to-video'


def _resolve_single_image_video_load(model_type, index):
    model_type = _enums.get_model_type_enum(model_type)
    family, prefix = {
        _enums.ModelType.HUNYUAN_VIDEO_15: ('hyvideo-15', 'HunyuanVideo15'),
        _enums.ModelType.MOTIF_VIDEO: ('motif-video', 'MotifVideo'),
        _enums.ModelType.KANDINSKY5_VIDEO: ('kandinsky5-video', 'Kandinsky5'),
        _enums.ModelType.KANDINSKY6_VIDEO: ('kandinsky6-video', 'Kandinsky6'),
    }[model_type]
    name = str((index or {}).get('_class_name') or '')
    if name.startswith('Kandinsky6SR'):
        raise _pipelines.UnsupportedPipelineConfigError(
            'Kandinsky 6 super-resolution is a separate pipeline. '
            'Load kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers or a Pro checkpoint '
            'with --model-type kandinsky6-video.')
    if name.startswith('Kandinsky6') and not _enums.model_type_is_kandinsky6_video(model_type):
        raise _pipelines.UnsupportedPipelineConfigError(
            f'This repository uses {name}. Use --model-type kandinsky6-video.')
    if name.startswith(prefix):
        image_to_video_markers = ('I2V', 'ImageToVideo', 'Image2Video')
        mode = ('image-to-video'
                if any(marker in name for marker in image_to_video_markers)
                else 'text-to-video')
        return family, _single_image_video_pipeline_class(family, mode), False
    raise _pipelines.UnsupportedPipelineConfigError(
        f'This repository is not a {prefix} pipeline '
        f'(model_index.json _class_name is {name!r}).')


def _motif_default_timesteps(pipe, steps: int, call_kwargs: dict, call_parameters: dict):
    """Read Motif's normal timestep schedule without leaving scheduler state changed."""
    scheduler = pipe.scheduler
    set_timesteps = scheduler.set_timesteps
    set_parameters = inspect.signature(set_timesteps).parameters
    if 'timesteps' not in set_parameters:
        raise _pipelines.UnsupportedPipelineConfigError(
            'The loaded Motif scheduler does not accept custom timesteps.')

    def call_default(name, fallback):
        parameter = call_parameters.get(name)
        if parameter is None or parameter.default is inspect.Parameter.empty:
            return fallback
        return parameter.default

    height = int(call_kwargs.get('height', call_default('height', 736)))
    width = int(call_kwargs.get('width', call_default('width', 1280)))
    num_frames = int(call_kwargs.get('num_frames', call_default('num_frames', 121)))
    vae_spatial = int(getattr(pipe, 'vae_scale_factor_spatial', 8) or 8)
    vae_temporal = int(getattr(pipe, 'vae_scale_factor_temporal', 4) or 4)
    transformer = getattr(pipe, 'transformer', None)
    transformer_config = getattr(transformer, 'config', None)
    spatial_patch = int(getattr(
        pipe, 'transformer_spatial_patch_size',
        getattr(transformer_config, 'patch_size', 2)) or 2)
    temporal_patch = int(getattr(pipe, 'transformer_temporal_patch_size', 1) or 1)
    latent_height = height // vae_spatial
    latent_width = width // vae_spatial
    latent_frames = (num_frames - 1) // vae_temporal + 1
    sequence_length = (
        (latent_frames // temporal_patch) *
        (latent_height // spatial_patch) *
        (latent_width // spatial_patch))

    config = scheduler.config
    calculate_shift = getattr(pipe.__class__.__call__, '__globals__', {}).get('calculate_shift')
    if callable(calculate_shift):
        mu = calculate_shift(
            sequence_length,
            config.get('base_image_seq_len', 256),
            config.get('max_image_seq_len', 4096),
            config.get('base_shift', 0.5),
            config.get('max_shift', 1.15))
    else:
        base_seq_len = config.get('base_image_seq_len', 256)
        max_seq_len = config.get('max_image_seq_len', 4096)
        base_shift = config.get('base_shift', 0.5)
        max_shift = config.get('max_shift', 1.15)
        mu = base_shift + (sequence_length - base_seq_len) * (
            (max_shift - base_shift) / (max_seq_len - base_seq_len))

    kwargs = {}
    if 'device' in set_parameters:
        kwargs['device'] = 'cpu'
    if 'mu' in set_parameters:
        kwargs['mu'] = mu
    is_multistep = scheduler.__class__.__name__ in {
        'DPMSolverMultistepScheduler', 'UniPCMultistepScheduler', 'FlowUniPCMultistepScheduler'}
    if not is_multistep and 'sigmas' in set_parameters:
        kwargs['sigmas'] = numpy.linspace(1.0, 1.0 / steps, steps)

    try:
        with _schedules._preserved_scheduler_state(scheduler):
            set_timesteps(steps, **kwargs)
            return _schedules._integer_timesteps(getattr(scheduler, 'timesteps', None))
    except Exception as e:
        raise _pipelines.UnsupportedPipelineConfigError(
            'Could not read Motif-Video scheduler timesteps for a --timesteps expression.') from e


@contextlib.contextmanager
def _vae_encode_in_vae_dtype(vae):
    """Run ``vae.encode`` in the VAE's dtype and return latents in the caller's.

    Motif-Video uses the Wan VAE, which dgenerate keeps in float32. Its
    image-to-video pipeline casts the conditioning frame to the transformer
    dtype (usually bfloat16) and encodes it directly, which a float32 VAE
    rejects. The Wan pipelines cast to ``vae.dtype`` for the encode and back
    to the transformer dtype afterward; this does the same for Motif.
    """
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from diffusers.models.modeling_outputs import AutoencoderKLOutput

    shadowed = vae.__dict__.get('encode')
    original = vae.encode

    def encode(x, *args, **kwargs):
        output = original(x.to(vae.dtype), *args, **kwargs)
        dist = output.latent_dist if isinstance(output, AutoencoderKLOutput) else output[0]
        dist = DiagonalGaussianDistribution(
            dist.parameters.to(x.dtype), deterministic=dist.deterministic)
        if isinstance(output, AutoencoderKLOutput):
            return AutoencoderKLOutput(latent_dist=dist)
        return (dist,) + tuple(output[1:])

    vae.encode = encode
    try:
        yield
    finally:
        if shadowed is None:
            del vae.encode
        else:
            vae.encode = shadowed


def _skip_nabla_sparse_attention(pipe) -> None:
    """Run a Nabla checkpoint with dense scaled-dot-product attention.

    Pro and 10-second Lite Kandinsky video set ``attention_type`` to ``nabla``
    and build a flex block mask. The flex kernel available here still stores
    the full score matrix. At 768x512 and 5 seconds that matrix is about
    270 GiB. Dense SDPA keeps the scores in the kernel. Other checkpoints are
    not Nabla and are left alone.
    """
    if not hasattr(pipe, 'get_sparse_params') or getattr(pipe, '_dgenerate_nabla_skipped', False):
        return
    transformer = getattr(pipe, 'transformer', None)
    config = getattr(transformer, 'config', None)
    attention_type = config.get('attention_type', None) if hasattr(config, 'get') else None
    if attention_type != 'nabla':
        return

    def get_sparse_params(*args, **kwargs):
        return None

    pipe.get_sparse_params = get_sparse_params
    pipe._dgenerate_nabla_skipped = True
    _messages.warning(
        'Kandinsky 5 Nabla attention needs a score matrix of hundreds of GiB, '
        'so attention is running dense.')


def _enhance_loaded_video_prompt(wrapper, pipe, user_args, references=None) -> None:
    """Rewrite the prompt with the loaded pipeline text encoder.

    The still-image call path does this in ``PipelineWrapper``. Video
    generation returns before that point, so Kandinsky 5 video does it here,
    after the pipeline exists and before the prompt is read for the call.
    """
    if not user_args.pipeline_prompt_enhance:
        return
    import dgenerate.pipelinewrapper.promptenhance as _promptenhance

    previous = wrapper._pipeline
    wrapper._pipeline = pipe
    try:
        if references:
            _promptenhance.enhance_diffusion_arguments(
                wrapper, user_args, references=references)
        else:
            _promptenhance.enhance_diffusion_arguments(wrapper, user_args)
    finally:
        wrapper._pipeline = previous


def _reject_unread_media(wrapper, user_args):
    """Raise for conditioning media these pipelines would silently ignore."""
    for description, attributes in (
            ('a video clip as the opening media', ('video_frames',)),
            ('last-frame=', ('end_images', 'end_video_frames')),
            ('control=', ('reference_video_frames',)),
            ('reference=', ('vace_reference_images',)),
            ('mask=', ('mask_video_frames',))):
        if any(getattr(user_args, name, None) for name in attributes):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'{_enums.get_model_type_string(wrapper.model_type)} accepts one still image, '
                f'which is the first frame. It does not read {description}.')


def _call_single_image_video(wrapper, user_args):
    _reject_unread_media(wrapper, user_args)
    mode ='image-to-video' if user_args.images else 'text-to-video'
    pipe, held = _vp._video_pipeline(wrapper, mode, user_args.scheduler_uri)
    family = held.family
    call_parameters = inspect.signature(pipe.__call__).parameters
    width, height = _vp._size(user_args)
    default_fps = 15.0 if family == 'hyvideo-15' else 24.0
    fps = float(user_args.video_fps or default_fps)
    if width is not None:
        width, height = _media._force_output_size_alignment(width, height, 16, family)
    if mode == 'image-to-video':
        source = user_args.images[0]
        width, height = _media.conditioning_canvas(
            source.size, width, height, user_args.aspect_correct, 16)
        user_args.images[0] = _media.resize_media([source], (width, height))[0]
    if family == 'kandinsky5-video':
        _enhance_loaded_video_prompt(wrapper, pipe, user_args)
    if family == 'kandinsky6-video':
        distilled = type(getattr(pipe, 'scheduler', None)).__name__ == 'PiflowScheduler'
        if user_args.inference_steps is None:
            user_args.inference_steps = 10 if distilled else 50
        if user_args.guidance_scale is None:
            user_args.guidance_scale = 1.0 if distilled else 5.0
    positive, negative = _vp._prompt_text(user_args)
    kwargs = {
        'prompt': positive,
        'generator': _vp._generator(wrapper, user_args),
        'output_type': 'np' if family == 'hyvideo-15' else 'pil',
    }
    if negative:
        kwargs['negative_prompt'] = negative
    if mode == 'image-to-video':
        kwargs['image'] = user_args.images[0]
    if width is not None and {'width', 'height'} <= call_parameters.keys():
        kwargs.update(width=width, height=height)
    if user_args.video_length is not None:
        temporal = int(getattr(pipe, 'vae_scale_factor_temporal', 4) or 4)
        kwargs['num_frames'] = _wan.wan_num_frames(user_args.video_length, fps, temporal)

    guidance_default = 6.0 if family == 'hyvideo-15' else 5.0
    guidance = _sampling.resolved_guidance_scale(
        pipe, user_args, fallback=guidance_default)
    if family in ('kandinsky5-video', 'kandinsky6-video'):
        kwargs['guidance_scale'] = guidance
    else:
        guider = getattr(pipe, 'guider', None)
        if guider is None or not hasattr(guider, 'new'):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'{family} pipeline does not expose a configurable guider.')
        pipe.guider = guider.new(guidance_scale=guidance)

    steps = _sampling.resolved_inference_steps(pipe, user_args, fallback=50)
    kwargs['num_inference_steps'] = steps
    custom_timesteps = None
    if user_args.timesteps is not None:
        if not _schedulers.scheduler_accepts_custom_timesteps(pipe.scheduler):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'The loaded {family} scheduler, {type(pipe.scheduler).__name__}, '
                f'does not support custom timesteps.')
        if isinstance(user_args.timesteps, str):
            if family == 'motif-video':
                base_timesteps = _motif_default_timesteps(pipe, steps, kwargs, call_parameters)
            else:
                base_timesteps = _schedules._default_video_timesteps(pipe, family, steps)
            custom_timesteps = _schedules._eval_video_timesteps_expression(
                user_args.timesteps, base_timesteps)
        else:
            custom_timesteps = [int(value) for value in user_args.timesteps]
        _schedules._check_timesteps(custom_timesteps, pipe.scheduler, family)
        kwargs['num_inference_steps'] = len(custom_timesteps)
        user_args.inference_steps = len(custom_timesteps)
    if family == 'kandinsky6-video' and user_args.pipeline_prompt_enhance:
        if 'expand_prompts' in call_parameters:
            kwargs['expand_prompts'] = True
    if user_args.max_sequence_length is not None:
        if 'max_sequence_length' not in call_parameters:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'--max-sequence-length is not supported by {family}.')
        kwargs['max_sequence_length'] = int(user_args.max_sequence_length)
    custom_sigmas = None
    if user_args.sigmas is not None:
        if not _schedulers.scheduler_accepts_custom_sigmas(type(pipe.scheduler)):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'The loaded {family} scheduler, {type(pipe.scheduler).__name__}, '
                f'does not support custom sigmas.')
        custom_sigmas = type(wrapper)._sigmas_eval(
            family, pipe, kwargs['num_inference_steps'], user_args.sigmas)
        steps = _schedules._sigma_step_count(pipe.scheduler, custom_sigmas)
        if 'sigmas' in call_parameters:
            kwargs['sigmas'] = custom_sigmas
            custom_sigmas = None
        kwargs['num_inference_steps'] = steps
        user_args.inference_steps = steps

    _vp._set_video_vae_slicing(pipe, bool(user_args.vae_slicing))
    if family == 'kandinsky5-video':
        _skip_nabla_sparse_attention(pipe)
    with contextlib.ExitStack() as stack:
        if custom_timesteps is not None:
            stack.enter_context(_schedules._forced_scheduler_timesteps(pipe.scheduler, custom_timesteps))
        if custom_sigmas is not None:
            stack.enter_context(_schedules._forced_scheduler_sigmas(pipe.scheduler, custom_sigmas))
        if family == 'motif-video' and mode == 'image-to-video':
            stack.enter_context(_vae_encode_in_vae_dtype(pipe.vae))
        if family == 'kandinsky6-video':
            import dgenerate.pipelinewrapper.promptenhance as _promptenhance
            stack.enter_context(_promptenhance.kandinsky6_expansion_instruction(
                user_args.pipeline_prompt_enhance))
            stack.enter_context(_promptenhance.rewrite_sampling(
                getattr(pipe, 'text_encoder', None), user_args, wrapper.device))
            if kwargs.get('expand_prompts'):
                parked = _park_modules_for_rewrite(pipe)
                try:
                    kwargs['prompt'] = pipe.expand_prompts(
                        kwargs['prompt'],
                        pipe.tokenizer,
                        pipe.text_encoder,
                        wrapper.device,
                        image=kwargs.get('image'),
                        max_sequence_length=int(kwargs.get('max_sequence_length') or 1024),
                        generator=kwargs.get('generator'))
                    _promptenhance.log_enhanced_prompt(kwargs['prompt'])
                finally:
                    _restore_parked_modules(parked)
                kwargs['expand_prompts'] = False
        output = _vp._invoke(wrapper, pipe, kwargs, user_args=user_args)
    frames = _media.frames_from_output(getattr(output, 'frames', output))
    audio = _media.audio_to_numpy(getattr(output, 'audio', None))
    sample_rate = getattr(pipe, 'audio_sample_rate', None) if audio is not None else None
    return frames, audio, int(sample_rate) if sample_rate else None, fps
