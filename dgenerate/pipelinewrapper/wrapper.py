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
import contextlib
import decimal
import functools
import importlib.util
import inspect
import math
import typing

import DeepCache as _deepcache
import PIL.Image
import diffusers
import numpy
import torch

import dgenerate.eval as _eval
import dgenerate.extras.asdff.base as _asdff_base
import dgenerate.extras.hidiffusion as _hidiffusion
import dgenerate.extras.sada.patch as _sada
import dgenerate.extras.regione as _regione
import dgenerate.extras.spectrum as _spectrum
import dgenerate.extras.teacache.teacache_flux as _teacache_flux
import dgenerate.hfhub as _hfhub
import dgenerate.image as _image
import dgenerate.imageprocessors as _imageprocessors
import dgenerate.latentsprocessors as _latentsprocessors
import dgenerate.mediainput as _mediainput
import dgenerate.messages as _messages
import dgenerate.pipelinewrapper.constants as _constants
import dgenerate.pipelinewrapper.sampling as _sampling
import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.help as _help
import dgenerate.pipelinewrapper.pipelines as _pipelines
import dgenerate.pipelinewrapper.schedulers as _schedulers
import dgenerate.pipelinewrapper.uris as _uris
import dgenerate.pipelinewrapper.util as _util
import dgenerate.prompt as _prompt
import dgenerate.promptweighters as _promptweighters
import dgenerate.textprocessing as _textprocessing
import dgenerate.torchutil as _torchutil
import dgenerate.types as _types
import dgenerate.extras.ras as _ras
import dgenerate.pipelinewrapper.arguments as _arguments
import dgenerate.pipelinewrapper.denoise_range as _denoise_range_mod


def _diffusion_option_enabled(args, name: str) -> bool:
    """True when a diffusion option or one of its ``name_`` parameters is set."""
    if getattr(args, name, False):
        return True
    prefix = name + '_'
    for prop, value in args.__dict__.items():
        if prop.startswith(prefix) and (value is not None or (isinstance(value, bool) and value)):
            return True
    return False


def _get_cache_dit_ray_pipeline_call_proxy(pipeline):
    # Cache-DiT's Ray pipeline owns its executable model copies in worker actors.
    # Hiding ``to`` makes the existing call_pipeline helper leave the host copy put.
    proxy = getattr(pipeline, '_dgenerate_cache_dit_ray_call_proxy', None)
    if proxy is not None:
        return proxy

    original_class = getattr(
        pipeline, '_cache_dit_ray_pipeline_original_class', type(pipeline))

    class _CacheDitRayPipelineCallProxy:
        def __init__(self, target):
            self._cache_dit_target = target

        @property
        def __class__(self):
            return original_class

        def __getattr__(self, name):
            if name == 'to':
                raise AttributeError(name)
            return getattr(self._cache_dit_target, name)

        def __call__(self, *args, **kwargs):
            return self._cache_dit_target(*args, **kwargs)

    proxy_call = functools.wraps(original_class.__call__)(
        _CacheDitRayPipelineCallProxy.__call__)
    proxy_type = type(
        f'Dgenerate{original_class.__name__}CacheDitRayProxy',
        (_CacheDitRayPipelineCallProxy,),
        {'__call__': proxy_call})
    proxy = proxy_type(pipeline)
    pipeline._dgenerate_cache_dit_ray_call_proxy = proxy
    return proxy


class _InpaintCropInfo:
    """
    Contains state information for inpaint crop processing.
    
    This object stores all necessary information to apply inpaint crop pasting
    after the diffusion process completes.
    """

    def __init__(self,
                 original_images: list[PIL.Image.Image],
                 original_masks: list[PIL.Image.Image] | None,
                 crop_bounds: tuple[int, int, int, int],
                 use_masked: bool = False,
                 feather: int | None = None):
        """
        Initialize inpaint crop information.
        
        :param original_images: List of original uncropped images to paste onto
        :param original_masks: List of original uncropped masks (for masked pasting)
        :param crop_bounds: Crop bounds as (left, top, right, bottom)
        :param use_masked: Whether to use masked pasting
        :param feather: Optional feather value for feathered pasting
        """
        self.original_images = original_images
        self.original_masks = original_masks
        self.crop_bounds = crop_bounds
        self.use_masked = use_masked
        self.feather = feather

    def __repr__(self) -> str:
        return (f"_InpaintCropInfo(original_images={len(self.original_images)}, "
                f"crop_bounds={self.crop_bounds}, use_masked={self.use_masked}, "
                f"feather={self.feather})")


class GenerationArgumentsHelpException(Exception):
    """
    Thrown when a :py:class:`.GenerationArguments` attribute that supports
    passing a help request value (such as :py:attr:`.GenerationArguments.scheduler_uri`)
    is passed its help value.

    This exception returns the help string to the caller.
    """
    pass


class GenerationResult:
    """
    Images, latents, or a video from one :py:class:`.PipelineWrapper` call.

    A video result keeps the frames in :py:attr:`images`, with :py:attr:`fps`,
    :py:attr:`audio`, and :py:attr:`audio_sample_rate`. :py:meth:`write` muxes
    that clip to a path or a binary stream.
    """
    images: _types.MutableImages | None
    latents: _types.MutableTensors | None
    audio: numpy.ndarray | None
    """Optional soundtrack, float32, shape ``(channels, samples)``."""

    audio_sample_rate: int | None
    """Sample rate of :py:attr:`audio` in Hz."""

    fps: float | None
    """Frame rate of a generated video clip."""

    @property
    def image_count(self) -> int:
        """
        The number of images produced.

        :return: int
        """
        if self.images is None:
            return 0

        return len(self.images)

    @property
    def latents_count(self) -> int:
        """
        The number of latents produced.

        :return: int
        """
        if self.latents is None:
            return 0

        return len(self.latents)

    @property
    def output_count(self) -> int:
        """
        The number of outputs produced (images or latents).

        :return: int
        """
        return max(self.image_count, self.latents_count)

    @property
    def image(self) -> PIL.Image.Image | None:
        """
        The first image in the batch of requested batch size.

        :return: :py:class:`PIL.Image.Image`
        """
        return self.images[0] if self.images else None

    @property
    def latent(self) -> torch.Tensor | None:
        """
        The first latent in the batch of requested batch size.

        :return: :py:class:`torch.Tensor`
        """
        return self.latents[0] if self.latents else None

    @property
    def has_images(self) -> bool:
        """
        Whether this result contains images.

        :return: bool
        """
        return self.images is not None and len(self.images) > 0

    @property
    def has_latents(self) -> bool:
        """
        Whether this result contains latents.

        :return: bool
        """
        return self.latents is not None and len(self.latents) > 0

    def image_grid(self, cols_rows: _types.Size):
        """
        Render an image grid from the images in this result.

        :raise ValueError: if no images are present on this object.
            This is impossible if this object was produced by :py:class:`.PipelineWrapper`.
        :raise ValueError: if this result contains latents instead of images.
            Image grids can only be created from decoded images, not raw latent tensors.

        :param cols_rows: columns and rows (WxH) desired as a tuple
        :return: :py:class:`PIL.Image.Image`
        """
        if not self.images:
            if self.has_latents:
                raise ValueError(
                    'Cannot create image grid from latent tensors. '
                    'Image grids can only be created from decoded images, not raw latent tensors. '
                    'Use output_latents=False to get decoded images instead.'
                )
            else:
                raise ValueError('No images present.')

        if len(self.images) == 1:
            return self.images[0]

        cols, rows = cols_rows

        w, h = self.images[0].size
        grid = PIL.Image.new('RGB', size=(cols * w, rows * h))
        for i, img in enumerate(self.images):
            grid.paste(img, box=(i % cols * w, i // cols * h))
        return grid

    def write(self, file, animation_format: str | None = None) -> None:
        """Mux this clip to a path or a binary stream.

        A path's extension selects the container. A stream is mp4 unless
        ``animation_format`` is set. Audio is muxed into mp4. A seekable stream
        is rewound when the mux finishes. A non-seekable stream receives a
        fragmented mp4. A ``.frames`` path writes one PNG per frame.

        :param file: Filesystem path or binary file object.
        :param animation_format: Container extension without a period.
        :raise ValueError: this result has no frames or no frame rate.
        """
        if not self.images:
            raise ValueError(
                'Cannot mux a result that has no frames. '
                'A latent result has no decoded images.')
        if not self.fps:
            raise ValueError('Cannot mux a result that has no frame rate.')
        import dgenerate.mediaoutput as _mediaoutput
        _mediaoutput.write_animation(
            file,
            self.images,
            self.fps,
            animation_format=animation_format,
            audio=self.audio,
            audio_sample_rate=self.audio_sample_rate)

    def __init__(self,
                 images: _types.Images | None = None,
                 latents: _types.MutableTensors | None = None,
                 audio: numpy.ndarray | None = None,
                 audio_sample_rate: int | None = None,
                 fps: float | None = None):
        if images is None and latents is None:
            raise ValueError("GenerationResult must have either images or latents, both cannot be None")
        if images is not None and latents is not None:
            raise ValueError("GenerationResult cannot have both images and latents, only one is allowed")

        self.images = images
        self.latents = latents
        self.audio = audio
        self.audio_sample_rate = audio_sample_rate
        self.fps = fps
        self.dgenerate_opts = list()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        if self.images is not None:
            for i in self.images:
                if i is not None:
                    i.close()
            self.images = None
        # Latents don't need explicit cleanup like PIL images


@contextlib.contextmanager
def _deep_cache_context(pipeline,
                        cache_interval: int = 5,
                        cache_branch_id: int = 1,
                        skip_mode: str = 'uniform',
                        enabled: bool = False):
    if enabled:
        _messages.debug_log(
            f'Enabling DeepCache on pipeline: {pipeline.__class__.__name__}')
        helper = _deepcache.DeepCacheSDHelper(pipe=pipeline)
        helper.set_params(
            cache_interval=cache_interval,
            cache_branch_id=cache_branch_id,
            skip_mode=skip_mode
        )
        helper.enable()

        try:
            yield
        finally:
            _messages.debug_log(
                f'Disabling DeepCache on pipeline: {pipeline.__class__.__name__}')
            helper.disable()
    else:
        yield


@contextlib.contextmanager
def _hi_diffusion(
        pipeline,
        generator,
        enabled: bool,
        no_raunet: bool | None = None,
        no_window_attn: bool | None = None
):
    if enabled:
        sd15cn = pipeline.__class__.__name__.startswith('StableDiffusionControlNet')

        if no_raunet is None:
            no_raunet = sd15cn
        if no_window_attn is None:
            no_window_attn = sd15cn

        _messages.debug_log(
            f'Enabling HiDiffusion on pipeline: {pipeline.__class__.__name__} '
            f'(no_raunet={no_raunet}, no_window_attn={no_window_attn})')
        _hidiffusion.apply_hidiffusion(
            pipeline,
            generator=generator,
            apply_raunet=not no_raunet,
            apply_window_attn=not no_window_attn
        )
    try:
        yield
    finally:
        if enabled:
            _messages.debug_log(
                f'Disabling HiDiffusion on pipeline: {pipeline.__class__.__name__}')
            _hidiffusion.remove_hidiffusion(pipeline)


@contextlib.contextmanager
def _sada_context(
        pipeline,
        width: int,
        height: int,
        enabled: bool,
        max_downsample: int = 1,
        sx: int = 2,
        sy: int = 2,
        acc_range: tuple = (10, 47),
        lagrange_term: int = 0,
        lagrange_int: int | None = None,
        lagrange_step: int | None = None,
        max_fix: int = 5 * 1024,
        max_interval: int = 4,

):
    """
    Context manager for SADA (Stability-guided Adaptive Diffusion Acceleration).
    """
    try:
        if enabled:
            # Calculate latent size for transformer models (SD3, Flux)
            latent_size = None
            if hasattr(pipeline, 'transformer'):
                # For Flux and other transformer models, calculate latent size based on width/height
                # Based on sada-icml examples: latent_size = (height // 16, width // 16)
                latent_size = (height // 16, width // 16)

            def debug_message(args = locals()):
                args.pop('pipeline')
                return f'Enabling SADA on pipeline: {pipeline.__class__.__name__}, Args: {args}'

            _messages.debug_log(debug_message)

            _sada.apply_patch(
                pipeline,
                max_downsample=max_downsample,
                sx=sx,
                sy=sy,
                latent_size=latent_size,
                acc_range=acc_range,
                lagrange_term=lagrange_term,
                lagrange_int=lagrange_int,
                lagrange_step=lagrange_step,
                max_fix=max_fix,
                max_interval=max_interval
            )

        yield
    except _sada.exceptions.SADAUnsupportedError as e:
        raise _pipelines.UnsupportedPipelineConfigError(str(e)) from e
    finally:
        if enabled:
            _messages.debug_log(
                f'Disabling SADA on pipeline: {pipeline.__class__.__name__}')
            _sada.remove_patch(pipeline)


@contextlib.contextmanager
def _freeu(pipeline, params: tuple[float, float, float, float] | None):
    if params is not None:
        _messages.debug_log(
            f'Enabling FreeU on pipeline: {pipeline.__class__.__name__}')
        pipeline.enable_freeu(*params)
    try:
        yield
    finally:
        if params is not None:
            _messages.debug_log(
                f'Disabling FreeU on pipeline: {pipeline.__class__.__name__}')
            pipeline.disable_freeu()


def _resolve_omitted_sampling(
        user_args: '_arguments.GenerationArguments',
        model_type,
        pipeline) -> None:
    """Fill omitted ``guidance_scale`` and ``inference_steps`` on ``user_args``.

    Called from :meth:`PipelineWrapper._get_pipeline_defaults` after the
    pipeline is loaded. RegionE step counts are set earlier by
    :meth:`PipelineWrapper._auto_regione_check`. Video models resolve
    sampling in :mod:`dgenerate.pipelinewrapper.videopipelines` instead.
    """
    if _enums.model_type_is_ltx_family(model_type):
        return

    source = pipeline if pipeline is not None else None
    if source is None:
        try:
            source = _pipelines.get_pipeline_class(model_type)
        except Exception:
            source = None

    if user_args.inference_steps is None:
        sigmas = user_args.sigmas
        if isinstance(sigmas, (list, tuple)) and sigmas and not isinstance(sigmas[0], str):
            # A trailing 0 is where sampling ends, not a step.
            terminal = len(sigmas) > 1 and float(sigmas[-1]) == 0.0
            user_args.inference_steps = len(sigmas) - (1 if terminal else 0)
        elif _enums.model_type_is_qwen_image_21(model_type):
            import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
            sample = _featuredefaults.configured_sample_sigmas(pipeline)
            user_args.inference_steps = len(sample) if sample else 40
        elif _enums.model_type_is_krea2(model_type):
            distilled = bool(_loaded_pipeline_config_flag(pipeline, 'is_distilled', False))
            user_args.inference_steps = 8 if distilled else 28
        elif _enums.model_type_is_hyimage_21_refiner(model_type):
            user_args.inference_steps = 4
        elif _enums.model_type_is_hyimage_21_family(model_type):
            user_args.inference_steps = 50
        elif _enums.model_type_is_kandinsky5_image(model_type):
            user_args.inference_steps = 50
        elif _enums.model_type_is_flux3(model_type):
            import dgenerate.pipelinewrapper.flux3 as _flux3
            user_args.inference_steps = 16 if _flux3.is_distilled(pipeline) else 50
        elif _enums.model_type_is_minimax_h3_image(model_type):
            import dgenerate.pipelinewrapper.minimaxh3image as _minimax_image
            user_args.inference_steps = _minimax_image.INFERENCE_STEPS
        else:
            _sampling.resolved_inference_steps(source, user_args)

    if user_args.guidance_scale is None:
        if _enums.model_type_is_qwen_image_21(model_type):
            user_args.guidance_scale = 1.0
        elif _enums.model_type_is_qwen_image_family(model_type):
            # ``--guidance-scales`` is true_cfg_scale (default 4.0). Do not
            # read the pipeline guidance_scale default of None or 1.0.
            _sampling.resolved_qwen_image_guidance_scale(source, user_args)
        elif _enums.model_type_is_krea2(model_type):
            distilled = bool(_loaded_pipeline_config_flag(pipeline, 'is_distilled', False))
            user_args.guidance_scale = 0.0 if distilled else 4.5
        elif _enums.model_type_is_kandinsky5_image(model_type):
            user_args.guidance_scale = 3.5
        elif _enums.model_type_is_flux3(model_type):
            import dgenerate.pipelinewrapper.flux3 as _flux3
            user_args.guidance_scale = 1.0 if _flux3.is_distilled(pipeline) else 3.5
        elif _enums.model_type_is_minimax_h3_image(model_type):
            user_args.guidance_scale = 1.0
        elif (_enums.model_type_is_hyimage_21_family(model_type)
              and (_enums.model_type_is_hyimage_21_refiner(model_type)
                   or _loaded_pipeline_config_flag(pipeline, 'guidance_embeds', False))):
            user_args.guidance_scale = 3.25
        elif _enums.model_type_is_hyimage_21_family(model_type):
            # Base HunyuanImage 2.1 keeps guidance on AdaptiveProjectedMixGuidance.
            # The pipeline call has no guidance_scale default, so the generic
            # fallback of 5.0 would replace the guider default of 3.5.
            user_args.guidance_scale = 3.5
        else:
            _sampling.resolved_guidance_scale(source, user_args)


def _loaded_pipeline_config_flag(pipeline, name: str, fallback=False):
    config = getattr(pipeline, 'config', None)
    if config is None:
        return fallback
    if hasattr(config, 'get'):
        return config.get(name, fallback)
    return getattr(config, name, fallback)


class PipelineWrapper:
    """
    A loaded model. Call it with :py:class:`.GenerationArguments` to generate
    an image or a video.
    """

    __LAST_RECALL_PIPELINE: _pipelines.PipelineFactory = None
    __LAST_RECALL_SECONDARY_PIPELINE: _pipelines.PipelineFactory = None

    @staticmethod
    def _normalize_uris(uris: _types.OptionalUris | str | None) -> _types.OptionalUris:
        """
        Normalize URI arguments - convert single strings to lists.

        :param uris: Single URI string, list of URIs, or None
        :return: List of URIs or None
        """
        if uris is None:
            return None
        if isinstance(uris, str):
            return [uris]
        return uris

    def __init__(self,
                 model_path: _types.Path,
                 model_type: _enums.ModelType | str = _enums.ModelType.SD,
                 revision: _types.OptionalName = None,
                 variant: _types.OptionalName = None,
                 subfolder: _types.OptionalName = None,
                 dtype: _enums.DataType | str = _enums.DataType.AUTO,
                 unet_uri: _types.OptionalUri = None,
                 second_model_unet_uri: _types.OptionalUri = None,
                 transformer_uri: _types.OptionalUri = None,
                 wan_second_transformer_uri: _types.OptionalUri = None,
                 vae_uri: _types.OptionalUri = None,
                 lora_uris: _types.OptionalUris = None,
                 lora_fuse_scale: _types.OptionalFloat = None,
                 lora_disk_fuse: bool = False,
                 ltx_ic_lora_uri: _types.OptionalUri = None,
                 image_encoder_uri: _types.OptionalUri = None,
                 ip_adapter_uris: _types.OptionalUris = None,
                 textual_inversion_uris: _types.OptionalUris = None,
                 text_encoder_uris: _types.OptionalUris = None,
                 second_model_text_encoder_uris: _types.OptionalUris = None,
                 controlnet_uris: _types.OptionalUris = None,
                 control_lora_uris: _types.OptionalUris = None,
                 control_lora_fuse_scale: _types.OptionalFloat = None,
                 t2i_adapter_uris: _types.OptionalUris = None,
                 sdxl_refiner_uri: _types.OptionalUri = None,
                 s_cascade_decoder_uri: _types.OptionalUri = None,
                 quantizer_uri: _types.OptionalUri = None,
                 quantizer_map: _types.OptionalStrings = None,
                 second_model_quantizer_uri: _types.OptionalUri = None,
                 second_model_quantizer_map: _types.OptionalStrings = None,
                 device: str = _torchutil.default_device(),
                 safety_checker: bool = False,
                 original_config: _types.OptionalString = None,
                 second_model_original_config: _types.OptionalString = None,
                 auth_token: _types.OptionalString = None,
                 local_files_only: bool = False,
                 model_extra_modules: dict[str, typing.Any] = None,
                 second_model_extra_modules: dict[str, typing.Any] = None,
                 model_cpu_offload: bool = False,
                 model_sequential_offload: bool = False,
                 model_group_offload: bool = False,
                 torch_compile: bool | collections.abc.Iterable[str] = False,
                 cache_dit_config: _types.OptionalPath = None,
                 second_model_cpu_offload: bool = False,
                 second_model_sequential_offload: bool = False,
                 second_model_group_offload: bool = False,
                 prompt_weighter_loader: _promptweighters.PromptWeighterLoader | None = None,
                 latents_processor_loader: _latentsprocessors.LatentsProcessorLoader | None = None,
                 decoded_latents_image_processor_loader: _imageprocessors.ImageProcessorLoader | None = None,
                 adetailer_detector_uris: _types.OptionalUris = None,
                 adetailer_crop_control_image: bool = False):
        """
        This wraps every supported image and video pipeline. It spins up the correct
        pipeline as needed in order to handle provided generation arguments using lazy
        initialization.

        Pipelines are memoized. On an image pipeline the UNet or transformer, VAE, and text
        encoders are memoized on their own, including the copies that ship with the checkpoint.
        Specified image encoders, ControlNets, T2I adapters, prompt upsamplers, and video
        replacement components are memoized on their own. CPU offload, quantization, and some
        LoRA loads leave those modules in the pipeline cache only. Lifetimes are managed via
        heuristics based on system memory and available resources.

        All arguments to this constructor should be provided as keyword arguments, using this
        constructor in any other fashion could result in breakage inbetween semver compatible
        versions.

        :param model_path: main model path
        :param model_type: main model type
        :param revision: main model revision
        :param variant: main model variant
        :param subfolder: main model subfolder (huggingface or disk)
        :param dtype: main model dtype
        :param unet_uri: main model UNet URI string
        :param second_model_unet_uri: secondary model unet uri (SDXL Refiner, Stable Cascade decoder)
        :param transformer_uri: Optional transformer URI string for specifying a specific Transformer,
            currently this is only supported for Stable Diffusion 3, Flux, flow-image, Hunyuan-DiT, and video models.
        :param wan_second_transformer_uri: Optional ``--wan-second-transformer`` URI for the
            Wan 2.2 MoE low-noise expert. Only supported for ``--model-type wan``.
        :param vae_uri: main model VAE URI string
        :param lora_uris: One or more LoRA URI strings
        :param lora_fuse_scale: Optional global LoRA fuse scale value. Once all LoRAs are merged with
            their individual scales, the merged weights will be fused into the pipeline at this scale.
            The default value is 1.0.
        :param lora_disk_fuse: When true, fuse LoRAs to disk before ``--quantizer``.
        :param ltx_ic_lora_uri: Optional ``--ltx-ic-lora`` URI string, an LTX-2 in-context LoRA
            that reads the image seed control clip as its reference video.
        :param image_encoder_uri: Optional Image Encoder URI string,
            Image Encoders are used with IP Adapters and Stable Cascade
        :param ip_adapter_uris: One or more IP Adapter URI strings
        :param textual_inversion_uris: One or more Textual Inversion URI strings
        :param text_encoder_uris: One or more Text Encoder URIs
            ("+", or None for default. Or "null" indicating do not load) for the main model
        :param second_model_text_encoder_uris:  One or more Text Encoder URIs
            ("+", or None for default. Or "null" indicating do not load) for the secondary
            model (SDXL Refiner or Stable Cascade decoder)
        :param controlnet_uris: One or more ControlNet URI strings
        :param control_lora_uris: One or more ``--control-loras`` URI strings
        :param control_lora_fuse_scale: Optional ``--control-lora-fuse-scale``. The default is 1.0.
            The SD/SDXL ControlNet clone stays full precision unless ``controlnet`` is in
            ``--quantizer-map``.
        :param t2i_adapter_uris: One or more T2IAdapter URI strings
        :param sdxl_refiner_uri: SDXL Refiner model URI string
        :param s_cascade_decoder_uri: Stable Cascade decoder URI string
        :param quantizer_uri: Global --quantizer URI value
        :param quantizer_map: Collection of pipeline submodule names to which quantization should be applied when
            ``quantizer_uri`` is provided. Valid values are ``unet``, ``transformer``, ``transformer_2``,
            ``transformer_ref``, ``text_encoder``, ``text_encoder_2``, ``text_encoder_3``, ``image_encoder``,
            ``controlnet``, and ``connectors``. If ``None``, the UNet or transformer and every text encoder
            are quantized. Video models also quantize ``transformer_2``, ``transformer_ref``,
            ``image_encoder``, and ``connectors``.
            ControlNet stays full precision unless named here. The VAE is never quantized.
        :param second_model_quantizer_uri: Global --second-model-quantizer URI value
        :param second_model_quantizer_map: Collection of pipeline submodule names to which quantization should be
            applied when ``second_model_quantizer_uri`` is provided. Accepts the same names as ``quantizer_map``.
            If ``None``, the secondary pipeline uses the same default as ``quantizer_map``.
        :param device: Rendering device string, example: ``cuda:0`` or ``cuda``
        :param safety_checker: Use safety checker model if available? (antiquated, for SD 1/2, Deep Floyd etc.)
        :param original_config: Optional original LDM config .yaml file path when loading a single file checkpoint.
        :param second_model_original_config: Optional original LDM config .yaml file path when loading a single file checkpoint
            for the secondary model (SDXL Refiner, Stable Cascade Decoder).
        :param auth_token: huggingface authentication token.
        :param local_files_only: Do not attempt to download files from huggingface?
        :param model_extra_modules: Raw extra diffusers modules for the main pipeline
        :param second_model_extra_modules: Raw extra diffusers modules for the secondary pipeline (SDXL Refiner, Stable Cascade decoder)
        :param model_cpu_offload: Use model CPU offloading for the main pipeline via the accelerate module?
        :param model_sequential_offload: Use sequential CPU offloading for the main pipeline via the accelerate module?
        :param model_group_offload: Offload the main pipeline one layer group at a time. Weights stay in CPU memory.
        :param torch_compile: Compile repeated denoiser, ControlNet, and VAE blocks. The first use of
            each waits while the graph builds. Wan-Animate-2 compiles its transformer and VAE blocks on
            every load, with or without this flag. ``DGENERATE_TORCH_COMPILE=0`` leaves every model eager,
            including Wan-Animate-2. Quantized modules and models with no repeated blocks stay eager.
            TorchDynamo, Inductor, and Triton stay quiet unless ``-v`` is set.
        :param cache_dit_config: Optional YAML configuration for Cache-DiT cache policies,
            parallelism, quantization, attention, and layerwise offload.
        :param second_model_cpu_offload: Use CPU offloading for the SDXL Refiner or Stable Cascade Decoder  via the accelerate module?
        :param second_model_sequential_offload: Use sequential CPU offloading for the SDXL Refiner or Stable Cascade Decoder via the accelerate module?
        :param second_model_group_offload: Offload the SDXL Refiner or Stable Cascade Decoder one layer group at a time.
        :param prompt_weighter_loader: Plugin loader for prompt weighter implementations, if you pass ``None`` a default instance will be created.
        :param latents_processor_loader: Plugin loader for latents processor implementations, if you pass ``None`` a default instance will be created.
        :param decoded_latents_image_processor_loader: Plugin loader for image processor implementations that process images decoded from incoming latents, if you pass ``None`` a default instance will be created.
        :param adetailer_detector_uris: adetailer subject detection model URIs, specifying this argument indicates ``img2img`` mode implicitly,
            the pipeline wrapper will accept a single image and perform the adetailer inpainting algorithm on it using the provided
            detector URIs.
        :param adetailer_crop_control_image: Should adetailer crop any provided ControlNet control image
            in the same way that it crops the generated mask to the detection area? Otherwise,
            use the full control image resized down to the size of the detection area. If you enable
            this and your control image is not the same size as your input image, a warning will be
            issued and resizing will be used instead of cropping.

        :raises UnsupportedPipelineConfigError:
        :raises InvalidModelUriError:
        :raises ValueError: if ``model_path`` is ``None``
        """

        # Normalize URI arguments - convert strings to lists where needed
        lora_uris = self._normalize_uris(lora_uris)
        ip_adapter_uris = self._normalize_uris(ip_adapter_uris)
        textual_inversion_uris = self._normalize_uris(textual_inversion_uris)
        text_encoder_uris = self._normalize_uris(text_encoder_uris)
        second_model_text_encoder_uris = self._normalize_uris(second_model_text_encoder_uris)
        controlnet_uris = self._normalize_uris(controlnet_uris)
        control_lora_uris = self._normalize_uris(control_lora_uris)
        t2i_adapter_uris = self._normalize_uris(t2i_adapter_uris)
        adetailer_detector_uris = self._normalize_uris(adetailer_detector_uris)

        # Check that model_path is provided
        if model_path is None:
            raise ValueError('model_path must be specified')

        # Check for valid device string
        if not _torchutil.is_valid_device_string(device):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Invalid device argument, {_torchutil.invalid_device_message(device, cap=False)}')

        # Offload options should not be enabled simultaneously
        _pipelines._reject_mixed_offload(
            model_cpu_offload, model_sequential_offload, model_group_offload)
        _pipelines._reject_mixed_offload(
            second_model_cpu_offload, second_model_sequential_offload,
            second_model_group_offload, label='second_')

        # Text encoder check
        if not sdxl_refiner_uri and not s_cascade_decoder_uri:
            if second_model_text_encoder_uris:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Cannot use "second_model_text_encoder_uris" if "sdxl_refiner_uri" '
                    'or "s_cascade_decoder_uri" is not specified.'
                )

        # Incompatible combinations
        if controlnet_uris and t2i_adapter_uris:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cannot use "controlnet_uris" and "t2i_adapter_uris" together.'
            )

        if image_encoder_uri and not ip_adapter_uris and not _enums.model_type_is_s_cascade(model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cannot use "image_encoder_uri" without "ip_adapter_uris" '
                'if "model_type" is not S_CASCADE.'
            )

        if not _hfhub.is_single_file_model_load(model_path):
            if original_config:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'You cannot specify "original_config" when the main '
                    'model is not a a single file checkpoint.'
                )

        if second_model_original_config:
            if not sdxl_refiner_uri and not s_cascade_decoder_uri:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'You cannot specify "second_model_original_config" '
                    'without "sdxl_refiner_uri" or "s_cascade_decoder_uri".'
                )

            if sdxl_refiner_uri and \
                    not _hfhub.is_single_file_model_load(
                        _uris.SDXLRefinerUri.parse(sdxl_refiner_uri).model):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'You cannot specify "second_model_original_config" '
                    'when the "sdxl_refiner_uri" model is not a '
                    'single file checkpoint.'
                )
            if s_cascade_decoder_uri and \
                    not _hfhub.is_single_file_model_load(
                        _uris.SCascadeDecoderUri.parse(s_cascade_decoder_uri).model):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'You cannot specify "second_model_original_config" '
                    'when the "s_cascade_decoder_uri" model is not a '
                    'single file checkpoint.'
                )

        if sdxl_refiner_uri is not None:
            if not (_enums.model_type_is_sdxl_family(model_type) or
                    _enums.model_type_is_kolors(model_type)):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Only Stable Diffusion XL models support refiners, '
                    'please use model_type "sdxl" if you are trying to load an sdxl model.'
                )

        if s_cascade_decoder_uri is not None:
            if not _enums.model_type_is_s_cascade_family(model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Only Stable Cascade models support decoders, '
                    'please use model_type "s-cascade" if you are trying to load an Stable Cascade model.'
                )

        if transformer_uri:
            if not _enums.model_type_is_sd3_family(model_type) \
                    and not _enums.model_type_is_flux_family(model_type) \
                    and not _enums.model_type_is_flow_image_family(model_type) \
                    and not _enums.model_type_is_hydit(model_type) \
                    and not _enums.model_type_is_video_family(model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    '--transformer is only supported for --model-type sd3, sd3-pix2pix, flux, flux-fill, '
                    'flux-kontext, flux2, flux2-klein-kv, z-image, z-image-omni, qwen-image, qwen-image-edit, '
                    'qwen-image-layered, qwen-image-21, krea2, kandinsky5-image, hydit, hyimage-21, '
                    'hyimage-21-refiner, ltx2, ltx-video, wan, wan-animate, '
                    'wan-animate-2, hyvideo-15, motif-video, kandinsky5-video, '
                    'kandinsky6-video, minimax-h3-video, minimax-h3-image, and flux3.')

        if wan_second_transformer_uri:
            if not _enums.model_type_is_wan(model_type):
                # Wan-Animate has a single transformer.
                raise _pipelines.UnsupportedPipelineConfigError(
                    '--wan-second-transformer is only supported for --model-type wan.')
            try:
                _uris.TransformerUri.parse(wan_second_transformer_uri)
            except _uris.InvalidTransformerUriError as e:
                raise _pipelines.UnsupportedPipelineConfigError(str(e)) from e

        if ltx_ic_lora_uri:
            if not _enums.model_type_is_ltx2(model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    '--ltx-ic-lora is only supported for --model-type ltx2.')
            try:
                _uris.ICLoRAUri.parse(ltx_ic_lora_uri)
            except _uris.InvalidLoRAUriError as e:
                raise _pipelines.UnsupportedPipelineConfigError(str(e)) from e

        if adetailer_detector_uris and not _enums.model_type_supports_adetailer(model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                '--adetailer-detectors is only compatible with '
                f'--model-type {", ".join(_enums.ADETAILER_INPAINT_MODEL_TYPES)}. '
                f'{_enums.ADETAILER_NO_INPAINT}')

        if quantizer_uri is not None:
            try:
                _uris.get_quantizer_uri_class(quantizer_uri)
            except ValueError as e:
                raise _pipelines.UnsupportedPipelineConfigError(str(e)) from e

        if second_model_quantizer_uri is not None:
            try:
                _uris.get_quantizer_uri_class(second_model_quantizer_uri)
            except ValueError as e:
                raise _pipelines.UnsupportedPipelineConfigError(str(e)) from e

        quantizer_map_vals = [
            'unet',
            'transformer',
            'transformer_2',
            'text_encoder',
            'text_encoder_2',
            'text_encoder_3',
            'image_encoder',
            'controlnet',
            'connectors',
            'transformer_ref',
        ]

        if quantizer_map is not None:
            for map_value in quantizer_map:
                if map_value not in quantizer_map_vals:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'Unknown quantizer_map value: {map_value}, '
                        f'must be one of: {_textprocessing.oxford_comma(quantizer_map_vals, "or")}'
                    )

        if second_model_quantizer_map is not None:
            for map_value in second_model_quantizer_map:
                if map_value not in quantizer_map_vals:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'Unknown second_model_quantizer_map value: {map_value}, '
                        f'must be one of: {_textprocessing.oxford_comma(quantizer_map_vals, "or")}'
                    )

        self._quantizer_uri = quantizer_uri
        self._quantizer_map = quantizer_map
        self._second_model_quantizer_uri = second_model_quantizer_uri
        self._second_model_quantizer_map = second_model_quantizer_map
        self._subfolder = subfolder
        self._device = device
        self._model_type = _enums.get_model_type_enum(model_type)
        self._model_path = model_path
        self._pipeline = None
        self._revision = revision
        self._variant = variant
        self._dtype = _enums.get_data_type_enum(dtype)
        self._unet_uri = unet_uri
        self._second_model_unet_uri = second_model_unet_uri
        self._transformer_uri = transformer_uri
        self._wan_second_transformer_uri = wan_second_transformer_uri
        self._image_encoder_uri = image_encoder_uri
        self._vae_uri = vae_uri
        self._safety_checker = safety_checker

        self._original_config = original_config
        self._second_model_original_config = second_model_original_config

        self._second_model_cpu_offload = second_model_cpu_offload
        self._second_model_group_offload = second_model_group_offload
        self._second_model_sequential_offload = second_model_sequential_offload

        self._lora_uris = lora_uris
        self._lora_fuse_scale = lora_fuse_scale
        self._lora_disk_fuse = lora_disk_fuse
        self._ic_lora_uri = ltx_ic_lora_uri
        self._ip_adapter_uris = ip_adapter_uris
        self._textual_inversion_uris = textual_inversion_uris
        self._text_encoder_uris = text_encoder_uris
        self._second_model_text_encoder_uris = second_model_text_encoder_uris
        self._controlnet_uris = controlnet_uris
        self._control_lora_uris = control_lora_uris
        self._control_lora_fuse_scale = control_lora_fuse_scale
        self._t2i_adapter_uris = t2i_adapter_uris
        self._parsed_controlnet_uris = []
        self._parsed_t2i_adapter_uris = []
        self._sdxl_refiner_pipeline = None
        self._s_cascade_decoder_pipeline = None
        self._auth_token = auth_token
        self._pipeline_type = None
        self._pipeline_pag = False
        self._sdxl_refiner_pag = False
        self._local_files_only = local_files_only
        self._recall_main_pipeline = None
        self._recall_secondary_pipeline = None
        self._model_extra_modules = model_extra_modules
        self._second_model_extra_modules = second_model_extra_modules
        self._model_cpu_offload = model_cpu_offload
        self._model_group_offload = model_group_offload
        self._torch_compile = _pipelines.normalize_torch_compile(torch_compile)
        self._model_sequential_offload = model_sequential_offload
        self._cache_dit_config = cache_dit_config

        self._parsed_sdxl_refiner_uri = None
        self._sdxl_refiner_uri = sdxl_refiner_uri
        if sdxl_refiner_uri is not None:
            # up front validation of this URI is optimal
            self._parsed_sdxl_refiner_uri = _uris.SDXLRefinerUri.parse(sdxl_refiner_uri)

        self._s_cascade_decoder_uri = s_cascade_decoder_uri
        self._parsed_s_cascade_decoder_uri = None
        if s_cascade_decoder_uri is not None:
            # up front validation of this URI is optimal
            self._parsed_s_cascade_decoder_uri = _uris.SCascadeDecoderUri.parse(s_cascade_decoder_uri)

        self._parsed_ip_adapter_uris = None
        if ip_adapter_uris:
            # up front validation of these URIs is optimal
            self._parsed_ip_adapter_uris = []
            for ip_adapter_uri in ip_adapter_uris:
                self._parsed_ip_adapter_uris.append(_uris.IPAdapterUri.parse(ip_adapter_uri))

        self._prompt_weighter_loader = \
            prompt_weighter_loader if prompt_weighter_loader is not None \
                else _promptweighters.PromptWeighterLoader()

        self._prompt_weighter_cache = dict()

        self._latents_processor_loader = \
            latents_processor_loader if latents_processor_loader is not None \
                else _latentsprocessors.LatentsProcessorLoader()

        self._decoded_latents_image_processor_loader = \
            decoded_latents_image_processor_loader if decoded_latents_image_processor_loader is not None \
                else _imageprocessors.ImageProcessorLoader()

        self._adetailer_detector_uris = adetailer_detector_uris
        self._parsed_adetailer_detector_uris = None

        self._adetailer_crop_control_image = adetailer_crop_control_image

        self._reject_unsupported_video_adapters()

        # Initialize inpaint crop info (used internally for crop/paste operations)
        self._inpaint_crop_info = None
        self._padding_mask_crop = None

        # (pipeline, 'sigmas' | 'timesteps', value) applied at the scheduler
        # for the current call, see _force_scheduler_schedule
        self._forced_schedules = []
        self._forced_active = set()

        if adetailer_detector_uris:
            self._parsed_adetailer_detector_uris = []
            for adetailer_detector_uri in adetailer_detector_uris:
                self._parsed_adetailer_detector_uris.append(
                    _uris.AdetailerDetectorUri.parse(adetailer_detector_uri))

        # storage for determination of render width/height

        self._inference_width = None
        self._inference_height = None

    def _reject_unsupported_video_adapters(self):
        """Reject video ControlNets and adapters the CLI already refuses.

        MiniMax-H3 video accepts one Fun control branch. Other video model
        types accept no ControlNet, Control LoRA, T2I adapter, or IP-Adapter.
        """
        if not _enums.model_type_is_video_family(self._model_type):
            return

        model_type = _enums.get_model_type_string(self._model_type)
        if self._control_lora_uris:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'control_lora_uris cannot be used with video model types.')
        if self._t2i_adapter_uris:
            raise _pipelines.UnsupportedPipelineConfigError(
                f't2i_adapter_uris cannot be used with video model types.')
        if self._ip_adapter_uris:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'ip_adapter_uris cannot be used with video model types.')
        if not self._controlnet_uris:
            return
        if not _enums.model_type_is_minimax_h3(self._model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'controlnet_uris cannot be used with --model-type {model_type}. '
                'minimax-h3-video accepts one MiniMax-H3 Fun control branch.')
        if len(self._controlnet_uris) != 1:
            raise _pipelines.UnsupportedPipelineConfigError(
                'minimax-h3-video accepts one controlnet_uris model.')
        try:
            parsed_control = _uris.ControlNetUri.parse(
                self._controlnet_uris[0], _enums.ModelType.MINIMAX_H3)
        except _uris.InvalidControlNetUriError as error:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'controlnet_uris: {error}') from error
        if (parsed_control.start != 0.0 or parsed_control.end != 1.0
                or parsed_control.compile):
            raise _pipelines.UnsupportedPipelineConfigError(
                'minimax-h3-video controlnet_uris accepts scale and quantizer. '
                'start, end, mode, and compile are not used.')

    @property
    def prompt_weighter_loader(self) -> _promptweighters.PromptWeighterLoader:
        """
        Current prompt weighter loader.
        """
        return self._prompt_weighter_loader

    @property
    def latents_processor_loader(self) -> _latentsprocessors.LatentsProcessorLoader:
        """
        Current latents processor loader.
        """
        return self._latents_processor_loader

    @property
    def decoded_latents_image_processor_loader(self) -> _imageprocessors.ImageProcessorLoader:
        """
        Current decoded latents image processor loader.
        """
        return self._decoded_latents_image_processor_loader

    @property
    def local_files_only(self) -> bool:
        """
        Currently set value for ``local_files_only``.
        """
        return self._local_files_only

    @property
    def revision(self) -> _types.OptionalName:
        """
        Currently set ``--revision`` for the main model or ``None``.
        """
        return self._revision

    @property
    def safety_checker(self) -> bool:
        """
        Safety checker enabled status.
        """
        return self._safety_checker

    @property
    def variant(self) -> _types.OptionalName:
        """
        Currently set ``--variant`` for the main model or ``None``.
        """
        return self._variant

    @property
    def dtype(self) -> _enums.DataType:
        """
        Currently set ``--dtype`` enum value for the main model.
        """
        return self._dtype

    @property
    def dtype_string(self) -> str:
        """
        Currently set ``--dtype`` string value for the main model.
        """
        return _enums.get_data_type_string(self._dtype)

    @property
    def textual_inversion_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--textual-inversions`` URI strings or an empty list.
        """
        return list(self._textual_inversion_uris) if self._textual_inversion_uris else []

    @property
    def controlnet_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--control-nets`` URI strings or an empty list.
        """
        return list(self._controlnet_uris) if self._controlnet_uris else []

    @property
    def control_lora_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--control-loras`` URI strings or an empty list.
        """
        return list(self._control_lora_uris) if self._control_lora_uris else []

    @property
    def control_lora_fuse_scale(self) -> _types.OptionalFloat:
        """
        ``--control-lora-fuse-scale`` or ``None`` when the default 1.0 is used.
        """
        return self._control_lora_fuse_scale

    @property
    def t2i_adapter_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--t2i-adapters`` URI strings or an empty list.
        """
        return list(self._t2i_adapter_uris) if self._t2i_adapter_uris else []

    @property
    def ip_adapter_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--ip-adapters`` URI strings or an empty list.
        """
        return list(self._ip_adapter_uris) if self._ip_adapter_uris else []

    @property
    def text_encoder_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--text-encoders`` URI strings or an empty list.
        """
        return list(self._text_encoder_uris) if self._text_encoder_uris else []

    @property
    def second_model_text_encoder_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--second-model-text-encoders`` URI strings or an empty list.
        """
        return list(self._second_model_text_encoder_uris) if self._second_model_text_encoder_uris else []

    @property
    def adetailer_detector_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--adetailer-detectors`` URI strings or an empty list.
        """
        return list(self._adetailer_detector_uris) if self._adetailer_detector_uris else []

    @property
    def adetailer_crop_control_image(self) -> bool:
        """
        Should adetailer crop any provided control image in the same way that it crops the
        generated mask to the detection area? Otherwise, use the full control image
        resized down to the size of the detection area.
        """
        return self._adetailer_crop_control_image

    @adetailer_crop_control_image.setter
    def adetailer_crop_control_image(self, value: bool):
        """
        Should adetailer crop any provided control image in the same way that it crops the
        generated mask to the detection area? Otherwise, use the full control image
        resized down to the size of the detection area.
        """
        self._adetailer_crop_control_image = value

    @property
    def device(self) -> _types.Name:
        """
        Currently set ``--device`` string.
        """
        return self._device

    @property
    def model_path(self) -> _types.Path:
        """
        Model path for the main model.
        """
        return self._model_path

    @property
    def sdxl_refiner_uri(self) -> _types.OptionalUri:
        """
        Model URI for the SDXL refiner or ``None``.
        """
        return self._sdxl_refiner_uri

    @property
    def s_cascade_decoder_uri(self) -> _types.OptionalUri:
        """
        Model URI for the Stable Cascade decoder or ``None``.
        """
        return self._s_cascade_decoder_uri

    @property
    def transformer_uri(self) -> _types.OptionalUri:
        """
        Selected ``--transformer`` URI for the main model or ``None``.
        """
        return self._transformer_uri

    @property
    def model_type(self) -> _enums.ModelType:
        """
        Currently set ``--model-type`` enum value.
        """
        return self._model_type

    @property
    def model_type_string(self) -> str:
        """
        Currently set ``--model-type`` string value.
        """
        return _enums.get_model_type_string(self._model_type)

    @property
    def subfolder(self) -> _types.OptionalName:
        """
        Selected model ``--subfolder`` for the main model, (remote repo subfolder or local) or ``None``.
        """
        return self._subfolder

    @property
    def vae_uri(self) -> _types.OptionalUri:
        """
        Selected ``--vae`` uri for the main model or ``None``.
        """
        return self._vae_uri

    @property
    def image_encoder_uri(self) -> _types.OptionalUri:
        """
        Selected ``--image-encoder`` uri for the main model or ``None``.
        """
        return self._image_encoder_uri

    @property
    def unet_uri(self) -> _types.OptionalUri:
        """
        Selected ``--unet`` uri for the main model or ``None``.
        """
        return self._unet_uri

    @property
    def second_model_unet_uri(self) -> _types.OptionalUri:
        """
        Selected ``--second-model-unet`` uri for the SDXL refiner or Stable Cascade decoder model or ``None``.
        """
        return self._second_model_unet_uri

    @property
    def lora_uris(self) -> _types.OptionalUris:
        """
        List of supplied ``--loras`` uri strings or an empty list.
        """
        return list(self._lora_uris) if self._lora_uris else []

    @property
    def lora_fuse_scale(self) -> float:
        """
        Supplied ``--lora-fuse-scale`` value.
        """
        return self._lora_fuse_scale

    @property
    def lora_disk_fuse(self) -> bool:
        """
        Supplied ``--lora-disk-fuse`` value.
        """
        return self._lora_disk_fuse

    @property
    def ltx_ic_lora_uri(self) -> _types.OptionalUri:
        """
        Supplied ``--ltx-ic-lora`` uri string or ``None``.
        """
        return self._ic_lora_uri

    @property
    def wan_second_transformer_uri(self) -> _types.OptionalUri:
        """
        Supplied ``--wan-second-transformer`` uri string or ``None``.
        """
        return self._wan_second_transformer_uri

    @property
    def auth_token(self) -> _types.OptionalString:
        """
        Current ``--auth-token`` value or ``None``.
        """
        return self._auth_token

    @property
    def model_sequential_offload(self) -> bool:
        """
        Current ``--model-sequential-offload`` value.
        """
        return self._model_sequential_offload

    @property
    def model_cpu_offload(self) -> bool:
        """
        Current ``--model-cpu-offload`` value.
        """
        return self._model_cpu_offload

    @property
    def model_group_offload(self) -> bool:
        """
        Current ``--model-group-offload`` value.
        """
        return self._model_group_offload

    @property
    def cache_dit_config(self) -> _types.OptionalPath:
        """
        Current ``--cache-dit-config`` path, or ``None`` when no config is set.

        Supplying a Cache-DiT config also enables Cache-DiT.
        """
        return self._cache_dit_config

    @property
    def torch_compile(self) -> bool | list[str]:
        """
        Current ``--torch-compile`` value.

        ``True`` compiles the default modules. A list names the modules to compile.
        ``False`` leaves the pipeline eager. Wan-Animate-2 compiles its transformer
        and VAE blocks whether or not this is set, unless ``DGENERATE_TORCH_COMPILE=0``.
        """
        return self._torch_compile

    @property
    def second_model_sequential_offload(self) -> bool:
        """
        Current ``--second-model-sequential-offload`` value.
        """
        return self._second_model_sequential_offload

    @property
    def second_model_cpu_offload(self) -> bool:
        """
        Current ``--second-model-cpu-offload`` value.
        """
        return self._second_model_cpu_offload

    @property
    def second_model_group_offload(self) -> bool:
        """
        Current ``--second-model-group-offload`` value.
        """
        return self._second_model_group_offload

    @property
    def quantizer_uri(self) -> _types.OptionalUri:
        """
        Current ``--quantizer`` value.
        """
        return self._quantizer_uri

    @property
    def quantizer_map(self) -> _types.OptionalStrings:
        """
        Current ``--quantizer-map`` value.
        """
        return list(self._quantizer_map) if self._quantizer_map is not None else None

    @property
    def second_model_quantizer_uri(self) -> _types.OptionalUri:
        """
        Current ``--second-model-quantizer`` value.
        """
        return self._second_model_quantizer_uri

    @property
    def second_model_quantizer_map(self) -> _types.OptionalStrings:
        """
        Current ``--second-model-quantizer-map`` value.
        """
        return list(self._second_model_quantizer_map) if self._second_model_quantizer_map is not None else None

    @property
    def original_config(self) -> _types.OptionalPath:
        """
        Current ``--original-config`` value.
        """
        return self._original_config

    @property
    def second_model_original_config(self) -> _types.OptionalPath:
        """
        Current ``--second-model-original-config`` value.
        """
        return self._second_model_original_config

    @staticmethod
    def recall_last_used_main_pipeline() -> typing.Optional[_pipelines.PipelineCreationResult]:
        """
        Return a reference to the last :py:class:`dgenerate.pipelinewrapper.pipelines.PipelineCreationResult`
        for the pipeline that successfully executed an image generation.

        This may recreate the pipeline if it is not cached.

        If no image generation has occurred, this will return ``None``.

        :return: :py:class:`dgenerate.pipelinewrapper.pipelines.PipelineCreationResult` or ``None``
        """
        if PipelineWrapper.__LAST_RECALL_PIPELINE is None:
            return None

        return PipelineWrapper.__LAST_RECALL_PIPELINE()

    @staticmethod
    def recall_last_used_secondary_pipeline() -> typing.Optional[_pipelines.PipelineCreationResult]:
        """
        Return a reference to the last :py:class:`dgenerate.pipelinewrapper.pipelines.PipelineCreationResult`
        for the secondary pipeline (refiner / stable cascade decoder) that successfully executed an image generation.

        This may recreate the pipeline if it is not cached.

        If no image generation has occurred or no secondary pipeline has been called, this will return ``None``.

        :return: :py:class:`dgenerate.pipelinewrapper.pipelines.PipelineCreationResult` or ``None``
        """
        if PipelineWrapper.__LAST_RECALL_SECONDARY_PIPELINE is None:
            return None

        return PipelineWrapper.__LAST_RECALL_SECONDARY_PIPELINE()

    def reconstruct_dgenerate_opts(self,
                                   args: _arguments.GenerationArguments | None = None,
                                   extra_opts:
                                   collections.abc.Sequence[
                                       tuple[str] | tuple[str, typing.Any]] | None = None,
                                   omit_device: bool = False,
                                   shell_quote: bool = True,
                                   overrides: dict[str, typing.Any] = None) -> \
            list[tuple[str] | tuple[str, typing.Any]]:
        """
        Reconstruct dgenerate's command line arguments from a particular set of pipeline wrapper call arguments.
        
        This does not reproduce ``--image-seeds``, you must include that value in ``extra_opts``, 
        this is because there is not enough information in :py:class:`.GenerationArguments` to
        accurately reproduce it.

        :param args: :py:class:`.GenerationArguments` object to take values from

        :param extra_opts: Extra option pairs to be added to the end of reconstructed options,
            this should be a sequence of tuples of length 1 (switch only) or length 2 (switch with args)
            
        :param omit_device: Omit the ``--device`` option? For a shareable configuration it might not
            make sense to include the device specification. And instead simply fallback to whatever 
            the default device is, which is generally ``cuda``

        :param shell_quote: Shell quote and format the argument values? or return them raw.

        :param overrides: pipeline wrapper keyword arguments, these will override values derived from
            any :py:class:`.GenerationArguments` object given to the *args* argument. See:
            :py:meth:`.GenerationArguments.get_pipeline_wrapper_kwargs`

        :return: List of tuples of length 1 or 2 representing the option
        """
        import dgenerate.pipelinewrapper.argreconstruct as _a

        return _a.reconstruct_dgenerate_opts(
            self, args, extra_opts, omit_device, shell_quote, overrides
        )

    def gen_dgenerate_config(self,
                             args: _arguments.GenerationArguments | None = None,
                             extra_opts:
                             collections.abc.Sequence[tuple[str] | tuple[str, typing.Any]] | None = None,
                             extra_comments: collections.abc.Iterable[str] | None = None,
                             omit_device: bool = False,
                             overrides: dict[str, typing.Any] = None):
        """
        Generate a valid dgenerate config file with a single invocation that reproduces the 
        arguments associated with :py:class:`.GenerationArguments`.
        
        This does not reproduce ``--image-seeds``, you must include that value in ``extra_opts``, 
        this is because there is not enough information in :py:class:`.GenerationArguments` to
        accurately reproduce it.

        :param args: :py:class:`.GenerationArguments` object to take values from
        :param extra_opts: Extra option pairs to be added to the end of reconstructed options
            of the dgenerate invocation, this should be a sequence of tuples of length 1 (switch only)
            or length 2 (switch with args)
        :param extra_comments: Extra strings to use as comments after the initial
            version check directive
        :param omit_device: Omit the ``--device`` option? For a shareable configuration it might not
            make sense to include the device specification. And instead simply fallback to whatever 
            the default device is, which is generally ``cuda``
        :param overrides: pipeline wrapper keyword arguments, these will override values derived from
            any :py:class:`.GenerationArguments` object given to the *args* argument. See:
            :py:meth:`.GenerationArguments.get_pipeline_wrapper_kwargs`
        :return: The configuration as a string
        """
        import dgenerate.pipelinewrapper.argreconstruct as _a

        return _a.gen_dgenerate_config(
            self, args, extra_opts, extra_comments, omit_device, overrides
        )

    def gen_dgenerate_command(self,
                              args: _arguments.GenerationArguments | None = None,
                              extra_opts:
                              collections.abc.Sequence[tuple[str] | tuple[str, typing.Any]] | None = None,
                              omit_device: bool = False,
                              overrides: dict[str, typing.Any] = None):
        """
        Generate a valid dgenerate command line invocation that reproduces the 
        arguments associated with :py:class:`.GenerationArguments`.
        
        This does not reproduce ``--image-seeds``, you must include that value in ``extra_opts``, 
        this is because there is not enough information in :py:class:`.GenerationArguments` to
        accurately reproduce it.

        :param args: :py:class:`.GenerationArguments` object to take values from
        :param extra_opts: Extra option pairs to be added to the end of reconstructed options
            of the dgenerate invocation, this should be a sequence of tuples of length 1 (switch only)
            or length 2 (switch with args)
        :param omit_device: Omit the ``--device`` option? For a shareable configuration it might not
            make sense to include the device specification. And instead simply fallback to whatever 
            the default device is, which is generally ``cuda``
        :param overrides: pipeline wrapper keyword arguments, these will override values derived from
            any :py:class:`.GenerationArguments` object given to the *args* argument. See:
            :py:meth:`.GenerationArguments.get_pipeline_wrapper_kwargs`
        :return: A string containing the dgenerate command line needed to reproduce this result.
        """
        import dgenerate.pipelinewrapper.argreconstruct as _a

        return _a.gen_dgenerate_command(
            self, args, extra_opts, omit_device, overrides
        )

    @staticmethod
    def _separate_images_and_tensors(items: _types.ImagesOrTensors | None) \
            -> tuple[list[PIL.Image.Image] | None, list[torch.Tensor] | None]:
        """
        Separate a sequence of images or tensors into separate sequences.

        Note: The input should be homogeneous (all images or all tensors), but this method
        can handle mixed inputs for validation purposes.

        :param items: Sequence of PIL Images or torch Tensors (should be homogeneous), or None
        :return: Tuple of (images, tensors) where each can be None if no items of that type exist
        """
        if items is None:
            return None, None

        images, tensors = _mediainput.separate_images_and_tensors(items)
        return images if images else None, tensors if tensors else None

    def _validate_latent_channels(self, tensors: _types.Tensors):
        """
        Validate that latent tensors have the correct number of channels for the current model type.

        :param tensors: Sequence of tensors to validate
        :raises UnsupportedPipelineConfigError: If tensors have incorrect number of channels
        """

        if _enums.model_type_is_s_cascade_family(self.model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                'Stable Cascade does not support accepting latents as input.'
            )

        if _enums.model_type_is_qwen_image_layered(self.model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                'Qwen-Image-Layered does not support latents interchange / '
                'cooperative denoising (multi-layer packing is not interchangeable).'
            )

        # External latents are always spatial [B, C, H, W] / [C, H, W].
        if _enums.model_type_is_flux_family(self.model_type):
            expected_channels = 16
            family = 'Flux'
        elif _enums.model_type_is_flux2_family(self.model_type):
            expected_channels = getattr(
                getattr(self._pipeline.vae, 'config', None), 'latent_channels', 32)
            family = 'Flux.2'
        elif _enums.model_type_is_qwen_image_family(self.model_type):
            expected_channels = getattr(
                getattr(self._pipeline.vae, 'config', None), 'z_dim', 16)
            family = 'Qwen-Image'
        elif _enums.model_type_is_z_image_family(self.model_type):
            expected_channels = 16
            if hasattr(self._pipeline.vae, 'config'):
                if hasattr(self._pipeline.vae.config, 'latent_channels'):
                    expected_channels = self._pipeline.vae.config.latent_channels
                elif hasattr(self._pipeline.vae.config, 'z_dim'):
                    expected_channels = self._pipeline.vae.config.z_dim
            family = 'Z-Image'
        elif _enums.model_type_is_sd3_family(self.model_type):
            expected_channels = self._pipeline.transformer.config.in_channels
            family = 'SD3'
        elif _enums.model_type_is_hyimage_21_refiner(self.model_type):
            # The refiner folds two latent frames into its channels, so this
            # is twice the channel count of the VAE.
            expected_channels = getattr(self._pipeline, 'latent_channels', 64)
            family = 'HunyuanImage 2.1 refiner'
        else:
            expected_channels = 4
            if hasattr(self._pipeline.vae, 'config'):
                if hasattr(self._pipeline.vae.config, 'latent_channels'):
                    expected_channels = self._pipeline.vae.config.latent_channels
                elif hasattr(self._pipeline.vae.config, 'z_dim'):
                    # Qwen-Image 2.1 and Krea 2
                    expected_channels = self._pipeline.vae.config.z_dim
                elif hasattr(self._pipeline.vae.config, 'in_channels'):
                    expected_channels = self._pipeline.vae.config.in_channels
            family = self.model_type_string

        for i, tensor in enumerate(tensors):
            if len(tensor.shape) not in (3, 4):
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Invalid shape for {family} latents tensor at index {i}. '
                    f'Expected 3D [C, H, W] or 4D [B, C, H, W] tensor, '
                    f'but got shape {tensor.shape}'
                )
            channels = tensor.shape[-3]
            if channels != expected_channels:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Invalid number of channels in {family} latents tensor at index {i}. '
                    f'Expected {expected_channels} channels, '
                    f'but got {channels} channels instead. Shape: {tensor.shape}'
                )

    @staticmethod
    def _validate_images_all_same_size(title, images):
        first_image_size = images[0].size
        # Check if all control images have the same size
        for img in images[1:]:
            if img.size != first_image_size:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f"All {title} must have the same dimension.")

    def _resize_images_to_user_dimensions(
            self,
            images: _types.Images,
            user_args: _arguments.GenerationArguments,
            *,
            per_image_target: bool = False,
            convert_rgb: bool = True
    ) -> list[PIL.Image.Image]:
        """
        Resize images to user-specified width and height using dgenerate's image resize utility.

        :param images: List of PIL Images to resize
        :param user_args: _arguments.GenerationArguments containing width and height
        :param per_image_target: When width or height is omitted, size each image
            from its own dimensions. Independent condition references use this.
            Img2img batches still share the first image as the canvas.
        :param convert_rgb: Convert to RGB after resize. Qwen-Image layered keeps
            alpha, so that path leaves the mode alone.
        :return: List of resized PIL Images
        """
        if not images:
            return []

        shared_target = None
        if not per_image_target:
            shared_target = self._calc_image_target_size(images[0], user_args)

        resized_images = []

        for img in images:
            target_size = (
                shared_target if shared_target is not None
                else self._calc_image_target_size(img, user_args))

            align = self._output_align()
            new_size = _image.resize_image_calc(
                old_size=img.size,
                new_size=target_size,
                aspect_correct=user_args.aspect_correct,
                align=align)
            new_size = max(align, new_size[0]), max(align, new_size[1])

            if img.size != new_size:
                img = _image.resize_image(img=img, size=new_size)

            if convert_rgb:
                img = img.convert('RGB')
            resized_images.append(img)

        return resized_images

    @staticmethod
    def _process_ip_adapter_images(images: _types.OptionalImagesSequence):
        """
        Align IP Adapter images by 8
        :param images: sequence of image sequences
        :return: processed array
        """
        if not images:
            return None

        output = []

        for img_s in images:
            processed_images = []

            for img in img_s:

                new_size = _image.resize_image_calc(old_size=img.size, new_size=None, align=8)

                if img.size != new_size:
                    img = _image.resize_image(img=img, size=new_size)

                processed_images.append(img.convert('RGB'))

            output.append(processed_images)

        return output

    @staticmethod
    def _qwen_layered_reference_images(images: _types.Images) -> list[PIL.Image.Image]:
        """
        Qwen-Image layered VAE expects RGBA. Seed loading is RGB, so convert here.
        """
        return [
            _image.to_rgba(img) if isinstance(img, PIL.Image.Image) else img
            for img in images
        ]

    @staticmethod
    def _process_floyd_image(image: _types.ImageOrTensor):
        """
        Align floyd image by 8
        :param image: floyd image (maybe tensor)
        :return: processed image, untouched tensor
        """
        if not isinstance(image, torch.Tensor):
            new_size = _image.resize_image_calc(old_size=image.size, new_size=None, align=8)

            if image.size != new_size:
                return _image.resize_image(image, size=None, align=8)

        return image

    def _apply_inpaint_crop(self,
                            images: list[PIL.Image.Image],
                            masks: list[PIL.Image.Image],
                            control_images: list[PIL.Image.Image] | None,
                            padding: int | tuple[int, int] | tuple[int, int, int, int],
                            decoded_latents: bool,
                            user_args: _arguments.GenerationArguments) \
            -> tuple[
                list[PIL.Image.Image],
                list[PIL.Image.Image],
                list[PIL.Image.Image] | None,
                tuple[int, int, int, int]
            ]:
        """
        Crop images, masks, and control images to mask bounds with padding.
        
        :param images: List of images to crop
        :param masks: List of masks to crop
        :param control_images: Optional list of control images to crop
        :param padding: Padding around mask bounds (left, top, right, bottom)
        :param decoded_latents: Were ``images`` decoded from latents?
        :param user_args: diffusion arguments for reference
        :return: Tuple of (cropped_images, cropped_masks, cropped_control_images, crop_bounds)
        """
        if not masks:
            raise _pipelines.UnsupportedPipelineConfigError(
                "Cannot apply inpaint crop without masks."
            )

        # Calculate bounds for the single mask
        crop_bounds = _image.find_mask_bounds(masks[0], padding)
        if crop_bounds is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                "No white pixels found in mask for inpaint crop."
            )

        cropped_images = [images[0].crop(crop_bounds)]
        cropped_masks = [masks[0].crop(crop_bounds)]

        cropped_control_images = None
        if control_images:
            cropped_control_images = [control_images[0].crop(crop_bounds)]

        # Process decoded images if processors are configured
        # and they were decoded from latents

        # this is here so we can honor processors pre-resize settings
        # the cropped image is what we want to process

        if decoded_latents and user_args.decoded_latents_image_processor_uris:
            cropped_images = self._process_decoded_latents_images(
                cropped_images,
                user_args.decoded_latents_image_processor_uris,
                user_args,
            )

        # Since we only allow single images with inpaint_crop, 
        # we'll always have exactly one set of bounds

        return cropped_images, cropped_masks, cropped_control_images, crop_bounds

    def _paste_inpaint_result(self,
                              original_images: list[PIL.Image.Image],
                              generated_images: list[PIL.Image.Image],
                              crop_bounds: tuple[int, int, int, int],
                              masks: list[PIL.Image.Image] = None,
                              feather: int = None) -> list[PIL.Image.Image]:
        """
        Paste generated images back onto original images at crop bounds.
        
        :param original_images: List of original uncropped images
        :param generated_images: List of generated images to paste
        :param crop_bounds: Bounds where to paste (left, top, right, bottom)
        :param masks: Optional masks for masked pasting
        :param feather: Optional feather value for feathered pasting
        :return: List of images with generated content pasted back
        """
        result_images = []

        for i, generated in enumerate(generated_images):
            # Since inpaint_crop doesn't support batching, map generated images to the single original
            original = original_images[0]
            background_image = original.copy()

            # Use the single crop bounds for all generated images

            # Resize generated image to fit the crop bounds
            crop_size = (crop_bounds[2] - crop_bounds[0], crop_bounds[3] - crop_bounds[1])

            if generated.size != crop_size:
                _messages.debug_log(
                    f'Inpaint crop paste: Resizing generated image {i} from {generated.size} to {crop_size} for bounds {crop_bounds}')
                resampling = _image.best_pil_resampling(generated.size, crop_size)
                generated = generated.resize(crop_size, resampling)

            if feather is not None:
                # Use feathered pasting
                background_image = _image.paste_with_feather(
                    background=background_image,
                    foreground=generated,
                    location=crop_bounds,
                    feather=feather,
                    shape='rectangle'
                )
            elif masks:
                # Use masked pasting (single mask since we don't support batching)
                mask = masks[0]

                # Crop and resize mask to match generated image size
                cropped_mask = mask.crop(crop_bounds)
                if cropped_mask.size != crop_size:
                    mask_resampling = _image.best_pil_resampling(cropped_mask.size, crop_size)
                    cropped_mask = cropped_mask.resize(crop_size, mask_resampling)

                # Convert to grayscale if needed
                if cropped_mask.mode != 'L':
                    cropped_mask = cropped_mask.convert('L')

                background_image.paste(generated, crop_bounds, cropped_mask)
            else:
                # Simple paste without transparency
                background_image.paste(generated, crop_bounds)

            result_images.append(background_image)

        return result_images

    def _set_pipeline_strength(self, user_args: _arguments.GenerationArguments, pipeline_args: dict[str, typing.Any]):
        if user_args.image_seed_strength is None:
            user_args.image_seed_strength = _constants.DEFAULT_IMAGE_SEED_STRENGTH
        strength = float(user_args.image_seed_strength)
        ifs = int(_types.default(user_args.inference_steps, _constants.DEFAULT_FALLBACK_INFERENCE_STEPS))
        # Pipelines keep ``int(steps * strength)`` timesteps. A product below 1,
        # including a one-step run at strength 0.7, keeps none. The denoising
        # loop is skipped and the VAE is handed an empty latent batch.
        if ifs > 0 and strength > 0 and (strength * ifs) < 1.0:
            strength = 1.0 / ifs
            while int(ifs * strength) < 1:
                strength = math.nextafter(strength, math.inf)
            _messages.warning(
                f'image-seed-strength * inference-steps '
                f'was calculated at < 1, image-seed-strength defaulting to (1.0 / inference-steps): {strength}'
            )

        pipeline_args['strength'] = strength

    def _set_pipeline_control_lora_defaults(self, user_args: _arguments.GenerationArguments, pipeline_args: dict[str, typing.Any]):
        control_images = user_args.control_images
        if not control_images:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Must provide a control image when using --control-loras.')
        if len(control_images) != 1:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Control LoRAs use one control image. Several --control-loras share that image.')

        self._validate_images_all_same_size('control guidance images', control_images)
        control_images = self._resize_images_to_user_dimensions(control_images, user_args)
        image_arg_inputs = self._get_pipeline_img2img_inputs(user_args)

        if image_arg_inputs is not None:
            non_latent_input = not _torchutil.is_tensor(image_arg_inputs[0])
            if non_latent_input:
                if image_arg_inputs[0].size != control_images[0].size:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        'Img2Img images and the Control LoRA image must be equal in dimension.')
            elif self.get_decoded_latents_size(image_arg_inputs[0]) != control_images[0].size:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Img2Img latents must decode to the same dimension as the Control LoRA image.')

        self._set_pipe_dimensions(
            None, None, control_images[0].width, control_images[0].height, pipeline_args)

        flux_control = _enums.model_type_is_flux(self._model_type)
        if self._pipeline_type == _enums.PipelineType.TXT2IMG:
            if flux_control:
                pipeline_args['control_image'] = control_images[0]
            else:
                pipeline_args['image'] = control_images
        elif self._pipeline_type in {_enums.PipelineType.IMG2IMG, _enums.PipelineType.INPAINT}:
            pipeline_args['image'] = image_arg_inputs
            pipeline_args['control_image'] = control_images[0] if flux_control else control_images
            self._set_pipeline_strength(user_args, pipeline_args)

        mask_images = user_args.mask_images
        if mask_images is not None:
            self._validate_images_all_same_size('inpaint mask images', mask_images)
            mask_images = self._resize_images_to_user_dimensions(mask_images, user_args)
            pipeline_args['mask_image'] = mask_images

    def _set_pipeline_controlnet_defaults(self, user_args: _arguments.GenerationArguments, pipeline_args: dict[str, typing.Any]):
        control_images = user_args.control_images

        if (_enums.model_type_is_qwen_image(self._model_type)
                and self._pipeline_type == _enums.PipelineType.INPAINT
                and not control_images
                and user_args.images):
            images, _ = self._separate_images_and_tensors(user_args.images)
            self._validate_images_all_same_size('inpaint images', images)
            images = self._resize_images_to_user_dimensions(images, user_args)
            pipeline_args['control_image'] = images[0] if len(images) == 1 else images
            self._set_pipe_dimensions(None, None, images[0].width, images[0].height, pipeline_args)
            if user_args.mask_images:
                masks = self._resize_images_to_user_dimensions(user_args.mask_images, user_args)
                pipeline_args['control_mask'] = masks[0] if len(masks) == 1 else masks
            return

        if not control_images:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Must provide control_images argument when using ControlNet models.')

        # sanity check that control images are the same dimension
        self._validate_images_all_same_size(
            "control guidance images", control_images
        )

        # Resize control images to user-specified dimensions first thing
        control_images = self._resize_images_to_user_dimensions(
            control_images, user_args
        )

        image_arg_inputs = self._get_pipeline_img2img_inputs(user_args)

        if image_arg_inputs is not None:
            non_latent_input = not _torchutil.is_tensor(image_arg_inputs[0])

            if non_latent_input:
                if not image_arg_inputs[0].size == control_images[0].size:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        'Img2Img images and ControlNet images must be equal in dimension.'
                    )
            else:
                if not self.get_decoded_latents_size(image_arg_inputs[0]) == control_images[0].size:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        'Img2Img latents must decode to the same dimension as any provided ControlNet images.'
                    )

        control_images_cnt = len(control_images)
        controlnet_uris_cnt = len(self._controlnet_uris)

        if control_images_cnt != controlnet_uris_cnt:
            # User provided a mismatched number of ControlNet models and control_images, behavior is undefined.
            raise _pipelines.UnsupportedPipelineConfigError(
                f'You specified {control_images_cnt} control guidance images and '
                f'only {controlnet_uris_cnt} ControlNet URIs. The amount of '
                f'control guidance images must be equal to the amount of ControlNet URIs.')
        else:
            # set dimensions to match the control image
            self._set_pipe_dimensions(
                None, None,
                control_images[0].width, control_images[0].height,
                pipeline_args
            )

        sdxl_cn_union = _enums.model_type_is_sdxl_family(self._model_type) and \
                        any(p.mode is not None for p in self._parsed_controlnet_uris)

        if self._pipeline_type == _enums.PipelineType.TXT2IMG:
            if _enums.model_type_is_sd3_family(self._model_type):
                # Handle SD3 model specifics for control images
                pipeline_args['control_image'] = self._sd3_force_control_to_a16(
                    pipeline_args, control_images
                )
            elif (_enums.model_type_is_flux_family(self._model_type)
                  or _enums.model_type_is_z_image(self._model_type)
                  or _enums.model_type_is_qwen_image(self._model_type)
                  or _enums.model_type_is_hydit(self._model_type)):
                # HunyuanDiT ControlNet takes control_image, not image.
                pipeline_args['control_image'] = control_images
            elif sdxl_cn_union:
                # controlnet union pipeline does not use "image"
                # it also destructively modifies
                # this input value if it is a list for
                # whatever reason
                pipeline_args['control_image'] = list(control_images)
            else:
                pipeline_args['image'] = control_images
        elif self._pipeline_type in {_enums.PipelineType.IMG2IMG, _enums.PipelineType.INPAINT}:
            pipeline_args['image'] = image_arg_inputs
            pipeline_args['control_image'] = control_images if not sdxl_cn_union else list(control_images)
            self._set_pipeline_strength(user_args, pipeline_args)

        mask_images = user_args.mask_images
        if mask_images is not None:
            # Resize mask images to user-specified dimensions (includes RGB conversion)
            self._validate_images_all_same_size("inpaint mask images", mask_images)
            mask_images = self._resize_images_to_user_dimensions(mask_images, user_args)
            pipeline_args['mask_image'] = mask_images
            if _enums.model_type_is_qwen_image(self._model_type):
                pipeline_args['control_mask'] = mask_images[0] if len(mask_images) == 1 else mask_images

    def _set_pipeline_t2iadapter_defaults(self, user_args: _arguments.GenerationArguments, pipeline_args: dict[str, typing.Any]):
        adapter_control_images = list(user_args.control_images)

        if not adapter_control_images:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Must provide control_images argument when using T2IAdapter models.')

        control_images_cnt = len(adapter_control_images)
        t2i_adapter_uris_cnt = len(self._t2i_adapter_uris)

        if control_images_cnt != t2i_adapter_uris_cnt:
            # User provided a mismatched number of T2IAdapter models and control_images, behavior is undefined.
            raise _pipelines.UnsupportedPipelineConfigError(
                f'You specified {control_images_cnt} control guidance images and '
                f'only {t2i_adapter_uris_cnt} T2IAdapter URIs. The amount of '
                f'control guidance images must be equal to the amount of T2IAdapter URIs.')

        first_control_image_size = adapter_control_images[0].size

        # Check if all control images have the same size
        for img in adapter_control_images[1:]:
            if img.size != first_control_image_size:
                raise _pipelines.UnsupportedPipelineConfigError(
                    "All control guidance images must have the same dimension.")

        # Resize control images to user-specified dimensions first thing
        self._validate_images_all_same_size("T2I adapter control images", adapter_control_images)
        adapter_control_images = self._resize_images_to_user_dimensions(adapter_control_images, user_args)

        if not _image.is_aligned(first_control_image_size, 16):
            # noinspection PyTypeChecker
            new_size: tuple[int, int] = _image.align_by(first_control_image_size, 16)
            _messages.warning(
                f'T2I Adapter control image(s) of size {first_control_image_size} being forcefully '
                f'aligned by 16 to {new_size} to prevent errors.'
            )

            for idx, img in enumerate(adapter_control_images):
                adapter_control_images[idx] = _image.resize_image(img, new_size)

        if _enums.model_type_is_sdxl_family(self.model_type) and user_args.sdxl_t2i_adapter_factor is not None:
            pipeline_args['adapter_conditioning_factor'] = user_args.sdxl_t2i_adapter_factor

        self._set_pipe_dimensions(
            None, None,
            adapter_control_images[0].width, adapter_control_images[0].height,
            pipeline_args
        )

        if self._pipeline_type == _enums.PipelineType.TXT2IMG:
            pipeline_args['image'] = adapter_control_images
        else:
            raise _pipelines.UnsupportedPipelineConfigError(
                'T2IAdapter models only work in txt2img mode.'
            )

    def _get_pipeline_img2img_inputs(self, user_args: _arguments.GenerationArguments):
        # Separate images and tensors but skip validation initially
        images, img2img_latents = self._separate_images_and_tensors(user_args.images)

        # Don't allow mixing images and tensors in the same input
        if images and img2img_latents:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Cannot mix PIL Images and latents tensors in img2img inputs. '
                f'All inputs must be either images or latents tensors, not both.'
            )

        # Process input tensors
        if img2img_latents:
            img2img_latents = self._process_input_latents(
                "img2img", img2img_latents, user_args.img2img_latents_processors
            )

        # Resize input images to user-specified dimensions first thing
        if images:
            # Stable Cascade and Qwen-Image edit-plus accept mixed sizes.
            # Edit-inpaint still checks image vs mask below.
            if not (_enums.model_type_is_s_cascade_family(self._model_type)
                    or _enums.model_type_is_qwen_image_edit(self._model_type)):
                self._validate_images_all_same_size('img2img images', images)
            if not _enums.model_type_is_s_cascade_family(self._model_type):
                images = self._resize_images_to_user_dimensions(images, user_args)

        if not _enums.model_type_is_upscaler_x2(self._model_type) and \
                hasattr(self._pipeline, 'vae') and self._pipeline.vae is not None:
            # we need to decode the latents into an image using the VAE for
            # the best img2img result, passing already denoised latents
            # in does not make sense to the receiving UNet/Transformer
            # except in the case of the X2 latent upscaler, which can
            # work with the already denoised latents
            if img2img_latents and not (
                    _denoise_range_mod.supports_native_denoising_start(self._pipeline.__class__)
                    and user_args.denoising_start is not None
                    and user_args.denoising_start > 0.0
            ):
                # External latents are stored unpacked/spatial for all supported
                # families; decode_latents expects that layout.
                img2img_latents = self._stack_latents(img2img_latents)

                images = self.decode_latents(img2img_latents)
                # Process decoded images if processors are configured (handles pre-resize, resize, post-resize)
                images = self._process_decoded_latents_images(
                    images, user_args.decoded_latents_image_processor_uris, user_args
                )
                img2img_latents = None

        # Use the final result (tensors or images)
        if img2img_latents:
            inputs = img2img_latents
        else:
            inputs = images

        return inputs

    def _decode_reference_image_tensors(self, user_args: _arguments.GenerationArguments):
        """
        Decode tensor condition images with the VAE.

        Condition-image model types store an unmasked seed on
        ``reference_images``. Those tensors never pass through
        :meth:`_get_pipeline_img2img_inputs`, so they are decoded here.
        """
        references = user_args.reference_images
        if not references or not any(_torchutil.is_tensor(item) for item in references):
            return

        if _enums.model_type_is_qwen_image_layered(self._model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                'Qwen-Image Layered does not support accepting latents as input.')

        images, tensors = self._separate_images_and_tensors(references)
        if images and tensors:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cannot mix PIL Images and latents tensors in condition image inputs. '
                'All inputs must be either images or latents tensors, not both.')

        if not hasattr(self._pipeline, 'vae') or self._pipeline.vae is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cannot decode tensor condition images because the pipeline does not have a VAE. '
                'Use images instead.')

        decoded = self.decode_latents(self._stack_latents(tensors))
        if user_args.decoded_latents_image_processor_uris:
            decoded = self._process_decoded_latents_images(
                decoded, user_args.decoded_latents_image_processor_uris, user_args)
        user_args.reference_images = decoded

    def _promote_condition_seed_images(self, user_args: _arguments.GenerationArguments):
        """Treat unmasked ``images`` as condition references for library callers.

        The CLI copies those seeds onto ``reference_images``. Direct
        ``PipelineWrapper(...)(images=[seed])`` does the same when
        ``reference_images`` is unset. Masked seeds and ADetailer stay on
        ``images``. HunyuanImage refiner already accepts either field.
        """
        if not _enums.model_type_image_is_condition(self._model_type):
            return
        if user_args.mask_images is not None or self._parsed_adetailer_detector_uris:
            return
        if user_args.images and not user_args.reference_images:
            user_args.reference_images = list(user_args.images)
            user_args.images = None

    def _resize_condition_reference_images(self, user_args: _arguments.GenerationArguments):
        """Resize condition ``reference_images`` the way seed images are resized.

        The CLI resizes seed images before they reach the wrapper. Library
        callers skip that path, so the wrapper applies the same resize here.
        Stable Cascade and MiniMax-H3-Image keep the incoming size, matching
        the CLI. Independent references keep their own sizes unless the user
        set width and height. Qwen-Image layered keeps RGBA.
        """
        references = user_args.reference_images
        if not references:
            return
        if any(_torchutil.is_tensor(item) for item in references):
            return
        if (_enums.model_type_is_s_cascade_family(self._model_type)
                or _enums.model_type_is_minimax_h3_image(self._model_type)):
            return
        images = [
            item for item in references
            if isinstance(item, PIL.Image.Image)
        ]
        if len(images) != len(references):
            return
        independent = _enums.model_type_seed_images_may_differ(self._model_type)
        if not independent:
            self._validate_images_all_same_size('condition reference images', images)
        # Independent references keep their own sizes unless --output-size set
        # width and height. Qwen-Image layered keeps RGBA for the layered VAE.
        user_args.reference_images = self._resize_images_to_user_dimensions(
            images, user_args,
            per_image_target=independent,
            convert_rgb=not _enums.model_type_is_qwen_image_layered(self._model_type))

    # noinspection PyMethodMayBeStatic
    def _output_align(self) -> int:
        """
        Pixel alignment for ``--output-size`` and for seed, mask, and control images.

        Stable Cascade requires 128-pixel alignment for its output size. Its
        seed images are an image prompt, so they are not resized to this.
        Stable Diffusion 3 and packed-flow image models require 16-pixel
        alignment, except Qwen-Image 2.1, whose 16x VAE requires 32-pixel
        alignment. Other image models use the standard 8-pixel VAE alignment.
        Video models handle their model-specific size requirements in their
        pipeline implementations.
        """
        if _enums.model_type_is_s_cascade_family(self._model_type):
            return 128
        if _enums.model_type_is_sd3_family(self._model_type):
            return 16
        if _enums.model_type_is_qwen_image_21(self._model_type):
            return 32
        if _enums.model_type_is_hyimage_21_family(self._model_type):
            return 32
        if _enums.model_type_is_minimax_h3_image(self._model_type):
            return 32
        if _enums.model_type_is_hydit(self._model_type):
            return 16
        if _enums.model_type_is_flow_image_family(self._model_type):
            return 16
        return 8

    @staticmethod
    def _resolve_pipeline_type(args: _arguments.GenerationArguments,
                               model_type: _enums.ModelType,
                               adetailer_detector_uris: _types.OptionalUris) -> _enums.PipelineType:
        pipeline_type = args.determine_pipeline_type()
        condition = (
            args.mask_images is None
            and not adetailer_detector_uris
            and _enums.model_type_image_is_condition(model_type))
        # Kandinsky editing has no strength, so the seed is stored as a
        # reference image. The checkpoint still has to load the image-to-image
        # pipeline; the text-to-image class builds a different visual token.
        if (_enums.model_type_is_kandinsky5_image(model_type)
                and condition
                and (args.images is not None or args.reference_images)):
            return _enums.PipelineType.IMG2IMG
        if (args.images is not None
                and condition
                and not _enums.model_type_is_kandinsky5_image(model_type)):
            return _enums.PipelineType.TXT2IMG
        return pipeline_type

    def _aligned_user_dimensions(
            self,
            width: int | None,
            height: int | None,
            mode: str) -> tuple[int | None, int | None]:
        """
        Round the user width and height down to :py:meth:`_output_align`.

        A side smaller than the alignment becomes the alignment. A warning
        is issued when either side changes. The command line already
        rejects sizes not aligned by 8, so this forcing only applies to
        larger model alignments or to direct API use.

        :param width: user width, or ``None``
        :param height: user height, or ``None``
        :param mode: generation mode named in the warning, such as ``txt2img``
        :return: ``(width, height)``, ``None`` sides stay ``None``
        """
        align = self._output_align()

        if height is not None:
            user_height = max(
                align, height - (height % align))
        else:
            user_height = None

        if width is not None:
            user_width = max(
                align, width - (width % align))
        else:
            user_width = None

        if user_width != width or user_height != height:
            _messages.warning(
                f'Forcing {mode} output size from '
                f'{width}x{height} to {user_width}x{user_height} '
                f'(aligned by {align}).')

        return user_width, user_height

    def _set_pipe_dimensions(
            self,
            user_width: int | None,
            user_height: int | None,
            inference_width: int | None,
            inference_height: int | None,
            pipeline_args: dict | None = None
    ):
        width = user_width if user_width is not None else inference_width
        height = user_height if user_height is not None else inference_height

        self._inference_width = width
        self._inference_height = height

        if pipeline_args is not None:
            pipeline_args['width'] = width
            pipeline_args['height'] = height

    # noinspection PyUnresolvedReferences,PyTypeChecker
    def _set_pipeline_img2img_defaults(self, user_args: _arguments.GenerationArguments, pipeline_args: dict[str, typing.Any]):
        user_width, user_height = self._aligned_user_dimensions(
            user_args.width, user_args.height, 'img2img')
        image_arg_inputs = self._get_pipeline_img2img_inputs(user_args)
        non_latent_input = not _torchutil.is_tensor(image_arg_inputs[0])

        # Calculate dimensions once for reuse
        if not non_latent_input:
            inference_width, inference_height = self.get_decoded_latents_size(image_arg_inputs[0])
        else:
            inference_width, inference_height = image_arg_inputs[0].width, image_arg_inputs[0].height

        # Handle special model type configurations
        floyd_og_image_needed = (self._pipeline_type == _enums.PipelineType.INPAINT and
                                 _enums.model_type_is_floyd_ifs_family(self._model_type)
                                 ) or (_enums.model_type_is_ifs_img2img(self._model_type))

        if floyd_og_image_needed:
            if user_args.floyd_image is None:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'must specify "floyd_image" to disambiguate this operation, '
                    '"floyd_image" being the output of a previous floyd stage.')
            pipeline_args['original_image'] = image_arg_inputs
            pipeline_args['image'] = user_args.floyd_image
            self._set_pipe_dimensions(
                user_width, user_height,
                inference_width, inference_height
            )

        elif _enums.model_type_is_s_cascade(self._model_type):
            pipeline_args['images'] = image_arg_inputs
            # Stable cascade output dimension will not be based on the image input for img2img
            self._set_pipe_dimensions(
                user_width, user_height,
                _constants.DEFAULT_S_CASCADE_OUTPUT_WIDTH, _constants.DEFAULT_S_CASCADE_OUTPUT_HEIGHT
            )
        else:
            pipeline_args['image'] = image_arg_inputs
            # Set dimensions for general img2img case - will be used unless overridden later
            self._set_pipe_dimensions(
                user_width, user_height,
                inference_width, inference_height
            )

        # Handle model-specific settings
        def check_no_image_seed_strength():
            if user_args.image_seed_strength is not None:
                _messages.warning(
                    f'image_seed_strength is not supported by model_type '
                    f'"{_enums.get_model_type_string(self._model_type)}" in '
                    f'mode "{self._pipeline_type.name}" and is being ignored.'
                )

        def use_noise(default):
            if user_args.upscaler_noise_level is None:
                user_args.upscaler_noise_level = default
            pipeline_args['noise_level'] = int(user_args.upscaler_noise_level)

        def is_sd3_or_flux():
            return _enums.model_type_is_sd3_family(self._model_type) or _enums.model_type_is_flux_family(self._model_type)

        if _enums.model_type_is_upscaler_family(self._model_type):
            if _enums.model_type_is_upscaler_x4(self._model_type):
                use_noise(_constants.DEFAULT_X4_UPSCALER_NOISE_LEVEL)
            check_no_image_seed_strength()
        elif (_enums.model_type_is_flux_fill(self._model_type)
              or _enums.model_type_is_flux_kontext(self._model_type)
              or _enums.model_type_is_kandinsky5_image(self._model_type)):
            check_no_image_seed_strength()
        elif _enums.model_type_is_ifs(self._model_type):
            if self._pipeline_type != _enums.PipelineType.INPAINT:
                use_noise(_constants.DEFAULT_FLOYD_SUPERRESOLUTION_NOISE_LEVEL)
                check_no_image_seed_strength()
            else:
                use_noise(_constants.DEFAULT_FLOYD_SUPERRESOLUTION_INPAINT_NOISE_LEVEL)
                self._set_pipeline_strength(user_args, pipeline_args)
        elif _enums.model_type_is_ifs_img2img(self._model_type):
            use_noise(_constants.DEFAULT_FLOYD_SUPERRESOLUTION_IMG2IMG_NOISE_LEVEL)
            self._set_pipeline_strength(user_args, pipeline_args)
        elif not _enums.model_type_is_pix2pix_family(self._model_type) and not _enums.model_type_is_s_cascade(self._model_type):
            self._set_pipeline_strength(user_args, pipeline_args)
        else:
            check_no_image_seed_strength()

        # Handle mask images
        mask_images = user_args.mask_images
        if mask_images is not None:
            self._validate_images_all_same_size('inpaint mask images', mask_images)
            mask_images = self._resize_images_to_user_dimensions(mask_images, user_args)

            images_size = (inference_width, inference_height)
            if mask_images[0].size != images_size:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Image seed img2img images and inpaint masks must '
                    f'have the same dimension, got: {images_size}, '
                    f'and {mask_images[0].size} respectively.'
                )

            pipeline_args['mask_image'] = mask_images

            if not (_enums.model_type_is_floyd_family(self._model_type) or is_sd3_or_flux()):
                # Override dimensions for masked models
                self._set_pipe_dimensions(
                    user_width, user_height,
                    inference_width, inference_height,
                    pipeline_args
                )

        # Handle adetailer (auto-generated masks)
        if self._parsed_adetailer_detector_uris:
            if not is_sd3_or_flux():
                # Override dimensions for adetailer
                self._set_pipe_dimensions(
                    user_width, user_height,
                    inference_width, inference_height,
                    pipeline_args
                )

        # Handle specific model types that need special dimension handling
        if _enums.model_type_is_sdxl_pix2pix(self._model_type):
            self._set_pipe_dimensions(
                user_width, user_height,
                inference_width, inference_height,
                pipeline_args
            )
        elif _enums.model_type_is_upscaler_x2(self._model_type):
            image_arg_inputs = list(image_arg_inputs)
            pipeline_args['image'] = image_arg_inputs

            if non_latent_input:
                aligned_sizes = []
                for idx, image in enumerate(image_arg_inputs):
                    if not _image.is_aligned(image.size, 64):
                        size = _image.align_by(image.size, 64)
                        aligned_sizes.append(f'{image.size} to {size}')
                        image_arg_inputs[idx] = _image.resize_image(image, size)
                if aligned_sizes:
                    _messages.warning(
                        'Force-aligning X2 upscaler input image sizes to 64 pixels: '
                        f'{", ".join(aligned_sizes)}.')

            self._set_pipe_dimensions(
                None, None,
                image_arg_inputs[0].width, image_arg_inputs[0].height
            )

        elif _enums.model_type_is_s_cascade(self._model_type):
            # Override with cascade defaults and set both pipeline and inference dimensions
            cascade_width = _types.default(user_width, _constants.DEFAULT_S_CASCADE_OUTPUT_WIDTH)
            cascade_height = _types.default(user_height, _constants.DEFAULT_S_CASCADE_OUTPUT_HEIGHT)

            self._set_pipe_dimensions(
                None, None,
                cascade_width, cascade_height,
                pipeline_args
            )

        elif is_sd3_or_flux():
            if _enums.model_type_is_sd3_family(self._model_type):
                image_arg_inputs = list(image_arg_inputs)
                pipeline_args['image'] = image_arg_inputs
                aligned_sizes = []

                if non_latent_input:
                    for idx, image in enumerate(image_arg_inputs):
                        if not _image.is_aligned(image.size, 16):
                            size = _image.align_by(image.size, 16)
                            aligned_sizes.append(f'image {image.size} to {size}')
                            image_arg_inputs[idx] = _image.resize_image(image, size)

                    inference_width = image_arg_inputs[0].width
                    inference_height = image_arg_inputs[0].height

                if mask_images:
                    mask_images = list(mask_images)
                    pipeline_args['mask_image'] = mask_images

                    for idx, image in enumerate(mask_images):
                        if not _image.is_aligned(image.size, 16):
                            size = _image.align_by(image.size, 16)
                            aligned_sizes.append(f'mask {image.size} to {size}')
                            mask_images[idx] = _image.resize_image(image, size)

                    inference_width = mask_images[0].width
                    inference_height = mask_images[0].height

                if aligned_sizes:
                    _messages.warning(
                        'Force-aligning SD3 input sizes to 16 pixels: '
                        f'{", ".join(aligned_sizes)}.')

            self._set_pipe_dimensions(
                None, None,
                inference_width, inference_height,
                pipeline_args
            )


    def _set_pipeline_txt2img_defaults(self, user_args: _arguments.GenerationArguments, pipeline_args: dict[str, typing.Any]):

        width, height = self._aligned_user_dimensions(
            user_args.width, user_args.height, 'txt2img')

        if _enums.model_type_is_sdxl_family(self._model_type):
            self._inference_height = _types.default(height, _constants.DEFAULT_SDXL_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_SDXL_OUTPUT_WIDTH)
        elif _enums.model_type_is_kolors(self._model_type):
            self._inference_height = _types.default(height, _constants.DEFAULT_KOLORS_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_KOLORS_OUTPUT_WIDTH)
        elif _enums.model_type_is_hydit(self._model_type):
            self._inference_height = _types.default(height, _constants.DEFAULT_HYDIT_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_HYDIT_OUTPUT_WIDTH)
        elif _enums.model_type_is_hyimage_21_family(self._model_type):
            self._inference_height = _types.default(height, _constants.DEFAULT_HYIMAGE21_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_HYIMAGE21_OUTPUT_WIDTH)
        elif _enums.model_type_is_minimax_h3_image(self._model_type):
            self._inference_height = _types.default(
                height, _constants.DEFAULT_MINIMAX_H3_IMAGE_OUTPUT_HEIGHT)
            self._inference_width = _types.default(
                width, _constants.DEFAULT_MINIMAX_H3_IMAGE_OUTPUT_WIDTH)
        elif _enums.model_type_is_floyd_if(self._model_type):
            self._inference_height = _types.default(height, _constants.DEFAULT_FLOYD_IF_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_FLOYD_IF_OUTPUT_WIDTH)
        elif _enums.model_type_is_s_cascade(self._model_type):
            self._inference_height = _types.default(height, _constants.DEFAULT_S_CASCADE_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_S_CASCADE_OUTPUT_WIDTH)
        elif _enums.model_type_is_sd3(self._model_type):
            self._inference_height = _types.default(height, _constants.DEFAULT_SD3_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_SD3_OUTPUT_WIDTH)
        elif (_enums.model_type_is_flux_family(self._model_type)
              or _enums.model_type_is_flow_image_family(self._model_type)):
            self._inference_height = _types.default(height, _constants.DEFAULT_FLUX_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_FLUX_OUTPUT_WIDTH)
        else:
            self._inference_height = _types.default(height, _constants.DEFAULT_OUTPUT_HEIGHT)
            self._inference_width = _types.default(width, _constants.DEFAULT_OUTPUT_WIDTH)

        self._set_pipe_dimensions(
            None, None,
            self._inference_width, self._inference_height,
            pipeline_args
        )

    def _delegated_padding_mask_crop(self, user_args: _arguments.GenerationArguments) -> int | None:
        """
        Klein and Qwen inpaint accept one padding integer as ``padding_mask_crop``.

        Feathering, masked paste, and a two- or four-sided padding stay on
        dgenerate's crop, because that pipeline argument cannot express them.
        """
        if not user_args.inpaint_crop:
            return None
        if user_args.inpaint_crop_feather is not None or user_args.inpaint_crop_masked:
            return None
        if self._pipeline is None:
            return None
        if 'padding_mask_crop' not in inspect.signature(self._pipeline.__call__).parameters:
            return None
        padding = user_args.inpaint_crop_padding
        if padding is None:
            padding = _constants.DEFAULT_INPAINT_CROP_PADDING
        if isinstance(padding, int):
            return padding
        return None

    def _set_accepted_call_argument(self, pipeline_args, name, value, message):
        if value is None:
            return
        if name not in self._call_argument_names(self._pipeline):
            raise _pipelines.UnsupportedPipelineConfigError(message)
        pipeline_args[name] = value

    @staticmethod
    def _call_argument_names(pipeline) -> set[str]:
        """Named arguments a pipeline call accepts.

        A modular pipeline takes block inputs, such as ``sigmas``, through ``**kwargs``.
        """
        call = pipeline.__call__
        # Diffusers pipelines wrap __call__ with torch.no_grad(); custom overrides may not.
        func = getattr(call, '__wrapped__', None) or call
        spec = inspect.getfullargspec(func)
        names = set(spec.args) | set(spec.kwonlyargs)
        if isinstance(pipeline, diffusers.ModularPipeline):
            names.update(
                param.name for param in getattr(pipeline.blocks, 'inputs', None) or ()
                if param.name)
        return names

    def _prepare_inpaint_crop(self, user_args: _arguments.GenerationArguments):
        """
        Handle inpaint crop preparation including validation and tensor decoding.
        
        :param user_args: user arguments to validate and potentially modify
        """
        # Automatically enable inpaint crop if padding, feathering, or masking is specified
        if not user_args.inpaint_crop and (
                user_args.inpaint_crop_padding is not None or user_args.inpaint_crop_feather is not None or user_args.inpaint_crop_masked):
            user_args.inpaint_crop = True

        delegated = self._delegated_padding_mask_crop(user_args)
        if delegated is not None:
            # The pipeline crops and pastes. Doing it here as well would crop twice.
            self._padding_mask_crop = delegated
            user_args.inpaint_crop = False
            return

        if not user_args.inpaint_crop:
            return

        if not user_args.aspect_correct:
            raise _pipelines.UnsupportedPipelineConfigError(
                'aspect_correct=False is not compatible with inpaint_crop=True.'
            )

        # Validate that inpaint crop has required inputs
        if user_args.images is None or len(user_args.images) == 0:
            raise _pipelines.UnsupportedPipelineConfigError(
                "inpaint_crop requires images to be provided."
            )

        if user_args.mask_images is None or len(user_args.mask_images) == 0:
            raise _pipelines.UnsupportedPipelineConfigError(
                "inpaint_crop requires mask_images to be provided."
            )

        # Check that we're not outputting latents  
        if user_args.output_latents:
            raise _pipelines.UnsupportedPipelineConfigError(
                "inpaint_crop is not supported when outputting latents, only images are supported."
            )

        # Disallow batching multiple different images with inpaint_crop
        # (batch_size > 1 is OK for generating variations of a single crop)
        if len(user_args.images) > 1 or len(user_args.mask_images) > 1:
            raise _pipelines.UnsupportedPipelineConfigError(
                "inpaint_crop cannot be used with multiple input images. "
                "Each image/mask pair should be processed individually for optimal cropping. "
                "Consider processing one image at a time or disable inpaint_crop for batch processing. "
                "Note: batch_size > 1 is supported for generating multiple variations of a single crop."
            )

        decoded_latents = False
        # If images are tensors (latents), decode them with the VAE first
        if not isinstance(user_args.images[0], PIL.Image.Image):
            _messages.debug_log('Inpaint crop: decoding tensor inputs with VAE...')

            # Check that we have a VAE for decoding
            if not hasattr(self._pipeline, 'vae') or self._pipeline.vae is None:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Cannot decode tensor inputs for inpaint_crop as the pipeline does not have a VAE. '
                    'Use images instead.'
                )

            # External latents are stored unpacked/spatial; decode expects that.
            latents = self._stack_latents(user_args.images)

            # Decode the latents to PIL Images
            user_args.images = self.decode_latents(latents)

            decoded_latents = True

        # Apply the actual inpaint crop if we get here
        _messages.debug_log('Applying inpaint crop...')

        # Store references to original images before cropping
        original_images = list(user_args.images)
        original_masks = list(user_args.mask_images)
        original_control_images = list(user_args.control_images) if user_args.control_images else None

        # Get padding from user args or use default, normalize to (left, top, right, bottom)
        if user_args.inpaint_crop_padding is not None:
            raw_padding = user_args.inpaint_crop_padding
            if isinstance(raw_padding, int):
                # Same padding on all sides
                padding = (raw_padding, raw_padding, raw_padding, raw_padding)
            elif isinstance(raw_padding, tuple) and len(raw_padding) == 2:
                # (horizontal, vertical) padding
                padding = (raw_padding[0], raw_padding[1], raw_padding[0], raw_padding[1])
            elif isinstance(raw_padding, tuple) and len(raw_padding) == 4:
                # (left, top, right, bottom) padding
                padding = raw_padding
            else:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f"Invalid inpaint_crop_padding format: {raw_padding}. "
                    f"Expected int, tuple[int, int], or tuple[int, int, int, int]")
        else:
            # Default padding on all sides
            padding = _constants.DEFAULT_INPAINT_CROP_PADDING

        # Apply crop to get the cropped area
        (cropped_images,
         cropped_masks,
         cropped_control_images,
         crop_bounds) = self._apply_inpaint_crop(
            images=original_images,
            masks=original_masks,
            control_images=original_control_images,
            padding=padding,
            decoded_latents=decoded_latents,
            user_args=user_args
        )

        # Store crop info for later pasting
        crop_info = _InpaintCropInfo(
            original_images=original_images,
            original_masks=original_masks,
            crop_bounds=crop_bounds,
            use_masked=user_args.inpaint_crop_masked,
            feather=user_args.inpaint_crop_feather
        )
        self._inpaint_crop_info = crop_info

        # Replace user_args with cropped images so all downstream logic handles them transparently
        user_args.images = cropped_images
        user_args.mask_images = cropped_masks
        if cropped_control_images is not None:
            user_args.control_images = cropped_control_images

        _messages.debug_log(
            f'Inpaint crop applied: {original_images[0].size if original_images else None} -> crop bounds {crop_bounds}')

    def _get_pipeline_defaults(self, user_args: _arguments.GenerationArguments):
        """
        Build kwargs for a diffusers pipeline call from ``user_args``.

        After the pipeline is loaded, resolves omitted guidance and step counts
        on ``user_args`` (see :func:`_resolve_omitted_sampling`), then sets
        universal keys such as ``guidance_scale`` and ``num_inference_steps``.

        :param user_args: user arguments to the pipeline wrapper
        :return: kwargs dictionary
        """

        self._inference_width = None
        self._inference_height = None

        if user_args.image_seed_strength is not None and not user_args.images:
            raise _pipelines.UnsupportedPipelineConfigError(
                'image_seed_strength requires an input image.')

        # Library callers may pass condition seeds on images. Promote those
        # onto reference_images before decode, crop, or resize.
        self._promote_condition_seed_images(user_args)

        # Condition-image models store the seed on reference_images. Decode
        # tensor seeds before crop, resize, or the pipeline call sees them.
        self._decode_reference_image_tensors(user_args)
        self._resize_condition_reference_images(user_args)

        # Apply inpaint crop if enabled and we have the necessary inputs
        # This must happen first so all downstream methods work with cropped images
        self._prepare_inpaint_crop(user_args)

        _resolve_omitted_sampling(user_args, self._model_type, self._pipeline)

        pipeline_args: dict[str, typing.Any] = dict()

        pipeline_args['guidance_scale'] = float(user_args.guidance_scale)
        pipeline_args['num_inference_steps'] = int(user_args.inference_steps)

        call_eta = getattr(getattr(self._pipeline, 'scheduler', None), '_dgenerate_call_eta', None)
        if call_eta is not None:
            call = self._pipeline.__call__
            func = getattr(call, '__wrapped__', None) or call
            if 'eta' in inspect.getfullargspec(func).args:
                pipeline_args['eta'] = call_eta

        # Create generator once and reuse it throughout
        pipeline_args['generator'] = torch.Generator(device=self._device).manual_seed(
            _types.default(user_args.seed, _constants.DEFAULT_SEED))

        if self._control_lora_uris:
            self._set_pipeline_control_lora_defaults(user_args, pipeline_args)
        elif self._controlnet_uris:
            self._set_pipeline_controlnet_defaults(user_args, pipeline_args)
        elif self._t2i_adapter_uris:
            self._set_pipeline_t2iadapter_defaults(user_args, pipeline_args)
        elif user_args.images is not None:
            if (_enums.model_type_image_is_condition(self._model_type)
                    and not _enums.model_type_is_kandinsky5_image(self._model_type)
                    and user_args.mask_images is None
                    and not self._parsed_adetailer_detector_uris):
                self._set_pipeline_txt2img_defaults(user_args, pipeline_args)
            else:
                self._set_pipeline_img2img_defaults(user_args, pipeline_args)
        else:
            self._set_pipeline_txt2img_defaults(user_args, pipeline_args)

        if user_args.latents:
            # this uses 'width' and 'height' from pipeline_args as input
            pipeline_args['latents'] = self._process_raw_input_latents(user_args, pipeline_args)

        if user_args.ip_adapter_images:
            user_args.ip_adapter_images = self._process_ip_adapter_images(user_args.ip_adapter_images)

        if user_args.floyd_image is not None:
            user_args.floyd_image = self._process_floyd_image(user_args.floyd_image)

        return pipeline_args

    def _process_raw_input_latents(self, user_args: _arguments.GenerationArguments,
                                   pipeline_args: dict[str, typing.Any]) -> torch.Tensor:
        """
        Process and validate incoming raw / noisy latents from ``latents``

        :param user_args: Diffusion arguments
        :return: Batched latents tensor
        """
        latents = self._process_input_latents("raw", user_args.latents, user_args.latents_processors)
        latents = self._stack_latents(latents)
        decoded_latents_size = self.get_decoded_latents_size(latents)

        expected_width = pipeline_args.get('width', None)
        expected_height = pipeline_args.get('height', None)

        if user_args.images:
            if not _torchutil.is_tensor(user_args.images[0]):
                expected_width, expected_height = _image.resize_image_calc(
                    user_args.images[0].size,
                    self._calc_image_target_size(user_args.images[0], user_args),
                    aspect_correct=user_args.aspect_correct,
                    align=self._output_align()
                )
            else:
                expected_width, expected_height = self.get_decoded_latents_size(user_args.images[0])

        output_size_expected = (expected_width, expected_height)
        if output_size_expected != decoded_latents_size:
            raise _pipelines.UnsupportedPipelineConfigError(
                f"Render width / height not compatible with "
                f"given raw latents, output size: {_textprocessing.format_size(output_size_expected)}, "
                f"latents decoded size: {_textprocessing.format_size(decoded_latents_size)}. This can "
                f"be caused by an explicitly set width / height that is incorrect for the incoming raw "
                f"latents, or a missmatch in the size of incoming img2img images / latents with the "
                f"raw latents."
            )

        # Store dimensions for optimizations
        self._inference_width = expected_width
        self._inference_height = expected_height

        if latents.dtype != self._pipeline.dtype:
            _messages.debug_log(
                f'Casting incoming raw latents from: {latents.dtype}, to: {self._pipeline.dtype}'
            )
            latents = latents.to(self._device, dtype=self._pipeline.dtype)
        else:
            latents = latents.to(self._device)

        return self._repack_input_latents(latents)

    @staticmethod
    def _stack_latents(latents):
        if latents[0].ndim == 4:
            # List of [B, C, H, W] tensors - concatenate along batch dimension
            latents = torch.cat(list(latents), dim=0)  # [total_B, C, H, W]
        elif latents[0].ndim == 3:
            # List of [C, H, W] tensors - stack to create batch dimension
            latents = torch.stack(list(latents), dim=0)  # [num_tensors, C, H, W]
        else:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Unsupported latents shape: {latents[0].shape}')
        return latents

    @staticmethod
    def _sd3_force_control_to_a16(args, control_images):
        processed_control_images = list(control_images)
        aligned_sizes = []
        for idx, img in enumerate(processed_control_images):

            if not _image.is_aligned(img.size, 16):
                # noinspection PyTypeChecker
                size: tuple[int, int] = _image.align_by(img.size, 16)
                aligned_sizes.append(f'{img.size} to {size}')

                args['width'] = size[0]
                args['height'] = size[1]

                processed_control_images[idx] = _image.resize_image(img, size)

        if aligned_sizes:
            _messages.warning(
                'Force-aligning SD3 control image sizes to 16 pixels: '
                f'{", ".join(aligned_sizes)}. Output size is '
                f'{args["width"]}x{args["height"]}.')

        return processed_control_images

    def _get_adapter_conditioning_scale(self):
        if not self._parsed_t2i_adapter_uris:
            return 1.0
        return [p.scale for p in self._parsed_t2i_adapter_uris] if \
            len(self._parsed_t2i_adapter_uris) > 1 else self._parsed_t2i_adapter_uris[0].scale

    def _get_controlnet_conditioning_scale(self):
        if not self._parsed_controlnet_uris:
            return 0.75 if _enums.model_type_is_z_image(self.model_type) else 1.0
        return [p.scale for p in self._parsed_controlnet_uris] if \
            len(self._parsed_controlnet_uris) > 1 else self._parsed_controlnet_uris[0].scale

    def _get_controlnet_mode(self):
        if not self._parsed_controlnet_uris:
            return None
        return [p.mode for p in self._parsed_controlnet_uris] if \
            len(self._parsed_controlnet_uris) > 1 else self._parsed_controlnet_uris[0].mode

    def _get_controlnet_guidance_start(self):
        if not self._parsed_controlnet_uris:
            return 0.0
        return [p.start for p in self._parsed_controlnet_uris] if \
            len(self._parsed_controlnet_uris) > 1 else self._parsed_controlnet_uris[0].start

    def _get_controlnet_guidance_end(self):
        if not self._parsed_controlnet_uris:
            return 1.0
        return [p.end for p in self._parsed_controlnet_uris] if \
            len(self._parsed_controlnet_uris) > 1 else self._parsed_controlnet_uris[0].end

    def _check_for_invalid_model_specific_opts(self, user_args: _arguments.GenerationArguments):
        if not _enums.model_type_is_flux_family(self.model_type):
            for arg, val in _types.get_public_attributes(user_args).items():
                if arg.startswith('flux') and not arg.startswith('flux2') and val is not None:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'{arg} may only be used with Flux models.')

        if not _enums.model_type_is_flux2_family(self.model_type):
            for arg, val in _types.get_public_attributes(user_args).items():
                if arg.startswith('flux2') and val is not None:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'{arg} may only be used with Flux.2.')

        if not _enums.model_type_is_z_image_family(self.model_type):
            for arg, val in _types.get_public_attributes(user_args).items():
                if arg.startswith('z_image') and val is not None:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'{arg} may only be used with Z-Image.')

        if not _enums.model_type_is_qwen_image_family(self.model_type):
            for arg, val in _types.get_public_attributes(user_args).items():
                if arg.startswith('qwen_') and val is not None:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'{arg} may only be used with Qwen-Image.')

        if not _enums.model_type_is_qwen_image_layered(self.model_type):
            for arg, val in _types.get_public_attributes(user_args).items():
                if arg.startswith('qwen_layered') and val is not None:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'{arg} may only be used with Qwen-Image layered.')

        if not (_enums.model_type_is_sdxl_family(self.model_type) or
                _enums.model_type_is_kolors(self.model_type)):
            for arg, val in _types.get_public_attributes(user_args).items():
                if arg.startswith('sdxl') and val is not None:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'{arg} may only be used with SDXL models.')

        if not _enums.model_type_is_sd3_family(self.model_type):
            for arg, val in _types.get_public_attributes(user_args).items():
                if arg.startswith('sd3') and val is not None:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'{arg} may only be used with Stable Diffusion 3 models.')

        if not _enums.model_type_is_s_cascade_family(self.model_type):
            for arg, val in _types.get_public_attributes(user_args).items():
                if arg.startswith('s_cascade') and val is not None:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'{arg} may only be used with Stable Cascade models.')

    @staticmethod
    def _set_prompt_weighter_extra_supported_args(
            pipeline_args: dict,
            prompt_weighter: _promptweighters.PromptWeighter | None,
            diffusion_args: _arguments.GenerationArguments,
            second_model: bool,
    ) -> list[str]:
        if prompt_weighter is None:
            return []

        poppable_args = []
        second_prompt_arg = 'second_prompt' if not second_model else 'second_model_second_prompt'

        arg_map = {
            'prompt_2': second_prompt_arg,
            'negative_prompt_2': second_prompt_arg,
            'prompt_3': 'third_prompt',
            'negative_prompt_3': 'third_prompt',
            'clip_skip': 'clip_skip'
        }

        prompt_weighter_extra_args = prompt_weighter.get_extra_supported_args()

        for arg_name in prompt_weighter_extra_args:

            if arg_name not in arg_map:
                raise RuntimeError(
                    f'Prompt weighter plugin: {prompt_weighter.__class__.__name__}, '
                    f'returned invalid "get_extra_supported_args()" value: {arg_name}. '
                    f'This is a bug, acceptable values are: {", ".join(arg_map.keys())}')

            source = arg_map[arg_name]
            if 'negative' in arg_name:
                user_value = getattr(diffusion_args, source, None)
                if user_value:
                    pipeline_args[arg_name] = user_value.negative
                    poppable_args.append(arg_name)
            elif 'prompt' in arg_name:
                user_value = getattr(diffusion_args, source, None)
                if user_value:
                    pipeline_args[arg_name] = user_value.positive
                    poppable_args.append(arg_name)
            else:
                user_value = getattr(diffusion_args, source, None)
                if user_value:
                    pipeline_args[arg_name] = user_value
                    poppable_args.append(arg_name)

        return poppable_args

    def _set_non_universal_pipeline_arg(self,
                                        pipeline,
                                        pipeline_args: dict,
                                        user_args: _arguments.GenerationArguments,
                                        pipeline_arg_name: str,
                                        user_arg_name: str,
                                        option_name: str,
                                        transform: typing.Callable[
                                            [typing.Any], typing.Any] = None):

        pipeline_kwargs = user_args.get_pipeline_wrapper_kwargs()

        if pipeline_arg_name in self._call_argument_names(pipeline):
            if user_arg_name in pipeline_kwargs:
                # Only provide if the user provided the option
                # otherwise, defer to the pipelines default value
                val = getattr(user_args, user_arg_name)
                val = val if not transform else transform(val)
                pipeline_args[pipeline_arg_name] = val
        else:
            if pipeline_arg_name in pipeline_args:
                # we are forcing it to be allowed.
                return

            val = _types.default(getattr(user_args, user_arg_name), None)
            if val is not None and self._force_scheduler_schedule(
                    pipeline, pipeline_args, pipeline_arg_name, val, transform):
                return
            if val is not None:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'{option_name} cannot be used with --model-type "{self.model_type_string}" in '
                    f'{_enums.get_pipeline_type_string(self._pipeline_type)} mode with the current '
                    f'combination of arguments and model.')

    def _force_scheduler_schedule(self,
                                  pipeline,
                                  pipeline_args: dict,
                                  name: str,
                                  val,
                                  transform: typing.Callable[[typing.Any], typing.Any] | None) -> bool:
        """Apply ``sigmas`` or ``timesteps`` at the scheduler of ``pipeline``.

        For pipelines whose call has no such argument but whose scheduler
        accepts one in ``set_timesteps``. Returns False when the scheduler
        cannot take it. The schedule applies to ``pipeline`` only, see
        :meth:`PipelineWrapper._forced_schedule_context`.
        """
        if name not in ('sigmas', 'timesteps'):
            return False
        scheduler = getattr(pipeline, 'scheduler', None)
        if scheduler is None or not hasattr(scheduler, 'set_timesteps'):
            return False
        if name == 'sigmas':
            if not _schedulers.scheduler_accepts_custom_sigmas(type(scheduler)):
                return False
        elif not _schedulers.scheduler_accepts_custom_timesteps(scheduler):
            return False

        val = val if not transform else transform(val)

        import dgenerate.pipelinewrapper.videopipelines.schedules as _schedules
        # The pipeline sizes its loop and img2img strength from
        # num_inference_steps, set_timesteps ignores it here.
        steps = _schedules._sigma_step_count(scheduler, val) if name == 'sigmas' else len(val)

        self._forced_schedules.append((pipeline, name, val))
        pipeline_args['num_inference_steps'] = int(steps)
        return True

    @contextlib.contextmanager
    def _forced_schedule_context(self, pipeline):
        """Enter the schedules :meth:`_force_scheduler_schedule` recorded for ``pipeline``.

        Enter it outside any context that also patches ``set_timesteps``, such
        as the denoise range, so that patch sees the custom schedule. A nested
        entry for a schedule that is already applied does nothing.
        """
        import dgenerate.pipelinewrapper.videopipelines.schedules as _schedules
        entries = [entry for entry in self._forced_schedules
                   if entry[0] is pipeline and id(entry) not in self._forced_active]
        with contextlib.ExitStack() as stack:
            for entry in entries:
                _, name, val = entry
                if name == 'sigmas':
                    stack.enter_context(_schedules._forced_scheduler_sigmas(pipeline.scheduler, val))
                else:
                    stack.enter_context(_schedules._forced_scheduler_timesteps(pipeline.scheduler, val))
                self._forced_active.add(id(entry))
                stack.callback(self._forced_active.discard, id(entry))
            yield

    def _get_sdxl_conditioning_args(self, pipeline, pipeline_args: dict, user_args: _arguments.GenerationArguments,
                                    user_prefix=None):
        if user_prefix:
            user_prefix += '_'
            option_prefix = _textprocessing.dashup(user_prefix)
        else:
            user_prefix = ''
            option_prefix = ''

        def _hw_swizzle(x):
            return x[1], x[0]

        self._set_non_universal_pipeline_arg(pipeline, pipeline_args, user_args,
                                             'aesthetic_score', f'sdxl_{user_prefix}aesthetic_score',
                                             f'--sdxl-{option_prefix}aesthetic-scores')
        self._set_non_universal_pipeline_arg(pipeline, pipeline_args, user_args,
                                             'original_size', f'sdxl_{user_prefix}original_size',
                                             f'--sdxl-{option_prefix}original-sizes', _hw_swizzle)
        self._set_non_universal_pipeline_arg(pipeline, pipeline_args, user_args,
                                             'target_size', f'sdxl_{user_prefix}target_size',
                                             f'--sdxl-{option_prefix}target-sizes', _hw_swizzle)

        self._set_non_universal_pipeline_arg(pipeline, pipeline_args, user_args,
                                             'crops_coords_top_left',
                                             f'sdxl_{user_prefix}crops_coords_top_left',
                                             f'--sdxl-{option_prefix}crops-coords-top-left')

        self._set_non_universal_pipeline_arg(pipeline, pipeline_args, user_args,
                                             'negative_aesthetic_score',
                                             f'sdxl_{user_prefix}negative_aesthetic_score',
                                             f'--sdxl-{option_prefix}negative-aesthetic-scores')

        self._set_non_universal_pipeline_arg(pipeline, pipeline_args, user_args,
                                             'negative_original_size',
                                             f'sdxl_{user_prefix}negative_original_size',
                                             f'--sdxl-{option_prefix}negative-original-sizes', _hw_swizzle)

        self._set_non_universal_pipeline_arg(pipeline, pipeline_args, user_args,
                                             'negative_target_size',
                                             f'sdxl_{user_prefix}negative_target_size',
                                             f'--sdxl-{option_prefix}negative-target-sizes', _hw_swizzle)

        self._set_non_universal_pipeline_arg(pipeline, pipeline_args, user_args,
                                             'negative_crops_coords_top_left',
                                             f'sdxl_{user_prefix}negative_crops_coords_top_left',
                                             f'--sdxl-{option_prefix}negative-crops-coords-top-left')

    @staticmethod
    def _pop_sdxl_conditioning_args(pipeline_args):
        pipeline_args.pop('aesthetic_score', None)
        pipeline_args.pop('target_size', None)
        pipeline_args.pop('original_size', None)
        pipeline_args.pop('crops_coords_top_left', None)
        pipeline_args.pop('negative_aesthetic_score', None)
        pipeline_args.pop('negative_target_size', None)
        pipeline_args.pop('negative_original_size', None)
        pipeline_args.pop('negative_crops_coords_top_left', None)

    def _latents_use_flux_style_packing(self) -> bool:
        """Models that pack 2x2 latent patches into the channel dimension."""
        return (
                _enums.model_type_is_flux_family(self._model_type)
                or _enums.model_type_is_krea2(self._model_type)
                or (_enums.model_type_is_qwen_image_family(self._model_type)
                    and not _enums.model_type_is_qwen_image_layered(self._model_type))
        )

    def _latents_use_flux2_packing(self) -> bool:
        """Flux.2 patchifies then packs tokens as a dense sequence."""
        return _enums.model_type_is_flux2_family(self._model_type)

    def _latents_use_flux3_packing(self) -> bool:
        """FLUX.3 denoises Flux.2 patchified latents and stores them unpatchified."""
        return _enums.model_type_is_flux3(self._model_type)

    def _latents_use_qwen21_packing(self) -> bool:
        """Qwen-Image 2.1 flattens unpatched spatial latents into tokens."""
        return _enums.model_type_is_qwen_image_21(self._model_type)

    def _latents_use_kandinsky5_image_layout(self) -> bool:
        """Kandinsky 5 Image uses [B, 1, H, W, C] transformer latents."""
        return _enums.model_type_is_kandinsky5_image(self._model_type)

    @staticmethod
    def _unpack_qwen21_latents(latents: torch.Tensor,
                               height: int | None = None,
                               width: int | None = None,
                               vae_scale_factor: int = 16) -> torch.Tensor:
        """Unpack Qwen-Image 2.1 tokens [B, H*W, C] to spatial [B, C, H, W]."""
        if latents.ndim == 2:
            latents = latents.unsqueeze(0)
        if height is None or width is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Qwen-Image 2.1 latent interchange requires known output dimensions.')
        # Same flooring as QwenImage21Pipeline._unpack_latents.
        latent_height = 2 * (int(height) // (vae_scale_factor * 2))
        latent_width = 2 * (int(width) // (vae_scale_factor * 2))
        batch_size, sequence_length, channels = latents.shape
        if sequence_length != latent_height * latent_width:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Qwen-Image 2.1 latent token count {sequence_length} does not match '
                f'the requested latent dimensions {latent_width}x{latent_height}.')
        return latents.transpose(1, 2).reshape(
            batch_size, channels, latent_height, latent_width)

    @staticmethod
    def _repack_qwen21_latents(latents: torch.Tensor) -> torch.Tensor:
        """Pack spatial Qwen-Image 2.1 latents [B, C, H, W] as [B, H*W, C]."""
        return latents.flatten(2).transpose(1, 2)

    def _latents_use_hyimage_refiner_layout(self) -> bool:
        """The HunyuanImage 2.1 refiner uses [B, C, 1, H, W] latents."""
        return _enums.model_type_is_hyimage_21_refiner(self._model_type)

    @staticmethod
    def _unpack_hyimage_refiner_latents(latents: torch.Tensor) -> torch.Tensor:
        """Drop the frame dimension of refiner latents [B, C, 1, H, W], giving [B, C, H, W]."""
        if latents.ndim == 4:
            latents = latents.unsqueeze(0)
        if latents.ndim != 5 or latents.shape[2] != 1:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Unexpected HunyuanImage 2.1 refiner latent shape: {tuple(latents.shape)}.')
        return latents.squeeze(2)

    @staticmethod
    def _repack_hyimage_refiner_latents(latents: torch.Tensor) -> torch.Tensor:
        """Restore the frame dimension of spatial refiner latents [B, C, H, W]."""
        return latents.unsqueeze(2)

    @staticmethod
    def _unpack_kandinsky5_image_latents(latents: torch.Tensor) -> torch.Tensor:
        """Convert Kandinsky [B, 1, H, W, C] latents to [B, C, H, W]."""
        if latents.ndim == 4:
            latents = latents.unsqueeze(0)
        if latents.ndim != 5 or latents.shape[1] != 1:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Unexpected Kandinsky 5 Image latent shape: {tuple(latents.shape)}.')
        return latents[:, 0].permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _repack_kandinsky5_image_latents(latents: torch.Tensor) -> torch.Tensor:
        """Convert spatial [B, C, H, W] latents to Kandinsky [B, 1, H, W, C]."""
        return latents.permute(0, 2, 3, 1).unsqueeze(1).contiguous()

    def _packed_flow_pixel_size(
            self,
            height: int | None = None,
            width: int | None = None) -> tuple[int, int]:
        height = height or self._pipeline.default_sample_size * self._pipeline.vae_scale_factor
        width = width or self._pipeline.default_sample_size * self._pipeline.vae_scale_factor
        # VAE 8x compression plus 2x2 packing alignment.
        height = 2 * (int(height) // (self._pipeline.vae_scale_factor * 2))
        width = 2 * (int(width) // (self._pipeline.vae_scale_factor * 2))
        return height, width

    def _unpack_flux_latents(self,
                             latents: torch.Tensor,
                             height: int | None = None,
                             width: int | None = None) -> torch.Tensor:
        """
        Unpack Flux.1 / Qwen packed latents [B, L, C] to spatial [B, C, H, W].
        """
        if len(latents.shape) == 2:
            latents = latents.unsqueeze(0)

        height, width = self._packed_flow_pixel_size(height, width)

        batch_size, num_patches, channels = latents.shape
        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

        return latents

    @staticmethod
    def _repack_flux_latents(latents: torch.Tensor) -> torch.Tensor:
        """
        Repack Flux.1 / Qwen spatial latents [B, C, H, W] to packed [B, L, C].
        """
        batch_size, channels, height, width = latents.shape

        latents = latents.reshape(batch_size, channels, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(batch_size, (height // 2) * (width // 2), channels * 4)

        return latents

    @staticmethod
    def _patchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
        """VAE spatial [B, C, H, W] -> patchified [B, C*4, H/2, W/2]."""
        batch_size, num_channels, height, width = latents.shape
        latents = latents.view(batch_size, num_channels, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 1, 3, 5, 2, 4)
        return latents.reshape(batch_size, num_channels * 4, height // 2, width // 2)

    @staticmethod
    def _unpatchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
        """Patchified [B, C*4, H/2, W/2] -> VAE spatial [B, C, H, W]."""
        batch_size, num_channels, height, width = latents.shape
        latents = latents.reshape(batch_size, num_channels // 4, 2, 2, height, width)
        latents = latents.permute(0, 1, 4, 2, 5, 3)
        return latents.reshape(batch_size, num_channels // 4, height * 2, width * 2)

    def _flux2_bn_stats(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch-norm mean/std used by Flux.2 VAE latent denormalization."""
        vae = self._pipeline.vae
        latents_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(
            latents.device, latents.dtype)
        latents_bn_std = torch.sqrt(
            vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps
        ).to(latents.device, latents.dtype)
        return latents_bn_mean, latents_bn_std

    def _flux2_vae_space_to_denoise_space(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Reverse Flux.2 Klein-style latent decode prep.

        Klein pipelines return unpatchified latents after BN denorm. External
        storage / ``latents=`` interchange uses denoise-space unpatchified
        latents (pre-BN), matching full Flux.2 after unpack+unpatchify.
        """
        latents = self._patchify_flux2_latents(latents)
        latents_bn_mean, latents_bn_std = self._flux2_bn_stats(latents)
        latents = (latents - latents_bn_mean) / latents_bn_std
        return self._unpatchify_flux2_latents(latents)

    def _unpack_flux2_latents(self,
                              latents: torch.Tensor,
                              height: int | None = None,
                              width: int | None = None) -> torch.Tensor:
        """
        Convert Flux.2 family latent pipeline output to external denoise-space.

        Full ``Flux2Pipeline`` returns packed tokens ``[B, H*W, C*4]``.
        Klein / Klein-KV return unpatchified BN-denormalized ``[B, C, H, W]``.
        External storage is always unpatchified denoise-space ``[B, C, H, W]``.
        """
        # After batch iteration in _create_pipeline_result: packed is [L, C],
        # Klein spatial is [C, H, W].
        if latents.ndim == 2:
            latents = latents.unsqueeze(0)
            height, width = self._packed_flow_pixel_size(height, width)
            batch_size, num_patches, channels = latents.shape
            patch_h = height // 2
            patch_w = width // 2
            # Dense inverse of Flux2Pipeline._pack_latents.
            latents = latents.permute(0, 2, 1).reshape(
                batch_size, channels, patch_h, patch_w)
            return self._unpatchify_flux2_latents(latents)

        if latents.ndim == 3:
            latents = latents.unsqueeze(0)
        elif latents.ndim == 4 and latents.shape[1] != getattr(
                getattr(self._pipeline.vae, 'config', None), 'latent_channels', 32):
            # Batched packed [B, L, C*4] (no per-sample iteration).
            height, width = self._packed_flow_pixel_size(height, width)
            batch_size, num_patches, channels = latents.shape
            patch_h = height // 2
            patch_w = width // 2
            latents = latents.permute(0, 2, 1).reshape(
                batch_size, channels, patch_h, patch_w)
            return self._unpatchify_flux2_latents(latents)

        # Klein-style: already unpatchified, but BN-denormalized to VAE space.
        return self._flux2_vae_space_to_denoise_space(latents)

    def _unpack_flux3_latents(self,
                              latents: torch.Tensor,
                              height: int | None = None,
                              width: int | None = None) -> torch.Tensor:
        """
        Convert FLUX.3 latent output to Flux.2 external denoise-space.

        The modular pipeline leaves ``latents`` patchified and still in
        denoise space, ``[128, H/16, W/16]`` per image. External storage is
        the unpatchified ``[32, H/8, W/8]`` tensor Flux.2 already uses, before
        batch-norm denormalization.
        """
        if latents.ndim == 4 and latents.shape[1] == 128:
            return self._unpatchify_flux2_latents(latents)
        if latents.ndim == 4 and latents.shape[1] == 32:
            return latents
        if latents.ndim == 3 and latents.shape[0] == 128:
            return self._unpatchify_flux2_latents(latents.unsqueeze(0))[0]
        if latents.ndim == 3 and latents.shape[0] == 32:
            return latents
        if latents.ndim == 2:
            latents = latents.unsqueeze(0)
        if latents.ndim == 3 and latents.shape[-1] == 128:
            return self._unpack_flux3_tokens(latents, height, width)[0]
        if latents.ndim == 4 and latents.shape[-1] == 128:
            return self._unpack_flux3_tokens(latents, height, width)
        raise _pipelines.UnsupportedPipelineConfigError(
            f'Unexpected FLUX.3 latent shape: {tuple(latents.shape)}.')

    def _unpack_flux3_tokens(self,
                             latents: torch.Tensor,
                             height: int | None,
                             width: int | None) -> torch.Tensor:
        vae_scale = int(getattr(self._pipeline, 'vae_scale_factor', 8) or 8)
        if height is None or width is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                'FLUX.3 latent interchange requires known output dimensions.')
        latent_height = int(height) // (vae_scale * 2)
        latent_width = int(width) // (vae_scale * 2)
        batch_size, length, channels = latents.shape
        if length != latent_height * latent_width:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'FLUX.3 latent token count {length} does not match '
                f'the requested latent grid {latent_width}x{latent_height}.')
        patchified = latents.permute(0, 2, 1).reshape(
            batch_size, channels, latent_height, latent_width)
        return self._unpatchify_flux2_latents(patchified)

    def _repack_flux3_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Pack external denoise-space latents to the patchified 4D FLUX.3 expects."""
        return self._patchify_flux2_latents(latents)

    def _repack_flux2_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Convert external denoise-space Flux.2 latents to patchified 4D.

        ``prepare_latents`` always packs the 4D tensor itself, so callers must
        pass patchified ``[B, C*4, H/2, W/2]`` rather than a packed sequence.
        """
        return self._patchify_flux2_latents(latents)

    def _unpack_output_latents(self,
                               latents: torch.Tensor,
                               height: int | None = None,
                               width: int | None = None) -> torch.Tensor:
        """Convert pipeline latent output to the external spatial storage layout."""
        if self._latents_use_kandinsky5_image_layout():
            return self._unpack_kandinsky5_image_latents(latents)
        if self._latents_use_hyimage_refiner_layout():
            return self._unpack_hyimage_refiner_latents(latents)
        if self._latents_use_flux3_packing():
            return self._unpack_flux3_latents(latents, height, width)
        if self._latents_use_flux2_packing():
            return self._unpack_flux2_latents(latents, height, width)
        if self._latents_use_qwen21_packing():
            return self._unpack_qwen21_latents(
                latents, height, width, self._pipeline.vae_scale_factor)
        if self._latents_use_flux_style_packing():
            return self._unpack_flux_latents(latents, height, width)
        return latents

    def _repack_input_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Convert external spatial latents to the layout expected by ``latents=``."""
        if self._latents_use_kandinsky5_image_layout():
            return self._repack_kandinsky5_image_latents(latents)
        if self._latents_use_hyimage_refiner_layout():
            return self._repack_hyimage_refiner_latents(latents)
        if self._latents_use_flux3_packing():
            return self._repack_flux3_latents(latents)
        if self._latents_use_flux2_packing():
            return self._repack_flux2_latents(latents)
        if self._latents_use_qwen21_packing():
            return self._repack_qwen21_latents(latents)
        if self._latents_use_flux_style_packing():
            return self._repack_flux_latents(latents)
        return latents

    def _call_torch_flux(self, pipeline_args, user_args: _arguments.GenerationArguments):
        self._check_for_invalid_model_specific_opts(user_args)

        if user_args.clip_skip is not None and user_args.clip_skip > 0:
            raise _pipelines.UnsupportedPipelineConfigError('Flux does not support clip skip.')

        prompt: _prompt.Prompt = _types.default(user_args.prompt, _prompt.Prompt())
        prompt_2: _prompt.Prompt = _types.default(user_args.second_prompt, _prompt.Prompt())

        pipeline_args['prompt'] = prompt.positive if prompt.positive else ''
        pipeline_args['prompt_2'] = prompt_2.positive if prompt_2.positive else None


        if inspect.signature(self._pipeline.__call__).parameters.get('negative_prompt') is None:
            if prompt.negative:
                _messages.warning(
                    'Flux is ignoring the provided negative prompt as it '
                    'does not support negative prompting in the current configuration.'
                )

            if prompt_2.negative:
                _messages.warning(
                    'Flux is ignoring the provided second negative prompt as it '
                    'does not support negative prompting in the current configuration.'
                )
        else:
            pipeline_args['negative_prompt'] = prompt.negative if prompt.negative else None
            pipeline_args['negative_prompt_2'] = prompt_2.negative if prompt_2.negative else None
            true_cfg = user_args.flux_true_cfg_scale
            if (prompt.negative or prompt_2.negative) and (true_cfg is None or true_cfg <= 1):
                _messages.warning(
                    'Flux ignores a negative prompt unless --flux-true-cfg-scales '
                    'is greater than 1.'
                )

        self._set_non_universal_pipeline_arg(
            self._pipeline, pipeline_args, user_args,
            'true_cfg_scale', 'flux_true_cfg_scale',
            '--flux-true-cfg-scales', transform=float
        )

        if user_args.max_sequence_length is not None:
            pipeline_args['max_sequence_length'] = user_args.max_sequence_length

        batch_size = _types.default(user_args.batch_size, 1)

        # Adjust batch size to match raw latents if provided
        if 'latents' in pipeline_args:
            latents_batch_size = pipeline_args['latents'].shape[0]
            if latents_batch_size != batch_size:
                batch_size = latents_batch_size
                if user_args.batch_size is not None:
                    # only warn if the user specified a value
                    _messages.warning(
                        f'Setting --batch-size to {batch_size} because '
                        f'raw latents batch size did not match the specified batch size.'
                    )

        if user_args.images:
            if batch_size % len(user_args.images) != 0:
                batch_size = len(user_args.images)
                if user_args.batch_size is not None:
                    # only warn if the user specified a value
                    _messages.warning(
                        f'Setting --batch-size to {batch_size} because '
                        f'given batch size did not divide evenly with the '
                        f'provided number of input images.'
                    )

        pipeline_args['num_images_per_prompt'] = batch_size

        self._set_non_universal_pipeline_arg(self._pipeline,
                                             pipeline_args, user_args,
                                             'ip_adapter_image', 'ip_adapter_images',
                                             'IP Adapter images')

        self._set_schedule_pipeline_args(pipeline_args, user_args)

        if hasattr(self._pipeline, 'controlnet'):
            pipeline_args['controlnet_conditioning_scale'] = \
                self._get_controlnet_conditioning_scale()
            pipeline_args['control_guidance_start'] = \
                self._get_controlnet_guidance_start()
            pipeline_args['control_guidance_end'] = \
                self._get_controlnet_guidance_end()
            pipeline_args['control_mode'] = \
                self._get_controlnet_mode()

        prompt_weighter = self._get_prompt_weighter(user_args)

        self._set_prompt_weighter_extra_supported_args(
            pipeline_args=pipeline_args,
            prompt_weighter=prompt_weighter,
            diffusion_args=user_args,
            second_model=False
        )

        with _teacache_flux.teacache_context(
                self._pipeline,
                user_args.inference_steps,
                rel_l1_thresh=_types.default(
                    user_args.tea_cache_rel_l1_threshold,
                    _constants.DEFAULT_TEA_CACHE_REL_L1_THRESHOLD
                ),
                enable=_types.default(user_args.tea_cache, False),
        ), self._regione_call_context(self._pipeline, user_args), _sada_context(
            self._pipeline,
            width=self._inference_width,
            height=self._inference_height,
            enabled=user_args.sada,
            **self._get_sada_args(user_args)
        ), self._forced_schedule_context(self._pipeline), _denoise_range_mod.denoise_range(
            self._pipeline,
            user_args.denoising_start,
            user_args.denoising_end
        ):
            output_type = 'latent' if user_args.output_latents else 'pil'

            if self._parsed_adetailer_detector_uris:
                return self._call_asdff(
                    user_args=user_args,
                    pipeline_args=pipeline_args,
                    batch_size=batch_size,
                    prompt_weighter=prompt_weighter
                )
            else:
                pipeline_output = self._call_pipeline_with_cache_dit(
                    pipeline=self._pipeline,
                    user_args=user_args,
                    prompt_weighter=prompt_weighter,
                    device=self._device,
                    output_type=output_type,
                    **pipeline_args
                )
                return self._create_pipeline_result(pipeline_output, output_type, user_args, pipeline_args)

    def _call_torch_flow_image(self, pipeline_args, user_args: _arguments.GenerationArguments):
        """
        Call a flow-image pipeline.

        ``--guidance-scales`` is ``guidance_scale`` except on Qwen-Image, where
        it is ``true_cfg_scale`` and the embedded ``guidance_scale`` stays unset.
        """
        self._check_for_invalid_model_specific_opts(user_args)

        if user_args.clip_skip is not None and user_args.clip_skip > 0:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'--model-type {_enums.get_model_type_string(self._model_type)} does not support clip skip.')

        prompt: _prompt.Prompt = _types.default(user_args.prompt, _prompt.Prompt())

        if user_args.prompt_weighter_uri or prompt.weighter:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'--model-type {_enums.get_model_type_string(self._model_type)} does not support --prompt-weighter '
                f'or a "<weighter: ...>" in the prompt. '
                f'These models encode a chat template, not CLIP tokens.')

        second_prompt: _prompt.Prompt = _types.default(user_args.second_prompt, _prompt.Prompt())
        if second_prompt.positive or second_prompt.negative:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'--model-type {_enums.get_model_type_string(self._model_type)} does not support --second-prompts. '
                f'Every text encoder it has receives the main prompt.')

        pipeline_args['prompt'] = prompt.positive if prompt.positive else ''

        if _enums.model_type_is_qwen_image_family(self._model_type):
            guidance_scale = pipeline_args.pop('guidance_scale')
            pipeline_args.update(_pipelines.qwen_image_call_guidance(
                guidance_scale, prompt.negative if prompt.negative else None))
        elif _enums.model_type_is_qwen_image_21(self._model_type):
            # Qwen-Image 2.1 is sampled unguided by default. A user-supplied
            # --guidance-scales opts into true CFG, as on the original model.
            guidance_scale = user_args.guidance_scale
            if guidance_scale is None:
                guidance_scale = 1.0
            pipeline_args.pop('guidance_scale', None)
            pipeline_args.update(_pipelines.qwen_image_call_guidance(
                guidance_scale, prompt.negative if prompt.negative else None))
        elif _enums.model_type_is_flux3(self._model_type):
            # Guidance is the modular guider, set below. negative_prompt is a
            # block input, not a named parameter of ModularPipeline.__call__.
            pass
        else:
            accepts_negative = 'negative_prompt' in inspect.signature(self._pipeline.__call__).parameters
            if prompt.negative and not accepts_negative:
                _messages.warning(
                    f'{_enums.get_model_type_string(self._model_type)} is ignoring the negative prompt. '
                    f'This pipeline has no negative_prompt argument.')
            elif accepts_negative:
                pipeline_args['negative_prompt'] = prompt.negative if prompt.negative else None

        if user_args.max_sequence_length is not None \
                and _enums.model_type_is_qwen_image_21(self._model_type):
            self._set_accepted_call_argument(
                pipeline_args, 'max_sequence_length', user_args.max_sequence_length,
                '--max-sequence-length is not supported by Qwen-Image 2.1.')
        elif user_args.max_sequence_length is not None:
            pipeline_args['max_sequence_length'] = user_args.max_sequence_length

        qres = user_args.qwen21_resolution
        self._set_accepted_call_argument(
            pipeline_args, 'output_resolution', qres,
            '--qwen21-resolution is only supported by Qwen-Image 2.1.')
        if qres is not None and user_args.width is None and user_args.height is None:
            # Pin the dimensions the pipeline derives from output_resolution
            # (including image-conditioned aspect ratio) so latent unpacking
            # and size reporting match the real output.
            from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
            width = height = qres
            if user_args.reference_images:
                reference = user_args.reference_images[-1]
                if isinstance(reference, PIL.Image.Image):
                    width, height, _ = calculate_dimensions(
                        qres * qres, reference.width / reference.height)
            multiple_of = self._pipeline.vae_scale_factor * 2
            self._inference_width = width // multiple_of * multiple_of
            self._inference_height = height // multiple_of * multiple_of
            pipeline_args['width'] = self._inference_width
            pipeline_args['height'] = self._inference_height
        self._set_accepted_call_argument(
            pipeline_args, 'use_kv_cache', user_args.qwen21_use_kv_cache,
            '--qwen21-no-kv-cache is only supported by Qwen-Image 2.1.')

        if _enums.model_type_is_qwen_image_21(self._model_type):
            # A configured sample_sigmas list replaces num_inference_steps.
            # A step count the user set has to be passed as sigmas or the
            # checkpoint schedule still runs, and Spectrum would count the
            # other length.
            import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
            sample = _featuredefaults.configured_sample_sigmas(self._pipeline)
            if (sample and user_args.sigmas is None
                    and user_args.inference_steps is not None
                    and len(sample) != int(user_args.inference_steps)):
                steps = int(user_args.inference_steps)
                pipeline_args['sigmas'] = numpy.linspace(1.0, 1.0 / steps, steps).tolist()
                pipeline_args['num_inference_steps'] = steps
        elif _enums.model_type_is_krea2(self._model_type):
            distilled = bool(self._pipeline.config.get('is_distilled', False))
            if user_args.inference_steps is None:
                pipeline_args['num_inference_steps'] = 8 if distilled else 28
            if user_args.guidance_scale is None:
                pipeline_args['guidance_scale'] = 0.0 if distilled else 4.5
        elif _enums.model_type_is_hyimage_21_family(self._model_type):
            call_params = inspect.signature(self._pipeline.__call__).parameters
            guidance_scale = pipeline_args.pop(
                'guidance_scale',
                user_args.guidance_scale if user_args.guidance_scale is not None else None)
            if user_args.inference_steps is None:
                if _enums.model_type_is_hyimage_21_refiner(self._model_type):
                    pipeline_args['num_inference_steps'] = 4
                else:
                    pipeline_args['num_inference_steps'] = 50
            if 'distilled_guidance_scale' in call_params:
                transformer = getattr(self._pipeline, 'transformer', None)
                guidance_embeds = bool(
                    getattr(getattr(transformer, 'config', None), 'guidance_embeds', False))
                if guidance_embeds or _enums.model_type_is_hyimage_21_refiner(self._model_type):
                    if guidance_scale is None:
                        guidance_scale = 3.25
                    pipeline_args['distilled_guidance_scale'] = float(guidance_scale)
                elif guidance_scale is not None and getattr(self._pipeline, 'guider', None) is not None:
                    guider = self._pipeline.guider
                    if hasattr(guider, 'guidance_scale'):
                        guider.guidance_scale = float(guidance_scale)
            if _enums.model_type_is_hyimage_21_refiner(self._model_type):
                # A condition seed is stored on reference_images. The pipeline
                # argument is image.
                images = user_args.images or user_args.reference_images
                if not images:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        '--model-type hyimage-21-refiner requires --image-seeds with an input image.')
                pipeline_args['image'] = images if len(images) > 1 else images[0]
        elif _enums.model_type_is_kandinsky5_image(self._model_type):
            if user_args.inference_steps is None:
                pipeline_args['num_inference_steps'] = 50
            if user_args.guidance_scale is None:
                pipeline_args['guidance_scale'] = 3.5
        elif _enums.model_type_is_flux3(self._model_type):
            import dgenerate.pipelinewrapper.flux3 as _flux3
            distilled = _flux3.is_distilled(self._pipeline)
            if user_args.inference_steps is None:
                pipeline_args['num_inference_steps'] = 16 if distilled else 50
            guidance_scale = pipeline_args.pop('guidance_scale', None)
            if not distilled:
                guider = getattr(self._pipeline, 'guider', None)
                if guider is not None and hasattr(guider, 'new'):
                    scale = 3.5 if guidance_scale is None else float(guidance_scale)
                    self._pipeline.guider = guider.new(guidance_scale=scale)
                if prompt.negative:
                    pipeline_args['negative_prompt'] = prompt.negative
            elif prompt.negative:
                _messages.warning(
                    'The distilled FLUX.3 checkpoint has no classifier-free guidance. '
                    'The negative prompt is being ignored.')
            pipeline_args['output'] = 'latents' if user_args.output_latents else 'images'
        elif _enums.model_type_is_minimax_h3_image(self._model_type):
            import dgenerate.pipelinewrapper.minimaxh3image as _minimax_image
            _minimax_image.prepare_call(pipeline_args, user_args, prompt)

        self._set_accepted_call_argument(
            pipeline_args, 'caption_upsample_temperature',
            user_args.flux2_caption_upsample_temperature,
            '--flux2-caption-upsample-temperature is only supported by full Flux.2.')
        layers = user_args.flux2_text_encoder_out_layers
        self._set_accepted_call_argument(
            pipeline_args, 'text_encoder_out_layers',
            None if layers is None else tuple(layers),
            '--flux2-text-encoder-out-layers is only supported by Flux.2.')
        if user_args.z_image_cfg_normalization:
            self._set_accepted_call_argument(
                pipeline_args, 'cfg_normalization', True,
                '--z-image-cfg-normalization is only supported by Z-Image.')
        self._set_accepted_call_argument(
            pipeline_args, 'cfg_truncation',
            user_args.z_image_cfg_truncation,
            '--z-image-cfg-truncation is only supported by Z-Image.')
        if _enums.model_type_is_qwen_image_family(self._model_type) \
                and user_args.qwen_guidance_scale is not None:
            pipeline_args['guidance_scale'] = float(user_args.qwen_guidance_scale)
        self._set_accepted_call_argument(
            pipeline_args, 'layers', user_args.qwen_layered_layers,
            '--qwen-layered-layers is only supported by Qwen-Image layered.')
        if user_args.qwen_layered_resolution is not None \
                and user_args.qwen_layered_resolution not in (640, 1024):
            raise _pipelines.UnsupportedPipelineConfigError(
                '--qwen-layered-resolution must be 640 or 1024.')
        self._set_accepted_call_argument(
            pipeline_args, 'resolution', user_args.qwen_layered_resolution,
            '--qwen-layered-resolution is only supported by Qwen-Image layered.')
        if user_args.qwen_layered_cfg_normalize:
            self._set_accepted_call_argument(
                pipeline_args, 'cfg_normalize', True,
                '--qwen-layered-cfg-normalize is only supported by Qwen-Image layered.')
        if user_args.qwen_layered_use_en_prompt:
            self._set_accepted_call_argument(
                pipeline_args, 'use_en_prompt', True,
                '--qwen-layered-use-en-prompt is only supported by Qwen-Image layered.')
        if self._padding_mask_crop is not None:
            pipeline_args['padding_mask_crop'] = self._padding_mask_crop

        if user_args.reference_images:
            references = user_args.reference_images
            if _enums.model_type_is_qwen_image_layered(self._model_type):
                references = self._qwen_layered_reference_images(references)
            reference_value = references if len(references) > 1 else references[0]
            if user_args.mask_images is not None or self._parsed_adetailer_detector_uris:
                pipeline_args['image_reference'] = reference_value
            else:
                pipeline_args['image'] = reference_value

        batch_size = _types.default(user_args.batch_size, 1)
        if 'latents' in pipeline_args:
            latents_batch_size = pipeline_args['latents'].shape[0]
            if latents_batch_size != batch_size:
                batch_size = latents_batch_size
                if user_args.batch_size is not None:
                    _messages.warning(
                        f'Setting --batch-size to {batch_size} because '
                        f'raw latents batch size did not match the specified batch size.')
        if user_args.images:
            if batch_size % len(user_args.images) != 0:
                batch_size = len(user_args.images)
                if user_args.batch_size is not None:
                    _messages.warning(
                        f'Setting --batch-size to {batch_size} because '
                        f'given batch size did not divide evenly with the '
                        f'provided number of input images.')
        pipeline_args['num_images_per_prompt'] = batch_size

        self._set_schedule_pipeline_args(pipeline_args, user_args)

        if hasattr(self._pipeline, 'controlnet'):
            pipeline_args['controlnet_conditioning_scale'] = \
                self._get_controlnet_conditioning_scale()
            call_parameters = inspect.signature(self._pipeline.__call__).parameters
            if 'control_guidance_start' in call_parameters:
                pipeline_args['control_guidance_start'] = self._get_controlnet_guidance_start()
                pipeline_args['control_guidance_end'] = self._get_controlnet_guidance_end()

        call_signature = inspect.signature(self._pipeline.__call__).parameters
        accepts_var_keyword = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in call_signature.values())
        if 'strength' in pipeline_args and 'strength' not in call_signature and not accepts_var_keyword:
            if user_args.image_seed_strength is not None:
                _messages.warning(
                    f'{self._pipeline.__class__.__name__} does not accept image seed strength. '
                    f'--image-seed-strengths is being ignored.')
        if not accepts_var_keyword:
            for name in list(pipeline_args):
                if name not in call_signature:
                    pipeline_args.pop(name)

        flux3_system_prompt = contextlib.nullcontext()
        flux3_sampling = contextlib.nullcontext()
        if _enums.model_type_is_minimax_h3_image(self._model_type):
            import dgenerate.pipelinewrapper.minimaxh3image as _minimax_image
            _minimax_image.prepare_call(
                pipeline_args, user_args,
                _types.default(user_args.prompt, _prompt.Prompt()))
        if _enums.model_type_is_flux3(self._model_type):
            import dgenerate.pipelinewrapper.flux3 as _flux3_call
            import dgenerate.pipelinewrapper.promptenhance as _promptenhance
            flux3_system_prompt = _flux3_call.override_upsampler_system_prompt(
                user_args.pipeline_prompt_enhance)
            flux3_sampling = _promptenhance.rewrite_sampling(
                getattr(self._pipeline, 'prompt_upsampler', None),
                user_args, self._device)
        with self._forced_schedule_context(self._pipeline), _denoise_range_mod.denoise_range(
            self._pipeline,
            user_args.denoising_start,
            user_args.denoising_end
        ), self._regione_call_context(self._pipeline, user_args), flux3_system_prompt, flux3_sampling:
            if self._parsed_adetailer_detector_uris:
                if 'image' not in pipeline_args:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        '--adetailer-detectors requires an image in --image-seeds.')
                return self._call_asdff(
                    user_args=user_args,
                    pipeline_args=pipeline_args,
                    batch_size=batch_size,
                    prompt_weighter=None)

            output_type = 'latent' if user_args.output_latents else 'pil'
            with self._kandinsky5_i2i_supplied_latents(pipeline_args):
                pipeline_output = self._call_pipeline_with_cache_dit(
                    pipeline=self._pipeline,
                    user_args=user_args,
                    device=self._device,
                    output_type=output_type,
                    **pipeline_args
                )
            if _enums.model_type_is_flux3(self._model_type):
                import dgenerate.pipelinewrapper.flux3 as _flux3
                pipeline_output = type('_Flux3Images', (), {
                    'images': _flux3.images_from_call(pipeline_output)})()
            elif _enums.model_type_is_minimax_h3_image(self._model_type):
                import dgenerate.pipelinewrapper.flux3 as _flux3
                pipeline_output = type('_MiniMaxH3Images', (), {
                    'images': _flux3.images_from_call(pipeline_output)})()
            return self._create_pipeline_result(pipeline_output, output_type, user_args, pipeline_args)

    @contextlib.contextmanager
    def _kandinsky5_i2i_supplied_latents(self, pipeline_args):
        """
        Keep the image condition channels when Kandinsky 5 image editing gets ``latents``.

        ``Kandinsky5I2IPipeline.prepare_latents`` returns supplied latents as-is,
        without the encoded image and mask channels its transformer expects.
        Prepare those channels normally, then put the supplied latents in the
        denoised channel slice.
        """
        pipeline = self._pipeline
        if (not _enums.model_type_is_kandinsky5_image(self._model_type)
                or pipeline_args.get('latents') is None
                or pipeline_args.get('image') is None):
            yield
            return

        original = pipeline.prepare_latents

        def prepare_latents(*args, latents=None, **kwargs):
            prepared = original(*args, latents=None, **kwargs)
            if latents is None:
                return prepared
            latents = latents.to(device=prepared.device, dtype=prepared.dtype)
            return torch.cat([latents, prepared[..., latents.shape[-1]:]], -1)

        pipeline.prepare_latents = prepare_latents
        try:
            yield
        finally:
            del pipeline.prepare_latents

    @contextlib.contextmanager
    def _dype_context(
            self,
            pipeline,
            user_args: _arguments.GenerationArguments,
            pipeline_args: dict[str, typing.Any] | None = None):
        """Apply DyPE for one pipeline call, including ADetailer refinement passes."""
        if not user_args.dype:
            yield
            return

        if getattr(pipeline, '_cache_dit_ray_pipeline_enabled', False):
            raise _pipelines.UnsupportedPipelineConfigError(
                'DyPE cannot be combined with Cache-DiT Ray execution because the model patch '
                'runs in a separate worker process.')

        if _enums.model_type_is_flux_family(self.model_type):
            model_family = 'flux1'
        elif _enums.model_type_is_krea2(self.model_type):
            model_family = 'krea2'
        elif _enums.model_type_is_flux3(self.model_type):
            model_family = 'flux3'
        elif _enums.model_type_is_flux2_family(self.model_type):
            model_family = 'flux2'
        elif _enums.model_type_is_kandinsky6_video(self.model_type):
            model_family = 'kandinsky6'
        elif _enums.model_type_is_qwen_image_family(self.model_type):
            model_family = 'qwen'
        elif _enums.model_type_is_z_image_family(self.model_type):
            model_family = 'zimage'
        elif _enums.model_type_is_wan_family(self.model_type):
            model_family = 'wan'
        elif _enums.model_type_is_hyvideo_15(self.model_type):
            model_family = 'hyvideo-15'
        elif _enums.model_type_is_motif_video(self.model_type):
            model_family = 'motif-video'
        else:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'DyPE is not supported for --model-type '
                f'{_enums.get_model_type_string(self.model_type)}.')

        import dgenerate.extras.dype as _dype
        try:
            pipeline_args = pipeline_args or {}
            with _dype.dype_context(
                    pipeline,
                    model_family=model_family,
                    base_resolution=user_args.dype_base_resolution,
                    method=user_args.dype_method,
                    height=pipeline_args.get('height'),
                    width=pipeline_args.get('width'),
                    mscale=user_args.dype_mscale,
                    axis_scaling=user_args.dype_axis_scaling):
                yield
        except _dype.DypeError as e:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Could not apply DyPE to the loaded pipeline: {e}') from e

    def _call_pipeline_with_cache_dit(self,
                                      pipeline: diffusers.DiffusionPipeline,
                                      user_args: _arguments.GenerationArguments,
                                      **kwargs):
        secondary_pipeline = (
            pipeline is self._s_cascade_decoder_pipeline or
            pipeline is self._sdxl_refiner_pipeline
        )
        if secondary_pipeline:
            offload_enabled = (
                self._second_model_cpu_offload or self._second_model_sequential_offload or
                self._second_model_group_offload)
            quantizer_enabled = bool(self._second_model_quantizer_uri)
        else:
            offload_enabled = (
                self._model_cpu_offload or self._model_sequential_offload or
                self._model_group_offload)
            quantizer_enabled = bool(self._quantizer_uri)
        with _pipelines.cache_dit_context(
                pipeline,
                user_args.cache_dit,
                config_path=self._cache_dit_config,
                device=self._device,
                offload_enabled=offload_enabled,
                compile_enabled=self._torch_compile,
                quantizer_enabled=quantizer_enabled,
                guidance_scale=user_args.guidance_scale) as configured_pipeline:
            call_pipeline = configured_pipeline
            if getattr(configured_pipeline, '_cache_dit_ray_pipeline_enabled', False):
                call_pipeline = _get_cache_dit_ray_pipeline_call_proxy(configured_pipeline)
            with self._dype_context(
                    configured_pipeline, user_args, pipeline_args=kwargs), \
                    self._forced_schedule_context(pipeline):
                return _pipelines.call_pipeline(pipeline=call_pipeline, **kwargs)

    def _call_asdff(self,
                    user_args: _arguments.GenerationArguments,
                    prompt_weighter: _promptweighters.PromptWeighter,
                    pipeline_args: dict[str, typing.Any],
                    batch_size: int):
        asdff_output = None
        for detector_uri in self._parsed_adetailer_detector_uris:
            if asdff_output is None:
                input_images = self._adetailer_batch_images(
                    pipeline_args['image'], batch_size, expand=True)
            else:
                # A later detector must see the same batch. Do not refill a
                # short ADetailer result by duplicating the images that remain.
                input_images = self._adetailer_batch_images(
                    asdff_output.images, batch_size, expand=False)

            model_masks = _types.default(user_args.adetailer_model_masks, _constants.DEFAULT_ADETAILER_MODEL_MASKS)
            if detector_uri.model_masks is not None:
                model_masks = detector_uri.model_masks
                _messages.log(f'Overriding global adetailer model-masks '
                              f'value with adetailer detector URI value: {model_masks}')

            mask_blur = int(_types.default(user_args.adetailer_mask_blur, _constants.DEFAULT_ADETAILER_MASK_BLUR))
            if detector_uri.mask_blur is not None:
                mask_blur = detector_uri.mask_blur
                _messages.log(f'Overriding global adetailer mask-blur '
                              f'value with adetailer detector URI value: {mask_blur}')

            mask_dilation = int(
                _types.default(user_args.adetailer_mask_dilation, _constants.DEFAULT_ADETAILER_MASK_DILATION))
            if detector_uri.mask_dilation is not None:
                mask_dilation = detector_uri.mask_dilation
                _messages.log(f'Overriding global adetailer mask-dilation '
                              f'value with adetailer detector URI value: {mask_dilation}')

            mask_padding = _types.default(user_args.adetailer_mask_padding, _constants.DEFAULT_ADETAILER_MASK_PADDING)
            if detector_uri.mask_padding is not None:
                mask_padding = detector_uri.mask_padding
                _messages.log(f'Overriding global adetailer mask-padding '
                              f'value with adetailer detector URI value: {mask_padding}')

            detector_padding = _types.default(user_args.adetailer_detector_padding,
                                              _constants.DEFAULT_ADETAILER_DETECTOR_PADDING)
            if detector_uri.detector_padding is not None:
                detector_padding = detector_uri.detector_padding
                _messages.log(f'Overriding global adetailer detector-padding '
                              f'value with adetailer detector URI value: {detector_padding}')

            mask_shape = str(_types.default(user_args.adetailer_mask_shape, _constants.DEFAULT_ADETAILER_MASK_SHAPE))
            if detector_uri.mask_shape is not None:
                mask_shape = detector_uri.mask_shape
                _messages.log(f'Overriding global adetailer mask-shape '
                              f'value with adetailer detector URI value: {mask_shape}')

            index_filter = _types.default(user_args.adetailer_index_filter, None)
            if detector_uri.index_filter is not None:
                index_filter = detector_uri.index_filter
                _messages.log(f'Overriding global adetailer index-filter '
                              f'value with adetailer detector URI value: {index_filter}')

            class_filter = _types.default(user_args.adetailer_class_filter, None)
            if detector_uri.class_filter is not None:
                class_filter = detector_uri.class_filter
                _messages.log(f'Overriding global adetailer class-filter '
                              f'value with adetailer detector URI value: {class_filter}')

            if detector_uri.prompt is not None:
                pipeline_args['prompt'] = detector_uri.prompt
                _messages.log(f'Overriding global positive prompt '
                              f'value with adetailer detector URI value: "{detector_uri.prompt}"')

            if detector_uri.negative_prompt is not None:
                pipeline_args['negative_prompt'] = detector_uri.negative_prompt
                _messages.log(f'Overriding global negative prompt '
                              f'value with adetailer detector URI value: "{detector_uri.negative_prompt}"')

            processing_size = user_args.adetailer_size
            
            if detector_uri.size is not None:
                processing_size = detector_uri.size
                _messages.log(f'Overriding global adetailer size '
                              f'value with adetailer detector URI value: {detector_uri.size}')

            with _pipelines.cache_dit_context(
                    self._pipeline,
                    user_args.cache_dit,
                    config_path=self._cache_dit_config,
                    device=self._device,
                    offload_enabled=(self._model_cpu_offload or self._model_sequential_offload or
                                     self._model_group_offload),
                    compile_enabled=self._torch_compile,
                    quantizer_enabled=bool(self._quantizer_uri),
                    guidance_scale=user_args.guidance_scale
            ) as configured_pipeline:
                asdff_pipe = _asdff_base.AdPipelineBase(configured_pipeline)

                # use the provided pipe as is, it must be some sort of inpainting pipe
                asdff_pipe.auto_detect_pipe = False

                # should we crop any control image the same way that it crops the mask?
                asdff_pipe.crop_control_image = self._adetailer_crop_control_image

                with self._dype_context(
                        configured_pipeline, user_args, pipeline_args=pipeline_args), \
                        self._forced_schedule_context(self._pipeline):
                    asdff_output = asdff_pipe(
                        pipeline_args=pipeline_args,
                        model_path=detector_uri.get_model_path(
                            local_files_only=self._local_files_only, auth_token=self._auth_token),
                        images=input_images,
                        device=self._device,
                        detector_device=_types.default(detector_uri.device, self._device),
                        confidence=detector_uri.confidence,
                        prompt_weighter=prompt_weighter,
                        index_filter=index_filter,
                        class_filter=class_filter,
                        mask_blur=mask_blur,
                        mask_shape=mask_shape,
                        detector_padding=detector_padding,
                        mask_padding=mask_padding,
                        mask_dilation=mask_dilation,
                        model_masks=model_masks,
                        processing_size=processing_size
                    )

        return self._create_pipeline_result(asdff_output, user_args=user_args, pipeline_kwargs=pipeline_args)

    @staticmethod
    def _adetailer_batch_images(images, batch_size: int, *, expand: bool) -> list:
        """
        Normalize ADetailer inputs to a list.

        The first detector may repeat a shorter seed list up to ``batch_size``.
        Later detectors keep the images they were given. An empty result is an
        error instead of a divide-by-zero.
        """
        if images is None:
            batch = []
        elif isinstance(images, list):
            batch = list(images)
        else:
            batch = [images]
        if not batch:
            raise _pipelines.UnsupportedPipelineConfigError(
                'ADetailer produced no images for this batch.')
        if expand and batch_size > len(batch) and batch_size % len(batch) == 0:
            batch = batch * (batch_size // len(batch))
        return batch

    def _call_torch_s_cascade(self, pipeline_args, user_args: _arguments.GenerationArguments):
        self._check_for_invalid_model_specific_opts(user_args)

        if user_args.clip_skip is not None and user_args.clip_skip > 0:
            # the prompt can also name a weighter with an embedded argument
            if not user_args.prompt_weighter_uri and not (
                    user_args.prompt is not None and user_args.prompt.weighter):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Stable Cascade only supports clip skip through '
                    'prompt weighters (such as compel or sd-embed).')

        if user_args.sigmas is not None:
            raise _pipelines.UnsupportedPipelineConfigError('Stable Cascade does not support sigmas.')
        if user_args.timesteps is not None:
            raise _pipelines.UnsupportedPipelineConfigError('Stable Cascade does not support timesteps.')

        prompt: _prompt.Prompt = _types.default(user_args.prompt, _prompt.Prompt())
        pipeline_args['prompt'] = prompt.positive if prompt.positive else ''
        pipeline_args['negative_prompt'] = prompt.negative

        pipeline_args['num_images_per_prompt'] = _types.default(user_args.batch_size, 1)

        prompt_weighter = self._get_prompt_weighter(user_args)

        self._set_prompt_weighter_extra_supported_args(
            pipeline_args=pipeline_args,
            prompt_weighter=prompt_weighter,
            diffusion_args=user_args,
            second_model=False
        )

        prior = self._call_pipeline_with_cache_dit(
            pipeline=self._pipeline,
            user_args=user_args,
            device=self._device,
            prompt_weighter=prompt_weighter,
            **pipeline_args)

        pipeline_args['num_inference_steps'] = user_args.second_model_inference_steps
        pipeline_args['guidance_scale'] = user_args.second_model_guidance_scale
        pipeline_args.pop('height', None)
        pipeline_args.pop('width', None)
        pipeline_args.pop('images', None)

        if self._parsed_s_cascade_decoder_uri.dtype is not None:
            image_embeddings = prior.image_embeddings.to(
                _enums.get_torch_dtype(self._parsed_s_cascade_decoder_uri.dtype))
        else:
            image_embeddings = prior.image_embeddings

        if user_args.second_model_prompt:
            prompt: _prompt.Prompt = user_args.second_model_prompt
            pipeline_args['prompt'] = prompt.positive if prompt.positive else ''
            pipeline_args['negative_prompt'] = prompt.negative

        pipeline_args.pop('num_images_per_prompt')

        output_type = 'latent' if user_args.output_latents else 'pil'

        pipeline_output = self._call_pipeline_with_cache_dit(
            pipeline=self._s_cascade_decoder_pipeline,
            user_args=user_args,
            image_embeddings=image_embeddings,
            device=self._device,
            prompt_weighter=self._get_second_model_prompt_weighter(user_args),
            output_type=output_type,
            **pipeline_args)
        return self._create_pipeline_result(pipeline_output, output_type, user_args, pipeline_args)

    @staticmethod
    def _pipeline_uses_flow_default_sigmas(pipeline) -> bool:
        """
        Flux.1, Flux.2, FLUX.3, Z-Image, Qwen-Image, Krea 2, HunyuanImage,
        HunyuanVideo 1.5, and the earlier LTX-Video text and image pipelines,
        including Fill, Kontext, Klein, Omni, edit, and layered.

        Their ``__call__`` replaces a missing ``sigmas`` argument with an evenly
        spaced schedule and then applies a resolution-dependent shift when the
        pipeline has one. An expression has to start from that schedule.
        Qwen-Image 2.1 is included here for the linspace fallback. A configured
        ``sample_sigmas`` list is handled in :py:meth:`_sigmas_eval`.

        :param pipeline: a pipeline, or a pipeline class
        """
        cls = pipeline if isinstance(pipeline, type) else pipeline.__class__
        return cls.__name__.startswith(
            ('Flux', 'ZImage', 'QwenImage', 'Krea2', 'HunyuanImage', 'HunyuanVideo15',
             'LTXPipeline', 'LTXImageToVideoPipeline'))

    @staticmethod
    def _sigmas_eval(model_title: str, pipeline, steps: int, val: str | list):
        accept_sigmas = "sigmas" in set(
            inspect.signature(pipeline.scheduler.set_timesteps).parameters.keys()
        )
        if not accept_sigmas:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'The current {model_title} model scheduler "{pipeline.scheduler.__class__.__name__}" '
                f'does not support custom sigmas schedules. Please ensure that '
                f'you are using a supported scheduler.'
            )

        if not isinstance(val, str):
            return PipelineWrapper._sigma_array_for_scheduler(pipeline, val)

        name = pipeline.__class__.__name__
        sample = None
        if name.startswith('QwenImage21'):
            import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
            sample = _featuredefaults.configured_sample_sigmas(pipeline)
        if sample:
            # Qwen-Image 2.1 uses this list instead of num_inference_steps
            # when the caller does not pass sigmas.
            sigmas = numpy.array(sample, dtype=numpy.float64)
        elif PipelineWrapper._pipeline_uses_flow_default_sigmas(pipeline):
            # These pipelines pass linspace(1, 1/steps, steps) into
            # set_timesteps and then apply a resolution-dependent shift.
            # The expression replaces that linspace. Reading scheduler.sigmas
            # after set_timesteps would include the shift and the terminal
            # zero, and the pipeline would shift the result again.
            # Qwen-Image layered and HunyuanImage write
            # linspace(1, 0, steps + 1)[:-1], which is the same sequence.
            sigmas = numpy.linspace(1.0, 1.0 / int(steps), int(steps))
        else:
            sigmas = PipelineWrapper._expression_base_sigmas(model_title, pipeline.scheduler, int(steps))

        interpreter = _eval.standard_interpreter(
            symtable=_eval.safe_builtins()
        )

        interpreter.symtable['np'] = numpy
        interpreter.symtable['sigmas'] = numpy.array(sigmas)

        try:
            val = interpreter.eval(val, show_errors=False, raise_errors=True)
        except Exception as e:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Error interpreting sigmas expression "{val}":\n{e}'
            )

        if not isinstance(val, collections.abc.Iterable):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Sigmas expression for the {model_title} model '
                f'did not evaluate to an array, got: {val}'
            )
        return PipelineWrapper._sigma_array_for_scheduler(pipeline, val)

    @staticmethod
    def _edm_euler_sigmas(scheduler, array: numpy.ndarray):
        """The Karras ramp that makes EDM Euler produce ``array``.

        EDM Euler treats ``set_timesteps(sigmas=)`` as a ramp in [0, 1] and
        builds its schedule from it. The console edits the resulting sigma
        values, so those values are turned back into the ramp. The method
        calls ``tensor.to`` and does not accept a numpy array.
        """
        config = scheduler.config
        if config.sigma_schedule != 'karras':
            raise _pipelines.UnsupportedPipelineConfigError(
                f'EDMEulerScheduler with sigma-schedule={config.sigma_schedule} '
                f'uses only the length of a custom sigma list and ignores the '
                f'values. Use sigma-schedule=karras with --sigmas.')
        rho = float(config.rho)
        min_inv = float(config.sigma_min) ** (1.0 / rho)
        max_inv = float(config.sigma_max) ** (1.0 / rho)
        span = min_inv - max_inv
        if span == 0.0:
            ramp = numpy.zeros_like(array)
        else:
            ramp = (numpy.power(array, 1.0 / rho) - max_inv) / span
        return torch.tensor(ramp, dtype=torch.float64)

    @staticmethod
    def _euler_discrete_sigmas(scheduler, array: numpy.ndarray):
        """``array`` with the terminal sigma Euler expects at the end.

        Other schedulers treat N sigmas as N steps and append the terminal
        value themselves. Euler uses the list verbatim, so the last value is
        where sampling stops. Without a terminal it would run one step fewer
        and leave the image at the last sigma instead of at 0.
        """
        if float(array[-1]) == 0.0:
            return array
        if getattr(scheduler.config, 'final_sigmas_type', 'zero') == 'sigma_min':
            alpha = float(scheduler.alphas_cumprod[0])
            last = ((1 - alpha) / alpha) ** 0.5
            if last >= float(array[-1]):
                return array
        else:
            last = 0.0
        return numpy.append(array, last)

    @staticmethod
    def _minimax_h3_sigmas(scheduler, array: numpy.ndarray):
        """``array`` with the terminal 0 MiniMax-H3 requires at the end.

        The values are in [0, 1]. The scheduler shifts them with
        ``shift_provided_sigmas``, which the MiniMax-H3 video call turns on
        unless ``--scheduler`` turned it off.
        """
        if float(array.max()) > 1.0 or float(array.min()) < 0.0:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'MiniMaxH3Scheduler sigmas are between 0 and 1. '
                f'Got {float(array.max()):.6g} down to {float(array.min()):.6g}.')
        if float(array[-1]) == 0.0:
            return array
        return numpy.append(array, 0.0)

    # Schedulers whose set_timesteps(sigmas=) does not take the step sigmas
    # as a numpy array. Each adapter returns what the scheduler expects.
    _SIGMA_ADAPTERS = {
        'EDMEulerScheduler': _edm_euler_sigmas,
        'EulerDiscreteScheduler': _euler_discrete_sigmas,
        'MiniMaxH3Scheduler': _minimax_h3_sigmas,
    }

    @staticmethod
    def _sigmas_for_set_timesteps(scheduler, array: numpy.ndarray):
        """Value ``set_timesteps(sigmas=)`` should receive for ``array``."""
        adapter = PipelineWrapper._SIGMA_ADAPTERS.get(scheduler.__class__.__name__)
        if adapter is None:
            return array
        return adapter.__func__(scheduler, array)

    @staticmethod
    def _expression_base_sigmas(model_title: str, scheduler, steps: int) -> numpy.ndarray:
        """The ``sigmas`` a sigma expression starts from.

        This is the list that, passed back as ``sigmas``, reproduces the
        scheduler's default schedule. FlowMatch and UniPC flow sigmas shift a
        passed list again, so their list is the grid before the shift. The
        terminal value ``set_timesteps`` appends is not part of it.
        """
        config = getattr(scheduler, 'config', None)
        name = scheduler.__class__.__name__
        if name == 'FlowMatchEulerDiscreteScheduler' and not getattr(config, 'invert_sigmas', False):
            start = scheduler._sigma_to_t(scheduler.sigma_max)
            stop = scheduler._sigma_to_t(scheduler.sigma_min)
            return numpy.linspace(float(start), float(stop), steps) / config.num_train_timesteps
        if (name == 'UniPCMultistepScheduler' and getattr(config, 'use_flow_sigmas', False)
                and not getattr(config, 'use_karras_sigmas', False)):
            return numpy.linspace(1.0, 1.0 / config.num_train_timesteps, steps + 1)[:-1]
        if name == 'MiniMaxH3Scheduler':
            # The step count includes the terminal 0, which is not part of the list.
            return numpy.linspace(1.0, 0.0, steps)[:-1]

        import dgenerate.pipelinewrapper.videopipelines.schedules as _schedules
        try:
            with _schedules._preserved_scheduler_state(scheduler):
                scheduler.set_timesteps(
                    steps, **PipelineWrapper._dynamic_shift_probe_kwargs(scheduler))
                sigmas = getattr(scheduler, 'sigmas', None)
                if sigmas is not None:
                    sigmas = numpy.array(
                        sigmas.detach().cpu() if torch.is_tensor(sigmas) else sigmas,
                        dtype=numpy.float64)
        except Exception as e:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Custom sigmas not supported for the {model_title} model and scheduler combination.'
            ) from e
        if sigmas is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Selected {model_title} model scheduler '
                f'{name} did not produce sigmas.')
        if len(sigmas) == steps + 1:
            sigmas = sigmas[:-1]
        return sigmas

    @staticmethod
    def _dynamic_shift_probe_kwargs(scheduler) -> dict:
        """``mu`` for a ``set_timesteps`` call made outside the pipeline.

        With dynamic shifting the pipeline computes ``mu`` from the image size,
        and ``set_timesteps`` raises without one. The value returned leaves
        the schedule unshifted: 0 for an exponential shift, 1 for a linear one.
        """
        config = getattr(scheduler, 'config', None)
        if not getattr(config, 'use_dynamic_shifting', False):
            return {}
        if 'mu' not in inspect.signature(scheduler.set_timesteps).parameters:
            return {}
        linear = getattr(config, 'time_shift_type', 'exponential') == 'linear'
        return {'mu': 1.0 if linear else 0.0}

    @staticmethod
    def _noise_sigma_ceiling(scheduler) -> float | None:
        """Largest sigma a noise scheduler can map to a training timestep.

        Euler-style schedulers interpolate each sigma onto the training
        sigmas. A sigma above the last one clamps to the last timestep, so
        several sigmas share a timestep and stepping breaks.
        """
        alphas_cumprod = getattr(scheduler, 'alphas_cumprod', None)
        if alphas_cumprod is None or not hasattr(scheduler, '_sigma_to_t'):
            return None
        # Continuous timesteps are 0.25 * log(sigma) and have no upper limit.
        if getattr(scheduler.config, 'timestep_type', 'discrete') == 'continuous':
            return None
        alphas = torch.as_tensor(alphas_cumprod, dtype=torch.float64)
        return float((((1 - alphas) / alphas) ** 0.5).max())

    @staticmethod
    def _sigma_array_for_scheduler(pipeline, val):
        """
        A 1-D sequence the scheduler can take as ``sigmas``.

        A Python list breaks schedulers that multiply ``sigmas`` by a float,
        including UniPC with ``use-flow-sigmas``. Flow sigmas also have to
        stay in (0, 1]; a noise schedule from Euler or DPM starts far above 1.
        EDM Euler wants a torch tensor instead of this numpy array.
        """
        try:
            array = numpy.asarray(val, dtype=numpy.float64).reshape(-1)
        except (TypeError, ValueError) as error:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Sigmas must be numbers, got: {val}'
            ) from error
        if array.size < 1 or not numpy.isfinite(array).all():
            raise _pipelines.UnsupportedPipelineConfigError(
                'Sigmas must be finite numbers.')

        scheduler = pipeline.scheduler
        config = getattr(scheduler, 'config', None)
        use_flow = bool(getattr(config, 'use_flow_sigmas', False)) if config is not None else False
        if use_flow and (float(array.max()) > 1.0 + 1e-4 or float(array.min()) <= 0.0):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'{scheduler.__class__.__name__} with use-flow-sigmas expects each '
                f'sigma between 0 and 1. Got {float(array.max()):.6g} down to '
                f'{float(array.min()):.6g}. A noise schedule from Euler or DPM '
                f'starts far above 1 and cannot be passed to this scheduler.')

        ceiling = None if use_flow else PipelineWrapper._noise_sigma_ceiling(scheduler)
        if ceiling is not None and float(array.max()) > ceiling * (1 + 1e-5):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Sigmas start at {float(array.max()):.6g}, but {scheduler.__class__.__name__} '
                f'with this checkpoint reaches at most {ceiling:.6g}. Each sigma maps '
                f'to a training timestep, and there is none above that value. '
                f'Lower the schedule so it starts at or below {ceiling:.6g}.')

        narrowed = array.astype(numpy.float32)
        if numpy.any(narrowed[1:] >= narrowed[:-1]):
            index = int(numpy.argmax(narrowed[1:] >= narrowed[:-1]))
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Sigmas must strictly descend at float32 precision. Values '
                f'{index + 1} and {index + 2} ({array[index]:.9g} and '
                f'{array[index + 1]:.9g}) do not.')

        if PipelineWrapper._pipeline_uses_flow_default_sigmas(pipeline):
            # The pipeline applies its own shift after this array. Probing
            # set_timesteps here would shift it once already.
            return array

        import dgenerate.pipelinewrapper.videopipelines.schedules as _schedules
        sequence = PipelineWrapper._sigmas_for_set_timesteps(scheduler, array)
        try:
            with _schedules._preserved_scheduler_state(scheduler):
                accepted = inspect.signature(scheduler.set_timesteps).parameters
                kwargs = {'device': 'cpu'} if 'device' in accepted else {}
                kwargs.update(PipelineWrapper._dynamic_shift_probe_kwargs(scheduler))
                scheduler.set_timesteps(sigmas=sequence, **kwargs)
        except (ValueError, TypeError) as error:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'--sigmas cannot be used with {scheduler.__class__.__name__}: {error}'
            ) from error
        return sequence

    def _set_schedule_pipeline_args(self, pipeline_args: dict, user_args: _arguments.GenerationArguments):
        """Set ``--sigmas`` and ``--timesteps`` for the primary pipeline."""
        self._set_non_universal_pipeline_arg(
            self._pipeline,
            pipeline_args, user_args,
            'sigmas', 'sigmas',
            '--sigmas',
            transform=functools.partial(
                self._sigmas_eval,
                'primary',
                self._pipeline,
                _types.default(
                    user_args.inference_steps,
                    _constants.DEFAULT_FALLBACK_INFERENCE_STEPS)
            ))
        steps = self._schedule_step_count(self._pipeline, pipeline_args, user_args.sigmas)
        if steps:
            # The sigma list sets the step count, record it so the refiner
            # and the output metadata agree with the schedule that ran.
            pipeline_args['num_inference_steps'] = steps
            user_args.inference_steps = steps
        self._set_timesteps_pipeline_arg(pipeline_args, user_args)

    def _schedule_step_count(self, pipeline, pipeline_args: dict, user_sigmas) -> int | None:
        """Steps the user's sigma list runs on ``pipeline``, or ``None`` without one."""
        if user_sigmas is None:
            return None
        sigmas = pipeline_args.get('sigmas')
        if sigmas is None:
            sigmas = self._forced_schedule_value(pipeline, 'sigmas')
        if sigmas is None:
            return None
        import dgenerate.pipelinewrapper.videopipelines.schedules as _schedules
        try:
            return _schedules._sigma_step_count(pipeline.scheduler, sigmas)
        except Exception:
            return None

    def _forced_schedule_value(self, pipeline, name: str):
        return next((val for forced, forced_name, val in self._forced_schedules
                     if forced is pipeline and forced_name == name), None)

    def _set_timesteps_pipeline_arg(self, pipeline_args: dict, user_args: _arguments.GenerationArguments):
        self._set_non_universal_pipeline_arg(
            self._pipeline,
            pipeline_args, user_args,
            'timesteps', 'timesteps',
            '--timesteps',
            transform=functools.partial(
                self._timesteps_eval,
                'primary',
                self._pipeline,
                _types.default(
                    user_args.inference_steps,
                    _constants.DEFAULT_FALLBACK_INFERENCE_STEPS)
            ))
        timesteps = pipeline_args.get('timesteps')
        if timesteps is None:
            timesteps = self._forced_schedule_value(self._pipeline, 'timesteps')
        if timesteps is not None:
            # The schedule length is the step count, record it so the refiner
            # and the output metadata agree with the schedule that ran.
            pipeline_args['num_inference_steps'] = len(timesteps)
            user_args.inference_steps = len(timesteps)

    @staticmethod
    def _timesteps_eval(model_title: str, pipeline, steps: int, val: str | list):
        scheduler = pipeline.scheduler
        if not _schedulers.scheduler_accepts_custom_timesteps(scheduler):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'The current {model_title} model scheduler '
                f'"{scheduler.__class__.__name__}" does not support '
                f'custom timestep schedules. Please ensure that you are using a '
                f'supported scheduler.')

        import dgenerate.pipelinewrapper.videopipelines.schedules as _schedules
        try:
            with _schedules._preserved_scheduler_state(scheduler):
                scheduler.set_timesteps(
                    steps, **PipelineWrapper._dynamic_shift_probe_kwargs(scheduler))
                timesteps = scheduler.timesteps
        except Exception as e:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'Could not read the default timesteps of the {model_title} model '
                f'scheduler "{scheduler.__class__.__name__}". Custom timesteps '
                f'cannot be used with it.') from e
        if torch.is_tensor(timesteps):
            integer = not torch.is_floating_point(timesteps)
            timesteps = timesteps.detach().cpu().numpy()
        else:
            integer = numpy.issubdtype(numpy.asarray(timesteps).dtype, numpy.integer)
        # Second-order schedulers such as Heun repeat each inner timestep.
        # A custom list names each step once.
        timesteps = numpy.asarray(timesteps, dtype=float)
        if timesteps.size > 1:
            timesteps = timesteps[numpy.concatenate(([True], timesteps[1:] != timesteps[:-1]))]

        if isinstance(val, str):
            interpreter = _eval.standard_interpreter(
                symtable=_eval.safe_builtins()
            )
            interpreter.symtable['np'] = numpy
            interpreter.symtable['timesteps'] = numpy.asarray(timesteps, dtype=float)
            try:
                val = interpreter.eval(val, show_errors=False, raise_errors=True)
            except Exception as e:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Error interpreting timesteps expression "{val}":\n{e}'
                ) from e

            if not isinstance(val, collections.abc.Iterable) or isinstance(val, (str, bytes)):
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Timesteps expression for the {model_title} model did not '
                    f'evaluate to an array, got: {val}'
                )
            expression = True
        else:
            expression = False

        # Integer schedulers index the training steps. An expression such as
        # ``timesteps * 0.9`` is rounded to them; a typed fraction is an error.
        # Euler, Heun, and FlowMatch interpolate and keep fractions.
        kind = 'non-negative integers' if integer else 'non-negative numbers'
        result = []
        for item in val:
            try:
                numeric = float(item)
            except (TypeError, ValueError) as e:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Timesteps for the {model_title} model must be {kind}.') from e
            if not numpy.isfinite(numeric) or numeric < 0:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Timesteps for the {model_title} model must be {kind}.')
            if integer:
                if expression:
                    numeric = float(round(numeric))
                elif not numeric.is_integer():
                    raise _pipelines.UnsupportedPipelineConfigError(
                        f'Timesteps for the {model_title} model must be {kind}.')
                result.append(int(numeric))
            else:
                result.append(int(numeric) if numeric.is_integer() else numeric)
        return _schedules._check_timesteps(result, scheduler, f'The {model_title} model')

    def _call_torch(self, pipeline_args, user_args: _arguments.GenerationArguments):
        self._check_for_invalid_model_specific_opts(user_args)

        prompt: _prompt.Prompt = _types.default(user_args.prompt, _prompt.Prompt())

        pipeline_args['prompt'] = prompt.positive if prompt.positive else ''
        pipeline_args['negative_prompt'] = prompt.negative

        self._get_sdxl_conditioning_args(self._pipeline, pipeline_args, user_args)

        prompt_weighter = self._get_prompt_weighter(user_args)

        prompt_weighter_pop_args = self._set_prompt_weighter_extra_supported_args(
            pipeline_args=pipeline_args,
            prompt_weighter=prompt_weighter,
            diffusion_args=user_args,
            second_model=False
        )

        if _enums.model_type_is_sd3_family(self.model_type):

            self._set_non_universal_pipeline_arg(self._pipeline,
                                                 pipeline_args, user_args,
                                                 'max_sequence_length', 'max_sequence_length',
                                                 '--max-sequence-length')

            self._set_non_universal_pipeline_arg(self._pipeline,
                                                 pipeline_args, user_args,
                                                 'prompt_2', 'second_prompt',
                                                 '--second-prompts',
                                                 transform=lambda p: p.positive)

            self._set_non_universal_pipeline_arg(self._pipeline,
                                                 pipeline_args, user_args,
                                                 'negative_prompt_2', 'second_prompt',
                                                 '--second-prompts',
                                                 transform=lambda p: p.negative)

            self._set_non_universal_pipeline_arg(self._pipeline,
                                                 pipeline_args, user_args,
                                                 'prompt_3', 'third_prompt',
                                                 '--third-prompts',
                                                 transform=lambda p: p.positive)

            self._set_non_universal_pipeline_arg(self._pipeline,
                                                 pipeline_args, user_args,
                                                 'negative_prompt_3', 'third_prompt',
                                                 '--third-prompts',
                                                 transform=lambda p: p.negative)

        else:
            self._set_non_universal_pipeline_arg(self._pipeline,
                                                 pipeline_args, user_args,
                                                 'prompt_2', 'second_prompt',
                                                 '--second-prompts',
                                                 transform=lambda p: p.positive)

            self._set_non_universal_pipeline_arg(self._pipeline,
                                                 pipeline_args, user_args,
                                                 'negative_prompt_2', 'second_prompt',
                                                 '--second-prompts',
                                                 transform=lambda p: p.negative)

        self._set_non_universal_pipeline_arg(self._pipeline,
                                             pipeline_args, user_args,
                                             'pag_scale', 'pag_scale',
                                             '--pag-scale')

        self._set_non_universal_pipeline_arg(self._pipeline,
                                             pipeline_args, user_args,
                                             'pag_adaptive_scale', 'pag_adaptive_scale',
                                             '--pag-adaptive-scale')

        self._set_non_universal_pipeline_arg(self._pipeline,
                                             pipeline_args, user_args,
                                             'guidance_rescale', 'guidance_rescale',
                                             '--guidance-rescales')

        self._set_schedule_pipeline_args(pipeline_args, user_args)

        self._set_non_universal_pipeline_arg(self._pipeline,
                                             pipeline_args, user_args,
                                             'clip_skip', 'clip_skip',
                                             '--clip-skips')

        self._set_non_universal_pipeline_arg(self._pipeline,
                                             pipeline_args, user_args,
                                             'image_guidance_scale', 'image_guidance_scale',
                                             '--image-guidance-scales')

        self._set_non_universal_pipeline_arg(self._pipeline,
                                             pipeline_args, user_args,
                                             'ip_adapter_image', 'ip_adapter_images',
                                             'IP Adapter images')

        if user_args.ip_adapter_images is not None:
            if not self._parsed_ip_adapter_uris:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Cannot specify IP Adapter images without loading any IP Adapter models.'
                )

            if _enums.model_type_is_sd3_family(self.model_type):
                self._pipeline.set_ip_adapter_scale(self._parsed_ip_adapter_uris[0].scale)
            else:
                self._pipeline.set_ip_adapter_scale([u.scale for u in self._parsed_ip_adapter_uris])

        batch_size = _types.default(user_args.batch_size, 1)

        # Adjust batch size to match raw latents if provided
        if 'latents' in pipeline_args:
            latents_batch_size = pipeline_args['latents'].shape[0]
            if latents_batch_size != batch_size:
                batch_size = latents_batch_size
                if user_args.batch_size is not None:
                    # only warn if the user specified a value
                    _messages.warning(
                        f'Setting --batch-size to {batch_size} because '
                        f'raw latents batch size did not match the specified batch size.'
                    )

        if user_args.images:
            if batch_size % len(user_args.images) != 0:
                batch_size = len(user_args.images)
                if user_args.batch_size is not None:
                    # only warn if the user specified a value
                    _messages.warning(
                        f'Setting --batch-size to {batch_size} because '
                        f'given batch size did not divide evenly with the '
                        f'provided number of input images.'
                    )

        if not _enums.model_type_is_upscaler_x2(self._model_type):
            pipeline_args['num_images_per_prompt'] = batch_size
        else:
            in_img_cnt = len(pipeline_args['image'])
            if batch_size > in_img_cnt:
                batch_mul = batch_size // in_img_cnt
            else:
                batch_mul = 1

            in_imgs = pipeline_args['image'] * batch_mul
            num_prompts = len(in_imgs)
            pipeline_args['image'] = in_imgs

            pipeline_args['prompt'] = \
                [pipeline_args['prompt']] * num_prompts

            if pipeline_args.get('negative_prompt', None) is not None:
                pipeline_args['negative_prompt'] = \
                    [pipeline_args['negative_prompt']] * num_prompts

        generator = pipeline_args['generator']

        if isinstance(self._pipeline, diffusers.StableDiffusionInpaintPipelineLegacy):
            # Not necessary, will cause an error
            pipeline_args.pop('width', None)
            pipeline_args.pop('height', None)

        has_controlnet = hasattr(self._pipeline, 'controlnet')

        has_t2i_adapter = hasattr(self._pipeline, 'adapter') and \
                          isinstance(self._pipeline.adapter,
                                     (diffusers.T2IAdapter, diffusers.MultiAdapter))

        sd_edit = user_args.sdxl_refiner_edit or \
                  has_controlnet or has_t2i_adapter or \
                  self._parsed_adetailer_detector_uris or \
                  isinstance(self._pipeline,
                             (diffusers.StableDiffusionXLInpaintPipeline,
                              diffusers.StableDiffusionXLPAGInpaintPipeline))

        if has_controlnet:
            is_xl_union_model = isinstance(
                self._pipeline.controlnet, diffusers.ControlNetUnionModel) \
                                and len(self.controlnet_uris) > 1

            pipeline_args.update({
                'controlnet_conditioning_scale': self._get_controlnet_conditioning_scale(),
                'control_guidance_start': self._get_controlnet_guidance_start()[0] if
                is_xl_union_model else self._get_controlnet_guidance_start(),
                'control_guidance_end': self._get_controlnet_guidance_end()[0] if
                is_xl_union_model else self._get_controlnet_guidance_end()
            })

            if 'control_mode' in inspect.signature(self._pipeline.__call__).parameters:
                pipeline_args['control_mode'] = self._get_controlnet_mode()

        if has_t2i_adapter:
            pipeline_args['adapter_conditioning_scale'] = \
                self._get_adapter_conditioning_scale()

            # T2I adapters require a specific number of input channels
            # in the PIL image, or they will choke, we need to convert
            # it to a 1 channel image if the T2I Adapter model only
            # expects 1 channel

            if isinstance(self._pipeline.adapter, diffusers.T2IAdapter):
                if hasattr(self._pipeline.adapter.config, 'in_channels'):
                    if self._pipeline.adapter.config.in_channels == 1:
                        pipeline_args['image'] = pipeline_args['image'][0].convert('L')

            elif isinstance(self._pipeline.adapter, diffusers.MultiAdapter):
                pipeline_args['image'] = list(pipeline_args['image'])
                for idx, adapter in enumerate(self._pipeline.adapter.adapters):
                    if hasattr(adapter.config, 'in_channels'):
                        if adapter.config.in_channels == 1:
                            pipeline_args['image'][idx] = pipeline_args['image'][idx].convert('L')

        def generate_asdff():
            return self._call_asdff(
                user_args=user_args,
                pipeline_args=pipeline_args,
                batch_size=batch_size,
                prompt_weighter=prompt_weighter
            )

        if self._sdxl_refiner_pipeline is None:
            ras_args = self._get_sd3_ras_args(user_args)

            with _freeu(self._pipeline, user_args.freeu_params), \
                    _ras.sd3_ras_context(self._pipeline, args=ras_args, enabled=user_args.ras), \
                    _deep_cache_context(self._pipeline,
                                        cache_interval=_types.default(
                                            user_args.deep_cache_interval, _constants.DEFAULT_DEEP_CACHE_INTERVAL),
                                        cache_branch_id=_types.default(
                                            user_args.deep_cache_branch_id, _constants.DEFAULT_DEEP_CACHE_BRANCH_ID),
                                        enabled=user_args.deep_cache), \
                    _hi_diffusion(self._pipeline,
                                  generator=generator,
                                  enabled=user_args.hi_diffusion,
                                  no_raunet=user_args.hi_diffusion_no_raunet,
                                  no_window_attn=user_args.hi_diffusion_no_win_attn), \
                    _sada_context(self._pipeline,
                                  width=self._inference_width,
                                  height=self._inference_height,
                                  enabled=user_args.sada,
                                  **self._get_sada_args(user_args)), \
                    self._forced_schedule_context(self._pipeline), \
                    _denoise_range_mod.denoise_range(
                        self._pipeline,
                        user_args.denoising_start,
                        user_args.denoising_end,
                        image_is_latents=bool(
                            user_args.images and _torchutil.is_tensor(user_args.images[0]))):

                if self._parsed_adetailer_detector_uris:
                    return generate_asdff()
                else:
                    output_type = 'latent' if user_args.output_latents else 'pil'

                    pipeline_output = self._call_pipeline_with_cache_dit(
                        pipeline=self._pipeline,
                        user_args=user_args,
                        prompt_weighter=prompt_weighter,
                        device=self._device,
                        output_type=output_type,
                        **pipeline_args
                    )
                    return self._create_pipeline_result(
                        pipeline_output, output_type, user_args, pipeline_args
                    )

        if user_args.denoising_start is not None or user_args.denoising_end is not None:
            raise _pipelines.UnsupportedPipelineConfigError(
                'denoising_start and denoising_end are not supported when using an SDXL refiner.'
            )

        high_noise_fraction = _types.default(user_args.sdxl_high_noise_fraction,
                                             _constants.DEFAULT_SDXL_HIGH_NOISE_FRACTION)

        if sd_edit:
            i_start = dict()
            i_end = dict()
        else:
            i_start = {'denoising_start': high_noise_fraction}
            i_end = {'denoising_end': high_noise_fraction}

        output_type = 'latent'
        if isinstance(self._sdxl_refiner_pipeline,
                      diffusers.StableDiffusionXLPAGInpaintPipeline):
            # cannot handle latent input
            output_type = 'pil'

        with _freeu(self._pipeline, user_args.freeu_params), \
                _deep_cache_context(self._pipeline,
                                    cache_interval=_types.default(
                                        user_args.deep_cache_interval, _constants.DEFAULT_DEEP_CACHE_INTERVAL),
                                    cache_branch_id=_types.default(
                                        user_args.deep_cache_branch_id, _constants.DEFAULT_DEEP_CACHE_BRANCH_ID),
                                    enabled=user_args.deep_cache), \
                _hi_diffusion(self._pipeline,
                              generator=generator,
                              enabled=user_args.hi_diffusion,
                              no_raunet=user_args.hi_diffusion_no_raunet,
                              no_window_attn=user_args.hi_diffusion_no_win_attn), \
                _sada_context(self._pipeline,
                              width=self._inference_width,
                              height=self._inference_height,
                              enabled=user_args.sada,
                              **self._get_sada_args(user_args)):

            if self._parsed_adetailer_detector_uris:
                image = generate_asdff().images
            else:
                image = self._call_pipeline_with_cache_dit(
                    pipeline=self._pipeline,
                    user_args=user_args,
                    device=self._device,
                    prompt_weighter=prompt_weighter,
                    output_type=output_type,
                    **pipeline_args,
                    **i_end
                ).images

        pipeline_args['image'] = image

        if not isinstance(self._sdxl_refiner_pipeline,
                          (diffusers.StableDiffusionXLInpaintPipeline,
                           diffusers.StableDiffusionXLPAGInpaintPipeline)):
            # Width / Height not necessary for any other refiner
            if not (isinstance(self._pipeline,
                               (diffusers.StableDiffusionXLImg2ImgPipeline,
                                diffusers.StableDiffusionXLPAGImg2ImgPipeline,
                                diffusers.KolorsImg2ImgPipeline)) and
                    isinstance(self._sdxl_refiner_pipeline,
                               (diffusers.StableDiffusionXLImg2ImgPipeline,
                                diffusers.StableDiffusionXLPAGImg2ImgPipeline))):
                # Width / Height does not get passed to img2img
                pipeline_args.pop('width', None)
                pipeline_args.pop('height', None)

        # Or any of these
        self._pop_sdxl_conditioning_args(pipeline_args)
        pipeline_args.pop('ip_adapter_image', None)
        pipeline_args.pop('guidance_rescale', None)
        pipeline_args.pop('sigmas', None)
        pipeline_args.pop('timesteps', None)
        pipeline_args.pop('controlnet_conditioning_scale', None)
        pipeline_args.pop('control_guidance_start', None)
        pipeline_args.pop('control_guidance_end', None)
        pipeline_args.pop('image_guidance_scale', None)
        pipeline_args.pop('control_image', None)

        # these are only passed if set for the refiner specifically
        pipeline_args.pop('pag_scale', None)
        pipeline_args.pop('pag_adaptive_scale', None)

        # we will handle the strength parameter if it is necessary below
        pipeline_args.pop('strength', None)

        # We do not want to override the refiner secondary prompt
        # with that of --second-prompts by default
        pipeline_args.pop('prompt_2', None)
        pipeline_args.pop('negative_prompt_2', None)

        if prompt_weighter_pop_args:
            for arg_name in prompt_weighter_pop_args:
                if arg_name in pipeline_args:
                    pipeline_args.pop(arg_name)

        second_model_prompt_weighter = self._get_second_model_prompt_weighter(user_args)

        self._set_prompt_weighter_extra_supported_args(
            pipeline_args=pipeline_args,
            prompt_weighter=second_model_prompt_weighter,
            diffusion_args=user_args,
            second_model=True
        )

        self._set_non_universal_pipeline_arg(
            self._sdxl_refiner_pipeline,
            pipeline_args, user_args,
            'prompt', 'second_model_prompt',
            '--second-model-prompts',
            transform=lambda p: p.positive)

        self._set_non_universal_pipeline_arg(
            self._sdxl_refiner_pipeline,
            pipeline_args, user_args,
            'negative_prompt', 'second_model_prompt',
            '--second-model-prompts',
            transform=lambda p: p.negative)

        self._set_non_universal_pipeline_arg(
            self._sdxl_refiner_pipeline,
            pipeline_args, user_args,
            'prompt_2', 'second_model_second_prompt',
            '--second-model-second-prompts',
            transform=lambda p: p.positive)

        self._set_non_universal_pipeline_arg(
            self._sdxl_refiner_pipeline,
            pipeline_args, user_args,
            'negative_prompt_2', 'second_model_second_prompt',
            '--second-model-second-prompts',
            transform=lambda p: p.negative)

        self._get_sdxl_conditioning_args(
            self._sdxl_refiner_pipeline,
            pipeline_args, user_args,
            user_prefix='refiner')

        self._set_non_universal_pipeline_arg(
            self._sdxl_refiner_pipeline,
            pipeline_args, user_args,
            'guidance_rescale', 'sdxl_refiner_guidance_rescale',
            '--sdxl-refiner-guidance-rescales')

        if user_args.second_model_inference_steps is not None:
            pipeline_args['num_inference_steps'] = user_args.second_model_inference_steps

        self._set_non_universal_pipeline_arg(
            self._sdxl_refiner_pipeline,
            pipeline_args, user_args,
            'sigmas', 'sdxl_refiner_sigmas',
            '--sdxl-refiner-sigmas',
            transform=functools.partial(
                self._sigmas_eval,
                'refiner',
                self._sdxl_refiner_pipeline,
                pipeline_args.get('num_inference_steps', _constants.DEFAULT_FALLBACK_INFERENCE_STEPS)
            )
        )
        steps = self._schedule_step_count(
            self._sdxl_refiner_pipeline, pipeline_args, user_args.sdxl_refiner_sigmas)
        if steps:
            pipeline_args['num_inference_steps'] = steps
            user_args.second_model_inference_steps = steps

        if user_args.sdxl_refiner_pag_scale is not None:
            pipeline_args['pag_scale'] = user_args.sdxl_refiner_pag_scale

        if user_args.sdxl_refiner_pag_adaptive_scale is not None:
            pipeline_args['pag_adaptive_scale'] = user_args.sdxl_refiner_pag_adaptive_scale

        if user_args.second_model_guidance_scale is not None:
            pipeline_args['guidance_scale'] = user_args.second_model_guidance_scale

        if user_args.sdxl_refiner_guidance_rescale is not None:
            pipeline_args['guidance_rescale'] = user_args.sdxl_refiner_guidance_rescale

        if user_args.sdxl_refiner_clip_skip is not None:
            pipeline_args['clip_skip'] = user_args.sdxl_refiner_clip_skip

        if sd_edit:
            strength = float(decimal.Decimal('1.0') - decimal.Decimal(str(high_noise_fraction)))

            if strength <= 0.0:
                strength = 0.2
                _messages.warning(
                    f'Refiner edit mode image seed strength (1.0 - high-noise-fraction) '
                    f'was calculated at <= 0.0, defaulting to {strength}'
                )
            else:
                _messages.log(f'Running refiner in edit mode with '
                              f'refiner image seed strength = {strength}, IE: (1.0 - high-noise-fraction)')

            inference_steps = pipeline_args.get('num_inference_steps')

            if (strength * inference_steps) < 1.0:
                strength = 1.0 / inference_steps
                _messages.warning(
                    f'Refiner edit mode image seed strength (1.0 - high-noise-fraction) * inference-steps '
                    f'was calculated at < 1, defaulting to (1.0 / inference-steps): {strength}'
                )

            pipeline_args['strength'] = strength

        if isinstance(self._sdxl_refiner_pipeline.scheduler, diffusers.LCMScheduler):
            # This will error out catastrophically if we let it happen.

            original_steps = self._sdxl_refiner_pipeline.scheduler.config['original_inference_steps']
            inference_steps = pipeline_args.get('num_inference_steps')

            if sd_edit:
                float_limit = strength * original_steps
                limit = int(math.floor(float_limit))
                if limit < inference_steps:
                    _messages.warning(
                        f'Refiner inference-steps is being reduced to {limit} '
                        f'due to LCMScheduler requirements. "LCMScheduler;original-inference-steps={original_steps}" and '
                        f'refiner inference-steps must less than or equal to "strength" (inverse high-noise-fraction) * original-inference-steps. '
                        f'i.e. refiner inference-steps <= ({strength} * {original_steps} = {float_limit}).'
                    )
            else:
                limit = original_steps
                if limit < inference_steps:
                    _messages.warning(
                        f'Refiner inference-steps is being reduced to {limit} '
                        f'due to LCMScheduler requirements. "LCMScheduler;original-inference-steps={original_steps}" and '
                        f'refiner inference-steps must less than or equal to that.'
                    )

            pipeline_args['num_inference_steps'] = limit

        with _freeu(self._sdxl_refiner_pipeline, user_args.sdxl_refiner_freeu_params), \
                _deep_cache_context(self._sdxl_refiner_pipeline,
                                    cache_interval=_types.default(
                                        user_args.sdxl_refiner_deep_cache_interval,
                                        _constants.DEFAULT_SDXL_REFINER_DEEP_CACHE_INTERVAL),
                                    cache_branch_id=_types.default(
                                        user_args.sdxl_refiner_deep_cache_branch_id,
                                        _constants.DEFAULT_SDXL_REFINER_DEEP_CACHE_BRANCH_ID),
                                    enabled=user_args.sdxl_refiner_deep_cache):

            output_type = 'latent' if user_args.output_latents else 'pil'

            pipeline_output = self._call_pipeline_with_cache_dit(
                pipeline=self._sdxl_refiner_pipeline,
                user_args=user_args,
                device=self._device,
                prompt_weighter=self._get_second_model_prompt_weighter(user_args),
                output_type=output_type,
                **pipeline_args,
                **i_start
            )

            return self._create_pipeline_result(
                pipeline_output, output_type, user_args, pipeline_args
            )

    def _get_sd3_ras_args(self, user_args) -> _ras.RASArgs | None:
        if user_args.ras:
            ras_args = _ras.RASArgs(
                num_inference_steps=user_args.inference_steps,
                patch_size=self._pipeline.transformer.config.patch_size,
                sample_ratio=_types.default(user_args.ras_sample_ratio, _constants.DEFAULT_RAS_SAMPLE_RATIO),
                high_ratio=_types.default(user_args.ras_high_ratio, _constants.DEFAULT_RAS_HIGH_RATIO),
                starvation_scale=_types.default(user_args.ras_starvation_scale,
                                                _constants.DEFAULT_RAS_STARVATION_SCALE),
                error_reset_steps=_types.default(user_args.ras_error_reset_steps,
                                                 _constants.DEFAULT_RAS_ERROR_RESET_STEPS),
                width=self._inference_width,
                height=self._inference_height,
                enable_index_fusion=user_args.ras_index_fusion,
                metric=_types.default(user_args.ras_metric, _constants.DEFAULT_RAS_METRIC),
                scheduler_start_step=_types.default(user_args.ras_start_step, _constants.DEFAULT_RAS_START_STEP),
                scheduler_end_step=_types.default(user_args.ras_end_step, user_args.inference_steps),
                skip_num_step=_types.default(
                    user_args.ras_skip_num_step, _constants.DEFAULT_RAS_SKIP_NUM_STEP),
                skip_num_step_length=_types.default(
                    user_args.ras_skip_num_step_length, _constants.DEFAULT_RAS_SKIP_NUM_STEP_LENGTH),
                replace_with_flash_attn=_ras.flash_attn_usable()
            )
        else:
            ras_args = None
        return ras_args

    def _get_sada_args(self, user_args: _arguments.GenerationArguments) -> dict:
        import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
        return _featuredefaults.sada_values(user_args, self.model_type)

    def recall_main_pipeline(self) -> _pipelines.PipelineCreationResult:
        """
        Fetch the last used main pipeline creation result, possibly the pipeline
        will be recreated if no longer in the in memory cache. If there is no
        pipeline currently created, which will be the case if an image was
        never generated yet, :py:exc:`RuntimeError` will be raised.

        :raises RuntimeError:

        :return: :py:class:`dgenerate.pipelinewrapper.PipelineCreationResult`
        """

        if self._recall_main_pipeline is None:
            raise RuntimeError('Cannot recall main pipeline as one has not been created.')

        return self._recall_main_pipeline()

    def recall_secondary_pipeline(self) -> _pipelines.PipelineCreationResult:
        """
        Fetch the last used refiner / stable cascade decoder pipeline creation result,
        possibly the pipeline will be recreated if no longer in the in memory cache.
        If there is no refiner / decoder pipeline currently created, which will be the
        case if an image was never generated yet or a refiner / decoder model was not
        specified, :py:exc:`RuntimeError` will be raised.

        :raises RuntimeError:

        :return: :py:class:`dgenerate.pipelinewrapper.PipelineCreationResult`
        """

        if self._recall_secondary_pipeline is None:
            raise RuntimeError('Cannot recall refiner pipeline as one has not been created.')

        return self._recall_secondary_pipeline()

    def _default_pag_applied_layers(self, pipeline):
        """Remember the layer list the pipeline was constructed with.

        A cached pipeline is the same object. A later call that omits
        ``--pag-applied-layers`` has to put this list back, or it keeps
        whatever the previous call wrote.
        """
        if pipeline is None or not hasattr(pipeline, 'pag_applied_layers'):
            return None
        saved = getattr(pipeline, '_dgenerate_default_pag_applied_layers', None)
        if saved is None:
            saved = list(pipeline.pag_applied_layers)
            pipeline._dgenerate_default_pag_applied_layers = saved
        return saved

    def _apply_pag_applied_layers(self, pipeline, layers, option='--pag-applied-layers'):
        """Point an already loaded PAG pipeline at one layer set.

        ``layers`` of ``None`` restores the constructor default. Preserves the
        attention processors chosen when the pipeline was built. SD3 uses
        joint-attention processors; the method default would replace them.
        """
        default_layers = self._default_pag_applied_layers(pipeline)
        if not layers:
            if not default_layers:
                return
            layers = default_layers
        if pipeline is None or not hasattr(pipeline, 'set_pag_applied_layers'):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'{option} is not supported by the loaded pipeline.')

        processors = getattr(pipeline, '_pag_attn_processors', None)
        try:
            if processors is None:
                pipeline.set_pag_applied_layers(list(layers))
            else:
                pipeline.set_pag_applied_layers(
                    list(layers), pag_attn_processors=processors)
        except ValueError as e:
            raise _pipelines.UnsupportedPipelineConfigError(str(e)) from e

    def _lazy_init_pipeline(self, args: _arguments.GenerationArguments):

        pag = (args.pag_scale is not None or args.pag_adaptive_scale is not None
               or bool(args.pag_applied_layers))
        sdxl_refiner_pag = (
            args.sdxl_refiner_pag_scale is not None
            or args.sdxl_refiner_pag_adaptive_scale is not None
            or bool(args.sdxl_refiner_pag_applied_layers))
        pipeline_type = self._resolve_pipeline_type(
            args, self._model_type, self._parsed_adetailer_detector_uris)

        if self._pipeline is not None:
            if (self._pipeline_type == pipeline_type
                    and self._pipeline_pag == pag
                    and self._sdxl_refiner_pag == sdxl_refiner_pag):
                return False

        if pag:
            if not _enums.model_type_supports_pag(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Perturbed attention guidance (pag arguments) are only supported with '
                    '--model-type sd, sdxl, kolors (txt2img), and sd3.')

            if self.t2i_adapter_uris:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Perturbed attention guidance (pag* arguments) are is not supported '
                    'with --t2i-adapters.')

            args.pag_scale = _types.default(
                args.pag_scale, _constants.DEFAULT_PAG_SCALE)
            args.pag_adaptive_scale = _types.default(
                args.pag_adaptive_scale, _constants.DEFAULT_PAG_ADAPTIVE_SCALE)

        if sdxl_refiner_pag:
            if not self._sdxl_refiner_uri:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'sdxl_refiner_pag* arguments are not supported when '
                    'an SDXL refiner is not specified.')

            args.sdxl_refiner_pag_scale = _types.default(
                args.sdxl_refiner_pag_scale, _constants.DEFAULT_SDXL_REFINER_PAG_SCALE)
            args.sdxl_refiner_pag_adaptive_scale = _types.default(
                args.sdxl_refiner_pag_adaptive_scale, _constants.DEFAULT_SDXL_REFINER_PAG_ADAPTIVE_SCALE)

        self._pipeline_type = pipeline_type
        self._pipeline_pag = pag
        self._sdxl_refiner_pag = sdxl_refiner_pag

        self._recall_main_pipeline = None
        self._recall_secondary_pipeline = None

        if self._parsed_adetailer_detector_uris:
            pipeline_type = _enums.PipelineType.INPAINT

        if _enums.model_type_is_s_cascade(self._model_type):

            if self._s_cascade_decoder_uri is None:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Stable Cascade must be used with a decoder model.')

            self._recall_main_pipeline = _pipelines.PipelineFactory(
                model_path=self._model_path,
                model_type=self._model_type,
                pipeline_type=pipeline_type,
                subfolder=self._subfolder,
                revision=self._revision,
                variant=self._variant,
                dtype=self._dtype,
                original_config=self._original_config,
                unet_uri=self._unet_uri,
                vae_uri=self._vae_uri,
                lora_uris=self._lora_uris,
                lora_fuse_scale=self._lora_fuse_scale,
                lora_disk_fuse=self._lora_disk_fuse,
                quantizer_uri=self._quantizer_uri,
                quantizer_map=self._quantizer_map,
                safety_checker=self._safety_checker,
                auth_token=self._auth_token,
                device=self._device,
                sequential_cpu_offload=self._model_sequential_offload,
                model_cpu_offload=self._model_cpu_offload,
                model_group_offload=self._model_group_offload,
                torch_compile=self._torch_compile,
                local_files_only=self._local_files_only,
                extra_modules=self._model_extra_modules
            )
            creation_result = self._recall_main_pipeline()
            self._pipeline = creation_result.pipeline

            decoder_path, decoder_subfolder = _hfhub.materialize_named_weight(
                self._parsed_s_cascade_decoder_uri.model,
                weight_name=self._parsed_s_cascade_decoder_uri.weight_name,
                revision=self._parsed_s_cascade_decoder_uri.revision,
                subfolder=self._parsed_s_cascade_decoder_uri.subfolder,
                local_files_only=self._local_files_only,
                auth_token=self._auth_token)
            self._recall_secondary_pipeline = _pipelines.PipelineFactory(
                model_path=decoder_path,
                model_type=_enums.ModelType.S_CASCADE_DECODER,
                pipeline_type=_enums.PipelineType.TXT2IMG,
                subfolder=decoder_subfolder,
                revision=self._parsed_s_cascade_decoder_uri.revision,
                unet_uri=self._second_model_unet_uri,
                text_encoder_uris=self._second_model_text_encoder_uris,
                quantizer_uri=self._second_model_quantizer_uri,
                quantizer_map=self._second_model_quantizer_map,

                variant=self._parsed_s_cascade_decoder_uri.variant if
                self._parsed_s_cascade_decoder_uri.variant is not None else self._variant,

                dtype=self._parsed_s_cascade_decoder_uri.dtype if
                self._parsed_s_cascade_decoder_uri.dtype is not None else self._dtype,

                original_config=self._second_model_original_config,
                safety_checker=self._safety_checker,
                extra_modules=self._second_model_extra_modules,
                auth_token=self._auth_token,
                device=self._device,
                local_files_only=self._local_files_only,
                model_cpu_offload=self._second_model_cpu_offload,
                sequential_cpu_offload=self._second_model_sequential_offload,
                model_group_offload=self._second_model_group_offload,
                torch_compile=self._torch_compile,
)

            creation_result = self._recall_secondary_pipeline()
            self._s_cascade_decoder_pipeline = creation_result.pipeline

        elif self._sdxl_refiner_uri is not None:

            self._recall_main_pipeline = _pipelines.PipelineFactory(
                model_path=self._model_path,
                model_type=self._model_type,
                pipeline_type=pipeline_type,
                subfolder=self._subfolder,
                revision=self._revision,
                variant=self._variant,
                dtype=self._dtype,
                original_config=self._original_config,
                unet_uri=self._unet_uri,
                vae_uri=self._vae_uri,
                lora_uris=self._lora_uris,
                lora_fuse_scale=self._lora_fuse_scale,
                lora_disk_fuse=self._lora_disk_fuse,
                image_encoder_uri=self._image_encoder_uri,
                ip_adapter_uris=self._ip_adapter_uris,
                textual_inversion_uris=self._textual_inversion_uris,
                text_encoder_uris=self._text_encoder_uris,
                controlnet_uris=self._controlnet_uris,
                control_lora_uris=self._control_lora_uris,
                control_lora_fuse_scale=self._control_lora_fuse_scale,
                t2i_adapter_uris=self._t2i_adapter_uris,
                quantizer_uri=self._quantizer_uri,
                quantizer_map=self._quantizer_map,
                pag=pag,
                safety_checker=self._safety_checker,
                auth_token=self._auth_token,
                device=self._device,
                local_files_only=self._local_files_only,
                extra_modules=self._model_extra_modules,
                model_cpu_offload=self._model_cpu_offload,
                sequential_cpu_offload=self._model_sequential_offload,
                model_group_offload=self._model_group_offload,
                torch_compile=self._torch_compile,
)

            creation_result = self._recall_main_pipeline()
            self._pipeline = creation_result.pipeline
            self._parsed_controlnet_uris = creation_result.parsed_controlnet_uris
            self._parsed_t2i_adapter_uris = creation_result.parsed_t2i_adapter_uris

            if pipeline_type is _enums.PipelineType.TXT2IMG or self._parsed_adetailer_detector_uris:
                refiner_pipeline_type = _enums.PipelineType.IMG2IMG
            else:
                refiner_pipeline_type = pipeline_type

            if self._pipeline is not None:

                if _enums.model_type_is_sdxl_family(self.model_type):
                    refiner_extra_modules = {'vae': self._pipeline.vae,
                                             'text_encoder_2': self._pipeline.text_encoder_2}
                else:
                    refiner_extra_modules = {'vae': self._pipeline.vae}

                if self._second_model_extra_modules is not None:
                    refiner_extra_modules.update(self._second_model_extra_modules)

            else:
                refiner_extra_modules = self._second_model_extra_modules

            refiner_path, refiner_subfolder = _hfhub.materialize_named_weight(
                self._parsed_sdxl_refiner_uri.model,
                weight_name=self._parsed_sdxl_refiner_uri.weight_name,
                revision=self._parsed_sdxl_refiner_uri.revision,
                subfolder=self._parsed_sdxl_refiner_uri.subfolder,
                local_files_only=self._local_files_only,
                auth_token=self._auth_token)
            self._recall_secondary_pipeline = _pipelines.PipelineFactory(
                model_path=refiner_path,
                model_type=_enums.ModelType.SDXL,
                pipeline_type=refiner_pipeline_type,
                subfolder=refiner_subfolder,
                revision=self._parsed_sdxl_refiner_uri.revision,
                unet_uri=self._second_model_unet_uri,
                text_encoder_uris=self._second_model_text_encoder_uris,
                quantizer_uri=self._second_model_quantizer_uri,
                quantizer_map=self._second_model_quantizer_map,

                variant=self._parsed_sdxl_refiner_uri.variant if
                self._parsed_sdxl_refiner_uri.variant is not None else self._variant,

                dtype=self._parsed_sdxl_refiner_uri.dtype if
                self._parsed_sdxl_refiner_uri.dtype is not None else self._dtype,

                original_config=self._second_model_original_config,
                pag=sdxl_refiner_pag,
                safety_checker=self._safety_checker,
                auth_token=self._auth_token,
                device=self._device,
                extra_modules=refiner_extra_modules,
                local_files_only=self._local_files_only,
                model_cpu_offload=self._second_model_cpu_offload,
                sequential_cpu_offload=self._second_model_sequential_offload,
                model_group_offload=self._second_model_group_offload,
                torch_compile=self._torch_compile
            )
            self._sdxl_refiner_pipeline = self._recall_secondary_pipeline().pipeline
        else:
            import dgenerate.pipelinewrapper.promptenhance as _promptenhance
            self._recall_main_pipeline = _pipelines.PipelineFactory(
                model_path=self._model_path,
                model_type=self._model_type,
                pipeline_type=pipeline_type,
                subfolder=self._subfolder,
                revision=self._revision,
                variant=self._variant,
                dtype=self._dtype,
                original_config=self._original_config,
                unet_uri=self._unet_uri,
                transformer_uri=self._transformer_uri,
                vae_uri=self._vae_uri,
                lora_uris=self._lora_uris,
                lora_fuse_scale=self._lora_fuse_scale,
                lora_disk_fuse=self._lora_disk_fuse,
                image_encoder_uri=self._image_encoder_uri,
                ip_adapter_uris=self._ip_adapter_uris,
                textual_inversion_uris=self._textual_inversion_uris,
                text_encoder_uris=self._text_encoder_uris,
                quantizer_uri=self._quantizer_uri,
                quantizer_map=self._quantizer_map,
                controlnet_uris=self._controlnet_uris,
                control_lora_uris=self._control_lora_uris,
                control_lora_fuse_scale=self._control_lora_fuse_scale,
                t2i_adapter_uris=self._t2i_adapter_uris,
                prompt_upsampler_uri=_promptenhance.separate_prompt_upsampler_uri(
                    self._model_type, args),
                pag=pag,
                safety_checker=self._safety_checker,
                auth_token=self._auth_token,
                device=self._device,
                sequential_cpu_offload=self._model_sequential_offload,
                model_cpu_offload=self._model_cpu_offload,
                model_group_offload=self._model_group_offload,
                torch_compile=self._torch_compile,
                local_files_only=self._local_files_only,
                extra_modules=self._model_extra_modules,
            )

            creation_result = self._recall_main_pipeline()
            self._pipeline = creation_result.pipeline
            self._parsed_controlnet_uris = creation_result.parsed_controlnet_uris
            self._parsed_t2i_adapter_uris = creation_result.parsed_t2i_adapter_uris

        return True

    def _load_prompt_weighter(
            self,
            uri: str,
            model_type: _enums.ModelType,
            dtype: _enums.DataType,
            device: str | None = None
    ):
        return self._prompt_weighter_loader.load(
            uri,
            model_type=model_type,
            dtype=dtype,
            device=device,
            local_files_only=self.local_files_only,
            auth_token=self._auth_token
        )

    def _default_prompt_weighter(self, *sources):
        for source in sources:
            if isinstance(source, str):  # Direct URI case
                return self._load_prompt_weighter(
                    source,
                    model_type=self.model_type,
                    dtype=self._dtype,
                    device=self._device
                )
            elif source is not None and source.weighter:  # Object case with weighter
                return self._load_prompt_weighter(
                    source.weighter,
                    model_type=self.model_type,
                    dtype=self._dtype,
                    device=self._device
                )
        return None

    def _get_prompt_weighter(self, args: _arguments.GenerationArguments):
        # prioritize in descending order
        return self._default_prompt_weighter(
            args.prompt,
            args.prompt_weighter_uri
        )

    def _get_second_model_prompt_weighter(self, args: _arguments.GenerationArguments):
        # prioritize in descending order
        return self._default_prompt_weighter(
            args.second_model_prompt,
            args.second_model_prompt_weighter_uri,
            args.prompt,
            args.prompt_weighter_uri
        )

    def _load_latents_processors_with_batching(self, processors):
        if not processors:
            return None

        processor_chain = [[]]

        for processor in processors:
            if processor != _constants.LATENTS_PROCESSOR_SEP:
                processor_chain[-1].append(processor)
            else:
                processor_chain.append([])

        return [
            self._latents_processor_loader.load(
                p, device=self._device,
                model_type=self._model_type,
                local_files_only=self._local_files_only,
                auth_token=self._auth_token) for p in processor_chain
        ]

    def _process_input_latents(self,
                               title: str, latents: _types.Tensors,
                               processor_uris: _types.OptionalUris
                               ) -> list[torch.Tensor]:
        """
        Process input latents using configured latents input processors.

        :param title: Title for logging purposes
        :param latents: Input latents tensor
        :param processor_uris: List of processor URIs to apply
        :return: Processed latents tensor
        """

        if not processor_uris:
            return list(t.unsqueeze(0) if t.dim() == 3 else t for t in latents)

        processors = self._load_latents_processors_with_batching(processor_uris)

        _messages.debug_log(f'Processing {title} input latents with processors: {processor_uris}')
        if processors is not None:

            processed = []

            for idx, t in enumerate(latents):
                processor = processors[idx] if idx < len(processors) else None

                t = t.unsqueeze(0) if t.dim() == 3 else t

                # Process the latents
                if processor is not None:
                    processed.append(processor.process(self._pipeline, t))
                else:
                    processed.append(t)

        else:
            return []

        self._validate_latent_channels(processed)

        return processed

    def _process_output_latents(self, latents: torch.Tensor, processor_uris: _types.OptionalUris) -> torch.Tensor:
        """
        Process output latents using configured latents output processors.
        
        :param latents: Output latents tensor in unpacked format
        :param processor_uris: List of processor URIs to apply
        :return: Processed latents tensor
        """
        if not processor_uris:
            return latents

        processor = self._latents_processor_loader.load(
            processor_uris,
            model_type=self.model_type,
            device=self.device,
            local_files_only=self.local_files_only,
            auth_token=self._auth_token
        )

        # Ensure proper batch dimension for processing, also always output with a batch dimension

        _messages.debug_log(f'Processing output latents with processors: {processor_uris}')
        if processor is not None:
            return processor.process(self._pipeline, latents.unsqueeze(0) if latents.ndim == 3 else latents)
        else:
            return latents.unsqueeze(0) if latents.ndim == 3 else latents

    def _process_decoded_latents_images(
            self,
            images: _types.Images,
            processor_uris: _types.OptionalUris,
            user_args: _arguments.GenerationArguments) -> list[PIL.Image.Image]:
        """
        Process images decoded from latents using configured image processors.
        
        The processor handles the full flow: pre-resize processing, resizing to user dimensions, post-resize processing.
        
        :param images: List of PIL Images decoded from latents
        :param processor_uris: List of processor URIs to apply
        :param user_args: User arguments containing target dimensions
        :return: Processed images
        """
        if not processor_uris:
            # No processors configured, still need to resize to user dimensions
            return self._resize_images_to_user_dimensions(images, user_args)

        processor = self._decoded_latents_image_processor_loader.load(
            processor_uris,
            device=self.device,
            local_files_only=self.local_files_only,
            auth_token=self._auth_token
        )

        _messages.debug_log(
            f'Processing decoded latents images with processors: {processor_uris}'
        )

        if processor is not None:
            processed_images = []
            for image in images:

                if not _enums.model_type_is_s_cascade_family(self._model_type):

                    target_size = self._calc_image_target_size(image, user_args)

                    # The processor handles pre-resize, resize, and post-resize steps
                    image = processor.process(
                        image,
                        resize_resolution=target_size if target_size != image.size else None,
                        aspect_correct=user_args.aspect_correct,
                        align=self._output_align()
                    )

                else:
                    # just align to 8
                    image = processor.process(image, align=8)

                processed_images.append(image.convert('RGB'))  # Ensure images are in RGB format
            return processed_images
        else:
            # Processor loader returned None, fallback to simple resize
            return self._resize_images_to_user_dimensions(images, user_args)

    @staticmethod
    def _calc_image_target_size(image: PIL.Image.Image, user_args: _arguments.GenerationArguments):
        if user_args.width is not None and user_args.height is not None:
            target_size = (user_args.width, user_args.height)
        elif user_args.width is not None:
            target_size = (user_args.width, image.height)
        elif user_args.height is not None:
            target_size = (image.width, user_args.height)
        else:
            target_size = image.size
        return target_size

    def _create_pipeline_result(self,
                                pipeline_output,
                                output_type: str = 'pil',
                                user_args: _arguments.GenerationArguments = None,
                                pipeline_kwargs: dict = None) -> GenerationResult:
        """
        Create a GenerationResult from pipeline output and process output latents if needed.

        :param pipeline_output: The output from a diffusers pipeline call
        :param output_type: The output type that was used ('pil' or 'latent')
        :param user_args: _arguments.GenerationArguments to get processor URIs from
        :param pipeline_kwargs: Pipeline keyword arguments, used for dimension prioritization
        :return: GenerationResult instance with processed latents if applicable
        """
        # Initialize variables for final object creation
        final_images = None
        final_latents = None

        # Process based on output type
        if output_type == 'latent':
            # Extract latents
            if hasattr(pipeline_output, 'images'):
                raw_latents = pipeline_output.images
            elif self._latents_use_kandinsky5_image_layout() and hasattr(pipeline_output, 'image'):
                raw_latents = pipeline_output.image
            else:
                raw_latents = getattr(pipeline_output, 'latents', None)

            # Normalize latents to torch tensors on CPU
            if raw_latents is not None:
                normalized_latents = []
                for latent in raw_latents:
                    if isinstance(latent, numpy.ndarray):
                        latent_tensor = torch.from_numpy(latent).cpu()
                    elif isinstance(latent, torch.Tensor):
                        latent_tensor = latent.cpu()
                    else:
                        raise TypeError(
                            f"Unexpected latent type: {type(latent)}. Expected numpy.ndarray or torch.Tensor"
                        )
                    normalized_latents.append(latent_tensor)
                final_latents = normalized_latents
        else:
            # Extract PIL images. Layered output is a list of layer lists.
            final_images = getattr(pipeline_output, 'images', None)
            if final_images is None:
                # Kandinsky 5.0 names its image batch ``image`` (singular).
                final_images = getattr(pipeline_output, 'image', None)
            if final_images and isinstance(final_images[0], (list, tuple)):
                flat_images = []
                for group in final_images:
                    flat_images.extend(group)
                final_images = flat_images

        # Process latents if we have them
        if final_latents is not None:
            # Unpack packed-flow / Flux.2 latents to external spatial format
            if (self._latents_use_flux_style_packing()
                    or self._latents_use_qwen21_packing()
                    or self._latents_use_kandinsky5_image_layout()
                    or self._latents_use_hyimage_refiner_layout()
                    or self._latents_use_flux2_packing()
                    or self._latents_use_flux3_packing()):
                # Resolve each dimension in priority order: pipeline kwargs,
                # effective inference dimensions, then the user arguments.
                height = None
                width = None
                if pipeline_kwargs:
                    height = pipeline_kwargs.get('height')
                    width = pipeline_kwargs.get('width')
                if height is None:
                    height = self._inference_height
                if width is None:
                    width = self._inference_width
                if height is None and user_args:
                    height = user_args.height
                if width is None and user_args:
                    width = user_args.width

                unpacked_latents = []
                for latent in final_latents:
                    unpacked_latents.append(
                        self._unpack_output_latents(latent, height, width))
                final_latents = unpacked_latents

            # Apply post-processors if configured
            if user_args and user_args.latents_post_processors:
                if len(final_latents) == 1:
                    # Single latent, process directly
                    processed_latent = self._process_output_latents(
                        final_latents[0], user_args.latents_post_processors
                    )
                    final_latents = [processed_latent]
                else:
                    # Multiple latents, batch them together for processing
                    # Ensure all tensors have batch dimension before concatenating
                    tensors_with_batch = []
                    for latent in final_latents:
                        if latent.ndim == 3:  # [C, H, W] - add batch dimension
                            tensors_with_batch.append(latent.unsqueeze(0))  # [1, C, H, W]
                        else:  # Already has batch dimension
                            tensors_with_batch.append(latent)

                    batched_latents = torch.cat(tensors_with_batch, dim=0)
                    processed_batched = self._process_output_latents(
                        batched_latents, user_args.latents_post_processors
                    )

                    # Split back into individual tensors matching original shapes
                    processed_latents = []
                    start_idx = 0
                    for original_latent in final_latents:
                        # Determine how many batch items this original tensor contributed
                        batch_size = 1 if original_latent.ndim == 3 else original_latent.shape[0]
                        end_idx = start_idx + batch_size

                        processed_tensor = processed_batched[start_idx:end_idx]

                        # If original was 3D, squeeze back to 3D
                        if original_latent.ndim == 3:
                            processed_tensor = processed_tensor.squeeze(0)

                        processed_latents.append(processed_tensor)
                        start_idx = end_idx

                    final_latents = processed_latents

        # Apply inpaint crop pasting if we cropped earlier
        if final_images is not None and self._inpaint_crop_info is not None:
            crop_info = self._inpaint_crop_info

            # Paste generated images back onto originals
            pasted_images = self._paste_inpaint_result(
                original_images=crop_info.original_images,
                generated_images=final_images,
                crop_bounds=crop_info.crop_bounds,
                masks=crop_info.original_masks if crop_info.use_masked else None,
                feather=crop_info.feather
            )

            final_images = pasted_images

            # Clean up temporary crop info
            self._inpaint_crop_info = None
        self._padding_mask_crop = None

        # Create and return the result object at the end
        return GenerationResult(images=final_images, latents=final_latents)

    def _argument_help_check(self, args: _arguments.GenerationArguments):
        scheduler_help = _help.scheduler_is_help(args.scheduler_uri)
        second_model_scheduler_help = _help.scheduler_is_help(args.second_model_scheduler_uri)
        text_encoder_help = _help.text_encoder_is_help(self.text_encoder_uris)
        second_model_text_encoder_help = _help.text_encoder_is_help(self.second_model_text_encoder_uris)
        help_text = []
        model_path = self.model_path

        if scheduler_help or text_encoder_help:
            pipe_class = _pipelines.get_pipeline_class(
                model_type=self.model_type,
                pipeline_type=self._resolve_pipeline_type(
                    args, self.model_type, self._parsed_adetailer_detector_uris),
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
                pag=args.pag_scale is not None or args.pag_adaptive_scale is not None,
                help_mode=True
            )
            if scheduler_help:
                help_text.append(
                    f'Schedulers compatible with: {model_path}\n\n' +
                    _help.get_scheduler_help(
                        pipe_class,
                        help_args=_help.scheduler_is_help_args(
                            args.scheduler_uri),
                        indent=4
                    ))
            if text_encoder_help:
                help_text.append(
                    f'Text encoders compatible with: {model_path}\n\n' +
                    _help.text_encoder_help(
                        pipe_class,
                        indent=4
                    ))

        if second_model_scheduler_help or second_model_text_encoder_help:
            if _enums.model_type_is_minimax_h3(self.model_type):
                # MiniMax-H3 video uses --second-model-scheduler for the audio
                # scheduler. There is no Cascade decoder or SDXL refiner.
                second_pipe_class = _pipelines.get_pipeline_class(
                    model_type=self.model_type,
                    pipeline_type=_enums.PipelineType.TXT2IMG,
                    help_mode=True
                )
                second_model_path = self.model_path
            else:
                second_pipe_class = _pipelines.get_pipeline_class(
                    model_type=_enums.ModelType.SDXL if
                    self.sdxl_refiner_uri else _enums.ModelType.S_CASCADE_DECODER,
                    pipeline_type=_enums.PipelineType.IMG2IMG,
                    unet_uri=self.second_model_unet_uri,
                    vae_uri=self.vae_uri,
                    pag=args.pag_scale is not None or args.pag_adaptive_scale is not None,
                    help_mode=True
                )
                second_model_path = self.sdxl_refiner_uri or self.s_cascade_decoder_uri

            if second_model_scheduler_help:
                help_text.append(
                    f'Schedulers compatible with: {second_model_path}\n\n' +
                    _help.get_scheduler_help(
                        second_pipe_class,
                        help_args=_help.scheduler_is_help_args(
                            args.second_model_scheduler_uri),
                        indent=4
                    ))

            if second_model_text_encoder_help:
                help_text.append(
                    f'Text encoders compatible with: {second_model_path}\n\n' +
                    _help.text_encoder_help(
                        second_pipe_class,
                        indent=4
                    ))

        return '\n\n'.join(help_text)

    def _set_scheduler_and_vae_settings(self, args):
        scheduler_uri = args.scheduler_uri
        second_model_scheduler_uri = _types.default(
            args.second_model_scheduler_uri,
            scheduler_uri
        )
        if _enums.model_type_is_minimax_h3_image(self._model_type):
            import dgenerate.pipelinewrapper.videopipelines.minimax as _minimax_video
            # Like load_scheduler, the URI overlays the checkpoint's scheduler,
            # and a run without one gets the checkpoint's scheduler back.
            if not hasattr(self._pipeline, '_DGENERATE_ORIGINAL_SCHEDULER'):
                self._pipeline._DGENERATE_ORIGINAL_SCHEDULER = self._pipeline.scheduler
            original = self._pipeline._DGENERATE_ORIGINAL_SCHEDULER
            self._pipeline.scheduler = (
                _minimax_video._overlay_scheduler(original, scheduler_uri)
                if scheduler_uri else original)
        else:
            _schedulers.load_scheduler(
                pipeline=self._pipeline,
                scheduler_uri=scheduler_uri
            )
        if self._sdxl_refiner_pipeline:
            _schedulers.load_scheduler(
                pipeline=self._sdxl_refiner_pipeline,
                scheduler_uri=second_model_scheduler_uri
            )
        if self._s_cascade_decoder_pipeline:
            _schedulers.load_scheduler(
                pipeline=self._s_cascade_decoder_pipeline,
                scheduler_uri=second_model_scheduler_uri
            )
        _pipelines.set_vae_tiling_and_slicing(
            pipeline=self._pipeline,
            tiling=args.vae_tiling,
            slicing=args.vae_slicing
        )
        if (_enums.model_type_is_minimax_h3_image(self._model_type)
                and not args.vae_tiling
                and getattr(self._pipeline, 'vae', None) is not None
                and hasattr(self._pipeline.vae, 'enable_tiling')):
            # The image VAE is built to decode in overlapping tiles. A full-frame
            # decode leaves a dark edge on every 16-pixel latent cell.
            self._pipeline.vae.enable_tiling()
            _messages.debug_log(
                'minimax-h3-image keeps VAE tiling enabled. '
                'A full-frame decode draws a grid across the image.')

    def _auto_denoise_range_check(self, args: _arguments.GenerationArguments):
        if _enums.model_type_is_sdxl_family(self._model_type):

            have_latent_input = any(
                _torchutil.is_tensor(i) for i in args.images
            ) if args.images else False

            have_image_input = any(
                isinstance(i, PIL.Image.Image) for i in args.images
            ) if args.images else False

            if args.denoising_start is not None and args.denoising_start != 0.0:
                if args.mask_images and have_latent_input:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        'Denoising start parameter is not supported for SDXL models '
                        'with latent input and inpaint mask images defined. In order '
                        'to refine an inpainted image, just pass in the generated image '
                        'and use normal inpainting mode on it.'
                    )

                if not have_latent_input:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        'Denoising start parameter is not supported for SDXL models '
                        'without latents being passed as image inputs.'
                    )

                if have_image_input:
                    raise _pipelines.UnsupportedPipelineConfigError(
                        'Denoising start parameter is not supported for SDXL models '
                        'with image inputs for img2img, it can only accept latents.'
                    )

    def _auto_latents_check(self, args: _arguments.GenerationArguments):
        if args.output_latents:
            if self.adetailer_detector_uris:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Adetailer does not support outputting to latents.'
                )

            if _enums.model_type_is_floyd_family(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Deep Floyd model types do not support outputting to latents.'
                )
        else:
            if args.latents_post_processors:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Cannot use latents post processors when not outputting to latents.'
                )

        if args.images and any(_torchutil.is_tensor(i) for i in args.images):
            # validation that input type is not mixed happens in _get_pipeline_defaults

            if _enums.model_type_is_floyd_family(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Deep Floyd model types do not support accepting latents as input.'
                )

            if _enums.model_type_is_s_cascade_family(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Stable Cascade does not support accepting latents as input.'
                )

        if args.reference_images and any(_torchutil.is_tensor(i) for i in args.reference_images):
            if _enums.model_type_is_qwen_image_layered(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Qwen-Image Layered does not support accepting latents as input.'
                )
            if _enums.model_type_is_floyd_family(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Deep Floyd model types do not support accepting latents as input.'
                )
            if _enums.model_type_is_s_cascade_family(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Stable Cascade does not support accepting latents as input.'
                )

    def _auto_ras_check(self, args: _arguments.GenerationArguments):
        for prop in args.__dict__.keys():
            if prop.startswith('ras_'):
                value = getattr(args, prop)
                if value is not None or (isinstance(value, bool) and value is True):
                    args.ras = True
                    break

        if args.ras:
            if args.spectrum:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'RAS cannot be used simultaneously with Spectrum.'
                )
            if not _enums.model_type_supports_ras(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'RAS is only supported for '
                    f'--model-type {_textprocessing.oxford_comma(_enums.RAS_MODEL_TYPES, "and")}.')

            if args.ras_index_fusion and self._pipeline.transformer.config.qk_norm == 'rms_norm':
                raise _pipelines.UnsupportedPipelineConfigError(
                    'RAS index fusion not supported with SD3.5, only SD3.'
                )

            if args.ras_index_fusion and not importlib.util.find_spec('triton'):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'RAS index fusion is only supported with triton / triton-windows installed.')

            if self.model_cpu_offload:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'RAS does not support model CPU offloading.')

            if self.model_group_offload:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'RAS does not support group offloading.')

            if args.ras_index_fusion and self.model_sequential_offload:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Index fusion is not supported for RAS when sequential offloading is enabled.')

            if args.ras_index_fusion and self.model_group_offload:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Index fusion is not supported for RAS when group offloading is enabled.')

            if args.ras_index_fusion and (
                    self.quantizer_uri or (self._unet_uri and _uris.UNetUri.parse(self._unet_uri).quantizer)
            ):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Index fusion is not supported for RAS when UNet quantization is enabled, '
                    'quantize the text encoders individually.')

            start_step = _types.default(args.ras_start_step, _constants.DEFAULT_RAS_START_STEP)
            end_step = _types.default(args.ras_end_step, args.inference_steps)
            if start_step > end_step:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'RAS start step must be less than or equal to end step.')

    def _auto_deep_cache_check(self, args: _arguments.GenerationArguments):
        # Auto-enable deep_cache if any deep_cache_ parameters are set
        for prop in args.__dict__.keys():
            if prop.startswith('deep_cache_'):
                value = getattr(args, prop)
                if value is not None or (isinstance(value, bool) and value is True):
                    args.deep_cache = True
                    break

        if args.deep_cache:
            if args.spectrum:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'DeepCache cannot be used simultaneously with Spectrum.'
                )
            if not _enums.model_type_supports_deep_cache(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'DeepCache is only supported for '
                    f'--model-type {_textprocessing.oxford_comma(_enums.DEEP_CACHE_MODEL_TYPES, "and")}.'
                )

        for prop in args.__dict__.keys():
            if prop.startswith('sdxl_refiner_deep_cache_'):
                value = getattr(args, prop)
                if value is not None or (isinstance(value, bool) and value is True):
                    args.sdxl_refiner_deep_cache = True
                    break

    def _auto_hi_diffusion_check(self, args: _arguments.GenerationArguments):
        if args.hi_diffusion:
            if args.spectrum:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'HiDiffusion cannot be used simultaneously with Spectrum.'
                )
            if not _enums.model_type_supports_hi_diffusion(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'HiDiffusion is only supported for '
                    f'--model-type {_textprocessing.oxford_comma(_enums.HI_DIFFUSION_MODEL_TYPES, "and")}.'
                )

            if self.t2i_adapter_uris:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'HiDiffusion is not supported with T2I Adapters'
                )
        else:
            if args.hi_diffusion_no_raunet is not None:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'HiDiffusion no-raunet option is only supported when HiDiffusion is enabled.'
                )
            if args.hi_diffusion_no_win_attn is not None:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'HiDiffusion no-window-attention option is only supported when HiDiffusion is enabled.'
                )

    def _auto_sada_check(self, args: _arguments.GenerationArguments):
        for prop in args.__dict__.keys():
            if prop.startswith('sada_'):
                value = getattr(args, prop)
                if value is not None or (isinstance(value, bool) and value is True):
                    args.sada = True
                    break

        if args.sada:
            if not _enums.model_type_supports_sada(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'SADA is only supported for '
                    f'--model-type {_textprocessing.oxford_comma(_enums.SADA_MODEL_TYPES, "and")}.'
                )

            # Check for conflicts with other acceleration methods

            if args.tea_cache:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'SADA cannot be used simultaneously with TeaCache'
                )

            if _diffusion_option_enabled(args, 'regione'):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'SADA cannot be used simultaneously with RegionE'
                )

            if args.spectrum:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'SADA cannot be used simultaneously with Spectrum'
                )

            if args.deep_cache:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'SADA cannot be used simultaneously with DeepCache'
                )

            if args.hi_diffusion:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'SADA cannot be used simultaneously with HiDiffusion'
                )

            # Validate Lagrangian interpolation parameters
            sada_args = self._get_sada_args(args)
            if sada_args['lagrange_term'] != 0:
                if sada_args['lagrange_int'] is None or (
                        sada_args['lagrange_step'] is None and args.inference_steps is not None):
                    raise _pipelines.UnsupportedPipelineConfigError(
                        'When using SADA Lagrangian interpolation (lagrange_term != 0), '
                        'both lagrange_int and lagrange_step must be specified'
                    )
                if (sada_args['lagrange_step'] is not None
                        and sada_args['lagrange_step'] % sada_args['lagrange_int'] != 0):
                    raise _pipelines.UnsupportedPipelineConfigError(
                        'SADA lagrange_step must be divisible by lagrange_int'
                    )

    def _auto_dype_check(self, args: _arguments.GenerationArguments):
        if args.dype_method is not None or args.dype_base_resolution is not None or \
                args.dype_mscale is not None or \
                args.dype_axis_scaling is not None:
            args.dype = True
        if args.dype_method is not None and args.dype_method not in _constants.DYPE_METHODS:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'--dype-methods value must be one of: {", ".join(_constants.DYPE_METHODS)}.')
        if args.dype_base_resolution is not None and args.dype_base_resolution < 16:
            raise _pipelines.UnsupportedPipelineConfigError(
                '--dype-base-resolutions values must be at least 16 pixels.')
        if args.dype_mscale is not None and args.dype_mscale not in _constants.DYPE_MSCALES:
            raise _pipelines.UnsupportedPipelineConfigError(
                f'--dype-mscales value must be one of: {", ".join(_constants.DYPE_MSCALES)}.')
        if args.dype_axis_scaling is not None and \
                args.dype_axis_scaling not in _constants.DYPE_AXIS_SCALINGS:
            raise _pipelines.UnsupportedPipelineConfigError(
                '--dype-axis-scalings value must be one of: '
                f'{", ".join(_constants.DYPE_AXIS_SCALINGS)}.')
        if not args.dype:
            return
        if not _enums.model_type_supports_dype(self.model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                'DyPE is supported for --model-type '
                f'{_textprocessing.oxford_comma(_enums.DYPE_MODEL_TYPES, "and")}.')

        # These features reuse or skip denoiser work computed at an earlier step.
        # DyPE changes spatial RoPE on every step, so a reused block would keep
        # the previous step's positional frequencies.
        conflicts = []
        if args.cache_dit:
            conflicts.append('Cache-DiT')
        for name, label in (
                ('tea_cache', 'TeaCache'),
                ('spectrum', 'Spectrum'),
                ('sada', 'SADA'),
                ('regione', 'RegionE')):
            if _diffusion_option_enabled(args, name):
                conflicts.append(label)
        if conflicts:
            raise _pipelines.UnsupportedPipelineConfigError(
                'DyPE cannot be used simultaneously with '
                f'{_textprocessing.oxford_comma(conflicts, "or")}.')

    def _auto_tea_cache_check(self, args: _arguments.GenerationArguments):
        for prop in args.__dict__.keys():
            if prop.startswith('tea_cache_'):
                value = getattr(args, prop)
                if value is not None or (isinstance(value, bool) and value is True):
                    args.tea_cache = True
                    break

        if args.tea_cache:
            if args.spectrum:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'TeaCache cannot be used simultaneously with Spectrum.'
                )
            if _diffusion_option_enabled(args, 'regione'):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'TeaCache cannot be used simultaneously with RegionE.'
                )
            if not _enums.model_type_supports_tea_cache(self.model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'TeaCache is only supported for '
                    f'--model-type {_textprocessing.oxford_comma(_enums.TEA_CACHE_MODEL_TYPES, "and")}.'
                )

            if self.model_cpu_offload:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'TeaCache does not support model CPU offloading.'
                )

            if self.model_group_offload:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'TeaCache does not support group offloading.'
                )

    def _auto_cache_dit_check(self, args: _arguments.GenerationArguments):
        if args.dype_method is not None or args.dype_base_resolution is not None or \
                args.dype_mscale is not None or \
                args.dype_axis_scaling is not None:
            args.dype = True
        if not args.cache_dit:
            return

        model_type = _enums.get_model_type_string(self._model_type)
        if model_type not in _enums.CACHE_DIT_MODEL_TYPES:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cache-DiT is only supported for --model-type '
                f'{_textprocessing.oxford_comma(_enums.CACHE_DIT_MODEL_TYPES, "and")}.')

        for enabled, name in (
                (_diffusion_option_enabled(args, 'tea_cache'), 'TeaCache'),
                (_diffusion_option_enabled(args, 'spectrum'), 'Spectrum'),
                (_diffusion_option_enabled(args, 'sada'), 'SADA'),
                (_diffusion_option_enabled(args, 'regione'), 'RegionE'),
                # RAS replaces the SD3 transformer forward, which leaves
                # Cache-DiT's hooks unused, so Cache-DiT silently does nothing.
                (_diffusion_option_enabled(args, 'ras'), 'RAS'),
                (args.dype, 'DyPE')):
            if enabled:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Cache-DiT cannot be used simultaneously with {name}.'
                )

    @contextlib.contextmanager
    def _regione_call_context(self, pipeline, user_args: _arguments.GenerationArguments):
        try:
            with _regione.regione_context(
                    pipeline, self._regione_settings(user_args, pipeline)):
                yield
        except ValueError as e:
            raise _pipelines.UnsupportedPipelineConfigError(str(e)) from e

    def _regione_settings(self,
                          args: _arguments.GenerationArguments,
                          pipeline) -> _regione.RegionESettings | None:
        if not _diffusion_option_enabled(args, 'regione'):
            return None
        return _regione.build_settings(
            pipeline.__class__.__name__,
            warmup_step=args.regione_warmup_step,
            post_step=args.regione_post_step,
            refresh_step=args.regione_refresh_step,
            threshold=args.regione_threshold,
            cache_threshold=args.regione_cache_threshold,
            erosion_dilation=args.regione_erosion_dilation,
        )

    def _auto_regione_check(self, args: _arguments.GenerationArguments):
        for prop in args.__dict__.keys():
            if prop.startswith('regione_'):
                value = getattr(args, prop)
                if value is not None or (isinstance(value, bool) and value is True):
                    args.regione = True
                    break

        if not _diffusion_option_enabled(args, 'regione'):
            return

        if not _enums.model_type_supports_regione(self.model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                'RegionE is only supported for '
                f'--model-type {_textprocessing.oxford_comma(_enums.REGIONE_MODEL_TYPES, "and")}.')

        if self._parsed_adetailer_detector_uris:
            raise _pipelines.UnsupportedPipelineConfigError(
                'RegionE cannot be used with ADetailer.')

        if args.mask_images:
            raise _pipelines.UnsupportedPipelineConfigError(
                'RegionE does not support inpaint masks.')

        if self.model_cpu_offload:
            raise _pipelines.UnsupportedPipelineConfigError(
                'RegionE does not support model CPU offloading.')

        if self.model_group_offload:
            raise _pipelines.UnsupportedPipelineConfigError(
                'RegionE does not support group offloading.')

        requested_steps = args.inference_steps
        args.inference_steps = _regione.REGIONE_INFERENCE_STEPS
        if (requested_steps is not None
                and requested_steps != _regione.REGIONE_INFERENCE_STEPS):
            _messages.warning(
                'RegionE requires '
                f'{_regione.REGIONE_INFERENCE_STEPS} inference steps. '
                f'--inference-steps {requested_steps} was changed to '
                f'{_regione.REGIONE_INFERENCE_STEPS}.')

        if not args.images and not args.reference_images:
            raise _pipelines.UnsupportedPipelineConfigError(
                'RegionE requires an input image in --image-seeds.')

        class_name = self._pipeline.__class__.__name__
        if not _regione.pipeline_class_supports_regione(class_name):
            raise _pipelines.UnsupportedPipelineConfigError(
                f'RegionE does not support {class_name}. Use a non-inpaint Kontext or '
                f'Qwen-Image-Edit checkpoint.')

        conflicts = []
        for name, label in (
                ('tea_cache', 'TeaCache'),
                ('spectrum', 'Spectrum'),
                ('sada', 'SADA'),
                ('ras', 'RAS')):
            if _diffusion_option_enabled(args, name):
                conflicts.append(label)
        if args.cache_dit:
            conflicts.append('Cache-DiT')
        if args.dype:
            conflicts.append('DyPE')
        if conflicts:
            raise _pipelines.UnsupportedPipelineConfigError(
                'RegionE cannot be used simultaneously with '
                f'{_textprocessing.oxford_comma(conflicts, "or")}.')

    def _krea2_distilled(self) -> bool | None:
        """Whether the loaded Krea 2 checkpoint is distilled.

        ``None`` until the pipeline exists. Treating a missing pipeline as the
        raw checkpoint would pin the 28-step Spectrum schedule onto Turbo.
        """
        if not _enums.model_type_is_krea2(self._model_type):
            return None
        import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
        return _featuredefaults.pipeline_config_bool(self._pipeline, 'is_distilled')

    def _spectrum_settings(self, args: _arguments.GenerationArguments) -> _spectrum.SpectrumSettings | None:
        if not args.spectrum:
            return None
        import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
        defaults = _featuredefaults.spectrum_defaults(
            self._model_type,
            distilled=PipelineWrapper._krea2_distilled(self),
            inference_steps=args.inference_steps,
            guidance_scale=args.guidance_scale)
        warmup = _types.default(args.spectrum_warmup_steps, defaults['warmup_steps'])
        flex = _types.default(args.spectrum_flex_window, defaults['flex_window'])
        fallback = args.inference_steps
        if fallback is None and _enums.model_type_is_minimax_h3_image(self._model_type):
            # The image call drops num_inference_steps. The six heads are the schedule.
            import dgenerate.pipelinewrapper.minimaxh3image as _minimax_image
            fallback = _minimax_image.INFERENCE_STEPS
        return _spectrum.SpectrumSettings(
            weight=float(_types.default(args.spectrum_weight, defaults['weight'])),
            order=int(_types.default(args.spectrum_order, defaults['order'])),
            lam=float(_types.default(args.spectrum_lambda, defaults['lam'])),
            warmup_steps=None if warmup is None else int(warmup),
            window_size=float(_types.default(
                args.spectrum_window_size, defaults['window_size'])),
            flex_window=None if flex is None else float(flex),
            fallback_steps=int(_types.default(
                fallback, _constants.DEFAULT_FALLBACK_INFERENCE_STEPS)),
        )

    def _auto_pipeline_prompt_enhance_check(self, args: _arguments.GenerationArguments):
        import dgenerate.pipelinewrapper.promptenhance as _promptenhance

        _promptenhance.ensure_pipeline_prompt_enhance_enabled(args)
        if isinstance(args.pipeline_prompt_enhance, str):
            args.pipeline_prompt_enhance = _promptenhance.resolve_system_prompt(
                args.pipeline_prompt_enhance)
        if not _promptenhance.pipeline_prompt_enhance_requested(args):
            return
        if not _enums.model_type_supports_pipeline_prompt_enhance(self.model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                '--pipeline-prompt-enhance is only supported for '
                f'--model-type {_textprocessing.oxford_comma(_enums.PIPELINE_PROMPT_ENHANCE_MODEL_TYPES, "and")}.')
    def _auto_spectrum_check(self, args: _arguments.GenerationArguments):
        for prop in args.__dict__.keys():
            if prop.startswith('spectrum_'):
                value = getattr(args, prop)
                if value is not None or (isinstance(value, bool) and value is True):
                    args.spectrum = True
                    break

        if not args.spectrum:
            return

        if not _enums.model_type_supports_spectrum(self.model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum is only supported for '
                f'--model-type {_textprocessing.oxford_comma(_enums.SPECTRUM_MODEL_TYPES, "and")}.'
            )
        if args.tea_cache:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum cannot be used simultaneously with TeaCache.'
            )
        if args.deep_cache:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum cannot be used simultaneously with DeepCache.'
            )
        if args.sada:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum cannot be used simultaneously with SADA.'
            )
        if args.hi_diffusion:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum cannot be used simultaneously with HiDiffusion.'
            )
        if args.ras:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum cannot be used simultaneously with RAS.'
            )
        if _diffusion_option_enabled(args, 'regione'):
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum cannot be used simultaneously with RegionE.'
            )
        if args.spectrum_weight is not None and not 0.0 <= args.spectrum_weight <= 1.0:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum blend weight must be from 0 to 1.'
            )
        if args.spectrum_order is not None and args.spectrum_order < 1:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum Chebyshev order must be at least 1.'
            )
        if args.spectrum_lambda is not None and args.spectrum_lambda < 0:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum ridge penalty must be at least 0.'
            )
        if args.spectrum_warmup_steps is not None and args.spectrum_warmup_steps < 0:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum warmup steps must be at least 0.'
            )
        if args.spectrum_window_size is not None and args.spectrum_window_size < 1:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum window size must be at least 1.'
            )
        if args.spectrum_flex_window is not None and args.spectrum_flex_window < 0:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Spectrum flex window must be at least 0.'
            )

    def _auto_freeu_check(self, args: _arguments.GenerationArguments):
        if args.freeu_params is not None:
            if not _enums.model_type_supports_freeu(self._model_type):
                raise _pipelines.UnsupportedPipelineConfigError(
                    'Current primary model does not utilize a UNet, and therefore does not support FreeU parameters.'
                )

        if args.sdxl_refiner_freeu_params is not None:
            if self._sdxl_refiner_uri is None:
                raise _pipelines.UnsupportedPipelineConfigError(
                    'SDXL refiner is not in use, so cannot supply FreeU parameters to it.'
                )

    def get_decoded_latents_size(self, latents: torch.Tensor) -> _types.Size:
        """
        Given a latent tensor return the expected decoded image (width, height) in pixels.

        :param latents: Latent tensor of shape [B, C, H, W] or [C, H, W].

        :raises UnsupportedPipelineConfigError: If no generation has occurred yet, or the pipeline has no VAE.

        :return: width, height
        """
        if self._pipeline is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cannot decode latents as a pipeline has not been initialized, you must perform a generation first.'
            )

        if not hasattr(self._pipeline, 'vae') or self._pipeline.vae is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cannot decode latents as the initialized pipeline does not have a VAE.'
            )

        # Get the latent dimensions
        if len(latents.shape) == 4:
            _, _, h, w = latents.shape
        else:
            _, h, w = latents.shape

        # The scale factor is fixed at 8 due to the VAE architecture having 3 downsampling blocks
        # This is true for SD1.5, SDXL, and most other stable diffusion VAEs.
        # MiniMax-H3-Image, Qwen-Image 2.1, and the HunyuanImage 2.1 refiner
        # compress each side by 16. HunyuanImage 2.1 compresses each side by 32.
        if _enums.model_type_is_minimax_h3_image(self.model_type):
            scale_factor = getattr(self._pipeline, 'vae_spatial_compression_ratio', 16)
        elif (_enums.model_type_is_qwen_image_21(self.model_type)
                or _enums.model_type_is_hyimage_21_refiner(self.model_type)):
            scale_factor = getattr(self._pipeline, 'vae_scale_factor', 16)
        elif _enums.model_type_is_hyimage_21_family(self.model_type):
            scale_factor = getattr(self._pipeline, 'vae_scale_factor', 32)
        else:
            scale_factor = 8

        # Calculate the decoded size
        height = h * scale_factor
        width = w * scale_factor

        return width, height

    @torch.inference_mode()
    def decode_latents(
            self,
            latents: _types.TensorsOrTensor,
    ) -> list[PIL.Image.Image]:
        """
        Decode latents using the main pipeline's VAE.

        A generation must have occurred at least once for this method to be usable.

        You must be using a model type that utilizes a VAE, Stable Cascade and Deep Floyd model types
        are not supported by this method. Qwen-Image layered is not supported either.

        :param latents: Latents to decode, can be a sequence of tensors (batched), or a single tensor.
            A single tensor with a batch dimension [B, C, H, W] will be assumed to be a batch of latents
            and batched if the batch dimension is > 1, [C, H, W] will be assumed to be a single latent tensor.
            For Flux.1 / Qwen / Z-Image / Flux.2 / FLUX.3, latents should be spatial
            ``[B, C, H, W]`` in the external unpacked storage layout.

        :raise dgenerate.pipelinewrapper.UnsupportedPipelineConfigError: If decoding the latents is not supported.
        """

        if self._pipeline is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cannot decode latents as a pipeline has not been initialized, you must perform a generation first.'
            )

        if not hasattr(self._pipeline, 'vae') or self._pipeline.vae is None:
            raise _pipelines.UnsupportedPipelineConfigError(
                'Cannot decode latents as the initialized pipeline does not have a VAE.'
            )

        if _enums.model_type_is_qwen_image_layered(self.model_type):
            raise _pipelines.UnsupportedPipelineConfigError(
                'Qwen-Image-Layered does not support decoding latents via decode_latents().'
            )

        if isinstance(latents, torch.Tensor):
            if latents.ndim == 3:
                latents = latents.unsqueeze(0)
        elif latents:
            if latents[0].ndim == 4:
                # List of [B, C, H, W] tensors - concatenate along batch dimension
                latents = torch.cat(list(latents), dim=0)  # [total_B, C, H, W]
            elif latents[0].ndim == 3:
                # List of [C, H, W] tensors - stack to create batch dimension
                latents = torch.stack(list(latents), dim=0)  # [num_tensors, C, H, W]

        vae = self._pipeline.vae
        vae_og_dtype = vae.dtype

        needs_upcasting = vae.dtype == torch.float16 and getattr(vae.config, 'force_upcast', False)

        if needs_upcasting:
            try:
                vae.to(self._device, dtype=torch.float32)
            except NotImplementedError:
                vae.to(dtype=torch.float32)

        try:
            if latents.dtype != vae.dtype:
                latents = latents.to(dtype=vae.dtype)

            if latents.device != vae.device:
                latents = latents.to(self._device)

            if _enums.model_type_is_sdxl_family(self.model_type) or _enums.model_type_is_kolors(self.model_type):
                # SDXL and Kolors
                has_latents_mean = \
                    hasattr(vae.config, "latents_mean") and \
                    vae.config.latents_mean is not None
                has_latents_std = \
                    hasattr(vae.config, "latents_std") and \
                    vae.config.latents_std is not None

                if has_latents_mean and has_latents_std:
                    latents_mean = (
                        torch.tensor(vae.config.latents_mean).reshape(1, 4, 1, 1).expand(latents.shape[0], -1, 1, 1).to(
                            latents.device, latents.dtype
                        )
                    )
                    latents_std = (
                        torch.tensor(vae.config.latents_std).reshape(1, 4, 1, 1).expand(latents.shape[0], -1, 1, 1).to(
                            latents.device, latents.dtype
                        )
                    )
                    latents = latents * latents_std / vae.config.scaling_factor + latents_mean
                else:
                    latents = latents / vae.config.scaling_factor
                decoded_images = vae.decode(latents).sample
            elif (_enums.model_type_is_sd15_family(self.model_type)
                    or _enums.model_type_is_sd2_family(self.model_type)
                    or _enums.model_type_is_hydit(self.model_type)
                    or _enums.model_type_is_kandinsky5_image(self.model_type)):
                # SD15, SD2, Hunyuan-DiT and Kandinsky 5 Image
                latents = latents / vae.config.scaling_factor
                decoded_images = vae.decode(latents).sample
            elif _enums.model_type_is_hyimage_21_refiner(self.model_type):
                # Stored [B, 2C, H, W]; the pipeline folds the channels into a
                # second frame and drops the first one before the VAE sees them.
                latents = latents.unsqueeze(2) / vae.config.scaling_factor
                latents = self._pipeline._restore_image_tokens_order(latents)
                decoded_images = vae.decode(latents, return_dict=False)[0][:, :, 0]
            elif _enums.model_type_is_hyimage_21(self.model_type):
                latents = latents / vae.config.scaling_factor
                decoded_images = vae.decode(latents, return_dict=False)[0]
            elif _enums.model_type_is_sd3_family(self.model_type):
                # SD3
                latents = (latents / vae.config.scaling_factor) + vae.config.shift_factor
                decoded_images = vae.decode(latents).sample
            elif _enums.model_type_is_flux_family(self.model_type) or _enums.model_type_is_z_image_family(self.model_type):
                # Flux.1 and Z-Image: spatial latents with scale/shift.
                latents = (latents / vae.config.scaling_factor) + vae.config.shift_factor
                decoded_images = vae.decode(latents).sample
            elif _enums.model_type_is_minimax_h3_image(self.model_type):
                latents_mean = (
                    torch.tensor(vae.config.latents_mean)
                    .view(1, -1, 1, 1)
                    .to(latents.device, latents.dtype)
                )
                latents_std = (
                    torch.tensor(vae.config.latents_std)
                    .view(1, -1, 1, 1)
                    .to(latents.device, latents.dtype)
                )
                latents = latents * latents_std + latents_mean
                decoded_images = vae.decode(latents, return_dict=False)[0]
                pixel_mean = torch.tensor(
                    (0.485, 0.456, 0.406), device=decoded_images.device).view(1, -1, 1, 1)
                pixel_std = torch.tensor(
                    (0.229, 0.224, 0.225), device=decoded_images.device).view(1, -1, 1, 1)
                decoded_images = (decoded_images.float() * pixel_std + pixel_mean).clamp(0, 1)
            elif (_enums.model_type_is_flux2_family(self.model_type)
                    or _enums.model_type_is_flux3(self.model_type)):
                # Stored unpatchified denoise-space latents. Flux.2 and FLUX.3
                # decode the same way: patchify, batch-norm denorm, unpatchify, VAE.
                latents = self._patchify_flux2_latents(latents)
                latents_bn_mean, latents_bn_std = self._flux2_bn_stats(latents)
                latents = latents * latents_bn_std + latents_bn_mean
                latents = self._unpatchify_flux2_latents(latents)
                decoded_images = vae.decode(latents, return_dict=False)[0]
            elif (_enums.model_type_is_qwen_image_family(self.model_type)
                    or _enums.model_type_is_qwen_image_21(self.model_type)
                    or _enums.model_type_is_krea2(self.model_type)):
                # Qwen, Qwen-Image 2.1 and Krea 2 VAEs expect a frame dim.
                # Match pipeline denorm: latents_std is inverted so
                # latents / (1/std) == latents * std.
                latents = latents.unsqueeze(2)  # [B, C, 1, H, W]
                z_dim = getattr(vae.config, 'z_dim', latents.shape[1])
                latents_mean = (
                    torch.tensor(vae.config.latents_mean)
                    .view(1, z_dim, 1, 1, 1)
                    .to(latents.device, latents.dtype)
                )
                latents_std = (
                    1.0 / torch.tensor(vae.config.latents_std)
                    .view(1, z_dim, 1, 1, 1)
                    .to(latents.device, latents.dtype)
                )
                latents = latents / latents_std + latents_mean
                decoded_images = vae.decode(latents, return_dict=False)[0][:, :, 0]
            else:
                raise _pipelines.UnsupportedPipelineConfigError(
                    f'Unable to decode latents for unsupported model type: {_enums.get_model_type_string(self.model_type)}'
                )

        finally:
            if needs_upcasting:
                vae.to(dtype=vae_og_dtype)

        return self._pipeline.image_processor.postprocess(decoded_images)

    def __call__(self, args: _arguments.GenerationArguments | None = None, **kwargs) -> GenerationResult:
        """
        Call the pipeline and generate a result.

        :param args: Optional :py:class:`.GenerationArguments`

        :param kwargs: See :py:meth:`.GenerationArguments.get_pipeline_wrapper_kwargs`,
            any keyword arguments given here will override values derived from the
            :py:class:`.GenerationArguments` object given to the *args* parameter.

        :raises InvalidModelFileError:
        :raises InvalidModelUriError:
        :raises InvalidSchedulerNameError:
        :raises SchedulerArgumentError:
        :raises GenerationArgumentsHelpException: if an argument is given its help value
        :raises dgenerate.OutOfMemoryError:
        :raises UnsupportedPipelineConfigError:

        :return: :py:class:`.GenerationResult`
        """

        # always reset inpaint crop state per call
        self._inpaint_crop_info = None
        self._padding_mask_crop = None
        self._forced_schedules = []
        self._forced_active = set()

        copy_args = _arguments.GenerationArguments()

        if args is not None:
            copy_args.set_from(args)

        copy_args.set_from(kwargs, missing_value_throws=False)

        self._promote_condition_seed_images(copy_args)

        if self._cache_dit_config is not None:
            copy_args.cache_dit = True

        self._auto_spectrum_check(copy_args)
        self._auto_pipeline_prompt_enhance_check(copy_args)
        self._auto_dype_check(copy_args)
        self._auto_cache_dit_check(copy_args)
        import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
        _featuredefaults.apply_known_defaults(
            copy_args, self._model_type,
            refiner=self._sdxl_refiner_uri is not None,
            distilled=self._krea2_distilled())
        spectrum_token = _spectrum.push(self._spectrum_settings(copy_args))
        try:
            if _enums.model_type_is_video_family(self._model_type):
                help_text = self._argument_help_check(copy_args)
                if help_text:
                    raise GenerationArgumentsHelpException(help_text)

                import dgenerate.pipelinewrapper.videopipelines as _videopipelines

                frames, audio, sample_rate, fps = _videopipelines.generate(self, copy_args)
                if args is not None:
                    _videopipelines.apply_video_arg_rewrites(copy_args, args)
                return GenerationResult(
                    images=frames,
                    audio=audio,
                    audio_sample_rate=sample_rate,
                    fps=fps)

            self._auto_freeu_check(copy_args)
            self._auto_tea_cache_check(copy_args)
            self._auto_deep_cache_check(copy_args)
            self._auto_hi_diffusion_check(copy_args)
            self._auto_sada_check(copy_args)
            self._auto_latents_check(copy_args)
            self._auto_denoise_range_check(copy_args)

            help_text = self._argument_help_check(copy_args)
            if help_text:
                raise GenerationArgumentsHelpException(help_text)

            _messages.debug_log(f'Calling Pipeline Wrapper: "{self}"')
            _messages.debug_log(f'Pipeline Wrapper Args: ',
                                lambda: _textprocessing.debug_format_args(
                                    copy_args.get_pipeline_wrapper_kwargs()))

            defer_minimax_place = (
                copy_args.pipeline_prompt_enhance
                and _enums.model_type_is_minimax_h3_image(self._model_type))
            if defer_minimax_place:
                import dgenerate.pipelinewrapper.minimaxh3image as _minimax_image
                with _minimax_image.defer_place():
                    self._lazy_init_pipeline(copy_args)
            else:
                self._lazy_init_pipeline(copy_args)
            try:
                if (copy_args.pipeline_prompt_enhance
                        and not _enums.model_type_is_flux3(self._model_type)):
                    import dgenerate.pipelinewrapper.promptenhance as _promptenhance
                    _promptenhance.enhance_diffusion_arguments(self, copy_args)
            finally:
                if defer_minimax_place:
                    _minimax_image.finish_deferred_place(self._pipeline)
            self._auto_regione_check(copy_args)
            self._apply_pag_applied_layers(self._pipeline, copy_args.pag_applied_layers)
            self._apply_pag_applied_layers(
                self._sdxl_refiner_pipeline,
                copy_args.sdxl_refiner_pag_applied_layers,
                option='--sdxl-refiner-pag-applied-layers')

            # this needs to happen even if a cached pipeline
            # was loaded, since the settings for scheduler
            # and vae tiling / slicing may be different
            self._set_scheduler_and_vae_settings(copy_args)

            pipeline_args = \
                self._get_pipeline_defaults(user_args=copy_args)

            # needs the pipeline initialized
            self._auto_ras_check(copy_args)

            try:
                try:
                    if _enums.model_type_is_s_cascade(self.model_type):
                        result = self._call_torch_s_cascade(
                            pipeline_args=pipeline_args,
                            user_args=copy_args)
                    elif _enums.model_type_is_flux_family(self.model_type):
                        result = self._call_torch_flux(pipeline_args=pipeline_args,
                                                       user_args=copy_args)
                    elif _enums.model_type_is_flow_image_family(self.model_type):
                        result = self._call_torch_flow_image(pipeline_args=pipeline_args,
                                                             user_args=copy_args)
                    else:
                        result = self._call_torch(pipeline_args=pipeline_args,
                                                  user_args=copy_args)
                except _denoise_range_mod.DenoiseRangeError as e:
                    raise _pipelines.UnsupportedPipelineConfigError(e) from e
            finally:
                self._apply_pag_applied_layers(self._pipeline, None)
                self._apply_pag_applied_layers(
                    self._sdxl_refiner_pipeline,
                    None,
                    option='--sdxl-refiner-pag-applied-layers')

            PipelineWrapper.__LAST_RECALL_PIPELINE = self._recall_main_pipeline
            PipelineWrapper.__LAST_RECALL_SECONDARY_PIPELINE = self._recall_secondary_pipeline

            return result
        finally:
            _spectrum.pop(spectrum_token)

    def __str__(self):
        return f'{self.__class__.__name__}({str(_types.get_public_attributes(self))})'

    def __repr__(self):
        return str(self)


def model_type_uses_flow_default_sigmas(model_type: _enums.ModelType | str) -> bool:
    """
    The model type's pipeline builds ``linspace(1, 1/steps, steps)`` when ``--sigmas`` is omitted.

    That list, not the scheduler's own ``set_timesteps(steps)`` grid, is the
    unshifted default a ``--sigmas`` list replaces.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    # get_pipeline_class does not know the video pipelines.
    if _enums.model_type_is_hyvideo_15(model_type) or _enums.model_type_is_ltx_video(model_type):
        return True
    if _enums.model_type_is_video_family(model_type):
        return False
    # Fill and Kontext have no txt2img pipeline.
    for pipeline_type in (_enums.PipelineType.TXT2IMG,
                          _enums.PipelineType.IMG2IMG,
                          _enums.PipelineType.INPAINT):
        try:
            cls = _pipelines.get_pipeline_class(
                model_type=_enums.get_model_type_enum(model_type),
                pipeline_type=pipeline_type,
                help_mode=True)
        except Exception:
            continue
        return PipelineWrapper._pipeline_uses_flow_default_sigmas(cls)
    return False


__all__ = _types.module_all()
