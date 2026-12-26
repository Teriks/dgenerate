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
import datetime
import functools
import itertools
import os
import pathlib
import tempfile
import time
import typing

import numpy
import PIL.Image
import PIL.PngImagePlugin
import torch

import dgenerate.filelock as _filelock
import dgenerate.hfhub as _hfhub
import dgenerate.files as _files
import dgenerate.image as _image
import dgenerate.imageprocessors as _imageprocessors
import dgenerate.latentsprocessors as _latentsprocessors
import dgenerate.mediainput as _mediainput
import dgenerate.mediaoutput as _mediaoutput
import dgenerate.messages as _messages
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.pipelinewrapper.videopipelines as _videopipelines
import dgenerate.promptweighters as _promptweighters
import dgenerate.textprocessing as _textprocessing
import dgenerate.torchutil as _torchutil
import dgenerate.types as _types
from dgenerate.events import \
    Event as _Event, \
    AnimationFinishedEvent, \
    StartingGenerationStepEvent, \
    AnimationETAEvent, \
    StartingAnimationEvent, \
    StartingAnimationFileEvent
# noinspection PyUnresolvedReferences
from dgenerate.renderloopconfig import \
    RenderLoopConfig, \
    RenderLoopConfigError, \
    IMAGE_PROCESSOR_SEP, \
    gen_seeds

__doc__ = """
The main dgenerate render loop, which implements the primary functionality of dgenerate.
"""


class AnimationFileFinishedEvent(_Event):
    """
    Generated in the event stream of :py:meth:`.RenderLoop.events`

    Occurs when an animation (video or animated image) has finished being written to disk.
    """

    path: str
    """
    Path on disk where the video/animated image was saved.
    """

    config_filename: str | None
    """
    Path to a dgenerate config file if ``output_configs`` is enabled.
    """

    starting_event: StartingAnimationFileEvent
    """
    Animation :py:class:`.StartingAnimationFileEvent` related to this file finished event.
    """

    def __init__(self,
                 origin: 'RenderLoop',
                 path: str,
                 config_filename: str,
                 starting_event: StartingAnimationFileEvent):
        super().__init__(origin)
        self.config_filename = config_filename
        self.path = path
        self.starting_event = starting_event


class ImageGeneratedEvent(_Event):
    """
    Generated in the event stream of :py:meth:`.RenderLoop.events`

    Occurs when an image is generated (but not saved yet).
    """

    image: PIL.Image.Image | None
    """
    The generated image. Will be None if latent output is being used.
    """

    latents: torch.Tensor | None
    """
    The generated latents tensor. Will be None if image output is being used.
    """

    generation_step: int
    """
    The current generation step. (zero indexed)
    """

    batch_index: int
    """
    The index in the image batch for this image. Will only ever be greater than zero if 
    :py:attr:`.RenderLoopConfig.batch_size` > 1 and :py:attr:`.RenderLoopConfig.batch_grid_size` is ``None``.
    """

    suggested_directory: str
    """
    A suggested directory path for saving this image in.
    
    A value of ``'.'`` may be present, this indicates the current working directory.
    """

    suggested_filename: str
    """
    A suggested filename for saving this image as. This filename will be unique
    to the render loop run / configuration. This filename will not contain
    :py:attr:`.RenderLoopConfig.output_path`, it is the suggested filename by itself.
    """

    diffusion_args: _pipelinewrapper.GenerationArguments
    """
    Diffusion argument object, contains :py:class:`dgenerate.pipelinewrapper.PipelineWrapper` 
    arguments used to produce this image.
    """

    image_seed: _mediainput.ImageSeed | None
    """
    If an ``--image-seeds`` specification was used in the generation of this image,
    this object represents that image seed and contains the images that contributed
    to the generation of this image.
    """

    command_string: str
    """
    Reproduction of a command line that can be used to reproduce this image.
    
    This does not include the ``--device`` argument.
    """

    config_string: str
    """
    Reproduction of a dgenerate config file that can be used to reproduce this image.
    
    This does not include the ``--device`` argument.
    """

    @property
    def is_animation_frame(self) -> bool:
        """
        Is this image a frame in an animation?
        """
        if self.image_seed is not None:
            return self.image_seed.is_animation_frame
        return False

    @property
    def frame_index(self) -> _types.OptionalInteger:
        """
        The frame index if this is an animation frame.
        Also available through *image_seed.frame_index*,
        though here for convenience.
        """
        if self.image_seed is not None:
            return self.image_seed.frame_index
        return None

    @property
    def is_latents(self) -> bool:
        """
        Is this event representing latents tensor output?
        """
        return self.latents is not None

    @property
    def is_image_output(self) -> bool:
        """
        Is this event representing image output?
        """
        return self.image is not None

    def __init__(self, origin: 'RenderLoop',
                 image: PIL.Image.Image | None,
                 latents: torch.Tensor | None,
                 generation_step: int,
                 batch_index: int,
                 suggested_directory: str,
                 suggested_filename: str,
                 diffusion_args: _pipelinewrapper.GenerationArguments,
                 image_seed: _mediainput.ImageSeed,
                 command_string: str,
                 config_string: str):
        super().__init__(origin)

        self.image = image
        self.latents = latents
        self.generation_step = generation_step
        self.batch_index = batch_index
        self.suggested_directory = suggested_directory if suggested_directory.strip() else '.'
        self.suggested_filename = suggested_filename
        self.diffusion_args = diffusion_args
        self.image_seed = image_seed
        self.command_string = command_string
        self.config_string = config_string


class ImageFileSavedEvent(_Event):
    """
    Generated in the event stream of :py:meth:`.RenderLoop.events`

    Occurs when an image file is written to disk.
    """

    generated_event: ImageGeneratedEvent
    """
    The :py:class:`.ImageGeneratedEvent` for the image that was saved.
    """

    path: str
    """
    Path to the saved image.
    """

    config_filename: str | None = None
    """
    Path to a dgenerate config file if ``output_configs`` is enabled.
    """

    def __init__(self,
                 origin: 'RenderLoop',
                 generated_event: ImageGeneratedEvent,
                 path: str,
                 config_filename: str | None = None):
        super().__init__(origin)
        self.generated_event = generated_event
        self.path = path
        self.config_filename = config_filename


class VideoGeneratedEvent(_Event):
    """
    Generated in the event stream of :py:meth:`.RenderLoop.events`

    Occurs when a video pipeline has produced a clip. The frames and soundtrack
    are in memory. This is yielded whether or not :py:attr:`RenderLoop.disable_writes`
    is set. :py:meth:`write` muxes the clip to a path or a binary stream.

    Call :py:meth:`write` while handling the event. The frames are closed when
    the render loop moves on. Copy a frame with ``frame.copy()`` to keep it.

    .. code-block:: python

        render_loop = RenderLoop(config=config, disable_writes=True)
        for event in render_loop.events():
            if isinstance(event, VideoGeneratedEvent):
                event.write(event.suggested_filename)
                event.write(stream)
    """

    frames: list[PIL.Image.Image]
    """
    The clip, one PIL image per frame.
    """

    fps: float
    """
    Frame rate of the clip.
    """

    frame_duration: float
    """
    How long one frame is visible, in milliseconds.
    """

    audio: numpy.ndarray | None
    """
    Optional float32 soundtrack, shape ``(channels, samples)``.
    """

    audio_sample_rate: int | None
    """
    Sample rate of :py:attr:`audio` in Hz.
    """

    generation_step: int
    """
    The current generation step. (zero indexed)
    """

    suggested_directory: str
    """
    A suggested directory path for saving this clip.

    A value of ``'.'`` may be present, this indicates the current working directory.
    """

    suggested_filename: str
    """
    A suggested filename for this clip. This does not include
    :py:attr:`.RenderLoopConfig.output_path`.
    """

    diffusion_args: _pipelinewrapper.GenerationArguments
    """
    Arguments used to produce this clip.
    """

    command_string: str
    """
    Command line that can reproduce this clip. This does not include ``--device``.
    """

    config_string: str
    """
    Config file text that can reproduce this clip. This does not include ``--device``.
    """

    def write(self, file, animation_format: str | None = None) -> None:
        """Mux this clip to a path or a binary stream.

        A path's extension selects the container. A stream is mp4 unless
        ``animation_format`` is set. Audio is muxed into mp4. A seekable stream
        is rewound when the mux finishes. A non-seekable stream receives a
        fragmented mp4. A ``.frames`` path writes one PNG per frame. Call this
        while handling the event, before the frames are closed.

        :param file: Filesystem path or binary file object.
        :param animation_format: Container extension without a period.
        """
        _mediaoutput.write_animation(
            file,
            self.frames,
            self.fps,
            animation_format=animation_format,
            audio=self.audio,
            audio_sample_rate=self.audio_sample_rate)

    def __init__(self,
                 origin: 'RenderLoop',
                 frames: list[PIL.Image.Image],
                 fps: float,
                 audio: numpy.ndarray | None,
                 audio_sample_rate: int | None,
                 generation_step: int,
                 suggested_directory: str,
                 suggested_filename: str,
                 diffusion_args: _pipelinewrapper.GenerationArguments,
                 command_string: str,
                 config_string: str):
        super().__init__(origin)
        self.frames = frames
        self.fps = fps
        self.frame_duration = 1000.0 / fps if fps else 0.0
        self.audio = audio
        self.audio_sample_rate = audio_sample_rate
        self.generation_step = generation_step
        self.suggested_directory = suggested_directory if suggested_directory.strip() else '.'
        self.suggested_filename = suggested_filename
        self.diffusion_args = diffusion_args
        self.command_string = command_string
        self.config_string = config_string


RenderLoopEvent = typing.Union[
    ImageGeneratedEvent,
    VideoGeneratedEvent,
    StartingAnimationEvent,
    StartingAnimationFileEvent,
    AnimationFileFinishedEvent,
    ImageFileSavedEvent,
    AnimationFinishedEvent,
    StartingGenerationStepEvent,
    AnimationETAEvent]
"""
Possible events from the event stream created by :py:meth:`.RenderLoop.events`
"""

RenderLoopEventStream = typing.Generator[RenderLoopEvent, None, None]
"""
Event stream created by :py:meth:`.RenderLoop.events`
"""


class RenderLoop:
    """
    Render loop which implements the bulk of dgenerate's rendering capability.

    This object handles the scatter gun iteration over requested diffusion parameters,
    the generation of animations, and writing images and media to disk or providing
    those to library users through an event stream.
    """

    disable_writes: bool = False
    """
    Disable or enable all writes to disk, if you intend to only ever use the event
    stream of the render loop when using dgenerate as a library, this is a useful option.
    A video clip is still delivered on :py:class:`VideoGeneratedEvent`, and
    :py:meth:`VideoGeneratedEvent.write` muxes it to a path or a stream.
    
    :py:attr:`.RenderLoop.written_images` and :py:attr:`.RenderLoop.written_animations` will be empty
    if writes to disk are disabled.
    """

    model_extra_modules: dict[str, typing.Any] = None
    """
    Extra raw diffusers modules to use in the creation of the main model pipeline.
    """

    second_model_extra_modules: dict[str, typing.Any] = None
    """
    Extra raw diffusers modules to use in the creation of any refiner or stable cascade decoder model pipeline.
    """

    image_processor_loader: _imageprocessors.ImageProcessorLoader
    """
    Responsible for loading any image processors referenced in the render loop configuration.
    """

    prompt_weighter_loader: _promptweighters.PromptWeighterLoader
    """
    Responsible for loading any prompt weighters referenced in the render loop configuration.
    """

    latents_processor_loader: _latentsprocessors.LatentsProcessorLoader
    """
    Responsible for loading any latents processors referenced in generation arguments.
    """

    decoded_latents_image_processor_loader: _imageprocessors.ImageProcessorLoader
    """
    Responsible for loading image processors that run on images decoded from incoming latents.
    """

    config: RenderLoopConfig
    """
    Render loop generation related configuration.
    """

    @property
    def pipeline_wrapper(self) -> _pipelinewrapper.PipelineWrapper:
        """
        Get the last used :py:class:`dgenerate.pipelinewrapper.PipelineWrapper` instance.

        Will be ``None`` until :py:meth:`.RenderLoop.run` or :py:meth:`.RenderLoop.events` has run.

        :return: :py:class:`dgenerate.pipelinewrapper.PipelineWrapper` or ``None``
        """

        return self._pipeline_wrapper

    def __init__(self,
                 config: RenderLoopConfig | None = None,
                 image_processor_loader: _imageprocessors.ImageProcessorLoader | None = None,
                 prompt_weighter_loader: _promptweighters.PromptWeighterLoader | None = None,
                 latents_processor_loader: _latentsprocessors.LatentsProcessorLoader | None = None,
                 decoded_latents_image_processor_loader: _imageprocessors.ImageProcessorLoader | None = None,
                 model_extra_modules: dict[str, typing.Any] = None,
                 second_model_extra_modules: dict[str, typing.Any] = None,
                 disable_writes: bool = False):
        """
        :param config: :py:class:`.RenderLoopConfig` or :py:class:`dgenerate.arguments.DgenerateArguments`.
            If ``None`` is provided, a :py:class:`.RenderLoopConfig` instance will be created and
            assigned to :py:attr:`.RenderLoop.config`.

        :param image_processor_loader: :py:class:`dgenerate.imageprocessors.ImageProcessorLoader`.
            If ``None`` is provided, an instance will be created and assigned to
            :py:attr:`.RenderLoop.image_processor_loader`.

        :param prompt_weighter_loader: :py:class:`dgenerate.promptweighters.PromptWeighterLoader`.
            If ``None`` is provided, an instance will be created and assigned to
            :py:attr:`.RenderLoop.prompt_weighter_loader`.

        :param latents_processor_loader: :py:class:`dgenerate.latentsprocessors.LatentsProcessorLoader`.
            If ``None`` is provided, an instance will be created and assigned to
            :py:attr:`.RenderLoop.latents_processor_loader`.

        :param decoded_latents_image_processor_loader: :py:class:`dgenerate.imageprocessors.ImageProcessorLoader`.
            If ``None`` is provided, an instance will be created and assigned to
            :py:attr:`.RenderLoop.decoded_latents_image_processor_loader`.

        :param model_extra_modules: Extra raw diffusers modules to use in the creation
            of the main model pipeline.

        :param second_model_extra_modules: Extra raw diffusers modules to use in the creation of
            any refiner or stable cascade decoder model pipeline.

        :param disable_writes: Disable or enable all writes to disk. Useful when the
            event stream is the only output. Video clips are still delivered on
            :py:class:`VideoGeneratedEvent`. :py:attr:`.RenderLoop.written_images` and
            :py:attr:`.RenderLoop.written_animations` are empty when writes are disabled.
        """

        self._generation_step = -1
        self._frame_time_sum = 0
        self._last_frame_time = 0
        self._written_images: _files.GCFile | None = None
        self._written_animations: _files.GCFile | None = None
        self._pipeline_wrapper = None

        self.config = \
            RenderLoopConfig() if config is None else config

        # checked / validated config
        self._c_config = None

        self.image_processor_loader = \
            _imageprocessors.ImageProcessorLoader() if \
                image_processor_loader is None else image_processor_loader

        self.prompt_weighter_loader = \
            _promptweighters.PromptWeighterLoader() if \
                prompt_weighter_loader is None else prompt_weighter_loader

        self.latents_processor_loader = \
            _latentsprocessors.LatentsProcessorLoader() if \
                latents_processor_loader is None else latents_processor_loader

        # Library plugins registered on image_processor_loader, including
        # add_class processors, must also load for decoded latents.
        self.decoded_latents_image_processor_loader = \
            self.image_processor_loader if \
                decoded_latents_image_processor_loader is None \
                else decoded_latents_image_processor_loader

        self.model_extra_modules = model_extra_modules
        self.second_model_extra_modules = second_model_extra_modules
        self.disable_writes = disable_writes

        self._post_processor = None

    @property
    def written_images(self) -> collections.abc.Iterable[str]:
        """
        Iterable over image filenames written by the last run
        """

        class Iterable:
            def __init__(self, images):
                self.images = images

            def __iter__(self):
                if self.images is None:
                    return

                self.images.seek(0)
                for line in self.images:
                    yield line.rstrip('\n')

        return Iterable(self._written_images)

    @property
    def written_animations(self) -> collections.abc.Iterable[str]:
        """
        Iterable over animation filenames written by the last run
        """

        class Iterable:
            def __init__(self, animations):
                self.animations = animations

            def __iter__(self):
                if self.animations is None:
                    return

                self.animations.seek(0)
                for line in self.animations:
                    yield line.rstrip('\n')

        return Iterable(self._written_animations)

    @property
    def generation_step(self):
        """
        Returns the current generation step, (zero indexed)
        """
        return self._generation_step

    def _join_output_filename(self, components, ext, with_output_path=True):

        prefix = self._c_config.output_prefix + '_' if \
            self._c_config.output_prefix is not None else ''

        components = (str(s).replace('.', '-') for s in components)

        name = f'{prefix}' + '_'.join(components) + '.' + ext.lstrip('.')
        if with_output_path:
            return os.path.normpath(os.path.join(self._c_config.output_path, name))
        return name

    def _gen_filename_components_base(self, diffusion_args: _pipelinewrapper.GenerationArguments):

        scheduler_components = []

        if diffusion_args.scheduler_uri:
            scheduler_components.append(diffusion_args.scheduler_uri.split(';')[0].strip())

        if diffusion_args.second_model_scheduler_uri:
            scheduler_components.append(diffusion_args.second_model_scheduler_uri.split(';')[0].strip())

        args = scheduler_components + ['s', diffusion_args.seed]

        if diffusion_args.upscaler_noise_level is not None:
            args += ['unl', diffusion_args.upscaler_noise_level]
        elif diffusion_args.image_seed_strength is not None:
            args += ['st', diffusion_args.image_seed_strength]

        args += ['g', diffusion_args.guidance_scale
                 if diffusion_args.guidance_scale is not None else 'auto']

        if diffusion_args.second_model_guidance_scale is not None:
            args += ['g2', diffusion_args.second_model_guidance_scale]

        if diffusion_args.guidance_rescale is not None:
            args += ['gr', diffusion_args.guidance_rescale]

        if diffusion_args.ltx_audio_guidance_scale is not None:
            args += ['ag', diffusion_args.ltx_audio_guidance_scale]

        if diffusion_args.ltx_audio_guidance_rescale is not None:
            args += ['agr', diffusion_args.ltx_audio_guidance_rescale]

        if diffusion_args.image_guidance_scale is not None:
            args += ['igs', diffusion_args.image_guidance_scale]

        if diffusion_args.flux_true_cfg_scale is not None:
            args += ['tcfg', diffusion_args.flux_true_cfg_scale]

        if diffusion_args.pag_scale is not None:
            args += ['ps', diffusion_args.pag_scale]

        if diffusion_args.pag_adaptive_scale is not None:
            args += ['pas', diffusion_args.pag_adaptive_scale]

        args += ['i', diffusion_args.inference_steps
                 if diffusion_args.inference_steps is not None else 'auto']

        if diffusion_args.second_model_inference_steps is not None:
            args += ['i2', diffusion_args.second_model_inference_steps]

        if diffusion_args.clip_skip is not None:
            args += ['cs', diffusion_args.clip_skip]

        if diffusion_args.adetailer_mask_shape is not None:
            args += ['ads', diffusion_args.adetailer_mask_shape]

        if diffusion_args.adetailer_detector_padding is not None:
            args += ['addp', _textprocessing.format_size(diffusion_args.adetailer_detector_padding)]

        if diffusion_args.adetailer_mask_padding is not None:
            args += ['admp', _textprocessing.format_size(diffusion_args.adetailer_mask_padding)]

        if diffusion_args.adetailer_mask_blur is not None:
            args += ['adb', diffusion_args.adetailer_mask_blur]

        if diffusion_args.adetailer_mask_dilation is not None:
            args += ['add', diffusion_args.adetailer_mask_dilation]

        if diffusion_args.adetailer_size is not None:
            args += ['adsz', diffusion_args.adetailer_size]

        if diffusion_args.sdxl_refiner_clip_skip is not None:
            args += ['rcs', diffusion_args.sdxl_refiner_clip_skip]

        if diffusion_args.sdxl_high_noise_fraction is not None:
            args += ['hnf', diffusion_args.sdxl_high_noise_fraction]

        if diffusion_args.sdxl_refiner_pag_scale is not None:
            args += ['rps', diffusion_args.sdxl_refiner_pag_scale]

        if diffusion_args.sdxl_refiner_pag_adaptive_scale is not None:
            args += ['rpas', diffusion_args.sdxl_refiner_pag_adaptive_scale]

        if diffusion_args.sdxl_refiner_guidance_rescale is not None:
            args += ['rgr', diffusion_args.sdxl_refiner_guidance_rescale]

        if diffusion_args.tea_cache_rel_l1_threshold is not None:
            args += ['tct', diffusion_args.tea_cache_rel_l1_threshold]

        if diffusion_args.spectrum_window_size is not None:
            args += ['spw', diffusion_args.spectrum_window_size]

        if diffusion_args.spectrum_flex_window is not None:
            args += ['spf', diffusion_args.spectrum_flex_window]

        if diffusion_args.ras_high_ratio is not None:
            args += ['rshr', diffusion_args.ras_high_ratio]

        if diffusion_args.ras_sample_ratio is not None:
            args += ['rssr', diffusion_args.ras_sample_ratio]

        if diffusion_args.ras_starvation_scale is not None:
            args += ['rsss', diffusion_args.ras_starvation_scale]

        if diffusion_args.ras_error_reset_steps is not None:
            args += ['rsrs', '-'.join(map(str, diffusion_args.ras_error_reset_steps))]

        if diffusion_args.ras_metric is not None:
            args += ['rsm', diffusion_args.ras_metric]

        if diffusion_args.ras_start_step is not None:
            args += ['rssp', diffusion_args.ras_start_step]

        if diffusion_args.ras_end_step is not None:
            args += ['rsep', diffusion_args.ras_end_step]

        if diffusion_args.ras_skip_num_step is not None:
            args += ['rssn', diffusion_args.ras_skip_num_step]

        if diffusion_args.ras_skip_num_step_length is not None:
            args += ['rssl', diffusion_args.ras_skip_num_step_length]

        return args

    def _get_base_extra_config_opts(self, args: _pipelinewrapper.GenerationArguments):
        render_loop_opts = []

        if self._c_config.seed_image_processors:
            render_loop_opts.append(('--seed-image-processors',
                                     self._c_config.seed_image_processors))

        if self._c_config.mask_image_processors:
            render_loop_opts.append(('--mask-image-processors',
                                     self._c_config.mask_image_processors))

        if self._c_config.control_image_processors:
            render_loop_opts.append(('--control-image-processors',
                                     self._c_config.control_image_processors))

        if self._c_config.last_frame_image_processors:
            render_loop_opts.append(('--last-frame-image-processors',
                                     self._c_config.last_frame_image_processors))

        if self._c_config.reference_image_processors:
            render_loop_opts.append(('--reference-image-processors',
                                     self._c_config.reference_image_processors))

        if self._c_config.adapter_image_processors:
            render_loop_opts.append(('--adapter-image-processors',
                                     self._c_config.adapter_image_processors))

        if self._c_config.wan_pose_image_processors:
            render_loop_opts.append(('--wan-pose-image-processors',
                                     self._c_config.wan_pose_image_processors))

        if self._c_config.wan_face_image_processors:
            render_loop_opts.append(('--wan-face-image-processors',
                                     self._c_config.wan_face_image_processors))

        if self._c_config.wan_driving_image_processors:
            render_loop_opts.append(('--wan-driving-image-processors',
                                     self._c_config.wan_driving_image_processors))

        if self._c_config.wan_background_image_processors:
            render_loop_opts.append(('--wan-background-image-processors',
                                     self._c_config.wan_background_image_processors))

        if self._c_config.post_processors:
            render_loop_opts.append(('--post-processors',
                                     self._c_config.post_processors))

        if self.image_processor_loader.plugin_module_paths:
            render_loop_opts.append(('--plugin-modules',
                                     self.image_processor_loader.plugin_module_paths))

        if self._c_config.seeds_to_images:
            render_loop_opts.append(('--seeds-to-images',))

        if self._c_config.output_prefix:
            render_loop_opts.append(('--output-prefix', self._c_config.output_prefix))

        if self._c_config.output_size is not None and args.width is None:
            # sometimes, output size can be specified with effects (such as resizing input images)
            # even when it does not get passed as a parameter to the diffusion
            # pipeline wrapper, without this statement, the command line will not be accurately
            # reproduced in entirety for those cases
            render_loop_opts.append(('--output-size',
                                     _textprocessing.format_size(self._c_config.output_size)))

        return render_loop_opts

    def _get_gen_config_overrides(self):
        # We already define --seed-image-processors in extra opts,
        # and this value maps to that as well, so override it with None
        # so the option is not generated twice

        return {
            'decoded_latents_image_processor_uris': None
        }

    def _setup_batch_size_config_opts(self,
                                      file_title: str,
                                      extra_opts_out: list[tuple[str, typing.Any] | tuple[str]],
                                      extra_comments_out: list[str],
                                      batch_index: int,
                                      generation_result: _pipelinewrapper.GenerationResult):

        if generation_result.image_count > 1:
            if self._c_config.batch_grid_size is not None:
                extra_opts_out.append(('--batch-grid-size',
                                       _textprocessing.format_size(self._c_config.batch_grid_size)))
            else:
                extra_comments_out.append(
                    f'{file_title} {batch_index + 1} from a batch of {generation_result.image_count}')

    def _gen_dgenerate_config(self,
                              args: _pipelinewrapper.GenerationArguments | None = None,
                              extra_opts:
                              collections.abc.Sequence[tuple[str] | tuple[str, typing.Any]] | None = None,
                              extra_comments: collections.abc.Iterable[str] | None = None) -> str:

        return self._pipeline_wrapper.gen_dgenerate_config(
            args,
            extra_opts=self._get_base_extra_config_opts(args) + (
                extra_opts if extra_opts else []),
            extra_comments=extra_comments,
            omit_device=True,
            overrides=self._get_gen_config_overrides()
        )

    def _gen_dgenerate_command(self,
                               args: _pipelinewrapper.GenerationArguments | None = None,
                               extra_opts: collections.abc.Sequence[
                                               tuple[str] | tuple[str, typing.Any]] | None = None) -> str:

        return self._pipeline_wrapper.gen_dgenerate_command(
            args,
            extra_opts=self._get_base_extra_config_opts(args) + (
                extra_opts if extra_opts else []),
            omit_device=True,
            overrides=self._get_gen_config_overrides()
        )

    def _write_image(self,
                     filename_components: list[str],
                     image: PIL.Image.Image | None,
                     latents: torch.Tensor | None,
                     batch_index: int,
                     diffusion_args: _pipelinewrapper.GenerationArguments,
                     generation_result: _pipelinewrapper.GenerationResult,
                     image_seed: _mediainput.ImageSeed | None = None) -> RenderLoopEventStream:

        self._ensure_output_path()

        extra_opts = []
        extra_comments = []

        # Determine if we're outputting tensors or images
        is_output_latents = self._c_config.is_output_latents()

        file_title = "Tensor" if is_output_latents else "Image"
        self._setup_batch_size_config_opts(file_title=file_title,
                                           extra_opts_out=extra_opts,
                                           extra_comments_out=extra_comments,
                                           batch_index=batch_index,
                                           generation_result=generation_result)

        if image_seed is not None:
            if image_seed.is_animation_frame:
                extra_opts.append(('--frame-start', image_seed.frame_index))
                extra_opts.append(('--frame-end', image_seed.frame_index))
            extra_opts.append(('--image-seeds', image_seed.uri))

        config_txt = \
            self._gen_dgenerate_config(
                diffusion_args,
                extra_opts=extra_opts,
                extra_comments=extra_comments)

        generated_image_event = ImageGeneratedEvent(
            origin=self,
            image=image,
            latents=latents,
            generation_step=self.generation_step,
            batch_index=batch_index,
            suggested_directory=self._c_config.output_path,
            suggested_filename=self._join_output_filename(
                filename_components,
                ext=self._c_config.image_format,
                with_output_path=False),
            diffusion_args=diffusion_args,
            image_seed=image_seed,
            command_string=self._gen_dgenerate_command(
                diffusion_args,
                extra_opts=extra_opts),
            config_string=config_txt
        )

        yield generated_image_event

        if self.disable_writes or (self._c_config.no_frames and image_seed and image_seed.is_animation_frame):
            return

        config_filename = None

        # Generate and touch filenames avoiding duplicates in a way
        # that is multiprocess safe between instances of dgenerate
        # when --output-overwrite is not specified, otherwise just
        # overwrite the files if they exist.

        if self._c_config.output_configs:
            if not self._c_config.output_overwrite:
                output_filename, config_filename = \
                    _filelock.touch_avoid_duplicate(
                        self._c_config.output_path,
                        path_maker=_filelock.suffix_path_maker(
                            [self._join_output_filename(filename_components, ext=self._c_config.image_format),
                             self._join_output_filename(filename_components, ext='dgen')],
                            suffix='_duplicate_'))
            else:
                output_filename = self._join_output_filename(
                    filename_components, ext=self._c_config.image_format
                )

                config_filename = self._join_output_filename(
                    filename_components, ext='dgen'
                )
        else:
            if not self._c_config.output_overwrite:
                output_filename = _filelock.touch_avoid_duplicate(
                    self._c_config.output_path,
                    path_maker=_filelock.suffix_path_maker(
                        self._join_output_filename(filename_components,
                                                   ext=self._c_config.image_format),
                        suffix='_duplicate_'))
            else:
                output_filename = self._join_output_filename(
                    filename_components, ext=self._c_config.image_format
                )

        # Write out to the empty files
        if is_output_latents:
            # Save tensor output
            assert latents is not None

            _mediaoutput.save_tensor_file(
                tensor=latents,
                path_or_file=output_filename,
                file_format=self._c_config.image_format
            )

            output_type_name = "Tensor"
        else:
            # Save image output
            assert image is not None

            if self._c_config.output_metadata:
                if output_filename.lower().endswith(('.jpg', '.jpeg')):
                    image.save(
                        output_filename,
                        exif=_image.create_jpeg_exif_with_user_comment(config_txt)
                    )
                else:
                    metadata = PIL.PngImagePlugin.PngInfo()
                    metadata.add_text("DgenerateConfig", config_txt)
                    image.save(output_filename, pnginfo=metadata)
            else:
                image.save(output_filename)

                # prevent circular import
                import dgenerate.auto1111_metadata as _auto1111_metadata

                if self._c_config.output_auto1111_metadata:
                    _auto1111_metadata.convert_and_insert_metadata(
                        output_filename, dgenerate_config=config_txt
                    )

            output_type_name = "Image"

        is_last_output = batch_index == generation_result.output_count - 1
        # Only underline the last output write message in a batch of rendered
        # outputs when --batch-size > 1

        if self._c_config.output_configs:
            with open(config_filename, "w", encoding='utf-8') as config_file:
                config_file.write(config_txt)

            yield ImageFileSavedEvent(origin=self,
                                      generated_event=generated_image_event,
                                      path=output_filename,
                                      config_filename=config_filename)

            _messages.log(
                f'Wrote {output_type_name} File: "{output_filename}"\n'
                f'Wrote Config File: "{config_filename}"',
                underline=is_last_output)
        else:
            yield ImageFileSavedEvent(origin=self,
                                      generated_event=generated_image_event,
                                      path=output_filename)

            _messages.log(f'Wrote {output_type_name} File: "{output_filename}"',
                          underline=is_last_output)

        # Append to written images for the current run
        self._written_images.write(pathlib.Path(output_filename).absolute().as_posix() + '\n')

    def _write_generation_result(self,
                                 filename_components: list[str],
                                 diffusion_args: _pipelinewrapper.GenerationArguments,
                                 generation_result: _pipelinewrapper.GenerationResult,
                                 image_seed: _mediainput.ImageSeed | None = None) -> RenderLoopEventStream:

        # Determine if we're working with images or latents
        has_images = generation_result.has_images
        has_latents = generation_result.has_latents
        is_output_latents = self._c_config.is_output_latents()

        if self._c_config.batch_grid_size is None:
            # Handle individual outputs (no grid)
            if has_images and not is_output_latents:
                # Standard image output
                for batch_idx, image in enumerate(generation_result.images):
                    name_components = filename_components.copy()
                    if generation_result.image_count > 1:
                        name_components += ['image', batch_idx + 1]

                    yield from self._write_image(name_components,
                                                 image,
                                                 None,  # latents
                                                 batch_idx,
                                                 diffusion_args,
                                                 generation_result,
                                                 image_seed)
            elif has_latents and is_output_latents:
                # Tensor output
                for batch_idx, latents in enumerate(generation_result.latents):
                    name_components = filename_components.copy()
                    if generation_result.latents_count > 1:
                        name_components += ['latent', batch_idx + 1]

                    yield from self._write_image(name_components,
                                                 None,  # image
                                                 latents,
                                                 batch_idx,
                                                 diffusion_args,
                                                 generation_result,
                                                 image_seed)
            elif has_images and is_output_latents:
                assert False, (
                    f"Mismatch between output format and generation result: "
                    f"tensor_output={is_output_latents}, has_images={has_images}, has_latents={has_latents}"
                )
            elif has_latents and not is_output_latents:
                raise RenderLoopConfigError(
                    'The pipeline returned latents, but image output was requested.')
            elif not has_images and not has_latents:
                raise RenderLoopConfigError(
                    'The pipeline returned no images or latents.')
        else:
            # Handle grid output
            if has_images and not is_output_latents:
                if generation_result.image_count > 1:
                    image = generation_result.image_grid(self._c_config.batch_grid_size)
                else:
                    image = generation_result.image

                yield from self._write_image(filename_components,
                                             image,
                                             None,  # latents
                                             0,
                                             diffusion_args,
                                             generation_result,
                                             image_seed)
            elif has_latents and is_output_latents:
                raise RenderLoopConfigError(
                    "RenderLoopConfig option batch_grid_size is unsupported when using a latent output."
                )
            elif has_latents and not is_output_latents:
                raise RenderLoopConfigError(
                    'The pipeline returned latents, but image output was requested.')
            else:
                assert False, (
                    f"Mismatch between output format and generation result: "
                    f"tensor_output={is_output_latents}, has_images={has_images}, has_latents={has_latents}"
                )

    def _write_animation_frame(self,
                               diffusion_args: _pipelinewrapper.GenerationArguments,
                               image_seed_obj: _mediainput.ImageSeed,
                               generation_result: _pipelinewrapper.GenerationResult) -> RenderLoopEventStream:

        filename_components = [*self._gen_filename_components_base(diffusion_args),
                               'frame',
                               image_seed_obj.frame_index + 1,
                               'step',
                               self._generation_step + 1]

        yield from self._write_generation_result(filename_components,
                                                 diffusion_args,
                                                 generation_result,
                                                 image_seed_obj)

    def _write_image_seed_gen_image(self,
                                    diffusion_args: _pipelinewrapper.GenerationArguments,
                                    image_seed_obj: _mediainput.ImageSeed,
                                    generation_result: _pipelinewrapper.GenerationResult) -> RenderLoopEventStream:
        filename_components = [*self._gen_filename_components_base(diffusion_args),
                               'step',
                               self._generation_step + 1]

        yield from self._write_generation_result(filename_components,
                                                 diffusion_args,
                                                 generation_result,
                                                 image_seed_obj)

    def _write_prompt_only_image(self,
                                 diffusion_args: _pipelinewrapper.GenerationArguments,
                                 generation_result: _pipelinewrapper.GenerationResult) \
            -> RenderLoopEventStream:
        filename_components = [*self._gen_filename_components_base(diffusion_args),
                               'step',
                               self._generation_step + 1]

        yield from self._write_generation_result(filename_components,
                                                 diffusion_args,
                                                 generation_result)

    def _pre_generation_step(self,
                             diffusion_args: _pipelinewrapper.GenerationArguments,
                             image_seed=None):

        self._last_frame_time = 0
        self._frame_time_sum = 0
        self._generation_step += 1

        control_guidance = bool(
            image_seed is not None
            and getattr(image_seed, 'is_single_spec', False)
            and (self._c_config.controlnet_uris
                 or self._c_config.control_lora_uris
                 or self._c_config.t2i_adapter_uris))
        desc = diffusion_args.describe_pipeline_wrapper_args(
            self._c_config.model_type,
            refiner=self._c_config.sdxl_refiner_uri is not None,
            image_seed=image_seed,
            control_guidance=control_guidance,
            adetailer=bool(self._c_config.adetailer_detector_uris))

        total_steps = self._c_config.calculate_generation_steps()

        _messages.log(
            f'Generation Step: {self._generation_step + 1} / {total_steps}\n'
            + desc, underline=True)

        yield StartingGenerationStepEvent(
            origin=self,
            generation_step=self._generation_step,
            total_steps=total_steps
        )

    def _animation_frame_pre_generation(self, image_seed: _mediainput.ImageSeed):
        if self._last_frame_time == 0:
            eta = None
        else:
            self._frame_time_sum += time.time() - self._last_frame_time
            eta_seconds = (self._frame_time_sum / image_seed.frame_index) * (
                    image_seed.total_frames - image_seed.frame_index)
            eta = datetime.timedelta(seconds=eta_seconds)

        self._last_frame_time = time.time()

        eta_str = str(eta) if eta is not None else 'tbd...'

        _messages.log(
            f'Generating frame {image_seed.frame_index + 1} / {image_seed.total_frames}, Completion ETA: {eta_str}',
            underline=True)

        if eta is not None:
            yield AnimationETAEvent(origin=self,
                                    frame_index=image_seed.frame_index,
                                    total_frames=image_seed.total_frames, eta=eta)

    def run(self):
        """
        Run the diffusion loop.

        Calls :py:meth:`RenderLoopConfig.check` and
        :py:meth:`RenderLoopConfig.fill_defaults` on a copy of your configuration
        before generation. Omitted guidance and inference-step lists stay unset
        on that copy (**auto** in step text); the pipeline wrapper or video
        pipeline supplies numeric values when each step runs.

        :raises RenderLoopConfigError:
        :raises dgenerate.ModelNotFoundError:
        :raises dgenerate.OutOfMemoryError:

        """
        try:
            with _hfhub.auth_token_context(self.config.auth_token):
                for _ in self._run():
                    continue
        except _pipelinewrapper.GenerationArgumentsHelpException as e:
            _messages.log(e)
            pass

    def events(self) -> RenderLoopEventStream:
        """
        Run the render loop, and iterate over a stream of event objects produced by the render loop.

        This calls :py:meth:`RenderLoopConfig.check` and
        :py:meth:`RenderLoopConfig.fill_defaults` on a copy of your configuration
        prior to running.

        Event objects are of the union type :py:data:`.RenderLoopEvent`.

        A video pipeline yields :py:class:`VideoGeneratedEvent` with the frames
        and soundtrack in memory. ``disable_writes=True`` skips the file, and
        :py:meth:`VideoGeneratedEvent.write` muxes the clip to a path or a stream.

        The exceptions mentioned here are those you may encounter upon iterating,
        they will not occur upon simple acquisition of the event stream iterator.

        :raises RenderLoopConfigError:
        :raises dgenerate.ModelNotFoundError:
        :raises dgenerate.OutOfMemoryError:

        :return: :py:data:`.RenderLoopEventStream`
        """
        try:
            with _hfhub.auth_token_context(self.config.auth_token):
                yield from self._run()
        except _pipelinewrapper.GenerationArgumentsHelpException as e:
            _messages.log(e)
            pass

    def _create_pipeline_wrapper(self):
        self._pipeline_wrapper = _pipelinewrapper.PipelineWrapper(
            self._c_config.model_path,
            dtype=self._c_config.dtype,
            device=self._c_config.device,
            model_type=self._c_config.model_type,
            revision=self._c_config.revision,
            variant=self._c_config.variant,
            subfolder=self._c_config.subfolder,
            original_config=self._c_config.original_config,
            second_model_original_config=self._c_config.second_model_original_config,
            cache_dit_config=self._c_config.cache_dit_config,
            unet_uri=self._c_config.unet_uri,
            second_model_unet_uri=self._c_config.second_model_unet_uri,
            transformer_uri=self._c_config.transformer_uri,
            wan_second_transformer_uri=self._c_config.wan_second_transformer_uri,
            vae_uri=self._c_config.vae_uri,
            lora_uris=self._c_config.lora_uris,
            lora_fuse_scale=self._c_config.lora_fuse_scale,
            lora_disk_fuse=self._c_config.lora_disk_fuse,
            control_lora_uris=
            self._c_config.control_lora_uris if self._c_config.image_seeds else [],
            control_lora_fuse_scale=self._c_config.control_lora_fuse_scale,
            ltx_ic_lora_uri=self._c_config.ltx_ic_lora_uri,
            image_encoder_uri=self._c_config.image_encoder_uri,
            ip_adapter_uris=self._c_config.ip_adapter_uris,
            textual_inversion_uris=self._c_config.textual_inversion_uris,
            text_encoder_uris=self._c_config.text_encoder_uris,
            second_model_text_encoder_uris=self._c_config.second_model_text_encoder_uris,
            controlnet_uris=
            self._c_config.controlnet_uris if self._c_config.image_seeds else [],
            t2i_adapter_uris=
            self._c_config.t2i_adapter_uris if self._c_config.image_seeds else [],
            sdxl_refiner_uri=self._c_config.sdxl_refiner_uri,
            s_cascade_decoder_uri=self._c_config.s_cascade_decoder_uri,
            second_model_cpu_offload=bool(self._c_config.second_model_cpu_offload),
            second_model_sequential_offload=bool(self._c_config.second_model_sequential_offload),
            second_model_group_offload=bool(self._c_config.second_model_group_offload),
            safety_checker=self._c_config.safety_checker,
            auth_token=self._c_config.auth_token,
            local_files_only=self._c_config.offline_mode,
            model_extra_modules=self.model_extra_modules,
            second_model_extra_modules=self.second_model_extra_modules,
            model_cpu_offload=self._c_config.model_cpu_offload,
            model_sequential_offload=self._c_config.model_sequential_offload,
            model_group_offload=self._c_config.model_group_offload,
            torch_compile=self._c_config.torch_compile,
            prompt_weighter_loader=self.prompt_weighter_loader,
            latents_processor_loader=self.latents_processor_loader,
            decoded_latents_image_processor_loader=self.decoded_latents_image_processor_loader,
            adetailer_detector_uris=self._c_config.adetailer_detector_uris,
            adetailer_crop_control_image=bool(self._c_config.adetailer_crop_control_image),
            quantizer_uri=self._c_config.quantizer_uri,
            quantizer_map=self._c_config.quantizer_map,
            second_model_quantizer_uri=self._c_config.second_model_quantizer_uri,
            second_model_quantizer_map=self._c_config.second_model_quantizer_map
        )
        return self._pipeline_wrapper

    def _ensure_output_path(self):
        """
        Create the output path mentioned in the configuration and its parent directories if necessary
        """

        if not self.disable_writes:
            pathlib.Path(self._c_config.output_path).mkdir(parents=True, exist_ok=True)

    def _run(self) -> RenderLoopEventStream:
        self._c_config = self.config.copy()
        self._c_config.check()
        self._c_config.fill_defaults()

        self._ensure_output_path()

        self._written_images = _files.GCFile(
            tempfile.TemporaryFile('w+t'))
        self._written_animations = _files.GCFile(
            tempfile.TemporaryFile('w+t'))

        self._generation_step = -1
        self._frame_time_sum = 0
        self._last_frame_time = 0

        generation_steps = self._c_config.calculate_generation_steps()

        if generation_steps == 0:
            _messages.log(f'Options resulted in no generation steps, nothing to do.', underline=True)
            return

        _messages.log(f'Beginning {generation_steps} generation steps...', underline=True)

        preview_token = None
        if self._c_config.preview is not None:
            preview_window = _pipelinewrapper.preview_window()
            preview_token = _pipelinewrapper.push_preview(
                preview_window, self._c_config.preview)
            # Before the pipeline loads, while there is still memory for the window.
            preview_window.open()

        try:
            self._init_post_processor()

            if _pipelinewrapper.model_type_is_video_family(self._c_config.model_type):
                pipeline_wrapper = self._create_pipeline_wrapper()
                yield from self._render_video(pipeline_wrapper)
            elif self._c_config.image_seeds:
                yield from self._render_with_image_seeds()
            else:
                pipeline_wrapper = self._create_pipeline_wrapper()

                sdxl_high_noise_fractions = \
                    self._c_config.sdxl_high_noise_fractions if \
                        self._c_config.sdxl_refiner_uri is not None else None

                for diffusion_arguments in self._c_config.iterate_diffusion_args(
                        sdxl_high_noise_fraction=sdxl_high_noise_fractions,
                        image_seed_strength=None,
                        upscaler_noise_level=None):
                    diffusion_arguments.batch_size = self._c_config.batch_size
                    diffusion_arguments.sdxl_refiner_edit = self._c_config.sdxl_refiner_edit

                    yield from self._pre_generation_step(diffusion_arguments)

                    with pipeline_wrapper(diffusion_arguments) as generation_result:
                        self._run_postprocess(generation_result)
                        yield from self._write_prompt_only_image(
                            diffusion_arguments,
                            generation_result)
        finally:
            if preview_token is not None:
                _pipelinewrapper.pop_preview(preview_token)
            self._destroy_post_processor()

    def _init_post_processor(self):
        if self._c_config.post_processors is None:
            self._post_processor = None
        else:
            self._post_processor = self.image_processor_loader.load(
                self._c_config.post_processors,
                device=self._c_config.device,
                local_files_only=self._c_config.offline_mode,
                auth_token=self._c_config.auth_token
            )
            _messages.debug_log('Loaded Post Processor:', self._post_processor)

    def _destroy_post_processor(self):
        if self._post_processor is None:
            return

        self._post_processor.to('cpu')
        del self._post_processor
        self._post_processor = None

    def _run_postprocess(self, generation_result: _pipelinewrapper.GenerationResult):
        if self._post_processor is not None:
            if generation_result.has_images:
                for idx, image in enumerate(generation_result.images):
                    img = self._post_processor.process(image)
                    generation_result.images[idx] = img
            else:
                _messages.warning(
                    f'Post processor step ({str(self._post_processor)}) is being '
                    f'skipped due to output being latents.')

    def _load_image_processors(self, processors):
        if not processors:
            return None

        processor_chain = [[]]

        for processor in processors:
            if processor != IMAGE_PROCESSOR_SEP:
                processor_chain[-1].append(processor)
            else:
                processor_chain.append([])

        if len(processor_chain) == 1:
            r = self.image_processor_loader.load(
                processor_chain[0],
                device=self._c_config.device,
                local_files_only=self._c_config.offline_mode,
                auth_token=self._c_config.auth_token)
        else:
            r = [self.image_processor_loader.load(p,
                                                  device=self._c_config.device,
                                                  local_files_only=self._c_config.offline_mode,
                                                  auth_token=self._c_config.auth_token)
                 for p in processor_chain]

        return r

    def _load_seed_image_processors(self):
        if not self._c_config.seed_image_processors:
            return None

        r = self._load_image_processors(self._c_config.seed_image_processors)

        _messages.debug_log('Loaded Seed Image Processor(s):', r)

        return r

    def _load_mask_image_processors(self):
        if not self._c_config.mask_image_processors:
            return None

        r = self._load_image_processors(self._c_config.mask_image_processors)

        _messages.debug_log('Loaded Mask Image Processor(s):', r)

        return r

    def _load_control_image_processors(self):
        if not self._c_config.control_image_processors:
            return None

        r = self._load_image_processors(self._c_config.control_image_processors)

        _messages.debug_log('Loaded Control Image Processor(s):', r)

        return r

    def _load_config_processors(self, name: str):
        processors = getattr(self._c_config, name, None)
        if not processors:
            return None

        r = self._load_image_processors(processors)

        _messages.debug_log(f'Loaded {name}:', r)

        return r

    @staticmethod
    def _cpu_processors(*processors):
        for processor in processors:
            if processor is None:
                continue
            items = processor if isinstance(processor, list) else [processor]
            for item in items:
                if item is not None and hasattr(item, 'to'):
                    item.to('cpu')

    def _render_with_image_seeds(self):
        # unintuitive, but these should be long-lived and then
        # garbage collected, if they are not specified by the user
        # these will return None
        seed_image_processor = self._load_seed_image_processors()
        mask_image_processor = self._load_mask_image_processors()
        control_image_processor = self._load_control_image_processors()
        reference_image_processor = self._load_config_processors('reference_image_processors')
        adapter_image_processor = self._load_config_processors('adapter_image_processors')
        try:
            yield from self._render_with_image_seeds_unmanaged(
                seed_image_processor,
                mask_image_processor,
                control_image_processor,
                reference_image_processor,
                adapter_image_processor)
        finally:
            self._cpu_processors(
                seed_image_processor,
                mask_image_processor,
                control_image_processor,
                reference_image_processor,
                adapter_image_processor)

    def _get_media_reader_path_opener(self):
        """
        Returns a function that can be used to open media files for reading.
        This is used by the image seed processor to read images and videos.
        """
        return functools.partial(
            _mediainput.fetch_media_data_stream,
            local_files_only=self._c_config.offline_mode)

    def _should_skip_external_resize(self) -> bool:
        """
        Determines if we should skip external resizing and let the PipelineWrapper handle it.
        This is needed for:

        - Models using image encoders (like Stable Cascade) where input size doesn't matter
        - MiniMax-H3-Image, which resizes each reference on its own
        
        :return: True if resizing should be skipped, False otherwise
        """
        model_type = self._c_config.model_type
        return (_pipelinewrapper.model_type_is_s_cascade_family(model_type)
                or _pipelinewrapper.model_type_is_minimax_h3_image(model_type))

    def _render_with_image_seeds_unmanaged(
            self,
            seed_image_processor: _mediainput.ImageProcessorSpec,
            mask_image_processor: _mediainput.ImageProcessorSpec,
            control_image_processor: _mediainput.ImageProcessorSpec,
            reference_image_processor: _mediainput.ImageProcessorSpec = None,
            adapter_image_processor: _mediainput.ImageProcessorSpec = None):

        pipeline_wrapper = self._create_pipeline_wrapper()

        def iterate_image_seeds():
            # image seeds have already had logical and syntax validation performed
            if not self._c_config.seeds:
                raise RenderLoopConfigError('seeds must contain at least one seed.')
            for idx, uri_to_parsed in enumerate(zip(self._c_config.image_seeds, self._c_config.parsed_image_seeds)):
                yield uri_to_parsed[0], uri_to_parsed[1], self._c_config.seeds[idx % len(self._c_config.seeds)]

        for image_seed_uri, parsed_image_seed, seed_to_image in list(iterate_image_seeds()):

            is_control_guidance_spec = (
                self._c_config.controlnet_uris
                or self._c_config.control_lora_uris
                or self._c_config.t2i_adapter_uris
            ) and parsed_image_seed.is_single_spec

            if is_control_guidance_spec:
                _messages.log(f'Processing Control Image: "{image_seed_uri}"', underline=True)
            else:
                _messages.log(f'Processing Image Seed: "{image_seed_uri}"', underline=True)

            overrides = {}
            if self._c_config.seeds_to_images:
                overrides['seed'] = [seed_to_image]
            if parsed_image_seed.ltx_condition_strength is not None:
                overrides['image_seed_strength'] = [parsed_image_seed.ltx_condition_strength]

            arg_iterator = self._c_config.iterate_diffusion_args(**overrides)

            if is_control_guidance_spec:
                seed_info = _mediainput.get_control_image_info(
                    parsed_image_seed,
                    self._c_config.frame_start,
                    self._c_config.frame_end,
                    path_opener=self._get_media_reader_path_opener()
                )
            else:
                seed_info = _mediainput.get_image_seed_info(
                    parsed_image_seed,
                    self._c_config.frame_start,
                    self._c_config.frame_end,
                    path_opener=self._get_media_reader_path_opener()
                )

            if is_control_guidance_spec:
                def image_seed_iterator():
                    yield from _mediainput.iterate_control_image(
                        uri=parsed_image_seed,
                        frame_start=self._c_config.frame_start,
                        frame_end=self._c_config.frame_end,
                        resize_resolution=None if self._should_skip_external_resize() else self._c_config.output_size,
                        aspect_correct=not self._c_config.no_aspect,
                        image_processor=control_image_processor,
                        path_opener=self._get_media_reader_path_opener()
                    )

            else:
                def image_seed_iterator():
                    # Skip automatic resizing when inpaint crop is enabled - let the pipeline wrapper handle it
                    if self._c_config.is_inpaint_crop_enabled():
                        resize_resolution = None
                    else:
                        if not self._should_skip_external_resize():
                            resize_resolution = self._c_config.output_size
                        else:
                            resize_resolution = None

                    yield from _mediainput.iterate_image_seed(
                        uri=parsed_image_seed,
                        frame_start=self._c_config.frame_start,
                        frame_end=self._c_config.frame_end,
                        resize_resolution=resize_resolution,
                        aspect_correct=not self._c_config.no_aspect,
                        seed_image_processor=seed_image_processor,
                        mask_image_processor=mask_image_processor,
                        control_image_processor=control_image_processor,
                        reference_image_processor=reference_image_processor,
                        adapter_image_processor=adapter_image_processor,
                        path_opener=self._get_media_reader_path_opener(),
                        # Independent references may differ in size. An inpaint
                        # mask is still checked against its image in the wrapper.
                        check_dimensions_match=not (
                            _pipelinewrapper.model_type_seed_images_may_differ(
                                self._c_config.model_type)))

            if seed_info.is_animation:

                if is_control_guidance_spec:
                    def set_extra_args(args: _pipelinewrapper.GenerationArguments,
                                       ci_obj: _mediainput.ImageSeed):
                        args.control_images = ci_obj.control_images
                else:
                    def set_extra_args(args: _pipelinewrapper.GenerationArguments,
                                       ims_obj: _mediainput.ImageSeed):
                        self._assign_image_seed_frames(args, ims_obj)

                yield from self._render_animation(pipeline_wrapper=pipeline_wrapper,
                                                  set_wrapper_args_per_image_seed=set_extra_args,
                                                  arg_iterator=arg_iterator,
                                                  image_seed_iterator=image_seed_iterator,
                                                  fps=seed_info.fps,
                                                  parsed_image_seed=parsed_image_seed)
                continue

            for diffusion_arguments in arg_iterator:
                diffusion_arguments.batch_size = self._c_config.batch_size
                diffusion_arguments.sdxl_refiner_edit = self._c_config.sdxl_refiner_edit

                yield from self._pre_generation_step(
                    diffusion_arguments, image_seed=parsed_image_seed)

                with next(image_seed_iterator()) as image_seed:
                    if is_control_guidance_spec:
                        diffusion_arguments.control_images = image_seed.control_images
                    else:
                        self._assign_image_seed_frames(diffusion_arguments, image_seed)

                    with pipeline_wrapper(diffusion_arguments) as generation_result:
                        self._run_postprocess(generation_result)
                        yield from self._write_image_seed_gen_image(
                            diffusion_arguments,
                            image_seed,
                            generation_result)

    def _assign_image_seed_frames(self,
                                  args: _pipelinewrapper.GenerationArguments,
                                  image_seed: _mediainput.ImageSeed):
        """
        Copy one zipped frame onto the pipeline arguments.

        Flux.2 text-to-image has no img2img init. Those frames are references.
        The HunyuanImage refiner is one of these condition seeds. Its pipeline
        call receives that seed as ``image``.
        ``--adetailer-detectors`` is inpaint, so that seed stays the init image.
        ``reference=`` on an inpaint seed stays beside the init image and mask.
        A video in either slot was already zipped by the image-seed reader.
        """
        condition_images = (
            _pipelinewrapper.model_type_image_is_condition(self._c_config.model_type)
            and image_seed.images is not None
            and image_seed.mask_images is None
            and not self._c_config.adetailer_detector_uris)

        if condition_images:
            references = list(image_seed.images)
            if image_seed.reference_images:
                references.extend(image_seed.reference_images)
            args.reference_images = references
            if self._c_config.seed_image_processors and \
                    any(_torchutil.is_tensor(img) for img in references):
                args.decoded_latents_image_processor_uris = \
                    self._c_config.seed_image_processors
        else:
            if image_seed.images is not None:
                args.images = image_seed.images
                if self._c_config.seed_image_processors and \
                        any(_torchutil.is_tensor(img) for img in image_seed.images):
                    args.decoded_latents_image_processor_uris = \
                        self._c_config.seed_image_processors
            if image_seed.reference_images is not None:
                args.reference_images = image_seed.reference_images

        if image_seed.latents is not None:
            args.latents = image_seed.latents
        if image_seed.mask_images is not None:
            args.mask_images = image_seed.mask_images
        if image_seed.control_images is not None:
            args.control_images = image_seed.control_images
        if image_seed.adapter_images is not None:
            args.ip_adapter_images = image_seed.adapter_images
        if image_seed.floyd_image is not None:
            args.floyd_image = image_seed.floyd_image

    def _gen_animation_filename(self,
                                diffusion_args: _pipelinewrapper.GenerationArguments,
                                generation_step,
                                ext):

        components = ['ANIM',
                      *self._gen_filename_components_base(diffusion_args),
                      'step', generation_step + 1]

        return self._join_output_filename(components, ext=ext)

    def _render_video(self,
                      pipeline_wrapper: _pipelinewrapper.PipelineWrapper) -> RenderLoopEventStream:
        processors = self._video_image_processors()
        try:
            if self._c_config.image_seeds:
                if not self._c_config.seeds:
                    raise RenderLoopConfigError('seeds must contain at least one seed.')
                entries = []
                for idx, (uri, parsed) in enumerate(
                        zip(self._c_config.image_seeds, self._c_config.parsed_image_seeds)):
                    entries.append((
                        uri,
                        parsed,
                        self._c_config.seeds[idx % len(self._c_config.seeds)]))
            else:
                entries = [(None, None, None)]

            for uri, parsed, seed_to_image in entries:
                if uri is not None:
                    _messages.log(f'Processing Image Seed: "{uri}"', underline=True)

                _videopipelines.classify_video_seed(
                    self._c_config.model_type, parsed, bool(self._c_config.ltx_ic_lora_uri),
                    controlnet=bool(self._c_config.controlnet_uris))
                overrides = {}
                if uri is not None and self._c_config.seeds_to_images:
                    overrides['seed'] = [seed_to_image]
                if parsed is not None and parsed.ltx_condition_strength is not None:
                    extras_need_global = any(
                        extra.ltx_condition_strength is None
                        for extra in (parsed.ltx_extra_conditions or []))
                    if not extras_need_global:
                        overrides['image_seed_strength'] = [None]

                for diffusion_arguments in self._c_config.iterate_diffusion_args(**overrides):
                    diffusion_arguments.batch_size = self._c_config.batch_size
                    owned_images = []
                    try:
                        self._assign_video_conditioning(
                            diffusion_arguments,
                            parsed,
                            processors,
                            owned_images)
                        yield from self._pre_generation_step(diffusion_arguments)
                        scheduled = self._scheduled_video_clip(diffusion_arguments)
                        if scheduled is not None:
                            fps, total_frames = scheduled
                        else:
                            fps = float(diffusion_arguments.video_fps or 24.0)
                            total_frames = 0
                        starting_animation_event = StartingAnimationEvent(
                            origin=self,
                            total_frames=total_frames,
                            fps=fps,
                            frame_duration=1000.0 / fps if fps else 0.0)
                        yield starting_animation_event
                        if (starting_animation_event.streams()
                                and self._c_config.animation_format == 'frames'):
                            raise RenderLoopConfigError(
                                'StartingAnimationEvent.file needs an animation container. '
                                '--animation-format frames writes one image per frame.')
                        with pipeline_wrapper(diffusion_arguments) as generation_result:
                            self._run_postprocess(generation_result)
                            yield from self._write_video_clip(
                                diffusion_arguments,
                                generation_result,
                                uri,
                                starting_animation_event=starting_animation_event)
                    finally:
                        self._close_owned_images(owned_images)
        finally:
            self._cpu_processors(*processors.values())

    def _video_image_processors(self) -> dict:
        """
        Load the processor chains for each video conditioning slot.

        One ``--seed-image-processors`` chain runs on both the opening media and ``last-frame=``.
        With two chains separated by ``+``, the first runs on the opening media and
        the second on ``last-frame=``. ``--last-frame-image-processors`` overrides the
        second seed chain. Other image-seed keywords use their dedicated flags.
        """
        seed = self._load_seed_image_processors()
        if isinstance(seed, list):
            if len(seed) > 2:
                raise RenderLoopConfigError(
                    'Video models accept at most two seed image processor chains, '
                    'one for the opening image seed media and one for last-frame=.')
            start, end = seed
        else:
            start = end = seed

        last_frame = self._single_video_processor(
            self._load_config_processors('last_frame_image_processors'),
            'last-frame')
        discarded_end = None
        if last_frame is not None:
            if end is not last_frame and end is not start:
                discarded_end = end
            end = last_frame

        processors = {
            'start': start,
            'end': end,
            'control': self._single_video_processor(
                self._load_control_image_processors(), 'control'),
            'mask': self._single_video_processor(
                self._load_mask_image_processors(), 'mask'),
            'reference': self._load_config_processors('reference_image_processors'),
            'wan_pose': self._single_video_processor(
                self._load_config_processors('wan_pose_image_processors'), 'wan-pose'),
            'wan_face': self._single_video_processor(
                self._load_config_processors('wan_face_image_processors'), 'wan-face'),
            'wan_background': self._single_video_processor(
                self._load_config_processors('wan_background_image_processors'), 'wan-background'),
            'wan_driving': self._single_video_processor(
                self._load_config_processors('wan_driving_image_processors'), 'wan-driving'),
            'discarded_end': discarded_end,
        }
        return processors

    @staticmethod
    def _single_video_processor(processor, slot: str):
        if isinstance(processor, list):
            raise RenderLoopConfigError(
                f'Video models accept one {slot} image processor chain.')
        return processor

    def _assign_video_conditioning(self,
                                   diffusion_arguments: _pipelinewrapper.GenerationArguments,
                                   parsed: _mediainput.ImageSeedParseResult | None,
                                   processors: dict,
                                   owned_images: list):
        if parsed is None:
            return
        if parsed.aspect_correct is not None:
            diffusion_arguments.aspect_correct = bool(parsed.aspect_correct)
        model_type = self._c_config.model_type
        wan = _pipelinewrapper.model_type_is_wan_family(model_type)
        fps = diffusion_arguments.video_fps
        if fps is None:
            import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
            fps = _featuredefaults.video_fps_default(model_type)
        max_frames = self._conditioning_max_frames(diffusion_arguments, fps)
        output_fps = fps
        minimax_control = (
            _pipelinewrapper.model_type_is_minimax_h3(model_type)
            and bool(self._c_config.controlnet_uris))
        opening, end, control = _videopipelines.video_seed_slots(
            parsed, bool(self._c_config.ltx_ic_lora_uri),
            control_guidance=minimax_control)
        if minimax_control:
            if control:
                diffusion_arguments.minimax_control_frames = self._load_minimax_control_clip(
                    control, parsed, processors['control'], owned_images)
            if opening and parsed.mask_images:
                diffusion_arguments.minimax_inpaint_frames = self._load_minimax_control_clip(
                    opening, parsed, processors['start'], owned_images)
            if parsed.mask_images:
                diffusion_arguments.minimax_mask_frames = self._load_minimax_control_clip(
                    parsed.mask_images[0], parsed, processors['mask'], owned_images)
        elif opening:
            frames = self._load_video_media(
                opening, parsed, processors['start'], owned_images,
                max_frames, output_fps)
            if len(frames) == 1:
                diffusion_arguments.images = frames
            else:
                diffusion_arguments.video_frames = frames
        if (wan and parsed.ltx_condition_strength is not None
                and diffusion_arguments.image_seed_strength is None):
            diffusion_arguments.image_seed_strength = parsed.ltx_condition_strength
        if end:
            frames = self._load_video_media(
                end, parsed, processors['end'], owned_images,
                max_frames, output_fps)
            if len(frames) == 1:
                diffusion_arguments.end_images = frames
            else:
                diffusion_arguments.end_video_frames = frames
        if control and not minimax_control:
            frames = self._load_video_media(
                control, parsed, processors['control'], owned_images,
                max_frames, output_fps)
            if wan:
                diffusion_arguments.vace_video_frames = frames
            else:
                diffusion_arguments.reference_video_frames = frames
        if parsed.mask_images and not minimax_control:
            frames = self._load_video_media(
                parsed.mask_images[0], parsed, processors['mask'], owned_images,
                max_frames, output_fps)
            diffusion_arguments.mask_video_frames = frames
            diffusion_arguments.vace_mask_frames = frames
        if parsed.reference_images and _pipelinewrapper.model_type_is_minimax_h3(model_type):
            diffusion_arguments.reference_media_paths = self._load_minimax_references(
                parsed, processors.get('reference'), owned_images)
        elif parsed.reference_images:
            refs = []
            reference_processor = processors.get('reference')
            if not isinstance(reference_processor, list):
                reference_processors = (
                    [reference_processor] * len(parsed.reference_images)
                    if reference_processor is not None else
                    [None] * len(parsed.reference_images))
            else:
                reference_processors = reference_processor
            for idx, path in enumerate(parsed.reference_images):
                processor = reference_processors[idx] if idx < len(reference_processors) else None
                refs.extend(self._load_video_media(
                    path, parsed, processor, owned_images,
                    max_frames, output_fps))
            diffusion_arguments.vace_reference_images = refs
        if parsed.wan_pose_video:
            diffusion_arguments.wan_pose_video_frames = self._load_video_media(
                parsed.wan_pose_video, parsed, processors.get('wan_pose'), owned_images,
                None, output_fps)
        if parsed.wan_face_video:
            diffusion_arguments.wan_face_video_frames = self._load_video_media(
                parsed.wan_face_video, parsed, processors.get('wan_face'), owned_images,
                None, output_fps)
        if parsed.wan_background_video:
            diffusion_arguments.wan_background_video_frames = self._load_video_media(
                parsed.wan_background_video, parsed, processors.get('wan_background'), owned_images,
                None, output_fps)
        if _pipelinewrapper.model_type_is_minimax_h3(model_type):
            if parsed.latents:
                if len(parsed.latents) != 1:
                    raise _pipelinewrapper.UnsupportedPipelineConfigError(
                        'minimax-h3-video accepts one video latent file in latents=.')
                diffusion_arguments.latents = _mediainput.load_tensor_file(
                    parsed.latents[0], parsed.latents[0])
            if parsed.audio_latents:
                diffusion_arguments.audio_latents = _mediainput.load_tensor_file(
                    parsed.audio_latents, parsed.audio_latents)
        if parsed.wan_driving_video:
            driving_fps = []
            # Wan-Animate-2 resamples the driving clip to --video-fps inside
            # the pipeline. The other video paths play the loaded frames as-is.
            resample_driving = _pipelinewrapper.model_type_is_wan_animate_2(model_type)
            driving_frames = self._load_video_media(
                parsed.wan_driving_video, parsed, processors.get('wan_driving'), owned_images,
                None, output_fps, fps_out=driving_fps, resample_fps=resample_driving)
            diffusion_arguments.wan_animate_preprocess_output_name = parsed.wan_driving_video
            diffusion_arguments.wan_driving_video_frames = driving_frames
            if driving_fps and driving_fps[0] is not None:
                diffusion_arguments.wan_driving_video_fps = float(driving_fps[0])
            if (not parsed.wan_pose_video and processors.get('wan_pose')
                    and not self._c_config.wan_animate_preprocess):
                diffusion_arguments.wan_pose_video_frames = self._process_copied_frames(
                    driving_frames, processors['wan_pose'], owned_images)
            if (not parsed.wan_face_video and processors.get('wan_face')
                    and not self._c_config.wan_animate_preprocess):
                diffusion_arguments.wan_face_video_frames = self._process_copied_frames(
                    driving_frames, processors['wan_face'], owned_images)
        if _pipelinewrapper.model_type_is_ltx_family(model_type):
            diffusion_arguments.ltx_condition_index = parsed.ltx_condition_index
            diffusion_arguments.ltx_condition_strength = parsed.ltx_condition_strength
            extras = []
            for extra in parsed.ltx_extra_conditions or []:
                frames = self._load_video_media(
                    extra.images[0], extra, processors['start'], owned_images,
                    max_frames, output_fps)
                payload = frames[0] if len(frames) == 1 else frames
                extras.append((
                    payload,
                    int(extra.ltx_condition_index),
                    extra.ltx_condition_strength))
            if extras:
                diffusion_arguments.ltx_extra_conditions = extras

    def _load_minimax_references(self, parsed, processor, owned_images: list) -> list:
        """
        MiniMax-H3 ``reference=`` media, preprocessed when a processor or resize is set.

        Audio stays a path. An image or a video is decoded, trimmed by the frame
        range, resized by the image seed, and run through
        ``--reference-image-processors``. A resize or a processor keeps that
        pixel size. The pipeline otherwise scales an image to a 2048 short edge
        and a video onto the 768 canvas.
        """
        import dgenerate.pipelinewrapper.minimaxh3 as _minimax

        if isinstance(processor, list):
            processors = processor
        else:
            processors = (
                [processor] * len(parsed.reference_images)
                if processor is not None else
                [None] * len(parsed.reference_images))
        frame_range = any(value is not None for value in (
            parsed.frame_start, parsed.frame_end,
            self._c_config.frame_start, self._c_config.frame_end))
        sized = bool(parsed.resize_resolution)
        loaded = []
        for index, path in enumerate(parsed.reference_images):
            chain = processors[index] if index < len(processors) else None
            if _minimax.reference_kind(path) == 'audio':
                if chain is not None:
                    _messages.warning(
                        '--reference-image-processors does not run on an audio reference. '
                        f'Leaving "{path}" unchanged.')
                loaded.append(path)
                continue
            if chain is None and not sized and not frame_range:
                loaded.append(path)
                continue
            fps_out = []
            frames = self._load_video_media(
                path, parsed, chain, owned_images,
                None, _minimax.FPS, fps_out=fps_out, resample_fps=True)
            kind = 'video' if len(frames) > 1 or _minimax.reference_kind(path) == 'video' else 'image'
            loaded.append({
                'kind': kind,
                'path': path,
                'frames': frames,
                'fps': fps_out[0] if fps_out else None,
                'honor_size': chain is not None or sized,
            })
        return loaded

    def _load_minimax_control_clip(self, path, parsed, processor, owned_images: list):
        """One control, inpaint, or mask clip at 24 fps, without the LTX frame cap."""
        import dgenerate.pipelinewrapper.minimaxh3 as _minimax

        fps_out = []
        frames = self._load_video_media(
            path, parsed, processor, owned_images,
            None, _minimax.FPS, fps_out=fps_out, resample_fps=False)
        source_fps = fps_out[0] if fps_out else None
        if source_fps is None or len(frames) <= 1 or abs(source_fps - _minimax.FPS) <= 0.5:
            return frames
        count = max(1, int(round(len(frames) * _minimax.FPS / source_fps)))
        if count == len(frames):
            return frames
        if count == 1:
            indices = [0]
        else:
            last = len(frames) - 1
            indices = [min(last, int(round(i * last / (count - 1)))) for i in range(count)]
        resampled = []
        seen = set()
        for index in indices:
            frame = frames[index]
            if index in seen:
                frame = frame.copy()
                owned_images.append(frame)
            else:
                seen.add(index)
            resampled.append(frame)
        _messages.log(
            f'Resampled "{path}" from {source_fps:g} fps to {_minimax.FPS:g} fps '
            f'({len(resampled)} frames).')
        return resampled

    def _load_video_media(self, path, parsed, processor, owned_images: list,
                          max_frames: int | None, output_fps: float | None,
                          fps_out: list | None = None,
                          resample_fps: bool = False) -> list[PIL.Image.Image]:
        resize, aspect, align = self._video_resize(parsed)
        frame_start = _types.default(parsed.frame_start, self._c_config.frame_start)
        frame_end = _types.default(parsed.frame_end, self._c_config.frame_end)
        frames, source_fps = _videopipelines.media.load_rgb_frames(
            path,
            local_files_only=self._c_config.offline_mode,
            resize_resolution=resize,
            aspect_correct=aspect,
            align=align,
            frame_start=frame_start or 0,
            frame_end=frame_end,
            max_frames=max_frames)
        try:
            for index, frame in enumerate(frames):
                frames[index] = self._apply_video_processor(processor, frame)
        except Exception:
            self._close_owned_images(frames)
            raise
        owned_images.extend(frames)
        if fps_out is not None:
            fps_out.append(source_fps)
        if source_fps is not None and len(frames) > 1:
            output_fps = float(output_fps or 24.0)
            _messages.log(
                f'Conditioning on {len(frames)} frames of "{path}" ({source_fps:g} fps).')
            if abs(source_fps - output_fps) > 0.5:
                if resample_fps:
                    _messages.log(
                        f'"{path}" plays at {source_fps:g} fps and will be '
                        f'resampled to {output_fps:g} fps.')
                else:
                    _messages.warning(
                        f'"{path}" plays at {source_fps:g} fps but the output is {output_fps:g} fps. '
                        f'Frames are used as-is, so motion speed will change. '
                        f'Set --video-fps '
                        f'{source_fps:g} to match.')
        return frames

    def _process_copied_frames(self, frames, processor, owned_images: list) -> list[PIL.Image.Image]:
        out = []
        for frame in frames:
            processed = self._apply_video_processor(processor, frame.copy())
            out.append(processed)
        owned_images.extend(out)
        return out

    @staticmethod
    def _apply_video_processor(processor, image: PIL.Image.Image) -> PIL.Image.Image:
        if processor is None:
            return image
        processed = processor.process(image)
        if processed is not image:
            image.close()
        if processed.mode != 'RGB':
            converted = processed.convert('RGB')
            processed.close()
            processed = converted
        return processed

    @staticmethod
    def _close_owned_images(images: list):
        for image in images:
            if image is not None:
                image.close()

    def _video_resize(self, parsed: _mediainput.ImageSeedParseResult | None):
        if parsed is None:
            return None, not self._c_config.no_aspect, 1
        if parsed.aspect_correct is None:
            aspect = not self._c_config.no_aspect
        else:
            aspect = bool(parsed.aspect_correct)
        align = parsed.resize_align if parsed.resize_align else 1
        return parsed.resize_resolution, aspect, align

    def _snapped_video_frame_count(self, length, fps) -> int | None:
        """
        Frame count the loaded video model will generate for ``length``.

        Wan, Hunyuan, Motif, and Kandinsky snap to ``4k+1``. LTX snaps to
        ``8k+1``. MiniMax-H3 snaps with :py:func:`frames_for_seconds`.
        """
        model_type = self._c_config.model_type
        if _pipelinewrapper.model_type_is_minimax_h3(model_type):
            import dgenerate.pipelinewrapper.minimaxh3 as _minimax
            seconds = _minimax.DEFAULT_SECONDS if length is None else length
            return _minimax.frames_for_seconds(seconds)
        if length is None or fps is None:
            return None
        if _pipelinewrapper.model_type_is_ltx_family(model_type):
            return _videopipelines.ltx.ltx_num_frames(length, fps)
        return _videopipelines.wan.wan_num_frames(length, fps, 4)

    def _conditioning_max_frames(self, diffusion_args, fps) -> int | None:
        return self._snapped_video_frame_count(
            getattr(diffusion_args, 'video_length', None), fps)

    def _scheduled_video_clip(self, diffusion_args) -> tuple[float, int] | None:
        """
        Frame rate and frame count known before the pipeline runs.

        A requested ``--video-lengths`` uses the same snap as the video call.
        Wan, Hunyuan, Motif, and Kandinsky snap with temporal stride 4, the
        published VAE stride. LTX snaps to ``8k+1``. Wan-Animate follows the
        pose clip, trimmed to ``4k+1``. A driving clip stands in for that pose
        when the pose is derived from it. Wan-Animate-2 follows the driving
        clip after resampling to the output frame rate. ``None`` when the
        pipeline chooses the length itself.
        """
        model_type = self._c_config.model_type
        fps = diffusion_args.video_fps
        if fps is None:
            import dgenerate.pipelinewrapper.featuredefaults as _featuredefaults
            fps = _featuredefaults.video_fps_default(model_type)
        if fps is None:
            return None
        fps = float(fps)
        if not fps:
            return None
        if _pipelinewrapper.model_type_is_wan_animate(model_type):
            pose = getattr(diffusion_args, 'wan_pose_video_frames', None)
            driving = getattr(diffusion_args, 'wan_driving_video_frames', None)
            source = pose or driving
            if not source:
                return None
            count = (len(source) - 1) // 4 * 4 + 1
            if count < 1:
                return None
            return fps, count
        if _pipelinewrapper.model_type_is_wan_animate_2(model_type):
            driving = getattr(diffusion_args, 'wan_driving_video_frames', None)
            if not driving:
                return None
            source_fps = getattr(diffusion_args, 'wan_driving_video_fps', None)
            count = _videopipelines.wan.animate2._animate2_resampled_count(
                len(driving), source_fps, fps)
            if count < 1:
                return None
            return fps, count
        length = diffusion_args.video_length
        if diffusion_args.video_frames:
            return None
        if length is None and not _pipelinewrapper.model_type_is_minimax_h3(model_type):
            return None
        frames = self._snapped_video_frame_count(length, fps)
        if frames is None:
            return None
        return fps, frames

    def _write_video_clip(self,
                          diffusion_args: _pipelinewrapper.GenerationArguments,
                          generation_result: _pipelinewrapper.GenerationResult,
                          image_seed_uri: str | None,
                          starting_animation_event: StartingAnimationEvent | None = None) -> RenderLoopEventStream:
        frames = list(generation_result.images or [])
        if not frames:
            raise RenderLoopConfigError('The video pipeline returned no frames.')

        fps = float(generation_result.fps or 24.0)
        frame_duration = 1000.0 / fps
        audio = generation_result.audio
        sample_rate = generation_result.audio_sample_rate
        if audio is not None and not sample_rate:
            _messages.warning(
                'Audio is dropped because the clip has no sample rate.')
            audio = None
        animation_format = self._c_config.animation_format
        filename_components = [
            'ANIM',
            *self._gen_filename_components_base(diffusion_args),
            'step', self._generation_step + 1]
        extra_opts = [(('--animation-format', animation_format))]
        if image_seed_uri is not None:
            extra_opts.append(('--image-seeds', image_seed_uri))

        if starting_animation_event is None:
            starting_animation_event = StartingAnimationEvent(
                origin=self,
                total_frames=len(frames),
                fps=fps,
                frame_duration=frame_duration)
            yield starting_animation_event
            if starting_animation_event.streams() and animation_format == 'frames':
                raise RenderLoopConfigError(
                    'StartingAnimationEvent.file needs an animation container. '
                    '--animation-format frames writes one image per frame.')

        # Same bracket as a frame-by-frame animation: the file is announced,
        # the clip is delivered, the animation finishes, then the file finishes.
        starting_file_event = None
        filename = None
        if not self.disable_writes and animation_format != 'frames':
            if animation_format != 'mp4' and audio is not None:
                _messages.warning(
                    f'Audio is dropped because --animation-format is {animation_format}. '
                    f'Use mp4 to keep the soundtrack.')
                audio = None
                sample_rate = None
            self._ensure_output_path()
            filename = self._reserve_video_filename(diffusion_args, animation_format)
            _messages.log(f'Beginning Writes To Animation: "{filename}"', underline=True)
            starting_file_event = StartingAnimationFileEvent(
                origin=self,
                path=filename,
                total_frames=len(frames),
                fps=fps,
                frame_duration=frame_duration)
            yield starting_file_event

        yield VideoGeneratedEvent(
            origin=self,
            frames=frames,
            fps=fps,
            audio=audio,
            audio_sample_rate=sample_rate,
            generation_step=self._generation_step,
            suggested_directory=self._c_config.output_path,
            suggested_filename=self._join_output_filename(
                filename_components, ext=animation_format, with_output_path=False),
            diffusion_args=diffusion_args,
            command_string=self._gen_dgenerate_command(diffusion_args, extra_opts=extra_opts),
            config_string=self._gen_dgenerate_config(diffusion_args, extra_opts=extra_opts))

        if starting_animation_event.streams() and animation_format == 'frames':
            raise RenderLoopConfigError(
                'StartingAnimationEvent.file needs an animation container. '
                '--animation-format frames writes one image per frame.')

        config_filename = None
        if not self.disable_writes:
            if animation_format == 'frames':
                if audio is not None:
                    _messages.warning(
                        'Audio is dropped because --animation-format is frames. '
                        'Use mp4 to keep the soundtrack.')
                self._ensure_output_path()
                self._write_video_frame_files(diffusion_args, frames)
            else:
                if self._c_config.output_configs:
                    config_filename = self._write_animation_config_file(
                        filename=os.path.splitext(filename)[0] + '.dgen',
                        image_seed_uri=image_seed_uri,
                        batch_index=0,
                        diffusion_args=diffusion_args,
                        generation_result=generation_result)
                self._write_video_container(
                    filename,
                    frames,
                    fps,
                    animation_format,
                    audio,
                    sample_rate)
                self._written_animations.write(pathlib.Path(filename).absolute().as_posix() + '\n')
                _messages.log(f'Wrote Animation File: "{filename}"', underline=True)

        self._write_animation_event_streams(
            starting_animation_event, frames, fps, animation_format, audio, sample_rate)

        yield AnimationFinishedEvent(
            origin=self,
            starting_event=starting_animation_event)

        if starting_file_event is not None:
            yield AnimationFileFinishedEvent(
                origin=self,
                path=filename,
                config_filename=config_filename,
                starting_event=starting_file_event)

    def _reserve_video_filename(self, diffusion_args, animation_format: str) -> str:
        filename = self._gen_animation_filename(
            diffusion_args,
            self._generation_step,
            ext=animation_format)
        if self._c_config.output_overwrite:
            return filename
        return _filelock.touch_avoid_duplicate(
            self._c_config.output_path,
            path_maker=_filelock.suffix_path_maker(filename, suffix='_duplicate_'))

    def _write_animation_event_streams(self,
                                      starting_animation_event: StartingAnimationEvent,
                                      frames: list[PIL.Image.Image],
                                      fps: float,
                                      animation_format: str,
                                      audio,
                                      sample_rate):
        streams = starting_animation_event.streams()
        if not streams:
            return
        if animation_format == 'frames':
            raise RenderLoopConfigError(
                'StartingAnimationEvent.file needs an animation container. '
                '--animation-format frames writes one image per frame.')
        if len(streams) != 1:
            raise RenderLoopConfigError(
                'This clip is one animation. StartingAnimationEvent.file needs one stream.')
        _mediaoutput.write_animation(
            streams[0],
            frames,
            fps,
            animation_format=animation_format,
            audio=audio,
            audio_sample_rate=sample_rate)

    def _write_video_container(self,
                               filename: str,
                               frames: list[PIL.Image.Image],
                               fps: float,
                               animation_format: str,
                               audio,
                               sample_rate):
        if animation_format == 'mp4':
            writer = _mediaoutput.VideoWriter(
                filename,
                fps,
                audio=audio,
                audio_sample_rate=sample_rate)
        else:
            writer = _mediaoutput.create_animation_writer(animation_format, filename, fps)

        try:
            for frame in frames:
                writer.write(frame if frame.mode == 'RGB' else frame.convert('RGB'))
        except Exception:
            abort = getattr(writer, '_abort', None)
            if callable(abort):
                abort()
            raise
        else:
            writer.end()

    def _write_video_frame_files(self,
                                 diffusion_args: _pipelinewrapper.GenerationArguments,
                                 frames: list[PIL.Image.Image]):
        for index, frame in enumerate(frames):
            components = [*self._gen_filename_components_base(diffusion_args),
                          'frame', index + 1,
                          'step', self._generation_step + 1]
            filename = self._join_output_filename(components, ext=self._c_config.image_format)
            if not self._c_config.output_overwrite:
                filename = _filelock.touch_avoid_duplicate(
                    self._c_config.output_path,
                    path_maker=_filelock.suffix_path_maker(filename, suffix='_duplicate_'))
            rgb = frame if frame.mode == 'RGB' else frame.convert('RGB')
            rgb.save(filename)
            self._written_images.write(pathlib.Path(filename).absolute().as_posix() + '\n')
            _messages.log(f'Wrote Frame: "{filename}"')

    def _animation_source_audio(self, image_seed):
        """
        Arguments for :py:meth:`MultiAnimationWriter.set_source_audio_file`, or ``None``.

        The track is read from disk as frames are written. GIF, WebP, APNG,
        and individual frames have nowhere to put the track.
        """
        paths = []
        for group in (image_seed.images, image_seed.control_images):
            if not group:
                continue
            for image in group:
                name = getattr(image, 'filename', None)
                if name and name not in paths:
                    paths.append(name)
        has_audio = any(_mediaoutput.source_has_audio(path) for path in paths)
        if not has_audio:
            return None
        if self._c_config.animation_format != 'mp4':
            _messages.warning(
                f'Audio is dropped because --animation-format is {self._c_config.animation_format}. '
                'Use mp4 to keep the soundtrack.')
            return None
        frame_start = int(getattr(image_seed, 'source_frame_start', 0) or 0)
        for path in paths:
            if not _mediaoutput.source_has_audio(path):
                continue
            _messages.log(f'Keeping the audio track from "{path}".')
            return path, image_seed.fps, frame_start, image_seed.total_frames
        return None

    def _attach_animation_source_audio(self, anim_writer, image_seed):
        """
        Copy the source soundtrack onto an mp4 built from that clip's frames.
        """
        audio = RenderLoop._animation_source_audio(self, image_seed)
        if audio is not None:
            anim_writer.set_source_audio_file(*audio)
        return audio

    def _render_animation(self,
                          pipeline_wrapper: _pipelinewrapper.PipelineWrapper,
                          set_wrapper_args_per_image_seed:
                          typing.Callable[[_pipelinewrapper.GenerationArguments, _mediainput.ImageSeed], None],
                          arg_iterator:
                          collections.abc.Iterator[_pipelinewrapper.GenerationArguments],
                          image_seed_iterator:
                          typing.Callable[[], collections.abc.Iterator[_mediainput.ImageSeed]],
                          fps: float,
                          parsed_image_seed=None) \
            -> RenderLoopEventStream:

        first_diffusion_args = next(arg_iterator)

        base_filename = \
            self._gen_animation_filename(
                first_diffusion_args,
                self._generation_step + 1,
                ext=self._c_config.animation_format)

        next_args_terminates_anim = False

        not_writing_animation_file = \
            self.disable_writes or self._c_config.animation_format == 'frames'

        if not_writing_animation_file:
            # The interface can be used as a mock object
            anim_writer = _mediaoutput.AnimationWriter()
        else:
            anim_writer = _mediaoutput.MultiAnimationWriter(
                animation_format=self._c_config.animation_format,
                filename=base_filename,
                fps=fps, allow_overwrites=self._c_config.output_overwrite)

        stream_writer = None
        audio_args = None
        animation_streams = None

        def finish_stream():
            nonlocal stream_writer
            if stream_writer is None:
                return
            stream_writer.end()
            stream_writer = None

        try:
            with anim_writer:

                for diffusion_args in itertools.chain([first_diffusion_args], arg_iterator):
                    diffusion_args.batch_size = self._c_config.batch_size
                    diffusion_args.sdxl_refiner_edit = self._c_config.sdxl_refiner_edit

                    yield from self._pre_generation_step(
                        diffusion_args, image_seed=parsed_image_seed)

                    if next_args_terminates_anim:
                        next_args_terminates_anim = False

                        # this just starts a new file, the last file
                        # has already been ended, and an event generated
                        # for the finished animation file
                        anim_writer.end(
                            new_file=self._gen_animation_filename(
                                diffusion_args,
                                self._generation_step,
                                ext=self._c_config.animation_format))

                    for image_seed_frame in image_seed_iterator():
                        if image_seed_frame.frame_index == 0:
                            audio_args = self._animation_source_audio(image_seed_frame)
                            if audio_args is not None and not not_writing_animation_file:
                                anim_writer.set_source_audio_file(*audio_args)

                        frame_duration = image_seed_frame.frame_duration
                        fps = image_seed_frame.fps
                        total_frames = image_seed_frame.total_frames

                        if image_seed_frame.frame_index == 0:
                            starting_animation_event = StartingAnimationEvent(
                                origin=self,
                                total_frames=total_frames,
                                fps=fps,
                                frame_duration=frame_duration)
                            yield starting_animation_event
                            animation_streams = starting_animation_event.streams()
                            if animation_streams and self._c_config.animation_format == 'frames':
                                raise RenderLoopConfigError(
                                    'StartingAnimationEvent.file needs an animation container. '
                                    '--animation-format frames writes one image per frame.')

                        with image_seed_frame:

                            yield from self._animation_frame_pre_generation(image_seed_frame)

                            set_wrapper_args_per_image_seed(diffusion_args, image_seed_frame)

                            with pipeline_wrapper(diffusion_args) as generation_result:
                                self._run_postprocess(generation_result)
                                self._ensure_output_path()

                                written = None
                                if generation_result.has_images:
                                    if generation_result.image_count > 1 and self._c_config.batch_grid_size is not None:
                                        written = generation_result.image_grid(self._c_config.batch_grid_size)
                                    else:
                                        written = generation_result.images
                                    anim_writer.write(written)
                                    if animation_streams:
                                        if stream_writer is None:
                                            stream_writer = _mediaoutput.MultiAnimationWriter(
                                                animation_format=self._c_config.animation_format,
                                                filename='stream',
                                                fps=fps,
                                                allow_overwrites=True,
                                                files=animation_streams)
                                            if audio_args is not None:
                                                stream_writer.set_source_audio_file(*audio_args)
                                        try:
                                            stream_writer.write(written)
                                        except ValueError as error:
                                            raise RenderLoopConfigError(str(error)) from error
                                elif generation_result.has_latents:
                                    # Container formats need decoded images. Per-frame
                                    # latent files are written below when the format is frames.
                                    if (self._c_config.animation_format != 'frames'
                                            or not self._c_config.is_output_latents()):
                                        raise RenderLoopConfigError(
                                            'Animated file output with latent output is not supported. '
                                            'Latent output can only be used for individual frame output, '
                                            'i.e. --animation-format "frames".'
                                        )

                                if image_seed_frame.frame_index == 0:
                                    # Perform on first frame write

                                    if not not_writing_animation_file:

                                        animation_filenames_message = \
                                            '\n'.join(f'Beginning Writes To Animation: "{f}"'
                                                      for f in anim_writer.filenames)

                                        if self._c_config.output_configs:

                                            _messages.log(animation_filenames_message)
                                            config_filenames = []
                                            for idx, filename in enumerate(anim_writer.filenames):
                                                config_filenames.append(
                                                    self._write_animation_config_file(
                                                        filename=os.path.splitext(filename)[0] + '.dgen',
                                                        image_seed_uri=image_seed_frame.uri,
                                                        batch_index=idx,
                                                        diffusion_args=diffusion_args,
                                                        generation_result=generation_result))
                                        else:
                                            _messages.log(animation_filenames_message, underline=True)

                                        starting_animation_file_events = []
                                        for f in anim_writer.filenames:
                                            starting_animation_file_event = \
                                                StartingAnimationFileEvent(
                                                    origin=self,
                                                    path=f,
                                                    total_frames=total_frames,
                                                    fps=fps,
                                                    frame_duration=frame_duration)
                                            starting_animation_file_events.append(
                                                starting_animation_file_event)
                                            yield starting_animation_file_event

                                yield from self._write_animation_frame(
                                    diffusion_args,
                                    image_seed_frame,
                                    generation_result)

                        next_args_terminates_anim = image_seed_frame.frame_index == (image_seed_frame.total_frames - 1)

                    finish_stream()
                    yield AnimationFinishedEvent(
                        origin=self,
                        starting_event=starting_animation_event)

                    written_filenames = anim_writer.filenames.copy() if not not_writing_animation_file else []
                    anim_writer.end()
                    for idx, file in enumerate(written_filenames):
                        self._written_animations.write(pathlib.Path(file).absolute().as_posix() + '\n')
                        _messages.log(f'Wrote Animation File: "{file}"', underline=True)
                        yield AnimationFileFinishedEvent(
                            origin=self,
                            path=file,
                            config_filename=config_filenames[idx] if self._c_config.output_configs else None,
                            starting_event=starting_animation_file_events[idx])
        finally:
            finish_stream()

    def _write_animation_config_file(self,
                                     filename: str,
                                     image_seed_uri: str,
                                     batch_index: int,
                                     diffusion_args: _pipelinewrapper.GenerationArguments,
                                     generation_result: _pipelinewrapper.GenerationResult):
        self._ensure_output_path()

        extra_opts = []

        if self._c_config.frame_start is not None and \
                self._c_config.frame_start != 0:
            extra_opts.append(('--frame-start',
                               self._c_config.frame_start))

        if self._c_config.frame_end is not None:
            extra_opts.append(('--frame-end',
                               self._c_config.frame_end))

        if self._c_config.animation_format is not None:
            extra_opts.append(('--animation-format',
                               self._c_config.animation_format))

        if image_seed_uri is not None:
            extra_opts.append(('--image-seeds', image_seed_uri))

        extra_comments = []

        self._setup_batch_size_config_opts(file_title="Animation",
                                           extra_opts_out=extra_opts,
                                           extra_comments_out=extra_comments,
                                           batch_index=batch_index,
                                           generation_result=generation_result)

        config_text = \
            self._gen_dgenerate_config(
                diffusion_args,
                extra_opts=extra_opts,
                extra_comments=extra_comments)

        if not self._c_config.output_overwrite:
            filename = \
                _filelock.touch_avoid_duplicate(
                    self._c_config.output_path,
                    path_maker=_filelock.suffix_path_maker(filename,
                                                           '_duplicate_'))

        with open(filename, "w", encoding='utf-8') as config_file:
            config_file.write(config_text)

        _messages.log(f'Wrote Animation Config File: "{filename}"',
                      underline=batch_index == generation_result.image_count - 1)

        return filename


__all__ = _types.module_all()
