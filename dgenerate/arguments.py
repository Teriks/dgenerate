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

import argparse
import collections.abc
import importlib.util
import os
import re
import sys
import typing
from argparse import Action

import torch

import dgenerate.imageprocessors as _imageprocessors
import dgenerate.latentsprocessors as _latentsprocessors
import dgenerate.mediaoutput as _mediaoutput
import dgenerate.memoize as _memoize
import dgenerate.memory as _memory
import dgenerate.messages as _messages
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.prompt as _prompt
import dgenerate.promptupscalers as _promptupscalers
import dgenerate.promptweighters as _promptweighters
import dgenerate.renderloopconfig as _renderloopconfig
import dgenerate.resources as _resources
import dgenerate.textprocessing as _textprocessing
import dgenerate.torchutil as _torchutil
import dgenerate.types as _types

__doc__ = """
Argument parsing for the dgenerate command line tool.
"""

_SUPPORTED_MODEL_TYPES_PRETTY = \
    _textprocessing.oxford_comma(_pipelinewrapper.supported_model_type_strings(), 'or')

_SUPPORTED_ANIMATION_OUTPUT_FORMATS_PRETTY = \
    _textprocessing.oxford_comma(_mediaoutput.get_supported_animation_writer_formats(), 'or')

_SUPPORTED_ALL_OUTPUT_FORMATS_PRETTY = \
    _textprocessing.oxford_comma(
        _mediaoutput.get_supported_static_image_formats() + _mediaoutput.get_supported_tensor_formats(), 'or')

_SUPPORTED_DATA_TYPES_PRETTY = \
    _textprocessing.oxford_comma(_pipelinewrapper.supported_data_type_strings(), 'or')


class DgenerateHelpException(Exception):
    """
    Raised by :py:func:`.parse_args` and :py:func:`.parse_known_args`
    when ``--help`` is encountered and ``help_raises=True``
    """
    pass


def _model_type(val):
    val = val.lower()
    if val == 'ltx':
        raise argparse.ArgumentTypeError(
            'Model type "ltx" was split into "ltx2" (LTX-2 / LTX-2.5) '
            'and "ltx-video" (LTX-Video 0.9.x), use one of those.')
    if val not in _pipelinewrapper.supported_model_type_strings():
        raise argparse.ArgumentTypeError(
            f'Must be one of: {_SUPPORTED_MODEL_TYPES_PRETTY}. Unknown value: {val}')
    return _pipelinewrapper.get_model_type_enum(val)


def _type_dtype(dtype):
    dtype = dtype.lower()
    supported_dtypes = _pipelinewrapper.supported_data_type_strings()
    if dtype not in supported_dtypes:
        raise argparse.ArgumentTypeError(f'Must be {_textprocessing.oxford_comma(supported_dtypes, "or")}')
    else:
        return _pipelinewrapper.get_data_type_enum(dtype)


def _type_main_prompts(prompt):
    try:
        prompt = _prompt.Prompt.parse(prompt)
        prompt.set_embedded_args_on(
            _pipelinewrapper.GenerationArguments,
            forbidden_checker=_pipelinewrapper.GenerationArguments.prompt_embedded_arg_checker,
            validate_only=True)
        return prompt
    except (ValueError, _prompt.PromptEmbeddedArgumentError) as e:
        raise argparse.ArgumentTypeError(
            f'Prompt parse error: {str(e).strip()}')


def _type_secondary_prompts(prompt):
    try:
        return _prompt.Prompt.parse(prompt, parse_embedded_args=False)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f'Prompt parse error: {str(e).strip()}')


def _type_prompt_weighter(uri):
    uri = str(uri)
    if not _promptweighters.prompt_weighter_exists(uri):
        raise argparse.ArgumentTypeError(
            f'Unknown prompt weighter implementation: {_promptweighters.prompt_weighter_name_from_uri(uri)}, '
            f'must be one of: {_textprocessing.oxford_comma(_promptweighters.prompt_weighter_names(), "or")}')
    return uri


def _type_prompt_upscaler(uri):
    uri = str(uri)
    if not _promptupscalers.prompt_upscaler_exists(uri):
        raise argparse.ArgumentTypeError(
            f'Unknown prompt upscaler implementation: {_promptupscalers.prompt_upscaler_name_from_uri(uri)}, '
            f'must be one of: {_textprocessing.oxford_comma(_promptupscalers.prompt_upscaler_names(), "or")}')
    return uri


def _type_latents_processor(uri):
    uri = str(uri)
    if uri != _pipelinewrapper.constants.LATENTS_PROCESSOR_SEP and not _latentsprocessors.latents_processor_exists(uri):
        raise argparse.ArgumentTypeError(
            f'Unknown latents processor implementation: {_latentsprocessors.latents_processor_name_from_uri(uri)}, '
            f'must be one of: {_textprocessing.oxford_comma(_latentsprocessors.latents_processor_names(), "or")}')
    return uri


def _type_image_processor(uri):
    uri = str(uri)
    if uri != _renderloopconfig.IMAGE_PROCESSOR_SEP and not _imageprocessors.image_processor_exists(uri):
        raise argparse.ArgumentTypeError(
            f'Unknown image processor implementation: {_imageprocessors.image_processor_name_from_uri(uri)}, '
            f'must be one of: {_textprocessing.oxford_comma(_imageprocessors.image_processor_names(), "or")}')
    return uri


def _type_qwen_layered_resolution(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer.')
    if val not in (640, 1024):
        raise argparse.ArgumentTypeError('Must be 640 or 1024.')
    return val


def _type_positive_int(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')
    return val


def _max_sequence_length(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')

    if val > 1024:
        raise argparse.ArgumentTypeError('Must be less than or equal to 1024')

    return val


def _type_clip_skip(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_adapter_factor(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a float')

    if val < 0.0 or val > 1.0:
        raise argparse.ArgumentTypeError(
            'Must be greater than or equal to 0.0 and less than or equal to 1.0')
    return val


def _type_inference_steps(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val <= 0:
        raise argparse.ArgumentTypeError('Must be greater than 0')
    return val


def _type_video_length(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number of seconds')

    if val <= 0:
        raise argparse.ArgumentTypeError('Must be greater than 0')
    return val


def _type_video_fps(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val <= 0:
        raise argparse.ArgumentTypeError('Must be greater than 0')
    return val


def _type_video_timesteps(val):
    val = str(val).strip()
    if val.startswith('expr:'):
        expression = val.removeprefix('expr:').strip()
        if not expression:
            raise argparse.ArgumentTypeError('Video timestep expression cannot be empty')
        return expression
    parts = [part.strip() for part in str(val).split(',') if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError('Video timesteps cannot be empty')
    try:
        steps = [int(part) for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError('Video timesteps must be integers')
    if any(step < 0 for step in steps):
        raise argparse.ArgumentTypeError('Video timesteps must be greater than or equal to 0')
    return steps


def _type_wan_conditioning_scale(val):
    parts = [part.strip() for part in str(val).split(',') if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError('Wan conditioning scales cannot be empty')
    try:
        values = [float(part) for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError('Wan conditioning scales must be floating point numbers')
    if any(value < 0 for value in values):
        raise argparse.ArgumentTypeError(
            'Wan conditioning scales must be greater than or equal to 0')
    if len(values) == 1:
        return values[0]
    return values


def _type_segment_frames(val):
    try:
        frames = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if frames < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')
    return frames


def _type_pag_applied_layers(val):
    parts = [part.strip() for part in str(val).split(',') if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError('PAG applied layers cannot be empty')
    return parts


def _type_stg_blocks(val):
    parts = [part.strip() for part in str(val).split(',') if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError('STG blocks cannot be empty')
    try:
        blocks = [int(part) for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError('STG blocks must be integers')
    if any(block < 0 for block in blocks):
        raise argparse.ArgumentTypeError('STG blocks must be greater than or equal to 0')
    return blocks


def _type_ltx_diffusion_decode_tile(val):
    raw = str(val).strip().lower().replace(' ', '')
    parts = raw.split('x')
    if len(parts) not in (1, 2, 3) or not raw:
        raise argparse.ArgumentTypeError(
            'Use frames, WIDTHxFRAMES, or WIDTHxHEIGHTxFRAMES, for example 384x384x24')
    try:
        sizes = [int(part, 0) for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(
            'Use frames, WIDTHxFRAMES, or WIDTHxHEIGHTxFRAMES, for example 384x384x24')
    if any(size < 1 for size in sizes):
        raise argparse.ArgumentTypeError('Tile sizes must be greater than 0')
    return raw


def _type_image_crf(val):
    try:
        crf = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if crf < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return crf


def _type_guidance_scale(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_size(size):
    if size is None:
        return None
    try:
        return _textprocessing.parse_image_size(size)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e).strip())


def _type_output_size(size):
    x, y = _type_size(size)

    if x % 8 != 0:
        raise argparse.ArgumentTypeError('Output X dimension must be divisible by 8')

    if y % 8 != 0:
        raise argparse.ArgumentTypeError('Output Y dimension must be divisible by 8')

    return x, y


def _type_image_coordinate(coord):
    if coord is None:
        return 0, 0

    parts = coord.split(',')
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            'Coordinates must be two integer values separated by a comma, for example "0,0"')

    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError('Coordinates must be integer values')


def _type_sdxl_high_noise_fractions(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_device(device):
    if not _torchutil.is_valid_device_string(device):
        raise argparse.ArgumentTypeError(_torchutil.invalid_device_message(device))

    return device


def _type_seeds(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    return val


def _type_gen_seeds(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    return _renderloopconfig.gen_seeds(val)


def _type_animation_format(val):
    val = val.lower()
    if val not in _mediaoutput.get_supported_animation_writer_formats() + ['frames']:
        raise argparse.ArgumentTypeError(
            f'Must be {_SUPPORTED_ANIMATION_OUTPUT_FORMATS_PRETTY}. Unknown value: {val}')
    return val


def _type_image_format(val):
    val = val.lower()
    supported_image_formats = _mediaoutput.get_supported_static_image_formats()
    supported_tensor_formats = _mediaoutput.get_supported_tensor_formats()
    all_supported_formats = supported_image_formats + supported_tensor_formats

    if val not in all_supported_formats:
        raise argparse.ArgumentTypeError(
            f'Must be one of {_textprocessing.oxford_comma(all_supported_formats, "or")}')
    return val


def _type_frame_start(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_frame_end(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_image_seed_strengths(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val < 0 or val > 1:
        raise argparse.ArgumentTypeError(
            'Must be greater than or equal to zero, and less than or equal to one')
    return val


def _type_tea_cache_rel_l1_thresh(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val < 0 or val > 1:
        raise argparse.ArgumentTypeError(
            'Must be greater than or equal to zero, and less than or equal to one')
    return val


def _type_unit_float(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val < 0 or val > 1:
        raise argparse.ArgumentTypeError(
            'Must be greater than or equal to zero, and less than or equal to one')
    return val


def _type_spectrum_order(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')
    return val


def _type_non_negative_integer(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_spectrum_window(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')
    return val


def _type_upscaler_noise_levels(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')

    return val


def _type_image_guidance_scale(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')
    return val


def _type_batch_size(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')
    return val


def _type_expression(arg):
    try:
        _memory.memory_constraint_syntax_check(arg)
    except _memory.MemoryConstraintSyntaxError as e:
        raise argparse.ArgumentTypeError(f'Syntax error: {str(e).strip()}')


def _type_text_encoder(val):
    if val == '+':
        return None
    return val


def _type_adetailer_index_filter_value(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError(
            'Must be an integer value'
        )

    if val < 0:
        raise argparse.ArgumentTypeError(
            'Must be greater than or equal to zero'
        )
    return val


def _type_adetailer_class_filter_value(val):
    """
    Parse a class filter value which can be either an integer (class ID) or a string (class name).
    """
    try:
        # Try to convert to integer if it's a digit
        if val.isdigit():
            return int(val)
    except (ValueError, AttributeError):
        pass
    # Return as is if it's a string
    return val


def _type_adetailer_mask_shape(val):
    val = val.lower()

    try:
        parsed_shape = _textprocessing.parse_basic_mask_shape(val)
    except ValueError:
        parsed_shape = None

    if parsed_shape is None or parsed_shape not in {
        _textprocessing.BasicMaskShape.RECTANGLE,
        _textprocessing.BasicMaskShape.ELLIPSE
    }:
        raise argparse.ArgumentTypeError(
            'Must be one of: "r", "rect", "rectangle", or "c", "circle", "ellipse"'
        )

    return val


def _type_adetailer_mask_padding(val):
    try:
        val = _textprocessing.parse_dimensions(val)

        if len(val) not in {1, 2, 4}:
            raise ValueError()

    except ValueError:
        raise argparse.ArgumentTypeError(
            'Must be an integer value, WIDTHxHEIGHT, or LEFTxTOPxRIGHTxBOTTOM')

    if len(val) == 1:
        return val[0]

    return val


def _type_adetailer_mask_blur(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_adetailer_size(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val <= 1:
        raise argparse.ArgumentTypeError('Must be greater than 1')
    return val


def _type_adetailer_mask_dilation(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_flux2_text_encoder_out_layers(val):
    parts = [part.strip() for part in val.split(',') if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(
            'Must be a comma-separated list of layer indexes, like 10,20,30.')
    layers = []
    for part in parts:
        try:
            layer = int(part)
        except ValueError:
            raise argparse.ArgumentTypeError(
                'Must be a comma-separated list of layer indexes, like 10,20,30.')
        if layer < 0:
            raise argparse.ArgumentTypeError('Layer indexes must be greater than or equal to 0.')
        layers.append(layer)
    return tuple(layers)


def _type_non_negative_float(val):
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number.')
    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0.')
    return val


def _type_inpaint_crop_padding(val):
    try:
        val = _textprocessing.parse_dimensions(val)

        if len(val) not in {1, 2, 4}:
            raise ValueError()

    except ValueError:
        raise argparse.ArgumentTypeError(
            'Must be an integer value, WIDTHxHEIGHT, or LEFTxTOPxRIGHTxBOTTOM')

    if len(val) == 1:
        return val[0]

    return val


def _type_inpaint_crop_feather(val):
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')

    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_ras_sample_ratio(val: str) -> float:
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')
    if not 0 < val <= 1:
        raise argparse.ArgumentTypeError('Must be greater than 0.0 and at most 1.0')
    return val


def _type_ras_high_ratio(val: str) -> float:
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')
    if not 0 <= val <= 1:
        raise argparse.ArgumentTypeError('Must be between 0.0 and 1.0')
    return val


def _type_ras_starvation_scale(val: str) -> float:
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')
    if not 0 <= val <= 1:
        raise argparse.ArgumentTypeError('Must be between 0.0 and 1.0')
    return val


def _type_ras_error_reset_steps(val: str) -> list[int]:
    try:
        if ',' in val:
            steps = [int(x.strip()) for x in val.split(',')]
        else:
            steps = [int(val.strip())]
        if not all(x >= 0 for x in steps):
            raise argparse.ArgumentTypeError(
                'All RAS step numbers must be positive'
            )
    except ValueError:
        raise argparse.ArgumentTypeError(
            'RAS steps must be a comma-separated list of '
            'positive integers, or a single integer'
        )
    return steps


def _type_ras_metric(val: str) -> str:
    val = val.lower()
    if val not in {'std', 'l2norm'}:
        raise argparse.ArgumentTypeError('Must be one of: std or l2norm')
    return val


def _type_ras_start_steps(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')
    return val


def _type_ras_end_steps(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 1:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 1')
    return val


def _type_ras_skip_num_step(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    return val


def _type_ras_skip_num_step_length(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_deep_cache_interval(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val <= 0:
        raise argparse.ArgumentTypeError('Must be greater than 0')
    return val


def _type_deep_cache_branch_id(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_sada_max_downsamples(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_sada_sxs(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_sada_sys(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_sada_acc_ranges(val: str) -> list[int]:
    try:
        ranges = [int(x.strip()) for x in val.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(
            'SADA acceleration ranges must be a comma-separated start,end pair '
            'of integers >= 3'
        )
    if len(ranges) != 2:
        raise argparse.ArgumentTypeError(
            'SADA acceleration ranges must be a start,end pair, for example "10,47"'
        )
    start, end = ranges
    if start > end:
        raise argparse.ArgumentTypeError(
            f'SADA acceleration range start value ({start}) must be less than or equal to end value ({end})'
        )
    if not all(x >= 3 for x in ranges):
        raise argparse.ArgumentTypeError(
            'All SADA acceleration range values must be at least 3'
        )
    return ranges


def _type_sada_lagrange_terms(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_sada_lagrange_ints(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val <= 0:
        raise argparse.ArgumentTypeError('Must be greater than 0')
    return val


def _type_sada_lagrange_steps(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val <= 0:
        raise argparse.ArgumentTypeError('Must be greater than 0')
    return val


def _type_sada_max_fixes(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val < 0:
        raise argparse.ArgumentTypeError('Must be greater than or equal to 0')
    return val


def _type_sada_max_intervals(val: str) -> int:
    try:
        val = int(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be an integer')
    if val <= 0:
        raise argparse.ArgumentTypeError('Must be greater than 0')
    return val


def _type_sigmas(val: str) -> list[float] | str:
    try:
        if val.startswith('expr:'):
            sigmas = val.removeprefix('expr:').strip()
            if not sigmas:
                raise argparse.ArgumentTypeError(
                    'Sigmas expression "expr:" must include an expression body'
                )
        elif ',' in val:
            sigmas = [float(x.strip()) for x in val.split(',')]
        else:
            sigmas = [float(val.strip())]
    except ValueError:
        raise argparse.ArgumentTypeError(
            'Sigmas must be a comma-separated list of '
            'floating point numbers, a single float, or an expression '
            'involving "sigmas" denoted by "expr: ... "'
        )
    return sigmas


def _type_freeu_params(val: str) -> tuple[float, float, float, float]:
    try:
        steps = [float(x.strip()) for x in val.split(',')]
        if len(steps) != 4:
            raise argparse.ArgumentTypeError(
                f'Not enough FreeU parameters supplied, requires 4 floats in CSV format, got: {val}'
            )
    except ValueError:
        raise argparse.ArgumentTypeError(
            'FreeU parameters must be a comma-separated list of four floats'
        )
    # noinspection PyTypeChecker
    return tuple(steps)


def _type_torch_compile_module(val: str):
    if val not in _pipelinewrapper.TORCH_COMPILE_MAP_NAMES:
        raise argparse.ArgumentTypeError(
            f'Torch compile modules must be one of: '
            f'{_textprocessing.oxford_comma(_pipelinewrapper.TORCH_COMPILE_MAP_NAMES, "or")}, '
            f'received invalid value: {val}'
        )
    return val


def _type_quantizer_map(val: str):
    vals = [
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

    if val not in vals:
        raise argparse.ArgumentTypeError(
            f'Quantizer map values must be one of: '
            f'{_textprocessing.oxford_comma(vals, "or")}, received invalid value: {val}'
        )

    return val


def _type_latents(val: str) -> torch.Tensor:
    """
    Load and validate a tensor file for the --latents argument.
    
    :param val: The tensor file path
    :return: The loaded tensor
    :raises ArgumentTypeError: If the file doesn't exist, isn't a valid tensor format, or can't be loaded
    """
    import os
    import dgenerate.mediainput as _mediainput

    # Check if file exists
    if not os.path.exists(val):
        raise argparse.ArgumentTypeError(f'Tensor file not found: {val}')

    # Check if it's a valid tensor file format
    if not _mediainput.is_tensor_file(val):
        supported_formats = _mediainput.get_supported_tensor_formats()
        raise argparse.ArgumentTypeError(
            f'File "{val}" is not a supported tensor format. '
            f'Supported formats: {", ".join(supported_formats)}'
        )

    # Load the tensor
    try:
        tensor = _mediainput.load_tensor_file(val, val)
        return tensor
    except Exception as e:
        raise argparse.ArgumentTypeError(
            f'Failed to load tensor from "{val}": {str(e)}'
        )


def _type_denoising_fraction(val: str) -> float:
    """
    Validate a denoising fraction value (0.0 to 1.0).
    
    :param val: The denoising fraction as a string
    :return: The validated float value
    :raises ArgumentTypeError: If the value is not a valid float between 0.0 and 1.0
    """
    try:
        val = float(val)
    except ValueError:
        raise argparse.ArgumentTypeError('Must be a floating point number')

    if val < 0.0 or val > 1.0:
        raise argparse.ArgumentTypeError(
            'Must be between 0.0 and 1.0 (inclusive)')

    return val


class _SetAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, set(values))


class _TorchCompileAction(argparse.Action):
    """``--torch-compile`` with no modules uses the default set."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, 'torch_compile', list(values) if values else True)


_ARG_PARSER_CACHE = dict()


@_memoize.memoize(cache=_ARG_PARSER_CACHE)
def _create_parser(add_model=True, add_help=True, prints_usage=True):
    parser = argparse.ArgumentParser(
        prog='dgenerate',
        exit_on_error=False,
        allow_abbrev=False,
        add_help=add_help,
        formatter_class=_textprocessing.ArgparseParagraphFormatter,
        description="""Batch image generation and manipulation tool supporting Stable Diffusion
        and related techniques / algorithms, with support for video and animated image processing."""
    )

    def _exit(status=0, message=None):
        if status == 0:
            # help
            raise DgenerateHelpException('dgenerate --help used.')
        raise argparse.ArgumentError(None, message)

    def _usage(file):
        if prints_usage:
            _messages.log(parser.format_usage().rstrip())

    parser.exit = _exit
    parser.print_usage = _usage

    actions: list[Action] = []

    if add_model:
        actions.append(
            parser.add_argument(
                'model_path', action='store',
                help="""Hugging Face model repository slug, Hugging Face blob link to a model file,
                path to folder on disk, or path to a .pt, .pth, .bin, .ckpt, or .safetensors file."""
            )
        )

    actions.append(
        parser.add_argument(
            '-v', '--verbose', action='store_true', default=False,
            help="""Output information useful for debugging, such as pipeline
                    call and model load parameters."""
        )
    )

    actions.append(
        parser.add_argument(
            '--version', action='version', version=f"dgenerate v{_resources.version()}",
            help="Show dgenerate's version and exit"
        )
    )

    popen_group = parser.add_mutually_exclusive_group()

    actions.append(
        popen_group.add_argument(
            '--file', dest=None, action='store_true', default=False,
            help="""Convenience argument for reading a configuration script from a file instead
                    of using a pipe. This is a meta argument which can not be used within a
                    configuration script and is only valid from the command line or during a
                    popen invocation of dgenerate. This argument understands glob syntax, 
                    even on windows, and can accept multiple config file names, which will be
                    executed in sequence."""
        )
    )

    actions.append(
        popen_group.add_argument(
            '--shell', dest=None, action='store_true', default=False,
            help="""When reading configuration from STDIN (a pipe), read forever, even when
                    configuration errors occur. This allows dgenerate to run in the background and
                    be controlled by another process sending commands. Launching
                    dgenerate with this option and not piping it input will attach it to the
                    terminal like a shell. Entering configuration into this shell requires
                    two newlines to submit a command due to parsing lookahead. IE: two presses
                    of the enter key. This is a meta argument which can not be used within a
                    configuration script and is only valid from the command line or during a
                    popen invocation of dgenerate."""
        )
    )

    actions.append(
        popen_group.add_argument(
            '--no-stdin', dest=None, action='store_true', default=False,
            help="""Can be used to indicate to dgenerate that it will not receive any
                    piped in input. This is useful for running dgenerate via popen from Python
                    or another application using normal arguments, where it would otherwise
                    try to read from STDIN and block forever because it is not attached to
                    a terminal. This is a meta argument which can not be used within a
                    configuration script and is only valid from the command line or during
                    a popen invocation of dgenerate."""
        )
    )

    actions.append(
        popen_group.add_argument(
            '--console', action='store_true', default=False,
            help="""Launch a terminal-like Tkinter GUI that interacts with an instance
                    of dgenerate running in the background. This allows you to interactively write
                    dgenerate config scripts as if dgenerate were a shell / REPL. This is a meta argument
                    which can not be used within a configuration script and is only valid from the command
                    line or during a popen invocation of dgenerate."""
        )
    )

    actions.append(
        parser.add_argument(
            '--set', dest=None, default=False, metavar='VARIABLE=VALUE',
            help="""Set template variables that will be applied before config execution.
                    Mirrors the functionality of the \\set config directive. Must use the syntax
                    --set variable=value [variable2=value2 ...]. Can accept multiple variable=value 
                    pairs and can be used multiple times. All --set and --setp arguments are processed 
                    in the order they appear on the command line. This is a meta argument which can not 
                    be used within a configuration script and is only valid from the command line or 
                    during a popen invocation of dgenerate."""
        )
    )

    actions.append(
        parser.add_argument(
            '--setp', dest=None, default=False, metavar='VARIABLE=VALUE',
            help="""Set template variables to the result of evaluating python expressions
                    that will be applied before config execution. Mirrors the functionality of 
                    the \\setp config directive. Must use the syntax --setp variable=expression 
                    [variable2=expression2 ...]. Can accept multiple variable=expression pairs and 
                    can be used multiple times. All --set and --setp arguments are processed in the 
                    order they appear on the command line. This is a meta argument which can not be 
                    used within a configuration script and is only valid from the command line or 
                    during a popen invocation of dgenerate."""
        )
    )

    actions.append(
        parser.add_argument(
            '--plugin-modules', action='store', default=[], nargs="+", dest='plugin_module_paths', metavar="PATH",
            help="""Specify one or more plugin module folder paths (folder containing __init__.py) or
                    Python .py file paths, or Python module names to load as plugins. Plugin modules can
                    currently implement image processors, config directives, config template functions,
                    prompt weighters, prompt upscalers, latents processors, and sub-commands."""
        )
    )

    actions.append(
        parser.add_argument(
            '--sub-command', action='store', default=None, metavar="SUB_COMMAND",
            help="""Specify the name of a sub-command to invoke. dgenerate exposes some extra image processing
                    functionality through the use of sub-commands. Sub-commands essentially replace the entire set
                    of accepted arguments with those of a sub-command which implements additional functionality.
                    See --sub-command-help for a list of sub-commands and help."""
        )
    )

    actions.append(
        parser.add_argument(
            '--sub-command-help', action='store', nargs='*', default=None, metavar='SUB_COMMAND',
            help="""Use this option alone (or with --plugin-modules) and no model specification
                    in order to list available sub-command names. Calling a sub-command with
                    "--sub-command name --help" will produce argument help output for that sub-command.
                    When used with --plugin-modules, sub-commands implemented by the specified plugins
                    will also be listed."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ofm', '--offline-mode', action='store_true',
            help="""Prevent dgenerate from downloading resources that do not already exist on disk. 
                    Referencing a model on Hugging Face hub that has not been cached because it was not 
                    previously downloaded will result in a failure when using this option, as well as
                    attempting to download any new content into dgenerate's web cache. This will 
                    prevent dgenerate from downloading anything, it will only look for cached 
                    resources when processing URLs or Hugging Face slugs. It will not be able to download 
                    any default models that have been baked into the code as well. This option is fed to 
                    sub-commands when using the --sub-command argument, meaning that all sub-commands can 
                    parse this argument by default, though they may complain if it is not supported, 
                    such as with the "civitai-links" sub-command."""
        )
    )

    actions.append(
        parser.add_argument(
            '--templates-help', nargs='*', dest=None, default=None, metavar='VARIABLE_NAME',
            help="""Print a list of template variables available in the interpreter environment
                    used for dgenerate config scripts, particularly the variables set after a dgenerate
                    invocation occurs. When used as a command line option, their values are not presented,
                    just their names and types. Specifying names will print type information for
                    those variable names."""
        )
    )

    actions.append(
        parser.add_argument(
            '--directives-help', nargs='*', dest=None, default=None, metavar='DIRECTIVE_NAME',
            help="""Use this option alone (or with --plugin-modules) and no model specification
                    in order to list available config directive names. Providing names will print documentation
                    for the specified directive names. When used with --plugin-modules, directives implemented
                    by the specified plugins will also be listed."""
        )
    )

    actions.append(
        parser.add_argument(
            '--functions-help', nargs='*', dest=None, default=None, metavar='FUNCTION_NAME',
            help="""Use this option alone (or with --plugin-modules) and no model specification
                    in order to list available config template function names. Providing names will print
                    documentation for the specified function names. When used with --plugin-modules,
                    functions implemented by the specified plugins will also be listed."""
        )
    )

    actions.append(
        parser.add_argument(
            '-gc', '--global-config', action='store', default=None,
            metavar="FILE",
            help="""Provide a json, yaml, or toml file to configure dgenerate's global settings.
                    These settings include various default values for generation and garbage
                    collection settings for the in memory caches."""
        )
    )

    actions.append(
        parser.add_argument(
            '-mt', '--model-type', action='store', default='sd', type=_model_type,
            help=f"""Use when loading different model types.
                     Currently supported: {_SUPPORTED_MODEL_TYPES_PRETTY}. (default: sd)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rev', '--revision', action='store', default="main", metavar="BRANCH",
            help="""The model revision to use when loading from a Hugging Face repository,
                    (The Git branch / tag, default is "main")"""
        )
    )

    actions.append(
        parser.add_argument(
            '-var', '--variant', action='store', default=None,
            help="""If specified when loading from a Hugging Face repository or folder, load weights
                    from "variant" filename, e.g. "pytorch_model.<variant>.safetensors".
                    Defaults to automatic selection."""
        )
    )

    actions.append(
        parser.add_argument(
            '-sbf', '--subfolder', action='store', default=None,
            help="""Main model subfolder.
                    If specified when loading from a Hugging Face repository or folder,
                    load weights from the specified subfolder."""
        )
    )

    actions.append(
        parser.add_argument(
            '-olc', '--original-config', default=None, metavar="FILE", dest='original_config',
            help="""This argument can be used to supply an original LDM config .yaml file 
            that was provided with a single file checkpoint.""")
    )

    actions.append(
        parser.add_argument(
            '-olc2', '--second-model-original-config', default=None, metavar="FILE",
            dest='second_model_original_config',
            help="""This argument can be used to supply an original LDM config .yaml file 
            that was provided with a single file checkpoint for the secondary model, 
            i.e. the SDXL Refiner or Stable Cascade Decoder.""")
    )

    actions.append(
        parser.add_argument(
            '-atk', '--auth-token', action='store', default=None, metavar="TOKEN",
            help="""Huggingface auth token.
                    Required to download restricted repositories that have access permissions
                    granted to your Hugging Face account."""
        )
    )

    actions.append(
        parser.add_argument(
            '-bs', '--batch-size', action='store', default=None, metavar="INTEGER", type=_type_batch_size,
            help="""The number of image variations to produce per set of individual diffusion parameters
                    in one rendering step simultaneously on a single GPU.
                    
                    When generating animations with a --batch-size greater than one, a separate animation
                    (with the filename suffix "animation_N") will be written for each image in the batch.
                    
                    If --batch-grid-size is specified when producing an animation then the image grid is used
                    for the output frames.
                    
                    During animation rendering each image in the batch will still be written to the output directory
                    alongside the produced animation as either suffixed files or image grids depending on the
                    options you choose. (Default: 1)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-bgs', '--batch-grid-size', action='store', default=None, metavar="SIZE", type=_type_size,
            help="""Produce a single image containing a grid of images with the number of COLUMNSxROWS
                    given to this argument when --batch-size is greater than 1. If not specified with a
                    --batch-size greater than 1, images will be written individually with an image number suffix
                    (image_N) in the filename signifying which image in the batch they are."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ad', '--adetailer-detectors',
            nargs='+',
            action='store',
            default=None,
            metavar='ADETAILER_DETECTOR_URIS',
            dest='adetailer_detector_uris',
            help="""Specify one or more adetailer YOLO detector model URIs. When specifying this option, 
                    you must provide an image to --image-seeds, inpaint masks will be auto generated 
                    based on what is detected by the provided detector models.
                    
                    The models will be used in sequence to detect and then inpaint your image within
                    the detection areas. This can be used for face detailing, face swapping, hand detailing, 
                    etc. on any arbitrary image provided using an image generation model of your choice.
                    
                    This option supports: --model-type sd, sdxl, kolors, sd3, flux, flux-fill,
                    flux2, z-image, qwen-image, and qwen-image-edit.
                    
                    Full Flux.2, Flux.2 Klein KV, Z-Image Omni, Qwen-Image Layered, and Qwen edit-plus
                    have no inpaint pipeline, so adetailer is rejected for those checkpoints.
                    
                    NOWRAP!
                    Example: --adetailer-detectors Bingsu/adetailer;weight-name=face_yolov8n.pt
                    
                    The "revision" argument specifies the model revision to use for the adetailer model when loading from
                    Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "subfolder" argument specifies the adetailer model subfolder, if specified when loading from a
                    Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "weight-name" argument indicates the name of the weights file to be loaded when
                    loading from a Hugging Face repository or folder on disk.
                    
                    The "class-filter" (overrides --adetailer-class-filter) argument is a list of class IDs or 
                    class names that indicates what YOLO detection classes to keep. This filter is applied first, 
                    before index-filter. Detections that don't match any of the specified classes will be ignored.
                    
                    Example "class-filter" values:
                    
                        NOWRAP!
                        * Only keep detection class ID 0:
                        class-filter=0
                        
                        NOWRAP!
                        * Only keep detection class "hand":
                        class-filter=hand
                        
                        NOWRAP!
                        * Keep class IDs 2 and 3:
                        class-filter=2,3
                        
                        NOWRAP!
                        * Keep class ID 0 and class name "hand":
                        class-filter=0,hand
                        
                        NOWRAP!
                        * Quoted digits are interpreted as a class name:
                        class-filter="0" (interpreted as class name "0", not likely useful)
                        
                        NOWRAP!
                        * List syntax is also supported:
                        class-filter=[0, "hand"]
                        
                    The "index-filter" (overrides --adetailer-index-filter) argument is a list of values or a
                    single value that indicates what YOLO detection indices to keep, the index values start
                    at zero. Detections are sorted by the top left corner of their bounding box, first from left to
                    right, then from top to bottom, then by confidence (descending). Inpainting will only be
                    performed on the specified detection indices, if no indices are specified, then inpainting 
                    will be performed on all detections. This filter is applied after class-filter.
                
                    Example "index-filter" values:
                    
                        NOWRAP!
                        * keep the first, leftmost, topmost detection:
                        index-filter=0
                        
                        NOWRAP!
                        * keep detections 1 and 3:
                        index-filter=[1, 3]
                        
                        NOWRAP!
                        * CSV syntax is supported (tuple):
                        index-filter=1,3
                
                    The "detector-padding" (overrides --adetailer-detector-paddings)
                    argument specifies the amount of padding that will be added to the detection 
                    rectangle which is used to generate a masked area. The default is 0, you can 
                    make the mask area around the detected feature larger with positive padding
                    and smaller with negative padding.
                
                    Padding examples:
                    
                        NOWRAP!
                        32 (32px Uniform, all sides)
                        
                        NOWRAP!
                        10x20 (10px Horizontal, 20px Vertical)
                        
                        NOWRAP!
                        10x20x30x40 (10px Left, 20px Top, 30px Right, 40px Bottom)
                
                    The "mask-padding" (overrides --adetailer-mask-paddings) argument indicates how 
                    much padding to place around the masked area when cropping out the image to be 
                    inpainted. This value must be large enough to accommodate any feathering on the 
                    edge of the mask caused by "mask-blur" or "mask-dilation" for the best result, 
                    the default value is 32. The syntax for specifying this value is identical 
                    to "detector-padding".
                    
                    The "mask-shape" (overrides --adetailer-mask-shapes) argument indicates 
                    what mask shape adetailer should attempt to draw around a detected feature, 
                    the default value is "rectangle". You may also specify "circle" to generate 
                    a circular mask, which might be helpful for achieving better blending.
                    Valid values are: ("r", "rect", "rectangle"), or ("c", "circle", "ellipse").
                
                    The "mask-blur" (overrides --adetailer-mask-blurs) argument indicates the 
                    level of gaussian blur to apply to the generated inpaint mask, which 
                    can help with smooth blending in of the inpainted feature.
                    
                    The "model-masks" (overrides --adetailer-model-masks) argument indicates 
                    that masks generated by the model itself should be preferred over masks 
                    generated from the detection bounding box. If this is True, and the 
                    model itself returns mask data, "mask-shape" and "detector-padding" 
                    will be ignored.
                
                    The "mask-dilation" (overrides --adetailer-mask-dilations) argument 
                    indicates the amount of dilation applied to the inpaint mask, see: cv2.dilate
                    
                    The "size" (overrides --adetailer-sizes) argument specifies the target size
                    for processing detected areas, it must be an integer greater than 1.
                    
                    The "confidence" argument indicates the confidence value to use with the YOLO 
                    detector model, this value defaults to 0.3 if not specified.
                    
                    The "prompt" (overrides --prompts positive) argument overrides the positive
                    inpainting prompt for detections by this detector.
                    
                    The "negative-prompt" (overrides --prompts negative) argument overrides the
                    negative inpainting prompt for detections by this detector.
                    
                    The "device" argument indicates a device override for the YOLO detector model, the 
                    detector model can be set to run on a different device if desired, for example: 
                    cuda:0, cuda:1, cpu, etc. It runs on the same device as --device by default.
                    
                    If you wish to load a weights file directly from disk, use: --adetailer-detectors "yolo_model.pt"
                    
                    You may also load a YOLO model directly from a URL or Hugging Face blob link.
                    
                    Example: --adetailer-detectors https://modelsite.com/yolo-model.pt
                    """)
    )

    actions.append(
        parser.add_argument(
            '-adm', '--adetailer-model-masks',
            dest='adetailer_model_masks',
            action='store_true',
            help="""Indicates that masks generated by the model itself should be preferred over 
                    masks generated from the detection bounding box. If this is specified, and the model itself
                    returns mask data, --adetailer-mask-shapes and --adetailer-detector-paddings 
                    will be ignored."""
        ))

    actions.append(
        parser.add_argument(
            '-adf', '--adetailer-class-filter',
            nargs='+',
            action=_SetAction,
            type=_type_adetailer_class_filter_value,
            default=None,
            metavar='CLASS_FILTER',
            dest='adetailer_class_filter',
            help="""A list of class IDs or class names that indicates what YOLO detection classes to keep.
                    This filter is applied before index-filter. Detections that don't match any of the 
                    specified classes will be ignored. This filtering occurs before --adetailer-index-filter.
                    
                    NOWRAP!
                    Examples:
                    --adetailer-class-filter 0 2        # Keep only class IDs 0 and 2
                    --adetailer-class-filter person car # Keep only "person" and "car" classes
                    --adetailer-class-filter 0 person   # Keep class ID 0 and class name "person"
                    """)
    )

    actions.append(
        parser.add_argument(
            '-adi', '--adetailer-index-filter',
            nargs='+',
            action=_SetAction,
            type=_type_adetailer_index_filter_value,
            default=None,
            metavar='INTEGER',
            dest='adetailer_index_filter',
            help="""A list of index values that indicates what adetailer YOLO detection indices to keep, 
                    the index values start at zero. Detections are sorted by the top left corner of their
                    bounding box, first from left to right, then from top to bottom, then by confidence
                    (descending).
                    Inpainting will only be performed on the specified detection indices, if no indices 
                    are specified, then inpainting will be performed on all detections.
                    This filter is applied after class-filter.
                    """)
    )

    actions.append(
        parser.add_argument(
            '-ads', '--adetailer-mask-shapes',
            nargs='+',
            action='store',
            type=_type_adetailer_mask_shape,
            default=None,
            metavar='ADETAILER_MASK_SHAPE',
            dest='adetailer_mask_shapes',
            help="""One or more adetailer mask shapes to try. This indicates what mask shape 
                    adetailer should attempt to draw around a detected feature, the default value is 
                    "rectangle". You may also specify "circle" to generate a circular mask, 
                    which might be helpful for achieving better blending. 
                    
                    Valid values are: ("r", "rect", "rectangle"), or ("c", "circle", "ellipse")
                    
                    (default: rectangle).
                    """)
    )

    actions.append(
        parser.add_argument(
            '-addp', '--adetailer-detector-paddings',
            nargs='+',
            action='store',
            type=_type_adetailer_mask_padding,
            default=None,
            metavar='ADETAILER_DETECTOR_PADDING',
            dest='adetailer_detector_paddings',
            help="""One or more adetailer detector padding values to try. This value specifies the 
                    amount of padding that will be added to the detection rectangle which is used to
                    generate a masked area. The default is 0, you can make the mask area around the 
                    detected feature larger with positive padding and smaller with negative padding.
                    
                    Example:
                    
                    32 (32px Uniform, all sides)
                    
                    10x20 (10px Horizontal, 20px Vertical)
                    
                    10x20x30x40 (10px Left, 20px Top, 30px Right, 40px Bottom)

                    (default: 0).""")
    )

    actions.append(
        parser.add_argument(
            '-admp', '--adetailer-mask-paddings',
            nargs='+',
            action='store',
            type=_type_adetailer_mask_padding,
            default=None,
            metavar='ADETAILER_MASK_PADDING',
            dest='adetailer_mask_paddings',
            help="""One or more adetailer mask padding values to try. This value
                    indicates how much padding to place around the masked area when 
                    cropping out the image to be inpainted, this value must be large enough 
                    to accommodate any feathering on the edge of the mask caused
                    by "--adetailer-mask-blurs" or "--adetailer-mask-dilations" 
                    for the best result.
                    
                    Example:
                    
                    32 (32px Uniform, all sides)
                    
                    10x20 (10px Horizontal, 20px Vertical)
                    
                    10x20x30x40 (10px Left, 20px Top, 30px Right, 40px Bottom)

                    (default: 32).""")
    )

    actions.append(
        parser.add_argument(
            '-adb', '--adetailer-mask-blurs',
            nargs='+',
            action='store',
            type=_type_adetailer_mask_blur,
            default=None,
            metavar='ADETAILER_MASK_BLUR',
            dest='adetailer_mask_blurs',
            help="""The level of gaussian blur to apply
                    to the generated adetailer inpaint mask, which can help with 
                    smooth blending in of the inpainted feature. (default: 4)""")
    )

    actions.append(
        parser.add_argument(
            '-add', '--adetailer-mask-dilations',
            nargs='+',
            action='store',
            type=_type_adetailer_mask_dilation,
            default=None,
            metavar='ADETAILER_MASK_DILATION',
            dest='adetailer_mask_dilations',
            help="The amount of dilation applied to the adetailer inpaint mask, see: cv2.dilate. (default: 4)")
    )

    actions.append(
        parser.add_argument(
            '-adsz', '--adetailer-sizes',
            nargs='+',
            action='store',
            type=_type_adetailer_size,
            default=None,
            metavar='ADETAILER_SIZE',
            dest='adetailer_sizes',
            help="""One or more target sizes for processing detected areas.
                    When specified, detected areas will always be scaled to this target size (with aspect ratio preserved)
                    for processing, then scaled back to the original size for compositing.
                    This can significantly improve detail quality for small detected features like faces or hands,
                    or reduce processing time for overly large detected areas.
                    The scaling is based on the larger dimension (width or height) of the detected area.
                    The optimal resampling method is automatically selected for both upscaling and downscaling.
                    Each value must be an integer greater than 1. (default: none - process at native resolution)""")
    )

    actions.append(
        parser.add_argument(
            '-adc', '--adetailer-crop-control-image',
            action='store_true',
            default=None,
            dest='adetailer_crop_control_image',
            help="""Should adetailer crop ControlNet control images to the feature detection area? 
                    Your input image and control image should be the same dimensions, otherwise 
                    this argument is ignored with a warning. When this argument is not specified, 
                    the control image provided is simply resized to the same size as the 
                    detection area."""))

    actions.append(
        parser.add_argument(
            '-te', '--text-encoders', nargs='+', type=_type_text_encoder, action='store', default=None,
            metavar='TEXT_ENCODER_URIS', dest='text_encoder_uris',
            help=f'''Specify Text Encoders for the main model using URIs.
                    compile=true compiles that encoder's decoder layers.
                    Main models
                    may use one or more text encoders depending on the --model-type value and other
                    dgenerate arguments. See: --text-encoders help for information
                    about what text encoders are needed for your invocation.
                    
                    Examples: 
                    
                    NOWRAP!
                    "CLIPTextModel;model=huggingface/text_encoder"
                    "CLIPTextModelWithProjection;model=huggingface/text_encoder;revision=main"
                    "T5EncoderModel;model=text_encoder_folder_on_disk"
                    "DistillT5EncoderModel;model=text_encoder_folder_on_disk"
                    "UMT5EncoderModel;model=Wan-AI/Wan2.1-T2V-1.3B-Diffusers;subfolder=text_encoder"
                    "Mistral3ForConditionalGeneration;model=black-forest-labs/FLUX.2-dev;subfolder=text_encoder"
                    "Qwen2_5_VLForConditionalGeneration;model=Qwen/Qwen-Image;subfolder=text_encoder"
                    "Qwen3Model;model=Tongyi-MAI/Z-Image-Turbo;subfolder=text_encoder"
                    "Gemma4UnifiedForConditionalGeneration;model=Lightricks/LTX-2.5-Diffusers;subfolder=text_encoder"
                    
                    For main models which require multiple text encoders, the + symbol may be used
                    to indicate that a default value should be used for a particular text encoder,
                    for example: --text-encoders + + "T5EncoderModel;model=huggingface/encoder3". Any trailing text
                    encoders which are not specified are given their default value.
                    
                    The value "null" may be used to indicate that a specific text
                    encoder should not be loaded.
                    
                    The "revision" argument specifies the model revision to use for the Text Encoder
                    when loading from Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the Text Encoder model variant. If "variant" is specified
                    when loading from a Hugging Face repository or folder, weights will be loaded from "variant" filename,
                    e.g. "pytorch_model.<variant>.safetensors".
                    For this argument, "variant" defaults to the value of --variant if it is not specified in the URI.
                    
                    The "subfolder" argument specifies the Text Encoder model subfolder, if specified when loading 
                    from a Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "dtype" argument specifies the Text Encoder model precision, it defaults to the value of -t/--dtype
                    and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    The "quantizer" URI argument can be used to specify a quantization backend
                    for the text encoder using the same URI syntax as --quantizer. This is supported
                    when loading from Hugging Face repo slugs / folders on disk, and when using the "mode"
                    argument with monolithic (non-sharded) checkpoints. This is not supported when
                    loading a submodule out of a combined checkpoint file with "subfolder".
                    If working from the command line you may need to nested quote this URI, i.e:
                    
                    NOWRAP!
                    --text-encoders 'CLIPTextModel;model=huggingface/text_encoder;quantizer="bnb;bits=8"'
                    
                    The "mode" argument can be used to load monolithic single file checkpoints with specific
                    architecture configurations. Available modes are:
                    
                    Flux & T5 universal modes:
                    
                    NOWRAP!
                    * "clip-l" for monolithic Flux CLIP-L checkpoints
                    * "t5-xxl" for monolithic Flux T5 checkpoints
                    
                    SD3 and SD3.5 specific modes:
                    
                    NOWRAP!
                    * "clip-l-sd3" for SD3/SD3.5 medium CLIP-L checkpoints
                    * "clip-g-sd3" for SD3/SD3.5 medium CLIP-G checkpoints
                    * "t5-xxl-sd3" for SD3/SD3.5 T5-XXL checkpoints
                    * "clip-l-sd35-large" for SD3.5 large variant CLIP-L checkpoints
                    * "clip-g-sd35-large" for SD3.5 large variant CLIP-G checkpoints
                    
                    
                    The "mode" option is mutually exclusive with "subfolder", except when "subfolder"
                    is the directory of a "weight-name" file.
                    
                    A pre-quantized text encoder can be loaded with no "mode" and no "quantizer".
                    Point "model" at a .gguf file (a T5-XXL or UMT5-XXL GGUF, a llama.cpp Qwen,
                    Mistral, or Gemma GGUF, or a Motif Video T5Gemma2 GGUF) or at a ComfyUI
                    quantized .safetensors file. Name the
                    encoder class that matches the file. The configuration is one dgenerate ships,
                    matched from the file's vocabulary, hidden size, and layer count. If none matches,
                    the text encoder config from the pipeline is used: the main model's repository or folder,
                    or the repository detected for a single-file checkpoint. A quant does not ship
                    config.json, and a config.json next to the file is not read.
                    Quantized linears stay packed.
                    CLIP and the Flux / SD3 monolithic T5 checkpoints can still use "mode".
                    
                    Available encoder classes are:
                    
                    NOWRAP!
                    * CLIPTextModel
                    * CLIPTextModelWithProjection
                    * T5EncoderModel
                    * BertModel (Hunyuan-DiT)
                    * UMT5EncoderModel (Wan)
                    * DistillT5EncoderModel (see: LifuWang/DistillT5)
                    * ChatGLMModel (Kolors)
                    * Gemma3ForConditionalGeneration
                    * Gemma4ForConditionalGeneration
                    * Gemma4UnifiedForConditionalGeneration (LTX-2.5)
                    * Mistral3ForConditionalGeneration (Flux.2)
                    * Qwen2_5_VLForConditionalGeneration (Qwen-Image, Kandinsky 5, Kandinsky 6)
                    * Qwen2_5_VLTextModel (HunyuanVideo 1.5)
                    * Qwen3ForCausalLM (Flux.2 Klein)
                    * Qwen3Model (Z-Image)
                    * Qwen3VLForConditionalGeneration (Qwen-Image 2.1, FLUX.3, MiniMax-H3)
                    * Qwen3VLModel (Krea 2)
                    * T5Gemma2Encoder (Motif Video)
                    
                    "weight-name" selects one file in a repository or a folder. "subfolder" is the directory
                    of that file: "CLIPTextModel;model=org/repo;subfolder=folder;weight-name=encoder.safetensors".
                    A .gguf text encoder uses the same shape, with no "quantizer".
                    
                    "mmproj" is the llama.cpp vision-tower GGUF written beside a Qwen2.5-VL, Qwen3-VL,
                    or Gemma 4 text encoder (--llama, ComfyUI-GGUF, or a published file such as
                    Unsloth mmproj-F16.gguf). It is that file's path or URL, including a blob or
                    resolve link. A file name is not looked up beside the text GGUF or in its repository.
                    Any other encoder class rejects "mmproj":
                    
                    NOWRAP!
                    Qwen2_5_VLForConditionalGeneration;model=text_encoder-Q4_K.gguf;mmproj=mmproj-text_encoder-Q4_K.gguf
                    Gemma4ForConditionalGeneration;model=unsloth/gemma-4-E4B-it-GGUF;weight-name=gemma-4-E4B-it-Q4_K_M.gguf;mmproj=https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/mmproj-F16.gguf
                    
                    If you wish to load weights directly from a path on disk, you must point this argument at the folder
                    they exist in, which should also contain the config.json file for the Text Encoder.
                    For example, a downloaded repository folder from Hugging Face.'''
        )
    )

    actions.append(
        parser.add_argument(
            '-te2', '--second-model-text-encoders', nargs='+', type=_type_text_encoder, action='store', default=None,
            metavar='TEXT_ENCODER_URIS', dest='second_model_text_encoder_uris',
            help="""--text-encoders but for the SDXL refiner or Stable Cascade decoder model."""
        )
    )

    actions.append(
        parser.add_argument(
            '-un', '--unet', action='store', default=None, metavar="UNET_URI", dest='unet_uri',
            help=f"""Specify a UNet using a URI. compile=true compiles its repeated blocks.
                    
                    Examples: 
                    
                    NOWRAP!
                    "huggingface/unet", "huggingface/unet;revision=main", "unet_folder_on_disk"
                    
                    The "revision" argument specifies the model revision to use for the UNet when loading from
                    Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the UNet model variant. If "variant" is specified
                    when loading from a Hugging Face repository or folder, weights will be loaded from "variant" filename,
                    e.g. "pytorch_model.<variant>.safetensors".
                    For this argument, "variant" defaults to the value of --variant if it is not specified in the URI.
                    
                    The "subfolder" argument specifies the UNet model subfolder, if specified when loading from a
                    Hugging Face repository or folder, weights from the specified subfolder. If you are loading
                    from a combined single file checkpoint containing multiple components, this value will be 
                    used to determine the key in the checkpoint that contains the unet, by default "unet" is 
                    used if subfolder is not provided.
                    
                    The "dtype" argument specifies the UNet model precision, it defaults to the value of -t/--dtype
                    and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    The "quantizer" argument specifies a quantization backend and configuration for the
                    UNet model individually, and uses the same URI syntax as --quantizer. 
                    If working from the command line you may need to nested quote this URI, i.e:
                    
                    NOWRAP!
                    --unet 'huggingface/unet;quantizer="bnb;bits=8"'
                    
                    The "quantizer" argument is not supported for single file loads.
                    
                    If you wish to load weights directly from a path on disk, you can point this argument at the folder
                    they exist in, which should also contain the config.json file for the UNet.
                    For example, a downloaded repository folder from Hugging Face. You can also point it at a single file.
                    
                    "weight-name" selects one file in a repository or that folder. "subfolder" is the
                    directory of the file: "org/repo;subfolder=folder;weight-name=unet.safetensors"."""
        )
    )

    actions.append(
        parser.add_argument(
            '-un2', '--second-model-unet', action='store', default=None, metavar="UNET_URI",
            dest='second_model_unet_uri',
            help=f"""Specify a second UNet, this is only valid when using SDXL or Stable Cascade
                    model types. This UNet will be used for the SDXL refiner, or Stable Cascade decoder model."""
        )
    )

    actions.append(
        parser.add_argument(
            '-tf', '--transformer', action='store', default=None, metavar="TRANSFORMER_URI", dest='transformer_uri',
            help=f"""Specify a replacement diffusion transformer using a URI.
                    compile=true compiles this transformer's repeated blocks.
                    This is accepted for Stable Diffusion 3, Flux, Flux.2, Flux.2 Klein KV,
                    FLUX.3, Z-Image, Z-Image Omni, Qwen-Image, Qwen-Image edit,
                    Qwen-Image layered, Qwen-Image 2.1, Krea 2, Kandinsky 5 image and video,
                    Kandinsky 6 video, MiniMax-H3, MiniMax-H3 Image, Hunyuan-DiT, HunyuanImage 2.1,
                    HunyuanVideo 1.5, Motif-Video, LTX, Wan, Wan-Animate, and Wan-Animate-2.
                    ``--model-type ltx2``, ``ltx-video``, ``wan``, ``wan-animate``,
                    ``wan-animate-2``, ``kandinsky6-video``, and ``minimax-h3-video`` accept one
                    replacement diffusion transformer. Wan 2.2 MoE checkpoints can
                    load the low-noise expert with --wan-second-transformer.
                    A MiniMax-H3 GGUF or Comfy safetensors file loads with
                    --transformer. Full files and pruned curve files both load.
                    ``t2va`` and ``fl2va`` load the file as transformer/.
                    ``ref2va`` loads it as transformer_ref/.
                    A FLUX.3 GGUF in Comfy layout is renamed onto Flux3Transformer2DModel.
                    Pair a distilled GGUF with the distilled Klein repository and a base
                    GGUF with the base repository, so flow_map matches the checkpoint.
                    
                    Examples: 
                    
                    NOWRAP!
                    "huggingface/transformer"
                    "huggingface/transformer;revision=main"
                    "transformer_folder_on_disk"
                    
                    Blob links / single file loads are supported.
                    
                    The "revision" argument specifies the model revision to use for the Transformer when loading from
                    Hugging Face repository or blob link, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the Transformer model variant. If "variant" is specified
                    when loading from a Hugging Face repository or folder, weights will be loaded from "variant" filename,
                    e.g. "pytorch_model.<variant>.safetensors".
                    For this argument, "variant" defaults to the value of --variant if it is not specified in the URI.
                    
                    The "subfolder" argument specifies the Transformer model subfolder, if specified when loading from a
                    Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "dtype" argument specifies the Transformer model precision, it defaults to the value of -t/--dtype
                    and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    The "quantizer" argument specifies a quantization backend and configuration for the
                    Transformer model individually, and uses the same URI syntax as --quantizer. 
                    If working from the command line you may need to nested quote this URI, i.e:
                    
                    NOWRAP!
                    --transformer 'huggingface/transformer;quantizer="bnb;bits=8"'
                    
                    If you wish to load a weights file directly from disk, the simplest
                    way is: --transformer "transformer.safetensors", or with a dtype "transformer.safetensors;dtype=float16".
                    The "quantizer" argument is not supported in this case. All other loading arguments except "dtype"
                    are unused and may produce an error message if used.
                    
                    A pre-quantized .gguf transformer can be loaded the same way:
                    --transformer "model.gguf", or a Hugging Face blob link ending in .gguf.
                    That file is already quantized. Do not set the quantizer URI argument
                    on it, and do not use --quantizer gguf. Keep the parent Hugging Face
                    repository as --model so the VAE and text encoders still load.
                    
                    "weight-name" selects one file in a Hugging Face repository or a folder.
                    "subfolder" is the directory that contains that file:
                    
                    NOWRAP!
                    --transformer "org/repo;subfolder=folder;weight-name=model.gguf"
                    
                    A blob link still names one file directly:
                    --transformer "https://huggingface.co/UserName/repository-name/blob/main/transformer.safetensors".
                    The "revision" argument may be used with either syntax."""
        )
    )

    actions.append(
        parser.add_argument(
            '-vae', '--vae', action='store', default=None, metavar="VAE_URI", dest='vae_uri',
            help=f"""Specify a VAE using a URI. compile=true compiles its repeated blocks.
                    The URI syntax is: 
                    "AutoEncoderClass;model=(Hugging Face repository slug/blob link or file/folder path)".
                    
                    Examples: 
                    
                    NOWRAP!
                    "AutoencoderKL;model=vae.pt"
                    "AsymmetricAutoencoderKL;model=huggingface/vae"
                    "AutoencoderTiny;model=huggingface/vae"
                    "ConsistencyDecoderVAE;model=huggingface/vae"
                    "AutoencoderKLFlux2;model=black-forest-labs/FLUX.2-dev;subfolder=vae"
                    "AutoencoderKLQwenImage;model=Qwen/Qwen-Image;subfolder=vae"
                    "AutoencoderKLHunyuanImageRefiner;model=hunyuanvideo-community/HunyuanImage-2.1-Refiner-Diffusers;subfolder=vae"
                    "AutoencoderKLWan;model=Wan-AI/Wan2.1-T2V-1.3B-Diffusers;subfolder=vae;dtype=float32"
                    "AutoencoderKLLTXVideo;model=Lightricks/LTX-Video;subfolder=vae"
                    "AutoencoderKLLTX2Video;model=Lightricks/LTX-2.5-Diffusers;subfolder=vae"
                    
                    The AutoencoderKL, AutoencoderKLFlux2, AutoencoderKLQwenImage, AutoencoderKLQwenImage21,
                    AutoencoderKLHunyuanImage, AutoencoderKLWan, AutoencoderKLLTXVideo, and
                    AutoencoderKLLTX2Video encoder classes accept Hugging Face repository slugs/blob links,
                    .pt, .pth, .bin, .ckpt, and .safetensors files.
                    
                    Other encoders can only accept Hugging Face repository slugs, or a path to
                    a folder on disk with the model configuration and model file(s).
                    
                    For SD, SD2, and SDXL, when --vae is omitted the checkpoint VAE is used when
                    present; otherwise a matching default Hugging Face VAE is fetched unless
                    --offline-mode is set. SD 1.x uses stabilityai/sd-vae-ft-mse, SD2 uses
                    the Stable Diffusion 2.1 VAE, and SDXL uses madebyollin/sdxl-vae-fp16-fix.
                    
                    Wan pipelines default the checkpoint VAE to float32 (AutoencoderKLWan is
                    fragile in bfloat16). Use --vae with AutoencoderKLWan and dtype= to override.
                    
                    If an AutoencoderKL VAE model file exists at a URL which serves the file as
                    a raw download, you may provide an http/https link to it and it will be
                    downloaded to dgenerate's web cache.
                    
                    Aside from the "model" argument, there are six other optional arguments that can be specified,
                    these are: "revision", "variant", "subfolder", "weight-name", "dtype", and "compile".
                    
                    They can be specified as so in any order, they are not positional:
                    
                    NOWRAP!
                    "AutoencoderKL;model=huggingface/vae;revision=main;variant=fp16;subfolder=sub_folder;dtype=float16"
                    
                    The "revision" argument specifies the model revision to use for the VAE when loading from
                    Hugging Face repository or blob link, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the VAE model variant. If "variant" is specified
                    when loading from a Hugging Face repository or folder, weights will be loaded from
                    "variant" filename, e.g. "pytorch_model.<variant>.safetensors". "variant" in the case
                    of --vae does not default to the value of --variant to prevent failures during
                    common use cases.
                    
                    The "subfolder" argument specifies the VAE model subfolder, if specified when loading from a
                    Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "dtype" argument specifies the VAE model precision, it defaults to the value of -t/--dtype
                    and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    If you wish to load a weights file directly from disk, the simplest
                    way is: --vae "AutoencoderKL;model=my_vae.safetensors", or with a dtype "AutoencoderKL;model=my_vae.safetensors;dtype=float16".
                    All loading arguments except "dtype" and "compile" are unused in this case and may produce an error message if used.
                    
                    "weight-name" selects one file in a Hugging Face repository or a folder.
                    "subfolder" is the directory that contains that file:
                    --vae "AutoencoderKL;model=org/repo;subfolder=folder;weight-name=vae.safetensors".
                    A blob link still names one file directly:
                    --vae "AutoencoderKL;model=https://huggingface.co/UserName/repository-name/blob/main/vae_model.safetensors".
                    The "revision" argument may be used with either syntax."""
        )
    )

    actions.append(
        parser.add_argument(
            '-vt', '--vae-tiling', action='store_true', default=False,
            help="""Enable VAE tiling. Assists in the generation of
                    large images with lower memory overhead. The VAE will split the input tensor
                    into tiles to compute decoding and encoding in several steps. This is
                    useful for saving a large amount of memory and to allow processing larger images.
                    Note that if you are using --control-nets you may still run into memory
                    issues generating large images, or with --batch-size greater than 1."""
        )
    )

    actions.append(
        parser.add_argument(
            '-vs', '--vae-slicing', action='store_true', default=False,
            help="""Enable VAE slicing. Assists in the generation
                    of large images with lower memory overhead. The VAE will split the input tensor
                    in slices to compute decoding in several steps. This is useful to save some memory,
                    especially when --batch-size is greater than 1. Note that if you are using --control-nets
                    you may still run into memory issues generating large images."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lra', '--loras', nargs='+', action='store', default=None, metavar="LORA_URI", dest='lora_uris',
            help="""Specify one or more LoRA models using URIs. These should be a
                    Hugging Face repository slug / blob link, path to model file on disk (for example, a .pt, .pth, .bin,
                    .ckpt, or .safetensors file), or model folder containing model files.
                    ``ltx2`` and ``ltx-video`` accept LoRAs in diffusers format and fuse them into the transformer.
                    IC-LoRAs for ``ltx2`` are loaded with --ltx-ic-lora instead.
                    ``hyvideo-15`` accepts HunyuanVideo 1.5 LoRAs, including original module names
                    and Musubi ``lora_unet_`` files. ``motif-video`` accepts Diffusers-format and
                    Musubi Motif-Video LoRAs. ``krea2`` accepts Diffusers-format LoRAs, the
                    reference ``diffusion_model.`` and AI-Toolkit layouts, and Musubi
                    ``lora_unet_`` files. ``flux3`` accepts Diffusers-format LoRAs
                    trained on FLUX.3 Klein Base; the same file also loads on the
                    distilled checkpoint. ``kandinsky6-video`` rejects --loras:
                    no Kandinsky 6 LoRA loader or checkpoint is published.
                    
                    If a LoRA model file exists at a URL which serves the file as
                    a raw download, you may provide an http/https link to it and it will be
                    downloaded to dgenerate's web cache.
                    
                    Optional arguments can be provided after a LoRA model specification,
                    these are: "scale", "revision", "subfolder", "weight-name", and "component".
                    
                    They can be specified as so in any order, they are not positional:
                    
                    NOWRAP!
                    "huggingface/lora;scale=1.0;revision=main;subfolder=repo_subfolder;weight-name=lora.safetensors"
                    
                    The "scale" argument indicates the scale factor of the LoRA.
                    
                    The "revision" argument specifies the model revision to use for the LoRA when loading from
                    Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "subfolder" argument specifies the LoRA model subfolder, if specified when loading from a
                    Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "weight-name" argument indicates the name of the weights file to be loaded when
                    loading from a Hugging Face repository or folder on disk.
                    
                    The "component" argument selects which module receives the LoRA.
                    "transformer" is the default. "transformer_2" loads a Wan 2.2 LoRA onto
                    the low-noise expert, which is how a high-noise and low-noise pair is applied.

                    Full-precision weights are fused into the model. With --quantizer, the LoRA
                    stays active on the quantized weights. That uses no fused cache. Quality can
                    be lower at low bit widths, because the LoRA was trained against the
                    unquantized weights. Pass --lora-disk-fuse to fuse into a full-precision
                    copy and cache that copy before quantization. A low-memory video load keeps
                    those LoRA targets in memory unless --lora-disk-fuse is set. Weights that
                    are already packed (GGUF, ComfyUI, bitsandbytes, or SDNQ) keep the LoRA
                    active, and --lora-fuse-scale is folded into those adapter weights.

                    If you wish to load a weights file directly from disk, the simplest
                    way is: --loras "my_lora.safetensors", or with a scale "my_lora.safetensors;scale=1.0",
                    all other loading arguments aside from "scale" and "component" are unused in this case and may
                    produce an error message if used."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lrfs', '--lora-fuse-scale', default=None, type=float, metavar="LORA_FUSE_SCALE",
            help="""Scale applied to every --loras entry after that entry's own scale. The default is 1.0.

                    Full-precision modules are fused at this scale. With --quantizer, the LoRA
                    stays active and this scale is folded into the adapter weights.
                    --lora-disk-fuse writes the fused weights to disk before quantization.
                    Weights that are already packed (GGUF, ComfyUI, bitsandbytes, or SDNQ)
                    keep the LoRA active either way."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lrdf', '--lora-disk-fuse', action='store_true', default=False,
            help="""With --quantizer, fuse --loras and Flux --control-loras into a
                    full-precision copy and cache that copy before quantization. The default
                    keeps those LoRAs active on the quantized weights, which uses no fused
                    cache. Try this if the result looks poor. It is slower, uses more disk
                    space, and can be higher quality at low bit widths, because the LoRA was
                    trained against the unquantized weights. A low-memory video load then
                    merges LoRA targets before releasing them. Packed weights (GGUF, ComfyUI,
                    bitsandbytes, or SDNQ) already keep the LoRA active. SD and SDXL
                    --control-loras still build their ControlNet clone either way."""
        )
    )

    actions.append(
        parser.add_argument(
            '-icl', '--ltx-ic-lora', action='store', default=None, metavar="IC_LORA_URI",
            dest='ltx_ic_lora_uri',
            help="""Specify an IC-LoRA (in-context LoRA) for --model-type ltx2 with an LTX-2 checkpoint,
                    for example a canny, depth, or pose control LoRA. It uses the same URI syntax as --loras,
                    and is fused into the transformer together with any --loras.

                    The IC-LoRA reads a reference clip from --image-seeds. A plain path is the reference,
                    the same way a plain path is the control image when --control-nets is given:

                    NOWRAP!
                    --image-seeds "control.mp4"

                    To also condition on a first or last frame, use the "control" image seed argument:

                    NOWRAP!
                    --image-seeds "first.png;control=control.mp4;last-frame=last.png"

                    Use --control-image-processors to turn the reference into the signal the IC-LoRA expects,
                    for example "canny".

                    Optional arguments are "scale", "attention", "downscale", "revision", "subfolder", and
                    "weight-name":

                    NOWRAP!
                    "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control;weight-name=ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors;attention=0.8"

                    The "scale" argument is the LoRA weight scale, the default value is 1.0.

                    The "attention" argument, from 0 to 1, is how strongly the generated video attends
                    to the reference clip, the default value is 1.0.

                    The "downscale" argument is the factor the reference clip is shrunk by before encoding.
                    IC-LoRAs trained on reduced-size references store it in their file metadata as
                    "reference_downscale_factor", and that value is used when this argument is omitted.
                    The output width and height are rounded down to a multiple of 32 times this factor.

                    "revision", "subfolder", and "weight-name" work the same way they do for --loras."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ie', '--image-encoder', action='store', default=None, metavar="IMAGE_ENCODER_URI",
            dest='image_encoder_uri',
            help=f"""Specify an Image Encoder using a URI. This URI has no compile argument.
                    Name image_encoder on --torch-compile to compile it. 
                    
                    Image Encoders are used with --ip-adapters models, and must be specified if none of the
                    loaded --ip-adapters contain one. An error will be produced in this situation, which
                    requires you to use this argument.
                    
                    An image encoder can also be manually specified for Stable Cascade models.
                    
                    Examples: 
                    
                    NOWRAP!
                    "huggingface/image_encoder"
                    "huggingface/image_encoder;revision=main"
                    "image_encoder_folder_on_disk"
                    
                    Blob links / single file loads are not supported for Image Encoders.
                    
                    The "revision" argument specifies the model revision to use for the Image Encoder when loading from
                    Hugging Face repository or blob link, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the Image Encoder model variant. If "variant" is specified when
                    loading from a Hugging Face repository or folder, weights will be loaded from "variant" filename,
                    e.g. "pytorch_model.<variant>.safetensors".
                    
                    Similar to --vae, "variant" does not default to the value of --variant in order to prevent
                    errors with common use cases.
                    
                    The "subfolder" argument specifies the Image Encoder model subfolder, if specified when loading from a
                    Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "dtype" argument specifies the Image Encoder model precision, it defaults to the value of -t/--dtype
                    and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    If you wish to load weights directly from a path on disk, you must point this argument at the folder
                    they exist in, which should also contain the config.json file for the Image Encoder. For example, a downloaded
                    repository folder from Hugging Face."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ipa', '--ip-adapters', nargs='+', action='store', default=None, metavar="IP_ADAPTER_URI",
            dest='ip_adapter_uris',
            help="""Specify one or more IP Adapter models using URIs. These should be a
                    Hugging Face repository slug / blob link, path to model file on disk (for example, a .pt, .pth, .bin,
                    .ckpt, or .safetensors file), or model folder containing model files.
                    
                    If an IP Adapter model file exists at a URL which serves the file as
                    a raw download, you may provide an http/https link to it and it will be
                    downloaded to dgenerate's web cache.
                    
                    Optional arguments can be provided after an IP Adapter model specification,
                    these are: "scale", "revision", "subfolder", and "weight-name".
                    
                    They can be specified as so in any order, they are not positional:
                    
                    NOWRAP!
                    "huggingface/ip-adapter;scale=1.0;revision=main;subfolder=repo_subfolder;weight-name=ip_adapter.safetensors".
                    
                    The "scale" argument indicates the scale factor of the IP Adapter.
                    
                    The "revision" argument specifies the model revision to use for the IP Adapter
                    when loading from Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "subfolder" argument specifies the IP Adapter model subfolder, if specified when
                    loading from a Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "weight-name" argument indicates the name of the weights file to be loaded when
                    loading from a Hugging Face repository or folder on disk.
                    
                    If you wish to load a weights file directly from disk, the simplest
                    way is: --ip-adapters "ip_adapter.safetensors", or with a scale "ip_adapter.safetensors;scale=1.0",
                    all other loading arguments are unused in this case and may produce an error message if used."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ti', '--textual-inversions', nargs='+', action='store', default=None, metavar="URI",
            dest='textual_inversion_uris',
            help="""Specify one or more Textual Inversion models using URIs.
                    These should be a Hugging Face repository slug / blob link, path to model file on disk
                    (for example, a .pt, .pth, .bin, .ckpt, or .safetensors file), or model folder
                    containing model files.
                    
                    If a Textual Inversion model file exists at a URL which serves the file as
                    a raw download, you may provide an http/https link to it and it will be
                    downloaded to dgenerate's web cache.
                    
                    Optional arguments can be provided after the Textual Inversion model specification,
                    these are: "token", "revision", "subfolder", and "weight-name".
                    
                    They can be specified as so in any order, they are not positional:
                    
                    NOWRAP!
                    "huggingface/ti_model;revision=main;subfolder=repo_subfolder;weight-name=ti_model.safetensors".
                    
                    The "token" argument can be used to override the prompt token used for the
                    textual inversion prompt embedding. For normal Stable Diffusion the default
                    token value is provided by the model itself, but for Stable Diffusion XL and Flux
                    the default token value is equal to the model file name with no extension and all
                    spaces replaced by underscores.
                    
                    The "revision" argument specifies the model revision to use for the Textual Inversion model
                    when loading from Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "subfolder" argument specifies the Textual Inversion model subfolder, if specified
                    when loading from a Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "weight-name" argument indicates the name of the weights file to be loaded when
                    loading from a Hugging Face repository or folder on disk.
                    
                    If you wish to load a weights file directly from disk, the simplest way is: 
                    --textual-inversions "my_ti_model.safetensors", all other loading arguments
                    aside from "token" are unused in this case and may produce an error message if used."""
        )
    )

    image_guidance_group = parser.add_mutually_exclusive_group()

    actions.append(
        image_guidance_group.add_argument(
            '-cl', '--control-loras', nargs='+', action='store', default=None, metavar="CONTROL_LORA_URI",
            dest='control_lora_uris',
            help="""Specify one or more Control LoRA models using URIs. These should be a Hugging Face
                    repository slug / blob link, path to a model file on disk (for example a .safetensors
                    file), or a folder containing model files.

                    Control LoRAs are a lightweight alternative to --control-nets for --model-type sd
                    (SD1.5 and SD2), sdxl, and flux. They cannot be combined with --control-nets or
                    --t2i-adapters.

                    Flux.1 loads the LoRA onto the transformer and runs FluxControlPipeline. The control
                    image is passed as the pipeline control image. Black Forest Labs canny and depth
                    LoRAs are this kind, for example black-forest-labs/FLUX.1-Canny-dev-lora.

                    SD1.5 and SDXL clone the UNet into a ControlNet, then load a Stability-style control
                    LoRA onto that clone (stabilityai/control-lora, or an SD1.5 control_lora rank file).
                    The clone is built from full-precision UNet weights. --quantizer quantizes the UNet
                    and the text encoders. The ControlNet clone stays full precision unless controlnet
                    is included in --quantizer-map. A checkpoint that is already packed (GGUF, Comfy,
                    bitsandbytes, SDNQ) cannot be cloned.

                    Flux control LoRAs follow the same rule as --loras. A full-precision transformer
                    is fused. With --quantizer, the quantized transformer keeps the control LoRA
                    active and --control-lora-fuse-scale is folded into the adapter weights,
                    unless --lora-disk-fuse writes that fuse to disk first. SD and SDXL always
                    fuse into the ControlNet clone.

                    One control image from --image-seeds is required, the same way a plain path is the
                    control image for --control-nets. Use --control-image-processors to build the signal
                    the LoRA expects, for example "canny". Several Control LoRAs share that one image.
                    Style LoRAs still use --loras and are applied after the control LoRA.

                    Optional arguments are "scale", "revision", "subfolder", and "weight-name":

                    NOWRAP!
                    "stabilityai/control-lora;subfolder=control-LoRAs-rank128;weight-name=control-lora-canny-rank128.safetensors;scale=1.0"

                    The "scale" argument is the LoRA weight scale. The default is 1.0. It is combined
                    with --control-lora-fuse-scale.

                    "revision", "subfolder", and "weight-name" work the same way they do for --loras."""
        )
    )

    actions.append(
        parser.add_argument(
            '-clfs', '--control-lora-fuse-scale', default=None, type=float,
            metavar="CONTROL_LORA_FUSE_SCALE",
            dest='control_lora_fuse_scale',
            help="""Scale used when Control LoRA weights are merged into the model. When several
                    --control-loras are given, each is applied at its own scale, then the result is
                    fused at this scale. The default is 1.0.

                    Flux fuses into a full-precision transformer before any --loras. With
                    --quantizer, the control LoRA stays active and this scale is folded into
                    the adapter weights. --lora-disk-fuse caches that fuse on disk instead.
                    SD and SDXL fuse into the ControlNet cloned from the UNet."""
        )
    )

    actions.append(
        image_guidance_group.add_argument(
            '-cn', '--control-nets', nargs='+', action='store', default=None, metavar="CONTROLNET_URI",
            dest='controlnet_uris',
            help=f"""Specify one or more ControlNet models using URIs. compile=true compiles
                    that ControlNet's repeated blocks. This should be a
                    Hugging Face repository slug / blob link, path to model file on disk
                    (for example, a .pt, .pth, .bin, .ckpt, or .safetensors file), or model
                    folder containing model files.
                    
                    If a ControlNet model file exists at a URL which serves the file as
                    a raw download, you may provide an http/https link to it and it will be
                    downloaded to dgenerate's web cache.
                    
                    Optional arguments can be provided after the ControlNet model specification,
                    these are: "scale", "start", "end", "mode", "revision", "variant", "subfolder", "weight-name",
                    "dtype", "quantizer", and "compile".
                    
                    They can be specified as so in any order, they are not positional:
                    
                    NOWRAP!
                    "huggingface/controlnet;scale=1.0;start=0.0;end=1.0;revision=main;variant=fp16;subfolder=repo_subfolder;dtype=float16".
                    
                    The "scale" argument specifies the scaling factor applied to the ControlNet model,
                    the default value is 1.0.
                    
                    The "start" argument specifies at what fraction of the total inference steps to begin applying
                    the ControlNet, defaults to 0.0, IE: the very beginning.
                    
                    The "end" argument specifies at what fraction of the total inference steps to stop applying
                    the ControlNet, defaults to 1.0, IE: the very end.
                    
                    The "mode" argument can be used when using --model-type sdxl / flux 
                    and a ControlNet Union model to specify the ControlNet mode. This may be a 
                    string or an integer.
                    
                    For --model-type sdxl Acceptable "mode" values are: 
                    
                    NOWRAP!
                        "openpose" = 0
                        "depth" = 1
                        "hed" = 2
                        "pidi" = 2
                        "scribble" = 2
                        "ted" = 2
                        "canny" = 3
                        "lineart" = 3
                        "anime_lineart" = 3
                        "mlsd" = 3
                        "normal" = 4
                        "segment" = 5
                        
                    
                    For --model-type flux Acceptable "mode" values are: 
                    
                    NOWRAP!
                        "canny" = 0
                        "tile" = 1
                        "depth" = 2
                        "blur" = 3
                        "pose" = 4
                        "gray" = 5
                        "lq" = 6
                    
                    The "revision" argument specifies the model revision to use for the ControlNet model
                    when loading from Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the ControlNet model variant, if "variant" is specified
                    when loading from a Hugging Face repository or folder, weights will be loaded from "variant" 
                    filename, e.g. "pytorch_model.<variant>.safetensors". "variant" defaults to automatic selection.
                    "variant" in the case of --control-nets does not default to the value of --variant to prevent
                    failures during common use cases.
                    
                    The "subfolder" argument specifies the ControlNet model subfolder, if specified
                    when loading from a Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "dtype" argument specifies the ControlNet model precision, it defaults to the value of -t/--dtype
                    and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    If you wish to load a weights file directly from disk, the simplest way is: 
                    --control-nets "my_controlnet.safetensors" or --control-nets "my_controlnet.safetensors;scale=1.0;dtype=float16",
                    all other loading arguments aside from "scale", "start", "end", "mode", "dtype", and "compile" are unused in this case and may produce
                    an error message if used.
                    
                    "weight-name" selects one file in a Hugging Face repository or a folder.
                    "subfolder" is the directory that contains that file:
                    --control-nets "org/repo;subfolder=folder;weight-name=controlnet.safetensors".
                    A blob link still names one file directly:
                    --control-nets "https://huggingface.co/UserName/repository-name/blob/main/controlnet.safetensors".
                    The "revision" argument may be used with either syntax."""
        )
    )

    actions.append(
        image_guidance_group.add_argument(
            '-t2i', '--t2i-adapters', nargs='+', action='store', default=None, metavar="T2I_ADAPTER_URI",
            dest='t2i_adapter_uris',
            help=f"""Specify one or more T2IAdapter models using URIs. This should be a
                    Hugging Face repository slug / blob link, path to model file on disk
                    (for example, a .pt, .pth, .bin, .ckpt, or .safetensors file), or model
                    folder containing model files.
                    
                    If a T2IAdapter model file exists at a URL which serves the file as
                    a raw download, you may provide an http/https link to it and it will be
                    downloaded to dgenerate's web cache.
                    
                    Optional arguments can be provided after the T2IAdapter model specification,
                    these are: "scale", "revision", "variant", "subfolder", "weight-name", and "dtype".
                    
                    They can be specified as so in any order, they are not positional:
                    
                    NOWRAP!
                    "huggingface/t2iadapter;scale=1.0;revision=main;variant=fp16;subfolder=repo_subfolder;dtype=float16".
                    
                    The "scale" argument specifies the scaling factor applied to the T2IAdapter model,
                    the default value is 1.0.
                    
                    The "revision" argument specifies the model revision to use for the T2IAdapter model
                    when loading from Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the T2IAdapter model variant, if "variant" is specified when
                    loading from a Hugging Face repository or folder, weights will be loaded from "variant" filename,
                    e.g. "pytorch_model.<variant>.safetensors". "variant" defaults to automatic selection.
                    "variant" in the case of --t2i-adapters does not default to the value of --variant to
                    prevent failures during common use cases.
                    
                    The "subfolder" argument specifies the T2IAdapter model subfolder, if specified
                    when loading from a Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "dtype" argument specifies the T2IAdapter model precision, it defaults to the value of -t/--dtype
                    and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    If you wish to load a weights file directly from disk, the simplest way is: 
                    --t2i-adapters "my_t2i_adapter.safetensors" or --t2i-adapters "my_t2i_adapter.safetensors;scale=1.0;dtype=float16",
                    all other loading arguments aside from "scale" and "dtype" are unused in this case and may produce
                    an error message if used.
                    
                    "weight-name" selects one file in a Hugging Face repository or a folder.
                    "subfolder" is the directory that contains that file:
                    --t2i-adapters "org/repo;subfolder=folder;weight-name=t2i_adapter.safetensors".
                    A blob link still names one file directly:
                    --t2i-adapters "https://huggingface.co/UserName/repository-name/blob/main/t2i_adapter.safetensors".
                    The "revision" argument may be used with either syntax."""
        )
    )

    actions.append(
        parser.add_argument(
            '-q', '--quantizer',
            action='store', default=None, metavar="QUANTIZER_URI", dest='quantizer_uri',
            help=f"""Global quantization configuration via URI.
            
            This URI specifies the quantization backend and its configuration.
            
            Quantization will be applied to all text encoders, and unet / transformer 
            models with the provided settings when using this argument. ControlNet models
            are NOT quantized by default and must be explicitly included via --quantizer-map.
            
            If you wish to specify different quantization types per encoder, unet / transformer,
            or controlnet, you should use the "quantizer" URI argument of --text-encoders, 
            --unet / --transformer, or --control-nets to specify the quantization settings 
            on a per model basis.
            
            Available backends are: (bnb / bitsandbytes, sdnq)
            
            bitsandbytes can be specified with "bnb" or "bitsandbytes"
            
            Example: 
            
            NOWRAP!
            --quantizer bnb;bits=4
            
            or: 
            
            NOWRAP!
            --quantizer bitsandbytes;bits=4
            
            The bitsandbytes backend URI possesses these arguments and defaults:
            
            NOWRAP!
            * bits: int = 8 (must be 4 or 8)
            * bits4-compute-dtype: str = None (auto set when not specified)
            * bits4-quant-type: str = "fp4"
            * bits4-use-double-quant = False
            * bits4-quant-storage: str = None
            
            SDNQ (SD.Next Quantization) backend can be specified with "sdnq"
            
            Example:
            
            NOWRAP!
            --quantizer sdnq;type=int4
            
            The SDNQ backend URI possesses these arguments and defaults:
            
            NOWRAP!
            * type: str = "int8"
            * group-size: int = 0 (how many tensor elements will share a quantization group, must be >= 0)
            * quant-conv: bool = False (quantize convolutional layers)
            * quantized-matmul: bool = False (use quantized matrix multiplication)
            * quantized-matmul-conv: bool = False (use quantized matrix multiplication for convolutional layers)
            * use-svd: bool = False (keep an SVDQuant low-rank residual)
            
            SDNQ supports the quantization types:
            
            NOWRAP!
            * bool 
            * int8, int7, int6, int5, int4, int3, int2
            * uint8, uint7, uint6, uint5, uint4, uint3, uint2, uint1
            * float8_e4m3fn, float8_e4m3fnuz, float8_e5m2, float8_e5m2fnuz
            """
        )
    )

    actions.append(
        parser.add_argument(
            '--quantizer-help', action='store', nargs='*', default=None, metavar="QUANTIZER_NAME", dest=None,
            help="""
            Use this option alone with no model specification in order to list quantizer 
            (quantization backend) names.
                    
            Specifying one or more quantizer names after this option will cause usage
            documentation for the specified quantization backend to be printed."""
        )
    )

    actions.append(
        parser.add_argument(
            '-qm', '--quantizer-map', type=_type_quantizer_map,
            nargs='+', action='store', default=None, metavar="SUBMODULE", dest='quantizer_map',
            help=f"""Global quantization map, used with --quantizer.
            
            This argument can be used to specify which sub-modules have the quantization pre-process
            performed on them.
            
            By default when a --quantizer URI is specified, the UNet / Transformer, and all Text Encoders
            are processed. ControlNet models are NOT processed by default.
            
            When using --quantizer, you can use this argument to specify exactly which sub-modules undergo
            quantization.
            
            Accepted values are: "unet", "transformer", "transformer_2",
            "transformer_ref", "text_encoder", "text_encoder_2", "text_encoder_3",
            "image_encoder", "controlnet", "connectors".
            
            Video models also accept the subset that applies to their checkpoint
            (for example Wan MoE "transformer_2" and I2V "image_encoder",
            LTX-2 "connectors", or MiniMax-H3 "transformer_ref").
            MiniMax-H3-Image accepts "transformer" and "text_encoder".
            The VAE is never quantized.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-q2', '--second-model-quantizer',
            action='store', default=None, metavar="QUANTIZER_URI", dest='second_model_quantizer_uri',
            help=f"""
            Global quantization configuration via URI for the secondary model, 
            such as the SDXL Refiner or Stable Cascade decoder. See: --quantizer for syntax examples.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-qm2', '--second-model-quantizer-map', type=_type_quantizer_map,
            nargs='+', action='store', default=None, metavar="SUBMODULE", dest='second_model_quantizer_map',
            help=f"""
            Global quantization map for the secondary model, used with --second-model-quantizer.
            This affects the SDXL Refiner or Stable Cascade decoder, See: --quantizer-map for syntax examples.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sch',
            '--scheduler',
            '--schedulers',
            dest='scheduler_uri',
            action='store', nargs='+', default=None, metavar="SCHEDULER_URI",
            help=f"""Specify a scheduler (sampler) by URI. 
                    
                    NOWRAP!
                    Passing "help" to this argument will print the compatible schedulers for a model without generating any images. 
                    
                    NOWRAP!
                    Passing "helpargs" will yield a help message with a list of overridable arguments for each scheduler and their typical defaults.
                    
                    Arguments listed by "helpargs" can be overridden using the URI syntax typical to other dgenerate URI arguments.
                    
                    For --model-type ltx2 and ltx-video the only accepted scheduler is FlowMatchEulerDiscreteScheduler.
                    URI arguments overlay the checkpoint scheduler config. Other scheduler names are rejected.
                    Omitting this option keeps the checkpoint scheduler.

                    For --model-type kandinsky6-video the accepted names are
                    FlowMatchEulerDiscreteScheduler and PiflowScheduler. A distilled
                    checkpoint ships PiflowScheduler; omitting --scheduler keeps it.
                    For --model-type minimax-h3-video the only accepted scheduler is
                    MiniMaxH3Scheduler. URI arguments overlay the checkpoint video
                    scheduler (shift 12). --second-model-scheduler overlays the audio
                    scheduler (shift 3) and does not inherit --scheduler. Other names
                    are rejected. Omitting either option keeps that checkpoint scheduler.
                    
                    For --model-type flux3 the only accepted scheduler is
                    FlowMatchEulerDiscreteScheduler. URI arguments overlay the
                    checkpoint scheduler. Other names are rejected. Omitting this
                    option keeps the checkpoint scheduler.

                    For --model-type minimax-h3-image the only accepted scheduler is
                    MiniMaxH3Scheduler. URI arguments overlay the checkpoint scheduler.
                    The six-step sigma grid stays fixed. Other names are rejected.
                    
                    You may pass multiple scheduler URIs to this argument, each URI will be tried in turn.
                    """
        )
    )

    actions.append(
        parser.add_argument(
            '-sch2',
            '--second-model-scheduler',
            '--second-model-schedulers',
            dest='second_model_scheduler_uri',
            nargs='+', action='store', default=None, metavar="SCHEDULER_URI",
            help="""Specify a scheduler (sampler) by URI for the SDXL Refiner or Stable Cascade Decoder pass.
                 For --model-type minimax-h3-video this overlays the audio scheduler instead.
                 Operates the exact same way as --scheduler including the "help" option. Passing 'helpargs' will 
                 yield a help message with a list of overridable arguments for each scheduler and their 
                 typical defaults. Defaults to the value of --scheduler for the refiner and decoder.
                 minimax-h3-video does not inherit --scheduler; omitting this keeps audio shift 3.
                 
                 You may pass multiple scheduler URIs to this argument, each URI will be tried in turn.
                 """
        )
    )

    actions.append(
        parser.add_argument(
            '-fu', '--freeu-params',
            default=None,
            nargs='+',
            dest='freeu_params',
            metavar='CSV_FLOAT',
            type=_type_freeu_params,
            help=f"""FreeU is a technique for improving image quality by re-balancing the contributions from 
                     the UNet's skip connections and backbone feature maps.
                     
                     This can be used with no cost to performance, to potentially improve image quality.
                     
                     This argument can be used to specify the FreeU parameters: s1, s2, b1, and b2 in that order.
                     
                     It accepts CSV, for example: --freeu-params "0.9,0.2,1.1,1.2"
                     
                     If you supply multiple CSV strings, they will be tried in turn.
                     
                     This argument only applies to model types that utilize a UNet.
                     Supported --model-type values: {_textprocessing.oxford_comma(_pipelinewrapper.FREEU_MODEL_TYPES, "and")}.
                     
                     See: https://huggingface.co/docs/diffusers/main/en/using-diffusers/freeu
                     
                     And: https://github.com/ChenyangSi/FreeU
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-hd', '--hi-diffusion',
            action='store_true', default=False, dest='hi_diffusion',
            help=f"""Activate HiDiffusion for the primary model? 
            
                     This can increase the resolution at which the model can
                     output images while retaining quality with no overhead, and 
                     possibly improved performance.
                     
                     NOWRAP!
                     See: https://github.com/megvii-research/HiDiffusion
                     
                     This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.HI_DIFFUSION_MODEL_TYPES, "and")}.
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-hdnw',
            '--hi-diffusion-no-win-attn',
            action='store_true', default=False, dest='hi_diffusion_no_win_attn',
            help=f"""Disable window attention when using HiDiffusion for the primary model?
            
                     This disables the MSW-MSA (Modified Shifted Window Multi-Head Self-Attention) component of HiDiffusion.
                     
                     NOWRAP!
                     See: https://github.com/megvii-research/HiDiffusion
                     
                     This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.HI_DIFFUSION_MODEL_TYPES, "and")}.
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-hdnr',
            '--hi-diffusion-no-raunet',
            action='store_true', default=False, dest='hi_diffusion_no_raunet',
            help=f"""Disable RAU-Net when using HiDiffusion for the primary model?
            
                     This disables the Resolution-Aware U-Net component of HiDiffusion.
                     
                     NOWRAP!
                     See: https://github.com/megvii-research/HiDiffusion
                     
                     This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.HI_DIFFUSION_MODEL_TYPES, "and")}.
                     """
        )
    )

    # SADA (Stability-guided Adaptive Diffusion Acceleration) arguments
    actions.append(
        parser.add_argument(
            '-sda',
            '--sada',
            action='store_true', default=False, dest='sada',
            help=f"""Enable SADA (Stability-guided Adaptive Diffusion Acceleration) with model-specific default parameters for the primary model.
            
            
            This is equivalent to setting all SADA parameters to their model-specific default values:
            
            NOWRAP!
            - SD/SD2: 
                * --sada-max-downsamples 1 
                * --sada-sxs 3 
                * --sada-sys 3 
                * --sada-lagrange-terms 4 
                * --sada-lagrange-ints 4 
                * --sada-lagrange-steps 24 
                * --sada-max-fixes 5120
            - SDXL/Kolors: 
                * --sada-max-downsamples 2 
                * --sada-sxs 3 
                * --sada-sys 3 
                * --sada-lagrange-terms 4 
                * --sada-lagrange-ints 4 
                * --sada-lagrange-steps 24 
                * --sada-max-fixes 10240
            - Flux: 
                * --sada-max-downsamples 0 
                * --sada-lagrange-terms 3 
                * --sada-lagrange-ints 4 
                * --sada-lagrange-steps 20 
                * --sada-max-fixes 0
            
            NOWRAP!
            See: https://github.com/Ting-Justin-Jiang/sada-icml
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            SADA is not compatible with HiDiffusion, DeepCache, TeaCache, Spectrum,
            DyPE, Cache-DiT, or RegionE.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdmd',
            '--sada-max-downsamples',
            metavar='INTEGER',
            nargs='+', dest='sada_max_downsamples', type=_type_sada_max_downsamples,
            help=f"""SADA maximum downsample factors for the primary model.
            
            Controls the maximum downsample factor in the SADA algorithm. 
            Lower values can improve quality but may reduce speedup.
            
            
            Model-specific defaults:
            
            NOWRAP!
            - SD/SD2: 1
            - SDXL/Kolors: 2
            - Flux: 0
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdsx',
            '--sada-sxs',
            metavar='INTEGER',
            nargs='+', dest='sada_sxs', type=_type_sada_sxs,
            help=f"""SADA spatial downsample factors X for the primary model.
            
            Controls the spatial downsample factor in the X dimension.
            Higher values can increase speedup but may affect quality.
            
            
            Model-specific defaults:
            
            NOWRAP!
            - SD/SD2: 3
            - SDXL/Kolors: 3
            - Flux: 0 (not used)
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdsy',
            '--sada-sys',
            metavar='INTEGER',
            nargs='+', dest='sada_sys', type=_type_sada_sys,
            help=f"""SADA spatial downsample factors Y for the primary model.
            
            Controls the spatial downsample factor in the Y dimension.
            Higher values can increase speedup but may affect quality.
            
            
            Model-specific defaults:
            
            NOWRAP!
            - SD/SD2: 3
            - SDXL/Kolors: 3
            - Flux: 0 (not used)
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdar',
            '--sada-acc-ranges',
            metavar='START,END',
            nargs='+', dest='sada_acc_ranges', type=_type_sada_acc_ranges,
            help=f"""SADA acceleration range start / end steps for the primary model.
            
            Defines the start / end step for SADA acceleration. 
            
            Starting step must be at least 3 as SADA leverages third-order dynamics.
            
            On a 50-step run this is "10,47" (steps 10 through 46). A shorter run
            keeps the same head and tail. Omitted until --inference-steps is known.
            
            Supply ranges as comma separated values, for example: --sada-acc-ranges "10,47" "12,40"
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdlt',
            '--sada-lagrange-terms',
            metavar='INTEGER',
            nargs='+', dest='sada_lagrange_terms', type=_type_sada_lagrange_terms,
            help=f"""SADA Lagrangian interpolation terms for the primary model.
            
            Number of terms to use in Lagrangian interpolation. 
            Set to 0 to disable Lagrangian interpolation.
            A nonzero value also requires --sada-lagrange-ints and --sada-lagrange-steps.
            
            Model-specific defaults:
            
            NOWRAP!
            - SD/SD2: 4
            - SDXL/Kolors: 4
            - Flux: 3
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdli',
            '--sada-lagrange-ints',
            metavar='INTEGER',
            nargs='+', dest='sada_lagrange_ints', type=_type_sada_lagrange_ints,
            help=f"""SADA Lagrangian interpolation intervals for the primary model.
            
            Interval for Lagrangian interpolation. Must be compatible with 
            sada-lagrange-steps (lagrange-step %% lagrange-int == 0).
            
            Model-specific defaults:
            
            NOWRAP!
            - SD/SD2: 4
            - SDXL/Kolors: 4
            - Flux: 4
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdls',
            '--sada-lagrange-steps',
            metavar='INTEGER',
            nargs='+', dest='sada_lagrange_steps', type=_type_sada_lagrange_steps,
            help=f"""SADA Lagrangian interpolation steps for the primary model.
            
            Step value for Lagrangian interpolation. Must be compatible with 
            sada-lagrange-ints (lagrange-step %% lagrange-int == 0).
            
            Model-specific defaults:
            
            NOWRAP!
            - SD/SD2: 24
            - SDXL/Kolors: 24
            - Flux: 20
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdmf',
            '--sada-max-fixes',
            metavar='INTEGER',
            nargs='+', dest='sada_max_fixes', type=_type_sada_max_fixes,
            help=f"""SADA maximum fixed memories for the primary model.
            
            Maximum amount of fixed memory to use in SADA optimization.
            
           
            Model-specific defaults:
            
             NOWRAP!
            - SD/SD2: 5120 (5 * 1024)
            - SDXL/Kolors: 10240 (10 * 1024)
            - Flux: 0
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-sdmi',
            '--sada-max-intervals',
            metavar='INTEGER',
            nargs='+', dest='sada_max_intervals', type=_type_sada_max_intervals,
            help=f"""SADA maximum intervals for optimization for the primary model.
            
            Maximum interval between optimizations in the SADA algorithm.
            
            Defaults to 4.
            
            Supplying any SADA parameter implies that SADA is enabled.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SADA_MODEL_TYPES, "and")}.
            
            Each value supplied will be tried in turn.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-rfu', '--sdxl-refiner-freeu-params',
            default=None,
            nargs='+',
            dest='sdxl_refiner_freeu_params',
            metavar='CSV_FLOAT',
            type=_type_freeu_params,
            help=f"""FreeU parameters for the SDXL refiner, see: --freeu-params"""
        )
    )

    actions.append(
        parser.add_argument(
            '-dc', '--deep-cache',
            action='store_true', default=False, dest='deep_cache',
            help=f"""Activate DeepCache for the main model?

                  DeepCache caches intermediate UNet block outputs to speed up
                  the diffusion process. Recommended for higher inference steps.
                  
                  NOWRAP!
                  See: https://github.com/horseee/DeepCache
                  
                  This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.DEEP_CACHE_MODEL_TYPES, "and")}.
                  """
        )
    )

    actions.append(
        parser.add_argument(
            '-dci', '--deep-cache-intervals',
            metavar='INTEGER',
            nargs='+', dest='deep_cache_intervals', type=_type_deep_cache_interval,
            help=f"""Cache interval for DeepCache for the main model.
            
            Controls how often the cache is refreshed during the diffusion
            process. A full pass runs once every this many steps, and the steps
            in between reuse the cache. Higher values are faster but can reduce
            image quality.
            
            This value must be greater than zero.
            
            Each value supplied will be tried in turn.
            
            Supplying any values implies --deep-cache.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.DEEP_CACHE_MODEL_TYPES, "and")}.
            
            (default: 5)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-dcb', '--deep-cache-branch-ids',
            metavar='INTEGER',
            nargs='+', dest='deep_cache_branch_ids', type=_type_deep_cache_branch_id,
            help=f"""Branch ID for DeepCache for the main model.
            
            Controls which branches of the UNet attention blocks the caching
            is applied to. Advanced usage only.
            
            This value must be greater than or equal to 0.
            
            Each value supplied will be tried in turn.
            
            Supplying any values implies --deep-cache.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.DEEP_CACHE_MODEL_TYPES, "and")}.
            
            (default: 1)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rdc', '--sdxl-refiner-deep-cache',
            action='store_true', default=None, dest='sdxl_refiner_deep_cache',
            help=f"""Activate DeepCache for the SDXL Refiner?
            
                  See: --deep-cache
                  
                  This is supported for Stable Diffusion XL and Kolors based models.
                  """
        )
    )

    actions.append(
        parser.add_argument(
            '-rdci', '--sdxl-refiner-deep-cache-intervals',
            metavar='INTEGER',
            nargs='+', dest='sdxl_refiner_deep_cache_intervals', type=_type_deep_cache_interval,
            help="""Cache interval for DeepCache for the SDXL Refiner.
            
            Controls how often the cache is refreshed during the diffusion
            process. A full pass runs once every this many steps, and the steps
            in between reuse the cache. Higher values are faster but can reduce
            image quality.
            
            This value must be greater than zero.
            
            Each value supplied will be tried in turn.
            
            Supplying any values implies --sdxl-refiner-deep-cache.
            
            This is supported for Stable Diffusion XL and Kolors based models.
            
            (default: 5)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rdcb', '--sdxl-refiner-deep-cache-branch-ids',
            metavar='INTEGER',
            nargs='+', dest='sdxl_refiner_deep_cache_branch_ids', type=_type_deep_cache_branch_id,
            help="""Branch ID for DeepCache for the SDXL Refiner.
            
            Controls which branches of the UNet attention blocks the caching
            is applied to. Advanced usage only.
            
            This value must be greater than or equal to 0.
            
            Each value supplied will be tried in turn.
            
            Supplying any values implies --sdxl-refiner-deep-cache.
            
            This is supported for Stable Diffusion XL and Kolors based models.
            
            (default: 1)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-tc', '--tea-cache',
            action='store_true', default=False, dest='tea_cache',
            help=f"""Activate TeaCache for the primary model?
    
                     This is supported for Flux. TeaCache uses a novel caching mechanism 
                     in the forward pass of the flux transformer to reduce the amount of
                     computation needed to generate an image, this can speed up inference
                     with small amounts of quality loss.
                     
                     NOWRAP!
                     See: https://github.com/ali-vilab/TeaCache
                     
                     Also see: --tea-cache-rel-l1-thresholds
                     
                     This is supported for: --model-type {_textprocessing.oxford_comma(_pipelinewrapper.TEA_CACHE_MODEL_TYPES, "and")}.
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-cd',
            '--cache-dit',
            action='store_true', default=False, dest='cache_dit',
            help=f"""Enable Cache-DiT's default training-free cache acceleration for supported Diffusers DiT pipelines.

                     Cache-DiT's default cache settings are used.
                     This option cannot be combined with --tea-cache, --spectrum, --sada, --ras, --dype, or --regione.

                     This is supported for: --model-type {_textprocessing.oxford_comma(_pipelinewrapper.CACHE_DIT_MODEL_TYPES, "and")}.

                     NOWRAP!
                     See: https://cache-dit.readthedocs.io/en/latest/
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-dy',
            '--dype',
            action='store_true', default=False, dest='dype',
            help=f"""Enable DyPE's positional scaling methods for supported transformer pipelines.

                     Flux.1 and Qwen-Image use the upstream architectures. Flux Fill/Kontext,
                     Qwen Edit/Layered, Flux.2, FLUX.3, Z-Image, Krea 2, Wan,
                     HunyuanVideo 1.5, Motif-Video, and Kandinsky 6
                     are experimental adapters. FLUX.3 uses the Flux.2 position-id
                     contract. Kandinsky 6 scales height and width and leaves the
                     time axis on the checkpoint table.
                     Defaults to a model-specific reference resolution. See
                     --dype-methods to choose position encoding methods,
                     --dype-base-resolutions to override the reference resolution,
                     --dype-mscales to control YARN's attention magnitude scale, and
                     --dype-axis-scalings to control scaling of non-square images.
                     This option cannot be combined with --cache-dit, --tea-cache,
                     --spectrum, --sada, or --regione, because those features reuse or skip
                     denoiser work from an earlier step.

                     This is supported for: --model-type {_textprocessing.oxford_comma(_pipelinewrapper.DYPE_MODEL_TYPES, "and")}.

                     NOWRAP!
                     See: https://github.com/guyyariv/DyPE
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-dym',
            '--dype-methods', metavar='METHOD', nargs='+',
            choices=_pipelinewrapper.constants.DYPE_METHODS,
            default=None, dest='dype_methods',
            help="""Position encoding methods for DyPE, tried in turn as a combinatoric factor.

                     yarn applies timestep-aware YARN interpolation (default); ntk applies
                     timestep-aware NTK scaling; base keeps the model's original RoPE frequencies.
                     Supplying this option implies --dype.

                     NOWRAP!
                     See: https://github.com/guyyariv/DyPE
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-dybr',
            '--dype-base-resolutions', metavar='PIXELS', nargs='+',
            type=_type_positive_int, default=None, dest='dype_base_resolutions',
            help="""Reference long-side resolution in pixels for DyPE's positional scaling.

                     Defaults to 1024 for Flux/Flux.2/FLUX.3/Z-Image/Krea 2, 1328 for Qwen-Image,
                     864 for Kandinsky 6, 832 for Wan and Motif-Video, and 640 for
                     HunyuanVideo 1.5. Values are tried in turn and must be at least
                     16 pixels. Supplying this option implies --dype.

                     This option is supported for Flux.1, Flux Fill/Kontext, Qwen-Image,
                     Qwen Edit/Layered, Flux.2, FLUX.3, Z-Image, Krea 2, Wan,
                     HunyuanVideo 1.5, Motif-Video, and Kandinsky 6.

                     NOWRAP!
                     See: https://github.com/guyyariv/DyPE
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-dyms',
            '--dype-mscales', metavar='MODE', nargs='+',
            choices=_pipelinewrapper.constants.DYPE_MSCALES,
            default=None, dest='dype_mscales',
            help="""YARN attention magnitude scale modes for DyPE, tried in turn as a combinatoric factor.

                     constant applies upstream DyPE's fixed scale (default); decay fades the
                     scale out as denoising progresses so the final steps run unscaled; off
                     disables it. Only the yarn method applies this scale. Use decay or off
                     if yarn produces a fine repeating texture, as seen with FLUX.1-dev.
                     Supplying this option implies --dype.

                     NOWRAP!
                     See: https://github.com/wildminder/ComfyUI-DyPE
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-dyax',
            '--dype-axis-scalings', metavar='MODE', nargs='+',
            choices=_pipelinewrapper.constants.DYPE_AXIS_SCALINGS,
            default=None, dest='dype_axis_scalings',
            help="""Spatial axis scaling modes for DyPE on non-square images, tried in turn as a combinatoric factor.

                     shared (default) computes the NTK frequency base, NTK factor, and YARN magnitude
                     scale once from the larger axis ratio and applies them to both axes, while YARN's
                     linear interpolation stays per-axis, as ComfyUI-DyPE does. independent scales each
                     spatial axis by its own ratio to the base resolution, as upstream DyPE does, so a
                     short side at or below the base resolution is left unscaled. Square images produce
                     identical output in both modes. Wan already scales both axes by the long side and
                     ignores this option.
                     Supplying this option implies --dype.

                     NOWRAP!
                     See: https://github.com/wildminder/ComfyUI-DyPE
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-cdc',
            '--cache-dit-config', metavar='FILE', default=None, dest='cache_dit_config',
            help=f"""Cache-DiT YAML settings for cache policies, parallelism, quantization, attention,
                     and layerwise offload. Supplying this option also enables Cache-DiT.

                     The file uses Cache-DiT's native YAML sections. Layerwise offload is configured
                     as a mapping from pipeline component names to Cache-DiT layerwise_offload options.
                     Supported --model-type values: {_textprocessing.oxford_comma(_pipelinewrapper.CACHE_DIT_MODEL_TYPES, "and")}.
                     See: https://cache-dit.readthedocs.io/en/latest/user_guide/LOAD_CONFIGS/
                     Layerwise offload: https://cache-dit.readthedocs.io/en/latest/user_guide/OFFLOAD/
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-tcr', '--tea-cache-rel-l1-thresholds', metavar='FLOAT',
            nargs='*', type=_type_tea_cache_rel_l1_thresh, default=None, dest='tea_cache_rel_l1_thresholds',
            help=f"""TeaCache relative L1 thresholds to try when --tea-cache is enabled.
            
                     This should be one or more float values between 0.0 and 1.0, each value will be tried in turn.
    
                     Higher values mean more speedup.
                    
                     Defaults to 0.6 (2.0x speedup). 0.25 for 1.5x speedup, 0.4 for 1.8x speedup, 
                     0.6 for 2.0x speedup, 0.8 for 2.25x speedup
                     
                     NOWRAP!
                     See: https://github.com/ali-vilab/TeaCache
                     
                     Supplying any values implies --tea-cache.
                    
                     This is supported for: --model-type {_textprocessing.oxford_comma(_pipelinewrapper.TEA_CACHE_MODEL_TYPES, "and")}.
                     
                     (default: 0.6)
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-spc',
            '--spectrum',
            action='store_true', default=False, dest='spectrum',
            help=f"""Activate Spectrum for the primary model?

                     Spectrum forecasts denoiser block outputs with Chebyshev
                     polynomials and skips those blocks on later steps. Embeddings
                     and the final projection still run. This speeds up sampling
                     and can soften fine detail.

                     NOWRAP!
                     See: https://github.com/hanjq17/Spectrum

                     The paper's moderate schedule is a {_pipelinewrapper.constants.DEFAULT_SPECTRUM_WINDOW_SIZE:g} step
                     window, flex {_pipelinewrapper.constants.DEFAULT_SPECTRUM_FLEX_WINDOW:g}, and blend
                     {_pipelinewrapper.constants.DEFAULT_SPECTRUM_WEIGHT:g}.
                     ``--spectrum-flex-windows 3`` is the aggressive schedule.
                     Qwen-Image edit drifts more than text-to-image; raise
                     ``--spectrum-warmup-steps`` or lower the flex window there.
                     When warmup and flex are omitted they follow the step count:
                     50 or more uses warmup 5 and flex 0.75, shorter runs hold flex
                     at 0, and classifier-free guidance above 1 also holds flex at 0.
                     The step text shows auto until that step count or guidance is known.

                     This is supported for: --model-type {_textprocessing.oxford_comma(_pipelinewrapper.SPECTRUM_MODEL_TYPES, "and")}.
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-spcw',
            '--spectrum-weights', metavar='FLOAT',
            nargs='*', type=_type_unit_float, default=None, dest='spectrum_weights',
            help=f"""Spectrum Chebyshev blend weights to try when --spectrum is enabled.

                     1 uses only the Chebyshev forecast. 0 uses only the last-step
                     Taylor step. Each value is tried in turn.

                     Supplying any values implies --spectrum.

                     (default: {_pipelinewrapper.constants.DEFAULT_SPECTRUM_WEIGHT:g})
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-spco',
            '--spectrum-orders', metavar='INT',
            nargs='*', type=_type_spectrum_order, default=None, dest='spectrum_orders',
            help=f"""Spectrum Chebyshev polynomial counts to try when --spectrum is enabled.

                     This is M in the paper, the highest polynomial after T_0.
                     Each value is tried in turn.

                     Supplying any values implies --spectrum.

                     (default: {_pipelinewrapper.constants.DEFAULT_SPECTRUM_ORDER})
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-spcl',
            '--spectrum-lambdas', metavar='FLOAT',
            nargs='*', type=_type_non_negative_float, default=None, dest='spectrum_lambdas',
            help=f"""Spectrum ridge penalties to try when --spectrum is enabled.

                     Each value is tried in turn.

                     Supplying any values implies --spectrum.

                     (default: {_pipelinewrapper.constants.DEFAULT_SPECTRUM_LAMBDA:g})
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-spcu',
            '--spectrum-warmup-steps', metavar='INT',
            nargs='*', type=_type_non_negative_integer, default=None, dest='spectrum_warmup_steps',
            help=f"""Leading full denoiser passes before Spectrum may predict a step.

                     Each value is tried in turn. The paper uses 5 with 50 inference
                     steps. When omitted, 50 or more steps use 5, 9 to 49 steps use 4,
                     5 to 8 steps use 2, and 4 or fewer stay on a real pass every step.
                     Omitted values show as auto until the step count is known.

                     Supplying any values implies --spectrum.

                     (default: chosen from the step count)
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-spcws',
            '--spectrum-window-sizes', metavar='FLOAT',
            nargs='*', type=_type_spectrum_window, default=None, dest='spectrum_window_sizes',
            help=f"""Initial Spectrum skip intervals to try when --spectrum is enabled.

                     2 predicts every other eligible step. Values below 2 do not skip.
                     The interval grows by --spectrum-flex-windows after each full pass.
                     Each value is tried in turn.

                     Supplying any values implies --spectrum.

                     (default: {_pipelinewrapper.constants.DEFAULT_SPECTRUM_WINDOW_SIZE:g})
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-spcf',
            '--spectrum-flex-windows', metavar='FLOAT',
            nargs='*', type=_type_non_negative_float, default=None, dest='spectrum_flex_windows',
            help=f"""Amounts added to the Spectrum skip interval after each full pass.

                     0 keeps the interval fixed. 0.75 is the paper's moderate schedule
                     and 3 is the aggressive one. When omitted, flex is 0.75 at 50 or
                     more steps and 0 on a shorter run or when classifier-free guidance
                     is above 1. Omitted values show as auto until that is known.
                     Each value is tried in turn.

                     Supplying any values implies --spectrum.

                     (default: chosen from the step count and guidance)
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-rgn',
            '--regione',
            action='store_true', default=False, dest='regione',
            help=f"""Enable RegionE region-aware acceleration for instruction editing?

            RegionE skips redundant denoising on unchanged image regions.
            Omitting --inference-steps uses 28. Any other step count is changed
            to 28 with a warning.
            Provide --image-seeds.

            NOWRAP!
            See: https://github.com/Peyton-Chen/RegionE

            This is supported for: --model-type {_textprocessing.oxford_comma(_pipelinewrapper.REGIONE_MODEL_TYPES, "and")}.
            Not supported with inpaint masks, adetailer, TeaCache, Cache-DiT,
            Spectrum, DyPE, SADA, RAS, model CPU offload, or group offload.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-rgnw',
            '--regione-warmup-steps', metavar='INT',
            nargs='*', type=_type_non_negative_integer, default=None, dest='regione_warmup_steps',
            help="""RegionE warmup steps to try when --regione is enabled.

            Each value is tried in turn. Unset values use pipeline presets.

            Supplying any values implies --regione.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-rgnp',
            '--regione-post-steps', metavar='INT',
            nargs='*', type=_type_non_negative_integer, default=None, dest='regione_post_steps',
            help="""RegionE trailing full denoising steps to try when --regione is enabled.

            Supplying any values implies --regione.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-rgnr',
            '--regione-refresh-steps', metavar='INT',
            nargs='*', type=_type_non_negative_integer, default=None, dest='regione_refresh_steps',
            help="""RegionE mask refresh steps to try when --regione is enabled.

            Supplying any values implies --regione.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-rgnt',
            '--regione-thresholds', metavar='FLOAT',
            nargs='*', type=_type_unit_float, default=None, dest='regione_thresholds',
            help="""RegionE region partition thresholds to try when --regione is enabled.

            Each value is tried in turn and should be between 0 and 1.

            Supplying any values implies --regione.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-rgnc',
            '--regione-cache-thresholds', metavar='FLOAT',
            nargs='*', type=_type_non_negative_float, default=None, dest='regione_cache_thresholds',
            help="""RegionE velocity-decay cache thresholds to try when --regione is enabled.

            Supplying any values implies --regione.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-rgne',
            '--regione-erosion-dilation',
            action='store_true', dest='regione_erosion_dilation', default=None,
            help="""Morphologically erode/dilate the RegionE region mask.

            Supplying this flag implies --regione.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-rgnn',
            '--regione-no-erosion-dilation',
            action='store_false', dest='regione_erosion_dilation',
            help="""Disable RegionE mask erosion/dilation.

            Supplying this flag implies --regione.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-ra', '--ras',
            action='store_true', default=False, dest='ras',
            help=f"""Activate RAS (Region-Adaptive Sampling) for the primary model?
            
                     This can increase inference speed with SD3.
                    
                     NOWRAP!
                     See: https://github.com/microsoft/ras
                    
                     This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-rif', '--ras-index-fusion',
            action='store_true', dest='ras_index_fusion', default=None,
            help=f"""Enable index fusion in RAS (Region-Adaptive Sampling) for the primary model?

            This can improve attention computation in RAS for SD3 models.
            
            Supplying this flag implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")} (but not for SD3.5 models)."""
        )
    )

    actions.append(
        parser.add_argument(
            '-rsr', '--ras-sample-ratios',
            metavar='FLOAT',
            nargs='+', dest='ras_sample_ratios', type=_type_ras_sample_ratio,
            help=f"""Average sample ratios for each RAS step.

            For instance, setting this to 0.5 on a sequence of 4096 tokens will result in
            the noise of 2048 tokens on average being updated during each RAS step.

            Must be greater than 0.0 and at most 1.0
            
            Each value will be tried in turn.
            
            Supplying any values implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.

            (default: 0.5)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rhr', '--ras-high-ratios',
            metavar='FLOAT',
            nargs='+', dest='ras_high_ratios', type=_type_ras_high_ratio,
            help=f"""Ratios of high value tokens to be cached in RAS.

            Based on the metric selected, the ratio of the high value chosen to be cached.

            Must be between 0.0 and 1.0 (inclusive) to balance the sample
            ratio between the main subject and the background.
            
            Each value will be tried in turn.
            
            Supplying any values implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.

            (default: 1.0)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rss', '--ras-starvation-scales',
            metavar='FLOAT',
            nargs='+', dest='ras_starvation_scales', type=_type_ras_starvation_scale,
            help=f"""Starvation scales for RAS patch selection.

            RAS tracks how often a token is dropped and incorporates this count as a scaling
            factor in the metric for selecting tokens. This scale factor prevents excessive blurring
            or noise in the final generated image.

            Larger scaling factor will result in more uniform sampling.

            Must be between 0.0 and 1.0 (inclusive)
            
            Each value will be tried in turn.
            
            Supplying any values implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.

            (default: 0.1)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rer', '--ras-error-reset-steps',
            metavar='CSV_INT',
            nargs='+', dest='ras_error_reset_steps', type=_type_ras_error_reset_steps,
            help=f"""Dense sampling steps to reset accumulated error in RAS.

            The dense sampling steps inserted between the RAS steps to reset the accumulated error.
            Each argument should be either a single integer or a comma-separated list of integers, 
            e.g. 12 or "12,22".
            
            Multiple values or comma-separated lists can be provided, and each will be tried in turn.
            
            NOWRAP!
            Example: --ras-error-reset-steps 12 "5,10,15"
            
            Supplying any values implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.

            (default: "12,22")"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rme', '--ras-metrics',
            metavar='RAS_METRIC',
            nargs='+', dest='ras_metrics', type=_type_ras_metric,
            help=f"""Metrics to try for RAS (Region-Adaptive Sampling).
            
            This controls how RAS measures the importance of tokens for caching.
            Valid values are "std" (standard deviation) or "l2norm" (L2 norm).
            
            Each value will be tried in turn.
            
            Supplying any values implies --ras.
            
            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.
            
            (default: "std")"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rst', '--ras-start-steps',
            metavar='INTEGER',
            nargs='+', dest='ras_start_steps', type=_type_ras_start_steps,
            help=f"""Starting steps to try for RAS (Region-Adaptive Sampling).

            This controls when RAS begins applying its sampling strategy. 
            Must be greater than or equal to 1.
            
            Each value will be tried in turn.
            
            Supplying any values implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.

            (default: 4)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-res', '--ras-end-steps',
            metavar='INTEGER',
            nargs='+', dest='ras_end_steps', type=_type_ras_end_steps,
            help=f"""Ending steps to try for RAS (Region-Adaptive Sampling).

            This controls when RAS stops applying its sampling strategy.
            Must be greater than or equal to 1.
            
            Each value will be tried in turn.
            
            Supplying any values implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.

            (default: --inference-steps)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rsn', '--ras-skip-num-steps',
            metavar='INTEGER',
            nargs='+', dest='ras_skip_num_steps', type=_type_ras_skip_num_step,
            help=f"""Skip steps for RAS (Region-Adaptive Sampling).

            This controls how many tokens the skipped token count changes by at each change.
            
            The actual number of tokens skipped will be rounded down to the nearest multiple of 64
            to ensure efficient memory access patterns for attention computation.
            
            When used with --ras-skip-num-step-lengths greater than 0, this value will determine
            how the number of skipped tokens changes over time. Positive values will increase
            the number of skipped tokens over time, while negative values will decrease it.
            
            Each value will be tried in turn.
            
            Supplying any values implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.

            (default: 0)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rsl', '--ras-skip-num-step-lengths',
            metavar='INTEGER',
            nargs='+', dest='ras_skip_num_step_lengths', type=_type_ras_skip_num_step_length,
            help=f"""Skip step lengths for RAS (Region-Adaptive Sampling).

            This controls how many steps each skipped token count is held for.
            Must be greater than or equal to 0.
            
            When set to 0, static dropping is used where the number of skipped tokens remains
            constant throughout the generation process.
            
            When greater than 0, dynamic dropping is enabled where the number of skipped tokens
            varies over time based on --ras-skip-num-steps. The number of skipped tokens changes
            every --ras-skip-num-step-lengths steps.
            
            Each value will be tried in turn.
            
            Supplying any values implies --ras.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.RAS_MODEL_TYPES, "and")}.

            (default: 0)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-pag', '--pag', action='store_true', default=False,
            help=f"""Use perturbed attention guidance for the main model with default scale values.

            This is supported for --model-type {_textprocessing.oxford_comma(_pipelinewrapper.PAG_MODEL_TYPES, "and")} for most use cases; Kolors is limited to txt2img."""
        )
    )

    actions.append(
        parser.add_argument(
            '-pags', '--pag-scales', nargs='+', action='store',
            type=_type_guidance_scale, default=None, metavar="FLOAT",
            help=f"""One or more perturbed attention guidance scales to try.
            Specifying values enables PAG for the main model.
            (default: [3.0])"""
        )
    )

    actions.append(
        parser.add_argument(
            '-pagas', '--pag-adaptive-scales', nargs='+', action='store',
            type=_type_guidance_scale, default=None, metavar="FLOAT",
            help=f"""One or more adaptive perturbed attention guidance scales to try.
            Specifying values enables PAG for the main model.
            (default: [0.0])"""
        )
    )

    actions.append(
        parser.add_argument(
            '-pagl', '--pag-applied-layers', nargs='+', action='store',
            type=_type_pag_applied_layers, default=None, metavar='LAYERS',
            help="""Attention layers perturbed by PAG on the main model.

            One value is a comma-separated list of layer names applied together,
            for example "mid", "blocks.13", or "mid,blocks.13". Several values
            are tried in turn. Layer names are matched by the diffusers PAG
            pipeline and depend on the model architecture. Specifying values
            enables PAG for the main model.

            When omitted, the pipeline default is used: "mid" for SD and SDXL,
            "blocks.1" for SD3."""
        )
    )

    actions.append(
        parser.add_argument(
            '-rpag', '--sdxl-refiner-pag', action='store_true', default=None,
            help=f"""Use perturbed attention guidance in the SDXL refiner? 
            This is supported for --model-type sdxl for most use cases.
            This enables PAG for the SDXL refiner model using default scale
            values."""
        )
    )

    actions.append(
        parser.add_argument(
            '-rpags', '--sdxl-refiner-pag-scales', nargs='+', action='store',
            type=_type_guidance_scale, default=None, metavar="FLOAT",
            help=f"""One or more perturbed attention guidance scales to try
            with the SDXL refiner pass. Specifying values enables PAG for the refiner.
            (default: [3.0])"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rpagas', '--sdxl-refiner-pag-adaptive-scales', nargs='+', action='store',
            type=_type_guidance_scale, default=None, metavar="FLOAT",
            help=f"""One or more adaptive perturbed attention guidance scales to try
            with the SDXL refiner pass. Specifying values enables PAG for the refiner.
            (default: [0.0])"""
        )
    )

    actions.append(
        parser.add_argument(
            '-rpagl', '--sdxl-refiner-pag-applied-layers', nargs='+', action='store',
            type=_type_pag_applied_layers, default=None, metavar='LAYERS',
            help="""Attention layers perturbed by PAG on the SDXL refiner.

            One value is a comma-separated list of layer names applied together,
            for example "mid" or "mid,down_blocks.2". Several values are tried
            in turn. Specifying values enables PAG for the refiner.

            When omitted, the refiner pipeline default "mid" is used.
            This does not follow --pag-applied-layers; the refiner is a
            separate pipeline."""
        )
    )

    _model_offload_group = parser.add_mutually_exclusive_group()

    actions.append(
        _model_offload_group.add_argument(
            '-mqo', '--model-sequential-offload', action='store_true', default=False,
            help="""Force sequential model offloading for the main pipeline, this may drastically reduce memory consumption
                    and allow large models to run when they would otherwise not fit in your GPU's VRAM.
                    Inference will be much slower. Mutually exclusive with --model-cpu-offload and --model-group-offload"""
        )
    )

    actions.append(
        _model_offload_group.add_argument(
            '-mco', '--model-cpu-offload', action='store_true', default=False,
            help="""Force model cpu offloading for the main pipeline, this may reduce memory consumption
                    and allow large models to run when they would otherwise not fit in your GPU's VRAM.
                    Inference will be slower. Mutually exclusive with --model-sequential-offload and --model-group-offload"""
        )
    )

    actions.append(
        _model_offload_group.add_argument(
            '-mgo', '--model-group-offload', action='store_true', default=False,
            help="""Offload the main pipeline one layer group at a time. This uses less VRAM than
                    --model-cpu-offload and less time than --model-sequential-offload. Weights stay
                    in CPU memory, and CUDA or XPU overlaps the next layer copy with the current one.
                    BitsAndBytes, SDNQ, and other quantized modules are left where they were loaded.
                    Mutually exclusive with --model-cpu-offload and --model-sequential-offload"""
        )
    )

    actions.append(
        parser.add_argument(
            '-cmp',
            '--torch-compile', nargs='*', action=_TorchCompileAction, default=False,
            type=_type_torch_compile_module, metavar='SUBMODULE',
            help="""Compile repeated denoiser, ControlNet, and VAE blocks. The first use of each
                    waits while the graph builds. A later change of resolution or frame count compiles
                    once more, then reuses that graph. CUDA and XPU need Triton. Quantized modules
                    and models with no repeated blocks stay eager, and dgenerate warns when this
                    option is set and nothing was compiled.

                    With no module names, the UNet or transformer, ControlNet, and the VAE are
                    compiled. Naming modules compiles only those, for example
                    --torch-compile vae text_encoder. Accepted names are: "unet", "transformer",
                    "transformer_2", "controlnet", "vae", "text_encoder", "text_encoder_2",
                    "text_encoder_3", "image_encoder", "prompt_upsampler", "prompt_enhancer",
                    and "connectors".

                    prompt_upsampler and prompt_enhancer are aliases. Either name compiles
                    the FLUX.3 prompt upsampler or the LTX Gemma enhancer, whichever that
                    pipeline has. Text encoders and that upsampler compile their decoder layers.
                    image_encoder is compiled only when named here. The --image-encoder URI
                    has no compile argument.

                    A submodel URI can also set compile=true, which compiles that module
                    even when this option is omitted, and even when the named modules omit it.
                    --unet, --vae, --text-encoders, --control-nets, --transformer, and
                    --prompt-upsampler accept it. A compiled prompt upsampler is still
                    layer-split for the rewrite, so the first generate() can build the graph
                    again. Weights streamed from disk skip this option, including a URI
                    compile=true. Wan-Animate-2 compiles its transformer and VAE blocks on every
                    load and ignores the module names and a URI compile=true.
                    DGENERATE_TORCH_COMPILE=0
                    leaves every model eager, including Wan-Animate-2. TorchDynamo, Inductor, and
                    Triton stay quiet unless -v/--verbose is set. Compile errors still print."""
        )
    )

    _model_offload_group2 = parser.add_mutually_exclusive_group()

    actions.append(
        _model_offload_group2.add_argument(
            '-mqo2', '--second-model-sequential-offload',
            dest='second_model_sequential_offload',
            action='store_true', default=None,
            help="""Force sequential model offloading for the SDXL Refiner or Stable Cascade Decoder pipeline, 
                    this may drastically reduce memory consumption and allow large models to run when they would 
                    otherwise not fit in your GPU's VRAM. Inference will be much slower. 
                    Mutually exclusive with --second-model-cpu-offload and --second-model-group-offload"""
        )
    )

    actions.append(
        _model_offload_group2.add_argument(
            '-mco2', '--second-model-cpu-offload',
            dest='second_model_cpu_offload',
            action='store_true', default=None,
            help="""Force model cpu offloading for the SDXL Refiner or Stable Cascade Decoder pipeline,
                    this may reduce memory consumption and allow large models to run when they would 
                    otherwise not fit in your GPU's VRAM. Inference will be slower. Mutually 
                    exclusive with --second-model-sequential-offload and --second-model-group-offload"""
        )
    )

    actions.append(
        _model_offload_group2.add_argument(
            '-mgo2', '--second-model-group-offload',
            dest='second_model_group_offload',
            action='store_true', default=None,
            help="""Offload the SDXL Refiner or Stable Cascade Decoder pipeline one layer group at a time.
                    Weights stay in CPU memory. Quantized modules are left where they were loaded.
                    Mutually exclusive with --second-model-cpu-offload and --second-model-sequential-offload"""
        )
    )

    actions.append(
        parser.add_argument(
            '-scd',
            '--s-cascade-decoder', action='store', default=None, metavar="MODEL_URI", dest='s_cascade_decoder_uri',
            help=f"""Specify a Stable Cascade (s-cascade) decoder model path using a URI.
                    This should be a Hugging Face repository slug / blob link, path to model file
                    on disk (for example, a .pt, .pth, .bin, .ckpt, or .safetensors file), or model
                    folder containing model files.
                    
                    Optional arguments can be provided after the decoder model specification,
                    these are: "revision", "variant", "subfolder", "weight-name", and "dtype".
                    
                    They can be specified as so in any order, they are not positional:
                    
                    NOWRAP!
                    "huggingface/decoder_model;revision=main;variant=fp16;subfolder=repo_subfolder;dtype=float16".
                    
                    The "revision" argument specifies the model revision to use for the decoder model
                    when loading from Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the decoder model variant and defaults to the value of
                    --variant. When "variant" is specified when loading from a Hugging Face repository or folder,
                    weights will be loaded from "variant" filename, e.g. "pytorch_model.<variant>.safetensors".
                    
                    The "subfolder" argument specifies the decoder model subfolder, if specified
                    when loading from a Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "dtype" argument specifies the Stable Cascade decoder model precision, it defaults to
                    the value of -t/--dtype and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    If you wish to load a weights file directly from disk, the simplest way is: 
                    --s-cascade-decoder "my_decoder.safetensors" or --s-cascade-decoder "my_decoder.safetensors;dtype=float16",
                    all other loading arguments aside from "dtype" are unused in this case and may produce
                    an error message if used.
                    
                    "weight-name" selects one file in a Hugging Face repository or a folder.
                    "subfolder" is the directory that contains that file:
                    --s-cascade-decoder "org/repo;subfolder=folder;weight-name=decoder.safetensors".
                    A blob link still names one file directly:
                    --s-cascade-decoder "https://huggingface.co/UserName/repository-name/blob/main/decoder.safetensors".
                    The "revision" argument may be used with either syntax."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ref',
            '--sdxl-refiner', action='store', default=None, metavar="MODEL_URI", dest='sdxl_refiner_uri',
            help=f"""Specify a Stable Diffusion XL (sdxl) refiner model path using a URI.
                    This should be a Hugging Face repository slug / blob link, path to model file
                    on disk (for example, a .pt, .pth, .bin, .ckpt, or .safetensors file), or model
                    folder containing model files.
                    
                    Optional arguments can be provided after the SDXL refiner model specification,
                    these are: "revision", "variant", "subfolder", "weight-name", and "dtype".
                    
                    They can be specified as so in any order, they are not positional:
                    
                    NOWRAP!
                    "huggingface/refiner_model_xl;revision=main;variant=fp16;subfolder=repo_subfolder;dtype=float16".
                    
                    The "revision" argument specifies the model revision to use for the refiner model
                    when loading from Hugging Face repository, (The Git branch / tag, default is "main").
                    
                    The "variant" argument specifies the SDXL refiner model variant and defaults to the value of
                    --variant. When "variant" is specified when loading from a Hugging Face repository or folder,
                    weights will be loaded from "variant" filename, e.g. "pytorch_model.<variant>.safetensors".
                    
                    The "subfolder" argument specifies the SDXL refiner model subfolder, if specified
                    when loading from a Hugging Face repository or folder, weights from the specified subfolder.
                    
                    The "dtype" argument specifies the SDXL refiner model precision, it defaults to the value of -t/--dtype
                    and should be one of: {_SUPPORTED_DATA_TYPES_PRETTY}.
                    
                    If you wish to load a weights file directly from disk, the simplest way is: 
                    --sdxl-refiner "my_sdxl_refiner.safetensors" or --sdxl-refiner "my_sdxl_refiner.safetensors;dtype=float16",
                    all other loading arguments aside from "dtype" are unused in this case and may produce
                    an error message if used.
                    
                    "weight-name" selects one file in a Hugging Face repository or a folder.
                    "subfolder" is the directory that contains that file:
                    --sdxl-refiner "org/repo;subfolder=folder;weight-name=refiner.safetensors".
                    A blob link still names one file directly:
                    --sdxl-refiner "https://huggingface.co/UserName/repository-name/blob/main/refiner_model.safetensors".
                    The "revision" argument may be used with either syntax."""

        )
    )

    actions.append(
        parser.add_argument(
            '-xle',
            '--sdxl-refiner-edit', action='store_true', default=None,
            help="""Force the SDXL refiner to operate in edit mode instead of cooperative denoising mode
                    as it would normally do for inpainting and ControlNet usage. The main model will perform
                    the full amount of inference steps requested by --inference-steps. The output of the main model
                    will be passed to the refiner model and processed with an image seed strength in img2img mode
                    determined by (1.0 - high-noise-fraction)"""
        )
    )

    # SDXL Main pipeline

    actions.append(
        parser.add_argument(
            '-xt2if',
            '--sdxl-t2i-adapter-factors', nargs='+', action='store', metavar="FLOAT", default=None,
            type=_type_adapter_factor,
            help="""One or more SDXL specific T2I adapter factors to try, this controls the amount of
                    time-steps for which a T2I adapter applies guidance to an image, this is a value between
                    0.0 and 1.0. A value of 0.5 for example indicates that the T2I adapter is only active for
                    half the amount of time-steps it takes to completely render an image."""
        )
    )

    actions.append(
        parser.add_argument(
            '-xla',
            '--sdxl-aesthetic-scores', metavar="FLOAT", action='store', nargs='+', default=[], type=float,
            help="""One or more Stable Diffusion XL (sdxl) "aesthetic-score" micro-conditioning parameters.
                    Used to simulate an aesthetic score of the generated image by influencing the positive text
                    condition. Part of SDXL's micro-conditioning as explained in section 2.2 of
                    [https://huggingface.co/papers/2307.01952]."""
        )
    )

    actions.append(
        parser.add_argument(
            '-xlc',
            '--sdxl-crops-coords-top-left', metavar="COORD", action='store', nargs='+', default=[],
            type=_type_image_coordinate,
            help="""One or more Stable Diffusion XL (sdxl) "crops-coords-top-left" micro-conditioning
                    parameters in the format "0,0". --sdxl-crops-coords-top-left can be used to generate an image that
                    appears to be "cropped" from the position --sdxl-crops-coords-top-left downwards. Favorable,
                    well-centered images are usually achieved by setting --sdxl-crops-coords-top-left to "0,0".
                    Part of SDXL's micro-conditioning as explained in section 2.2 of
                    [https://huggingface.co/papers/2307.01952]."""
        )
    )

    actions.append(
        parser.add_argument(
            '-xlo',
            '--sdxl-original-sizes', dest='sdxl_original_sizes', metavar="SIZE", action='store',
            nargs='+', default=[], type=_type_size,
            help="""One or more Stable Diffusion XL (sdxl) "original-size" micro-conditioning parameters in
                    the format (WIDTH)x(HEIGHT). If not the same as --sdxl-target-sizes the image will appear to be
                    down or up-sampled. --sdxl-original-sizes defaults to --output-size or the size of any input
                    images if not specified. Part of SDXL's micro-conditioning as explained in section 2.2 of
                    [https://huggingface.co/papers/2307.01952]"""
        )
    )

    actions.append(
        parser.add_argument(
            '-xlt',
            '--sdxl-target-sizes', dest='sdxl_target_sizes', metavar="SIZE", action='store',
            nargs='+', default=[], type=_type_size,
            help="""One or more Stable Diffusion XL (sdxl) "target-size" micro-conditioning parameters in
                    the format (WIDTH)x(HEIGHT). For most cases, --sdxl-target-sizes should be set to the desired
                    height and width of the generated image. If not specified it will default to --output-size or
                    the size of any input images. Part of SDXL\'s micro-conditioning as explained in section 2.2 of
                    [https://huggingface.co/papers/2307.01952]"""
        )
    )

    actions.append(
        parser.add_argument(
            '-xlna',
            '--sdxl-negative-aesthetic-scores', metavar="FLOAT", action='store', nargs='+', default=[], type=float,
            help="""One or more Stable Diffusion XL (sdxl) "negative-aesthetic-score" micro-conditioning parameters.
                    Part of SDXL's micro-conditioning as explained in section 2.2 of [https://huggingface.co/papers/2307.01952].
                    Can be used to simulate an aesthetic score of the generated image by influencing the negative text condition."""
        )
    )

    actions.append(
        parser.add_argument(
            '-xlno',
            '--sdxl-negative-original-sizes', metavar="SIZE", action='store', nargs='+', default=[], type=_type_size,
            help="""One or more Stable Diffusion XL (sdxl) "negative-original-sizes" micro-conditioning parameters.
                    Negatively condition the generation process based on a specific image resolution. Part of SDXL's
                    micro-conditioning as explained in section 2.2 of [https://huggingface.co/papers/2307.01952].
                    For more information, refer to this issue thread: https://github.com/huggingface/diffusers/issues/4208"""
        )
    )

    actions.append(
        parser.add_argument(
            '-xlnt',
            '--sdxl-negative-target-sizes', metavar="SIZE", action='store', nargs='+', default=[], type=_type_size,
            help="""One or more Stable Diffusion XL (sdxl) "negative-target-sizes" micro-conditioning parameters.
                    Negatively condition the generation process based on a target image resolution. It should be the same
                    as the "--sdxl-target-sizes" for most cases. Part of SDXL's micro-conditioning as explained in section 2.2 of
                    [https://huggingface.co/papers/2307.01952]. For more information, refer to this issue thread:
                    https://github.com/huggingface/diffusers/issues/4208."""
        )
    )

    actions.append(
        parser.add_argument(
            '-xlnc',
            '--sdxl-negative-crops-coords-top-left', metavar="COORD", action='store', nargs='+', default=[],
            type=_type_image_coordinate,
            help="""One or more Stable Diffusion XL (sdxl) "negative-crops-coords-top-left" micro-conditioning
                    parameters in the format "0,0". Negatively condition the generation process based on specific
                    crop coordinates. Part of SDXL's micro-conditioning as explained in section 2.2 of
                    [https://huggingface.co/papers/2307.01952]. For more information, refer
                    to this issue thread: https://github.com/huggingface/diffusers/issues/4208."""
        )
    )

    actions.append(
        parser.add_argument(
            '-xlra',
            '--sdxl-refiner-aesthetic-scores', metavar="FLOAT", action='store', nargs='+', default=[], type=float,
            help="See: --sdxl-aesthetic-scores, applied to SDXL refiner pass."
        )
    )

    actions.append(
        parser.add_argument(
            '-xlrc',
            '--sdxl-refiner-crops-coords-top-left', metavar="COORD", action='store', nargs='+', default=[],
            type=_type_image_coordinate,
            help="See: --sdxl-crops-coords-top-left, applied to SDXL refiner pass."
        )
    )

    actions.append(
        parser.add_argument(
            '-xlro',
            '--sdxl-refiner-original-sizes', metavar="SIZE", action='store', nargs='+', default=[], type=_type_size,
            help="See: --sdxl-original-sizes, applied to SDXL refiner pass."
        )
    )

    actions.append(
        parser.add_argument(
            '-xlrt',
            '--sdxl-refiner-target-sizes', metavar="SIZE", action='store', nargs='+', default=[], type=_type_size,
            help="See: --sdxl-target-sizes, applied to SDXL refiner pass."
        )
    )

    actions.append(
        parser.add_argument(
            '-xlrna',
            '--sdxl-refiner-negative-aesthetic-scores', metavar="FLOAT", action='store', nargs='+', default=[],
            type=float,
            help="See: --sdxl-negative-aesthetic-scores, applied to SDXL refiner pass."
        )
    )

    actions.append(
        parser.add_argument(
            '-xlrno',
            '--sdxl-refiner-negative-original-sizes', metavar="SIZE", action='store', nargs='+', default=[],
            type=_type_size,
            help="See: --sdxl-negative-original-sizes, applied to SDXL refiner pass."
        )
    )

    actions.append(
        parser.add_argument(
            '-xlrnt',
            '--sdxl-refiner-negative-target-sizes', metavar="SIZE", action='store', nargs='+', default=[],
            type=_type_size,
            help="See: --sdxl-negative-target-sizes, applied to SDXL refiner pass."
        )
    )

    actions.append(
        parser.add_argument(
            '-xlrnc',
            '--sdxl-refiner-negative-crops-coords-top-left', metavar="COORD", action='store', nargs='+', default=[],
            type=_type_image_coordinate,
            help="See: --sdxl-negative-crops-coords-top-left, applied to SDXL refiner pass."
        )
    )

    actions.append(
        parser.add_argument(
            '-hnf', '--sdxl-high-noise-fractions', action='store', nargs='+', default=None, metavar="FLOAT",
            type=_type_sdxl_high_noise_fractions,
            help="""One or more high-noise-fraction values for Stable Diffusion XL (sdxl),
                    this fraction of inference steps will be processed by the base model, while the rest
                    will be processed by the refiner model. Multiple values to this argument will result in
                    additional generation steps for each value. In certain situations when collaborative denoising
                    is not supported, such as when using --control-nets and inpainting with SDXL, the inverse
                    proportion of this value IE: (1.0 - high-noise-fraction) becomes the --image-seed-strengths
                    input to the SDXL refiner in plain img2img mode. Edit mode may be forced with the 
                    option --sdxl-refiner-edit. Omitted, a refiner uses 0.8."""
        )
    )

    actions.append(
        parser.add_argument(
            '-rgr', '--sdxl-refiner-guidance-rescales', action='store', nargs='+', default=None, metavar="FLOAT",
            type=_type_guidance_scale,
            help="""One or more guidance rescale values for the SDXL refiner when in use.
                    Override the guidance rescale value used by the SDXL refiner,
                    which defaults to 0.0. The value of --guidance-rescales is not
                    used for the refiner."""
        )
    )

    actions.append(
        parser.add_argument(
            '-sc', '--safety-checker', action='store_true', default=False,
            help="""Enable safety checker loading, this is off by default.
                    When turned on images with NSFW content detected may result in solid black output.
                    Some pretrained models have no safety checker model present, in that case this
                    option has no effect."""
        )
    )

    actions.append(
        parser.add_argument(
            '-d', '--device', action='store', type=_type_device,
            default=_torchutil.default_device(),
            help="""cuda / cpu, or other device supported by torch.
             
            For example mps on MacOS, and xpu for intel GPUs. 
            
            default: cuda [prioritize when available] then xpu. And only mps on MacOS. 
            
            Use: cuda:0, cuda:1, cuda:2, etc. to specify a specific cuda supporting GPU.
            
            Device indices are also supported for xpu, but not for mps.
            """
        )
    )

    actions.append(
        parser.add_argument(
            '-t', '--dtype', action='store', default='auto', type=_type_dtype,
            help=f'Model precision: {_SUPPORTED_DATA_TYPES_PRETTY}. (default: auto)'
        )
    )

    output_size_group = parser.add_mutually_exclusive_group()
    actions.append(
        output_size_group.add_argument(
            '-s', '--output-size', action='store', default=None, type=_type_output_size, metavar="SIZE",
            help="""Image output size, for txt2img generation this is the exact output size.
                    The dimensions specified for this value must be aligned by 8 or you will receive an error message.
                    Models that require a larger alignment round the size down and print a warning:
                    16 for Stable Diffusion 3, Flux.2, FLUX.3, Z-Image, Qwen-Image, Krea 2, Kandinsky 5 Image,
                    and Hunyuan-DiT, 32 for Qwen-Image 2.1, HunyuanImage 2.1, and MiniMax-H3 Image,
                    128 for Stable Cascade, and the VAE alignment for video models.
                    If an --image-seeds URI is used its Seed, Mask, and/or Control component image sources will be
                    resized to this dimension with aspect ratio maintained before being used for generation by default,
                    except in the case of Stable Cascade where the images are used as a style prompt (not a noised seed),
                    and can be of varying dimensions.
                    
                    If --no-aspect is not specified, width will be fixed and a new height
                    (aligned by the model's required alignment) will be calculated for the input images. In most cases resizing the image inputs
                    will result in an image output of an equal size to the inputs, except for upscalers and Deep Floyd
                    --model-type values (if*).
                    
                    If only one integer value is provided, that is the value for both dimensions.
                    Two dimensions are width then height, separated by "x", for example 512x768. 
                    
                    This value defaults to 512x512 for Stable Diffusion when no --image-seeds are
                    specified (IE txt2img mode), 1024x1024 for Stable Cascade, Stable Diffusion 3/XL,
                    Kolors, Hunyuan-DiT, Flux, and other flow image model types, 2048x2048 for
                    HunyuanImage 2.1 and MiniMax-H3 Image, and 64x64 for --model-type if
                    (Deep Floyd stage 1).
                    
                    Deep Floyd stage 1 images passed to superscaler models (--model-type ifs*) 
                    that are specified with the 'floyd' keyword argument in an --image-seeds definition are
                    never resized or processed in any way."""
        )
    )
    actions.append(
        output_size_group.add_argument(
            '-q21r',
            '--qwen21-resolution', type=_type_positive_int, default=None, metavar="RESOLUTION",
            dest='qwen21_resolution',
            help="Target side length for Qwen-Image 2.1 output resolution inference. Only supported by Qwen-Image 2.1.")
    )

    actions.append(
        parser.add_argument(
            '-na', '--no-aspect', action='store_true',
            help="""This option disables aspect correct resizing of images provided to --image-seeds globally.
                    Seed, Mask, and Control guidance images will be resized to the closest dimension specified by --output-size
                    that is aligned by 8 pixels with no consideration of the source aspect ratio. This can be
                    overridden at the --image-seeds level with the image seed keyword argument 'aspect=true/false'."""
        )
    )

    actions.append(
        parser.add_argument(
            '-pv', '--preview', action='store', nargs='?', const=1, default=None,
            type=_type_positive_int, metavar="STEPS",
            help="""Show a live preview of each generation in a window while it denoises.
                    The preview is refreshed every STEPS scheduler steps, every step when STEPS is omitted.
                    It is built from the latents without the VAE, so it is small and approximate.
                    The colors of a model's preview are fitted from the first image that model finishes
                    and saved in the dgenerate cache; until then the preview is shown in false color.
                    This works with every model type. A video plays its latent frames in the
                    window. The window needs a desktop session with Tk available."""
        )
    )

    actions.append(
        parser.add_argument(
            '-o', '--output-path', action='store', default='output', metavar="PATH",
            help="""Output path for generated images and files.
                    This directory will be created if it does not exist. 
                    
                    NOWRAP!
                    (default: ./output)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-op', '--output-prefix', action='store', default=None, type=str, metavar="PREFIX",
            help="""Name prefix for generated images and files.
                    This prefix will be added to the beginning of every generated file,
                    followed by an underscore."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ox', '--output-overwrite', action='store_true', default=False,
            help="""Enable overwrites of files in the output directory that already exist.
                    The default behavior is not to do this, and instead append a filename suffix:
                    "_duplicate_(number)" when it is detected that the generated file name already exists."""
        )
    )

    actions.append(
        parser.add_argument(
            '-oc', '--output-configs', action='store_true', default=False,
            help="""Write a configuration text file for every output image or animation.
                    The text file can be used to reproduce that particular output image or animation by piping
                    it to dgenerate STDIN or by using the --file option, for example "dgenerate < config.dgen" 
                    or "dgenerate --file config.dgen". These files will be written to --output-path and are
                    affected by --output-prefix and --output-overwrite as well. The files will be named
                    after their corresponding image or animation file. Configuration files produced for
                    animation frame images will utilize --frame-start and --frame-end to specify the
                    frame number."""
        )
    )

    output_metadata_group = parser.add_mutually_exclusive_group()

    actions.append(
        output_metadata_group.add_argument(
            '-om', '--output-metadata', action='store_true', default=False,
            help="""Write the information produced by --output-configs to the image metadata of each image.
                    Metadata will not be written to animated files. For PNGs, the data is written to a
                    PNG metadata property named "DgenerateConfig" and can be read using ImageMagick like so: 
                    magick identify -format "%%[Property:DgenerateConfig]" generated_file.png. For JPEGs,
                    the data is written to the EXIF UserComment on the image. Only PNGs and JPEGs are
                    supported for metadata writing, see: --image-format"""
        )
    )

    actions.append(
        output_metadata_group.add_argument(
            '-oam', '--output-auto1111-metadata', action='store_true', default=False,
            help="""Write Automatic1111 compatible metadata to the image metadata of each image,
                    this includes hashes for single file model checkpoints. Metadata will not be written 
                    to animated files. For PNGs, the data is written to a PNG metadata property named 
                    "parameters". For JPEGs, the data is written to the EXIF UserComment on the image. 
                    Only PNGs and JPEGs are supported for metadata writing, see: --image-format"""
        )
    )

    actions.append(
        parser.add_argument(
            '-pw', '--prompt-weighter', metavar='PROMPT_WEIGHTER_URI', dest='prompt_weighter_uri', action='store',
            default=None, type=_type_prompt_weighter,
            help="""Specify a prompt weighter implementation by URI, for example: 
                 
                 NOWRAP!
                 --prompt-weighter compel, or --prompt-weighter sd-embed. 
                  
                 By default, no prompt weighting syntax is enabled, 
                 meaning that you cannot adjust token weights as you may be able to do in software such as 
                 ComfyUI, Automatic1111, CivitAI etc. And in some cases the length of your prompt is limited. 
                 Prompt weighters support these special token weighting syntaxes and long prompts, 
                 currently there are three implementations "compel", "sd-embed", and "llm4gen". See: --prompt-weighter-help 
                 for a list of implementation names. You may also use --prompt-weighter-help "name" to 
                 see comprehensive documentation for a specific prompt weighter implementation."""
        )
    )

    actions.append(
        parser.add_argument(
            '-pw2', '--second-model-prompt-weighter',
            metavar='PROMPT_WEIGHTER_URI',
            dest='second_model_prompt_weighter_uri',
            action='store',
            default=None, type=_type_prompt_weighter,
            help='--prompt-weighter URI value that applies to --sdxl-refiner or --s-cascade-decoder.'
        )
    )

    actions.append(
        parser.add_argument(
            '--prompt-weighter-help', metavar='PROMPT_WEIGHTER_NAMES', dest=None, nargs='*',
            help="""Use this option alone (or with --plugin-modules) and no model specification
                 in order to list available prompt weighter names. Specifying one or more
                 prompt weighter names after this option will cause usage documentation for the specified
                 prompt weighters to be printed. When used with --plugin-modules, prompt weighters
                 implemented by the specified plugins will also be listed."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lp',
            '--latents-processors', nargs='+', action='store', default=None,
            metavar="LATENTS_PROCESSOR_URI", dest='latents_processors',
            type=_type_latents_processor,
            help="""Specify one or more latents processor URIs for processing raw input latents before pipeline execution.
                    These processors are applied to latents provided through --image-seeds when using latents syntax
                    such as "latents: file.pt" or "img2img.png;latents=file.pt". The processors are applied in sequence before the latents 
                    are passed to the diffusion pipeline.
                    
                    You may specify multiple processor URIs and they will be chained together sequentially.
                    
                    If you have multiple latents specified for batching, for example
                    
                    NOWRAP!
                    (--image-seeds "latents: latents-1.pt, latents-2.pt"), 
                    
                    you may use the delimiter "+" to separate
                    latents processor chains, so that a certain chain affects a certain latents input, 
                    the plus symbol may also be used to represent a null processor.
                    
                    For example: 
                    
                    NOWRAP!
                    (--latents-processors affect-1 + affect-2)
                    
                    NOWRAP!
                    (--latents-processors + affect-2)
                    
                    NOWRAP!
                    (--latents-processors affect-1 +)
                    
                    See: --latents-processor-help for a list of available implementations."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ilp',
            '--img2img-latents-processors', nargs='+', action='store', default=None,
            metavar="LATENTS_PROCESSOR_URI", dest='img2img_latents_processors',
            type=_type_latents_processor,
            help="""Specify one or more latents processor URIs for processing img2img latents before pipeline execution.
                    These processors are applied to latent tensors provided through the --image-seeds argument when 
                    doing img2img with tensor inputs. The processors are applied in sequence and may occur 
                    before VAE decoding (for models that decode img2img latents) or before direct pipeline usage.
                    
                    You may specify multiple processor URIs and they will be chained together sequentially.
                    
                    If you have multiple img2img latents specified for batching, for example
                    
                    NOWRAP!
                    (--image-seeds "images: latents-1.pt, latents-2.pt"), 
                    
                    you may use the delimiter "+" to separate
                    latents processor chains, so that a certain chain affects a certain latents input, 
                    the plus symbol may also be used to represent a null processor.
                    
                    For example: 
                    
                    NOWRAP!
                    (--img2img-latents-processors affect-1 + affect-2)
                    
                    NOWRAP!
                    (--img2img-latents-processors + affect-2)
                    
                    NOWRAP!
                    (--img2img-latents-processors affect-1 +)
                    
                    See: --latents-processor-help for a list of available implementations."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lpp',
            '--latents-post-processors', nargs='+', action='store', default=None,
            metavar="LATENTS_PROCESSOR_URI", dest='latents_post_processors',
            type=_type_latents_processor,
            help="""Specify one or more latents processor URIs for processing output latents when outputting to latents.
                    These processors are applied to latents when --image-format is set to a tensor format (pt, pth, safetensors). 
                    The processors are applied in sequence after the diffusion pipeline generates the latents 
                    but before they are returned in the result.
                    
                    You may specify multiple processor URIs and they will be chained together sequentially.
                    
                    See: --latents-processor-help for a list of available implementations."""
        )
    )

    actions.append(
        parser.add_argument(
            '--latents-processor-help', metavar='LATENTS_PROCESSOR_NAMES', dest=None, nargs='*',
            help="""Use this option alone (or with --plugin-modules) and no model specification
                    in order to list available latents processor names. Specifying one or more
                    latents processor names after this option will cause usage documentation for the specified
                    latents processors to be printed. When used with --plugin-modules, latents processors
                    implemented by the specified plugins will also be listed."""
        )
    )

    actions.append(
        parser.add_argument(
            '-pu',
            '--prompt-upscaler',
            '--prompt-upscalers',
            metavar='PROMPT_UPSCALER_URI', dest='prompt_upscaler_uri', action='store', nargs='+',
            default=None, type=_type_prompt_upscaler,
            help="""Specify a prompt upscaler implementation by URI, for example: --prompt-upscaler dynamicprompts.
                    Prompt upscaler plugins can perform pure text processing and expansion on incoming prompt text, 
                    possibly resulting in more generation steps (variations) if the prompt upscaler returns multiple 
                    prompts per input prompt.
                    
                    NOWRAP!
                    For example: --prompt-upscaler "dynamicprompts;random=true"
                    
                    You may specify multiple upscaler URIs and they will be chained together sequentially.
                    """
        )
    )

    actions.append(
        parser.add_argument(
            '-pu2',
            '--second-model-prompt-upscaler',
            '--second-model-prompt-upscalers',
            metavar='PROMPT_UPSCALER_URI', dest='second_model_prompt_upscaler_uri', action='store', nargs='+',
            default=None, type=_type_prompt_upscaler,
            help='Specify a --prompt-upscaler URI that will affect --second-model-prompts only, by default '
                 'the prompt upscaler specified by --prompt-upscaler will be used.'
        )
    )

    actions.append(
        parser.add_argument(
            '-spu2',
            '--second-model-second-prompt-upscaler',
            '--second-model-second-prompt-upscalers',
            metavar='PROMPT_UPSCALER_URI', dest='second_model_second_prompt_upscaler_uri', action='store', nargs='+',
            default=None, type=_type_prompt_upscaler,
            help='Specify a --prompt-upscaler URI that will affect --second-model-second-prompts only, by default '
                 'the prompt upscaler specified by --prompt-upscaler will be used.'
        )
    )

    actions.append(
        parser.add_argument(
            '-spu',
            '--second-prompt-upscaler',
            '--second-prompt-upscalers',
            metavar='PROMPT_UPSCALER_URI', dest='second_prompt_upscaler_uri', action='store', nargs='+',
            default=None, type=_type_prompt_upscaler,
            help='Specify a --prompt-upscaler URI that will affect --second-prompts only, by default '
                 'the prompt upscaler specified by --prompt-upscaler will be used.'
        )
    )

    actions.append(
        parser.add_argument(
            '-tpu',
            '--third-prompt-upscaler',
            '--third-prompt-upscalers',
            metavar='PROMPT_UPSCALER_URI', dest='third_prompt_upscaler_uri', action='store', nargs='+',
            default=None, type=_type_prompt_upscaler,
            help='Specify a --prompt-upscaler URI that will affect --third-prompts only, by default '
                 'the prompt upscaler specified by --prompt-upscaler will be used.'
        )
    )

    actions.append(
        parser.add_argument(
            '--prompt-upscaler-help', metavar='PROMPT_UPSCALER_NAMES', dest=None, nargs='*',
            help="""Use this option alone (or with --plugin-modules) and no model specification
                 in order to list available prompt upscaler names. Specifying one or more
                 prompt upscaler names after this option will cause usage documentation for the specified
                 prompt upscalers to be printed. When used with --plugin-modules, prompt upscalers
                 implemented by the specified plugins will also be listed."""
        )
    )

    actions.append(
        parser.add_argument(
            '-p', '--prompts', nargs='+', action='store', metavar="PROMPT", default=[_prompt.Prompt()],
            type=_type_main_prompts,
            help="""One or more prompts to try, an image group is generated for each prompt,
                    prompt data is split by ; (semi-colon). The first value is the positive
                    text influence, things you want to see. The second value is negative
                    influence IE. things you don't want to see. A semicolon that belongs
                    in the text is written \\;.
                    
                    NOWRAP!
                    Example: --prompts "photo of a horse in a field; artwork, painting, rain".
                    
                    (default: [(empty string)])"""
        )
    )

    actions.append(
        parser.add_argument(
            '-sp',
            '--second-prompts', nargs='+', action='store', metavar="PROMPT", default=None,
            type=_type_secondary_prompts,
            help="""One or more secondary prompts to try using the sdxl (SDXL), sd3 
                    (Stable Diffusion 3) or flux (Flux) secondary text encoder. By default 
                    the model is passed the primary prompt for this value, this option allows you 
                    to choose a different prompt. The negative prompt component can be specified 
                    with the same syntax as --prompts"""
        )
    )

    actions.append(
        parser.add_argument(
            '-tp',
            '--third-prompts', nargs='+', action='store', metavar="PROMPT", default=None,
            type=_type_secondary_prompts,
            help="""One or more tertiary prompts to try using the sd3 (Stable Diffusion 3) 
                    tertiary (T5) text encoder, Flux does not support this argument. By default the 
                    model is passed the primary prompt for this value, this option allows you to choose 
                    a different prompt. The negative prompt component can be specified with the 
                    same syntax as --prompts"""
        )
    )

    actions.append(
        parser.add_argument(
            '-p2',
            '--second-model-prompts', nargs='+', action='store', metavar="PROMPT", default=None,
            type=_type_secondary_prompts,
            help="""One or more prompts to try with the SDXL Refiner or Stable Cascade decoder model,
                    by default the decoder model gets the primary prompt, this argument
                    overrides that with a prompt of your choosing. The negative prompt
                    component can be specified with the same syntax as --prompts"""
        )
    )

    actions.append(
        parser.add_argument(
            '-sp2',
            '--second-model-second-prompts', nargs='+', action='store', metavar="PROMPT", default=None,
            type=_type_secondary_prompts,
            help="""One or more prompts to try with the SDXL refiner model's secondary
                    text encoder (Stable Cascade Decoder is not supported), by default the 
                    SDXL refiner model gets the primary prompt passed to its second text encoder, 
                    this argument overrides that with a prompt of your choosing. The negative prompt 
                    component can be specified with the same syntax as --prompts
                    """
        )
    )

    actions.append(
        parser.add_argument(
            '-f2t',
            '--flux2-caption-upsample-temperature', action='store', metavar='FLOAT', default=None,
            type=_type_non_negative_float, dest='flux2_caption_upsample_temperature',
            help="""Caption upsampling temperature for full Flux.2. Omitting it leaves
                    upsampling off. Flux.2 Klein does not accept this argument."""
        )
    )

    actions.append(
        parser.add_argument(
            '-f2l',
            '--flux2-text-encoder-out-layers', action='store', metavar='LAYERS', default=None,
            type=_type_flux2_text_encoder_out_layers, dest='flux2_text_encoder_out_layers',
            help="""Comma-separated Flux.2 text-encoder layer indexes, like 10,20,30.
                    Omitting it keeps the pipeline default: 10,20,30 for full Flux.2
                    and 9,18,27 for Klein."""
        )
    )

    actions.append(
        parser.add_argument(
            '-zcn',
            '--z-image-cfg-normalization', action='store_true', default=None,
            dest='z_image_cfg_normalization',
            help="""Enable Z-Image classifier-free guidance normalization.
                    Omitting it leaves normalization off."""
        )
    )

    actions.append(
        parser.add_argument(
            '-zct',
            '--z-image-cfg-truncation', action='store', metavar='FLOAT', default=None,
            type=_type_non_negative_float, dest='z_image_cfg_truncation',
            help="""Z-Image classifier-free guidance truncation. Omitting it keeps 1,
                    which applies guidance for the whole schedule."""
        )
    )

    actions.append(
        parser.add_argument(
            '-qgs',
            '--qwen-guidance-scale', action='store', metavar='FLOAT', default=None,
            type=_type_non_negative_float, dest='qwen_guidance_scale',
            help="""Distilled guidance embedded in the Qwen-Image transformer.
                    Omitting it leaves that guidance unset. --guidance-scales remains
                    the true CFG scale."""
        )
    )

    actions.append(
        parser.add_argument(
            '--flux-true-cfg-scales', action='store', nargs='+',
            default=None, metavar='FLOAT', type=_type_guidance_scale,
            dest='flux_true_cfg_scales',
            help="""One or more Flux.1 true classifier-free guidance scales.
                    --guidance-scales stays the distilled guidance scale.
                    True CFG runs only when this value is greater than 1 and a
                    negative prompt is present. That extra pass roughly doubles
                    the transformer work for each step. Omitting this leaves the
                    pipeline default of 1, which ignores a negative prompt.
                    Supported for --model-type flux and flux-kontext, including
                    img2img and inpaint. Flux ControlNet text-to-image accepts it.
                    Flux Fill, Flux Control LoRA, and Flux ControlNet img2img or
                    inpaint pipelines do not."""
        )
    )

    actions.append(
        parser.add_argument(
            '-qll',
            '--qwen-layered-layers', action='store', metavar='INTEGER', default=None,
            type=_type_positive_int, dest='qwen_layered_layers',
            help="""How many layers Qwen-Image layered writes. Omitting it keeps 4.
                    Only for --model-type qwen-image-layered."""
        )
    )

    actions.append(
        parser.add_argument(
            '-qlr',
            '--qwen-layered-resolution', action='store', metavar='INTEGER', default=None,
            type=_type_qwen_layered_resolution, dest='qwen_layered_resolution',
            help="""Square resolution bucket for Qwen-Image layered: 640 or 1024.
                    Omitting it keeps 640. Only for --model-type qwen-image-layered."""
        )
    )

    actions.append(
        parser.add_argument(
            '-qln',
            '--qwen-layered-cfg-normalize', action='store_true', default=None,
            dest='qwen_layered_cfg_normalize',
            help="""Enable CFG normalization for Qwen-Image layered.
                    Omitting it leaves normalization off."""
        )
    )

    actions.append(
        parser.add_argument(
            '-qle',
            '--qwen-layered-use-en-prompt', action='store_true', default=None,
            dest='qwen_layered_use_en_prompt',
            help="""Ask Qwen-Image layered to treat the prompt as English.
                    Omitting it leaves that off."""
        )
    )

    actions.append(
        parser.add_argument(
            '-msl',
            '--max-sequence-length', action='store', metavar='INTEGER', default=None, type=_max_sequence_length,
            help="""The maximum amount of prompt tokens sent to the text encoder.
                    For Stable Diffusion 3 and Flux this is the T5 encoder, an integer
                    between 1 and 512 inclusive (default: 256 for SD3, 512 for Flux).
                    For --model-type ltx2 this is Gemma, an integer between 1 and 1024
                    inclusive. Omitting it on ltx2 leaves the pipeline default of 1024.
                    For --model-type ltx-video this is T5, an integer between 1 and 512
                    inclusive (pipeline default: 128).
                    Higher values use more resources and time."""
        )
    )

    actions.append(
        parser.add_argument(
            '-cs', '--clip-skips', nargs='+', action='store', metavar="INTEGER", default=None, type=_type_clip_skip,
            help="""One or more clip skip values to try. Clip skip is the number of layers to be skipped from CLIP
                    while computing the prompt embeddings, it must be a value greater than or equal to zero. A value of 1 means
                    that the output of the pre-final layer will be used for computing the prompt embeddings. This is only
                    supported for --model-type values "sd", "sdxl", "sd3", and "sd3-pix2pix", unless
                    a --prompt-weighter is specified."""
        )
    )

    seed_options = parser.add_mutually_exclusive_group()

    actions.append(
        seed_options.add_argument(
            '-se', '--seeds', nargs='+', action='store', metavar="SEED", type=_type_seeds,
            help="""One or more seeds to try, define fixed seeds to achieve deterministic output.
                    This argument may not be used when -gse/--gen-seeds is used.
                    (default: [randint(0, 99999999999999)])"""
        )
    )

    actions.append(
        parser.add_argument(
            '-sei', '--seeds-to-images', action='store_true',
            help="""When this option is enabled, each provided --seeds value or value generated by --gen-seeds
                    is used for the corresponding image input given by --image-seeds. If the amount of --seeds given
                    is not identical to that of the amount of --image-seeds given, the seed is determined as:
                    seed = seeds[image_seed_index %% len(seeds)], IE: it wraps around."""
        )
    )

    actions.append(
        seed_options.add_argument(
            '-gse', '--gen-seeds', action='store', type=_type_gen_seeds, metavar="COUNT", dest='seeds',
            help="""Auto generate N random seeds to try. This argument may not
                    be used when -se/--seeds is used."""
        )
    )

    actions.append(
        parser.add_argument(
            '-af', '--animation-format', action='store', default='mp4', type=_type_animation_format, metavar="FORMAT",
            help=f"""Output format when generating an animation from an input video / gif / webp etc.
                    Value must be one of: {_SUPPORTED_ANIMATION_OUTPUT_FORMATS_PRETTY}. You may also specify "frames"
                    to indicate that only frames should be output and no coalesced animation file should be rendered.
                    (default: mp4)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-if', '--image-format', action='store', default='png', type=_type_image_format, metavar="FORMAT",
            help=f"""Output format when writing static images or tensors. For image formats, any selection other than "png", "jpg", or "jpeg"
                    is not compatible with --output-metadata. For tensor formats (pt, pth, safetensors), raw latent tensors will be saved
                    instead of decoded images. Value must be one of: {_SUPPORTED_ALL_OUTPUT_FORMATS_PRETTY}. (default: png)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-nf', '--no-frames', action='store_true',
            help=f"""Do not write frame images individually when rendering an animation,
                    only write the animation file. This option is incompatible with --animation-format frames."""
        )
    )

    actions.append(
        parser.add_argument(
            '-fs', '--frame-start', default=0, type=_type_frame_start, metavar="FRAME_NUMBER",
            help="""Starting frame slice point for animated files (zero-indexed), the specified frame
                    will be included. For --model-type ltx2 and ltx-video this slices a video or animated
                    conditioning clip in --image-seeds. (default: 0)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-fe', '--frame-end', default=None, type=_type_frame_end, metavar="FRAME_NUMBER",
            help="""Ending frame slice point for animated files (zero-indexed), the specified frame
                    will be included. For --model-type ltx2 and ltx-video this slices a video or animated
                    conditioning clip in --image-seeds."""
        )
    )

    actions.append(
        parser.add_argument(
            '-is', '--image-seeds', action='store', nargs='+', default=[], metavar="SEED",
            help="""One or more image seed URIs to process, these may consist of URLs or file paths.
                    Videos / GIFs / WEBP files will result in frames being rendered as well as an animated
                    output file being generated if more than one frame is available in the input file.
                    Inpainting for static images can be achieved by specifying a black and white mask image in each
                    image seed string using a semicolon as the separating character, like so: 
                    
                    NOWRAP!
                    "my-seed-image.png;my-image-mask.png"
                    
                    White areas of the mask indicate where generated content is to be placed in your seed image.
                    
                    Output dimensions specific to the image seed can be specified by placing the dimension
                    at the end of the string following a semicolon like so: 
                    
                    NOWRAP!
                    "my-seed-image.png;512x512" or "my-seed-image.png;my-image-mask.png;512x512". 
                    
                    When using --control-nets, a singular
                    image specification is interpreted as the control guidance image, and you can specify
                    multiple control image sources by separating them with commas in the case where multiple
                    ControlNets are specified, IE: 
                    
                    NOWRAP!
                    (--image-seeds "control-image1.png, control-image2.png") OR (--image-seeds "seed.png;control=control-image1.png, control-image2.png").
                     
                    Using --control-nets with img2img or inpainting can be accomplished with the syntax: 
                    
                    NOWRAP!
                    "my-seed-image.png;mask=my-image-mask.png;control=my-control-image.png;resize=512x512".
                    
                    The "mask" and "resize" arguments are optional when using --control-nets. Videos, GIFs,
                    and WEBP are also supported as inputs when using --control-nets, even for the "control"
                    argument.
                    
                    --image-seeds is capable of reading from multiple animated files at once or any
                    combination of animated files and images, the animated file with the least amount of frames
                    dictates how many frames are generated and static images are duplicated over the total amount
                    of frames. The keyword argument "aspect" can be used to determine resizing behavior when
                    the global argument --output-size or the local keyword argument "resize" is specified,
                    it is a boolean argument indicating whether aspect ratio of the input image should be
                    respected or ignored. 
                    
                    The keyword argument "floyd" can be used to specify images from
                    a previous deep floyd stage when using --model-type ifs*. When keyword arguments
                    are present, all applicable images such as "mask", "control", etc. must also be defined
                    with keyword arguments instead of with the short syntax.
                    
                    In place of static images, you may pass a latents file generated by dgenerate
                    containing the raw un-decoded latents from a previous generation, latents can
                    be generated with --image-format pt, pth, or safetensors. Latents may be passed 
                    for img2img input only. Latents will first be decoded back into pixel space 
                    (into a normal image) by the receiving model's VAE, except in the case of
                    --model-type upscaler-x2, which can handle the denoised latents directly.
                    
                    Latent img2img input is not supported for --model-type s-cascade as Stable Cascade
                    cannot perform traditional img2img, and will result in an error if attempted. Latent input 
                    is also not supported for ControlNet/T2I Adapter guidance images, or IP Adapter images, as 
                    these guidance models operate on images in pixel space.

                    For --model-type flux3, --image-seeds are reference images.
                    There is no mask and no img2img strength. Several images are
                    several references, up to 10. One reference keeps its own size
                    unless --output-size is set.

                    For --model-type minimax-h3-image, --image-seeds are reference
                    images. There is no mask and no img2img strength. Several
                    references use the images: prefix and are one generation,
                    for example "images: a.png, b.png". The files may differ in
                    size. The prompt names them
                    Picture 1, Picture 2, and so on. The checkpoint
                    samples 6 steps with distilled guidance, so omit
                    --inference-steps, --guidance-scales, and a negative prompt.
                    The default size is 2048. A smaller request is
                    generated on a larger canvas and resized back. Latents
                    interchange is not supported: the six steps and their output
                    heads are fixed, so omit --image-format pt, pth, and safetensors,
                    latents:, --denoising-start, and --denoising-end.

                    For --model-type kandinsky6-video, one still image is the first
                    frame of the clip. A mask, a second image, or a control image
                    is rejected.

                    For --model-type minimax-h3-video, no image seed is text to video and
                    audio. One still, last-frame=, or both, are keyframes. reference=
                    is an ordered mix of images, videos, and audio (at most 9 images,
                    3 videos, 3 audio, 12 total) and cannot be combined with a keyframe.
                    Audio references cannot be the only references. latents= replaces
                    the video noise and audio-latents= replaces the audio noise.
                    """
        )
    )

    image_seed_noise_opts = parser.add_mutually_exclusive_group()

    actions.append(
        parser.add_argument(
            '-sip', '--seed-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            help="""Specify one or more image processor actions to perform on the primary
                    img2img image(s) specified by --image-seeds.
                    
                    When specifying latents as img2img input, these processors will run 
                    on the image after the latents are decoded by the VAE.
                    
                    NOWRAP!
                    For example: --seed-image-processors "flip" "mirror" "grayscale".
                    
                    To obtain more information about what image processors are available and how to use them,
                    see: --image-processor-help.
                    
                    If you have multiple images specified for batching, for example
                    
                    NOWRAP!
                    (--image-seeds "images: img2img-1.png, img2img-2.png"), 
                    
                    you may use the delimiter "+" to separate
                    image processor chains, so that a certain chain affects a certain seed image, the plus symbol
                    may also be used to represent a null processor.
                    
                    For example: 
                    
                    NOWRAP!
                    (--seed-image-processors affect-img-1 + affect-img-2)
                    
                    NOWRAP!
                    (--seed-image-processors + affect-img-2)
                    
                    NOWRAP!
                    (--seed-image-processors affect-img-1 +)
                    
                    The amount of processors / processor chains must not exceed the amount of input images,
                    or you will receive a syntax error message.

                    For video models, one chain runs on every frame of the opening media and
                    the "last-frame" image seed argument. With two chains, the first runs on the opening media
                    and the second on "last-frame", for example: (--seed-image-processors grayscale +) processes
                    only the opening media. Prefer --last-frame-image-processors when only the last-frame
                    clip should be processed."""
        )
    )

    actions.append(
        parser.add_argument(
            '-mip', '--mask-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            help="""Specify one or more image processor actions to perform on the inpaint mask
                    image(s) specified by --image-seeds.
                    
                    NOWRAP!
                    For example: --mask-image-processors "invert".
                    
                    To obtain more information about what image processors are available and how to use them,
                    see: --image-processor-help.
                    
                    If you have multiple masks specified for batching, for example
                    --image-seeds "images: img2img-1.png, img2img-2.png; mask-1.png, mask-2.png"), you may use
                    the delimiter "+" to separate image processor chains, so that a certain chain affects a certain
                    mask image, the plus symbol may also be used to represent a null processor.
                    
                    For example: 
                    (--mask-image-processors affect-mask-1 + affect-mask-2), or (--mask-image-processors + affect-mask-2),
                    or (--mask-image-processors affect-mask-1 +).
                    
                    The amount of processors / processor chains must not
                    exceed the amount of input mask images, or you will receive a syntax error message."""
        )
    )

    actions.append(
        parser.add_argument(
            '-cip', '--control-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            help="""Specify one or more image processor actions to perform on the control
                    image specified by --image-seeds, this option is meant to be used with --control-nets.
                    
                    NOWRAP!
                    Example: --control-image-processors "canny;lower=50;upper=100".
                    
                    The delimiter "+" can be used to specify a different processor group for each image when using
                    multiple control images with --control-nets.
                    
                    For example if you have 
                    
                    NOWRAP!
                    --image-seeds "img1.png, img2.png" 
                    
                    or 
                    
                    NOWRAP!
                    --image-seeds "...;control=img1.png, img2.png" 
                    
                    specified and multiple ControlNet models specified with --control-nets, you can specify processors for
                    those control images with the syntax: 
                    
                    NOWRAP!
                    (--control-image-processors "processes-img1" + "processes-img2").
                    
                    This syntax also supports chaining of processors, for example: 
                    
                    NOWRAP!
                    (--control-image-processors "first-process-img1" "second-process-img1" + "process-img2").
                     
                    The amount of specified processors must not exceed the amount of specified control images, or you
                    will receive a syntax error message.
                    
                    Images which do not have a processor defined for them will not be processed, and the plus character can
                    be used to indicate an image is not to be processed and instead skipped over when that image is a
                    leading element, for example 
                    
                    NOWRAP!
                    (--control-image-processors + "process-second") 
                    
                    would indicate that
                    the first control guidance image is not to be processed, only the second.

                    For --model-type ltx2, one chain runs on every frame of the --ltx-ic-lora reference clip,
                    for example: --ltx-ic-lora ... --image-seeds "video.mp4" --control-image-processors canny.

                    To obtain more information about what image processors
                    are available and how to use them, see: --image-processor-help."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lfip',
            '--last-frame-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            dest='last_frame_image_processors',
            help="""Specify one or more image processor actions to perform on the
                    last-frame= clip in --image-seeds. Video models accept one chain.
                    This is an alternative to a second --seed-image-processors chain.
                    See: --image-processor-help."""
        )
    )

    actions.append(
        parser.add_argument(
            '-rfip',
            '--reference-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            dest='reference_image_processors',
            help="""Specify one or more image processor actions to perform on
                    reference= images in --image-seeds. Use + to separate a chain
                    per reference image. MiniMax-H3 also runs each chain on a
                    reference video, one frame at a time. The processed frame size
                    is what the video VAE encodes. An audio reference is left
                    unchanged. See: --image-processor-help."""
        )
    )

    actions.append(
        parser.add_argument(
            '-aip',
            '--adapter-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            dest='adapter_image_processors',
            help="""Specify one or more image processor actions to perform on
                    adapter= / adapter: IP adapter images in --image-seeds. Use +
                    to separate a chain per adapter group. See: --image-processor-help."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wpip',
            '--wan-pose-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            dest='wan_pose_image_processors',
            help="""Specify one or more image processor actions to perform on the
                    wan-pose= clip, or on wan-driving= when wan-pose= is omitted.
                    One chain. See: --image-processor-help."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wfip',
            '--wan-face-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            dest='wan_face_image_processors',
            help="""Specify one or more image processor actions to perform on the
                    wan-face= clip, or on wan-driving= when wan-face= is omitted.
                    One chain. See: --image-processor-help."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wdip',
            '--wan-driving-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            dest='wan_driving_image_processors',
            help="""Specify one or more image processor actions to perform on the
                    wan-driving= clip before pose/face derivation.
                    One chain. See: --image-processor-help."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wbip',
            '--wan-background-image-processors',
            type=_type_image_processor,
            action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            dest='wan_background_image_processors',
            help="""Specify one or more image processor actions to perform on the
                    wan-background= clip. One chain. See: --image-processor-help."""
        )
    )

    actions.append(
        parser.add_argument(
            '--image-processor-help', action='store', nargs='*', default=None, metavar="PROCESSOR_NAME", dest=None,
            help="""Use this option alone (or with --plugin-modules) and no model
                    specification in order to list available image processor names.
                    Specifying one or more image processor names after this option will cause usage
                    documentation for the specified image processors to be printed. When used with
                    --plugin-modules, image processors implemented by the specified plugins
                    will also be listed."""
        )
    )

    actions.append(
        parser.add_argument(
            '-pp', '--post-processors', action='store', nargs='+', default=None, metavar="PROCESSOR_URI",
            help="""Specify one or more image processor actions to perform on generated
                    output before it is saved. 
                    
                    NOWRAP!
                    For example: --post-processors "upscaler;model=4x_ESRGAN.pth".
                    
                    To obtain more information about what processors are available and how to use them,
                    see: --image-processor-help."""
        )
    )

    actions.append(
        image_seed_noise_opts.add_argument(
            '-iss', '--image-seed-strengths', action='store', nargs='+', default=None, metavar="FLOAT",
            type=_type_image_seed_strengths,
            help=f"""One or more image strength values to try when using --image-seeds for
                    img2img or inpaint mode. Closer to 0 means high usage of the seed image (less noise convolution),
                    1 effectively means no usage (high noise convolution). Low values will produce something closer
                    or more relevant to the input image, high values will give the AI more creative freedom.
                    This value must be between 0 and 1 inclusive. Each value is tried in turn.
                    An image seed keyword strength= overrides this option for that seed.
                    Omitted, img2img, inpaint, and Wan video-to-video use 0.8.

                    For --model-type ltx2 and ltx-video, these values are the condition strength of image-seed
                    groups that omit strength=. 1 keeps the conditioning frame. A lower value
                    lets the generated frames leave it. Several values are tried in turn.
                    last-frame= stays at strength 1. LTX does not use the img2img default 0.8;
                    omit this option and an omitted strength= stays at 1.

                    --model-type flux3 rejects this option. Its --image-seeds are
                    references and have no strength."""
        )
    )

    actions.append(
        image_seed_noise_opts.add_argument(
            '-uns', '--upscaler-noise-levels', action='store', nargs='+', default=None, metavar="INTEGER",
            type=_type_upscaler_noise_levels,
            help=f"""One or more upscaler noise level values to try when using the super
                    resolution upscaler --model-type upscaler-x4 or ifs. Specifying
                    this option for --model-type upscaler-x2 will produce an error message.
                    The higher this value the more noise is added to the image before upscaling
                    (similar to --image-seed-strengths). Omitted: 20 for upscaler-x4,
                    250 for ifs and ifs-img2img, and 0 for ifs inpainting.
                    """
        )
    )

    # Inpaint crop arguments
    actions.append(
        parser.add_argument(
            '-ic', '--inpaint-crop', action='store_true', default=False,
            dest='inpaint_crop',
            help="""Enable cropping to mask bounds for inpainting. When enabled, input images will be
                    automatically cropped to the bounds of their masks (plus any padding) before processing, 
                    then the generated result will be pasted back onto the original uncropped image. This 
                    allows inpainting at higher effective resolutions for better quality results.
                    
                    Klein inpaint and Qwen inpaint accept one padding integer as padding_mask_crop.
                    With one integer and no feather or masked paste, that pipeline crops and pastes.
                    A two-sided or four-sided padding, a feather, or masked paste stays on this crop.
                    
                    Cannot be used with image seed batching (--image-seeds with multiple images/masks in the definition).
                    
                    Each image/mask pair must be processed individually as different masks may have different
                    crop bounds. However, --batch-size > 1 is supported for generating multiple variations of
                    a single crop."""
        )
    )

    actions.append(
        parser.add_argument(
            '-icp', '--inpaint-crop-paddings', action='store', nargs='+', default=None, metavar="PADDING",
            type=_type_inpaint_crop_padding,
            dest='inpaint_crop_paddings',
            help="""One or more padding values to use around mask bounds for inpaint cropping. 
                    Automatically enables --inpaint-crop. Each value will be tried in turn (combinatorial).
                    
                    Example:
                    
                    32 (32px Uniform, all sides)
                    
                    10x20 (10px Horizontal, 20px Vertical)
                    
                    10x20x30x40 (10px Left, 20px Top, 30px Right, 40px Bottom)
                    
                    Note: Inpaint crop cannot be used with multiple input images. See --inpaint-crop for details.
                    
                    Omitted padding is 32 when cropping is enabled."""
        )
    )

    actions.append(
        parser.add_argument(
            '-icm', '--inpaint-crop-masked', action='store_true', default=False,
            dest='inpaint_crop_masked',
            help="""Use the mask when pasting the generated result back onto the original image for 
                    inpaint cropping. Automatically enables --inpaint-crop. This means only the masked 
                    areas will be replaced. Cannot be used together with --inpaint-crop-feathers.
                    
                    Note: Inpaint crop cannot be used with individual --image-seeds batching. See --inpaint-crop for details."""
        )
    )

    actions.append(
        parser.add_argument(
            '-icf', '--inpaint-crop-feathers', action='store', nargs='+', default=None, metavar="FEATHER",
            type=_type_inpaint_crop_feather,
            dest='inpaint_crop_feathers',
            help="""One or more feather values to use when pasting the generated result back onto the 
                    original image for inpaint cropping. Automatically enables --inpaint-crop. Each value 
                    will be tried in turn (combinatorial). Feathering creates smooth transitions from opaque 
                    to transparent. Cannot be used together with --inpaint-crop-masked.
                    
                    Note: Inpaint crop cannot be used with individual --image-seeds batching. See --inpaint-crop for details.
                    
                    (default: none - simple paste without feathering)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-gs', '--guidance-scales', action='store', nargs='+',
            default=None,
            metavar="FLOAT", type=_type_guidance_scale,
            help="""One or more guidance scale values to try. Guidance scale affects how much your
                    text prompt is considered. Low values draw more data from images unrelated
                    to text prompt.
                    
                    Omitting this lets the pipeline choose. Qwen-Image uses 4.0.
                    Qwen-Image 2.1 uses 1.
                    Krea 2 uses 0 when the checkpoint is distilled and 4.5 otherwise.
                    Kandinsky 5 Image uses 3.5. FLUX.3 uses 1 on the distilled
                    checkpoint and 3.5 on the base checkpoint. The distilled
                    checkpoint has no classifier-free guidance, so a negative
                    prompt is ignored. Kandinsky 6 video uses 1 when the loaded
                    scheduler is PiflowScheduler and 5 otherwise. HunyuanImage 2.1
                    uses 3.25 when the checkpoint embeds guidance, and for the refiner.
                    
                    For --model-type ltx-video, omitted values follow the loaded
                    LTXPipeline __call__ defaults (typically guidance 3). A value you
                    set is passed as written.
                    
                    For --model-type ltx2, an omitted value is 1 on a distilled checkpoint,
                    and video 3 with audio 7 on a full checkpoint. Values you set are
                    used as written. --sigmas leaves guidance unchanged.
                    Use --ltx-audio-guidance-scales to set audio CFG separately.
                    
                    The generation step text shows auto when this option is omitted.
                    
                    NOWRAP!
                    (default: omitted)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-si', '--sigmas', action='store', nargs='+',
            default=None,
            metavar="CSV_FLOAT_OR_EXPRESSION", type=_type_sigmas,
            help="""One or more comma-separated lists (or singular values) of floating
                    point sigmas to try. This is supported when using a --scheduler
                    that supports setting sigmas. Sigma values control the noise schedule
                    in the diffusion process, allowing for fine-grained control over
                    how noise is added and removed during image generation.
                    
                    NOWRAP!
                    Example: --sigmas "1.0,0.8,0.6,0.4,0.2" 
                    
                    Or expressions: 
                    
                    NOWRAP!
                    "expr: sigmas * .95"
                    
                    sigmas from --scheduler are 
                    represented as a numpy array in an interpreted expression, numpy
                    is available through the namespace "np", this uses asteval.
                    
                    Or singular values: 
                    
                    NOWRAP!
                    --sigmas 0.4
                    
                    NOWRAP!
                    Expressions and CSV lists can be intermixed: --sigmas "1.0,..." "expr: sigmas * 0.95"
                    
                    Each provided value (each quoted string in the example above) will be tried in turn.
                    
                    For --model-type ltx2, --sigmas replaces the automatic schedule. The
                    step count becomes the length of the list. In expr: form, sigmas is
                    the distilled 8-value table when the scheduler has no dynamic shifting,
                    or the scheduler set_timesteps schedule otherwise. Guidance is used
                    as written; see --guidance-scales.
                    
                    For --model-type flux, flux-fill, flux-kontext, flux2,
                    flux2-klein-kv, flux3, z-image, z-image-omni, qwen-image,
                    qwen-image-edit, qwen-image-layered, krea2, hyimage-21, and
                    hyimage-21-refiner, expr: sigmas is the evenly spaced schedule
                    from 1 down to 1/steps. The pipeline builds its timesteps from
                    that result, including any resolution-dependent shift.
                    --model-type qwen-image-21 uses the checkpoint sample_sigmas
                    list when one is configured, and that same schedule otherwise.

                    For --model-type minimax-h3-video, sigmas are the grid before the
                    shift, between 0 and 1. A terminal 0 is appended when the list does
                    not end with one, and the video and audio schedulers each apply their
                    own shift. The step count becomes the number of sigmas including that
                    0, so the model runs one step fewer. In expr: form, sigmas is
                    the evenly spaced grid from 1 down to 0 without the terminal 0, so
                    "expr: sigmas" reproduces the default schedule. --model-type
                    minimax-h3-image does not accept --sigmas.
                    """
        )
    )

    actions.append(
        parser.add_argument(
            '-igs', '--image-guidance-scales', action='store', nargs='+', default=None, metavar="FLOAT",
            type=_type_image_guidance_scale,
            help="""One or more image guidance scale values to try. This can push the generated image towards the
                    initial image when using --model-type *-pix2pix models, it is unsupported for other model types.
                    Use in conjunction with --image-seeds, inpainting (masks) and --control-nets are not supported.
                    Image guidance scale is enabled by setting image-guidance-scale > 1. Higher image guidance scale
                    encourages generated images that are closely linked to the source image, usually at the expense of
                    lower image quality. Requires a value of at least 1.
                    Omitted, pix2pix uses 1.5."""
        )
    )

    actions.append(
        parser.add_argument(
            '-gr', '--guidance-rescales', action='store', nargs='+', default=[], metavar="FLOAT",
            type=_type_guidance_scale,
            help="""One or more guidance rescale factors to try. Proposed by 
                    
                    NOWRAP!
                    [Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/pdf/2305.08891.pdf) 
                    
                    The guidance rescale factor is "φ" in equation 16. of 
                    
                    NOWRAP!
                    [Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/pdf/2305.08891.pdf). 
                    
                    Guidance rescale factor should fix overexposure
                    when using zero terminal SNR. This is supported for basic text to image generation
                    when using --model-type "sd" but not inpainting, img2img, or --control-nets.
                    When using --model-type "sdxl" it is supported for basic generation, inpainting,
                    and img2img, unless --control-nets is specified in which case only inpainting is supported.
                    It is supported for --model-type "sdxl-pix2pix" but not --model-type "pix2pix".
                    For --model-type ltx2 it is sent as video guidance rescale, and as audio
                    rescale unless --ltx-audio-guidance-rescales is set. Omitting it on LTX
                    leaves the pipeline default of 0.7.
                    
                    NOWRAP!
                    (default: [0.0])"""
        )
    )

    actions.append(
        parser.add_argument(
            '-ifs', '--inference-steps', action='store', nargs='+',
            default=None,
            type=_type_inference_steps, metavar="INTEGER",
            help="""One or more inference steps values to try. The amount of inference (de-noising) steps
                    affects image clarity to a degree, higher values bring the image closer to what
                    the AI is targeting for the content of the image. Values between 30-40
                    produce good results, higher values may improve image quality and/or
                    change image content.

                    Omitting this lets the pipeline choose. RegionE uses 28.
                    Qwen-Image 2.1 uses 40, or the length of the checkpoint's sample
                    sigma list when it has one. Krea 2 uses 8 when the checkpoint is
                    distilled and 28 otherwise. HunyuanImage 2.1 uses 50, or 4 for the
                    refiner.
                    Kandinsky 5 Image uses 50. FLUX.3 uses 16 on the distilled
                    checkpoint and 50 on the base checkpoint. Kandinsky 6 video
                    uses 10 when the loaded scheduler is PiflowScheduler and 50
                    otherwise. MiniMax-H3 uses 30. That count includes the terminal
                    sigma, so the model runs one evaluation fewer.
                    
                    For --model-type ltx-video, omitted values follow the loaded
                    LTXPipeline __call__ defaults (typically guidance 3 and 50 steps).
                    A value you set is passed as written.
                    
                    For --model-type ltx2, omitting this uses the pipeline default
                    (30 on full LTX2Pipeline when neither --timesteps nor --sigmas
                    is set). A distilled checkpoint uses its sigma table length,
                    and a value you set resamples that table to that many steps.
                    --timesteps and --sigmas overwrite
                    the step count to the length of the resulting list.
                    
                    For --model-type wan, wan-animate, and wan-animate-2, omitted
                    values follow the loaded pipeline __call__ defaults when present.
                    
                    The generation step text shows auto when this option is omitted.
                    
                    NOWRAP!
                    (default: omitted)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-vl',
            '--video-lengths', action='store', nargs='+', default=None,
            dest='video_lengths', type=_type_video_length, metavar="SECONDS",
            help="""One or more clip lengths in seconds for video model types.
                    Each value will be tried in turn, and each combination
                    writes one clip.

                    LTX snaps the length to a frame count of 8k+1 at --video-fps.
                    Omit this option and LTX-2.5 predicts the length from the prompt.

                    Wan snaps to temporal*k+1 at --video-fps. The temporal
                    factor comes from the loaded VAE (4 on Wan 2.1). Cannot be
                    used with Wan video-to-video or --model-type wan-animate
                    and wan-animate-2, where the output follows the input clip.

                    Kandinsky 6 snaps the same way and is trained for 5 seconds
                    at 24 fps (121 frames). The clip includes audio. There is no
                    separate audio option.

                    MiniMax-H3 snaps up to the next 17n+5 frames at 24 fps. A request
                    can be 5 to 15 seconds. The clip comes out between 5.17 seconds
                    (124 frames) and 14.38 seconds (345 frames). Omit this option
                    and the clip is 124 frames, 5.17 seconds. The soundtrack is generated with
                    the video. There is no separate audio length.

                    NOWRAP!
                    (default: model chooses)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-vf',
            '--video-fps', action='store', nargs='+', default=None,
            dest='video_fps', type=_type_video_fps, metavar="FPS",
            help="""One or more output frame rates for video model types.
                    Each value will be tried in turn.

                    Defaults to 24 for --model-type ltx2, ltx-video, motif-video,
                    wan-animate-2, kandinsky5-video, kandinsky6-video, and minimax-h3-video;
                    15 for hyvideo-15; 16 for wan; and 30 for wan-animate.
                    minimax-h3-video always generates at 24 fps.

                    NOWRAP!
                    (default: model type default)"""
        )
    )

    actions.append(parser.add_argument(
        '-ts',
        '--timesteps', action='store', nargs='+', default=None,
        dest='timesteps', metavar='CSV_INT_OR_EXPRESSION', type=_type_video_timesteps,
        help='One or more comma-separated timestep schedules or "expr: ..." expressions. '
              'Expressions receive the scheduler default array as "timesteps". The schedule length '
              'sets the inference step count. Supported where the scheduler accepts a timestep '
              'schedule: FlowMatch Euler, DDPM, Euler, Heun, DPM-Solver, LCM, and TCD. '
              'MiniMax, Stable Cascade, and distilled Kandinsky 6 (PiFlow) '
              'do not take one. Cannot be combined with --sigmas.'))

    actions.append(parser.add_argument(
        '-q21nk',
        '--qwen21-no-kv-cache', action='store_const', const=False, default=None,
        dest='qwen21_use_kv_cache',
        help='Disable the Qwen-Image 2.1 key/value attention cache.'))

    actions.append(
        parser.add_argument(
            '-lxag',
            '--ltx-audio-guidance-scales', action='store', nargs='+', default=None,
            dest='ltx_audio_guidance_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""One or more audio CFG scales to try, for --model-type ltx2.
                    Each value will be tried in turn.

                    LTX encodes one prompt for both picture and soundtrack, then
                    applies a separate audio guidance scale. The authors suggest
                    keeping this higher than --guidance-scales (for example video
                    3 and audio 7 on a full scheduler).

                    Omit this option and audio copies --guidance-scales when that is
                    set. When both are omitted, a full checkpoint uses audio 7 and a
                    distilled checkpoint uses 1.

                    NOWRAP!
                    (default: copy video guidance)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxar',
            '--ltx-audio-guidance-rescales', action='store', nargs='+', default=None,
            dest='ltx_audio_guidance_rescales', metavar="FLOAT", type=_type_guidance_scale,
            help="""One or more audio guidance rescale factors to try, for
                    --model-type ltx2. Each value will be tried in turn.

                    Omit this option and audio copies --guidance-rescales when
                    that is set, otherwise the pipeline default of 0.7 is left
                    in place.

                    NOWRAP!
                    (default: copy --guidance-rescales)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxstg',
            '--ltx-stg-scales', action='store', nargs='+', default=None,
            dest='ltx_stg_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""One or more video spatio-temporal guidance scales for
                    --model-type ltx2. Each value will be tried in turn.
                    0 disables STG. LTX-2 full-transformer runs use 1 on
                    transformer block 28 (--ltx-stg-blocks); distilled
                    checkpoints default to 0 (off).

                    NOWRAP!
                    (default: 1 for full checkpoints, 0 for distilled)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxast',
            '--ltx-audio-stg-scales', action='store', nargs='+', default=None,
            dest='ltx_audio_stg_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""Audio spatio-temporal guidance scales for --model-type ltx2.
                    Each value will be tried in turn. Can be given on its own
                    without --ltx-stg-scales. Omit this option and audio copies
                    --ltx-stg-scales (or the checkpoint default when that is also
                    omitted).

                    NOWRAP!
                    (default: copy --ltx-stg-scales)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxm',
            '--ltx-modality-scales', action='store', nargs='+', default=None,
            dest='ltx_modality_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""Video modality-isolation guidance scales for --model-type ltx2.
                    Each value will be tried in turn. 1 disables it.
                    LTX-2 full-transformer runs use 3; distilled checkpoints
                    default to 1 (off).

                    NOWRAP!
                    (default: 3 for full checkpoints, 1 for distilled)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxam',
            '--ltx-audio-modality-scales', action='store', nargs='+', default=None,
            dest='ltx_audio_modality_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""Audio modality-isolation guidance scales for --model-type ltx2.
                    Each value will be tried in turn. Can be given on its own
                    without --ltx-modality-scales. Omit this option and audio
                    copies --ltx-modality-scales (or the checkpoint default when
                    that is also omitted).

                    NOWRAP!
                    (default: copy --ltx-modality-scales)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxsb',
            '--ltx-stg-blocks', action='store', nargs='+', default=None,
            dest='ltx_stg_blocks', metavar="BLOCKS", type=_type_stg_blocks,
            help="""Transformer block indices for spatio-temporal guidance.
                    One comma-separated list, for example 28. Several lists are
                    tried in turn. When video or audio STG is greater than 0 and
                    this is omitted, block 28 is used.

                    NOWRAP!
                    (default: 28 when STG is on)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxnct',
            '--ltx-no-cross-timestep', action='store_false', default=None,
            dest='ltx_use_cross_timestep',
            help="""Use the LTX-2.0 cross-modality timestep. LTX-2.3 and LTX-2.5
                    leave this on."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxlu',
            '--ltx-latent-upscale', action='store', nargs='?', const=True, default=False,
            dest='ltx_latent_upscale', metavar="URI",
            help="""Run LTX-2 as one two-stage generation, the way --sdxl-refiner
                    runs after the base pass. --output-size is required. It is the finished clip,
                    and both sides are rounded down to a multiple of 64. The first pass denoises
                    at half of that size, the checkpoint latent upsampler doubles
                    the video latents, and a short second pass refines them at the
                    full size. The same prompt, seed, and image seed are used.
                    If a URI is specified, it is used as the latent upsampler,
                    for example repo/model;subfolder=latent_upsampler.
                    The URI accepts revision, variant, subfolder, and weight-name.
                    "weight-name" selects one file; "subfolder" is that file's directory.
                    The upsampler
                    uses the main model's dtype.
                    Stage-2 sigmas default to the published 3-value table, and
                    stage-2 guidance defaults to 1. See --ltx-stage-sigmas,
                    --ltx-noise-scales, --ltx-stage-guidance-scales, and --ltx-stage-loras."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxlm',
            '--ltx-latent-upscale-mode', action='store', default='spatial',
            dest='ltx_latent_upscale_mode', choices=['spatial', 'temporal'], metavar='MODE',
            help="""How --ltx-latent-upscale operates. spatial (default) doubles width and height.
                    temporal runs the LTX-2.5 DFR spatial stages and then doubles the frame rate and
                    frame count once using the temporal_latent_upsampler selected by its URI."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxtr',
            '--ltx-temporal-upscale-rounds', action='store', default=1,
            dest='ltx_temporal_upscale_rounds', type=int, choices=[1, 2], metavar='ROUNDS',
            help="""Number of temporal DFR rounds (1 doubles the frames; 2 quadruples them).
                    Applies only with --ltx-latent-upscale-mode temporal."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxss',
            '--ltx-stage-sigmas', action='store', nargs='+', default=None,
            dest='ltx_stage_sigmas', metavar="CSV_FLOAT_OR_EXPRESSION", type=_type_sigmas,
            help="""Sigma schedule for the --ltx-latent-upscale refine pass. Same
                    syntax as --sigmas. Each schedule will be tried in turn.
                    The default is the published 3-value stage-2 table."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxns',
            '--ltx-noise-scales', action='store', nargs='+', default=None,
            dest='ltx_noise_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""Noise mixed back into the upscaled latents before the refine
                    pass. Each value will be tried in turn. The default is the
                    first stage-2 sigma."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxsg',
            '--ltx-stage-guidance-scales', action='store', nargs='+', default=None,
            dest='ltx_stage_guidance_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""Video guidance for the --ltx-latent-upscale refine pass.
                    Each value will be tried in turn. The default is 1
                    (unguided), which is what the distilled refine is trained
                    for."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxsag',
            '--ltx-stage-audio-guidance-scales', action='store', nargs='+', default=None,
            dest='ltx_stage_audio_guidance_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""Audio guidance for the --ltx-latent-upscale refine pass.
                    Each value will be tried in turn. Omit this option and
                    audio copies --ltx-stage-guidance-scales."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxsl',
            '--ltx-stage-loras', nargs='+', action='store', default=None,
            dest='ltx_stage_lora_uris', metavar="LORA_URI",
            help="""LoRAs loaded for the --ltx-latent-upscale refine pass only, then
                    removed. Several URIs are all loaded for that pass. Same URI
                    as --loras. The LTX-2.5 full-transformer recipe uses
                    Lightricks/LTX-2.5-Diffusers;weight-name=ltx-2.5-22b-distilled-lora-450-bf16.safetensors.
                    The distilled two-stage recipe does not set this."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxvd',
            '--ltx-video-decoder', action='store', default=None, metavar="DECODER",
            dest='ltx_video_decoder', choices=['conv', 'diffusion'],
            help="""How an LTX-2 clip is decoded. conv is the convolutional VAE.
                    diffusion is the diffusion decoder in the checkpoint's
                    diffusion_decoder folder. The decode is part of the same
                    generation. Linux uses the NATTEN kernel downloaded through the
                    kernels package; leave DIFFUSERS_DISABLE_REMOTE_CODE unset.
                    Windows has no NATTEN build. That window runs with Triton when
                    it is installed, including the triton-windows extra. Without
                    Triton the same window is gathered in PyTorch. The FlexAttention
                    mask does not fit in GPU memory."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxdd',
            '--ltx-diffusion-decoder', action='store', default=None, metavar='URI',
            dest='ltx_diffusion_decoder',
            help="""Optional URI for the LTX-2 diffusion decoder used by
                    --ltx-video-decoder diffusion. When omitted, the decoder is
                    loaded from the main checkpoint's diffusion_decoder subfolder.
                    The URI accepts revision, subfolder, and dtype, for example
                    repo/model;subfolder=diffusion_decoder;dtype=bfloat16."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxdt',
            '--ltx-diffusion-decode-tile', action='store', default=None, metavar='WIDTHxHEIGHTxFRAMES',
            dest='ltx_diffusion_decode_tile', type=_type_ltx_diffusion_decode_tile,
            help="""Tile size for --ltx-video-decoder diffusion. The value is
                    WIDTHxHEIGHTxFRAMES, WIDTHxFRAMES, or a frame count.
                    384x384x24 is used when this is omitted and the NATTEN
                    kernel is unavailable. Sizes snap to 8 pixels and 2 frames.
                    Omit it when NATTEN is available and the decoder is not tiled."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxdts',
            '--ltx-decode-timesteps', action='store', nargs='+', default=None,
            dest='ltx_decode_timesteps', metavar="FLOAT", type=_type_guidance_scale,
            help="""Decode timestep for the LTX video decode. Several values are
                    tried in turn."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxdns',
            '--ltx-decode-noise-scales', action='store', nargs='+', default=None,
            dest='ltx_decode_noise_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""Decode noise scale for the LTX video decode. Several values
                    are tried in turn."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxcrf',
            '--ltx-image-crfs', action='store', nargs='+', default=None,
            dest='ltx_image_crfs', metavar="INTEGER", type=_type_image_crf,
            help="""H.264 CRF used to recompress an LTX conditioning still before
                    it is encoded. Each value will be tried in turn. Omit this
                    option to keep the pipeline default (18 on LTX-2.5). 0 skips
                    recompression."""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxmin',
            '--ltx-video-min-seconds', action='store', nargs='+', default=None,
            dest='ltx_video_min_seconds', metavar="SECONDS", type=_type_video_fps,
            help="""Lower bounds, in seconds, for the LTX-2.5 duration head.
                    Give the same number of values as --ltx-video-max-seconds.
                    The value in each position is used with the upper bound in
                    that position:

                    NOWRAP!
                    --ltx-video-min-seconds 2 4 --ltx-video-max-seconds 6 8

                    That writes two clips, one from 2 to 6 seconds and one from
                    4 to 8. A single value with the other option omitted uses
                    that option's pipeline default, 20 for the upper bound.
                    Several values require the same number of upper bounds.
                    Each bound pair is then tried in turn with the other
                    arguments. Both options apply only when --video-lengths
                    is omitted.

                    NOWRAP!
                    (default: None; 1 when only an upper bound is given)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-lxmax',
            '--ltx-video-max-seconds', action='store', nargs='+', default=None,
            dest='ltx_video_max_seconds', metavar="SECONDS", type=_type_video_fps,
            help="""Upper bounds, in seconds, for the LTX-2.5 duration head.
                    Give the same number of values as --ltx-video-min-seconds.
                    The value in each position is used with the lower bound in
                    that position:

                    NOWRAP!
                    --ltx-video-min-seconds 2 4 --ltx-video-max-seconds 6 8

                    That writes two clips, one from 2 to 6 seconds and one from
                    4 to 8. A single value with the other option omitted uses
                    that option's pipeline default, 1 for the lower bound.
                    Several values require the same number of lower bounds.
                    Each bound pair is then tried in turn with the other
                    arguments. Both options apply only when --video-lengths
                    is omitted.

                    NOWRAP!
                    (default: None; 20 when only a lower bound is given)"""
        )
    )

    actions.append(
        parser.add_argument(
            '-ppe',
            '--pipeline-prompt-enhance', action='store', nargs='?', const=True, default=None,
            dest='pipeline_prompt_enhance', metavar="TEXT",
            help=f"""Rewrite the prompt with the text encoder already loaded for this
                    pipeline, before denoising. With no value, dgenerate picks a
                    built-in system prompt. A value is used as that system prompt.
                    file:path reads that prompt from a UTF-8 text file (quote the
                    value on the shell when the path contains spaces).
                    Image families use the built-in text-to-image prompt. Qwen-Image
                    edit, Qwen-Image layered, Qwen-Image 2.1, Flux.2, and Kandinsky 5
                    image editing use the built-in edit prompt when the text encoder
                    can see an input image. Kandinsky 5 video uses a shot prompt, and
                    an image-to-video prompt when a first frame is present.
                    Kandinsky 6 video accepts the flag with no value, or with one
                    system prompt for that generation. The --pipeline-prompt-enhance-*
                    sampling options apply to that rewrite. The flag turns on the pipeline's own
                    expand_prompts, including the first frame when one was given.
                    A token counter is shown while it writes, then the rewritten prompt
                    is logged. With CPU offload,
                    that rewrite keeps on the GPU only the text-encoder layers
                    that fit in free dedicated memory, then restores the offload
                    hooks. --max-sequence-length still applies. The text encoder
                    stays loaded either way, because denoising uses it too.
                    --model-type flux3 runs its Qwen3.5 prompt upsampler only when
                    this flag is set. With no value the upsampler keeps its own
                    system prompt. A value replaces that system prompt for the
                    generation. Omitting the sampling options decodes greedily.
                    Temperature, top-p, top-k, presence penalty, token limits,
                    seeds, and GPU headroom apply to that rewrite when set.
                    A token counter is shown while it writes, then the rewritten prompt
                    is logged. Without the flag the
                    prompt is encoded as given and the upsampler is not loaded.
                    On LTX-2 this turns on the optional Gemma prompt enhancer.
                    With no value the enhancer is google/gemma-4-E2B-it and
                    LTX-2.5 selects its text-to-video or image-to-video system
                    prompt from the conditioning input. A value replaces that
                    system prompt. The rewritten prompt is logged.
                    --prompt-upsampler names a different upsampler
                    for LTX-2 and FLUX.3. LTX-Video (T5) is not supported.
                    Supported --model-type values: {_textprocessing.oxford_comma(_pipelinewrapper.PIPELINE_PROMPT_ENHANCE_MODEL_TYPES, "and")}.
                    Any other --pipeline-prompt-enhance-* option, including
                    --pipeline-prompt-enhance-seeds, turns enhancement on with
                    the built-in system prompt when this flag is omitted.
                    This is separate from --prompt-upscaler."""
        )
    )

    enhance_seed_options = parser.add_mutually_exclusive_group()

    actions.append(
        enhance_seed_options.add_argument(
            '-ppes',
            '--pipeline-prompt-enhance-seeds', action='store', nargs='+', default=None,
            dest='pipeline_prompt_enhance_seeds', metavar='SEED', type=_type_seeds,
            help="""One or more seeds for prompt enhancement. Each value is tried
                    in turn with the other arguments, including --seeds.
                    These seeds are used only by the enhancer. The image or video
                    still uses --seeds or --gen-seeds. When omitted, the enhancer
                    uses that generation seed. Also turns --pipeline-prompt-enhance
                    on when that flag is omitted. FLUX.3 and Kandinsky 6 video
                    apply this to that generation's rewrite."""
        )
    )

    actions.append(
        enhance_seed_options.add_argument(
            '-ppeg',
            '--pipeline-prompt-enhance-gen-seeds', action='store', default=None,
            dest='pipeline_prompt_enhance_seeds', metavar='COUNT', type=_type_gen_seeds,
            help="""Generate COUNT random seeds for prompt enhancement.
                    This may not be used with --pipeline-prompt-enhance-seeds.
                    The generated seeds override --seeds and --gen-seeds for the
                    enhancer only. Also turns --pipeline-prompt-enhance on when
                    that flag is omitted. FLUX.3 and Kandinsky 6 video apply
                    this to that generation's rewrite."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ppet',
            '--pipeline-prompt-enhance-temperature', action='store', default=None,
            dest='pipeline_prompt_enhance_temperature', metavar='FLOAT',
            type=_type_non_negative_float,
            help="""Sampling temperature for --pipeline-prompt-enhance. Image
                    families use the pipeline text encoder. LTX-2 passes this to
                    the Gemma enhancer or text-encoder fallback. Omitting it keeps
                    the default for that model type. Any --pipeline-prompt-enhance-*
                    option turns prompt enhancement on when the flag itself is omitted.
                    FLUX.3 and Kandinsky 6 video apply this to that
                    generation's rewrite."""
        )
    )
    actions.append(
        parser.add_argument(
            '-ppetp',
            '--pipeline-prompt-enhance-top-p', action='store', default=None,
            dest='pipeline_prompt_enhance_top_p', metavar='FLOAT', type=float,
            help="""Nucleus top-p for --pipeline-prompt-enhance. Must be greater
                    than 0 and at most 1. Also turns --pipeline-prompt-enhance on
                    when that flag is omitted. FLUX.3 and Kandinsky 6 video
                    apply this to that generation's rewrite."""
        )
    )
    actions.append(
        parser.add_argument(
            '-ppetk',
            '--pipeline-prompt-enhance-top-k', action='store', default=None,
            dest='pipeline_prompt_enhance_top_k', metavar='INT',
            type=_type_non_negative_integer,
            help="""Top-k for --pipeline-prompt-enhance. 0 turns top-k off.
                    Also turns --pipeline-prompt-enhance on when that flag is omitted.
                    FLUX.3 and Kandinsky 6 video apply this to that
                    generation's rewrite."""
        )
    )
    actions.append(
        parser.add_argument(
            '-ppep',
            '--pipeline-prompt-enhance-presence-penalty', action='store', default=None,
            dest='pipeline_prompt_enhance_presence_penalty', metavar='FLOAT', type=float,
            help="""Presence penalty for --pipeline-prompt-enhance sampling.
                    Also turns --pipeline-prompt-enhance on when that flag is omitted.
                    FLUX.3 and Kandinsky 6 video apply this to that
                    generation's rewrite."""
        )
    )
    actions.append(
        parser.add_argument(
            '-ppemax',
            '--pipeline-prompt-enhance-max-new-tokens', action='store', default=None,
            dest='pipeline_prompt_enhance_max_new_tokens', metavar='INT',
            type=_type_positive_int,
            help="""Maximum new tokens for one --pipeline-prompt-enhance rewrite.
                    Also turns --pipeline-prompt-enhance on when that flag is omitted.
                    FLUX.3 and Kandinsky 6 video apply this to that
                    generation's rewrite."""
        )
    )
    actions.append(
        parser.add_argument(
            '-ppemin',
            '--pipeline-prompt-enhance-min-new-tokens', action='store', default=None,
            dest='pipeline_prompt_enhance_min_new_tokens', metavar='INT',
            type=_type_non_negative_integer,
            help="""Minimum new tokens before end-of-sequence is allowed.
                    Also turns --pipeline-prompt-enhance on when that flag is omitted.
                    FLUX.3 and Kandinsky 6 video apply this to that
                    generation's rewrite."""
        )
    )
    actions.append(
        parser.add_argument(
            '-ppeh',
            '--pipeline-prompt-enhance-gpu-headroom', action='store', default=None,
            dest='pipeline_prompt_enhance_gpu_headroom', metavar='GIB',
            type=_type_non_negative_float,
            help="""GiB of free GPU memory to leave unused when splitting the
                    text encoder across GPU and CPU, on top of 10 percent of
                    free memory. The default is 2. Packed integer weights also
                    reserve room for the bf16 copy of the largest matrix, which
                    the speed test allocates on the GPU. Raise it when the rewrite
                    runs out of memory. Lower it to keep more layers on the GPU.
                    Also turns --pipeline-prompt-enhance on when that flag is omitted.
                    FLUX.3 splits the prompt upsampler. Kandinsky 6 video splits
                    the text encoder."""
        )
    )

    actions.append(
        parser.add_argument(
            '-puu',
            '--prompt-upsampler', action='store', default=None, metavar="URI",
            dest='prompt_upsampler',
            help="""Prompt upsampler URI. The arguments match --transformer:
                    revision, variant, subfolder, dtype, quantizer, and compile.
                    weight-name selects one .gguf or .safetensors file in the
                    repository or folder. mmproj is the llama.cpp vision tower
                    loaded beside a GGUF: that file's path or URL, including a
                    blob or resolve link. A file name is not looked up beside
                    the language file or in its repository. compile=true
                    compiles its decoder layers. It loads a Transformers causal or
                    image-to-text model, not the denoiser. A repository load uses
                    that repository's config and processor. A GGUF or safetensors
                    quant uses a configuration dgenerate ships for that shape.
                    A config.json next to the quant is not read. mmproj is only
                    the file named on the URI.
                    For example google/gemma-4-E2B-it or
                    google/gemma-4-E2B-it;quantizer="sdnq;type=int4" or
                    unsloth/gemma-4-E4B-it-GGUF;weight-name=gemma-4-E4B-it-Q4_K_M.gguf;mmproj=https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/mmproj-F16.gguf.
                    Setting this turns prompt enhancement on and loads that model
                    instead of the default. --model-type ltx2 defaults to
                    google/gemma-4-E2B-it when only --pipeline-prompt-enhance is
                    set. --model-type flux3 defaults to the checkpoint Qwen3.5
                    prompt upsampler. Models that rewrite with the diffusion
                    text encoder, including kandinsky6-video, reject this option.
                    A value on --pipeline-prompt-enhance replaces the built-in
                    system prompt for that generation on LTX-2, FLUX.3, and
                    Kandinsky 6."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnlg',
            '--wan-low-noise-guidance-scales', action='store', nargs='+', default=None,
            dest='wan_low_noise_guidance_scales', metavar="FLOAT", type=_type_guidance_scale,
            help="""CFG scales for the Wan 2.2 MoE low-noise expert. When
                    omitted, that expert copies --guidance-scales."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnbr',
            '--wan-boundary-ratios', action='store', nargs='+', default=None,
            dest='wan_boundary_ratios', metavar="FLOAT", type=_type_guidance_scale,
            help="""MoE expert switch points for Wan 2.2. Values are 0 to 1.
                    When omitted the checkpoint value is kept."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnet',
            '--wan-expand-timesteps', action='store_true', default=None,
            dest='wan_expand_timesteps',
            help="""Enable per-token timestep expansion on Wan 2.2."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wntf',
            '--wan-second-transformer', action='store', default=None,
            metavar="TRANSFORMER_URI", dest='wan_second_transformer_uri',
            help="""Replacement URI for the Wan 2.2 MoE low-noise transformer,
                    the same grammar as --transformer, including GGUF files."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wncs',
            '--wan-conditioning-scales', action='store', nargs='+', default=None,
            dest='wan_conditioning_scales', metavar="FLOAT_OR_CSV",
            type=_type_wan_conditioning_scale,
            help="""VACE conditioning scales. A single float is one scale.
                    A comma-separated list is a per-VACE-layer scale. Multiple
                    values are tried in turn."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnam',
            '--wan-animate-mode', action='store', default=None, metavar="MODE",
            dest='wan_animate_mode', choices=['animate', 'replace'],
            help="""Wan-Animate mode. animate is character animation.
                    replace needs wan-background= and mask= clips."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnsl',
            '--wan-segment-frame-lengths', action='store', nargs='+', default=None,
            dest='wan_segment_frame_lengths', metavar="INTEGER",
            type=_type_segment_frames,
            help="""Wan-Animate segment lengths. Each value must be 4N+1.
                    The default is 77 for wan-animate and 81 for wan-animate-2."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnpf',
            '--wan-prev-segment-frames', action='store', nargs='+', default=None,
            dest='wan_prev_segment_frames', metavar="INTEGER",
            type=_type_segment_frames,
            help="""Previous-segment overlap frames for Wan-Animate.
                    1 or 5 is recommended. The default is 1."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnmb',
            '--wan-motion-encode-batch-size', action='store', nargs='+', default=None,
            dest='wan_motion_encode_batch_sizes', metavar="INTEGER",
            type=_type_segment_frames,
            help="""Motion-encoder batch size for Wan-Animate. Larger values
                    use more memory and can be faster. Wan-Animate-2 does not
                    use this."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnap',
            '--wan-animate-preprocess', action='store_true', default=False,
            dest='wan_animate_preprocess',
            help="""Derive wan-pose= and wan-face= from a wan-driving= clip.
                    Pose uses the openpose processor. Face uses the yolo
                    processor in crop mode (Bingsu/adetailer face_yolov8n.pt,
                    square crop-scale=1.4). The derived frames are kept in
                    memory. Custom plugins can be used instead with
                    --wan-pose-image-processors and
                    --wan-face-image-processors on wan-driving=."""
        )
    )

    actions.append(
        parser.add_argument(
            '-wnapo',
            '--wan-animate-preprocess-output', action='store_true', default=False,
            dest='wan_animate_preprocess_output',
            help="""Write the pose and face clips derived by --wan-animate-preprocess
                    to the directory given by --output-path. A name that already
                    exists receives a _duplicate_ suffix. Off by default."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ifs2', '--second-model-inference-steps', action='store', nargs='+', default=None, metavar="INTEGER",
            type=_type_inference_steps,
            help=f"""One or more inference step counts for the SDXL refiner or Stable Cascade decoder
                     when in use. When omitted, an SDXL refiner uses the base step count,
                     including when that count is chosen automatically. Stable Cascade uses
                     {_pipelinewrapper.constants.DEFAULT_S_CASCADE_DECODER_INFERENCE_STEPS}.
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-gs2', '--second-model-guidance-scales', action='store', nargs='+', default=None, metavar="FLOAT",
            type=_type_guidance_scale,
            help=f"""One or more guidance scales for the SDXL refiner or Stable Cascade decoder
                     when in use. When omitted, an SDXL refiner uses the base guidance scale,
                     including when that scale is chosen automatically. Stable Cascade uses
                     {_pipelinewrapper.constants.DEFAULT_S_CASCADE_DECODER_GUIDANCE_SCALE}.
                     """
        )
    )

    actions.append(
        parser.add_argument(
            '-sir', '--sdxl-refiner-sigmas', action='store', nargs='+',
            default=None,
            metavar="CSV_FLOAT_OR_EXPRESSION", type=_type_sigmas,
            help="""See: --sigmas, but for the SDXL Refiner."""
        )
    )

    actions.append(
        parser.add_argument(
            '-ds', '--denoising-start', action='store', default=None, metavar="FLOAT",
            dest='denoising_start', type=_type_denoising_fraction,
            help="""Fraction of total timesteps at which denoising should start (0.0 to 1.0). 
                    This allows you to skip the early denoising steps and start denoising from 
                    a specific point in the noise schedule. Useful for cooperative denoising 
                    workflows where one model handles the initial denoising and another model 
                    refines the result.
                    
                    Scheduler Compatibility:
                    
                    For SD 1.5 models, only stateless schedulers are supported:
                    
                    NOWRAP!
                    * EulerDiscreteScheduler
                    * LMSDiscreteScheduler
                    * EDMEulerScheduler
                    * DPMSolverMultistepScheduler
                    * DDIMScheduler
                    * DDPMScheduler
                    * PNDMScheduler
                    
                    For SDXL and Kolors models, all schedulers are supported via native denoising_start/denoising_end.
                    
                    For SD3, Flux, Flux.2, FLUX.3, Qwen-Image, Qwen-Image 2.1, Krea 2,
                    HunyuanImage 2.1, Kandinsky 5 Image, and Z-Image, FlowMatchEulerDiscreteScheduler is supported.
                    --model-type minimax-h3-image does not support --denoising-start.
                    Its six steps each have their own output head.
                    
                    NOWRAP!
                    Example: --denoising-start 0.8
                    
                    A value of 0.8 means denoising will start at 80 percent through the total timesteps, 
                    effectively skipping the first 80 percent of the normal denoising process."""
        )
    )

    actions.append(
        parser.add_argument(
            '-de', '--denoising-end', action='store', default=None, metavar="FLOAT",
            dest='denoising_end', type=_type_denoising_fraction,
            help="""Fraction of total timesteps at which denoising should end (0.0 to 1.0). 
                    This allows you to stop denoising early, leaving the output in a partially 
                    noisy state. Useful for generating noisy latents that can be saved with 
                    --image-format pt/pth/safetensors and passed to another model or generation 
                    stage using the "latents: ..." or "img2img.png;latents=..." syntax of 
                    --image-seeds.
                    
                    Scheduler Compatibility:
                    
                    For SD 1.5 models, only stateless schedulers are supported:
                    
                    NOWRAP!
                    * EulerDiscreteScheduler
                    * LMSDiscreteScheduler
                    * EDMEulerScheduler
                    * DPMSolverMultistepScheduler
                    * DDIMScheduler
                    * DDPMScheduler
                    * PNDMScheduler
                    
                    For SDXL and Kolors models, all schedulers are supported via native denoising_start/denoising_end.
                    
                    For SD3, Flux, Flux.2, FLUX.3, Qwen-Image, Qwen-Image 2.1, Krea 2,
                    HunyuanImage 2.1, Kandinsky 5 Image, and Z-Image, FlowMatchEulerDiscreteScheduler is supported.
                    --model-type minimax-h3-image does not support --denoising-end.
                    Its six steps each have their own output head.
                    
                    NOWRAP!
                    Example: --denoising-end 0.5
                    
                    A value of 0.5 means denoising will stop at 50 percent through the total timesteps, 
                    leaving the result partially noisy for further processing by another model."""
        )
    )

    return parser, actions


class DgenerateUsageError(Exception):
    """
    Raised by :py:func:`.parse_args` and :py:func:`.parse_known_args` on argument usage errors.
    """
    pass


class DgenerateArguments(_renderloopconfig.RenderLoopConfig):
    """
    Represents dgenerate's parsed command line arguments, can be used
    as a configuration object for :py:class:`dgenerate.renderloop.RenderLoop`.
    """

    plugin_module_paths: _types.Paths
    """
    Plugin module paths ``--plugin-modules``
    """

    verbose: bool = False
    """
    Enable debug output? ``-v/--verbose``
    """

    global_config: _types.OptionalPath = None
    """
    global config file path.
    """

    def __init__(self):
        super().__init__()
        self.plugin_module_paths = []


_, _actions = _create_parser()

_attr_name_to_option = {a.dest: a.option_strings[-1] if a.option_strings else a.dest for a in _actions}

_all_valid_options = set()

for action in _actions:
    if action.option_strings:
        _all_valid_options.update(action.option_strings)


def is_valid_option(option: str):
    """
    Check if an option string is a valid option name in the parser.

    :param option: The option name, short or long opt.
    :return: ``True`` or ``False``
    """
    return option in _all_valid_options


_MODEL_FILE_SUFFIXES = (
    '.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.gguf', '.onnx',
)
_HELP_FLAGS = frozenset({'-h', '--help'})


def help_requested(args: collections.abc.Sequence[str] | None) -> bool:
    """True when ``args`` asks for ``-h`` / ``--help``."""
    if not args:
        return False
    end = args.index('--') if '--' in args else len(args)
    return any(arg.split('=', 1)[0] in _HELP_FLAGS for arg in args[:end])


def looks_like_model_path(token: str) -> bool:
    """True when ``token`` is a model slug, URL, folder, or checkpoint path."""
    if not token or token.startswith('-'):
        return False
    lowered = token.lower()
    if lowered.endswith('.py'):
        return False
    if lowered.startswith(('http://', 'https://')):
        return True
    if lowered.endswith(_MODEL_FILE_SUFFIXES):
        return True
    if os.path.isdir(token):
        if os.path.isfile(os.path.join(token, 'model_index.json')):
            return True
        if os.path.isfile(os.path.join(token, '__init__.py')):
            return False
        return True
    if os.path.isfile(token):
        return False
    if token.count('/') == 1 and '\\' not in token:
        left, right = token.split('/')
        return bool(left and right)
    return '\\' in token


def _option_arities() -> dict[str, int | str]:
    arities: dict[str, int | str] = {'-h': 0, '--help': 0}
    for action in _actions:
        if not action.option_strings:
            continue
        if action.nargs == 0:
            arity: int | str = 0
        elif action.nargs is None:
            arity = 1
        else:
            arity = action.nargs
        for option in action.option_strings:
            arities[option] = arity
    return arities


def reclaim_trailing_model_path(
        args: collections.abc.Sequence[str] | None) -> list[str]:
    """
    Move a trailing model slug in front of options that would otherwise swallow it.

    ``nargs='+'`` options consume every following non-option. When the model is
    written after those values, put it back in the positional slot.
    """
    args = list(args or [])
    if len(args) < 2 or not args[0].startswith('-'):
        return args

    end = args.index('--') if '--' in args else len(args)
    if end < 2:
        return args
    last_index = end - 1
    last = args[last_index]
    if last.startswith('-') or not looks_like_model_path(last):
        return args

    arities = _option_arities()
    index = 0
    last_is_single_value = False
    while index < end:
        token = args[index]
        if not token.startswith('-') or token == '-':
            index += 1
            continue
        name, has_attached, _attached = token.partition('=')
        arity = arities.get(name)
        if arity is None or has_attached or arity == 0:
            index += 1
            continue
        if arity == 1:
            if index + 1 == last_index:
                last_is_single_value = True
            index += 2 if index + 1 < end else 1
            continue
        index += 1
        consumed = 0
        max_count = arity if isinstance(arity, int) else None
        while index < end and not str(args[index]).startswith('-'):
            if (index == last_index
                    and looks_like_model_path(args[index])
                    and max_count is None):
                break
            if max_count is not None and consumed >= max_count:
                break
            consumed += 1
            index += 1
    if last_is_single_value:
        return args
    model = args.pop(last_index)
    args.insert(0, model)
    return args


def plugin_path_is_missing(path: str) -> bool:
    """True when ``path`` is neither an existing file/folder nor an importable module."""
    if not path:
        return True
    if os.path.exists(path):
        return False
    looks_like_path = (
        os.path.isabs(path)
        or os.path.sep in path
        or (os.path.altsep and os.path.altsep in path)
        or path.endswith('.py')
    )
    if looks_like_path:
        return True
    try:
        return importlib.util.find_spec(path) is None
    except (ImportError, ModuleNotFoundError, ValueError):
        return True


def config_attribute_name_to_option(name):
    """
    Convert an attribute name of :py:class:`.DgenerateArguments` into its command line option name.

    :param name: the attribute name
    :return: the command line argument name as a string
    """
    return _attr_name_to_option[name]


def get_raw_help_text(option: str) -> str:
    """
    Get the raw help text for a given command line option.

    This text will not be formatted in any way, and may be
    indented as is defined in source code.

    You should utilize :py:func:`inspect.cleandoc` and
    :py:func:`dgenerate.textprocessing.wrap_paragraphs` to
    format the text if displaying it to the user is intended.

    :param option: The command line option name, short or long opt.
    :return: The help text for the option.
    :raises ValueError: If the option is not valid.
    """
    if not is_valid_option(option):
        raise ValueError(f"Unknown option: {option}")

    for a in _actions:
        if option in a.option_strings:
            return a.help

    raise ValueError(f"Option {option} not found in actions.")


def _parse_args(args=None, print_usage=True, overrides: dict[str, typing.Any] | None = None) -> DgenerateArguments:
    parser = _create_parser(prints_usage=print_usage)[0]
    args = reclaim_trailing_model_path(sys.argv[1:] if args is None else args)
    args = parser.parse_args(args, namespace=DgenerateArguments())
    if overrides:
        args.set_from(overrides, missing_value_throws=False)
    args.check(config_attribute_name_to_option)
    return args


def _check_unknown_args(args: typing.Sequence[str], log_error: bool):
    # this treats the model argument as optional

    parser = _create_parser(add_model=True, add_help=False, prints_usage=False)[0]
    try:
        # try first to parse without adding a fake model argument
        parser.parse_args(args)
    except argparse.ArgumentTypeError as e:
        if log_error:
            _messages.log(parser.format_usage().rstrip())
            _messages.error(str(e).strip())

        raise DgenerateUsageError(str(e)) from e
    except argparse.ArgumentError:
        try:
            # try again one more time with a fake model argument
            parser.parse_args(['fake_model'] + list(args))
        except (argparse.ArgumentTypeError,
                argparse.ArgumentError) as e:

            # truly erroneous command line
            if log_error:
                _messages.log(parser.format_usage().rstrip())
                _messages.error(str(e).strip())

            raise DgenerateUsageError(str(e)) from e


def parse_templates_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--templates-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """
    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--templates-help', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.templates_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.templates_help, unknown


def parse_directives_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--directives-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """
    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--directives-help', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.directives_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.directives_help, unknown


def parse_functions_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--functions-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the specific
     argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """
    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--functions-help', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.functions_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.functions_help, unknown


def parse_plugin_modules(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--plugin-modules`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :raise DgenerateUsageError: If no argument values were provided.

    :return: (values | ``None``, unknown_args_list)
    """

    if args is None:
        args = list(sys.argv[1:])
    args = reclaim_trailing_model_path(args)

    try:
        parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
        parser.add_argument('--plugin-modules', action='store', default=None, nargs="+")
        parsed, unknown = parser.parse_known_args(args)
    except argparse.ArgumentError as e:
        raise DgenerateUsageError(e) from e

    if parsed.plugin_modules is not None:
        missing = [path for path in parsed.plugin_modules if plugin_path_is_missing(path)]
        if missing:
            raise DgenerateUsageError(
                f'Plugin module path does not exist: {missing[0]}')

    if parsed.plugin_modules is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.plugin_modules, unknown


def parse_quantizer_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--quantizer-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the specific
     argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """

    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--quantizer-help', action='store', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.quantizer_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.quantizer_help, unknown


def parse_image_processor_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--image-processor-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the specific
     argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """

    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--image-processor-help', action='store', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.image_processor_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.image_processor_help, unknown


def parse_prompt_weighter_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--prompt-weighter-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """

    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--prompt-weighter-help', action='store', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.prompt_weighter_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.prompt_weighter_help, unknown


def parse_latents_processor_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--latents-processor-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """

    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--latents-processor-help', action='store', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.latents_processor_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.latents_processor_help, unknown


def parse_prompt_upscaler_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--prompt-upscaler-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """

    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--prompt-upscaler-help', action='store', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.prompt_upscaler_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.prompt_upscaler_help, unknown


def parse_sub_command(
        args: collections.abc.Sequence[str] | None = None) -> tuple[str | None, list[str]]:
    """
    Retrieve the ``--sub-command`` argument value

    :param args: command line arguments

    :raise DgenerateUsageError: If no argument value was provided.

    :return: (value | ``None``, unknown_args_list)
    """

    try:
        parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
        parser.add_argument('--sub-command', action='store', default=None)
        parsed, unknown = parser.parse_known_args(args)
    except argparse.ArgumentError as e:
        raise DgenerateUsageError(e) from e

    return parsed.sub_command, unknown


def parse_offline_mode(
        args: collections.abc.Sequence[str] | None = None) -> tuple[bool, list[str]]:
    """
    Parse out ``-ofm/--offline-mode``

    :param args: command line arguments

    :raise DgenerateUsageError: On argument error.

    :return: (value, unknown_args_list)
    """

    try:
        parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
        parser.add_argument('-ofm', '--offline-mode', action='store_true', default=False)
        parsed, unknown = parser.parse_known_args(args)
    except argparse.ArgumentError as e:
        raise DgenerateUsageError(e) from e

    return parsed.offline_mode, unknown


def parse_auth_token(
        args: collections.abc.Sequence[str] | None = None) -> tuple[str | None, list[str]]:
    """
    Retrieve the ``-atk/--auth-token`` argument value.

    An empty value is treated as no token, so it does not override ``HF_TOKEN``
    or a saved Hugging Face login.

    :param args: command line arguments

    :raise DgenerateUsageError: If no argument value was provided.

    :return: (value | ``None``, unknown_args_list)
    """

    args = list(sys.argv[1:] if args is None else args)
    try:
        parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
        parser.add_argument('-atk', '--auth-token', action='store', default=None)
        parsed, unknown = parser.parse_known_args(args)
    except argparse.ArgumentError as e:
        # --help must still print when --auth-token has no value.
        if help_requested(args):
            return None, args
        raise DgenerateUsageError(e) from e

    token = parsed.auth_token.strip() if isinstance(parsed.auth_token, str) else None
    return (token or None), unknown


def parse_sub_command_help(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[list[str] | None, list[str]]:
    """
    Retrieve the ``--sub-command-help`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (values | ``None``, unknown_args_list)
    """

    parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
    parser.add_argument('--sub-command-help', action='store', nargs='*', default=None)
    parsed, unknown = parser.parse_known_args(args)

    if parsed.sub_command_help is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.sub_command_help, unknown


def parse_device(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[str | None, list[str]]:
    """
    Retrieve the ``-d/--device`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :raise DgenerateUsageError: If no argument value was provided.

    :return: (value | ``None``, unknown_args_list)
    """

    args = list(sys.argv[1:] if args is None else args)

    # This parser only knows -d, so it would read -dci as -d with the value "ci".
    # Mark other dgenerate options that start with -d as unknown long options.
    marker = '--not-device:'

    def is_other_option(arg):
        name = arg.split('=', 1)[0]
        return name.startswith('-d') and name != '-d' and is_valid_option(name)

    try:
        parser = argparse.ArgumentParser(exit_on_error=False, allow_abbrev=False, add_help=False)
        parser.add_argument('-d', '--device', type=_type_device, default=None)
        parsed, unknown = parser.parse_known_args(
            [marker + arg if is_other_option(arg) else arg for arg in args])
    except argparse.ArgumentError as e:
        raise DgenerateUsageError(e) from e

    unknown = [arg.removeprefix(marker) for arg in unknown]

    if parsed.device is not None and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return parsed.device, unknown


def parse_verbose(
        args: collections.abc.Sequence[str] | None = None,
        throw_unknown: bool = False,
        log_error: bool = False) -> tuple[bool, list[str]]:
    """
    Retrieve the ``-v/--verbose`` argument value

    :param args: command line arguments

    :param throw_unknown: Raise :py:class:`DgenerateUsageError` if any other
     specified argument is not a valid dgenerate argument? This treats the
     primary model argument as optional, and only goes into effect if the
     specific argument is detected.

    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?

    :return: (value, unknown_args_list)
    """

    args = list(sys.argv[1:] if args is None else args)

    # Whole tokens are matched here because an argparse parser that only
    # knows -v would read -var as -v and -ar.
    end = args.index('--') if '--' in args else len(args)
    unknown = [arg for arg in args[:end] if not re.fullmatch('-v+|--verbose', arg)]
    verbose = len(unknown) != end
    unknown += args[end:]

    if verbose and throw_unknown:
        _check_unknown_args(unknown, log_error)

    return verbose, unknown


def parse_known_args(args: collections.abc.Sequence[str] | None = None,
                     throw: bool = True,
                     log_error: bool = True,
                     no_model: bool = True,
                     no_help: bool = True,
                     help_raises: bool = False) -> tuple[DgenerateArguments, list[str]] | None:
    """
    Parse only known arguments off the command line.

    Ignores dgenerate's only required argument ``model_path`` by default.

    No logical validation is performed, :py:meth:`DgenerateArguments.check()` is not called by this function,
    only argument parsing and simple type validation is performed by this function.

    :param args: arguments list, as in args taken from sys.argv, or in that format
    :param throw: throw :py:exc:`.DgenerateUsageError` on error? defaults to ``True``
    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?
    :param no_model: Remove the ``model_path`` argument from the parser.
    :param no_help: Remove the ``--help`` argument from the parser.
    :param help_raises: ``--help`` raises :py:exc:`dgenerate.arguments.DgenerateHelpException` ?
        When ``True``, this will occur even if ``throw=False``

    :raises DgenerateUsageError: on argument error (simple type validation only)
    :raises DgenerateHelpException:

    :return: (:py:class:`.DgenerateArguments`, unknown_args_list).
        If ``throw=False`` then ``None`` will be returned on errors.
    """

    if args is None:
        args = list(sys.argv[1:])
    else:
        args = list(args)
    if not no_model:
        args = reclaim_trailing_model_path(args)

    try:
        _custom_parser, _ = _create_parser(
            add_model=not no_model,
            add_help=not no_help)

        # noinspection PyTypeChecker
        known, unknown = _custom_parser.parse_known_args(args, namespace=DgenerateArguments())

        return typing.cast(DgenerateArguments, known), unknown

    except DgenerateHelpException:
        if help_raises:
            raise
    except (argparse.ArgumentTypeError,
            argparse.ArgumentError) as e:
        if log_error:
            pass
            _messages.error(f'dgenerate: error: {str(e).strip()}')
        if throw:
            raise DgenerateUsageError(e) from e
        return None


def parse_args(args: collections.abc.Sequence[str] | None = None,
               overrides: dict[str, str] | None = None,
               throw: bool = True,
               log_error: bool = True,
               help_raises: bool = False) -> DgenerateArguments | None:
    """
    Parse dgenerate's command line arguments and return a configuration object.

    :param args: arguments list, as in args taken from sys.argv, or in that format
    :param overrides: Optional dictionary of overrides to apply to the
        :py:class:`.DgenerateArguments` object after parsing but before validation,
        this should consist of attribute names with values.
    :param throw: throw :py:exc:`.DgenerateUsageError` on error? defaults to ``True``
    :param log_error: Write ERROR diagnostics with :py:mod:`dgenerate.messages`?
    :param help_raises: ``--help`` raises :py:exc:`dgenerate.arguments.DgenerateHelpException` ?
        When ``True``, this will occur even if ``throw=False``

    :raise DgenerateUsageError:
    :raises DgenerateHelpException:

    :return: :py:class:`.DgenerateArguments`. If ``throw=False`` then
        ``None`` will be returned on errors.
    """

    try:
        return _parse_args(args, print_usage=log_error, overrides=overrides)
    except DgenerateHelpException:
        if help_raises:
            raise
    except (_renderloopconfig.RenderLoopConfigError,
            argparse.ArgumentTypeError,
            argparse.ArgumentError) as e:
        if log_error:
            _messages.error(f'dgenerate: error: {str(e).strip()}')
        if throw:
            raise DgenerateUsageError(e) from e
        return None
