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

__doc__ = """
Live previews of the denoising process.

Every diffusers pipeline advances its latents with ``scheduler.step``. While a
preview callback is active, :py:func:`capture` wraps that method for one
pipeline call, estimates the clean sample (x0) the scheduler is heading toward,
and turns it into a small RGB image without running the VAE.

The latent to RGB mapping is a linear projection. Each latent space gets its
own projection, fitted against what a finished generation decodes to and saved
in the dgenerate cache. The cache entry follows the loaded VAE: its config
apart from diffusers version metadata, the shapes of its parameters, and the
``latents_mean`` and ``latents_std`` buffers stored in the weights. A video
pairs every latent frame with the decoded frame at the same point in the clip.
One frame of a wide latent, such as LTX-2's 128
channels on a 640x384 grid, does not have enough pixels to determine the fit.
Until a latent space has been fitted once, the preview shows its first three
principal components in false color.
"""

import contextlib
import hashlib
import json
import os
import pathlib
import struct
import subprocess
import sys
import threading
import typing

import numpy
import PIL.Image
import torch

import dgenerate.messages as _messages

__all__ = [
    'Preview',
    'PreviewCallback',
    'push_preview',
    'pop_preview',
    'preview_context',
    'preview_active',
    'capture',
    'PreviewWindow',
    'preview_window',
    'get_preview_cache_path',
]

PREVIEW_MAX_SIZE = 512
"""Longest side in pixels of a preview image."""

_STRIDES = (2, 4, 8, 16, 32, 64)

# A fit that explains less of the decoded image than this is not saved.
_MIN_FIT_R2 = 0.4


class Preview:
    """
    One preview of an in-progress generation.
    """

    image: PIL.Image.Image
    """
    RGB preview image.
    """

    step: int
    """
    Scheduler step this preview was taken at, starting at 1.
    """

    total_steps: int | None
    """
    Scheduler steps the pipeline call was set up for, if known.
    """

    pipeline: str
    """
    Class name of the pipeline being called.
    """

    calibrated: bool
    """
    ``True`` when the colors come from a fitted latent to RGB projection,
    ``False`` when the image is a false color view of the latent.
    """

    final: bool
    """
    ``True`` for the preview of the last step of a pipeline call.
    """

    frames: tuple[PIL.Image.Image, ...]
    """
    RGB frames of this preview. A video latent contributes one image per
    frame, capped so a long clip stays small. ``image`` is the middle one.
    """

    def __init__(self, image, step, total_steps, pipeline, calibrated, final, frames=None):
        self.image = image
        self.step = step
        self.total_steps = total_steps
        self.pipeline = pipeline
        self.calibrated = calibrated
        self.final = final
        self.frames = tuple(frames) if frames is not None else (image,)


PreviewCallback = typing.Callable[[Preview], None]

_callbacks: list[tuple[object, PreviewCallback, int]] = []
_callbacks_lock = threading.Lock()


def push_preview(callback: PreviewCallback, interval: int = 1) -> object:
    """
    Start delivering previews to a callback.

    The most recently pushed callback receives every preview until it is popped.

    :param callback: Called with a :py:class:`Preview`, on the generating thread.
    :param interval: Deliver a preview every this many scheduler steps. The last step
        of each pipeline call is always delivered.
    :return: Token for :py:func:`pop_preview`.
    """
    interval = int(interval)
    if interval < 1:
        raise ValueError('preview interval must be at least 1.')
    token = object()
    with _callbacks_lock:
        _callbacks.append((token, callback, interval))
    return token


def pop_preview(token: object):
    """
    Stop delivering previews to the callback registered with *token*.

    :param token: Value returned by :py:func:`push_preview`.
    """
    with _callbacks_lock:
        for index, entry in enumerate(_callbacks):
            if entry[0] is token:
                del _callbacks[index]
                return


@contextlib.contextmanager
def preview_context(callback: PreviewCallback, interval: int = 1):
    """
    Deliver previews to *callback* inside a ``with`` block.

    :param callback: Called with a :py:class:`Preview`, on the generating thread.
    :param interval: Deliver a preview every this many scheduler steps.
    """
    token = push_preview(callback, interval)
    try:
        yield
    finally:
        pop_preview(token)


def preview_active() -> bool:
    """
    Whether a preview callback is registered.
    """
    with _callbacks_lock:
        return bool(_callbacks)


def _active_callback():
    with _callbacks_lock:
        if not _callbacks:
            return None
        return _callbacks[-1][1:]


def get_preview_cache_path() -> str:
    """
    File holding fitted latent to RGB projections.

    ``~/.cache/dgenerate/preview/latent_rgb.json``, or the environmental
    variable ``DGENERATE_CACHE`` joined with ``preview/latent_rgb.json``.

    :return: file path
    """
    user_cache_path = os.environ.get('DGENERATE_CACHE')
    if user_cache_path is not None:
        directory = os.path.join(user_cache_path, 'preview')
    else:
        directory = os.path.expanduser(os.path.join('~', '.cache', 'dgenerate', 'preview'))
    return os.path.join(directory, 'latent_rgb.json')


_projections: dict[str, numpy.ndarray] | None = None
_projections_lock = threading.Lock()


def _load_projections() -> dict[str, numpy.ndarray]:
    global _projections
    with _projections_lock:
        if _projections is None:
            _projections = {}
            path = get_preview_cache_path()
            try:
                with open(path, 'r', encoding='utf-8') as file:
                    for key, value in json.load(file).items():
                        _projections[key] = numpy.asarray(value, dtype=numpy.float32)
            except FileNotFoundError:
                pass
            except Exception as e:
                _messages.debug_log(f'Ignoring unreadable preview cache "{path}": {e}')
        return _projections


def _save_projection(key: str, weights: numpy.ndarray):
    projections = _load_projections()
    with _projections_lock:
        projections[key] = weights.astype(numpy.float32)
        path = get_preview_cache_path()
        try:
            pathlib.Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
            temp = path + f'.{os.getpid()}.tmp'
            with open(temp, 'w', encoding='utf-8') as file:
                json.dump({k: v.tolist() for k, v in projections.items()}, file)
            os.replace(temp, path)
        except Exception as e:
            _messages.debug_log(f'Could not write preview cache "{path}": {e}')


def _requested_size(kwargs) -> tuple[int, int] | None:
    width = kwargs.get('width')
    height = kwargs.get('height')
    if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
        return width, height
    for name in ('image', 'control_image', 'video'):
        value = kwargs.get(name)
        while isinstance(value, (list, tuple)) and value:
            value = value[0]
        if isinstance(value, PIL.Image.Image):
            return value.size
    return None


def _stride_hint(pipeline) -> int | None:
    spatial = None
    for name in ('vae_spatial_compression_ratio', 'vae_scale_factor_spatial', 'vae_scale_factor'):
        value = getattr(pipeline, name, None)
        if isinstance(value, int) and value > 0:
            spatial = value
            break
    if spatial is None:
        return None
    # A packed row covers one VAE cell times the transformer's spatial patch.
    # MiniMax-H3 is 16 * 2, so the tokens sit on a 32-pixel grid.
    patch = getattr(pipeline, 'patch_size', None)
    if isinstance(patch, int) and patch > 1:
        return spatial * patch
    if isinstance(patch, (list, tuple)) and len(patch) >= 2:
        height, width = patch[-2], patch[-1]
        if isinstance(height, int) and height == width and height > 1:
            return spatial * height
    return spatial


def _config_mapping(config) -> dict:
    if config is None:
        return {}
    to_dict = getattr(config, 'to_dict', None)
    if callable(to_dict):
        try:
            data = to_dict()
        except Exception:
            data = None
        if isinstance(data, dict):
            return data
    if hasattr(config, '__dict__'):
        return dict(vars(config))
    return {}


def _plain_config_value(value):
    if isinstance(value, dict):
        return {
            str(key): _plain_config_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if not str(key).startswith('_')}
    if isinstance(value, (list, tuple)):
        return [_plain_config_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, numpy.ndarray):
        return _plain_config_value(value.tolist())
    if isinstance(value, torch.Tensor):
        return _plain_config_value(value.detach().to(dtype=torch.float32, device='cpu').tolist())
    if isinstance(value, numpy.generic):
        return value.item()
    return str(value)


def _fingerprint(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()[:16]


def _config_fingerprint(config) -> str:
    """Architecture and scaling, without diffusers version or local path metadata."""
    data = {
        key: _plain_config_value(value)
        for key, value in _config_mapping(config).items()
        if not str(key).startswith('_')}
    raw = json.dumps(data, sort_keys=True, separators=(',', ':'))
    return _fingerprint(raw.encode('utf-8'))


def _shape_fingerprint(vae) -> str:
    """Parameter shapes. A deeper decoder splits the key; a same-shaped replacement does not."""
    named = getattr(vae, 'named_parameters', None)
    if not callable(named):
        return 'none'
    try:
        shapes = sorted(
            f'{name}:{tuple(int(size) for size in param.shape)}'
            for name, param in named()
            if isinstance(param, torch.Tensor))
    except Exception:
        return 'none'
    if not shapes:
        return 'none'
    return _fingerprint('\n'.join(shapes).encode('utf-8'))


def _buffer_fingerprint(vae) -> str:
    """Normalization stored in the weight file rather than ``config.json``."""
    chunks = []
    for name in ('latents_mean', 'latents_std'):
        value = getattr(vae, name, None)
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            continue
        try:
            array = value.detach().to(dtype=torch.float32, device='cpu').contiguous().numpy()
        except Exception:
            continue
        chunks.append(name.encode('utf-8') + b'\0' + array.tobytes())
    if not chunks:
        return 'none'
    return _fingerprint(b'\0'.join(chunks))


def _projection_key(pipeline, channels: int) -> str:
    vae = getattr(pipeline, 'vae', None)
    if vae is None:
        return f'{type(pipeline).__name__}:{channels}'
    config = getattr(vae, 'config', None)

    def read(name):
        value = getattr(config, name, None) if config is not None else None
        if isinstance(value, (list, tuple)):
            return ','.join(f'{float(v):.6g}' for v in value)
        if isinstance(value, float):
            return f'{value:.6g}'
        return str(value)

    # The readable prefix is the scalar latent layout. The three fingerprints
    # separate decoders that share that layout: LTX-2 and LTX-2.5 are both
    # AutoencoderKLLTX2Video with 128 channels and scaling 1, and their block
    # widths differ. latents_mean on LTX is a weight buffer, not a config field.
    cache = getattr(vae, '_dgenerate_preview_keys', None)
    if isinstance(cache, dict):
        cached = cache.get(channels)
        if cached is not None:
            return cached
    key = ':'.join([
        type(vae).__name__,
        read('latent_channels'),
        read('z_dim'),
        read('scaling_factor'),
        read('shift_factor'),
        str(channels),
        _config_fingerprint(config),
        _shape_fingerprint(vae),
        _buffer_fingerprint(vae),
    ])
    try:
        if not isinstance(getattr(vae, '_dgenerate_preview_keys', None), dict):
            vae._dgenerate_preview_keys = {}
        vae._dgenerate_preview_keys[channels] = key
    except Exception:
        pass
    return key


def _current_sigma(scheduler) -> float | None:
    sigmas = getattr(scheduler, 'sigmas', None)
    try:
        index = scheduler.step_index
    except Exception:
        return None
    if sigmas is None or index is None:
        return None
    # Called after step(), which has already advanced the index.
    index = int(index) - 1
    if index < 0 or index >= len(sigmas):
        return None
    try:
        return float(sigmas[index])
    except Exception:
        return None


def _timestep_value(timestep) -> float | None:
    if isinstance(timestep, torch.Tensor):
        if timestep.numel() == 0:
            return None
        return float(timestep.flatten()[0])
    if isinstance(timestep, (int, float)):
        return float(timestep)
    return None


def _prev_sample(output):
    if isinstance(output, tuple):
        return output[0] if output else None
    return getattr(output, 'prev_sample', None)


def _estimate_x0(scheduler, model_output, timestep, sample, output):
    """The clean sample the scheduler is denoising toward, or the running latent."""
    for name in ('pred_original_sample', 'denoised'):
        value = getattr(output, name, None)
        if isinstance(value, torch.Tensor):
            return value

    if isinstance(output, tuple) and len(output) > 1:
        value = output[1]
        if isinstance(value, torch.Tensor) and isinstance(sample, torch.Tensor) and value.shape == sample.shape:
            return value

    if not (isinstance(model_output, torch.Tensor) and isinstance(sample, torch.Tensor)
            and model_output.shape == sample.shape):
        return _prev_sample(output)

    name = type(scheduler).__name__
    config = getattr(scheduler, 'config', None)
    prediction_type = getattr(config, 'prediction_type', None)

    if name.startswith('MiniMaxH3'):
        # Data-ward velocity, timestep t = 1 - sigma.
        t = _timestep_value(timestep)
        if t is not None:
            return sample + (1.0 - t) * model_output

    sigma = _current_sigma(scheduler)

    flow = ('FlowMatch' in name
            or getattr(config, 'use_flow_sigmas', False)
            or prediction_type == 'flow_prediction')

    if sigma is not None:
        if flow:
            return sample - sigma * model_output
        convert = getattr(scheduler, '_sigma_to_alpha_sigma_t', None)
        if convert is not None:
            alpha_t, sigma_t = convert(torch.tensor(sigma, dtype=torch.float32))
            alpha_t = float(alpha_t)
            sigma_t = float(sigma_t)
            if prediction_type == 'epsilon' and alpha_t > 0:
                return (sample - sigma_t * model_output) / alpha_t
            if prediction_type == 'v_prediction':
                return alpha_t * sample - sigma_t * model_output
            if prediction_type == 'sample':
                return model_output

    alpha_cumprod_at = getattr(scheduler, '_alpha_cumprod', None)
    if callable(alpha_cumprod_at) and isinstance(timestep, torch.Tensor):
        # Wuerstchen / Stable Cascade: epsilon prediction on a continuous timestep ratio.
        t = timestep.reshape(-1).to(sample.device, torch.float32)
        alpha_prod = alpha_cumprod_at(t, sample.device).view(t.shape[0], *[1] * (sample.ndim - 1))
        return (sample - (1 - alpha_prod).sqrt() * model_output) / alpha_prod.sqrt()

    alphas_cumprod = getattr(scheduler, 'alphas_cumprod', None)
    t = _timestep_value(timestep)
    if isinstance(alphas_cumprod, torch.Tensor) and t is not None:
        index = int(round(t))
        if 0 <= index < len(alphas_cumprod):
            alpha_prod = float(alphas_cumprod[index])
            if prediction_type == 'epsilon' and alpha_prod > 0:
                return (sample - (1 - alpha_prod) ** 0.5 * model_output) / alpha_prod ** 0.5
            if prediction_type == 'v_prediction':
                return alpha_prod ** 0.5 * sample - (1 - alpha_prod) ** 0.5 * model_output
            if prediction_type == 'sample':
                return model_output

    return _prev_sample(output)


def _spatial_axes(shape, size):
    """Index of the height axis when ``shape[i], shape[i + 1]`` match the output size."""
    if size is None:
        return None
    width, height = size
    for index in range(len(shape) - 2, -1, -1):
        h, w = shape[index], shape[index + 1]
        for stride in _STRIDES:
            if abs(h * stride - height) < stride and abs(w * stride - width) < stride:
                return index
    return None


def _token_grid(count, size, stride_hint):
    if size is not None:
        width, height = size
        strides = list(_STRIDES)
        if stride_hint:
            strides = [s for s in (stride_hint, stride_hint * 2, stride_hint * 4) if s > 1] + strides
        grids = []
        for stride in strides:
            for grid in ((height // stride, width // stride),
                         (-(-height // stride), -(-width // stride))):
                if grid[0] > 0 and grid[1] > 0 and grid not in grids:
                    grids.append(grid)
        # An image's tokens fill one grid exactly. A video holds a whole number of frames.
        for grid in grids:
            if grid[0] * grid[1] == count:
                return grid
        for grid in grids:
            if count % (grid[0] * grid[1]) == 0:
                return grid
    root = int(round(count ** 0.5))
    if root * root == count:
        return root, root
    return None


def _packed_frames(rows: torch.Tensor, size, stride_hint) -> torch.Tensor | None:
    """``[tokens, features]`` or ``[features, tokens]`` as ``[frames, height, width, channels]``."""
    for tokens_axis in (0, 1):
        tokens = rows if tokens_axis == 0 else rows.transpose(0, 1)
        grid = _token_grid(tokens.shape[0], size, stride_hint)
        if grid is None:
            continue
        per_frame = grid[0] * grid[1]
        frames = tokens.shape[0] // per_frame
        return tokens[:frames * per_frame].reshape(frames, grid[0], grid[1], -1)
    return None


def _feature_frames(x0: torch.Tensor, size, stride_hint) -> torch.Tensor | None:
    """First batch item of *x0* as ``[frames, height, width, channels]``.

    MiniMax-H3 steps a packed video with no batch axis: one row per patch,
    ``[frames * height * width, channels]``.
    """
    if x0.ndim == 2:
        return _packed_frames(x0.detach(), size, stride_hint)
    if x0.ndim < 3:
        return None
    x = x0[0].detach()

    if x.ndim == 2:
        return _packed_frames(x, size, stride_hint)

    height_axis = _spatial_axes(x.shape, size)
    if height_axis is None:
        height_axis = x.ndim - 2
    others = [d for d in range(x.ndim) if d not in (height_axis, height_axis + 1)]
    if len(others) == 1:
        channel_axis = others[0]
    elif height_axis == x.ndim - 2:
        # [channels, frames, height, width]
        channel_axis = others[0]
    else:
        # [frames, height, width, channels]
        channel_axis = others[-1]
    frame_axes = [d for d in others if d != channel_axis]

    x = x.permute(*frame_axes, height_axis, height_axis + 1, channel_axis)
    return x.reshape(-1, x.shape[-3], x.shape[-2], x.shape[-1])


def _feature_map(x0: torch.Tensor, size, stride_hint, frame: str) -> torch.Tensor | None:
    """One frame of :func:`_feature_frames`, the middle frame unless *frame* is ``first``."""
    frames = _feature_frames(x0, size, stride_hint)
    if frames is None:
        return None
    index = frames.shape[0] // 2 if frame == 'middle' else 0
    return frames[index]


def _frame_indices(count: int, limit: int = 24) -> range | list[int]:
    """Every frame, or an even sample of *limit* frames when the clip is longer."""
    if count <= limit:
        return range(count)
    return [round(i * (count - 1) / (limit - 1)) for i in range(limit)]


def _false_color_basis(features: torch.Tensor, previous_basis):
    """Three principal directions of one frame, with signs held from the previous step."""
    flat = features.reshape(-1, features.shape[-1]).float()
    flat = flat[torch.isfinite(flat).all(dim=1)]
    if flat.shape[0] < 3:
        return None
    centered = flat - flat.mean(dim=0, keepdim=True)
    sample = centered[::max(1, centered.shape[0] // 4096)]
    _, _, vh = torch.linalg.svd(sample, full_matrices=False)
    basis = vh[:3]
    if basis.shape[0] < 3:
        basis = torch.cat([basis] + [basis[:1]] * (3 - basis.shape[0]), dim=0)
    if previous_basis is not None and previous_basis.shape == basis.shape:
        signs = torch.sign((basis * previous_basis).sum(dim=1, keepdim=True))
        signs[signs == 0] = 1
        basis = basis * signs
    return basis


def _apply_basis(features: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    flat = features.reshape(-1, features.shape[-1]).float()
    projected = (flat - flat.mean(dim=0, keepdim=True)) @ basis.T
    finite = projected[torch.isfinite(projected).all(dim=1)]
    if finite.shape[0] == 0:
        finite = projected
    low = torch.quantile(finite, 0.02, dim=0)
    high = torch.quantile(finite, 0.98, dim=0)
    rgb = (projected - low) / (high - low).clamp_min(1e-6)
    return rgb.reshape(*features.shape[:-1], 3)


def _to_pil(rgb: torch.Tensor) -> PIL.Image.Image:
    array = (rgb.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    image = PIL.Image.fromarray(array, mode='RGB')
    scale = PREVIEW_MAX_SIZE / max(image.size)
    if scale != 1:
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            PIL.Image.Resampling.BILINEAR)
    return image


def _result_candidates(result):
    names = ('images', 'image', 'frames', 'videos')
    if isinstance(result, dict):
        return [result.get(name) for name in names]
    if isinstance(result, (list, tuple, PIL.Image.Image, numpy.ndarray)):
        # Modular pipelines called with output='images' return the value itself.
        return [result]
    candidates = [getattr(result, name, None) for name in names]
    values = getattr(result, 'values', None)
    if isinstance(values, dict):
        # A modular PipelineState.
        candidates.extend(values.get(name) for name in names)
    return candidates


def _image_from_array(frame: numpy.ndarray) -> PIL.Image.Image:
    if frame.dtype != numpy.uint8:
        frame = (numpy.clip(frame, 0, 1) * 255).round().astype(numpy.uint8)
    return PIL.Image.fromarray(frame, mode='RGB')


def _coerce_preview_frames(value) -> list[PIL.Image.Image] | None:
    """One still, or every frame of the first video, as RGB images."""
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        first = value[0]
        if isinstance(first, (list, tuple, numpy.ndarray)) and not isinstance(first, PIL.Image.Image):
            # A batch of videos. The clip just generated is the first entry.
            return _coerce_preview_frames(first)
        if isinstance(first, PIL.Image.Image):
            frames = [frame.convert('RGB') for frame in value if isinstance(frame, PIL.Image.Image)]
            return frames or None
        return None
    if isinstance(value, PIL.Image.Image):
        return [value.convert('RGB')]
    if isinstance(value, numpy.ndarray) and value.ndim == 5 and value.shape[-1] == 3:
        return _coerce_preview_frames(value[0])
    if isinstance(value, numpy.ndarray) and value.ndim >= 3 and value.shape[-1] == 3:
        frames = [_image_from_array(frame) for frame in value.reshape(-1, *value.shape[-3:])]
        return frames or None
    return None


def _preview_frames(result) -> list[PIL.Image.Image] | None:
    """Stills or video frames a pipeline returned. A batch contributes its first entry."""
    for value in _result_candidates(result):
        frames = _coerce_preview_frames(value)
        if frames:
            return frames
    return None


def _output_image(result) -> PIL.Image.Image | None:
    """First image, or the first frame of the first video, a pipeline returned."""
    frames = _preview_frames(result)
    if not frames:
        return None
    return frames[0]


def _align_latent_frames(features: torch.Tensor, images: list[PIL.Image.Image]):
    """Pair each latent frame with the decoded frame at the same point in the clip.

    A causal video VAE of temporal ratio ``r`` decodes ``F`` latent frames to
    ``(F - 1) * r + 1`` pictures. Sampling the pictures evenly lands on picture
    ``i * r``, which is the one that latent frame ``i`` covers. Equal counts
    pair one to one. A single latent frame uses the first picture, so a batch
    of stills does not get read as a clip.
    """
    latent_frames = features.shape[0]
    if latent_frames == 1 or len(images) == 1:
        return [(features[0], images[0])]
    last = len(images) - 1
    indexes = [round(i * last / (latent_frames - 1)) for i in range(latent_frames)]
    return [(features[i], images[index]) for i, index in enumerate(indexes)]


def _fit_projection(features: torch.Tensor, image: PIL.Image.Image) -> numpy.ndarray | None:
    """Ridge regression from latent channels plus a bias to RGB in [0, 1]."""
    return _fit_projection_frames([(features, image)])


def _fit_projection_frames(pairs) -> numpy.ndarray | None:
    """Ridge regression from latent channels plus a bias to RGB in [0, 1]."""
    rows = []
    targets = []
    channels = None
    for features, image in pairs:
        height, width, feature_channels = features.shape
        if channels is None:
            channels = feature_channels
        elif feature_channels != channels:
            continue
        grid_aspect = width / height
        image_aspect = image.width / image.height
        if height == 0 or abs(image_aspect - grid_aspect) / grid_aspect > 0.1:
            _messages.debug_log(
                f'Preview colors not fitted, latent grid {width}x{height} does not '
                f'match the {image.width}x{image.height} image.')
            return None
        target = image.convert('RGB').resize((width, height), PIL.Image.Resampling.BOX)
        targets.append(numpy.asarray(target, dtype=numpy.float64).reshape(-1, 3) / 255.0)
        rows.append(features.reshape(-1, feature_channels).double().numpy())
    if not rows:
        return None
    x = numpy.concatenate(rows, axis=0)
    y = numpy.concatenate(targets, axis=0)
    if x.shape[0] < (channels + 1) * 4:
        _messages.debug_log(
            f'Preview colors not fitted, {x.shape[0]} latent pixels cannot determine '
            f'{channels} channels.')
        return None
    x = numpy.concatenate([x, numpy.ones((x.shape[0], 1))], axis=1)
    gram = x.T @ x
    ridge = 1e-4 * numpy.trace(gram) / gram.shape[0]
    weights = numpy.linalg.solve(gram + ridge * numpy.eye(gram.shape[0]), x.T @ y)
    residual = ((y - x @ weights) ** 2).sum()
    total = ((y - y.mean(axis=0)) ** 2).sum()
    r2 = 1 - residual / total if total > 0 else 0.0
    if r2 < _MIN_FIT_R2:
        _messages.debug_log(f'Preview colors not fitted, the projection explains R^2={r2:.3f} of the image.')
        return None
    return weights


# LTX-2 deepcopies the scheduler so audio has its own step index. A function
# stored on the instance is shared with that copy, because deepcopy treats
# functions as atomic, and the copy then advances the watched scheduler.
# The hook lives on the class instead. Only a scheduler registered here is
# observed, and an instance step that was already installed (denoising range)
# stays with the scheduler it was installed on.
_watched_schedulers: dict[int, list] = {}
_scheduler_instance_steps: dict[int, object] = {}
_scheduler_class_steps: dict[type, object] = {}
_scheduler_class_users: dict[type, int] = {}


def _step_owner(cls):
    for candidate in cls.__mro__:
        if 'step' in candidate.__dict__:
            return candidate
    return cls


def _original_class_step(scheduler, *args, **kwargs):
    for cls in type(scheduler).__mro__:
        original = _scheduler_class_steps.get(cls)
        if original is not None:
            return original(scheduler, *args, **kwargs)
    raise RuntimeError('preview scheduler hook has no original step')


def _hooked_step(self, *args, **kwargs):
    key = id(self)
    instance_step = _scheduler_instance_steps.get(key)
    if instance_step is not None:
        output = instance_step(*args, **kwargs)
    else:
        output = _original_class_step(self, *args, **kwargs)
    stack = _watched_schedulers.get(key)
    if stack:
        capture = stack[-1]
        try:
            capture._observe(args, kwargs, output)
        except Exception as e:
            capture._warn_once(f'Generation preview failed for "{capture.name}": {e}')
    return output


def _install_class_hook(scheduler):
    owner = _step_owner(type(scheduler))
    if owner.__dict__.get('step') is _hooked_step:
        _scheduler_class_users[owner] = _scheduler_class_users.get(owner, 0) + 1
        return
    _scheduler_class_steps[owner] = owner.__dict__['step']
    _scheduler_class_users[owner] = 1
    setattr(owner, 'step', _hooked_step)


def _release_class_hook(scheduler):
    owner = _step_owner(type(scheduler))
    users = _scheduler_class_users.get(owner, 0) - 1
    if users > 0:
        _scheduler_class_users[owner] = users
        return
    original = _scheduler_class_steps.pop(owner, None)
    _scheduler_class_users.pop(owner, None)
    if original is not None and owner.__dict__.get('step') is _hooked_step:
        setattr(owner, 'step', original)


class _Capture:
    def __init__(self, pipeline, kwargs, callback, interval):
        self.pipeline = pipeline
        self.callback = callback
        self.interval = interval
        self.name = type(pipeline).__name__
        self.size = _requested_size(kwargs)
        self.stride_hint = _stride_hint(pipeline)
        self.scheduler = None
        self.calls = 0
        self.delivered_final = False
        self.final_x0 = None
        self.basis = None
        self.failed = False
        self._warned = False
        self._restore = None

    def _warn_once(self, message):
        if self._warned:
            return
        self._warned = True
        _messages.warning(message)

    def install(self):
        try:
            scheduler = getattr(self.pipeline, 'scheduler', None)
        except Exception:
            scheduler = None
        if scheduler is None or not callable(getattr(scheduler, 'step', None)):
            self._warn_once(
                f'Generation preview is not available for "{self.name}": '
                'it has no scheduler step to watch.')
            return
        _install_class_hook(scheduler)
        key = id(scheduler)
        _watched_schedulers.setdefault(key, []).append(self)
        self._popped_instance_step = False
        if 'step' in getattr(scheduler, '__dict__', {}):
            # Keep a step this scheduler already had, and off any copy of it.
            _scheduler_instance_steps[key] = scheduler.__dict__.pop('step')
            self._popped_instance_step = True
        self.scheduler = scheduler
        self._restore = True

    def uninstall(self):
        if self._restore is None:
            return
        self._restore = None
        scheduler = self.scheduler
        if scheduler is None:
            return
        key = id(scheduler)
        stack = _watched_schedulers.get(key)
        if stack is not None:
            try:
                stack.remove(self)
            except ValueError:
                pass
            if not stack:
                _watched_schedulers.pop(key, None)
        if self._popped_instance_step:
            instance_step = _scheduler_instance_steps.pop(key, None)
            if instance_step is not None:
                scheduler.step = instance_step
            self._popped_instance_step = False
        _release_class_hook(scheduler)

    def _total_steps(self):
        timesteps = getattr(self.scheduler, 'timesteps', None)
        try:
            return len(timesteps) if timesteps is not None else None
        except Exception:
            return None

    def _observe(self, args, kwargs, output):
        model_output = args[0] if len(args) > 0 else kwargs.get('model_output')
        timestep = args[1] if len(args) > 1 else kwargs.get('timestep')
        sample = args[2] if len(args) > 2 else kwargs.get('sample')

        self.calls += 1
        x0 = _estimate_x0(self.scheduler, model_output, timestep, sample, output)
        if not isinstance(x0, torch.Tensor):
            self._warn_once(
                f'Generation preview could not read a latent from "{self.name}".')
            return
        self.final_x0 = x0

        total = self._total_steps()
        last = total is not None and self.calls >= total
        if last or self.calls % self.interval == 0:
            self._deliver(x0, last)

    def _deliver(self, x0, final):
        features = _feature_frames(x0, self.size, self.stride_hint)
        if features is None:
            self._warn_once(
                f'Generation preview could not read latents from "{self.name}" '
                f'(shape {tuple(x0.shape)}).')
            return
        features = features.float().cpu()
        channels = features.shape[-1]
        chosen = list(_frame_indices(features.shape[0]))
        shown = features[chosen]

        calibrated = True
        if channels == 3 and getattr(self.pipeline, 'vae', None) is None:
            # Pixel-space models such as DeepFloyd IF.
            rgb = (shown + 1) / 2
        else:
            weights = _load_projections().get(_projection_key(self.pipeline, channels))
            if weights is not None and weights.shape[0] == channels + 1:
                w = torch.from_numpy(weights)
                rgb = shown @ w[:-1] + w[-1]
            else:
                calibrated = False
                basis = _false_color_basis(shown[len(shown) // 2], self.basis)
                if basis is None:
                    self._warn_once(
                        f'Generation preview could not color the "{self.name}" latents.')
                    return
                self.basis = basis
                rgb = _apply_basis(shown, basis)

        images = tuple(_to_pil(frame) for frame in rgb)
        self.delivered_final = final
        self.callback(Preview(
            image=images[len(images) // 2],
            step=self.calls,
            total_steps=self._total_steps(),
            pipeline=self.name,
            calibrated=calibrated,
            final=final,
            frames=images))

    def finish(self, result):
        if self.failed or self.final_x0 is None:
            return
        try:
            fitted = self._calibrate(result)
            if fitted or not self.delivered_final:
                # Repeat the last step in the colors just fitted.
                self._deliver(self.final_x0, True)
        except Exception as e:
            _messages.debug_log(f'Generation preview finish failed for "{self.name}": {e}')
        finally:
            self.final_x0 = None

    def _calibrate(self, result) -> bool:
        """Fit and save the projection for this latent space. ``True`` if it was newly fitted."""
        images = _preview_frames(result)
        if not images:
            _messages.debug_log(f'Preview colors not fitted, "{self.name}" returned no image.')
            return False
        features = _feature_frames(self.final_x0, self.size or images[0].size, self.stride_hint)
        if features is None:
            return False
        features = features.float().cpu()
        channels = features.shape[-1]
        if channels == 3 and getattr(self.pipeline, 'vae', None) is None:
            return False
        key = _projection_key(self.pipeline, channels)
        previous = _load_projections().get(key)
        # LTX-2 keeps 128 channels. One 640x384 frame is a 12x20 grid, 240
        # pixels, and the fit needs four pixels per coefficient. The rest of
        # the clip supplies them. Each latent frame is paired with the decoded
        # frame at that moment, so a temporal stride does not mix pictures.
        weights = _fit_projection_frames(_align_latent_frames(features, images))
        if weights is None:
            return False
        if previous is not None and previous.shape == weights.shape:
            # One image's colors should not replace what earlier images taught.
            weights = 0.7 * previous + 0.3 * weights
        _save_projection(key, weights)
        return previous is None


class _NullCapture:
    def finish(self, result):
        pass


@contextlib.contextmanager
def capture(pipeline, kwargs: dict):
    """
    Deliver previews of one pipeline call to the active callback.

    Pass the call's return value to ``finish()`` on the yielded object. It fits
    the latent to RGB projection against the decoded image and delivers the last
    step if the interval skipped it. With no callback registered this does nothing.

    :param pipeline: The pipeline about to be called.
    :param kwargs: Keyword arguments the pipeline is called with.
    """
    active = _active_callback()
    if active is None:
        yield _NullCapture()
        return
    callback, interval = active
    state = _Capture(pipeline, kwargs, callback, interval)
    state.install()
    try:
        yield state
    finally:
        state.uninstall()


# Stays in sync with dgenerate.console.previewwindow.PROCESS_ENVIRONMENT_VARIABLE,
# which is not imported here so the generating process does not load Tk.
_WINDOW_PROCESS_ENVIRONMENT_VARIABLE = '_DGENERATE_PREVIEW_WINDOW_PROCESS'


def _window_command() -> list[str]:
    if getattr(sys, 'frozen', False):
        # A bundled executable imports dgenerate on startup.
        return [sys.executable]
    return [sys.executable, '-c', 'import dgenerate']


class PreviewWindow:
    """
    A preview callback that shows the latest preview in the dgenerate preview window.

    The window is a separate process with the console's icon and theme, see
    :py:mod:`dgenerate.console.previewwindow`. :py:meth:`open` shows it before
    the first preview. Frames are written from a background thread, so a slow
    window drops frames instead of holding up generation. Closing the window
    stops further previews.
    """

    # Queued by open() so the window appears before a frame exists.
    _BLANK = object()

    def __init__(self):
        self._lock = threading.Lock()
        self._ready = threading.Condition(self._lock)
        self._pending: Preview | None = None
        self._process: subprocess.Popen | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether the window was closed or could not be opened."""
        return self._closed

    def _running(self) -> bool:
        process = self._process
        return process is not None and process.poll() is None

    def open(self):
        """Show the window before the first preview, so it is up while a model loads."""
        if self._closed:
            return
        with self._lock:
            if self._process is not None:
                return
            self._pending = self._BLANK
            if not self._start():
                self._pending = None

    def __call__(self, preview: Preview):
        if self._closed:
            return
        with self._lock:
            self._pending = preview
            if self._process is None and not self._start():
                return
            self._ready.notify()

    def _start(self) -> bool:
        environment = dict(os.environ)
        environment[_WINDOW_PROCESS_ENVIRONMENT_VARIABLE] = '1'
        # A parent started hidden passes that show state to the child.
        # Without an explicit normal show, the Tk window stays invisible.
        startupinfo = None
        if sys.platform == 'win32':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = 1
        try:
            self._process = subprocess.Popen(
                _window_command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=environment,
                startupinfo=startupinfo)
        except OSError as e:
            self._closed = True
            _messages.warning(f'Generation preview window could not be started: {e}')
            return False
        threading.Thread(target=self._send, name='dgenerate-preview', daemon=True).start()
        threading.Thread(target=self._watch, name='dgenerate-preview-exit', daemon=True).start()
        return True

    def _watch(self):
        process = self._process
        err = process.stderr.read().decode('utf-8', errors='replace').strip()
        code = process.wait()
        # A closed window, including one the user dismissed, exits 0.
        # Leaving it unmarked made the next run skip opening another.
        self._closed = True
        if code:
            detail = err.splitlines()[-1] if err else ''
            _messages.warning(
                f'Generation preview window exited ({code}). {detail}'.rstrip())

    def _send(self):
        stream = self._process.stdin
        while True:
            with self._lock:
                while self._pending is None and self._process is not None:
                    self._ready.wait()
                preview, self._pending = self._pending, None
            if preview is self._BLANK:
                # open() started the process before a frame existed.
                header = json.dumps({
                    'width': 0,
                    'height': 0,
                    'count': 0,
                    'step': None,
                    'total_steps': None,
                    'pipeline': '',
                    'calibrated': True,
                }).encode('utf-8')
                payload = b''
            else:
                frames = tuple(frame.convert('RGB') for frame in preview.frames) or (
                    preview.image.convert('RGB'),)
                image = frames[0]
                frames = tuple(
                    frame if frame.size == image.size else frame.resize(image.size) for frame in frames)
                header = json.dumps({
                    'width': image.width,
                    'height': image.height,
                    'count': len(frames),
                    'step': preview.step,
                    'total_steps': preview.total_steps,
                    'pipeline': preview.pipeline,
                    'calibrated': preview.calibrated,
                }).encode('utf-8')
                payload = b''.join(frame.tobytes() for frame in frames)
            try:
                stream.write(struct.pack('>I', len(header)) + header + payload)
                stream.flush()
            except (OSError, ValueError):
                self._closed = True
                return


_window: PreviewWindow | None = None


def preview_window() -> PreviewWindow:
    """
    The process-wide :py:class:`PreviewWindow`, created on first use.

    A closed window is replaced, so the next run opens a new one.
    """
    global _window
    # poll() sees an exit before the watch thread marks the window closed.
    if (_window is None or _window.closed
            or (_window._process is not None and not _window._running())):
        _window = PreviewWindow()
    return _window
