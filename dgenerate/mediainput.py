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
import mimetypes
import os
import re
import tempfile
import typing
import urllib.parse

import PIL.Image
import PIL.ImageOps
import PIL.ImageSequence
import av
import numpy
import safetensors.torch
import torch

import dgenerate.filetypes as _filetypes
import dgenerate.image as _image
import dgenerate.imageprocessors as _imageprocessors
import dgenerate.messages as _messages
import dgenerate.textprocessing as _textprocessing
import dgenerate.torchutil as _torchutil
import dgenerate.types as _types
import dgenerate.webcache as _webcache

__doc__ = """
Media input, handles reading videos/animations, static images, source audio tracks,
and tensor files (.pt, .pth, .safetensors), and creating readers from image seed URIs.

Also provides media download capabilities and temporary caching of web based files.

Provides information about supported input formats including tensor formats for latent data.

Note: Tensor files are loaded as-is without any preprocessing, resizing, or image processing operations.
"""


def url_aware_normpath(path):
    """
    Only ``os.path.normpath`` a file path if it is not a URL.

    :param path: the path
    :return: normalized file path or unmodified URL
    """
    if is_downloadable_url(path):
        return path
    else:
        return os.path.normpath(path)


def url_aware_basename(path):
    """
    Get the ``os.path.basename`` of a file path or URL.

    :param path: the path
    :return: basename
    """
    if is_downloadable_url(path):
        parsed = urllib.parse.urlparse(path)
        return os.path.basename(parsed.path)
    else:
        return os.path.basename(path)


def url_aware_splitext(path):
    """
    Get the ``os.path.splitext`` result for a file path or URL.

    :param path: the path
    :return: base, ext
    """
    if is_downloadable_url(path):
        parsed = urllib.parse.urlparse(path)
        return os.path.splitext(parsed.path)
    else:
        return os.path.splitext(path)


def frame_slice_count(total_frames: int, frame_start: int, frame_end: _types.OptionalInteger = None) -> int:
    """
    Calculate the number of frames resulting from frame slicing.

    :param total_frames: Total frames being sliced from
    :param frame_start: The start frame
    :param frame_end: The end frame
    :return: int
    """

    return min(total_frames, (frame_end + 1 if frame_end is not None else total_frames)) - frame_start


class ImageSeedError(Exception):
    """
    Raised on image seed parsing and loading errors.
    """
    pass


class ImageSeedParseError(ImageSeedError):
    """
    Raised on image seed syntactic parsing error.
    """
    pass


class ImageSeedArgumentError(ImageSeedError):
    """
    Raised when image seed URI keyword arguments receive invalid values.
    """
    pass


class ImageSeedFileNotFoundError(ImageSeedError):
    """
    Raised when a file on disk in an image seed could not be found.
    """
    pass


class ImageSeedSizeMismatchError(ImageSeedError):
    """
    Raised when the constituent image sources of an image seed specification are mismatched in dimension.
    """
    pass


class AnimationReader:
    """
    Abstract base class for animation readers.
    """

    def __init__(self,
                 width: int,
                 height: int,
                 fps: float,
                 frame_duration: float,
                 total_frames: int, **kwargs):
        """
        :param width: width of the animation, X dimension
        :param height: height of the animation, Y dimension
        :param fps: frames per second
        :param frame_duration: frame duration in milliseconds
        :param total_frames: total frames in the animation
        :param kwargs: for mixins
        """
        self._width = width
        self._height = height
        self._fps = fps
        self._frame_duration = frame_duration
        self._total_frames = total_frames

    @property
    def width(self) -> int:
        """
        Width dimension, (X dimension).
        """
        return self._width

    @property
    def size(self) -> _types.Size:
        """
        returns (width, height) as a tuple.
        """
        return self._width, self._height

    @property
    def height(self) -> int:
        """
        Height dimension, (Y dimension).
        """
        return self._height

    @property
    def fps(self) -> float:
        """
        Frames per second.
        """
        return self._fps

    @property
    def frame_duration(self) -> float:
        """
        Duration of each frame in milliseconds.
        """
        return self._frame_duration

    @property
    def total_frames(self) -> int:
        """
        Total number of frames that can be read.
        """
        return self._total_frames

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def __iter__(self):
        return self

    def __next__(self) -> PIL.Image.Image:
        raise StopIteration


class VideoReader(_imageprocessors.ImageProcessorMixin, AnimationReader):
    """
    Implementation of :py:class:`.AnimationReader` that reads Video files with PyAV.
    """

    def __init__(self,
                 file: str | typing.BinaryIO,
                 file_source: str,
                 resize_resolution: _types.OptionalSize = None,
                 aspect_correct: bool = True,
                 align: int | None = None,
                 image_processor: _imageprocessors.ImageProcessor = None):
        """
        :param file: a file path or binary file stream

        :param file_source: the source filename for the video data, should be the filename.
            this is for informational purpose when reading from a stream or a cached file
            and should be provided in every case even if it is a symbolic value only. It
            should possess a file extension as it is used to determine file format when
            reading from a byte stream. :py:class:`PIL.Image.Image` objects produced by
            the reader will have this value set to their *filename* attribute.

        :param resize_resolution: Progressively resize each frame to this
            resolution while reading. The provided resolution will be aligned
            by ``align`` if it is not ``None``.

        :param aspect_correct: Should resize operations be aspect correct?

        :param align: Align by this amount of pixels, if the input file is not aligned
            to this amount of pixels, it will be aligned by resizing. Passing ``None``
            or ``1`` disables alignment.

        :param image_processor: optionally process every frame with this image processor
            
        :raises MediaIdentificationError: If the video data is an unknown format or corrupt, or if
            file_source lacks a file extension, it is needed to determine the video file format.
        """
        self._filename = file
        self._file_source = file_source
        self._container = None
        try:
            if isinstance(file, str):
                try:
                    self._container = av.open(file, 'r')
                except av.error.InvalidDataError:
                    raise MediaIdentificationError(
                        f'Error loading video file, unknown format or invalid data: "{file_source}"')
            else:
                _, ext = os.path.splitext(file_source)
                if not ext:
                    raise MediaIdentificationError(
                        'Cannot determine the format of a video file from a file_source lacking a file extension.')
                self._container = av.open(file, format=ext.lstrip('.').lower())

            if not self._container.streams.video:
                raise MediaIdentificationError(
                    f'Video file has no video stream: "{file_source}"')

            self._aspect_correct = aspect_correct
            self._align = align
            self._resize_resolution = resize_resolution

            stream = self._container.streams.video[0]
            stream.thread_type = "AUTO"
            width = int(stream.width)
            height = int(stream.height)
            rotation = _video_display_rotation(self._container, stream)
            if abs(rotation) % 180 == 90:
                width, height = height, width

            # predict size after processing
            width, height = _image.resize_image_calc(
                old_size=(width, height),
                new_size=resize_resolution,
                aspect_correct=aspect_correct,
                align=align
            )

            fps = _video_stream_fps(stream, file_source)
            frame_duration = 1000 / fps
            total_frames = stream.frames

            if total_frames <= 0:
                # webm decode bug?
                total_frames = sum(1 for _ in self._container.decode(video=0))
                self._container.seek(0)
            self._iter = self._container.decode(video=0)

            super().__init__(width=width,
                             height=height,
                             fps=fps,
                             frame_duration=frame_duration,
                             total_frames=total_frames,
                             image_processor=image_processor)
        except Exception:
            if self._container is not None:
                self._container.close()
                self._container = None
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._container is not None:
            self._container.close()
            self._container = None

    def __next__(self):
        frame = next(self._iter)
        rgb_image = _orient_video_frame(frame)
        rgb_image.filename = self._file_source
        return self.process_image(image=rgb_image,
                                  resize_resolution=self._resize_resolution,
                                  aspect_correct=self._aspect_correct,
                                  align=self._align)


class AnimatedImageReader(_imageprocessors.ImageProcessorMixin, AnimationReader):
    """
    Implementation of :py:class:`.AnimationReader` that reads animated image formats using Pillow.
    """

    def __init__(self,
                 file: str | typing.BinaryIO,
                 file_source: str,
                 resize_resolution: _types.OptionalSize = None,
                 aspect_correct: bool = True,
                 align: int | None = None,
                 image_processor: _imageprocessors.ImageProcessor = None):
        """
        :param file: a file path or binary file stream

        :param file_source: the source filename for the animated image, should be the filename.
            this is for informational purpose when reading from a stream or a cached file
            and should be provided in every case even if it is a symbolic value only. It
            should possess a file extension. :py:class:`PIL.Image.Image` objects produced by
            the reader will have this value set to their *filename* attribute.

        :param resize_resolution: Progressively resize each frame to this
            resolution while reading. The provided resolution will be aligned
            by ``align`` if it is not ``None``.

        :param aspect_correct: Should resize operations be aspect correct?

        :param align: Align by this amount of pixels, if the input file is not aligned
            to this amount of pixels, it will be aligned by resizing. Passing ``None``
            or ``1`` disables alignment.

        :param image_processor: optionally process every frame with this image processor
        
        :raise MediaIdentificationError: If the animated image data is an unknown format or corrupt.
        """

        try:
            self._img = PIL.Image.open(file)
        except PIL.UnidentifiedImageError:
            raise MediaIdentificationError(
                f'Error loading image file, unknown format or invalid data: "{file_source}"')

        self._file_source = file_source

        self._aspect_correct = aspect_correct
        self._align = align
        self._resize_resolution = resize_resolution

        total_frames = self._img.n_frames

        # WebP stores duration on the decoded frame, not on the opened image.
        # Mixed GIF delays must be averaged; the first frame is not the rate.
        durations = []
        try:
            for index in range(max(total_frames, 1)):
                self._img.seek(index)
                self._img.load()
                duration = self._img.info.get('duration', 0)
                if isinstance(duration, (list, tuple)):
                    duration = duration[0] if duration else 0
                durations.append(float(duration or 0))
        except EOFError:
            pass

        positive = [duration for duration in durations if duration > 0]
        if positive:
            total_duration = sum(positive)
            frame_duration = total_duration / len(positive)
            fps = 1000.0 * len(positive) / total_duration
        else:
            # 10 frames per second for bugged gifs / webp
            frame_duration = 100.0
            fps = 10.0

        self._img.seek(0)

        # predict size after processing
        width, height = _image.resize_image_calc(
            old_size=self._img.size,
            new_size=resize_resolution,
            aspect_correct=aspect_correct,
            align=align
        )

        super().__init__(width=width,
                         height=height,
                         fps=fps,
                         frame_duration=frame_duration,
                         total_frames=total_frames,
                         image_processor=image_processor)

        self._iter = PIL.ImageSequence.Iterator(self._img)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._img.close()

    def __next__(self) -> PIL.Image.Image:
        # GIF and some other formats yield the parent image itself.
        # Closing that object would make the next frame unreadable.
        img = next(self._iter)
        rgb_image = _image.to_rgb(img)
        rgb_image.filename = self._file_source
        return self.process_image(image=rgb_image,
                                  resize_resolution=self._resize_resolution,
                                  aspect_correct=self._aspect_correct,
                                  align=self._align)


class MockImageAnimationReader(_imageprocessors.ImageProcessorMixin, AnimationReader):
    """
    Implementation of :py:class:`.AnimationReader` that repeats a single PIL image
    as many times as desired in order to mock/emulate an animation.
    """

    def __init__(self,
                 img: PIL.Image.Image,
                 resize_resolution: _types.OptionalSize = None,
                 aspect_correct: bool = True,
                 align: int | None = None,
                 image_repetitions: int = 1,
                 image_processor: _imageprocessors.ImageProcessor = None):
        """
        :param img: source image to copy for each frame, the image is immediately copied
            once upon construction of the mock reader, and then once per frame thereafter.
            Your copy of the image can be disposed of after the construction of this object.

        :param resize_resolution: the source image will be resized to this dimension, the aspect
            ratio is maintained if ``aspect_correct`` is ``True``. This occurs once when the first
            frame is read, a copy is then yielded for each frame that is read. The provided
            resolution will be aligned by ``align`` if it is not ``None``.

        :param aspect_correct: Should resize operations be aspect correct?

        :param align: Align by this amount of pixels, if the input file is not aligned
            to this amount of pixels, it will be aligned by resizing. Passing ``None``
            or ``1`` disables alignment.

        :param image_repetitions: number of frames that this mock reader provides
            using a copy of the source image.
        :param image_processor: optionally process the initial image with
            this image processor, this occurs once.
        """
        self._img = _image.copy_img(img)
        self._idx = 0
        self._aspect_correct = aspect_correct
        self._align = align
        self._resize_resolution = resize_resolution

        total_frames = image_repetitions
        fps = 30.0
        frame_duration = 1000 / fps

        # predict size after processing
        width, height = _image.resize_image_calc(
            old_size=self._img.size,
            new_size=resize_resolution,
            aspect_correct=aspect_correct,
            align=align
        )

        super().__init__(width=width,
                         height=height,
                         fps=fps,
                         frame_duration=frame_duration,
                         total_frames=total_frames,
                         image_processor=image_processor)

        # Only need to process once
        self._processed_flag = False

    @property
    def total_frames(self) -> int:
        """
        Settable total_frames property.

        :return: frame count
        """
        return self._total_frames

    @total_frames.setter
    def total_frames(self, cnt):
        """
        Settable total_frames property.
        """
        self._total_frames = cnt

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._img.close()

    def __next__(self) -> PIL.Image.Image:

        if not self._processed_flag:
            # All the other readers behave in a way where processing
            # happens on read, this needs to be here as to not mess up
            # the order of debugging/message output from image processors.
            # processing only needs to occur once.
            self._img = self.process_image(image=self._img,
                                           resize_resolution=self._resize_resolution,
                                           aspect_correct=self._aspect_correct,
                                           align=self._align)

            self._processed_flag = True

        if self._idx < self.total_frames:
            self._idx += 1
            return _image.copy_img(self._img)
        else:
            raise StopIteration


class MockTensorReader(AnimationReader):
    """
    Implementation of :py:class:`.AnimationReader` that yields a single tensor
    as many times as desired to mock/emulate an animation with tensor data.
    
    This reader is used for .pt, .pth, and .safetensors files containing latent tensors.
    No image processing, resizing, or alignment operations are performed on tensors.
    """

    def __init__(self,
                 tensor: torch.Tensor,
                 file_source: str,
                 tensor_repetitions: int = 1):
        """
        :param tensor: source tensor to yield for each frame
        :param file_source: source filename for the tensor data
        :param tensor_repetitions: number of frames that this mock reader provides
            using the source tensor
        """
        self._tensor = tensor
        self._file_source = file_source
        self._idx = 0

        total_frames = tensor_repetitions
        fps = 30.0
        frame_duration = 1000 / fps

        # For tensors, we don't have meaningful width/height
        # Use tensor shape if it's 4D (batch, channels, height, width)
        if len(tensor.shape) >= 2:
            height = tensor.shape[-2] if len(tensor.shape) >= 2 else 1
            width = tensor.shape[-1] if len(tensor.shape) >= 1 else 1
        else:
            width = height = 1

        super().__init__(width=width,
                         height=height,
                         fps=fps,
                         frame_duration=frame_duration,
                         total_frames=total_frames)

    @property
    def total_frames(self) -> int:
        """
        Settable total_frames property.

        :return: frame count
        """
        return self._total_frames

    @total_frames.setter
    def total_frames(self, cnt):
        """
        Settable total_frames property.
        """
        self._total_frames = cnt

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Tensors don't need explicit cleanup
        pass

    def __next__(self) -> torch.Tensor:
        if self._idx < self.total_frames:
            self._idx += 1
            # Return the tensor directly - cloning is only needed if the caller modifies it
            # Most use cases just read the tensor, so avoid unnecessary memory overhead
            result = self._tensor
            # Set a filename-like attribute for consistency (this doesn't modify the tensor data)
            if hasattr(result, 'filename'):
                result.filename = self._file_source
            return result
        else:
            raise StopIteration


def _exif_orient(image):
    exif = image.getexif()
    for k in exif.keys():
        if k != 0x0112:
            exif[k] = None
            del exif[k]
    new_exif = exif.tobytes()
    image.info["exif"] = new_exif
    return PIL.ImageOps.exif_transpose(image)


def is_downloadable_url(string) -> bool:
    """
    Does a string represent a URL that can be downloaded from by :py:mod:`dgenerate.mediainput`?

    :param string: the string
    :return: ``True`` or ``False``
    """
    return string.startswith('http://') or string.startswith('https://')


def get_supported_animated_image_mimetypes() -> list[str]:
    """
    Get a list of mimetypes that are considered to be supported animated image mimetypes.

    :return: list of mimetype strings.
    """
    return ['image/gif', 'image/webp', 'image/apng']


def _get_read_video_file_extensions() -> list[str]:
    return _filetypes.video_read_extensions()


def get_supported_animation_reader_formats():
    """
    Supported animation reader formats, file extensions with no period.

    :return: list of file extensions.
    """
    return _filetypes.animation_read_extensions()


def get_supported_image_formats():
    """
    What file extensions does PIL/Pillow support for reading?

    File extensions are returned without a period.

    :return: list of file extensions
    """
    return _filetypes.image_read_extensions()


def get_supported_static_image_mimetypes() -> list[str]:
    """
    Get a list of mimetypes that are considered to be supported static image mimetypes.

    :return: list of mimetype strings.
    """
    return [
        "image/psd",  # psd
        "image/palm",  # palm
        "application/photoshop",  # psd alternative
        "application/psd",  # psd alternative
        "application/octet-stream",  # bufr, pfm; known extensions are reclassified on download
        "application/x-hdf",  # h5, hdf
        "image/vnd.ms-dds",  # dds
        "application/jpg",  # jpg alternative
        "image/x-bw",  # bw
        "image/jpx",  # jp2 alternative
        "application/x-bmp",  # bmp alternative
        "image/x-icon",  # ico alternative
        "image/x-icns",  # icns
        "application/x-im",  # im
        "image/bmp",  # bmp, dib
        "image/x-tga",  # tga alternative
        "image/pipeg",  # jfif
        "image/jpeg2000-image",  # jp2 alternative
        "application/x-msmetafile",  # wmf, emf
        "application/x-grib",  # grib
        "image/png",  # png
        "image/vnd.microsoft.icon",  # ico
        "image/x-targa",  # tga, icb, vda, vst
        "application/postscript",  # ps, eps
        "image/blp",  # blp
        "application/pdf",  # pdf
        "application/x-photoshop",  # psd alternative
        "image/jpg",  # jpg alternative
        "image/j2k",  # jp2 alternative
        "application/png",  # png alternative
        "image/jpeg2000",  # jp2 alternative
        "image/x-pcx",  # pcx
        "image/tga",  # tga alternative
        "image/x-portable-anymap",  # pbm, pgm, ppm, pnm
        "image/sgi",  # sgi
        "application/bmp",  # bmp alternative
        "image/targa",  # tga alternative
        "image/vnd.adobe.photoshop",  # psd
        "application/x-jpg",  # jpg alternative
        "image/x-bitmap",  # bmp alternative
        "image/x-bmp",  # bmp alternative
        "image/x-mspaint",  # msp
        "image/x-rgb",  # rgb, rgba
        "image/jp2",  # jp2, j2k, jpc, jpf, jpx, j2c
        "image/mpo",  # mpo
        "image/x-jpeg2000-image",  # jp2 alternative
        "image/jpeg",  # jpg, jpeg, jpe
        "application/x-png",  # png alternative
        "image/tiff",  # tif, tiff
        "image/x-xbitmap"  # xbm
    ]


def get_supported_image_mimetypes() -> list[str]:
    """
    Get all supported ``--image-seeds`` image mimetypes, including animated image mimetypes

    :return: list of strings
    """
    return get_supported_static_image_mimetypes() + get_supported_animated_image_mimetypes()


def get_supported_video_mimetypes() -> list[str]:
    """
    Get all supported ``--image-seeds`` video mimetypes, may contain a wildcard

    :return: list of strings
    """
    return ['video/*']


def get_supported_mimetypes() -> list[str]:
    """
    Get all supported ``--image-seeds`` mimetypes, video mimetype may contain a wildcard.

    :return: list of strings
    """
    return list(
        set(get_supported_image_mimetypes()) |
        set(get_supported_video_mimetypes()) |
        set(get_supported_tensor_mimetypes())
    )


def get_supported_tensor_formats() -> list[str]:
    """
    Get supported tensor file formats for latent loading.
    
    :return: list of file extensions without periods
    """
    return _filetypes.tensor_extensions()


def get_supported_tensor_mimetypes() -> list[str]:
    """
    Get supported tensor mimetypes for latent loading.
    
    :return: list of mimetype strings
    """
    return ['application/octet-stream']


def _reject_tensor_pixel_path(path: str, kind: str) -> None:
    if is_tensor_file(path):
        raise ImageSeedError(
            f'{kind} path "{path}" is a tensor file. This input expects images in pixel space, '
            f'tensor files are not supported.')


def is_tensor_file(path: str) -> bool:
    """
    Check if a file path appears to be a tensor file based on extension.
    
    :param path: file path or URL
    :return: ``True`` if it appears to be a tensor file
    """
    _, ext = url_aware_splitext(path)
    return ext.lstrip('.').lower() in get_supported_tensor_formats()


def load_tensor_file(path_or_file: typing.BinaryIO | str, file_source: str) -> torch.Tensor:
    """
    Load a tensor from a .pt, .pth, or .safetensors file.
    
    :param path_or_file: file path or binary IO object
    :param file_source: source filename for error reporting
    :return: loaded tensor
    :raises MediaIdentificationError: if the file cannot be loaded or if the file format is not supported
    """
    _, ext = os.path.splitext(file_source)
    ext = ext.lstrip('.').lower()

    try:
        if ext in ['pt', 'pth']:
            if isinstance(path_or_file, str):
                tensor = torch.load(path_or_file, map_location='cpu', weights_only=True)
            else:
                tensor = torch.load(path_or_file, map_location='cpu', weights_only=True)
        elif ext == 'safetensors':
            if isinstance(path_or_file, str):
                tensor_dict = safetensors.torch.load_file(path_or_file, device='cpu')
            else:
                # safetensors doesn't support loading from file objects directly
                # We'd need to save to a temporary file first
                tmp_name = None
                try:
                    with tempfile.NamedTemporaryFile(suffix='.safetensors', delete=False) as tmp:
                        tmp.write(path_or_file.read())
                        tmp.flush()
                        tmp_name = tmp.name  # Store the name before closing

                    tensor_dict = safetensors.torch.load_file(tmp_name, device='cpu')
                finally:
                    # Clean up the temporary file
                    if tmp_name is not None:
                        try:
                            os.unlink(tmp_name)
                        except (OSError, PermissionError):
                            # On Windows, sometimes the file is still locked
                            # Try again after a short delay
                            import time
                            time.sleep(0.1)
                            try:
                                os.unlink(tmp_name)
                            except (OSError, PermissionError):
                                # If it still fails, just leave it for the OS to clean up
                                pass

            # Handle both single tensor and dictionary of tensors
            if len(tensor_dict) == 1:
                tensor = next(iter(tensor_dict.values()))
            else:
                # If multiple tensors, look for common latent keys
                latent_keys = ['latent', 'latents', 'sample', 'samples']
                for key in latent_keys:
                    if key in tensor_dict:
                        tensor = tensor_dict[key]
                        break
                else:
                    # If no common key found, take the first tensor
                    tensor = next(iter(tensor_dict.values()))
        else:
            raise MediaIdentificationError(f'Unsupported tensor file format: {ext}')

        # Ensure we have a tensor
        if not isinstance(tensor, torch.Tensor):
            raise MediaIdentificationError(
                f'File "{file_source}" does not contain a valid tensor')

        return tensor

    except Exception as e:
        if isinstance(e, MediaIdentificationError):
            raise
        raise MediaIdentificationError(
            f'Error loading tensor file "{file_source}": {str(e)}')


def separate_images_and_tensors(
        items: _types.ImagesOrTensors
) -> tuple[list[PIL.Image.Image], list[torch.Tensor]]:
    """
    Separate a sequence of images or tensors into separate sequences.
    
    Note: The input should be homogeneous (all images or all tensors), but this function
    can handle mixed inputs for validation purposes.
    
    :param items: Sequence of PIL Images or torch Tensors (should be homogeneous)
    :return: Tuple of (images, tensors) where each can be empty if no items of that type exist
    """

    images = []
    tensors = []

    for item in items:
        if _image.is_image(item):
            images.append(item)
        elif _torchutil.is_tensor(item):
            tensors.append(item)

    # noinspection PyTypeChecker
    return images, tensors


def mimetype_is_tensor(mimetype: str) -> bool:
    """
    Check if a mimetype is one that dgenerate considers a tensor file

    :param mimetype: The mimetype string
    :return: bool
    """
    return mimetype in get_supported_tensor_mimetypes()


def mimetype_is_animated_image(mimetype: str) -> bool:
    """
    Check if a mimetype is one that dgenerate considers an animated image

    :param mimetype: The mimetype string
    :return: bool
    """
    return mimetype in get_supported_animated_image_mimetypes()


_PNG_MIMETYPES = frozenset({'image/png', 'application/png', 'application/x-png'})


def _rewind_media(file) -> None:
    seek = getattr(file, 'seek', None)
    if callable(seek):
        try:
            seek(0)
        except Exception:
            return


def _stream_is_animated_png(file) -> bool:
    """True when a PNG stream contains an APNG ``acTL`` chunk."""
    owned = isinstance(file, str)
    handle = open(file, 'rb') if owned else file
    try:
        header = handle.read(8)
        if header != b'\x89PNG\r\n\x1a\n':
            return False
        while True:
            length_bytes = handle.read(4)
            if len(length_bytes) < 4:
                return False
            length = int.from_bytes(length_bytes, 'big')
            chunk_type = handle.read(4)
            if chunk_type == b'acTL':
                return True
            if chunk_type in (b'IEND', b'') or len(chunk_type) < 4:
                return False
            handle.seek(length + 4, os.SEEK_CUR)
    except Exception:
        return False
    finally:
        if owned:
            handle.close()
        else:
            _rewind_media(file)


def mimetype_is_png(mimetype: str) -> bool:
    return mimetype in _PNG_MIMETYPES


def _video_stream_fps(stream, file_source: str) -> float:
    for rate in (stream.average_rate, getattr(stream, 'guessed_rate', None), stream.base_rate):
        if not rate:
            continue
        fps = float(rate)
        if fps > 0:
            return fps
    raise MediaIdentificationError(
        f'Video file has no usable frame rate: "{file_source}"')


def _video_display_rotation(container, stream) -> int:
    """Display rotation in degrees, from the first decoded frame."""
    try:
        frame = next(container.decode(video=0))
        rotation = int(getattr(frame, 'rotation', 0) or 0)
    except Exception:
        rotation = 0
    try:
        container.seek(0)
    except Exception:
        pass
    return rotation


def _orient_video_frame(frame) -> PIL.Image.Image:
    """Convert a decoded video frame and apply its display rotation."""
    rgb_image = frame.to_image()
    rotation = int(getattr(frame, 'rotation', 0) or 0)
    if rotation:
        oriented = rgb_image.rotate(rotation, expand=True)
        rgb_image.close()
        return oriented
    return rgb_image


def mimetype_is_static_image(mimetype: str) -> bool:
    """
    Check if a mimetype is one that dgenerate considers a static image

    :param mimetype: The mimetype string
    :return: bool
    """
    return mimetype in get_supported_static_image_mimetypes()


def mimetype_is_video(mimetype: str) -> bool:
    """
    Check if a mimetype is a video mimetype supported by dgenerate

    :param mimetype: The mimetype string

    :return: bool
    """
    if mimetype is None:
        return False
    return mimetype.startswith('video')


# noinspection PyPep8
def mimetype_is_supported(mimetype: str) -> bool:
    """
    Check if dgenerate supports a given input mimetype

    :param mimetype: The mimetype string

    :return: bool
    """
    return mimetype_is_static_image(mimetype) or \
        mimetype_is_animated_image(mimetype) or \
        mimetype_is_video(mimetype) or \
        mimetype_is_tensor(mimetype)


class IPAdapterImageUri:
    path: str
    """
    File path or URL to an image.
    """

    resize: _types.OptionalSize
    """
    Image resize dimension as a ``(width, height)`` tuple, or ``None``.
    The URI form is ``WIDTHxHEIGHT`` or ``WIDTH``.
    """

    aspect: bool
    """
    Aspect correct resizing?
    """

    align: int
    """
    Pixel alignment, defaults to 1.
    """

    def __init__(self, path, resize, aspect, align):
        self.path = path
        self.resize = resize
        self.aspect = aspect
        self.align = align

    def __str__(self):
        result = f'path={self.path}'
        if self.resize is not None:
            result += f', resize={self.resize}'
        result += f', aspect={self.aspect}, align={self.align}'
        return f'IPAdapterImageSpec({result})'

    def __repr__(self):
        return str(self)


class ImageSeedParseResult:
    """
    The result of parsing an ``--image-seeds`` uri
    """

    uri: str
    """
    The original URI string the image seed was parsed from.
    """

    multi_image_mode: bool
    """
    Are there multiple img2img images associated with this image seed?
    
    This indicates that ``--image-seeds "images: image1.png, image2.png"`` syntax was used, in
    order to differentiate from a control image sequence specification.
    """

    images: _types.Paths | None
    """
    Optional image paths that will be used for img2img operations
    or the base image in inpaint operations. 
    
    Or controlnet guidance paths, in the case that ``images: ...`` syntax is not
    being used (``multi_image_mode==False``) and there are multiple provided images, 
    and ``is_single_spec`` is ``True``.
    
    A path being a file path, or an HTTP/HTTPS URL.
    """

    mask_images: _types.Paths | None = None
    """
    Optional inpaint mask paths, may be HTTP/HTTPS URLs or file paths.
    
    This may be multiple masks when there are multiple img2img image paths,
    for example: ``--image-seeds "images: image1.png, image2.png; mask1.png, mask2.png"``
    
    There will always be an equal number of images and mask images when
    :py:attr:`.ImageSeedParseResult.images` is set.
    
    If a single mask is supplied for multiple images, the mask path is duplicated to match
    the amount of images.
    """

    control_images: _types.Paths | None = None
    """
    Optional controlnet guidance path, or a sequence of controlnet guidance paths. 
    This field is only used when the secondary syntax of ``--image-seeds`` is encountered.
    
    IE: This parameter is only filled if the keyword argument ``control`` is used.
    
    In parses such as:
    
        * ``--image-seeds "img2img.png;control=control.png"``
        * ``--image-seeds "img2img.png;control=control1.png, control2.png"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control.png"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control1.png, control2.png"``
        
    """

    adapter_images: collections.abc.Sequence[
                        collections.abc.Sequence[IPAdapterImageUri]] | None = None
    """
    IP Adapter image URIs.

    In parses such as:
    
        * ``--image-seeds "adapter: adapter-image1.png + adapter-image2.png"``
        * ``--image-seeds "adapter: adapter-image1.png + adapter-image2.png;control=control.png"``
        * ``--image-seeds "img2img.png;adapter=adapter-image1.png + adapter-image2.png"``
        * ``--image-seeds "img2img.png;adapter=adapter-image1.png + adapter-image2.png;control=control.png"``
        * ``--image-seeds "img2img.png;adapter=adapter-image1.png + adapter-image2.png;mask=inpaint-mask.png;control=control.png"``
    """

    audio_latents: _types.OptionalPath = None
    """
    Optional MiniMax-H3 audio noise from the image-seed keyword ``audio-latents``.

    One ``.pt``, ``.pth``, or ``.safetensors`` file. The video noise stays on ``latents``.
    """

    latents: _types.Paths | None = None
    """
    Optional raw latent tensor paths (.pt, .pth, .safetensors files).
    
    In parses such as:
    
        * ``--image-seeds "latents: latents1.pt, latents2.pt"``
        * ``--image-seeds "img2img.png;latents=latents.pt"``
        * ``--image-seeds "images: img2img1.png, img2img2.png;latents=latents1.pt, latents2.pt"``
        
    Raw latents are loaded as-is without any image processing, resizing, or alignment operations.
    """

    reference_images: _types.Paths | None = None
    """
    Extra reference images from the image-seed keyword ``reference``.

    A still is repeated across an animation. A video is zipped with the seed
    image and the mask, and the shortest animation sets the length. Flux.2
    Klein inpaint passes the frame's references as ``image_reference``.
    Flux.2 text-to-image references are the seed images themselves.
    """

    end_image: _types.OptionalPath = None
    """
    Optional last-frame image for video models.

    In parses such as:

        * ``--image-seeds "first.png;last-frame=last.png"``

    Image pipelines do not accept this argument.
    """

    floyd_image: _types.OptionalPath = None
    """
    Optional path to a result from a Deep Floyd IF stage, used only for img2img and inpainting mode
    with Deep Floyd. This is the only way to specify the image that was output by a stage in that case.
    
    The arguments floyd and control are mutually exclusive.
    
    In parses such as:
    
        * ``--image-seeds "img2img.png;floyd=stage1-output.png"``
        * ``--image-seeds "img2img.png;mask=mask.png;floyd=stage1-output.png"``
        
    There can only ever be one floyd stage image provided.
    """

    resize_resolution: _types.OptionalSize = None
    """
    Per image user specified resize resolution for image, mask, and control image 
    components of the ``--image-seeds`` specification.
    
    This field is available in parses such as:
    
        * ``--image-seeds "img2img.png;512x512"``
        * ``--image-seeds "img2img.png;mask.png;512x512"``
        * ``--image-seeds "img2img.png;control=control.png;resize=512x512"``
        * ``--image-seeds "img2img.png;control=control1.png, control2.png;resize=512x512"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control.png;resize=512x512"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control1.png, control2.png;resize=512x512"``
        
    This should override any globally defined resize value.
    """

    resize_align: _types.OptionalInteger = None
    """
    Per image user specified resize alignment for image, mask, and control image 
    components of the ``--image-seeds`` specification.
    
    This field is available in parses such as:
    
        * ``--image-seeds "img2img.png;control=control.png;align=64"``
        * ``--image-seeds "img2img.png;control=control1.png, control2.png;align=64"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control.png;align=64"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control1.png, control2.png;align=64"``
        
    This will overwrite any default global value (usually 1), the provided value must be divisible by 
    the global value defined by the parser, or a parse error will occur.
    """

    aspect_correct: _types.OptionalBoolean = None
    """
    Aspect correct resize setting override from the **aspect** image seed keyword argument, 
    if this is None it was not specified. This value if defined should override any globally
    defined aspect correct resize setting.
    """

    frame_start: _types.OptionalInteger = None
    """
    Optional start frame specification for per-image seed slicing.
    """

    frame_end: _types.OptionalInteger = None
    """
    Optional end frame specification for per-image seed slicing.
    """

    ltx_condition_index: _types.OptionalInteger = None
    """
    Latent frame selected by the image-seed keyword ``ltx-index``.

    LTX stores time in the VAE at 8 output frames per latent frame after the
    first. ``0`` is output frame 0. ``-1`` is the last latent frame, the same
    slot as ``last-frame=``. A still is held across the output frames that latent
    frame covers. A video starts at that latent frame.

    ``None`` means the keyword was omitted. The primary path then starts at
    latent frame 0. An extra condition after ``++`` must set this.

    Only ``--model-type ltx2`` and ``ltx-video`` accept the keyword.
    """

    ltx_condition_strength: _types.OptionalFloat = None
    """
    Condition weight selected by the image-seed keyword ``strength``.

    From 0 to 1. ``1`` keeps the conditioning frames. A lower value lets the
    generated frames leave them. ``None`` means the keyword was omitted.
    For LTX that is full strength, unless ``--image-seed-strengths`` supplies
    a value. For img2img, an omitted keyword uses ``--image-seed-strengths``.

    ``last-frame=`` does not read this value and stays at strength 1. Use
    ``ltx-index=-1`` with ``strength`` when the last frame needs another weight.
    """

    wan_pose_video: _types.OptionalPath = None
    """
    Pose skeleton clip from the image-seed keyword ``wan-pose``.

    Only ``--model-type wan-animate`` accepts the keyword.
    """

    wan_face_video: _types.OptionalPath = None
    """
    Cropped face clip from the image-seed keyword ``wan-face``.

    Only ``--model-type wan-animate`` accepts the keyword.
    """

    wan_background_video: _types.OptionalPath = None
    """
    Background clip from the image-seed keyword ``wan-background``.

    Only ``--model-type wan-animate`` replace mode accepts the keyword.
    """

    wan_driving_video: _types.OptionalPath = None
    """
    Driving clip from the image-seed keyword ``wan-driving``.

    Used with ``--wan-animate-preprocess`` or ``--wan-pose-image-processors``
    and ``--wan-face-image-processors`` to derive ``wan-pose=`` and ``wan-face=``.
    """

    ltx_extra_conditions: list | None = None
    """
    Further LTX conditions from a ``++`` split of one ``--image-seeds`` value.

    The separator is a space, two plus signs, and a space. Quote a path that
    contains that text. Each entry is an
    :py:class:`ImageSeedParseResult` for one file, with its own
    ``ltx_condition_index`` and ``ltx_condition_strength``. Every extra group
    must include ``ltx-index``. ``last-frame=``, ``control=``, masks, and latents stay
    on the primary group.

    ``None`` when the seed has a single group.
    """

    def get_control_image_paths(self) -> _types.Paths | None:
        """
        Return :py:attr:`.ImageSeedParseResult.images` if :py:attr:`.ImageSeedParseResult.is_single_spec` is ``True``
        and :py:attr:`.ImageSeedParseResult.multi_image_mode` is ``False``.

        Otherwise, return :py:attr:`.ImageSeedParseResult.control_images`, or ``None`` if it is not set.

        :return: list of resource paths, or None
        """
        if self.is_single_spec and not self.multi_image_mode:
            return self.images
        elif self.control_images:
            return self.control_images
        else:
            return None

    @property
    def has_ip_adapter_images(self) -> bool:
        return self.adapter_images is not None

    @property
    def is_single_spec(self) -> bool:
        """
        Is this ``--image-seeds`` uri a single resource or resource group specification existing
        within the **images** attribute of this object?

        For instance could it be a img2img definition / sequence of img2img images using
        the ``images: ...`` syntax, or a sequence of controlnet guidance images?

        This requires that ``mask_images``, ``control_images``, ``floyd_image``, ``end_image``, ``reference_images``, ``adapter_images``, ``latents``, ``audio_latents``, the Wan-Animate clips, and the LTX conditions are all undefined.

        Possible parses which trigger this condition are:

            * ``--image-seeds "img2img.png"``
            * ``--image-seeds "control-image.png"``
            * ``--image-seeds "control-image1.png, control-image2.png"``
            * ``--image-seeds "images: img2img-1.png, img2img-2.png"``

        Since this is an ambiguous parse, it must be resolved later with the help of other specified arguments.
        Such as by the specification of ``--control-nets``, which makes the intention unambiguous.

        :return: bool
        """

        return self.mask_images is None \
            and self.control_images is None \
            and self.floyd_image is None \
            and self.end_image is None \
            and self.reference_images is None \
            and self.adapter_images is None \
            and self.latents is None \
            and self.audio_latents is None \
            and self.wan_pose_video is None \
            and self.wan_face_video is None \
            and self.wan_background_video is None \
            and self.wan_driving_video is None \
            and self.ltx_condition_index is None \
            and self.ltx_condition_strength is None \
            and not self.ltx_extra_conditions


ParsedImageSeeds = collections.abc.Sequence[ImageSeedParseResult]
OptionalParsedImageSeeds = typing.Optional[ParsedImageSeeds]

_ip_adapter_image_parser = _textprocessing.ConceptUriParser(
    'Adapter Image', ['resize', 'aspect', 'align'], delimiter='|')


def _parse_ip_adapter_uri(uri: str) -> IPAdapterImageUri:
    uri = uri.strip()
    adapter_parts = _textprocessing.tokenized_split(uri, '|')

    if len(adapter_parts) == 1 and _textprocessing.is_quoted(uri):
        # the quotes may surround the path, or the path and its arguments
        uri = _textprocessing.unquote(uri, escapes_in_quoted=True)
        adapter_parts = uri.split('|')

    resize = None
    aspect = True
    align = 1

    if len(adapter_parts) == 1:
        path = adapter_parts[0]
    else:
        result = _ip_adapter_image_parser.parse(uri)
        path = result.concept

        resize_arg = result.args.get('resize', None)
        if resize_arg is not None:
            try:
                resize = _textprocessing.parse_image_size(resize_arg)
            except ValueError:
                raise ImageSeedParseError(
                    f'Could not parse adapter image "resize" argument: {resize_arg}')

        try:
            aspect = _types.parse_bool(result.args.get('aspect', True))
        except ValueError:
            raise ImageSeedParseError(
                f'Could not parse adapter image "aspect" argument: {result.args["aspect"]}')

        try:
            align = int(result.args.get('align', 1))
        except ValueError:
            raise ImageSeedParseError(
                f'Could not parse adapter image "align" argument: {result.args["align"]}')

    if not (is_downloadable_url(path) or os.path.exists(path)):
        raise ImageSeedFileNotFoundError(
            f'Adapter image file "{path}" does not exist.')

    if is_tensor_file(path):
        raise ImageSeedParseError(
            f'IP Adapter image path "{path}" is a tensor file. IP Adapter expect images in pixel space, '
            f'tensor files are not supported for IP Adapter images.')

    return IPAdapterImageUri(path, resize, aspect, align)


def _parse_ip_adapter_groups(text: str) -> list[list[IPAdapterImageUri]]:
    """
    Parse adapter images, ``,`` separates IP Adapter models and ``+`` separates the images of one model.

    Quotes are kept until each image is parsed, so that a quoted path can contain either separator.
    """
    groups = []
    try:
        for group in _textprocessing.tokenized_split(text, ','):
            if not group.strip():
                raise ImageSeedParseError('Missing adapter image definition, stray comma?')
            groups.append([_parse_ip_adapter_uri(image)
                           for image in _textprocessing.tokenized_split(group, '+')])
    except (_textprocessing.TokenizedSplitSyntaxError,
            _textprocessing.UnquoteSyntaxError,
            _textprocessing.ConceptUriParseError) as e:
        raise ImageSeedParseError(
            f'Parsing error in adapter image URI "{text}": {str(e).strip()}') from e
    return groups


# noinspection HttpUrlsUsage
def _parse_image_seed_uri_legacy(uri: str, align: int = 8) -> ImageSeedParseResult:
    try:
        parts = _textprocessing.tokenized_split(uri, ';')
        parts_iter = iter(parts)
    except _textprocessing.TokenizedSplitSyntaxError as e:
        raise ImageSeedParseError(
            f'Parsing error in image seed URI "{uri}": {str(e).strip()}')

    result = ImageSeedParseResult()
    result.uri = uri

    try:
        first = next(parts_iter)
    except StopIteration:
        raise ImageSeedParseError(
            f'Parsing error in image seed URI "{uri}": empty specification.')

    result.multi_image_mode = first.startswith('images:')
    if result.multi_image_mode:
        result.images = []
        first = first.removeprefix('images:').strip()

    ip_adapter_mode = first.startswith('adapter:')
    if ip_adapter_mode:
        result.adapter_images = _parse_ip_adapter_groups(
            first.removeprefix('adapter:').strip())
        first = ''

    latents_mode = first.startswith('latents:')
    if latents_mode:
        result.latents = []
        first = first.removeprefix('latents:').strip()

    if not ip_adapter_mode and not latents_mode:
        result.images = []

    try:
        first_parts = [t.strip() for t in _textprocessing.tokenized_split(
            first, ',', remove_quotes=True, escapes_in_quoted=True)]

    except _textprocessing.TokenizedSplitSyntaxError as e:
        raise ImageSeedParseError(
            f'Parsing error in image seed URI "{uri}": {str(e).strip()}')

    for part in first_parts:
        if latents_mode:
            if not is_tensor_file(part):
                raise ImageSeedParseError(
                    f'Latent file "{part}" must be a tensor file (.pt, .pth, or .safetensors).')
            if not (is_downloadable_url(part) or os.path.exists(part)):
                raise ImageSeedFileNotFoundError(
                    f'Latent tensor file "{part}" does not exist.')
            result.latents.append(part)
        elif result.multi_image_mode:
            if not (is_downloadable_url(part) or os.path.exists(part)):
                raise ImageSeedFileNotFoundError(
                    f'Image seed file "{part}" does not exist.')
            else:
                result.images.append(part)
        else:
            if not (is_downloadable_url(part) or os.path.exists(part)):
                if len(first_parts) > 1:
                    raise ImageSeedFileNotFoundError(
                        f'Control image file "{part}" does not exist.')
                else:
                    raise ImageSeedFileNotFoundError(
                        f'Image seed file "{part}" does not exist.')
            result.images.append(part)

    if len(first_parts) > 1 and not ip_adapter_mode and not latents_mode:
        result.images = first_parts
    elif ip_adapter_mode:
        result.images = None
    elif latents_mode:
        result.images = None

    def parse_multi_mask(mask_part):
        if not result.multi_image_mode or not result.images:
            return False, None

        try:
            masks = _textprocessing.tokenized_split(
                mask_part, ',', strict=True, remove_quotes=True, escapes_in_quoted=True)

            if len(masks) != 1 and len(masks) != len(result.images):
                raise ImageSeedParseError(
                    f'Must specify one inpaint mask for multiple seed images, '
                    f'or a mask for each seed image.')

            for m in masks:
                if not (is_downloadable_url(m) or os.path.exists(m)):
                    return False, None

            if len(masks) == 1:
                masks *= len(result.images)

            return True, masks

        except _textprocessing.TokenizedSplitSyntaxError:
            return False, None

    for part in parts_iter:
        if part == '':
            raise ImageSeedParseError(
                'Missing inpaint mask image or output size specification, '
                'check image seed syntax, stray semicolon?')

        if (multi_mask := parse_multi_mask(part))[0]:
            result.mask_images = multi_mask[1]
        else:
            # For single mask images, strip quotes if present
            if _textprocessing.is_quoted(part):
                part = _textprocessing.unquote(
                    part, escapes_in_quoted=True
                    )
            
            if is_downloadable_url(part):
                result.mask_images = [part]
            elif os.path.exists(part):
                result.mask_images = [part]
            else:
                try:
                    dimensions = _textprocessing.parse_image_size(part)
                except ValueError:
                    # This is correct and more informative
                    # though it is counter intuitive
                    raise ImageSeedFileNotFoundError(
                        f'Inpaint mask file "{part}" does not exist.')

                for d_idx, d in enumerate(dimensions):
                    if d % align != 0:
                        raise ImageSeedArgumentError(
                            f'Image seed resize {["width", "height"][d_idx]} '
                            f'dimension {d} is not divisible by {align}.')

                if result.resize_resolution is not None:
                    raise ImageSeedArgumentError(
                        'Resize resolution argument defined multiple times.')

                result.resize_resolution = dimensions

    if result.multi_image_mode:
        if not result.images:
            raise ImageSeedParseError(
                'Must specify at least one file when using the "images: ..." '
                'image seed syntax, no files were specified.'
            )

    if ip_adapter_mode:
        if not result.adapter_images:
            raise ImageSeedParseError(
                'Must specify at least one file when using the "adapter: ..." '
                'image seed syntax, no files were specified.'
            )

        if result.resize_resolution or result.mask_images:
            raise ImageSeedParseError(
                'Cannot use resize resolution or inpaint mask '
                'syntax with IP adapter only image seed input.')

    if latents_mode:
        if not result.latents:
            raise ImageSeedParseError(
                'Must specify at least one file when using the "latents: ..." '
                'image seed syntax, no files were specified.'
            )

        if result.resize_resolution or result.mask_images:
            raise ImageSeedParseError(
                'Cannot use resize resolution or inpaint mask '
                'syntax with latents only image seed input.')

    if result.images and len(result.images) > 1 and result.mask_images and not result.multi_image_mode:
        raise ImageSeedParseError(
            'Cannot use multiple image inputs with inpaint '
            'masks without using the "images:" syntax."'
        )

    if result.mask_images and len(result.mask_images) > len(result.images):
        raise ImageSeedParseError(
            'There cannot be more "mask" images than image seed image inputs.')

    return result


def _parse_image_seed_strength(args) -> float | None:
    raw = args.get('strength', None)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ImageSeedArgumentError(
            'Image seed strength must be a number from 0 to 1.')
    if value < 0 or value > 1:
        raise ImageSeedArgumentError(
            'Image seed strength must be from 0 to 1.')
    return value


def _split_ltx_condition_groups(uri: str) -> list[str]:
    """
    Split an image seed on ``++``, with a space on each side, outside quotes.

    A quoted path may contain that text, the same way a quoted path may
    contain ``;``, ``,``, ``+``, or ``|``.
    """
    try:
        return _textprocessing.tokenized_split(uri, ' ++ ')
    except _textprocessing.TokenizedSplitSyntaxError as e:
        raise ImageSeedParseError(
            f'Image seed URI parsing error: {str(e).strip()}') from e


def parse_image_seed_uri(uri: str, align: int | None = 8) -> ImageSeedParseResult:
    """
    Parse an ``--image-seeds`` uri into its constituents

    All URI related errors raised by this function derive from :py:exc:`.ImageSeedError`.

    :raises ImageSeedParseError: on syntactical parsing errors
    :raises ImageSeedArgumentError: on image seed URI argument errors
    :raises ImageSeedFileNotFoundError: when a file mentioned in an image seed does not exist on disk

    :param uri: ``--image-seeds`` uri
    :param align: do not allow per image seed resize resolutions that are not aligned to this value,
        setting this value to 1 or ``None`` disables alignment checks.

    :raise ValueError: On ``align < 1``

    :return: :py:class:`.ImageSeedParseResult`
    """

    if align is None:
        align = 1
    elif align < 1:
        raise ValueError('align argument may not be less than one.')

    groups = _split_ltx_condition_groups(uri)
    if len(groups) > 1:
        primary = parse_image_seed_uri(groups[0], align=align)
        extras = []
        for group in groups[1:]:
            if not group:
                raise ImageSeedParseError(
                    'An image seed condition group is empty. Check the " ++ " separators.')
            extra = parse_image_seed_uri(group, align=align)
            if (extra.ltx_extra_conditions or extra.mask_images or extra.control_images
                    or extra.end_image or extra.reference_images or extra.adapter_images
                    or extra.floyd_image
                    or extra.wan_pose_video or extra.wan_face_video
                    or extra.wan_background_video or extra.wan_driving_video
                    or extra.latents or extra.multi_image_mode
                    or not extra.images or len(extra.images) != 1):
                raise ImageSeedParseError(
                    'An extra LTX condition accepts one path with ltx-index and strength. '
                    f'Got "{group}".')
            if extra.ltx_condition_index is None:
                raise ImageSeedParseError(
                    f'An extra LTX condition needs ltx-index=. Got "{group}".')
            extras.append(extra)
        primary.ltx_extra_conditions = extras
        return primary

    keyword_args = ['mask',
                    'control',
                    'adapter',
                    'latents',
                    'floyd',
                    'last-frame',
                    'reference',
                    'audio-latents',
                    'wan-pose',
                    'wan-face',
                    'wan-background',
                    'wan-driving',
                    'resize',
                    'align',
                    'aspect',
                    'frame-start',
                    'frame-end',
                    'ltx-index',
                    'strength']

    try:
        parts = _textprocessing.tokenized_split(uri, ';')
    except _textprocessing.TokenizedSplitSyntaxError as e:
        raise ImageSeedParseError(f'Image seed URI parsing error: {str(e).strip()}') from e

    non_legacy: bool = len(parts) > 3

    if not non_legacy:
        for i in parts:
            if re.match(r'[\w-]+\s*=', i.strip()) is not None:
                non_legacy = True
                break

    if not non_legacy:
        # No keyword arguments, basic old syntax
        return _parse_image_seed_uri_legacy(uri, align=align)

    result = ImageSeedParseResult()
    result.uri = uri

    seed_parser = _textprocessing.ConceptUriParser('Image Seed',
                                                   known_args=keyword_args,
                                                   args_lists=['control', 'mask', 'latents', 'reference'],
                                                   args_raw=['adapter'])

    try:
        parse_result = seed_parser.parse(uri)
    except _textprocessing.ConceptUriParseError as e:
        raise ImageSeedParseError(e) from e

    # noinspection HttpUrlsUsage
    def _ensure_exists(path, title):
        if not (is_downloadable_url(path) or os.path.exists(path)):
            raise ImageSeedFileNotFoundError(f'{title} file "{path}" does not exist.')

    def parse_adapters(adapter_paths):
        if adapter_paths is not None:
            result.adapter_images = _parse_ip_adapter_groups(adapter_paths)

    images = parse_result.concept.strip()
    leading = re.match(r'([\w-]+)\s*=\s*(.*)$', images)
    if leading and leading.group(1) in keyword_args:
        name, raw = leading.group(1), leading.group(2)
        if name in parse_result.args:
            raise ImageSeedParseError(
                f'Image seed "{name}" argument already defined.')
        if name in ('control', 'mask', 'latents', 'reference'):
            vals = _textprocessing.tokenized_split(
                raw, ',', remove_quotes=True, strict=True, escapes_in_quoted=True)
            if not vals or (len(vals) == 1 and not vals[0]):
                raise ImageSeedParseError(
                    f'Missing assignment value for image seed "{name}" argument.')
            parse_result.args[name] = vals if len(vals) > 1 else vals[0]
        else:
            parse_result.args[name] = raw
        images = ''

    adapters_parsed = False
    result.multi_image_mode = images.startswith('images:')

    if not images:
        result.images = None

    elif images.startswith('adapter:'):
        adapters_parsed = True
        parse_adapters(images.removeprefix('adapter:').strip())
        result.images = None

        if not result.adapter_images:
            raise ImageSeedParseError(
                'Must specify at least one file when using the "adapter: ..." '
                'image seed syntax, no files were specified.'
            )

    elif images.startswith('latents:'):
        latent_paths = [p.strip() for p in
                        _textprocessing.tokenized_split(
                            images.removeprefix('latents:').strip(),
                            ',', strict=True, remove_quotes=True, escapes_in_quoted=True)]
        if not latent_paths:
            raise ImageSeedParseError(
                'Must specify at least one file when using the "latents: ..." '
                'image seed syntax, no files were specified.'
            )

        for latent_path in latent_paths:
            if not is_tensor_file(latent_path):
                raise ImageSeedParseError(
                    f'Latent file "{latent_path}" must be a tensor file (.pt, .pth, or .safetensors).')
            _ensure_exists(latent_path, 'Latent tensor')

        result.latents = latent_paths
        result.images = None
    elif result.multi_image_mode:
        seed_images = [p.strip() for p in
                       _textprocessing.tokenized_split(
                           images.removeprefix('images:').strip(),
                           ',', strict=True, remove_quotes=True, escapes_in_quoted=True)]

        if not seed_images:
            raise ImageSeedParseError(
                'Must specify at least one file when using the "images: ..." '
                'image seed syntax, no files were specified.'
            )

        for img in seed_images:
            _ensure_exists(img, 'Image seed')
        result.images = seed_images
    else:
        images = _textprocessing.tokenized_split(
            images, ',', remove_quotes=True, escapes_in_quoted=True)
        for i in images:
            _ensure_exists(i, 'Image seed')
        result.images = images

    mask_images = parse_result.args.get('mask', None)
    if mask_images is not None:
        if isinstance(mask_images, list):
            if not result.multi_image_mode:
                raise ImageSeedParseError(
                    'Cannot use multiple mask images without '
                    'using the syntax: --image-seeds "images: image1.png, image2.png;mask=mask1.png, mask2.png"')

            if len(mask_images) != len(result.images):
                raise ImageSeedParseError(
                    f'Must specify one inpaint mask for multiple seed images, '
                    f'or a mask for each seed image.')

            for i in mask_images:
                _ensure_exists(i, 'Inpaint mask')
                _reject_tensor_pixel_path(i, 'Inpaint mask')
        else:
            _ensure_exists(mask_images, 'Inpaint mask')
            _reject_tensor_pixel_path(mask_images, 'Inpaint mask')
            if result.multi_image_mode:
                mask_images = [mask_images] * len(result.images)

        result.mask_images = mask_images if isinstance(mask_images, list) else [mask_images]

    if result.images is None and mask_images is not None and not parse_result.args.get('control'):
        raise ImageSeedParseError(
            'Cannot use "mask" without an image seed or a control= clip.')

    if (result.mask_images is not None and result.images is not None
            and len(result.mask_images) > len(result.images)):
        raise ImageSeedParseError(
            'There cannot be more "mask" images than image seed image inputs.')

    control_images = parse_result.args.get('control', None)

    if control_images is not None:
        if isinstance(control_images, list):
            for f in control_images:
                if not f.strip():
                    raise ImageSeedParseError('Missing control image definition, stray comma?')

                _ensure_exists(f, 'Control image')
                _reject_tensor_pixel_path(f, 'Control image')
            result.control_images = control_images
        else:
            _ensure_exists(control_images, 'Control image')
            _reject_tensor_pixel_path(control_images, 'Control image')
            result.control_images = [control_images]

    latents = parse_result.args.get('latents', None)

    if latents is not None:
        if isinstance(latents, list):
            for f in latents:
                if not f.strip():
                    raise ImageSeedParseError('Missing latent tensor definition, stray comma?')
                if not is_tensor_file(f):
                    raise ImageSeedParseError(
                        f'Latent file "{f}" must be a tensor file (.pt, .pth, or .safetensors).')
                _ensure_exists(f, 'Latent tensor')
            result.latents = latents
        else:
            if not is_tensor_file(latents):
                raise ImageSeedParseError(
                    f'Latent file "{latents}" must be a tensor file (.pt, .pth, or .safetensors).')
            _ensure_exists(latents, 'Latent tensor')
            result.latents = [latents]

    adapter_arg = parse_result.args.get('adapter', None)

    if adapter_arg is not None:
        if not adapters_parsed:
            adapters_parsed = True
            parse_adapters(adapter_arg)
        else:
            raise ImageSeedParseError('IP adapter images already defined, cannot be defined '
                                      'again with the "adapter" uri argument.')

    floyd_image = parse_result.args.get('floyd', None)

    if floyd_image is not None:
        if adapters_parsed:
            raise ImageSeedParseError(
                'Image seed IP adapter images not supported with floyd stage image.')

        if result.latents is not None:
            raise ImageSeedParseError(
                'Image seed latent tensors not supported with floyd stage image.')

        _ensure_exists(floyd_image, 'Floyd image')
        _reject_tensor_pixel_path(floyd_image, 'Floyd image')
        if control_images is not None:
            raise ImageSeedArgumentError(
                'The image seed "control" argument cannot be used with the "floyd" argument.')
        result.floyd_image = floyd_image

    end_image = parse_result.args.get('last-frame', None)

    if end_image is not None:
        if isinstance(end_image, (list, tuple)):
            if len(end_image) != 1:
                raise ImageSeedArgumentError(
                    'The image seed "last-frame" argument accepts one image.')
            end_image = end_image[0]
        _ensure_exists(end_image, 'Last frame')
        result.end_image = end_image

    reference_images = parse_result.args.get('reference', None)

    if reference_images is not None:
        if isinstance(reference_images, list):
            for reference_path in reference_images:
                if not reference_path.strip():
                    raise ImageSeedParseError('Missing reference image definition, stray comma?')
                _ensure_exists(reference_path, 'Reference image')
            result.reference_images = reference_images
        else:
            _ensure_exists(reference_images, 'Reference image')
            result.reference_images = [reference_images]

    audio_latents = parse_result.args.get('audio-latents', None)
    if audio_latents is not None:
        if isinstance(audio_latents, (list, tuple)):
            if len(audio_latents) != 1:
                raise ImageSeedArgumentError(
                    'The image seed "audio-latents" argument accepts one tensor file.')
            audio_latents = audio_latents[0]
        if not is_tensor_file(audio_latents):
            raise ImageSeedParseError(
                f'Audio latent file "{audio_latents}" must be a tensor file '
                f'(.pt, .pth, or .safetensors).')
        _ensure_exists(audio_latents, 'Audio latent tensor')
        result.audio_latents = audio_latents

    resize = parse_result.args.get('resize', None)

    if resize is not None:
        try:
            dimensions = _textprocessing.parse_image_size(resize)
        except ValueError as e:
            raise ImageSeedArgumentError(
                f'Error parsing image seed "resize" argument: {e}')
        for d_idx, d in enumerate(dimensions):
            if d % align != 0:
                raise ImageSeedArgumentError(
                    f'Image seed resize {["width", "height"][d_idx]} dimension {d} is not divisible by {align}.')

        result.resize_resolution = dimensions

    user_align = parse_result.args.get('align', None)

    if user_align is not None:
        try:
            user_align = int(user_align)
        except ValueError as e:
            raise ImageSeedArgumentError(
                f'Error parsing image seed "align" argument: {e}.')
        if user_align % align != 0:
            raise ImageSeedArgumentError(
                f'Image seed resize alignment {user_align} is not divisible by {align}.')

        result.resize_align = user_align

    aspect = parse_result.args.get('aspect', None)

    if aspect is not None:
        try:
            aspect = _types.parse_bool(aspect)
        except ValueError:
            raise ImageSeedArgumentError(
                'Image seed aspect keyword argument must be a boolean value '
                'indicating if aspect correct resizing is enabled. '
                'received an un-parseable / non boolean value.')

    result.aspect_correct = aspect

    frame_start = parse_result.args.get('frame-start', None)
    frame_end = parse_result.args.get('frame-end', None)

    if frame_start is not None:
        try:
            frame_start = int(frame_start)
        except ValueError:
            raise ImageSeedArgumentError(
                f'frame_start argument must be an integer.')

    if frame_end is not None:
        try:
            frame_end = int(frame_end)
        except ValueError:
            raise ImageSeedArgumentError(
                f'frame_end argument must be an integer.')

        if frame_start is not None and (frame_start > frame_end):
            raise ImageSeedArgumentError(
                f'frame_start argument must be less '
                f'than or equal to frame_end argument.')

    result.frame_start = frame_start
    result.frame_end = frame_end

    ltx_condition_index = parse_result.args.get('ltx-index', None)
    if ltx_condition_index is not None:
        try:
            ltx_condition_index = int(ltx_condition_index)
        except ValueError:
            raise ImageSeedArgumentError(
                'Image seed ltx-index must be an integer latent-frame index.')
        result.ltx_condition_index = ltx_condition_index

    def _single_media_arg(name, title):
        value = parse_result.args.get(name, None)
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ImageSeedArgumentError(
                    f'The image seed "{name}" argument accepts one file.')
            value = value[0]
        _ensure_exists(value, title)
        return value

    result.wan_pose_video = _single_media_arg('wan-pose', 'Wan pose clip')
    result.wan_face_video = _single_media_arg('wan-face', 'Wan face clip')
    result.wan_background_video = _single_media_arg('wan-background', 'Wan background clip')
    result.wan_driving_video = _single_media_arg('wan-driving', 'Wan driving clip')

    result.ltx_condition_strength = _parse_image_seed_strength(parse_result.args)

    # Validate that images and latents have equal counts when both are provided
    if result.images is not None and result.latents is not None:
        if len(result.images) != len(result.latents):
            raise ImageSeedParseError(
                f'Number of images ({len(result.images)}) must equal number of latents ({len(result.latents)}) '
                f'when both are provided. An equal batch size is required.')

    return result


def get_web_cache_directory() -> str:
    """
    Get the web cache directory. This is the ``web`` directory inside the default dgenerate cache
    directory, or inside the value of the environmental variable ``DGENERATE_CACHE``.

    :return: string (directory path)
    """

    return _webcache.get_web_cache_directory()


class UnknownMimetypeError(Exception):
    """
    Raised when an unsupported mimetype is encountered
    """
    pass


def create_web_cache_file(url,
                          mime_acceptable_desc: str | None = None,
                          mimetype_is_supported: typing.Callable[[str], bool] | None = mimetype_is_supported,
                          local_files_only: bool = False) \
        -> tuple[str, str]:
    """
    Download a file from a url and add it to dgenerate's temporary web cache that is
    available to all concurrent dgenerate processes.

    If the file exists in the cache already, return information for the existing file.

    :param url: The url

    :param mime_acceptable_desc: a string describing what mimetype values are acceptable which is used
        when :py:exc:`.UnknownMimetypeError` is raised. If ``None`` is provided, this string will be
        generated using :py:func:`.get_supported_mimetypes`

    :param mimetype_is_supported: a function that tests if a mimetype string is supported, if you
        supply the value ``None`` all mimetypes are considered supported.
        
    :param local_files_only: if ``True`` no downloads will be 
        allowed, only cached files and direct paths to files on disk.

    :raise UnknownMimetypeError: if a mimetype is considered not supported

    :raise requests.RequestException: Can raise any exception
        raised by ``requests.get`` for request related errors.

    :raise dgenerate.webcache.WebFileCacheOfflineModeException: if downloads are not
        allowed and the file is not in the cache.

    :return: tuple(mimetype_str, filepath)
    """

    if mime_acceptable_desc is None:
        mime_acceptable_desc = _textprocessing.oxford_comma(get_supported_mimetypes(), conjunction='or')

    return _webcache.create_web_cache_file(
        url=url,
        mime_acceptable_desc=mime_acceptable_desc,
        mimetype_is_supported=mimetype_is_supported,
        unknown_mimetype_exception=UnknownMimetypeError,
        local_files_only=local_files_only
    )


def request_mimetype(url, local_files_only: bool = False) -> str:
    """
    Request the mimetype of a file at a URL, if the file exists in the cache, a known mimetype
    is returned without connecting to the internet. Otherwise, connect to the internet
    to retrieve the mimetype, this action does not update the cache.

    A generic type such as ``application/octet-stream`` is replaced with a
    type guessed from the URL when that type is supported.

    :param url: The url
    :param local_files_only: If ``True``, do not make a request, only check the cache.

    :raise dgenerate.webcache.WebFileCacheOfflineModeException:
        If the web cache is in offline mode and the file data is not found in the cache.

    :return: mimetype string
    """

    return normalize_downloaded_mimetype(
        url, _webcache.request_mimetype(url, local_files_only=local_files_only))


_MIME_TYPES_GUESS_EXTRA = {
    '.webp': 'image/webp',
    '.apng': 'image/apng',
    '.tga': 'image/tga',
    '.jp2': 'image/jp2',
    '.j2k': 'image/j2k',
    '.jpx': 'image/jpx',
    '.psd': 'image/psd'
}


def guess_mimetype(filename) -> str | None:
    """
    Guess the mimetype of a filename.

    The filename does not need to exist on disk.

    :param filename: the file name
    :return: mimetype string or ``None``
    """
    mime_type = mimetypes.guess_type(filename)[0]

    if mime_type is None:
        # Check for accepted formats that the mimetypes
        # stdlib does not know about by default

        _, ext = url_aware_splitext(filename)
        if ext:
            mime_type = _MIME_TYPES_GUESS_EXTRA.get(ext.lower())

    return mime_type


_GENERIC_DOWNLOADED_MIMETYPES = frozenset({
    'application/octet-stream',
    'binary/octet-stream',
    'application/binary',
    'application/x-binary',
    'application/unknown',
    'unknown',
})

# A generic Content-Type must not hide a video container.
_GENERIC_DOWNLOAD_VIDEO_EXTENSIONS = frozenset({
    '.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv', '.webm', '.m4v',
    '.ts', '.mpg', '.mpeg', '.3gp', '.ogv', '.rm', '.asf', '.f4v',
    '.h264', '.hevc', '.mjpeg', '.vp8', '.vp9', '.vob', '.divx', '.xvid',
    '.dv', '.amv', '.mxf', '.m2ts', '.mpv',
})


def _mimetype_essence(mimetype: str | None) -> str | None:
    if not mimetype:
        return None
    essence = mimetype.split(';', 1)[0].strip().lower()
    return essence or None


def _mimetype_for_generic_download(name: str) -> str | None:
    """
    Guess a supported mimetype from a URL or filename.

    :param name: URL or filename
    :return: mimetype, or ``None`` when the name does not imply a supported type
    """
    if not name:
        return None

    _, ext = url_aware_splitext(name)
    ext = ext.lower()
    guessed = _mimetype_essence(guess_mimetype(name))

    if ext in _GENERIC_DOWNLOAD_VIDEO_EXTENSIONS:
        if guessed and guessed.startswith('video'):
            return guessed
        return 'video/' + ext.lstrip('.')

    if (guessed
            and guessed not in _GENERIC_DOWNLOADED_MIMETYPES
            and mimetype_is_supported(guessed)):
        return guessed
    return None


def normalize_downloaded_mimetype(uri: str,
                                  mimetype: str,
                                  cached_path: str | None = None) -> str:
    """
    Classify a download when the server type is generic.

    ``application/octet-stream`` is accepted for a few scientific still-image
    formats, and hosts such as GitHub raw use that same type for every binary
    file. A video URL would otherwise be opened with Pillow. Parameter
    suffixes such as ``charset`` are removed. When the type is generic, a
    supported type guessed from the URL or cached filename is used instead.

    :param uri: source URL or path
    :param mimetype: Content-Type or cached mimetype
    :param cached_path: local cache path, used when the URL has no extension
    :return: mimetype string
    """
    essence = _mimetype_essence(mimetype)
    if essence is None:
        return mimetype
    if essence not in _GENERIC_DOWNLOADED_MIMETYPES:
        return essence

    for name in (uri, cached_path):
        if not name:
            continue
        classified = _mimetype_for_generic_download(name)
        if classified is not None:
            return classified
    return essence


MediaPathOpenerFunc = typing.Callable[[str], tuple[str, typing.BinaryIO]]


# noinspection HttpUrlsUsage
def fetch_media_data_stream(uri: str, local_files_only: bool = False) -> tuple[str, typing.BinaryIO]:
    """
    Get an open stream to a local file, or file at an HTTP or HTTPS URL, with caching for web files.

    Caching for downloaded files is multiprocess safe, multiple processes using this
    module can share the cache simultaneously, the last process alive clears the cache when it exits.

    A generic downloaded type such as ``application/octet-stream`` is replaced
    with a type guessed from the URL or cached filename when that type is supported.

    :param uri: Local file path or URL
    :param local_files_only: If ``True`` no downloads will be allowed, 
        only cached files and direct paths to files on disk.

    :raise UnknownMimetypeError: If a remote file serves an unsupported mimetype value,
        or a local file has an unsupported mimetype

    :return: (mime-type string, BinaryIO)
    """

    if is_downloadable_url(uri):
        mime_type, filename = create_web_cache_file(
            uri, local_files_only=local_files_only
        )
        return normalize_downloaded_mimetype(uri, mime_type, filename), open(filename, mode='rb')
    else:
        # Check if it's a tensor file first
        if is_tensor_file(uri):
            # For tensor files, we'll use a generic binary mimetype
            mime_type = 'application/octet-stream'
        else:
            mime_acceptable_desc = _textprocessing.oxford_comma(
                get_supported_mimetypes(), conjunction='or'
            )

            mime_type = guess_mimetype(uri)

            if mime_type is None:
                raise UnknownMimetypeError(
                    f'Mimetype could not be determined for file "{uri}". '
                    f'Expected: {mime_acceptable_desc}')

            if not mimetype_is_supported(mime_type):
                raise UnknownMimetypeError(
                    f'Unknown mimetype "{mime_type}" for file "{uri}". Expected: {mime_acceptable_desc}')

    return mime_type, open(uri, 'rb')


class MediaIdentificationError(Exception):
    """
    Raised when a media file is being loaded and it fails to load
    due to containing invalid or unexpected data.
    """
    pass


def create_image(
        path_or_file: typing.BinaryIO | str,
        file_source: str,
        resize_resolution: _types.OptionalSize = None,
        aspect_correct: bool = True,
        align: int | None = None) -> PIL.Image.Image:
    """
    Create an RGB format PIL image from a file path or binary file stream.
    The image is oriented according to any EXIF directives. Image is aligned
    to ``align`` in every case, specifying ``None`` or ``1`` for ``align``
    disables alignment.
    
    :raise MediaIdentificationError: If the image data is an unknown format or corrupt.

    :param path_or_file: file path or binary IO object
    :param file_source: :py:attr:`PIL.Image.Image.filename` is set to this value
    :param resize_resolution: Optional resize resolution
    :param aspect_correct: preserve aspect ratio when resize_resolution is specified?
    :param align: Align the image by this amount of pixels, ``None`` or ``1`` indicates no alignment.
    :return: :py:class:`PIL.Image.Image`
    """

    if isinstance(path_or_file, str):
        file = path_or_file
    else:
        file = path_or_file

    try:

        if resize_resolution is None:
            with PIL.Image.open(file) as img, _image.to_rgb(img) as rgb_img:
                e_img = _exif_orient(rgb_img)
                e_img.filename = file_source
                if not _image.is_aligned(e_img.size, align=align):
                    with e_img:
                        resized = _image.resize_image(
                            e_img,
                            size=None,
                            aspect_correct=True,
                            align=align
                        )
                        return resized
                else:
                    return e_img
        else:
            with PIL.Image.open(file) as img, _image.to_rgb(img) as rgb_img, _exif_orient(rgb_img) as o_img:
                o_img.filename = file_source
                resized = _image.resize_image(img=o_img,
                                              size=resize_resolution,
                                              aspect_correct=aspect_correct,
                                              align=align)
                return resized
    except PIL.UnidentifiedImageError:
        raise MediaIdentificationError(
            f'Error loading image file, unknown format or invalid data: "{file_source}"')


def create_animation_reader(mimetype: str,
                            file_source: str,
                            file: typing.BinaryIO,
                            resize_resolution: _types.OptionalSize = None,
                            aspect_correct: bool = True,
                            align: int | None = None,
                            image_processor: _imageprocessors.ImageProcessor | None = None,
                            ) -> AnimationReader:
    """
    Create an animation reader object from mimetype specification and binary file stream.

    Images will return a :py:class:`.MockImageAnimationReader` with a *total_frames* value of 1,
    which can then be adjusted by you.

    :py:class:`.VideoReader` or :py:class:`.AnimatedImageReader` will be returned for Video
    files and Animated Images respectively.

    :raises UnknownMimetypeError: on unknown ``mimetype`` value
    :raises MediaIdentificationError: If the file data is an unknown format or corrupt.

    :param mimetype: one of :py:func:`.get_supported_mimetypes`

    :param file: the binary file stream

    :param file_source: the source filename for videos/animated images, should be the filename.
        this is for informational purpose and should be provided in every case even if it is a
        symbolic value only. It should possess a file extension. :py:class:`PIL.Image.Image`
        objects produced by the reader will have this value set to their *filename* attribute.

    :param resize_resolution: Progressively resize each frame to this
        resolution while reading. The provided resolution will be aligned
        by ``align`` pixels.

    :param align: Align by this amount of pixels, if the input file is not aligned
        to this amount of pixels, it will be aligned by resizing. Passing ``None``
        or ``1`` disables alignment.

    :param aspect_correct: Should resize operations be aspect correct?

    :param image_processor: optionally process every frame with this image processor

    :return: :py:class:`.AnimationReader`
    """

    if mimetype_is_animated_image(mimetype) or (
            mimetype_is_png(mimetype) and _stream_is_animated_png(file)):
        return AnimatedImageReader(file=file,
                                   file_source=file_source,
                                   resize_resolution=resize_resolution,
                                   aspect_correct=aspect_correct,
                                   align=align,
                                   image_processor=image_processor)
    elif mimetype_is_video(mimetype):
        return VideoReader(file=file,
                           file_source=file_source,
                           resize_resolution=resize_resolution,
                           aspect_correct=aspect_correct,
                           align=align,
                           image_processor=image_processor)
    elif mimetype_is_static_image(mimetype):
        with create_image(path_or_file=file,
                          file_source=file_source,
                          align=None) as img:
            return MockImageAnimationReader(img=img,
                                            resize_resolution=resize_resolution,
                                            aspect_correct=aspect_correct,
                                            image_processor=image_processor,
                                            align=align)
    else:
        supported = _textprocessing.oxford_comma(get_supported_mimetypes(), conjunction='or')
        raise UnknownMimetypeError(
            f'Unknown mimetype "{mimetype}" for file "{file_source}". Expected: {supported}')


class MediaReaderSpec:
    """
    Used by :py:class:`.MultiMediaReader` to define resource paths.
    """

    path: str
    """
    File path (or HTTP/HTTPS URL with default ``path_opener``)
    """

    image_processor: _imageprocessors.ImageProcessor | None = None
    """
    Optional image processor associated with the file.
    
    Note: Image processors are ignored for tensor files.
    """

    aspect_correct: bool = True
    """
    Aspect correct resize enabled?
    
    Note: Resize operations are ignored for tensor files.
    """

    align: int | None = None
    """
    Images which are read are aligned to this amount of pixels, ``None`` or ``1`` will disable alignment.
    
    Note: Alignment is ignored for tensor files.
    """

    resize_resolution: _types.OptionalSize = None
    """
    Optional resize resolution.
    
    Note: Resize operations are ignored for tensor files.
    """

    def __init__(self, path: str,
                 image_processor: _imageprocessors.ImageProcessor | None = None,
                 resize_resolution: _types.OptionalSize = None,
                 aspect_correct: bool = True,
                 align: int | None = None):
        """
        :param path: File path or URL
        :param resize_resolution: Resize resolution (ignored for tensor files)
        :param aspect_correct: Aspect correct resize enabled? (ignored for tensor files)
        :param align: Images which are read are aligned to this amount of pixels,
            ``None`` or ``1`` will disable alignment. (ignored for tensor files)
        :param image_processor: Optional image processor associated with the file (ignored for tensor files)

        :raise ValueError: On ``align < 1``
        """

        if align is not None and align < 1:
            raise ValueError('align argument may not be less than 1.')

        self.aspect_correct = aspect_correct
        self.resize_resolution = resize_resolution
        self.path = path
        self.image_processor = image_processor
        self.align = align


class FrameStartOutOfBounds(ValueError):
    """
    Raised by :py:class:`.MultiMediaReader` when the provided ``frame_start``
    frame slicing value is calculated to be out of bounds.

    Also raised by :py:func:`.load_rgb_frames` when the requested slice is empty.
    """
    pass


def _as_rgb_frame(image: PIL.Image.Image) -> PIL.Image.Image:
    if image.mode == 'RGB':
        return image
    converted = image.convert('RGB')
    if converted is not image:
        image.close()
    return converted


def load_rgb_frames(path: str,
                    local_files_only: bool = False,
                    resize_resolution: _types.OptionalSize = None,
                    aspect_correct: bool = True,
                    align: int = 1,
                    frame_start: int = 0,
                    frame_end: _types.OptionalInteger = None,
                    max_frames: _types.OptionalInteger = None) -> tuple[list[PIL.Image.Image], float | None]:
    """
    Open a local path or URL as a list of RGB frames.

    A still image gives one frame. Videos and animated images are sliced by
    ``frame_start`` and ``frame_end`` (inclusive), then cut to ``max_frames``.

    :param path: file path or URL
    :param local_files_only: refuse to download
    :param resize_resolution: optional resize
    :param aspect_correct: preserve aspect ratio when resizing
    :param align: pixel alignment, ``1`` disables it
    :param frame_start: first frame index to keep
    :param frame_end: last frame index to keep, ``None`` for the end of the file
    :param max_frames: stop after this many frames, ``None`` for no limit
    :raise FrameStartOutOfBounds: if the slice selects no frames
    :raise UnknownMimetypeError: if the file is not an image, animated image, or video
    :return: ``(frames, fps)``. ``fps`` is ``None`` for a still image.
    """
    mime_type, stream = fetch_media_data_stream(
        path, local_files_only=local_files_only)
    try:
        if mimetype_is_static_image(mime_type) and not (
                mimetype_is_png(mime_type) and _stream_is_animated_png(stream)):
            return [create_image(
                stream,
                file_source=path,
                resize_resolution=resize_resolution,
                aspect_correct=aspect_correct,
                align=align)], None

        if mimetype_is_png(mime_type):
            mime_type = 'image/apng'

        if not (mimetype_is_video(mime_type) or mimetype_is_animated_image(mime_type)):
            raise UnknownMimetypeError(
                f'Expected an image, animated image, or video for "{path}", '
                f'got mimetype "{mime_type}".')

        frames = []
        try:
            with create_animation_reader(
                    mime_type,
                    file_source=path,
                    file=stream,
                    resize_resolution=resize_resolution,
                    aspect_correct=aspect_correct,
                    align=align) as reader:
                fps = float(reader.fps)
                for index, frame in enumerate(reader):
                    if frame_end is not None and index > frame_end:
                        frame.close()
                        break
                    if index < frame_start:
                        frame.close()
                        continue
                    frames.append(_as_rgb_frame(frame))
                    if max_frames is not None and len(frames) >= max_frames:
                        break
        except Exception:
            for frame in frames:
                frame.close()
            raise

        if not frames:
            raise FrameStartOutOfBounds(
                f'No frames were read from "{path}" between frame {frame_start} '
                f'and frame {"end" if frame_end is None else frame_end}.')
        return frames, fps
    finally:
        stream.close()


def _audio_frame_samples(frame) -> numpy.ndarray:
    """Planar float32 samples shaped ``(channels, samples)``."""
    data = numpy.asarray(frame.to_ndarray())
    channels = frame.layout.nb_channels
    if frame.format.is_planar:
        if data.ndim == 1:
            data = data.reshape(1, -1)
    else:
        data = data.reshape(-1, channels).T
    if data.dtype.kind != 'f':
        if data.dtype == numpy.uint8:
            data = (data.astype(numpy.float32) - 128.0) / 128.0
        else:
            limits = numpy.iinfo(data.dtype)
            data = data.astype(numpy.float32) / max(abs(int(limits.min)), int(limits.max))
    else:
        data = data.astype(numpy.float32, copy=False)
    return numpy.ascontiguousarray(data)


class SourceAudioReader:
    """
    Decode a source soundtrack from disk as it is needed.

    ``frame_start`` and ``frame_count`` are in video frames at ``fps``. Samples
    before the slice are discarded while decoding. :py:meth:`read` returns at
    most the requested count, so the whole track is not kept.
    """

    def __init__(self,
                 path: str,
                 fps: float,
                 frame_start: int = 0,
                 frame_count: int | None = None):
        self.sample_rate = None
        self.channels = 0
        self.consumed = 0
        self._container = None
        self._iterator = None
        self._pending = None
        self._skip_left = 0
        self._limit = None
        self._closed = False
        if not path or not os.path.isfile(path) or not fps:
            return
        try:
            container = av.open(path)
        except av.error.FFmpegError:
            return
        streams = [stream for stream in container.streams if stream.type == 'audio']
        if not streams:
            container.close()
            return
        stream = streams[0]
        rate = int(stream.codec_context.sample_rate or stream.rate or 0)
        if rate <= 0:
            container.close()
            return
        self._container = container
        self._iterator = container.decode(stream)
        self.sample_rate = rate
        self._skip_left = max(0, int(round(int(frame_start or 0) / float(fps) * rate)))
        if frame_count is not None:
            self._limit = max(0, int(round(int(frame_count) / float(fps) * rate)))
            if self._limit <= 0:
                self.close()
                self.sample_rate = None

    def read(self, count: int) -> numpy.ndarray:
        """
        Return the next samples, at most ``count``.

        The array is shaped ``(channels, samples)``. An empty array means the
        slice is finished.
        """
        channels = self.channels or 1
        if self._closed or self.sample_rate is None or count <= 0:
            return numpy.zeros((channels, 0), dtype=numpy.float32)
        if self._limit is not None:
            count = min(count, self._limit - self.consumed)
        if count <= 0:
            return numpy.zeros((channels, 0), dtype=numpy.float32)
        parts = []
        got = 0
        try:
            while got < count:
                block = self._next_block()
                if block is None:
                    break
                take = min(count - got, block.shape[1])
                parts.append(block[:, :take])
                if take < block.shape[1]:
                    self._pending = block[:, take:]
                got += take
        except av.error.FFmpegError:
            self.close()
        self.consumed += got
        if not parts:
            return numpy.zeros((self.channels or 1, 0), dtype=numpy.float32)
        if len(parts) == 1:
            return parts[0]
        return numpy.concatenate(parts, axis=1)

    def _next_block(self) -> numpy.ndarray | None:
        while True:
            if self._pending is not None and self._pending.shape[1]:
                block = self._pending
                self._pending = None
                return block
            try:
                frame = next(self._iterator)
            except StopIteration:
                return None
            data = _audio_frame_samples(frame)
            if data.size == 0:
                continue
            if self.channels == 0:
                self.channels = 1 if data.shape[0] == 1 else min(2, data.shape[0])
            data = data[:self.channels]
            if self._skip_left:
                if data.shape[1] <= self._skip_left:
                    self._skip_left -= data.shape[1]
                    continue
                data = data[:, self._skip_left:]
                self._skip_left = 0
            return numpy.ascontiguousarray(data, dtype=numpy.float32)

    def close(self):
        """Close the source file."""
        if self._container is not None:
            self._container.close()
            self._container = None
        self._iterator = None
        self._pending = None
        self._closed = True
        if self.sample_rate is None:
            self.consumed = 0


class MultiMediaReader:
    """
    Zips together multiple automatically created :py:class:`.AnimationReader` implementations and
    allows enumeration over their reads, which are collected into a list of a defined order.

    Images and latents tensors when zipped together with animated files will be repeated over
    the total amount of frames.

    The animation with the lowest amount of frames determines the total amount of
    frames that can be read when animations are involved.

    If all paths point to images, then :py:attr:`.MultiMediaReader.total_frames` will be 1.

    There is no guarantee that images read from the individual readers are the same size
    and you must handle that condition.
    """

    _readers: list[AnimationReader]
    _file_streams: list[typing.BinaryIO]
    _total_frames: int = 0
    _frame_start: int = 0
    _frame_end: _types.OptionalInteger = None
    _frame_index: int = -1

    def width(self, idx) -> int:
        """
        Width dimension, (X dimension) of a specific reader index.

        :return: width
        """
        return self._readers[idx].width

    def size(self, idx) -> _types.Size:
        """
        returns (width, height) as a tuple of a specific reader index.

        :return: (width, height)
        """
        return self._readers[idx].width, self._readers[idx].height

    def height(self, idx) -> int:
        """
        Height dimension, (Y dimension) of a specific reader index.

        :return: height
        """
        return self._readers[idx].height

    @property
    def frame_index(self) -> int:
        """
        Current frame index while reading.
        """
        return self._frame_index - self._frame_start

    @property
    def frame_end(self) -> int:
        """
        Frame slice end value (inclusive)
        """
        return self._frame_end

    @property
    def frame_start(self) -> int:
        """
        Frame slice start value (inclusive)
        """
        return self._frame_start

    @property
    def total_frames(self) -> int:
        """
        Total number of frames readable from this reader.
        """
        return self._total_frames

    @property
    def fps(self) -> _types.OptionalFloat:
        """
        Frames per second, this will be None if there is only a single frame
        """
        return self._fps

    @property
    def frame_duration(self) -> _types.OptionalFloat:
        """
        Duration of a frame in milliseconds, this will be None if there is only a single frame
        """
        return self._frame_duration

    def __init__(self,
                 specs: list[MediaReaderSpec],
                 frame_start: int = 0,
                 frame_end: _types.OptionalInteger = None,
                 path_opener: MediaPathOpenerFunc = fetch_media_data_stream):
        """
        :raise ValueError: if ``frame_start > frame_end``
        :raise FrameStartOutOfBounds: if ``frame_start > total_frames - 1``

        :param specs: list of :py:class:`.MediaReaderSpec`
        :param frame_start: inclusive frame slice start frame
        :param frame_end: inclusive frame slice end frame
        :param path_opener: opens a binary file stream from paths
            mentioned by :py:class:`.MediaReaderSpec`
        """

        if frame_end is not None:
            if frame_start > frame_end:
                raise ValueError('frame_start must be less than or equal to frame_end')

        self._readers = []
        self._file_streams = []

        self._frame_start = frame_start
        self._frame_end = frame_end
        self._frame_duration = None
        self._fps = None

        try:
            for spec in specs:
                if is_tensor_file(spec.path):
                    # Handle tensor files directly
                    mimetype, file_stream = path_opener(spec.path)
                    tensor = load_tensor_file(file_stream, spec.path)
                    file_stream.close()  # Close immediately after loading tensor

                    # debug ignored operations on tensor files
                    ignored_operations = []

                    if spec.resize_resolution is not None:
                        ignored_operations.append(f"resize ({spec.resize_resolution[0]}x{spec.resize_resolution[1]})")

                    if not spec.aspect_correct:  # Check if non-default value was set
                        ignored_operations.append(f"aspect ({spec.aspect_correct})")

                    if spec.align is not None and spec.align != 1:  # Check if non-default value was set
                        ignored_operations.append(f"align ({spec.align})")

                    if spec.image_processor is not None:
                        ignored_operations.append(f"image processor ({str(spec.image_processor)})")

                    if ignored_operations:
                        operations_str = ", ".join(ignored_operations)
                        _messages.debug_log(
                            f'Tensor file "{url_aware_basename(spec.path)}" is latents input - '
                            f'mediainput module ignoring {operations_str} (tensor files are loaded as-is)'
                        )

                    # Create a mock reader that yields the tensor
                    self._readers.append(
                        MockTensorReader(tensor=tensor, file_source=spec.path)
                    )
                else:
                    # Handle regular media files
                    mimetype, file_stream = path_opener(spec.path)

                    self._readers.append(
                        create_animation_reader(
                            mimetype=mimetype,
                            file_source=spec.path,
                            file=file_stream,
                            resize_resolution=spec.resize_resolution,
                            aspect_correct=spec.aspect_correct,
                            align=spec.align,
                            image_processor=spec.image_processor)
                    )
                    self._file_streams.append(file_stream)

            still_types = (MockImageAnimationReader, MockTensorReader)
            animations = [r for r in self._readers if not isinstance(r, still_types)]

            # A still on its own is one frame
            available_frames = min(r.total_frames for r in animations) if animations else 1

            if frame_start > available_frames - 1:
                raise FrameStartOutOfBounds(
                    f'Frame slice start value {frame_start} is out of bounds, '
                    f'total frame count is {available_frames}. Value must be less '
                    f'than {available_frames}.')

            if animations:
                self._total_frames = frame_slice_count(available_frames, frame_start, frame_end)

                self._fps = animations[0].fps
                self._frame_duration = animations[0].frame_duration

                for r in self._readers:
                    if isinstance(r, still_types):
                        # Frames before the slice are read and discarded
                        # from every reader, including this one
                        r.total_frames = frame_start + self.total_frames
            else:
                self._total_frames = 1
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __next__(self):
        if self._frame_index == -1:
            # First call, skip up to frame start
            for idx in range(0, self._frame_start):
                for r in self._readers:
                    if isinstance(r, _imageprocessors.ImageProcessorMixin) \
                            and not isinstance(r, MockImageAnimationReader):
                        old_val = r.image_processor_enabled
                        r.image_processor_enabled = False
                        try:
                            r.__next__().close()
                        finally:
                            r.image_processor_enabled = old_val
                    elif isinstance(r, MockTensorReader):
                        r.__next__()
                    else:
                        r.__next__().close()

                if self._frame_index == self._frame_end:
                    # This should only be able to happen if frame_start > frame_end
                    # which is checked for in the constructor
                    raise AssertionError(
                        'impossible iteration termination condition '
                        'in MultiMediaReader reader')

                self._frame_index += 1

        if self._frame_index == self._frame_end:
            raise StopIteration

        read = [r.__next__() for r in self._readers]

        self._frame_index += 1

        return read

    def __iter__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for r in self._readers:
            r.__exit__(exc_type, exc_val, exc_tb)
        for file_stream in self._file_streams:
            file_stream.close()


class MediaReader(AnimationReader):
    """
    Thin wrapper around :py:class:`.MultiMediaReader` which simply reads
    from a single file instead of multiple files simultaneously.

    The interface provided by this object is that of :py:class:`.AnimationReader`

    This object can read any media supported by dgenerate for input and
    supports frame slicing animated media formats and image processors.

    Static images are treated as an animation with a single frame.

    With the default path opener, URLs will be downloaded,
    dgenerate's temporary web cache will be utilized.
    """

    @property
    def frame_index(self) -> int:
        """
        Current frame index while reading.
        """
        return self._reader.frame_index

    @property
    def frame_end(self) -> int:
        """
        Frame slice end value (inclusive)
        """
        return self._reader.frame_end

    @property
    def frame_start(self) -> int:
        """
        Frame slice start value (inclusive)
        """
        return self._reader.frame_start

    def __init__(self,
                 path: str,
                 image_processor: _imageprocessors.ImageProcessor | None = None,
                 resize_resolution: _types.OptionalSize = None,
                 aspect_correct: bool = True,
                 align: int | None = None,
                 frame_start: int = 0,
                 frame_end: _types.OptionalInteger = None,
                 path_opener: MediaPathOpenerFunc = fetch_media_data_stream):
        """

        :raise ValueError: if ``frame_start > frame_end``
        :raise FrameStartOutOfBounds: if ``frame_start > total_frames - 1``

        :param path: File path or URL
        :param resize_resolution: Resize resolution
        :param aspect_correct: Aspect correct resize enabled?
        :param align: Images which are read are aligned to this amount of pixels, ``None`` or ``1`` will disable alignment.
        :param image_processor: Optional image processor associated with the file
        :param frame_start: inclusive frame slice start frame
        :param frame_end: inclusive frame slice end frame
        :param path_opener: opens a binary file stream from paths.

        """

        self._reader = MultiMediaReader(
            [MediaReaderSpec(
                path=path,
                image_processor=image_processor,
                resize_resolution=resize_resolution,
                aspect_correct=aspect_correct,
                align=align)],
            frame_start=frame_start,
            frame_end=frame_end,
            path_opener=path_opener)

        super().__init__(
            width=self._reader.width(0),
            height=self._reader.height(0),
            fps=self._reader.fps,
            frame_duration=self._reader.frame_duration,
            total_frames=self._reader.total_frames)

    def __next__(self) -> PIL.Image.Image:
        return self._reader.__next__()[0]

    def __iter__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._reader.__exit__(exc_type, exc_val, exc_tb)


class ImageSeed:
    """
    An ImageSeed with attached image data
    """

    uri: str
    """
    The original URI string that this image seed originates from.
    """

    frame_index: _types.OptionalInteger = None
    """
    Frame index in the case that :py:attr:`.ImageSeed.is_animation_frame` is True
    """

    total_frames: _types.OptionalInteger = None
    """
    Total frame count in the case that :py:attr:`.ImageSeed.is_animation_frame` is True
    """

    fps: _types.OptionalFloat = None
    """
    Frames per second in the case that :py:attr:`.ImageSeed.is_animation_frame` is True
    """

    frame_duration: _types.OptionalFloat = None
    """
    Duration of a frame in milliseconds in the case that :py:attr:`.ImageSeed.is_animation_frame` is True
    """

    images: _types.Images | None
    """
    Optional images used for img2img mode, or inpainting mode in combination with :py:attr:`.ImageSeed.mask_images`.
    
    May be ``None`` when using IP Adapter only images, IE: the ``adapter: ...`` uri syntax.
    
    May also be ``None`` when using latents only input, IE: the ``latents: ...`` uri syntax.
    """

    mask_images: _types.Images | None
    """
    Optional inpaint mask images, may be ``None``.
    """

    control_images: _types.Images | None
    """
    Control guidance images, or None.
    """

    adapter_images: collections.abc.Sequence[_types.Images] | None
    """
    IP Adapter images, or None.
    """

    latents: _types.Tensors | None
    """
    Raw latent tensors loaded from .pt, .pth, or .safetensors files, or None.
    
    These tensors are loaded as-is without any image processing, resizing, or alignment operations.
    """

    floyd_image: PIL.Image.Image | None
    """
    An optional image from a Deep Floyd IF stage, used for disambiguation in the case 
    of using Deep Floyd for img2img and inpainting, where the un-varied input image
    is needed as a parameter for both stages. This image is used to define the image 
    that was generated by Deep Floyd in a previous stage and to be used in the next stage, 
    where :py:attr:`ImageSeed.images` defines the img2img image that you want a variation of.
    
    This image will never be assigned a value when :py:attr:`ImageSeed.control_images` has a
    value, as that is considered incorrect ``--image-seeds`` usage.
    """

    is_animation_frame: bool
    """
    Is this part of an animation?
    """

    def __init__(self,
                 images: PIL.Image.Image | None = None,
                 mask_images: PIL.Image.Image | None = None,
                 control_images: _types.Images | None = None,
                 floyd_image: PIL.Image.Image | None = None,
                 adapter_images: list[_types.Images] | None = None,
                 latents: _types.Tensors | None = None,
                 reference_images: _types.Images | None = None):
        self.images = images
        self.mask_images = mask_images
        self.reference_images = reference_images

        if control_images is not None and floyd_image is not None:
            raise ValueError(
                'control_images and floyd_image arguments are incompatible '
                'and cannot both be specified')

        if adapter_images is not None and floyd_image is not None:
            raise ValueError(
                'adapter_images and floyd_image arguments are incompatible '
                'and cannot both be specified')

        if latents is not None and floyd_image is not None:
            raise ValueError(
                'latents and floyd_image arguments are incompatible '
                'and cannot both be specified')

        self.control_images = control_images
        self.floyd_image = floyd_image
        self.adapter_images = adapter_images
        self.latents = latents

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        if self.images is not None:
            for i in self.images:
                if hasattr(i, 'close'):
                    i.close()

        if self.mask_images is not None:
            for i in self.mask_images:
                i.close()

        if self.control_images:
            for i in self.control_images:
                i.close()

        if self.adapter_images:
            for group in self.adapter_images:
                for image in group:
                    image.close()

        # Tensors don't need explicit cleanup, but we clear the reference
        if self.latents:
            self.latents = None


def _check_image_dimensions_match(images):
    """
    Check that all images have matching dimensions.
    
    Note: This function only checks PIL Images against other PIL Images.
    Tensor dimension validation is handled by the pipeline wrapper using VAE scale factors.
    """

    def get_dimensions(item):
        return item.size

    def get_filename(item):
        return _image.get_filename(item)

    # Only check PIL images - tensors are validated by the pipeline wrapper
    pil_images = [item for item in images if not _torchutil.is_tensor(item)]

    # Check dimensions within PIL images only
    for ix in pil_images:
        ix_dims = get_dimensions(ix)
        ix_filename = get_filename(ix)

        for iy in pil_images:
            iy_dims = get_dimensions(iy)
            iy_filename = get_filename(iy)

            if ix_dims != iy_dims:
                raise ImageSeedSizeMismatchError(
                    f'Dimension of "{ix_filename}" ({_textprocessing.format_size(ix_dims)}) does '
                    f'not match "{iy_filename}" ({_textprocessing.format_size(iy_dims)})')


def _flatten(xs):
    for x in xs:
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, (str, bytes)) and not _torchutil.is_tensor(x):
            yield from _flatten(x)
        else:
            yield x


ImageProcessorSpec = _imageprocessors.ImageProcessor | \
                     collections.abc.Sequence[_imageprocessors.ImageProcessor] | None


def _validate_image_processor_count(processors, images, error_title):
    num_processors = len(processors)
    num_images = len(images)
    if num_processors > num_images:
        raise ImageSeedError(f'Too many {error_title} image processors specified, '
                             f'there are {num_processors} processors and '
                             f'{num_images} {error_title} image sources.')


def _reshape_ip_adapter_image_seed(adapter_images, reader_output):
    reshaped_list = []
    start_index = 0
    for sublist in adapter_images:
        sublist_length = len(sublist)
        reshaped_sublist = reader_output[start_index:start_index + sublist_length]
        reshaped_list.append(reshaped_sublist)
        start_index += sublist_length

    return reshaped_list


def iterate_image_seed(uri: str | ImageSeedParseResult,
                       frame_start: int = 0,
                       frame_end: _types.OptionalInteger = None,
                       resize_resolution: _types.OptionalSize = None,
                       aspect_correct: bool = True,
                       align: int | None = None,
                       seed_image_processor: ImageProcessorSpec = None,
                       mask_image_processor: ImageProcessorSpec = None,
                       control_image_processor: ImageProcessorSpec = None,
                       reference_image_processor: ImageProcessorSpec = None,
                       adapter_image_processor: ImageProcessorSpec = None,
                       check_dimensions_match: bool = True,
                       path_opener: MediaPathOpenerFunc = fetch_media_data_stream) -> \
        collections.abc.Iterator[ImageSeed]:
    """
    Parse and load images/videos/tensors in an ``--image-seeds`` uri and return an iterator that
    produces :py:class:`.ImageSeed` objects while progressively reading those files.

    This method is used to iterate over an ``--image-seeds`` uri in the case that the image source
    mentioned is to be used for img2img / inpaint operations, and handles this syntax:

        * ``--image-seeds "img2img.png"``
        * ``--image-seeds "img2img.png;mask.png"``
        * ``--image-seeds "img2img.png;mask.png;512x512"``
        * ``--image-seeds "images: img2img-1.png, img2img-2.png"``
        * ``--image-seeds "images: img2img-1.png, img2img-2.png; mask1.png, mask2.png"``
        * ``--image-seeds "images: img2img-1.png, img2img-2.png; mask1.png, mask2.png;512"``

    Additionally, controlnet guidance resources are handled with keyword arguments:

        * ``--image-seeds "img2img.png;control=control1.png, control2.png"``
        * ``--image-seeds "img2img.png;control=control1.png, control2.png;resize=512x512"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control1.png, control2.png"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control1.png, control2.png;resize=512x512"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control1.png;frame-start=2"``
        * ``--image-seeds "img2img.png;mask=mask.png;control=control1.png;frame-start=2;frame-end=5"``
        * ``--image-seeds "images: img2img-1.png, img2img-2.png;control=control1.png, control2.png"``
        * ``--image-seeds "images: img2img-1.png, img2img-2.png;mask=mask1.png, mask2.png;control=control1.png, control2.png"``

    IP Adapter Images can be specified in these ways:

        * ``--image-seeds "adapter: image.png"``
        * ``--image-seeds "adapter: adapter1-image.png, adapter2-image.png"``
        * ``--image-seeds "adapter: image1.png + image2.png"``
        * ``--image-seeds "adapter: adapter1-image1.png + adapter1-image2.png, adapter2-image1.png + adapter2-image2.png"``
        * ``--image-seeds "img2img.png;adapter=image.png"``
        * ``--image-seeds "img2img.png;adapter=adapter1-image.png, adapter2-image.png"``
        * ``--image-seeds "img2img.png;adapter=image1.png + image2.png"``
        * ``--image-seeds "img2img.png;adapter=adapter1-image1.png + adapter1-image2.png, adapter2-image1.png + adapter2-image2.png"``
        * ``--image-seeds "images: img2img-1.png, img2img-2.png;adapter=image.png"``

    Raw (noisy) latents can be specified in these ways:

        * ``--image-seeds "latents: latents1.pt, latents2.pt"``
        * ``--image-seeds "img2img.png;latents=latents.pt"``
        * ``--image-seeds "images: img2img1.png, img2img2.png;latents=latents1.pt, latents2.pt"``
        * ``--image-seeds "latents: latents.safetensors;control=control.png"``

    The ``control`` argument is supported for any IP Adapter image specification.

    The ``mask`` argument is also supported for img2img with additional IP Adapter images.

    Deep Floyd img2img and inpainting mode can be specified in these ways:

        * ``--image-seeds "img2img.png;floyd=stage1-image.png"``
        * ``--image-seeds "img2img.png;mask=mask.png;floyd=stage2-image.png"``

    Note that all keyword arguments mentioned above can be used together, except for
    ``control`` and ``floyd``, ``adapter`` and ``floyd``, or ``latents`` and ``floyd``,
    which are mutually exclusive arguments.

    For ``img2img`` sources, you may also specify a ``pt``, ``pth``, or ``safetensors`` file,
    this is for passing in latents in place of images in pixel space, image processing will not be
    applied to these inputs and will be ignored with a debug message, this includes resizing, aspect
    correction, alignment, and image processors. Latents can be generated by using the
    option ``--image-format`` with the value ``pt``, ``pth``,  or ``safetensors``.

    One or more :py:class:`.ImageSeed` objects may be yielded depending on whether an animation is being read.

    :param uri: ``--image-seeds`` uri or :py:class:`.ImageSeedParseResult`
    :param frame_start: starting frame, inclusive value
    :param frame_end: optional end frame, inclusive value

    :param resize_resolution: optional global resize resolution. The URI syntax of image seeds
        allows for overriding this value.

    :param aspect_correct: should the global resize operation be aspect correct by default?
        The URI syntax for image seeds allows for overriding this value with the **aspect**
        keyword argument.

    :param align: Images which are read are aligned to this amount of pixels, ``None`` or ``1`` will disable alignment.

    :param seed_image_processor: optional :py:class:`dgenerate.imageprocessors.ImageProcessor` or list of them.
        A list is used to specify processors for individual images in a multi img2img image specification
        such as uri = "images: img2img-1.png, img2img-2.png". In the case that a multi img2img image
        specification is used and only one processor is given, that processor will be used on only the
        first image / video in the specification. Images in a multi img2img specification with no corresponding
        processor value will have their processor set to ``None``, specifying extra processors
        as compared to img2img sources will cause :py:exc:`.ImageSeedError` to be raised.

    :param mask_image_processor: optional :py:class:`dgenerate.imageprocessors.ImageProcessor` or list of them.
        A list is used to specify processors for individual mask images in a multi inpaint mask specification
        such as uri = "images: img2img-1.png, img2img-2.png;mask=mask-1.png, mask-2.png". In the case that
        a multi inpaint mask specification is used and only one processor is given, that processor will
        be used on only the first image / video in the specification. Images in an inpaint mask specification
        with no corresponding processor value will have their processor set to ``None``, specifying extra
        processors as compared to inpaint mask image sources will cause :py:exc:`.ImageSeedError` to be raised.

    :param control_image_processor: optional :py:class:`dgenerate.imageprocessors.ImageProcessor` or list of them.
        A list is used to specify processors for individual images in a multi guidance image specification
        such as uri = "img2img.png;control=img1.png, img2.png". In the case that a multi guidance image
        specification is used and only one processor is given, that processor will be used on only the
        first image / video in the specification. Images in a guidance specification with no corresponding
        processor value will have their processor set to ``None``, specifying extra processors
        as compared to control guidance image sources will cause :py:exc:`.ImageSeedError` to be raised.

    :param reference_image_processor: optional :py:class:`dgenerate.imageprocessors.ImageProcessor` or list of them.
        A list is used to specify processors for individual ``reference=`` images. Extra processors
        compared to reference image sources will cause :py:exc:`.ImageSeedError` to be raised.

    :param adapter_image_processor: optional :py:class:`dgenerate.imageprocessors.ImageProcessor` or list of them.
        A list is used to specify processors for individual IP adapter image groups.
        Extra processors compared to adapter groups will cause :py:exc:`.ImageSeedError` to be raised.

    :param check_dimensions_match: Check the dimensions of input images, mask images,
        and control images to confirm that they match? Stable Cascade, Qwen edit,
        Qwen-Image 2.1, Flux.2, FLUX.3, and MiniMax-H3-Image resize each reference,
        so those seeds may differ in size. An img2img batch is one canvas.

    :param path_opener: a function that opens a file stream from a path,
        defaults to :py:func:`dgenerate.mediainput.fetch_media_data_stream`.

    :raise ImageSeedError: if multiple images are passed without using
        the ``"images: ..."`` syntax for batching. Or if the ``"adapter: ..."``
        syntax is used with the ``floyd`` keyword argument for floyd stage images.
        Or if too many image processor chains are specified for the amount of
        images given.

    :raise ValueError: On ``frame_start > frame_end``, or ``align < 1``

    :return: an iterator over :py:class:`.ImageSeed` objects
    """

    if frame_end is not None:
        if frame_start > frame_end:
            raise ValueError('frame_start must be less than or equal to frame_end')

    if align is not None and align < 1:
        raise ValueError('align argument may not be less than 1.')

    if isinstance(uri, ImageSeedParseResult):
        parse_result = uri
    else:
        parse_result = parse_image_seed_uri(uri)

    if parse_result.images is not None and \
            len(parse_result.images) > 1 and \
            not parse_result.multi_image_mode:
        raise ImageSeedParseError(
            'Image seed img2img input cannot contain multiple elements '
            'without using "images: ..." batching syntax. This syntax is reserved '
            'for ControlNet input.')

    if parse_result.resize_resolution is not None:
        resize_resolution = parse_result.resize_resolution

    if parse_result.resize_align is not None:
        align = parse_result.resize_align

    if parse_result.aspect_correct is not None:
        aspect_correct = parse_result.aspect_correct

    reader_specs = []
    image_ranges = []

    def append_range(name, length):
        if image_ranges:
            start_range = image_ranges[-1][1][1]
        else:
            start_range = 0

        image_ranges.append((name, (start_range, start_range + length)))

    if parse_result.images is not None:
        if not isinstance(seed_image_processor, list):
            seed_image_processor = [seed_image_processor]

        seed_paths = parse_result.images

        _validate_image_processor_count(
            processors=seed_image_processor,
            images=seed_paths,
            error_title='seed')

        for idx, seed_path in enumerate(seed_paths):
            reader_specs.append(
                MediaReaderSpec(
                    path=seed_path,
                    image_processor=seed_image_processor[idx] if idx < len(seed_image_processor) else None,
                    resize_resolution=resize_resolution,
                    aspect_correct=aspect_correct,
                    align=align))

        append_range('images', len(seed_paths))

    if parse_result.mask_images is not None:
        if not isinstance(mask_image_processor, list):
            mask_image_processor = [mask_image_processor]

        mask_paths = parse_result.mask_images

        _validate_image_processor_count(
            processors=mask_image_processor,
            images=mask_paths,
            error_title='inpaint mask')

        for idx, mask_path in enumerate(mask_paths):
            _reject_tensor_pixel_path(mask_path, 'Inpaint mask')
            reader_specs.append(
                MediaReaderSpec(
                    path=mask_path,
                    image_processor=mask_image_processor[idx] if idx < len(mask_image_processor) else None,
                    resize_resolution=resize_resolution,
                    aspect_correct=aspect_correct,
                    align=align))

        append_range('mask_images', len(mask_paths))

    if parse_result.control_images is not None:
        if not isinstance(control_image_processor, list):
            control_image_processor = [control_image_processor]

        control_paths = parse_result.control_images

        _validate_image_processor_count(
            processors=control_image_processor,
            images=control_paths,
            error_title='control guidance')

        for idx, control_path in enumerate(control_paths):
            _reject_tensor_pixel_path(control_path, 'Control image')
            reader_specs.append(
                MediaReaderSpec(
                    path=control_path,
                    image_processor=control_image_processor[idx] if idx < len(control_image_processor) else None,
                    resize_resolution=resize_resolution,
                    aspect_correct=aspect_correct,
                    align=align))

        append_range('control_images', len(control_paths))

    if parse_result.adapter_images is not None and parse_result.floyd_image is not None:
        raise ImageSeedError('IP adapter images not supported with floyd stage image.')

    if parse_result.adapter_images is not None:
        if not isinstance(adapter_image_processor, list):
            adapter_image_processor = [adapter_image_processor]

        adapter_groups = parse_result.adapter_images

        _validate_image_processor_count(
            processors=adapter_image_processor,
            images=adapter_groups,
            error_title='adapter')

        adapter_image_cnt = 0
        for group_idx, adapter_images in enumerate(adapter_groups):
            group_processor = (
                adapter_image_processor[group_idx]
                if group_idx < len(adapter_image_processor) else None)
            for image in adapter_images:
                reader_specs.append(
                    MediaReaderSpec(
                        path=image.path.strip(),
                        image_processor=group_processor,
                        resize_resolution=image.resize,
                        aspect_correct=image.aspect,
                        align=image.align
                    )
                )
                adapter_image_cnt += 1

        append_range('adapter_images', adapter_image_cnt)

    elif parse_result.floyd_image is not None:
        # There should never be a reason to process floyd stage output
        # also do not resize it
        reader_specs.append(MediaReaderSpec(
            path=parse_result.floyd_image,
            resize_resolution=None,
            align=None))

        append_range('floyd_image', 1)

    if parse_result.latents is not None:
        latent_paths = parse_result.latents
        latent_cnt = 0
        for latent_path in latent_paths:
            # Latent tensors don't need image processing, resizing, or alignment
            reader_specs.append(
                MediaReaderSpec(
                    path=latent_path,
                    resize_resolution=None,
                    align=None))
            latent_cnt += 1

        append_range('latents', latent_cnt)

    if parse_result.reference_images is not None:
        # Zipped with the seed image and the mask. A still repeats. A video
        # advances with them, and the shortest animation sets the length.
        # The pipeline crops a reference larger than 1024, so this slot is
        # not forced to the generation size or matched to the inpaint image.
        if not isinstance(reference_image_processor, list):
            reference_image_processor = [reference_image_processor]

        reference_paths = parse_result.reference_images

        _validate_image_processor_count(
            processors=reference_image_processor,
            images=reference_paths,
            error_title='reference')

        for idx, reference_path in enumerate(reference_paths):
            reader_specs.append(MediaReaderSpec(
                path=reference_path,
                image_processor=reference_image_processor[idx]
                if idx < len(reference_image_processor) else None,
                resize_resolution=None,
                align=None))
        append_range('reference_images', len(reference_paths))

    if parse_result.frame_start is not None:
        frame_start = parse_result.frame_start

    if parse_result.frame_end is not None:
        frame_end = parse_result.frame_end

    with MultiMediaReader(specs=reader_specs,
                          frame_start=frame_start,
                          frame_end=frame_end,
                          path_opener=path_opener) as reader:

        is_animation = reader.total_frames > 1

        for frame in reader:

            image_seed_args = dict()

            for key, value in image_ranges:
                start = value[0]
                end = value[1]
                if key == 'adapter_images':
                    # noinspection PyTypeChecker
                    image_seed_args[key] = _reshape_ip_adapter_image_seed(
                        parse_result.adapter_images, frame[start:end])
                elif key == 'floyd_image':
                    # floyd_image should be a single image, not a list
                    image_seed_args[key] = frame[start:end][0]
                else:
                    image_seed_args[key] = frame[start:end]

            image_seed = ImageSeed(**image_seed_args)

            images = list(_flatten([image_seed.images if image_seed.images else [],
                                    image_seed.mask_images if image_seed.mask_images else [],
                                    image_seed.control_images if image_seed.control_images else []]))

            if check_dimensions_match:
                _check_image_dimensions_match(images)

            image_seed.is_animation_frame = is_animation

            if is_animation:
                image_seed.fps = reader.fps
                image_seed.frame_duration = reader.frame_duration
                image_seed.frame_index = reader.frame_index
                image_seed.total_frames = reader.total_frames if is_animation else None
                image_seed.source_frame_start = reader.frame_start

            image_seed.uri = parse_result.uri
            yield image_seed


def iterate_control_image(uri: str | ImageSeedParseResult,
                          frame_start: int = 0,
                          frame_end: _types.OptionalInteger = None,
                          resize_resolution: _types.OptionalSize = None,
                          aspect_correct: bool = True,
                          align: int | None = None,
                          image_processor: ImageProcessorSpec = None,
                          path_opener: MediaPathOpenerFunc = fetch_media_data_stream) -> \
        collections.abc.Iterator[ImageSeed]:
    """
    Parse and load a control image/video in an ``--image-seeds`` uri and return an iterator that
    produces :py:class:`.ImageSeed` objects while progressively reading that file.

    One or more :py:class:`.ImageSeed` objects may be yielded depending on whether an animation is being read.

    This can consist of a single resource path or a list of comma separated image and
    video resource paths, which may be files on disk or remote files (http / https).

    This method is to be used when it is known that there is only a controlnet guidance resource
    specification in the path, and it handles this specification syntax:

        * ``--image-seeds "control1.png"``
        * ``--image-seeds "control1.png, control2.png"``
        * ``--image-seeds "control1.png, control2.png;512x512"``
        * ``--image-seeds "control1.png, control2.png;resize=512x512"``
        * ``--image-seeds "control1.png, control2.png;frame-start=2"``
        * ``--image-seeds "control1.png, control2.png;frame-start=2;frame-end=10"``
        * ``--image-seeds "control1.png, control2.png;resize=512x512;frame-start=2;frame-end=10"``

    The image or images read will be available from the :py:attr:`.ImageSeed.control_images` attribute.

    :param uri: ``--image-seeds`` uri or :py:class:`.ImageSeedParseResult`
    :param frame_start: starting frame, inclusive value
    :param frame_end: optional end frame, inclusive value

    :param resize_resolution: optional global resize resolution. The URI syntax of image seeds
        allows for overriding this value.

    :param aspect_correct: should the global resize operation be aspect correct by default?
        The URI syntax for image seeds allows for overriding this value with the **aspect**
        keyword argument.

    :param align: Images which are read are aligned to this amount of pixels, ``None`` or ``1`` will disable alignment.

    :param image_processor: optional :py:class:`dgenerate.imageprocessors.ImageProcessor` or list of them.
        A list is used to specify processors for individual images in a multi guidance image specification
        such as uri = "img1.png, img2.png". In the case that a multi guidance image specification is used and only
        one processor is given, that processor will be used on only the first image / video in the specification.
        Images in a guidance specification with no corresponding processor value will have their processor
        set to ``None``, specifying extra processors as compared to control guidance image sources will
        cause :py:exc:`.ImageSeedError` to be raised.

    :param path_opener: opens a binary file stream from paths, defaults to :py:func:`dgenerate.mediainput.fetch_media_data_stream`.

    :raise ImageSeedError: If any other image inputs are specified, such as ``mask``, ``control``, or ``floyd``.
        Or if a tensor file is passed in a control guidance image specification, latents input is not supported
        for controlnet guidance images. Or if too many image processor chains are specified for the amount of
        images given.

    :raise ValueError: On ``frame_start > frame_end``, or ``align < 1``

    :return: an iterator over :py:class:`.ImageSeed` objects
    """

    if frame_end is not None:
        if frame_start > frame_end:
            raise ValueError('frame_start must be less than or equal to frame_end')

    if align is not None and align < 1:
        raise ValueError('align argument may not be less than 1.')

    if isinstance(uri, ImageSeedParseResult):
        parse_result = uri
    else:
        parse_result = parse_image_seed_uri(uri)

    if not parse_result.is_single_spec:
        raise ImageSeedError(
            f'Control guidance only image seed uri "{uri}" should not define '
            f'any other image source arguments such as "mask" or "control" or "floyd", '
            f'only a single specification is needed.')

    if parse_result.resize_resolution is not None:
        resize_resolution = parse_result.resize_resolution

    if parse_result.resize_align is not None:
        align = parse_result.resize_align

    if parse_result.aspect_correct is not None:
        aspect_correct = parse_result.aspect_correct

    reader_specs = []

    if not isinstance(image_processor, list):
        image_processor = [image_processor]

    control_guidance_image_paths = parse_result.get_control_image_paths()

    # Check for tensor files
    for path in control_guidance_image_paths:
        _reject_tensor_pixel_path(path, 'Control image')

    _validate_image_processor_count(
        processors=image_processor,
        images=control_guidance_image_paths,
        error_title='control guidance')

    reader_specs += [
        MediaReaderSpec(
            path=p.strip(),
            image_processor=image_processor[idx] if idx < len(image_processor) else None,
            resize_resolution=resize_resolution,
            aspect_correct=aspect_correct,
            align=align)
        for idx, p in enumerate(control_guidance_image_paths)
    ]

    if parse_result.frame_start is not None:
        frame_start = parse_result.frame_start

    if parse_result.frame_end is not None:
        frame_end = parse_result.frame_end

    with MultiMediaReader(specs=reader_specs,
                          frame_start=frame_start,
                          frame_end=frame_end,
                          path_opener=path_opener) as reader:

        is_animation = reader.total_frames > 1

        dimensions_checked = False

        for frame in reader:
            image_seed = ImageSeed(control_images=frame)

            if not dimensions_checked:
                images = list(_flatten([image_seed.control_images]))

                _check_image_dimensions_match(images)

                dimensions_checked = True

            image_seed.is_animation_frame = is_animation
            if is_animation:
                image_seed.fps = reader.fps
                image_seed.frame_duration = reader.frame_duration
                image_seed.frame_index = reader.frame_index
                image_seed.total_frames = reader.total_frames if is_animation else None
                image_seed.source_frame_start = reader.frame_start

            image_seed.uri = parse_result.uri
            yield image_seed


class ImageSeedInfo:
    """Information acquired about an ``--image-seeds`` uri"""

    fps: _types.OptionalFloat
    """
    Animation frames per second in the case that :py:attr:`.ImageSeedInfo.is_animation` is True
    """

    frame_duration: _types.OptionalFloat
    """
    Animation frame duration in milliseconds in the case that :py:attr:`.ImageSeedInfo.is_animation` is True
    """

    total_frames: _types.OptionalInteger
    """
    Animation frame count in the case that :py:attr:`.ImageSeedInfo.is_animation` is True
    """

    is_animation: bool
    """
    Does this image seed specification result in an animation?
    """

    def __init__(self,
                 is_animation: bool,
                 total_frames: _types.OptionalInteger,
                 fps: _types.OptionalFloat,
                 frame_duration: _types.OptionalFloat):
        self.fps = fps
        self.frame_duration = frame_duration
        self.is_animation = is_animation
        self.total_frames = total_frames


def get_image_seed_info(uri: _types.Uri | ImageSeedParseResult,
                        frame_start: int = 0,
                        frame_end: _types.OptionalInteger = None,
                        path_opener: MediaPathOpenerFunc = fetch_media_data_stream) -> ImageSeedInfo:
    """
    Get an informational object from a dgenerate ``--image-seeds`` uri.

    :param uri: The uri string or :py:class:`.ImageSeedParseResult`
    :param frame_start: slice start
    :param frame_end: slice end
    :param path_opener: a function that opens a file stream from a path, defaults to :py:func:`dgenerate.mediainput.fetch_media_data_stream`.
    :return: :py:class:`.ImageSeedInfo`
    """

    with next(iterate_image_seed(uri, frame_start, frame_end, path_opener=path_opener, check_dimensions_match=False)) as seed:
        return ImageSeedInfo(seed.is_animation_frame, seed.total_frames, seed.fps, seed.frame_duration)


def get_control_image_info(uri: _types.Path | ImageSeedParseResult,
                           frame_start: int = 0,
                           frame_end: _types.OptionalInteger = None,
                           path_opener: MediaPathOpenerFunc = fetch_media_data_stream) -> ImageSeedInfo:
    """
    Get an informational object from a dgenerate ``--image-seeds`` uri that is known to be a
    control image/video specification.

    This can consist of a single resource path or a list of comma separated image and
    video resource paths, which may be files on disk or remote files (http / https).

    This method is to be used when it is known that there is only a control image/video specification in the path,
    and it handles this specification syntax:

        * ``--image-seeds "control1.png"``
        * ``--image-seeds "control1.png, control2.png"``

    :param uri: The path string or :py:class:`.ImageSeedParseResult`
    :param frame_start: slice start
    :param frame_end: slice end
    :param path_opener: a function that opens a file stream from a path, defaults to :py:func:`dgenerate.mediainput.fetch_media_data_stream`.
    :return: :py:class:`.ImageSeedInfo`
    """
    with next(iterate_control_image(uri, frame_start, frame_end, path_opener=path_opener)) as seed:
        return ImageSeedInfo(seed.is_animation_frame, seed.total_frames, seed.fps, seed.frame_duration)
