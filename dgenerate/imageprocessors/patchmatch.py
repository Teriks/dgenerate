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

import PIL.Image
import numpy as np
import cv2

import dgenerate.image as _image
import dgenerate.imageprocessors.imageprocessor as _imageprocessor
import dgenerate.textprocessing as _textprocessing
import dgenerate.types as _types
import dgenerate.webcache as _webcache
import patchmatch_cython


class PatchMatchProcessor(_imageprocessor.ImageProcessor):
    """
    Inpaint an image with a pyramid inpainting algorithm (content aware fill).
    
    This processor fills missing or masked areas using "patchmatch-cython".
    It requires either a mask or subject image via the "mask" or "image" arguments.
    These arguments are mutually exclusive.
    
    When using the "mask" argument, the incoming image is considered the subject
    image to be inpainted, and the "mask" argument provides a grayscale mask where
    white pixels (255) indicate areas to inpaint and black pixels (0) indicate
    areas to preserve.
    
    When using the "image" argument, the incoming image is considered the mask,
    and the "image" argument provides the subject image to be inpainted. The
    incoming mask image should be a grayscale image where white pixels (255)
    indicate areas to inpaint and black pixels (0) indicate areas to preserve.
    
    The "mask" or "image" argument should point to a file path on disk or a URL
    that can be downloaded. Both local files and remote URLs are supported. The
    mask or image will be resized to match the dimensions of the corresponding
    target image if they are not the same size.

    The "mask-processors" argument allows you to pre-process the "mask" argument with an
    arbitrary image processor chain, for example: invert, gaussian-blur, etc. This
    argument's value must be quoted (single or double string quotes) if you intend
    to supply arguments to the processors in the chain. The pixel alignment of this
    processor chain defaults to 1, meaning no forced alignment will occur, you
    can force alignment using the "resize" image processor if desired.
    
    The "image-processors" argument allows you to pre-process the "image" argument with an
    arbitrary image processor chain, for example: invert, gaussian-blur, etc. This
    argument's value must be quoted (single or double string quotes) if you intend
    to supply arguments to the processors in the chain. The pixel alignment of this
    processor chain defaults to 1, meaning no forced alignment will occur, you
    can force alignment using the "resize" image processor if desired.
    
    The "algorithm" argument selects the solver. "barnes" (the default) is the
    Barnes-style pyramid. "phil" is the Xavier Philippeau pyramid: bidirectional
    nearest-neighbor fields, a texture-energy channel, split votes on the fine levels,
    and a short border blend. With "phil", known pixels stay exact.
    
    Some options do not work with "algorithm=phil": "em-loops", "edge-weighted",
    "reverse-search", "poisson-blend", "hole-refine", and "mask-feather". Those arguments
    are for "algorithm=barnes". Setting any of them to a non-default value together with
    "algorithm=phil" is an error. "patch-size", "seed", "mask", "image", and
    "pre-resize" work with both algorithms.
    
    The "patch-size" argument is the square patch side for "barnes". It must be
    an odd positive integer. Larger patch sizes can provide better coherence but may
    be slower. With "phil", "patch-size" is a radius instead: the patch side
    is "2 * patch-size + 1", any integer of 1 or greater is valid (including even
    values), and the default of 5 is a radius (an 11x11 patch). A radius of 15
    matches the standalone Philippeau default.
    
    The "seed" argument sets the random seed. The default is 0, and both algorithms
    are deterministic: the same image, mask, and arguments always produce the same fill.
    
    The "em-loops" argument controls outer match→paint→rematch loops. On pyramids,
    this is applied at coarse levels only (finest stays 1). Default is 1.
    This argument does not work with "algorithm=phil".
    
    The "edge-weighted" argument enables structure-aware matching using color plus
    boosted gradient channels. Hole-touching gradients are suppressed so zeroed holes
    do not create fake edges. Default is False (color-only matching).
    This argument does not work with "algorithm=phil".
    
    The "reverse-search" argument enables a completeness pass after each EM loop that
    tries assigning underused near-hole sources to better queries. Default is False.
    This argument does not work with "algorithm=phil".
    
    The "poisson-blend" argument softens seams by blending the PatchMatch fill with a
    harmonic membrane near the hole rim. Default is True. Ignored when "mask-feather"
    is greater than 0 (feather supplies the blend band).
    This argument does not work with "algorithm=phil".
    
    The "hole-refine" argument runs extra full-resolution PatchMatch iterations after
    the main solve (0 disables). Only hole pixels are painted; the user mask is not
    modified. Default is 0. This argument does not work with "algorithm=phil".
    
    The "mask-feather" argument sets a soft compose width in pixels from the hole
    boundary. Uses a distance ramp toward a harmonic rim pull and does not change
    the mask used for matching. Default is 0.0.
    This argument does not work with "algorithm=phil".
    
    The "pre-resize" argument determines if the processing occurs before or after dgenerate 
    resizes the image. This defaults to False, meaning the image is processed after 
    dgenerate is done resizing it.
    """

    NAMES = ['patchmatch']

    OPTION_ARGS = {
        'algorithm': ['barnes', 'phil'],
    }

    FILE_ARGS = {
        'mask': {'mode': 'in', 'filetypes': [('Images', _imageprocessor.ImageProcessor.image_in_filetypes())]},
        'image': {'mode': 'in', 'filetypes': [('Images', _imageprocessor.ImageProcessor.image_in_filetypes())]}
    }

    @classmethod
    def inheritable_help(cls, loaded_by_name):
        help_messages = {
            'device': (
                'The "device" argument can be used to set the device '
                'the mask-processors and image-processors will run on, for example: cpu, cuda, cuda:1.'
            ),
            'model-offload': (
                'The "model-offload" argument can be used to enable '
                'cpu model offloading for the mask-processors and image-processors. If this is disabled, '
                'any torch tensors or modules placed on the GPU will remain there until '
                'the processor is done being used, instead of them being moved back to the CPU '
                'after each invocation. Enabling this may help save VRAM when using multiple processors '
                'that make use of the GPU.'
            )
        }
        return help_messages

    def __init__(self,
                 mask: str | None = None,
                 mask_processors: str | None = None,
                 image: str | None = None,
                 image_processors: str | None = None,
                 algorithm: str = 'barnes',
                 patch_size: int = 5,
                 seed: int = 0,
                 em_loops: int = 1,
                 edge_weighted: bool = False,
                 reverse_search: bool = False,
                 poisson_blend: bool = True,
                 hole_refine: int = 0,
                 mask_feather: float = 0.0,
                 pre_resize: bool = False,
                 **kwargs):
        """
        :param mask: Path to mask image file or URL. White pixels indicate areas to inpaint.
        :param mask_processors: Pre-process ``mask`` with an arbitrary image processor chain.
        :param image: Path to subject image file or URL when incoming image is the mask.
        :param image_processors: Pre-process ``image`` with an arbitrary image processor chain.
        :param algorithm: ``barnes`` (Barnes pyramid, default) or ``phil``
            (Xavier Philippeau pyramid). ``em_loops``, ``edge_weighted``,
            ``reverse_search``, ``poisson_blend``, ``hole_refine``, and
            ``mask_feather`` do not work with ``phil``.
        :param patch_size: Patch side for ``barnes`` (odd, default 5). Radius for
            ``phil`` (any integer >= 1; default 5).
        :param seed: Random seed. Default is 0, which is deterministic for both algorithms.
        :param em_loops: Outer match→paint→rematch loops (coarse pyramid levels). Default is 1.
            Does not work with ``algorithm=phil``.
        :param edge_weighted: Use color + boosted gradient channels for matching. Default is ``False``.
            Does not work with ``algorithm=phil``.
        :param reverse_search: Enable source→query completeness pass. Default is ``False``.
            Does not work with ``algorithm=phil``.
        :param poisson_blend: Soften seams with harmonic blending near the hole rim. Default is ``True``.
            Does not work with ``algorithm=phil``.
        :param hole_refine: Extra full-resolution PatchMatch iterations after the main solve. Default is 0.
            Does not work with ``algorithm=phil``.
        :param mask_feather: Soft compose width in pixels from the hole boundary. Default is 0.0.
            Does not work with ``algorithm=phil``.
        :param pre_resize: process the image before it is resized, or after? default is ``False`` (after).
        :param kwargs: forwarded to base class
        """
        super().__init__(**kwargs)

        # Validate mutually exclusive arguments
        if mask and image:
            raise self.argument_error(
                'Arguments "mask" and "image" are mutually exclusive. '
                'Use "mask" when the incoming image is the subject to be inpainted, '
                'or "image" when the incoming image is the mask.'
            )

        if not mask and not image:
            raise self.argument_error(
                'Either "mask" or "image" argument is required. '
                'Use "mask" when the incoming image is the subject to be inpainted, '
                'or "image" when the incoming image is the mask.'
            )

        if mask_processors and not mask:
            raise self.argument_error(
                'Cannot use "mask-processors" without specifying "mask"'
            )

        if image_processors and not image:
            raise self.argument_error(
                'Cannot use "image-processors" without specifying "image"'
            )

        algorithm = algorithm.strip().lower()
        if algorithm not in self.OPTION_ARGS['algorithm']:
            raise self.argument_error(
                'Argument "algorithm" must be one of: '
                f'{", ".join(self.OPTION_ARGS["algorithm"])}.'
            )

        if patch_size < 1:
            raise self.argument_error('Argument "patch-size" must be a positive integer.')

        if algorithm == 'barnes' and patch_size % 2 == 0:
            raise self.argument_error(
                'Argument "patch-size" must be an odd integer when "algorithm" is "barnes".'
            )

        if algorithm == 'barnes':
            if em_loops < 1:
                raise self.argument_error('Argument "em-loops" must be a positive integer.')

            if hole_refine < 0:
                raise self.argument_error('Argument "hole-refine" must be a non-negative integer.')

            if mask_feather < 0:
                raise self.argument_error('Argument "mask-feather" must be a non-negative number.')

        self._mask_path = mask
        self._mask_processors = mask_processors
        self._image_path = image
        self._image_processors = image_processors
        self._algorithm = algorithm
        self._patch_size = patch_size
        self._seed = seed
        self._em_loops = em_loops
        self._edge_weighted = edge_weighted
        self._reverse_search = reverse_search
        self._poisson_blend = poisson_blend
        self._hole_refine = hole_refine
        self._mask_feather = mask_feather
        self._pre_resize = pre_resize

    def _load_mask(self, target_size: _types.Size = None) -> np.ndarray:
        """
        Load the mask image from file path or URL and convert to binary mask.
        
        :param target_size: Optional size to resize mask to match input image
        :return: Binary mask as numpy array where True indicates areas to inpaint
        """
        try:
            # Handle URL downloads using webcache
            if _webcache.is_downloadable_url(self._mask_path):
                # Download and cache the URL
                _, mask_file_path = _webcache.create_web_cache_file(
                    self._mask_path,
                    mime_acceptable_desc='image files',
                    mimetype_is_supported=lambda m: m.startswith('image/'),
                    local_files_only=self.local_files_only
                )
                mask_path = mask_file_path
            else:
                # Use local file path directly
                mask_path = self._mask_path

            # Load mask image and convert to grayscale
            mask_image = PIL.Image.open(mask_path)

            if self._mask_processors is not None:
                mask_image = self._run_image_processor(
                    self._mask_processors,
                    mask_image,
                    aspect_correct=False,
                    resize_resolution=None,
                    align=1
                )

            # Convert to grayscale if needed
            if mask_image.mode != 'L':
                mask_image = mask_image.convert('L')

            # Resize mask to match target size if specified using optimal interpolation
            if target_size is not None:
                mask_array_temp = np.array(mask_image)
                old_size = (mask_array_temp.shape[1], mask_array_temp.shape[0])  # (width, height)
                interpolation = _image.best_cv2_resampling(old_size, target_size)
                mask_array_temp = cv2.resize(mask_array_temp, target_size, interpolation=interpolation)
                mask_image = PIL.Image.fromarray(mask_array_temp)

            return np.array(mask_image) > 128

        except Exception as e:
            raise self.argument_error(f'Failed to load argument "mask" from "{self._mask_path}": {e}')

    def _load_subject_image(self, target_size: _types.Size = None) -> PIL.Image.Image:
        """
        Load the subject image from file path or URL.
        
        :param target_size: Optional size to resize image to match input
        :return: Subject image as PIL Image
        """
        try:
            # Handle URL downloads using webcache
            if _webcache.is_downloadable_url(self._image_path):
                # Download and cache the URL
                _, image_file_path = _webcache.create_web_cache_file(
                    self._image_path,
                    mime_acceptable_desc='image files',
                    mimetype_is_supported=lambda m: m.startswith('image/'),
                    local_files_only=self.local_files_only
                )
                image_path = image_file_path
            else:
                # Use local file path directly
                image_path = self._image_path

            # Load subject image
            subject_image = PIL.Image.open(image_path)

            if self._image_processors is not None:
                subject_image = self._run_image_processor(
                    self._image_processors,
                    subject_image,
                    aspect_correct=False,
                    resize_resolution=None,
                    align=1
                )

            # Convert to RGB if needed
            if subject_image.mode != 'RGB':
                subject_image = subject_image.convert('RGB')

            # Resize image to match target size if specified using optimal interpolation
            if target_size is not None:
                old_size = subject_image.size  # (width, height)
                interpolation = _image.best_cv2_resampling(old_size, target_size)
                subject_array = np.array(subject_image)
                subject_array = cv2.resize(subject_array, target_size, interpolation=interpolation)
                subject_image = PIL.Image.fromarray(subject_array)

            return subject_image

        except Exception as e:
            raise self.argument_error(f'Failed to load argument "image" from "{self._image_path}": {e}')

    def _run_image_processor(
            self,
            uri_chain_string,
            image,
            resize_resolution,
            aspect_correct,
            align,
    ):
        """run an image processor from a URI chain string."""
        import dgenerate.imageprocessors as _imgp
        
        # Convert image to RGB mode for consistent processing
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        processor = _imgp.create_image_processor(
            _textprocessing.shell_parse(
                uri_chain_string,
                expand_home=False,
                expand_glob=False,
                expand_vars=False
            ),
            device=self.device,
            model_offload=self.model_offload,
            local_files_only=self.local_files_only,
            auth_token=self.auth_token,
        )
        try:
            return processor.process(
                image,
                resize_resolution=resize_resolution,
                aspect_correct=aspect_correct,
                align=align
            )
        finally:
            processor.to('cpu')

    def _process(self, image: PIL.Image.Image) -> PIL.Image.Image:
        """
        Process the image with PatchMatch inpainting.
        
        :param image: Input PIL image
        :return: Processed PIL image
        """
        if self._mask_path:
            # Mask mode: incoming image is the subject, load mask from mask argument
            subject_image = image
            mask_array = self._load_mask(target_size=image.size)
        else:
            # Image mode: incoming image is the mask, load subject from image argument
            subject_image = self._load_subject_image(target_size=image.size)
            # Convert incoming image to grayscale mask
            incoming_mask_image = image.convert('L') if image.mode != 'L' else image
            # Resize incoming mask to match subject image size if necessary
            if incoming_mask_image.size != subject_image.size:
                old_size = incoming_mask_image.size
                new_size = subject_image.size
                interpolation = _image.best_cv2_resampling(old_size, new_size)
                mask_array_temp = np.array(incoming_mask_image)
                mask_array_temp = cv2.resize(mask_array_temp, new_size, interpolation=interpolation)
                mask_array = mask_array_temp > 128
            else:
                mask_array = np.array(incoming_mask_image) > 128

        # Philippeau fills an HxWx3 uint8 image. Barnes accepts other channel counts.
        if self._algorithm == 'phil' and subject_image.mode != 'RGB':
            subject_image = subject_image.convert('RGB')

        # Convert subject image to numpy array
        image_array = np.array(subject_image)

        # Ensure mask dimensions match the image array
        if mask_array.shape != image_array.shape[:2]:
            # Resize mask to match image array dimensions exactly using optimal interpolation
            mask_uint8 = (mask_array.astype(np.uint8) * 255)
            old_size = (mask_array.shape[1], mask_array.shape[0])  # (width, height)
            new_size = (image_array.shape[1], image_array.shape[0])  # (width, height)
            interpolation = _image.best_cv2_resampling(old_size, new_size)
            mask_resized = cv2.resize(mask_uint8, new_size, interpolation=interpolation)
            mask_array = mask_resized > 128

        # Perform PatchMatch inpainting
        try:
            inpaint_kwargs = {
                'patch_size': self._patch_size,
                'seed': self._seed,
                'algorithm': self._algorithm,
            }
            barnes_options = {
                'em_loops': (self._em_loops, 1),
                'edge_weighted': (self._edge_weighted, False),
                'reverse_search': (self._reverse_search, False),
                'poisson_blend': (self._poisson_blend, True),
                'hole_refine': (self._hole_refine, 0),
                'mask_feather': (self._mask_feather, 0.0),
            }
            if self._algorithm == 'barnes':
                inpaint_kwargs.update({
                    name: value for name, (value, _default) in barnes_options.items()
                })
            else:
                # philippeau rejects these keywords, including at their usual defaults.
                # Forward only values the user changed so UnsupportedOption can name them.
                inpaint_kwargs.update({
                    name: value
                    for name, (value, default) in barnes_options.items()
                    if value != default
                })

            result_array = patchmatch_cython.inpaint_pyramid(
                image_array,
                mask_array,
                **inpaint_kwargs,
            )

            # Ensure result array has the same shape as input (fallback for edge cases)
            if result_array.shape != image_array.shape:
                # Use optimal interpolation for resizing back to original size
                old_size = (result_array.shape[1], result_array.shape[0])  # (width, height)
                new_size = subject_image.size  # (width, height)
                interpolation = _image.best_cv2_resampling(old_size, new_size)
                result_array = cv2.resize(result_array, new_size, interpolation=interpolation)

            return PIL.Image.fromarray(result_array)

        except Exception as e:
            unsupported = getattr(patchmatch_cython, 'UnsupportedOption', None)
            if unsupported is not None and isinstance(e, unsupported):
                raise self.argument_error(self._unsupported_algorithm_arguments(e)) from e
            raise self.argument_error(f'PatchMatch inpainting failed: {e}') from e

    @staticmethod
    def _unsupported_algorithm_arguments(error) -> str:
        """Name the processor arguments listed on ``UnsupportedOption``."""
        names = ', '.join(f'"{option.replace("_", "-")}"' for option in error.options)
        if not names:
            names = 'those arguments'
        return 'Argument(s) ' + names + ' do not work with "algorithm=phil".'

    def impl_pre_resize(self, image: PIL.Image.Image,
                        resize_resolution: _types.OptionalSize) -> PIL.Image.Image:
        """
        Implementation called before resize if pre_resize is True.
        
        :param image: Input image
        :param resize_resolution: Target resolution for resize
        :return: Processed image
        """
        if self._pre_resize:
            return self._process(image)
        else:
            return image

    def impl_post_resize(self, image: PIL.Image.Image) -> PIL.Image.Image:
        """
        Implementation called after resize if pre_resize is False.
        
        :param image: Input image (already resized)
        :return: Processed image
        """
        if not self._pre_resize:
            return self._process(image)
        else:
            return image

    def to(self, device) -> "PatchMatchProcessor":
        """
        PatchMatch runs on CPU, so device changes are ignored.
        
        :param device: Target device (ignored)
        :return: Self
        """
        return self
