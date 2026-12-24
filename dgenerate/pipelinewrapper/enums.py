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
import enum

import torch

import dgenerate.types as _types


class PipelineType(enum.Enum):
    """
    Represents possible diffusers pipeline types.
    """

    TXT2IMG = 1
    """
    Text to image mode. Prompt only generation.
    """

    IMG2IMG = 2
    """
    Image to image mode. 
    Generation seeded / controlled with an image in some fashion.
    """

    INPAINT = 3
    """
    Inpainting mode. 
    Generation seeded / controlled with an image and a mask in some fashion.
    """


def get_pipeline_type_enum(id_str: PipelineType | str | None) -> PipelineType:
    """
    Get a :py:class:`.PipelineType` enum value from a string.

    :param id_str: one of: "txt2img", "img2img", or "inpaint"

    :raises ValueError: if an invalid string value (name) is passed

    :return: :py:class:`.PipelineType`
    """

    if isinstance(id_str, PipelineType):
        return id_str

    try:
        return {'txt2img': PipelineType.TXT2IMG,
                'img2img': PipelineType.IMG2IMG,
                'inpaint': PipelineType.INPAINT}[id_str.strip().lower()]
    except KeyError:
        raise ValueError('invalid PipelineType string')


def get_pipeline_type_string(pipeline_type_enum: PipelineType):
    """
    Convert a :py:class:`.PipelineType` enum value to a string.

    :param pipeline_type_enum: :py:class:`.PipelineType` value

    :return: one of: "txt2img", "img2img", or "inpaint"
    """
    pipeline_type = get_pipeline_type_enum(pipeline_type_enum)

    return {PipelineType.TXT2IMG: 'txt2img',
            PipelineType.IMG2IMG: 'img2img',
            PipelineType.INPAINT: 'inpaint'}[pipeline_type]


class DataType(enum.Enum):
    """
    Represents model precision
    """

    AUTO = 0
    """Auto selection."""

    FLOAT16 = 1
    """16 bit floating point."""

    FLOAT32 = 2
    """32 bit floating point."""

    BFLOAT16 = 3
    """16 bit brain floating point."""


def supported_data_type_strings():
    """
    Return a list of supported ``--dtype`` strings
    """
    return ['auto', 'bfloat16', 'float16', 'float32']


def supported_data_type_enums() -> list[DataType]:
    """
    Return a list of supported :py:class:`.DataType` enum values
    """
    return [get_data_type_enum(i) for i in supported_data_type_strings()]


def get_data_type_enum(id_str: DataType | str | None) -> DataType:
    """
    Convert a ``--dtype`` string to its :py:class:`.DataType` enum value

    :param id_str: ``--dtype`` string

    :raises ValueError: if an invalid string value (name) is passed

    :return: :py:class:`.DataType`
    """

    if isinstance(id_str, DataType):
        return id_str

    try:
        return {'auto': DataType.AUTO,
                'float16': DataType.FLOAT16,
                'float32': DataType.FLOAT32,
                'bfloat16': DataType.BFLOAT16}[id_str.strip().lower()]
    except KeyError:
        raise ValueError('invalid DataType string')


def get_data_type_string(data_type_enum: DataType) -> str:
    """
    Convert a :py:class:`.DataType` enum value to its ``--dtype`` string

    :param data_type_enum: :py:class:`.DataType` value
    :return: ``--dtype`` string
    """

    model_type = get_data_type_enum(data_type_enum)

    return {DataType.AUTO: 'auto',
            DataType.FLOAT16: 'float16',
            DataType.FLOAT32: 'float32',
            DataType.BFLOAT16: 'bfloat16'}[model_type]


class ModelType(enum.Enum):
    """
    Enum representation of ``--model-type``
    """

    SD = 0
    """Stable Diffusion, such as SD 1.0 - 2.x"""

    PIX2PIX = 1
    """Stable Diffusion pix2pix prompt guided editing."""

    SDXL = 2
    """Stable Diffusion XL"""

    IF = 3
    """Deep Floyd IF stage 1"""

    IFS = 4
    """Deep Floyd IF superscaler (stage 2)"""

    IFS_IMG2IMG = 5
    """Deep Floyd IF superscaler (stage 2) image to image / variation mode."""

    SDXL_PIX2PIX = 6
    """Stable Diffusion XL pix2pix prompt guided editing."""

    UPSCALER_X2 = 7
    """Stable Diffusion X2 upscaler"""

    UPSCALER_X4 = 8
    """Stable Diffusion X4 upscaler"""

    S_CASCADE = 9
    """
    Stable Cascade prior
    """

    S_CASCADE_DECODER = 10
    """
    Stable Cascade decoder
    """

    SD3 = 11
    """
    Stable Diffusion 3
    """

    SD3_PIX2PIX = 12
    """
    Stable Diffusion 3 pix2pix prompt guided editing.
    """

    FLUX = 13
    """
    Flux pipeline
    """

    FLUX_FILL = 14
    """
    Flux infill / outfill pipeline
    """

    FLUX_KONTEXT = 15
    """
    Flux Kontext pipeline
    """

    KOLORS = 16
    """Kolors (SDXL + ChatGLM)"""

    LTX2 = 17
    """LTX-2 / LTX-2.5 text, image, and keyframe to video, with audio."""

    FLUX2 = 18
    """Flux.2, including Flux.2 Klein. The checkpoint class selects Klein."""

    Z_IMAGE = 19
    """Z-Image text to image, img2img, inpaint, and ControlNet union."""

    QWEN_IMAGE = 20
    """Qwen-Image text to image, img2img, inpaint, and ControlNet."""

    Z_IMAGE_OMNI = 21
    """Z-Image Omni. Optional images are SigLIP conditions, not img2img."""

    QWEN_IMAGE_EDIT = 22
    """Qwen-Image edit, edit-plus, and edit-inpaint. The checkpoint class selects which."""

    QWEN_IMAGE_LAYERED = 23
    """Qwen-Image layered. One image becomes a stack of RGBA layers."""

    FLUX2_KLEIN_KV = 24
    """Flux.2 Klein with KV-cached reference images. No guidance scale."""

    WAN = 25
    """Wan 2.1 / 2.2 text, image, first-last-frame, video-to-video, and VACE."""

    WAN_ANIMATE = 26
    """Wan-Animate character animation and replacement."""

    WAN_ANIMATE_2 = 27
    """Wan-Animate-2. A character still plus a driving clip. The checkpoint class selects distilled."""

    QWEN_IMAGE_21 = 28
    """Qwen-Image 2.1 text-to-image and image-conditioned generation."""

    KREA2 = 29
    """Krea 2 text-to-image generation (base and distilled checkpoints)."""

    KANDINSKY5_IMAGE = 30
    """Kandinsky 5.0 Image Lite text-to-image and image editing."""

    HUNYUAN_VIDEO_15 = 31
    """HunyuanVideo 1.5 text-to-video and image-to-video."""

    MOTIF_VIDEO = 32
    """Motif-Video text-to-video and image-to-video."""

    KANDINSKY5_VIDEO = 33
    """Kandinsky 5.0 text-to-video and image-to-video."""

    LTX_VIDEO = 34
    """LTX-Video (0.9.x) text, image, and keyframe to video."""

    HYDIT = 35
    """Hunyuan-DiT 1.x text-to-image with LoRA, ControlNet, and IP-Adapter."""

    HYIMAGE_21 = 36
    """HunyuanImage 2.1 text-to-image."""

    HYIMAGE_21_REFINER = 37
    """HunyuanImage 2.1 refiner (requires an input image)."""

    FLUX3 = 38
    """FLUX.3 Image Klein. Text-to-image and multi-reference edit in one modular pipeline."""

    KANDINSKY6_VIDEO = 39
    """Kandinsky 6.0 text-to-audio-video and image-to-audio-video."""

    MINIMAX_H3 = 40
    """MiniMax-H3 text, keyframe, and omni-reference to video with audio."""

    MINIMAX_H3_IMAGE = 41
    """MiniMax-H3-Image text-to-image and reference-image editing."""


def supported_model_type_strings():
    """
    Return a list of supported ``--model-type`` strings
    """
    return ['sd',
            'pix2pix',
            'sdxl',
            'sdxl-pix2pix',
            'kolors',
            'upscaler-x2',
            'upscaler-x4',
            'if',
            'ifs',
            'ifs-img2img',
            's-cascade',
            'sd3',
            'sd3-pix2pix',
            'flux',
            'flux-fill',
            'flux-kontext',
            'flux2',
            'flux2-klein-kv',
            'z-image',
            'z-image-omni',
            'qwen-image',
            'qwen-image-edit',
            'qwen-image-layered',
            'ltx2',
            'ltx-video',
            'wan',
            'wan-animate',
            'wan-animate-2',
            'qwen-image-21',
            'krea2',
            'kandinsky5-image',
            'kandinsky5-video',
            'hyvideo-15',
            'motif-video',
            'hydit',
            'hyimage-21',
            'hyimage-21-refiner',
            'flux3',
            'kandinsky6-video',
            'minimax-h3-video',
            'minimax-h3-image']


def supported_model_type_enums() -> list[ModelType]:
    """
    Return a list of supported :py:class:`.ModelType` enum values
    """
    return [get_model_type_enum(i) for i in supported_model_type_strings()]


_LTX_RENAMED_MESSAGE = (
    'model type "ltx" was split into "ltx2" (LTX-2 / LTX-2.5) '
    'and "ltx-video" (LTX-Video 0.9.x), use one of those.')


def get_model_type_enum(id_str: ModelType | str) -> ModelType:
    """
    Convert a ``--model-type`` string to its :py:class:`.ModelType` enum value

    :param id_str: ``--model-type`` string

    :raises ValueError: if an invalid string value (name) is passed

    :return: :py:class:`.ModelType`
    """

    if isinstance(id_str, ModelType):
        return id_str

    try:
        return {'sd': ModelType.SD,
                'pix2pix': ModelType.PIX2PIX,
                'sdxl': ModelType.SDXL,
                'kolors': ModelType.KOLORS,
                'if': ModelType.IF,
                'ifs': ModelType.IFS,
                'ifs-img2img': ModelType.IFS_IMG2IMG,
                'sdxl-pix2pix': ModelType.SDXL_PIX2PIX,
                'upscaler-x2': ModelType.UPSCALER_X2,
                'upscaler-x4': ModelType.UPSCALER_X4,
                's-cascade': ModelType.S_CASCADE,
                's-cascade-decoder': ModelType.S_CASCADE_DECODER,
                'sd3': ModelType.SD3,
                'sd3-pix2pix': ModelType.SD3_PIX2PIX,
                'flux': ModelType.FLUX,
                'flux-fill': ModelType.FLUX_FILL,
                'flux-kontext': ModelType.FLUX_KONTEXT,
                'flux2': ModelType.FLUX2,
                'flux2-klein-kv': ModelType.FLUX2_KLEIN_KV,
                'z-image': ModelType.Z_IMAGE,
                'z-image-omni': ModelType.Z_IMAGE_OMNI,
                'qwen-image': ModelType.QWEN_IMAGE,
                'qwen-image-edit': ModelType.QWEN_IMAGE_EDIT,
                'qwen-image-layered': ModelType.QWEN_IMAGE_LAYERED,
                'ltx2': ModelType.LTX2,
                'ltx-video': ModelType.LTX_VIDEO,
                'wan': ModelType.WAN,
                'wan-animate': ModelType.WAN_ANIMATE,
                'wan-animate-2': ModelType.WAN_ANIMATE_2,
                'qwen-image-21': ModelType.QWEN_IMAGE_21,
                'krea2': ModelType.KREA2,
                'kandinsky5-image': ModelType.KANDINSKY5_IMAGE,
                'kandinsky5-video': ModelType.KANDINSKY5_VIDEO,
                'hyvideo-15': ModelType.HUNYUAN_VIDEO_15,
                'motif-video': ModelType.MOTIF_VIDEO,
                'hydit': ModelType.HYDIT,
                'hyimage-21': ModelType.HYIMAGE_21,
                'hyimage-21-refiner': ModelType.HYIMAGE_21_REFINER,
                'flux3': ModelType.FLUX3,
                'kandinsky6-video': ModelType.KANDINSKY6_VIDEO,
                'minimax-h3-video': ModelType.MINIMAX_H3,
                'minimax-h3-image': ModelType.MINIMAX_H3_IMAGE}[id_str.strip().lower()]
    except KeyError:
        if id_str.strip().lower() == 'ltx':
            raise ValueError(_LTX_RENAMED_MESSAGE)
        raise ValueError('invalid ModelType string')


def get_model_type_string(model_type_enum: ModelType) -> str:
    """
    Convert a :py:class:`.ModelType` enum value to its ``--model-type`` string

    :param model_type_enum: :py:class:`.ModelType` value
    :return: ``--model-type`` string
    """

    model_type = get_model_type_enum(model_type_enum)

    return {ModelType.SD: 'sd',
            ModelType.PIX2PIX: 'pix2pix',
            ModelType.SDXL: 'sdxl',
            ModelType.KOLORS: 'kolors',
            ModelType.IF: 'if',
            ModelType.IFS: 'ifs',
            ModelType.IFS_IMG2IMG: 'ifs-img2img',
            ModelType.SDXL_PIX2PIX: 'sdxl-pix2pix',
            ModelType.UPSCALER_X2: 'upscaler-x2',
            ModelType.UPSCALER_X4: 'upscaler-x4',
            ModelType.S_CASCADE: 's-cascade',
            ModelType.S_CASCADE_DECODER: 's-cascade-decoder',
            ModelType.SD3: 'sd3',
            ModelType.SD3_PIX2PIX: 'sd3-pix2pix',
            ModelType.FLUX: 'flux',
            ModelType.FLUX_FILL: 'flux-fill',
            ModelType.FLUX_KONTEXT: 'flux-kontext',
            ModelType.FLUX2: 'flux2',
            ModelType.FLUX2_KLEIN_KV: 'flux2-klein-kv',
            ModelType.Z_IMAGE: 'z-image',
            ModelType.Z_IMAGE_OMNI: 'z-image-omni',
            ModelType.QWEN_IMAGE: 'qwen-image',
            ModelType.QWEN_IMAGE_EDIT: 'qwen-image-edit',
            ModelType.QWEN_IMAGE_LAYERED: 'qwen-image-layered',
            ModelType.LTX2: 'ltx2',
            ModelType.LTX_VIDEO: 'ltx-video',
            ModelType.WAN: 'wan',
            ModelType.WAN_ANIMATE: 'wan-animate',
            ModelType.WAN_ANIMATE_2: 'wan-animate-2',
            ModelType.QWEN_IMAGE_21: 'qwen-image-21',
            ModelType.KREA2: 'krea2',
            ModelType.KANDINSKY5_IMAGE: 'kandinsky5-image',
            ModelType.KANDINSKY5_VIDEO: 'kandinsky5-video',
            ModelType.HUNYUAN_VIDEO_15: 'hyvideo-15',
            ModelType.MOTIF_VIDEO: 'motif-video',
            ModelType.HYDIT: 'hydit',
            ModelType.HYIMAGE_21: 'hyimage-21',
            ModelType.HYIMAGE_21_REFINER: 'hyimage-21-refiner',
            ModelType.FLUX3: 'flux3',
            ModelType.KANDINSKY6_VIDEO: 'kandinsky6-video',
            ModelType.MINIMAX_H3: 'minimax-h3-video',
            ModelType.MINIMAX_H3_IMAGE: 'minimax-h3-image'}[model_type]


def model_type_is_sd(model_type: ModelType | str) -> bool:
    """Stable Diffusion 1.x / 2.x (``--model-type sd``)."""
    return get_model_type_enum(model_type) == ModelType.SD


def model_type_is_pix2pix(model_type: ModelType | str) -> bool:
    """Stable Diffusion pix2pix (``--model-type pix2pix``)."""
    return get_model_type_enum(model_type) == ModelType.PIX2PIX


def model_type_is_sd15_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent an SD1.5 model?

    These model types may also be able to load SD2 checkpoints, specifically: :py:attr:`.ModelType.SD` can.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return (model_type_is_sd(model_type)
            or model_type_is_pix2pix(model_type)
            or model_type_is_upscaler_x2(model_type))


def model_type_is_sd2_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent an SD 2.X compatible model?

    These model types may also be able to load SD1.5 checkpoints, specifically: :py:attr:`.ModelType.SD` can.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return model_type_is_sd(model_type) or model_type_is_upscaler_x4(model_type)


def model_type_is_upscaler_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent an upscaler model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return model_type_is_upscaler_x2(model_type) or model_type_is_upscaler_x4(model_type)


def model_type_is_upscaler_x2(model_type: ModelType | str) -> bool:
    """Stable Diffusion x2 upscaler."""
    return get_model_type_enum(model_type) == ModelType.UPSCALER_X2


def model_type_is_upscaler_x4(model_type: ModelType | str) -> bool:
    """Stable Diffusion x4 upscaler."""
    return get_model_type_enum(model_type) == ModelType.UPSCALER_X4


def model_type_supports_control_lora(model_type: ModelType | str) -> bool:
    """
    Control LoRAs (``--control-loras``) for this model type.

    SD1.5 / SD2, SDXL, and Flux.1. Flux uses a control LoRA on
    ``FluxControlPipeline``. SD and SDXL clone the UNet into a ControlNet
    and load the Stability control LoRA onto that clone.
    """
    return (model_type_is_sd(model_type)
            or model_type_is_sdxl(model_type)
            or model_type_is_flux(model_type))


def model_type_is_sdxl(model_type: ModelType | str) -> bool:
    """Stable Diffusion XL (``--model-type sdxl``)."""
    return get_model_type_enum(model_type) == ModelType.SDXL


def model_type_is_sdxl_pix2pix(model_type: ModelType | str) -> bool:
    """SDXL pix2pix (``--model-type sdxl-pix2pix``)."""
    return get_model_type_enum(model_type) == ModelType.SDXL_PIX2PIX


def model_type_is_sdxl_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent an SDXL model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return model_type_is_sdxl(model_type) or model_type_is_sdxl_pix2pix(model_type)


def model_type_is_kolors(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent a Kolors model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return get_model_type_enum(model_type) == ModelType.KOLORS


def model_type_is_sd3(model_type: ModelType | str) -> bool:
    """Stable Diffusion 3 (``--model-type sd3``)."""
    return get_model_type_enum(model_type) == ModelType.SD3


def model_type_is_sd3_pix2pix(model_type: ModelType | str) -> bool:
    """SD3 pix2pix (``--model-type sd3-pix2pix``)."""
    return get_model_type_enum(model_type) == ModelType.SD3_PIX2PIX


def model_type_is_sd3_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent an SD3 model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return model_type_is_sd3(model_type) or model_type_is_sd3_pix2pix(model_type)


def model_type_is_flux(model_type: ModelType | str) -> bool:
    """Flux.1 (``--model-type flux``)."""
    return get_model_type_enum(model_type) == ModelType.FLUX


def model_type_is_flux_family(model_type: ModelType | str) -> bool:
    """
    Flux.1, Flux.1 Fill, and Flux.1 Kontext.

    ``--model-type flux`` alone is :py:func:`model_type_is_flux`.
    Flux.2 is :py:func:`model_type_is_flux2`, not this function.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return (model_type_is_flux(model_type)
            or model_type_is_flux_fill(model_type)
            or model_type_is_flux_kontext(model_type))


def model_type_is_flux_fill(model_type: ModelType | str) -> bool:
    """Flux.1 Fill."""
    return get_model_type_enum(model_type) == ModelType.FLUX_FILL


def model_type_is_flux_kontext(model_type: ModelType | str) -> bool:
    """Flux.1 Kontext."""
    return get_model_type_enum(model_type) == ModelType.FLUX_KONTEXT


def model_type_is_flux2(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent Flux.2?

    Klein checkpoints stay ``flux2``. The pipeline class name selects Klein.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return get_model_type_enum(model_type) == ModelType.FLUX2


def model_type_is_flux2_klein_kv(model_type: ModelType | str) -> bool:
    """
    Flux.2 Klein KV. Reference images are cached after the first step.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return get_model_type_enum(model_type) == ModelType.FLUX2_KLEIN_KV


def model_type_is_flux3(model_type: ModelType | str) -> bool:
    """FLUX.3 Image Klein."""
    return get_model_type_enum(model_type) == ModelType.FLUX3


def model_type_is_flux2_family(model_type: ModelType | str) -> bool:
    """Flux.2 or Flux.2 Klein KV."""
    return model_type_is_flux2(model_type) or model_type_is_flux2_klein_kv(model_type)


def model_type_is_z_image(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent Z-Image?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return get_model_type_enum(model_type) == ModelType.Z_IMAGE


def model_type_is_z_image_omni(model_type: ModelType | str) -> bool:
    """Z-Image Omni."""
    return get_model_type_enum(model_type) == ModelType.Z_IMAGE_OMNI


def model_type_is_z_image_family(model_type: ModelType | str) -> bool:
    """Z-Image or Z-Image Omni."""
    return model_type_is_z_image(model_type) or model_type_is_z_image_omni(model_type)


def model_type_is_qwen_image(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent Qwen-Image?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return get_model_type_enum(model_type) == ModelType.QWEN_IMAGE


def model_type_is_qwen_image_21(model_type: ModelType | str) -> bool:
    """Qwen-Image 2.1 (separate architecture from the original Qwen-Image)."""
    return get_model_type_enum(model_type) == ModelType.QWEN_IMAGE_21


def model_type_is_krea2(model_type: ModelType | str) -> bool:
    """Krea 2 image-generation pipelines."""
    return get_model_type_enum(model_type) == ModelType.KREA2


def model_type_is_hydit(model_type: ModelType | str) -> bool:
    """Hunyuan-DiT 1.x."""
    return get_model_type_enum(model_type) == ModelType.HYDIT


def model_type_is_hyimage_21(model_type: ModelType | str) -> bool:
    """HunyuanImage 2.1 text-to-image."""
    return get_model_type_enum(model_type) == ModelType.HYIMAGE_21


def model_type_is_hyimage_21_refiner(model_type: ModelType | str) -> bool:
    """HunyuanImage 2.1 refiner."""
    return get_model_type_enum(model_type) == ModelType.HYIMAGE_21_REFINER


def model_type_is_hyimage_21_family(model_type: ModelType | str) -> bool:
    """HunyuanImage 2.1 base or refiner."""
    return model_type_is_hyimage_21(model_type) or model_type_is_hyimage_21_refiner(model_type)


def model_type_is_kandinsky5_image(model_type: ModelType | str) -> bool:
    """Kandinsky 5 image-generation and editing pipelines."""
    return get_model_type_enum(model_type) == ModelType.KANDINSKY5_IMAGE


def model_type_is_kandinsky5_video(model_type: ModelType | str) -> bool:
    """Kandinsky 5 text-to-video and image-to-video."""
    return get_model_type_enum(model_type) == ModelType.KANDINSKY5_VIDEO


def model_type_is_kandinsky6_video(model_type: ModelType | str) -> bool:
    """Kandinsky 6.0 text-to-audio-video and image-to-audio-video."""
    return get_model_type_enum(model_type) == ModelType.KANDINSKY6_VIDEO


def model_type_is_minimax_h3(model_type: ModelType | str) -> bool:
    """MiniMax-H3 video and audio (``--model-type minimax-h3-video``)."""
    return get_model_type_enum(model_type) == ModelType.MINIMAX_H3


def model_type_is_minimax_h3_image(model_type: ModelType | str) -> bool:
    """MiniMax-H3-Image (``--model-type minimax-h3-image``)."""
    return get_model_type_enum(model_type) == ModelType.MINIMAX_H3_IMAGE


def model_type_is_kandinsky5_family(model_type: ModelType | str) -> bool:
    """Kandinsky 5 image or video."""
    return (model_type_is_kandinsky5_image(model_type)
            or model_type_is_kandinsky5_video(model_type))


def model_type_is_qwen_image_edit(model_type: ModelType | str) -> bool:
    """Qwen-Image edit, edit-plus, or edit-inpaint."""
    return get_model_type_enum(model_type) == ModelType.QWEN_IMAGE_EDIT


def model_type_is_qwen_image_layered(model_type: ModelType | str) -> bool:
    """Qwen-Image layered."""
    return get_model_type_enum(model_type) == ModelType.QWEN_IMAGE_LAYERED


def model_type_is_qwen_image_family(model_type: ModelType | str) -> bool:
    """The original Qwen-Image, edit, and layered pipelines."""
    return (model_type_is_qwen_image(model_type)
            or model_type_is_qwen_image_edit(model_type)
            or model_type_is_qwen_image_layered(model_type))


def model_type_image_is_condition(model_type: ModelType | str) -> bool:
    """
    An ``--image-seeds`` value with no mask is a condition image, not img2img.

    There is no strength. Flux.2 references, Klein KV, FLUX.3, Z-Image Omni,
    Qwen edit, Qwen layered, Qwen-Image 2.1, Kandinsky 5 image editing, and
    MiniMax-H3-Image work this way.
    The HunyuanImage refiner is included so its required seed has no strength
    either. The pipeline call receives that seed as ``image``.
    ``--adetailer-detectors`` is the exception: that seed is the image being
    inpainted.
    """
    return (model_type_is_flux2(model_type)
            or model_type_is_flux2_klein_kv(model_type)
            or model_type_is_z_image_omni(model_type)
            or model_type_is_qwen_image_edit(model_type)
            or model_type_is_qwen_image_layered(model_type)
            or model_type_is_qwen_image_21(model_type)
            or model_type_is_kandinsky5_image(model_type)
            or model_type_is_hyimage_21_refiner(model_type)
            or model_type_is_flux3(model_type)
            or model_type_is_minimax_h3_image(model_type))


def model_type_seed_images_may_differ(model_type: ModelType | str) -> bool:
    """Several images in one seed are independent references, not one canvas.

    Stable Cascade, Qwen edit, Qwen-Image 2.1, Flux.2, FLUX.3, and
    MiniMax-H3-Image accept images of different sizes in one seed.
    An img2img batch still has to match.
    """
    return (model_type_is_s_cascade_family(model_type)
            or model_type_is_qwen_image_edit(model_type)
            or model_type_is_qwen_image_21(model_type)
            or model_type_is_flux2_family(model_type)
            or model_type_is_flux3(model_type)
            or model_type_is_minimax_h3_image(model_type))


ADETAILER_NO_INPAINT = (
    'Full Flux.2, Flux.2 Klein KV, Z-Image Omni, Qwen-Image Layered, and Qwen edit-plus '
    'have no inpaint pipeline.'
)


def model_type_supports_adetailer(model_type: ModelType | str) -> bool:
    """
    True when adetailer may load an inpaint pipeline for this model type.

    ``flux2`` is included because Klein has an inpaint pipeline. A full Flux.2
    checkpoint is rejected later, once ``model_index.json`` is known.
    """
    return _model_type_supported(model_type, ADETAILER_INPAINT_MODEL_TYPES)


def model_type_is_flow_image_family(model_type: ModelType | str) -> bool:
    """
    Flow-matching image transformers: Flux.2, FLUX.3, Z-Image, Qwen-Image,
    Qwen-Image 2.1, Krea 2, Kandinsky 5, HunyuanImage 2.1, and MiniMax-H3-Image.

    Pixel size snaps to 32 for Qwen-Image 2.1, HunyuanImage 2.1, and
    MiniMax-H3-Image, and to 16 for the others.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return (model_type_is_flux2_family(model_type)
            or model_type_is_z_image_family(model_type)
            or model_type_is_qwen_image_family(model_type)
            or model_type_is_qwen_image_21(model_type)
            or model_type_is_krea2(model_type)
            or model_type_is_kandinsky5_image(model_type)
            or model_type_is_hyimage_21_family(model_type)
            or model_type_is_flux3(model_type)
            or model_type_is_minimax_h3_image(model_type))


def model_type_is_ltx2(model_type: ModelType | str) -> bool:
    """LTX-2 or LTX-2.5."""
    return get_model_type_enum(model_type) == ModelType.LTX2


def model_type_is_ltx_video(model_type: ModelType | str) -> bool:
    """LTX-Video 0.9.x."""
    return get_model_type_enum(model_type) == ModelType.LTX_VIDEO


def model_type_is_wan(model_type: ModelType | str) -> bool:
    """Wan 2.1 or Wan 2.2."""
    return get_model_type_enum(model_type) == ModelType.WAN


def model_type_is_wan_animate(model_type: ModelType | str) -> bool:
    """Wan-Animate."""
    return get_model_type_enum(model_type) == ModelType.WAN_ANIMATE


def model_type_is_wan_animate_2(model_type: ModelType | str) -> bool:
    """Wan-Animate-2."""
    return get_model_type_enum(model_type) == ModelType.WAN_ANIMATE_2


def model_type_is_hyvideo_15(model_type: ModelType | str) -> bool:
    """HunyuanVideo 1.5."""
    return get_model_type_enum(model_type) == ModelType.HUNYUAN_VIDEO_15


def model_type_is_motif_video(model_type: ModelType | str) -> bool:
    """Motif-Video."""
    return get_model_type_enum(model_type) == ModelType.MOTIF_VIDEO


def model_type_is_video_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value generate a video clip
    in one pipeline call?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return (model_type_is_ltx_family(model_type)
            or model_type_is_wan_family(model_type)
            or model_type_is_hyvideo_15(model_type)
            or model_type_is_motif_video(model_type)
            or model_type_is_kandinsky5_video(model_type)
            or model_type_is_kandinsky6_video(model_type)
            or model_type_is_minimax_h3(model_type))


def model_type_is_ltx_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent
    LTX-2 / LTX-2.5 or LTX-Video?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return model_type_is_ltx2(model_type) or model_type_is_ltx_video(model_type)


def model_type_is_wan_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent
    Wan, Wan-Animate, or Wan-Animate-2?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return (model_type_is_wan(model_type)
            or model_type_is_wan_animate(model_type)
            or model_type_is_wan_animate_2(model_type))


def model_type_uses_wan_vae(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value use the
    Wan VAE (``AutoencoderKLWan``)? That is the Wan family and Motif-Video.

    The Wan VAE is fragile in bfloat16, so these model types keep it in float32.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return model_type_is_wan_family(model_type) or model_type_is_motif_video(model_type)


def _model_type_names(*model_types: ModelType) -> tuple[str, ...]:
    return tuple(get_model_type_string(item) for item in model_types)


def _model_type_supported(model_type: ModelType | str, supported: tuple[str, ...]) -> bool:
    return get_model_type_string(model_type) in supported


ADETAILER_INPAINT_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD,
    ModelType.SDXL,
    ModelType.KOLORS,
    ModelType.SD3,
    ModelType.FLUX,
    ModelType.FLUX_FILL,
    ModelType.FLUX2,
    ModelType.Z_IMAGE,
    ModelType.QWEN_IMAGE,
    ModelType.QWEN_IMAGE_EDIT,
)
"""Model types supported by adetailer inpaint."""


TEA_CACHE_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.FLUX,
    ModelType.FLUX_FILL,
    ModelType.FLUX_KONTEXT,
)
"""``--model-type`` values that accept TeaCache."""


def model_type_supports_tea_cache(model_type: ModelType | str) -> bool:
    """
    TeaCache can replace this Flux.1 transformer's forward.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, TEA_CACHE_MODEL_TYPES)


REGIONE_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.FLUX_KONTEXT,
    ModelType.QWEN_IMAGE_EDIT,
)
"""``--model-type`` values that accept RegionE."""


def model_type_supports_regione(model_type: ModelType | str) -> bool:
    """
    RegionE can accelerate instruction-based image editing on this model type.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, REGIONE_MODEL_TYPES)


DEEP_CACHE_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD,
    ModelType.PIX2PIX,
    ModelType.SDXL,
    ModelType.SDXL_PIX2PIX,
    ModelType.KOLORS,
    ModelType.UPSCALER_X4,
)
"""``--model-type`` values that accept DeepCache."""


CACHE_DIT_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD3,
    ModelType.SD3_PIX2PIX,
    ModelType.FLUX,
    ModelType.FLUX_FILL,
    ModelType.FLUX_KONTEXT,
    ModelType.FLUX2,
    ModelType.FLUX2_KLEIN_KV,
    ModelType.FLUX3,
    ModelType.Z_IMAGE,
    ModelType.Z_IMAGE_OMNI,
    ModelType.QWEN_IMAGE,
    ModelType.QWEN_IMAGE_EDIT,
    ModelType.QWEN_IMAGE_LAYERED,
    ModelType.KREA2,
    ModelType.KANDINSKY5_IMAGE,
    ModelType.LTX2,
    ModelType.LTX_VIDEO,
    ModelType.WAN,
    ModelType.WAN_ANIMATE,
    ModelType.WAN_ANIMATE_2,
    ModelType.HUNYUAN_VIDEO_15,
    ModelType.KANDINSKY5_VIDEO,
    ModelType.KANDINSKY6_VIDEO,
    ModelType.MINIMAX_H3,
    ModelType.MINIMAX_H3_IMAGE,
)
"""``--model-type`` values with Cache-DiT adapters."""


def model_type_supports_deep_cache(model_type: ModelType | str) -> bool:
    """
    DeepCache can cache this UNet's middle blocks.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, DEEP_CACHE_MODEL_TYPES)


HI_DIFFUSION_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD,
    ModelType.SDXL,
    ModelType.KOLORS,
)
"""``--model-type`` values that accept HiDiffusion."""


def model_type_supports_hi_diffusion(model_type: ModelType | str) -> bool:
    """
    HiDiffusion can patch this UNet.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, HI_DIFFUSION_MODEL_TYPES)


SADA_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD,
    ModelType.SDXL,
    ModelType.KOLORS,
    ModelType.FLUX,
    ModelType.FLUX_FILL,
    ModelType.FLUX_KONTEXT,
)
"""``--model-type`` values that accept SADA."""


def model_type_supports_sada(model_type: ModelType | str) -> bool:
    """
    SADA can accelerate this denoiser.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, SADA_MODEL_TYPES)


RAS_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD3,
    ModelType.SD3_PIX2PIX,
)
"""``--model-type`` values that accept RAS."""


def model_type_supports_ras(model_type: ModelType | str) -> bool:
    """
    RAS can sample this SD3 transformer.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, RAS_MODEL_TYPES)


FREEU_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD,
    ModelType.PIX2PIX,
    ModelType.SDXL,
    ModelType.SDXL_PIX2PIX,
    ModelType.KOLORS,
    ModelType.UPSCALER_X2,
    ModelType.UPSCALER_X4,
)
"""``--model-type`` values that accept FreeU."""


def model_type_supports_freeu(model_type: ModelType | str) -> bool:
    """
    FreeU can scale this UNet's skip and backbone features.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, FREEU_MODEL_TYPES)


PIPELINE_PROMPT_ENHANCE_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.FLUX2,
    ModelType.FLUX2_KLEIN_KV,
    ModelType.FLUX3,
    ModelType.Z_IMAGE,
    ModelType.Z_IMAGE_OMNI,
    ModelType.QWEN_IMAGE,
    ModelType.QWEN_IMAGE_EDIT,
    ModelType.QWEN_IMAGE_LAYERED,
    ModelType.QWEN_IMAGE_21,
    ModelType.HYIMAGE_21,
    ModelType.HYIMAGE_21_REFINER,
    ModelType.KANDINSKY5_IMAGE,
    ModelType.KANDINSKY5_VIDEO,
    ModelType.KANDINSKY6_VIDEO,
    ModelType.MINIMAX_H3,
    ModelType.MINIMAX_H3_IMAGE,
    ModelType.KREA2,
    ModelType.LTX2,
)
"""``--model-type`` values that accept ``--pipeline-prompt-enhance``."""


def model_type_supports_pipeline_prompt_enhance(model_type: ModelType | str) -> bool:
    """
    ``--pipeline-prompt-enhance`` can rewrite the prompt for this model type.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, PIPELINE_PROMPT_ENHANCE_MODEL_TYPES)


PAG_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD,
    ModelType.SDXL,
    ModelType.KOLORS,
    ModelType.SD3,
)
"""``--model-type`` values that accept perturbed attention guidance."""


def model_type_supports_pag(model_type: ModelType | str) -> bool:
    """
    Perturbed attention guidance can be applied to this denoiser.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, PAG_MODEL_TYPES)


SPECTRUM_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.SD3,
    ModelType.SD3_PIX2PIX,
    ModelType.SDXL,
    ModelType.SDXL_PIX2PIX,
    ModelType.KOLORS,
    ModelType.FLUX,
    ModelType.FLUX_FILL,
    ModelType.FLUX_KONTEXT,
    ModelType.FLUX2,
    ModelType.FLUX2_KLEIN_KV,
    ModelType.Z_IMAGE,
    ModelType.Z_IMAGE_OMNI,
    ModelType.QWEN_IMAGE,
    ModelType.QWEN_IMAGE_EDIT,
    ModelType.QWEN_IMAGE_LAYERED,
    ModelType.QWEN_IMAGE_21,
    ModelType.KREA2,
    ModelType.KANDINSKY5_IMAGE,
    ModelType.KANDINSKY5_VIDEO,
    ModelType.FLUX3,
    ModelType.KANDINSKY6_VIDEO,
    ModelType.MINIMAX_H3,
    ModelType.MINIMAX_H3_IMAGE,
    ModelType.WAN,
    ModelType.WAN_ANIMATE,
    ModelType.WAN_ANIMATE_2,
    ModelType.HUNYUAN_VIDEO_15,
    ModelType.MOTIF_VIDEO,
    ModelType.HYIMAGE_21,
    ModelType.HYIMAGE_21_REFINER,
)
"""``--model-type`` values that accept Spectrum."""


def model_type_supports_spectrum(model_type: ModelType | str) -> bool:
    """
    Spectrum can forecast this denoiser's transformer blocks, or an SDXL or
    Kolors UNet's up-block output.

    MiniMax-H3 forecasts the packed sequence after the last block. The output
    heads still run on that step. Stable Diffusion 1 and 2 stay on DeepCache.
    LTX is not covered.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, SPECTRUM_MODEL_TYPES)


DYPE_MODEL_TYPES: tuple[str, ...] = _model_type_names(
    ModelType.FLUX,
    ModelType.FLUX_FILL,
    ModelType.FLUX_KONTEXT,
    ModelType.FLUX2,
    ModelType.FLUX2_KLEIN_KV,
    ModelType.FLUX3,
    ModelType.QWEN_IMAGE,
    ModelType.QWEN_IMAGE_EDIT,
    ModelType.QWEN_IMAGE_LAYERED,
    ModelType.KREA2,
    ModelType.Z_IMAGE,
    ModelType.Z_IMAGE_OMNI,
    ModelType.WAN,
    ModelType.WAN_ANIMATE,
    ModelType.WAN_ANIMATE_2,
    ModelType.HUNYUAN_VIDEO_15,
    ModelType.MOTIF_VIDEO,
    ModelType.KANDINSKY6_VIDEO,
)
"""``--model-type`` values that accept DyPE."""


def model_type_supports_dype(model_type: ModelType | str) -> bool:
    """
    DyPE can scale this transformer's spatial RoPE.

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return _model_type_supported(model_type, DYPE_MODEL_TYPES)


def model_type_is_s_cascade(model_type: ModelType | str) -> bool:
    """Stable Cascade prior (``--model-type s-cascade``)."""
    return get_model_type_enum(model_type) == ModelType.S_CASCADE


def model_type_is_s_cascade_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent a Stable Cascade related model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return model_type_is_s_cascade(model_type) or model_type_is_s_cascade_decoder(model_type)


def model_type_is_s_cascade_decoder(model_type: ModelType | str) -> bool:
    """Stable Cascade decoder. This is not a primary ``--model-type``."""
    return get_model_type_enum(model_type) == ModelType.S_CASCADE_DECODER


def model_type_is_pix2pix_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent a pix2pix type model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return (model_type_is_pix2pix(model_type)
            or model_type_is_sdxl_pix2pix(model_type)
            or model_type_is_sd3_pix2pix(model_type))


def model_type_is_floyd_if(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent a floyd "if" type model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return get_model_type_enum(model_type) == ModelType.IF


def model_type_is_ifs(model_type: ModelType | str) -> bool:
    """Deep Floyd IF stage 2 (``--model-type ifs``)."""
    return get_model_type_enum(model_type) == ModelType.IFS


def model_type_is_ifs_img2img(model_type: ModelType | str) -> bool:
    """Deep Floyd IF stage 2 img2img (``--model-type ifs-img2img``)."""
    return get_model_type_enum(model_type) == ModelType.IFS_IMG2IMG


def model_type_is_floyd_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent a floyd "if" or "ifs" type model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return (model_type_is_floyd_if(model_type)
            or model_type_is_ifs(model_type)
            or model_type_is_ifs_img2img(model_type))


def model_type_is_floyd_ifs_family(model_type: ModelType | str) -> bool:
    """
    Does a ``--model-type`` string or :py:class:`.ModelType` enum value represent a floyd "ifs" type model?

    :param model_type: ``--model-type`` string or :py:class:`.ModelType` enum value
    :return: bool
    """
    return model_type_is_ifs(model_type) or model_type_is_ifs_img2img(model_type)


def get_torch_dtype(dtype: DataType | torch.dtype | str | None) -> torch.dtype | None:
    """
    Return a :py:class:`torch.dtype` datatype from a :py:class:`.DataType` value, or a string,
    or a :py:class:`torch.dtype` datatype itself.

    Passing ``None`` results in ``None`` being returned.

    Passing 'auto' or :py:attr:`DataType.AUTO` results in ``None`` being returned.

    :param dtype: :py:class:`.DataType`, string, :py:class:`torch.dtype`, None

    :raises ValueError: if an invalid string value (name) is passed

    :return: :py:class:`torch.dtype`
    """

    if dtype is None:
        return None

    if isinstance(dtype, torch.dtype):
        return dtype

    if isinstance(dtype, DataType):
        dtype = get_data_type_string(dtype)

    try:
        return {'bfloat16': torch.bfloat16,
                'float16': torch.float16,
                'float32': torch.float32,
                'float64': torch.float64,
                'auto': None}[dtype.lower()]
    except KeyError:
        raise ValueError('invalid DataType string')


__all__ = _types.module_all()
