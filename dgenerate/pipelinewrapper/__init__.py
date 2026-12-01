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
huggingface diffusers pipeline wrapper / driver interface.

All functionality needed from the diffusers library is behind this interface.
"""

import dgenerate.pipelinewrapper.constants
import dgenerate.types as _types
# Enums
from .enums import (
    ModelType,
    DataType,
    model_type_is_sd3_family,
    model_type_is_sdxl_family,
    model_type_is_floyd_if,
    model_type_is_pix2pix_family,
    model_type_is_upscaler_family,
    model_type_is_floyd_ifs_family,
    model_type_is_floyd_family,
    model_type_is_s_cascade_family,
    PipelineType,
    get_model_type_enum,
    get_torch_dtype,
    get_data_type_enum,
    supported_data_type_enums,
    get_data_type_string,
    supported_data_type_strings,
    get_model_type_string,
    supported_model_type_enums,
    get_pipeline_type_string,
    get_pipeline_type_enum,
    supported_model_type_strings,
    model_type_is_flux,
    model_type_is_flux_family,
    model_type_is_flux_fill,
    model_type_is_flux_kontext,
    model_type_is_flux2,
    model_type_is_flux2_klein_kv,
    model_type_is_flux2_family,
    model_type_is_flux3,
    model_type_is_z_image,
    model_type_is_z_image_omni,
    model_type_is_z_image_family,
    model_type_is_qwen_image,
    model_type_is_qwen_image_edit,
    model_type_is_qwen_image_layered,
    model_type_is_qwen_image_family,
    model_type_is_qwen_image_21,
    model_type_is_krea2,
    model_type_is_hydit,
    model_type_is_hyimage_21,
    model_type_is_hyimage_21_refiner,
    model_type_is_hyimage_21_family,
    model_type_is_kandinsky5_image,
    model_type_is_kandinsky5_video,
    model_type_is_kandinsky5_family,
    model_type_is_kandinsky6_video,
    model_type_is_minimax_h3,
    model_type_is_minimax_h3_image,
    model_type_image_is_condition,
    model_type_seed_images_may_differ,
    model_type_supports_adetailer,
    ADETAILER_INPAINT_MODEL_TYPES,
    ADETAILER_NO_INPAINT,
    model_type_is_flow_image_family,
    model_type_is_kolors,
    model_type_is_video_family,
    model_type_is_ltx2,
    model_type_is_ltx_video,
    model_type_is_ltx_family,
    model_type_is_wan,
    model_type_is_wan_animate,
    model_type_is_wan_animate_2,
    model_type_is_wan_family,
    model_type_is_hyvideo_15,
    model_type_is_motif_video,
    model_type_uses_wan_vae,
    model_type_supports_tea_cache,
    TEA_CACHE_MODEL_TYPES,
    model_type_supports_regione,
    REGIONE_MODEL_TYPES,
    model_type_supports_deep_cache,
    DEEP_CACHE_MODEL_TYPES,
    CACHE_DIT_MODEL_TYPES,
    model_type_supports_hi_diffusion,
    HI_DIFFUSION_MODEL_TYPES,
    model_type_supports_sada,
    SADA_MODEL_TYPES,
    model_type_supports_ras,
    RAS_MODEL_TYPES,
    model_type_supports_freeu,
    FREEU_MODEL_TYPES,
    model_type_supports_pipeline_prompt_enhance,
    PIPELINE_PROMPT_ENHANCE_MODEL_TYPES,
    model_type_supports_pag,
    PAG_MODEL_TYPES,
    model_type_supports_spectrum,
    SPECTRUM_MODEL_TYPES,
    model_type_supports_dype,
    DYPE_MODEL_TYPES,
    model_type_is_sd,
    model_type_is_pix2pix,
    model_type_is_sd2_family,
    model_type_is_sd15_family,
    model_type_is_sdxl,
    model_type_is_sdxl_pix2pix,
    model_type_is_sd3,
    model_type_is_sd3_pix2pix,
    model_type_is_upscaler_x2,
    model_type_is_upscaler_x4,
    model_type_is_s_cascade,
    model_type_is_s_cascade_decoder,
    model_type_is_ifs,
    model_type_is_ifs_img2img,
)
from .help import (
    text_encoder_help,
    text_encoder_is_help,
    scheduler_is_help,
    scheduler_is_help_args,
    get_scheduler_help,
)
# Pipelines
from .pipelines import (
    InvalidModelFileError,
    PipelineFactory,
    PipelineCreationResult,
    PipelineCreationResult,
    set_vae_tiling_and_slicing,
    get_pipeline_class,
    create_pipeline,
    estimate_pipeline_cache_footprint,
    UnsupportedPipelineConfigError,
    get_pipeline_modules,
    is_model_cpu_offload_enabled,
    is_sequential_cpu_offload_enabled,
    is_group_offload_enabled,
    call_pipeline,
    qwen_image_call_guidance,
    get_torch_device,
    pipeline_to,
    enable_sequential_cpu_offload,
    enable_model_cpu_offload,
    enable_group_offload,
    get_torch_device_string,
    get_last_called_pipeline,
    destroy_last_called_pipeline,
    TORCH_COMPILE_MAP_NAMES,
    normalize_torch_compile,
    torch_compile_enabled,
    torch_compile_module_names,
)

from .schedulers import (
    SchedulerLoadError,
    SchedulerArgumentError,
    InvalidSchedulerNameError,
    get_compatible_schedulers,
    compatible_scheduler_names,
    default_scheduler_name,
    model_type_accepts_custom_sigmas,
    scheduler_accepts_custom_sigmas,
    reference_noise_config,
    reference_flow_shift,
    get_scheduler_uri_schema,
    load_scheduler
)

# URI Errors and Types
from .uris import (
    # General Model URI Errors
    InvalidModelUriError,
    ModelUriLoadError,

    # LoRA
    LoRAUri,
    InvalidLoRAUriError,
    LoRAUriLoadError,

    # Textual Inversion
    TextualInversionUri,
    InvalidTextualInversionUriError,
    TextualInversionUriLoadError,

    # SDXL Refiner
    SDXLRefinerUri,
    InvalidSDXLRefinerUriError,

    # ControlNet
    ControlNetUri,
    InvalidControlNetUriError,
    ControlNetUriLoadError,
    FluxControlNetUnionUriModes,
    SDXLControlNetUnionUriModes,

    # VAE
    VAEUri,
    InvalidVaeUriError,
    VAEUriLoadError,

    # UNet
    UNetUri,
    InvalidUNetUriError,
    UNetUriLoadError,

    # Transformer
    TransformerUri,
    TransformerUriLoadError,
    InvalidTransformerUriError,

    # Prompt Upsampler
    PromptUpsamplerUri,
    LoadedPromptUpsampler,
    PromptUpsamplerUriLoadError,
    InvalidPromptUpsamplerUriError,

    # Image Encoder
    ImageEncoderUri,
    InvalidImageEncoderUriError,
    ImageEncoderUriLoadError,

    # IP Adapter
    IPAdapterUri,
    InvalidIPAdapterUriError,
    IPAdapterUriLoadError,

    # T2I Adapter
    T2IAdapterUri,
    InvalidT2IAdapterUriError,
    T2IAdapterUriLoadError,

    # Text Encoder
    TextEncoderUri,
    InvalidTextEncoderUriError,
    TextEncoderUriLoadError,

    # SCascade Decoder
    SCascadeDecoderUri,
    InvalidSCascadeDecoderUriError,

    # LTX Latent Upsampler
    LTXLatentUpsamplerUri,
    InvalidLTXLatentUpsamplerUriError,

    # LTX Diffusion Decoder
    LTXDiffusionDecoderUri,
    InvalidLTXDiffusionDecoderUriError,

    # Quantizer URIs
    BNBQuantizerUri,
    InvalidBNBQuantizerUriError,
    SDNQQuantizerUri,
    InvalidSDNQQuantizerUriError,

    # Adetailer
    AdetailerDetectorUri,
    InvalidAdetailerDetectorUriError,
    AdetailerDetectorUriLoadError,

    uri_hash_with_parser,
    uri_list_hash_with_parser,
    get_uri_accepted_args_schema,
    get_quantizer_uri_class,
    get_uri_help,
    get_uri_names,
    quantizer_help,
    UnknownQuantizerName
)

# Generation previews
from .preview import (
    Preview,
    PreviewCallback,
    PreviewWindow,
    push_preview,
    pop_preview,
    preview_context,
    preview_active,
    preview_window,
)

# Wrapper
from .arguments import GenerationArguments
from .wrapper import (
    GenerationResult,
    PipelineWrapper,
    GenerationArgumentsHelpException,
    model_type_uses_flow_default_sigmas
)

__all__ = _types.module_all()
