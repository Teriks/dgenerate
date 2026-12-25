import inspect
import json
import os
import tempfile
import types
import unittest
from unittest.mock import patch

import diffusers

import dgenerate.arguments as _arguments
import dgenerate.mediainput as _mediainput
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.pipelinewrapper.pipelines as _pipelines
import dgenerate.pipelinewrapper.sdnqload as _sdnqload
import dgenerate.renderloopconfig as _renderloopconfig


# Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32 transformer/quantization_config.json
# from the SDNQ release that issue 84 depends on. sdnq.load_sdnq_model reads this file.
_Z_IMAGE_TURBO_SDNQ_UINT4 = {
    "add_skip_keys": False,
    "dequantize_fp32": False,
    "group_size": 0,
    "is_integer": True,
    "is_training": False,
    "modules_dtype_dict": {},
    "modules_to_not_convert": [
        "all_x_embedder",
        "cap_embedder",
        "all_final_layer",
        "t_embedder",
        "layers.0.adaLN_modulation.0.weight",
    ],
    "non_blocking": False,
    "quant_conv": False,
    "quant_method": "sdnq",
    "quantization_device": None,
    "quantized_matmul_dtype": None,
    "return_device": None,
    "svd_rank": 32,
    "svd_steps": 8,
    "use_grad_ckpt": True,
    "use_quantized_matmul": False,
    "use_quantized_matmul_conv": False,
    "use_static_quantization": True,
    "use_stochastic_rounding": False,
    "use_svd": True,
    "weights_dtype": "uint4",
}


def _config(**values):
    config = _renderloopconfig.RenderLoopConfig()
    for name, value in values.items():
        setattr(config, name, value)
    return config


class TestFlowImagePipelines(unittest.TestCase):
    def test_default_skips_the_lora_component_cache_until_disk_fuse(self):
        class Pipeline:
            _lora_loadable_modules = [
                'unet', 'text_encoder', 'text_encoder_2', 'lora_only']

        repo, skip, fused, fuse_first = _pipelines._components_cached_before_quantization(
            Pipeline, _pipelinewrapper.ModelType.SDXL, 'org/sdxl',
            ['org/lora'], ['org/control'], False, set(), None)
        self.assertEqual(repo, [])
        self.assertTrue(skip)
        self.assertTrue(fused)
        self.assertFalse(fuse_first)

        single, skip, _, fuse_first = _pipelines._components_cached_before_quantization(
            Pipeline, _pipelinewrapper.ModelType.SDXL, 'model.safetensors',
            ['org/lora'], ['org/control'], False, set(), None)
        self.assertFalse(fuse_first)
        self.assertFalse(skip)
        self.assertNotIn('lora_only', single)
        self.assertEqual(single, _pipelines._get_quantizable_components(
            _pipelinewrapper.ModelType.SDXL))

        fused_components, _, _, fuse_first = _pipelines._components_cached_before_quantization(
            Pipeline, _pipelinewrapper.ModelType.SDXL, 'model.safetensors',
            ['org/lora'], ['org/control'], True, set(), None)
        self.assertTrue(fuse_first)
        self.assertIn('lora_only', fused_components)
        self.assertIn('unet', fused_components)

    def test_new_image_models_plan_transformer_lora_quantization_preflight(self):
        for pipeline_class, model_type in (
                (diffusers.QwenImage21Pipeline, _pipelinewrapper.ModelType.QWEN_IMAGE_21),
                (diffusers.Krea2Pipeline, _pipelinewrapper.ModelType.KREA2),
                (diffusers.Kandinsky5T2IPipeline, _pipelinewrapper.ModelType.KANDINSKY5_IMAGE)):
            components = _pipelines._get_affected_components_for_lora(pipeline_class)
            self.assertIn('transformer', components, pipeline_class.__name__)
            self.assertIn('transformer', _pipelines._get_quantizable_components(
                model_type))

    def test_cache_dit_rejected_without_block_adapter(self):
        for model_type in (_pipelinewrapper.ModelType.QWEN_IMAGE_21,
                           _pipelinewrapper.ModelType.MOTIF_VIDEO):
            with self.subTest(model_type=model_type):
                with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
                    _config(model_path='org/model', model_type=model_type,
                            cache_dit=True).check()
        for model_type in (_pipelinewrapper.ModelType.KREA2,
                           _pipelinewrapper.ModelType.KANDINSKY5_IMAGE,
                           _pipelinewrapper.ModelType.FLUX3,
                           _pipelinewrapper.ModelType.KANDINSKY6_VIDEO):
            with self.subTest(model_type=model_type):
                _config(model_path='org/model', model_type=model_type,
                        cache_dit=True).check()

    def test_cache_dit_custom_adapters_for_flux3_and_kandinsky6(self):
        import torch

        import cache_dit
        from diffusers.models.transformers.transformer_flux3 import Flux3SingleTransformerBlock

        self.assertIn('flux3', _pipelinewrapper.CACHE_DIT_MODEL_TYPES)
        self.assertIn('kandinsky6-video', _pipelinewrapper.CACHE_DIT_MODEL_TYPES)

        class Flux3Transformer2DModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.single_transformer_blocks = torch.nn.ModuleList([
                    Flux3SingleTransformerBlock(
                        dim=32, num_attention_heads=2, attention_head_dim=16)])

            def forward(self, hidden_states, encoder_hidden_states, timestep,
                        img_ids, txt_ids, image_cond_hidden_states=None,
                        image_cond_ids=None, target_timestep=None,
                        attention_kwargs=None, return_dict=True):
                return hidden_states

        class Guider:
            num_conditions = 2

        flux3 = types.SimpleNamespace(
            transformer=Flux3Transformer2DModel(),
            guider=Guider())
        flux3_adapter = _pipelines._cache_dit_custom_block_adapter(cache_dit, flux3)
        self.assertIs(flux3_adapter.forward_pattern, cache_dit.ForwardPattern.Pattern_1)
        self.assertTrue(flux3_adapter.has_separate_cfg)
        flux3.guider = None
        self.assertFalse(
            _pipelines._cache_dit_custom_block_adapter(cache_dit, flux3).has_separate_cfg)

        class KandinskyBlock(torch.nn.Module):
            def forward(self, vis, aud, text_v, text_a, time_embed,
                        vis_rope, aud_rope, attn_mask=None):
                return vis, aud

        class Kandinsky6Transformer3DModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visual_transformer_blocks = torch.nn.ModuleList([KandinskyBlock()])

        class PiflowScheduler:
            pass

        kandinsky = types.SimpleNamespace(
            transformer=Kandinsky6Transformer3DModel(),
            scheduler=PiflowScheduler())
        distilled = _pipelines._cache_dit_custom_block_adapter(cache_dit, kandinsky)
        self.assertIs(distilled.forward_pattern, cache_dit.ForwardPattern.Pattern_0)
        self.assertFalse(distilled.has_separate_cfg)
        self.assertEqual(distilled.blocks_name, 'visual_transformer_blocks')
        guided = _pipelines._cache_dit_custom_block_adapter(
            cache_dit, kandinsky, guidance_scale=5.0)
        self.assertTrue(guided.has_separate_cfg)
        self.assertFalse(_pipelines._cache_dit_custom_block_adapter(
            cache_dit, kandinsky, guidance_scale=1.0).has_separate_cfg)

        class _Flux3Pipe:
            def __call__(self, *args, **kwargs):
                return None

        pipe = _Flux3Pipe()
        pipe.transformer = Flux3Transformer2DModel()
        pipe.guider = Guider()
        adapter = _pipelines._cache_dit_custom_block_adapter(cache_dit, pipe)
        cache_dit.enable_cache(adapter)
        _pipelines._preserve_cache_dit_forward_signatures(pipe)
        self.assertIn(
            'img_ids', inspect.signature(pipe.transformer.forward).parameters)

    def test_enum_parsing(self):
        self.assertEqual(_pipelinewrapper.get_model_type_enum('flux2'), _pipelinewrapper.ModelType.FLUX2)
        self.assertEqual(_pipelinewrapper.get_model_type_enum('z-image'), _pipelinewrapper.ModelType.Z_IMAGE)
        self.assertEqual(_pipelinewrapper.get_model_type_enum('qwen-image'), _pipelinewrapper.ModelType.QWEN_IMAGE)
        self.assertEqual(_pipelinewrapper.get_model_type_string(_pipelinewrapper.ModelType.FLUX2), 'flux2')
        self.assertIn('flux2', _pipelinewrapper.supported_model_type_strings())
        self.assertIn('z-image', _pipelinewrapper.supported_model_type_strings())
        self.assertIn('qwen-image', _pipelinewrapper.supported_model_type_strings())
        self.assertTrue(_pipelinewrapper.model_type_is_flux('flux'))
        self.assertTrue(_pipelinewrapper.model_type_is_flux(_pipelinewrapper.ModelType.FLUX))
        self.assertFalse(_pipelinewrapper.model_type_is_flux('flux-fill'))
        self.assertFalse(_pipelinewrapper.model_type_is_flux('flux-kontext'))
        self.assertFalse(_pipelinewrapper.model_type_is_flux('flux2'))
        self.assertTrue(_pipelinewrapper.model_type_is_flux_family('flux'))
        self.assertTrue(_pipelinewrapper.model_type_is_flux_family('flux-fill'))
        self.assertFalse(_pipelinewrapper.model_type_is_flux_family('flux2'))
        self.assertTrue(_pipelinewrapper.model_type_is_flux2('flux2'))
        self.assertTrue(_pipelinewrapper.model_type_is_flow_image_family('qwen-image'))
        for model_type in ('qwen-image-21', 'krea2', 'kandinsky5-image'):
            self.assertTrue(_pipelinewrapper.model_type_is_flow_image_family(model_type))
        self.assertTrue(_pipelinewrapper.model_type_is_qwen_image_21('qwen-image-21'))
        self.assertTrue(_pipelinewrapper.model_type_is_qwen_image_21(
            _pipelinewrapper.ModelType.QWEN_IMAGE_21))
        self.assertTrue(_pipelinewrapper.model_type_is_krea2('krea2'))
        self.assertTrue(_pipelinewrapper.model_type_is_krea2(
            _pipelinewrapper.ModelType.KREA2))
        self.assertTrue(_pipelinewrapper.model_type_is_kandinsky5_image('kandinsky5-image'))
        self.assertTrue(_pipelinewrapper.model_type_is_kandinsky5_image(
            _pipelinewrapper.ModelType.KANDINSKY5_IMAGE))
        self.assertFalse(_pipelinewrapper.model_type_is_kandinsky5_image('kandinsky5-video'))
        self.assertTrue(_pipelinewrapper.model_type_is_kandinsky5_video('kandinsky5-video'))
        self.assertTrue(_pipelinewrapper.model_type_is_kandinsky5_video(
            _pipelinewrapper.ModelType.KANDINSKY5_VIDEO))
        self.assertFalse(_pipelinewrapper.model_type_is_kandinsky5_video('kandinsky5-image'))
        self.assertTrue(_pipelinewrapper.model_type_is_kandinsky5_family('kandinsky5-image'))
        self.assertTrue(_pipelinewrapper.model_type_is_kandinsky5_family('kandinsky5-video'))
        self.assertTrue(_pipelinewrapper.model_type_is_flux2_klein_kv('flux2-klein-kv'))
        self.assertTrue(_pipelinewrapper.model_type_is_flux2_klein_kv(
            _pipelinewrapper.ModelType.FLUX2_KLEIN_KV))
        self.assertFalse(_pipelinewrapper.model_type_is_flux2('flux2-klein-kv'))
        self.assertFalse(_pipelinewrapper.model_type_is_flux2_klein_kv('flux2'))
        self.assertTrue(_pipelinewrapper.model_type_is_flux_fill('flux-fill'))
        self.assertTrue(_pipelinewrapper.model_type_is_flux_kontext('flux-kontext'))
        self.assertFalse(_pipelinewrapper.model_type_is_flux_fill('flux'))
        self.assertTrue(_pipelinewrapper.model_type_is_ltx2('ltx2'))
        self.assertTrue(_pipelinewrapper.model_type_is_ltx_video('ltx-video'))
        self.assertFalse(_pipelinewrapper.model_type_is_ltx2('ltx-video'))
        self.assertTrue(_pipelinewrapper.model_type_is_ltx_family('ltx-video'))
        self.assertTrue(_pipelinewrapper.model_type_is_wan('wan'))
        self.assertTrue(_pipelinewrapper.model_type_is_wan_animate('wan-animate'))
        self.assertTrue(_pipelinewrapper.model_type_is_wan_animate_2('wan-animate-2'))
        self.assertFalse(_pipelinewrapper.model_type_is_wan('wan-animate'))
        self.assertTrue(_pipelinewrapper.model_type_is_wan_family('wan-animate-2'))
        self.assertTrue(_pipelinewrapper.model_type_is_hyvideo_15('hyvideo-15'))
        self.assertTrue(_pipelinewrapper.model_type_is_hyvideo_15(
            _pipelinewrapper.ModelType.HUNYUAN_VIDEO_15))
        self.assertTrue(_pipelinewrapper.model_type_is_motif_video('motif-video'))
        self.assertFalse(_pipelinewrapper.model_type_is_motif_video('wan'))
        self.assertTrue(_pipelinewrapper.model_type_is_video_family('motif-video'))
        self.assertTrue(_pipelinewrapper.model_type_is_upscaler_x2('upscaler-x2'))
        self.assertTrue(_pipelinewrapper.model_type_is_upscaler_x4('upscaler-x4'))
        self.assertFalse(_pipelinewrapper.model_type_is_upscaler_x4('upscaler-x2'))
        self.assertTrue(_pipelinewrapper.model_type_is_s_cascade_family('s-cascade'))
        self.assertTrue(_pipelinewrapper.model_type_is_s_cascade_family('s-cascade-decoder'))
        self.assertTrue(_pipelinewrapper.model_type_is_s_cascade_decoder('s-cascade-decoder'))
        self.assertFalse(_pipelinewrapper.model_type_is_s_cascade_decoder('s-cascade'))
        self.assertFalse(_pipelinewrapper.model_type_is_flow_image_family('flux'))
        for model_type in (
                's-cascade', 'qwen-image-edit', 'qwen-image-21', 'flux2',
                'flux2-klein-kv', 'flux3', 'minimax-h3-image'):
            self.assertTrue(_pipelinewrapper.model_type_seed_images_may_differ(model_type))
        for model_type in (
                'sd', 'sdxl', 'flux', 'qwen-image', 'z-image', 'z-image-omni',
                'kandinsky5-image', 'hyimage-21-refiner', 'qwen-image-layered'):
            self.assertFalse(_pipelinewrapper.model_type_seed_images_may_differ(model_type))

        parsed = _arguments.parse_args([
            'org/qwen-image-2.1', '--model-type', 'qwen-image-21',
            '--prompts', 'a fox', '--qwen21-resolution', '768',
            '--qwen21-no-kv-cache'], throw=True, log_error=False)
        self.assertEqual(parsed.qwen21_resolution, 768)
        self.assertFalse(parsed.qwen21_use_kv_cache)

        import shlex

        import dgenerate.pipelinewrapper.argreconstruct as _argreconstruct

        wrapper = _pipelinewrapper.PipelineWrapper(
            model_path=parsed.model_path,
            model_type=parsed.model_type,
            device='cpu')
        command = _argreconstruct.gen_dgenerate_command(
            wrapper, next(parsed.iterate_diffusion_args()), omit_device=True)
        again = _arguments.parse_args(
            shlex.split(command)[1:], throw=True, log_error=False)
        self.assertEqual(again.qwen21_resolution, 768)
        self.assertFalse(again.qwen21_use_kv_cache)

    def test_new_flow_image_models_allow_latent_output_and_denoising_splits(self):
        for model_type, model_path in (
                (_pipelinewrapper.ModelType.QWEN_IMAGE_21, 'Qwen/Qwen-Image-2.1'),
                (_pipelinewrapper.ModelType.KREA2, 'krea/Krea-2-Raw'),
                (_pipelinewrapper.ModelType.KANDINSKY5_IMAGE,
                 'kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers')):
            with self.subTest(model_type=model_type):
                config = _config(
                    model_path=model_path,
                    model_type=model_type,
                    image_format='pt',
                    denoising_end=0.8)
                config.check()

    def test_model_index_class_names(self):
        flux2 = _pipelinewrapper.ModelType.FLUX2
        z_image = _pipelinewrapper.ModelType.Z_IMAGE
        qwen = _pipelinewrapper.ModelType.QWEN_IMAGE
        flux = _pipelinewrapper.ModelType.FLUX

        _pipelines.validate_model_index_class(flux2, 'Flux2Pipeline', 'org/flux2')
        _pipelines.validate_model_index_class(flux2, 'Flux2KleinPipeline', 'org/klein')
        _pipelines.validate_model_index_class(flux2, 'Flux2KleinInpaintPipeline', 'org/klein')
        _pipelines.validate_model_index_class(z_image, 'ZImagePipeline', 'org/z')
        _pipelines.validate_model_index_class(z_image, 'ZImageImg2ImgPipeline', 'org/z')
        _pipelines.validate_model_index_class(qwen, 'QwenImagePipeline', 'org/qwen')

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.validate_model_index_class(flux, 'Flux2Pipeline', 'org/flux2')
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.validate_model_index_class(flux2, 'FluxPipeline', 'org/flux')
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.validate_model_index_class(z_image, 'Flux2Pipeline', 'org/flux2')
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as klein_kv:
            _pipelines.validate_model_index_class(flux2, 'Flux2KleinKVPipeline', 'org/kv')
        self.assertIn('flux2-klein-kv', str(klein_kv.exception))
        _pipelines.validate_model_index_class(
            _pipelinewrapper.ModelType.FLUX2_KLEIN_KV, 'Flux2KleinKVPipeline', 'org/kv')
        _pipelines.validate_model_index_class(
            _pipelinewrapper.ModelType.FLUX2_KLEIN_KV, 'Flux2KleinPipeline',
            'black-forest-labs/FLUX.2-klein-9b-kv')
        _pipelines.validate_model_index_class(
            _pipelinewrapper.ModelType.FLUX2, 'Flux2KleinPipeline', 'org/klein')
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as edit:
            _pipelines.validate_model_index_class(qwen, 'QwenImageEditPipeline', 'org/edit')
        self.assertIn('qwen-image-edit', str(edit.exception))
        _pipelines.validate_model_index_class(
            _pipelinewrapper.ModelType.QWEN_IMAGE_EDIT, 'QwenImageEditPlusPipeline', 'org/edit')
        _pipelines.validate_model_index_class(
            _pipelinewrapper.ModelType.QWEN_IMAGE_LAYERED, 'QwenImageLayeredPipeline', 'org/layered')
        _pipelines.validate_model_index_class(qwen, 'QwenImageControlNetPipeline', 'org/cn')
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.validate_model_index_class(z_image, 'ZImageOmniPipeline', 'org/omni')
        _pipelines.validate_model_index_class(
            _pipelinewrapper.ModelType.Z_IMAGE_OMNI, 'ZImageOmniPipeline', 'org/omni')

    def test_class_choice_for_each_mode(self):
        txt2img = _pipelinewrapper.PipelineType.TXT2IMG
        img2img = _pipelinewrapper.PipelineType.IMG2IMG
        inpaint = _pipelinewrapper.PipelineType.INPAINT

        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.FLUX2, txt2img, model_class_name='Flux2Pipeline'),
            diffusers.Flux2Pipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.FLUX2, txt2img, model_class_name='Flux2KleinPipeline'),
            diffusers.Flux2KleinPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.FLUX2, inpaint, model_class_name='Flux2KleinPipeline'),
            diffusers.Flux2KleinInpaintPipeline)

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.FLUX2, img2img, model_class_name='Flux2Pipeline')
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.FLUX2, inpaint, model_class_name='Flux2Pipeline')
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.FLUX2, txt2img,
                model_class_name='Flux2Pipeline', controlnet_uris=['org/control'])

        self.assertIs(
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.Z_IMAGE, txt2img),
            diffusers.ZImagePipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.Z_IMAGE, img2img),
            diffusers.ZImageImg2ImgPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.Z_IMAGE, inpaint),
            diffusers.ZImageInpaintPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.Z_IMAGE, txt2img, controlnet_uris=['org/union']),
            diffusers.ZImageControlNetPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.Z_IMAGE, inpaint, controlnet_uris=['org/union']),
            diffusers.ZImageControlNetInpaintPipeline)
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.Z_IMAGE, img2img, controlnet_uris=['org/union'])

        self.assertIs(
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.QWEN_IMAGE, txt2img),
            diffusers.QwenImagePipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.QWEN_IMAGE, img2img),
            diffusers.QwenImageImg2ImgPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.QWEN_IMAGE, inpaint),
            diffusers.QwenImageInpaintPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.QWEN_IMAGE, txt2img, controlnet_uris=['org/control']),
            diffusers.QwenImageControlNetPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.QWEN_IMAGE, inpaint, controlnet_uris=['org/control']),
            diffusers.QwenImageControlNetInpaintPipeline)
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.QWEN_IMAGE, img2img, controlnet_uris=['org/control'])

        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.FLUX2_KLEIN_KV, txt2img,
                model_class_name='Flux2KleinKVPipeline'),
            diffusers.Flux2KleinKVPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.Z_IMAGE_OMNI, txt2img),
            diffusers.ZImageOmniPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.QWEN_IMAGE_EDIT, txt2img,
                model_class_name='QwenImageEditPipeline'),
            diffusers.QwenImageEditPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.QWEN_IMAGE_EDIT, txt2img,
                model_class_name='QwenImageEditPlusPipeline'),
            diffusers.QwenImageEditPlusPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _pipelinewrapper.ModelType.QWEN_IMAGE_EDIT, inpaint,
                model_class_name='QwenImageEditPipeline'),
            diffusers.QwenImageEditInpaintPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.QWEN_IMAGE_LAYERED, txt2img),
            diffusers.QwenImageLayeredPipeline)

        qwen21 = _pipelinewrapper.ModelType.QWEN_IMAGE_21
        krea2 = _pipelinewrapper.ModelType.KREA2
        kandinsky5 = _pipelinewrapper.ModelType.KANDINSKY5_IMAGE
        self.assertIs(_pipelines.get_pipeline_class(qwen21, txt2img), diffusers.QwenImage21Pipeline)
        self.assertIs(_pipelines.get_pipeline_class(krea2, txt2img), diffusers.Krea2Pipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(kandinsky5, txt2img), diffusers.Kandinsky5T2IPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(kandinsky5, img2img), diffusers.Kandinsky5I2IPipeline)
        for model_type in (qwen21, krea2):
            with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
                _pipelines.get_pipeline_class(model_type, img2img)
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(kandinsky5, inpaint)
        for model_type, expected in (
                (qwen21, diffusers.QwenImage21Transformer2DModel),
                (krea2, diffusers.Krea2Transformer2DModel),
                (kandinsky5, diffusers.Kandinsky5Transformer3DModel)):
            self.assertIs(_pipelines.diffusion_transformer_class(model_type), expected)

        krea_text_encoder_args = [
            name for name in inspect.getfullargspec(diffusers.Krea2Pipeline.__init__).args
            if _pipelines._is_text_encoder_component(name)
        ]
        self.assertEqual(krea_text_encoder_args, ['text_encoder'])
        self.assertFalse(_pipelines._is_text_encoder_component('text_encoder_select_layers'))
        self.assertTrue(_pipelines._is_text_encoder_component('text_encoder_2'))

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.Z_IMAGE_OMNI, inpaint)
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(_pipelinewrapper.ModelType.FLUX2_KLEIN_KV, inpaint)

    def test_rejected_options(self):
        z_image = _pipelinewrapper.ModelType.Z_IMAGE
        for model_type in (
            _pipelinewrapper.ModelType.FLUX2,
            z_image,
            _pipelinewrapper.ModelType.QWEN_IMAGE,
        ):
            for kwargs in (
                {'t2i_adapter_uris': ['org/adapter']},
                {'ip_adapter_uris': ['org/ip']},
                {'pag': True},
                {'unet_uri': 'org/unet'},
            ):
                with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
                    _pipelines.get_pipeline_class(model_type, **kwargs)

        config = _config(
            model_path='Tongyi-MAI/Z-Image-Turbo',
            model_type=z_image,
            prompt_weighter_uri='sd-embed',
            prompts=['a horse'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            config.check()
        self.assertIn('prompt_weighter', str(raised.exception))

        import dgenerate.promptweighters as _promptweighters
        for model_type in (
            _pipelinewrapper.ModelType.FLUX2,
            _pipelinewrapper.ModelType.FLUX2_KLEIN_KV,
            _pipelinewrapper.ModelType.Z_IMAGE,
            _pipelinewrapper.ModelType.Z_IMAGE_OMNI,
            _pipelinewrapper.ModelType.QWEN_IMAGE,
            _pipelinewrapper.ModelType.QWEN_IMAGE_EDIT,
            _pipelinewrapper.ModelType.QWEN_IMAGE_LAYERED,
        ):
            for uri in ('sd-embed', 'compel', 'llm4gen;encoder=base-all'):
                with self.assertRaises(_promptweighters.PromptWeightingUnsupported):
                    _promptweighters.create_prompt_weighter(
                        uri, model_type, _pipelinewrapper.DataType.AUTO, device='cpu')

        clipped = _config(
            model_path='Tongyi-MAI/Z-Image-Turbo',
            model_type=z_image,
            clip_skips=[1],
            prompts=['a horse'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            clipped.check()
        self.assertIn('clip_skips', str(raised.exception))

        refiner = _config(
            model_path='Qwen/Qwen-Image',
            model_type=_pipelinewrapper.ModelType.QWEN_IMAGE,
            sdxl_refiner_uri='stabilityai/stable-diffusion-xl-refiner-1.0',
            prompts=['a horse'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            refiner.check()

    def test_qwen_true_cfg_scale_mapping(self):
        mapped = _pipelines.qwen_image_call_guidance(4.0, None)
        self.assertEqual(mapped['true_cfg_scale'], 4.0)
        self.assertEqual(mapped['negative_prompt'], ' ')
        self.assertNotIn('guidance_scale', mapped)

        kept = _pipelines.qwen_image_call_guidance(4.0, 'blurry')
        self.assertEqual(kept['negative_prompt'], 'blurry')

        no_cfg = _pipelines.qwen_image_call_guidance(1.0, None)
        self.assertEqual(no_cfg['true_cfg_scale'], 1.0)
        self.assertNotIn('negative_prompt', no_cfg)

    def test_flux2_references_are_text_to_image(self):
        beach = 'examples/media/beach.jpg'
        parsed = _mediainput.parse_image_seed_uri(beach)
        self.assertIsNone(parsed.reference_images)
        config = _config(
            model_path='black-forest-labs/FLUX.2-dev',
            model_type=_pipelinewrapper.ModelType.FLUX2,
            image_seeds=[beach],
            prompts=['a wave'])
        config.check()

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            _config(
                model_path='black-forest-labs/FLUX.2-dev',
                model_type=_pipelinewrapper.ModelType.FLUX2,
                image_seeds=[beach],
                image_seed_strengths=[0.6],
                prompts=['a wave']).check()
        self.assertIn('strength', str(raised.exception))

        masked = _mediainput.parse_image_seed_uri(
            f'{beach};mask=examples/media/horse1-mask.jpg;reference=examples/media/earth.jpg')
        self.assertEqual(masked.reference_images, ['examples/media/earth.jpg'])

        several = _mediainput.parse_image_seed_uri(
            f'{beach};mask=examples/media/horse1-mask.jpg;'
            'reference=examples/media/earth.jpg, examples/media/mountain.png')
        self.assertEqual(len(several.reference_images), 2)

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(
                model_path='Tongyi-MAI/Z-Image-Turbo',
                model_type=_pipelinewrapper.ModelType.Z_IMAGE,
                image_seeds=[f'{beach};reference=examples/media/earth.jpg'],
                prompts=['a wave']).check()

    def test_wrapper_rejects_strength_without_an_image(self):
        wrapper = _pipelinewrapper.PipelineWrapper.__new__(
            _pipelinewrapper.PipelineWrapper)
        args = _pipelinewrapper.GenerationArguments()
        args.image_seed_strength = 0.4
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as raised:
            wrapper._get_pipeline_defaults(args)
        self.assertIn('input image', str(raised.exception))

    def test_strength_keyword_is_rejected_when_the_pipeline_cannot_use_it(self):
        beach = 'examples/media/beach.jpg'
        mask = 'examples/media/horse1-mask.jpg'
        for model_path, model_type in (
                ('hunyuanvideo-community/HunyuanImage-2.1-Refiner-Diffusers',
                 _pipelinewrapper.ModelType.HYIMAGE_21_REFINER),
                ('black-forest-labs/FLUX.2-dev', _pipelinewrapper.ModelType.FLUX2),
                ('org/Kandinsky-5-I2I', _pipelinewrapper.ModelType.KANDINSKY5_IMAGE),
                ('stabilityai/stable-diffusion-2-1-unclip', _pipelinewrapper.ModelType.PIX2PIX),
                ('DeepFloyd/IF-II-M-v1.0', _pipelinewrapper.ModelType.IFS),
        ):
            with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
                _config(
                    model_path=model_path,
                    model_type=model_type,
                    image_seeds=[f'{beach};strength=0.4'],
                    prompts=['a wave']).check()
            self.assertIn('strength=', str(raised.exception))

        _config(
            model_path='Qwen/Qwen-Image',
            model_type=_pipelinewrapper.ModelType.QWEN_IMAGE,
            image_seeds=[f'{beach};strength=0.4'],
            prompts=['a wave']).check()
        _config(
            model_path='DeepFloyd/IF-II-M-v1.0',
            model_type=_pipelinewrapper.ModelType.IFS,
            image_seeds=[f'{beach};mask={mask};floyd=examples/media/earth.jpg;strength=0.4'],
            prompts=['a wave']).check()
        _config(
            model_path='black-forest-labs/FLUX.2-klein-4B',
            model_type=_pipelinewrapper.ModelType.FLUX2,
            image_seeds=[f'{beach};strength=0.4'],
            image_seed_strengths=[0.4],
            adetailer_detector_uris=['Bingsu/adetailer;weight-name=face_yolov8n.pt'],
            prompts=['a face']).check()

    def test_prefixed_options_stay_on_their_model(self):
        flux2 = _pipelinewrapper.ModelType.FLUX2
        z_image = _pipelinewrapper.ModelType.Z_IMAGE
        qwen = _pipelinewrapper.ModelType.QWEN_IMAGE

        kept = _config(
            model_path='black-forest-labs/FLUX.2-dev',
            model_type=flux2,
            flux2_caption_upsample_temperature=0.5,
            flux2_text_encoder_out_layers=(10, 20, 30))
        kept.check()
        generated = next(kept.iterate_diffusion_args())
        self.assertEqual(generated.flux2_caption_upsample_temperature, 0.5)
        self.assertEqual(generated.flux2_text_encoder_out_layers, (10, 20, 30))

        dropped = _config(
            model_path='Tongyi-MAI/Z-Image-Turbo',
            model_type=z_image,
            flux2_caption_upsample_temperature=0.5)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            dropped.check()
        self.assertIn('flux2', str(raised.exception))

        z_kept = _config(
            model_path='Tongyi-MAI/Z-Image-Turbo',
            model_type=z_image,
            z_image_cfg_normalization=True,
            z_image_cfg_truncation=0.25)
        z_kept.check()
        z_args = next(z_kept.iterate_diffusion_args())
        self.assertTrue(z_args.z_image_cfg_normalization)
        self.assertEqual(z_args.z_image_cfg_truncation, 0.25)

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            _config(
                model_path='black-forest-labs/FLUX.2-dev',
                model_type=flux2,
                qwen_guidance_scale=3.5).check()
        self.assertIn('qwen-image', str(raised.exception))

        q_kept = _config(
            model_path='Qwen/Qwen-Image',
            model_type=qwen,
            qwen_guidance_scale=3.5)
        q_kept.check()
        self.assertEqual(next(q_kept.iterate_diffusion_args()).qwen_guidance_scale, 3.5)

        flux = _config(
            model_path='black-forest-labs/FLUX.1-dev',
            model_type=_pipelinewrapper.ModelType.FLUX,
            flux_true_cfg_scales=[2.5, 3.5])
        flux.check()
        generated = list(flux.iterate_diffusion_args())
        self.assertEqual([args.flux_true_cfg_scale for args in generated], [2.5, 3.5])
        self.assertEqual(flux.calculate_generation_steps(), 2)

        kontext = _config(
            model_path='black-forest-labs/FLUX.1-Kontext-dev',
            model_type=_pipelinewrapper.ModelType.FLUX_KONTEXT,
            image_seeds=['examples/media/beach.jpg'],
            flux_true_cfg_scales=[2.0])
        kontext.check()
        self.assertEqual(next(kontext.iterate_diffusion_args()).flux_true_cfg_scale, 2.0)

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            _config(
                model_path='black-forest-labs/FLUX.1-Fill-dev',
                model_type=_pipelinewrapper.ModelType.FLUX_FILL,
                image_seeds=['examples/media/horse1.jpg;examples/media/horse1-mask.jpg'],
                flux_true_cfg_scales=[2.5]).check()
        self.assertIn('flux-true-cfg-scales', str(raised.exception).replace('_', '-'))

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            _config(
                model_path='black-forest-labs/FLUX.2-dev',
                model_type=flux2,
                flux_true_cfg_scales=[2.5]).check()
        self.assertIn('flux', str(raised.exception).lower())

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            _config(
                model_path='black-forest-labs/FLUX.1-dev',
                model_type=_pipelinewrapper.ModelType.FLUX,
                control_lora_uris=['org/control-lora'],
                image_seeds=['examples/media/beach.jpg'],
                flux_true_cfg_scales=[2.5]).check()
        self.assertIn('control', str(raised.exception).lower())

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            _config(
                model_path='black-forest-labs/FLUX.1-dev',
                model_type=_pipelinewrapper.ModelType.FLUX,
                controlnet_uris=['org/control'],
                image_seeds=['examples/media/beach.jpg;control=examples/media/earth.jpg'],
                flux_true_cfg_scales=[2.5]).check()
        self.assertIn('img2img', str(raised.exception).lower())

        control_txt = _config(
            model_path='black-forest-labs/FLUX.1-dev',
            model_type=_pipelinewrapper.ModelType.FLUX,
            controlnet_uris=['org/control'],
            image_seeds=['examples/media/beach.jpg'],
            flux_true_cfg_scales=[2.5])
        control_txt.check()
        self.assertEqual(next(control_txt.iterate_diffusion_args()).flux_true_cfg_scale, 2.5)

        qwen21 = _config(
            model_path='org/Qwen-Image-2.1',
            model_type=_pipelinewrapper.ModelType.QWEN_IMAGE_21,
            qwen21_resolution=768,
            qwen21_use_kv_cache=False)
        qwen21.check()
        qwen21_args = next(qwen21.iterate_diffusion_args())
        self.assertEqual(qwen21_args.qwen21_resolution, 768)
        self.assertFalse(qwen21_args.qwen21_use_kv_cache)

        older_qwen_models = (
            (_pipelinewrapper.ModelType.QWEN_IMAGE, 'Qwen/Qwen-Image', {}),
            (_pipelinewrapper.ModelType.QWEN_IMAGE_EDIT, 'Qwen/Qwen-Image-Edit',
             {'image_seeds': ['examples/media/beach.jpg']}),
            (_pipelinewrapper.ModelType.QWEN_IMAGE_LAYERED, 'Qwen/Qwen-Image-Layered',
             {'image_seeds': ['examples/media/beach.jpg']}),
        )
        for model_type, model_path, extra in older_qwen_models:
            for option in (
                    {'qwen21_resolution': 768},
                    {'qwen21_use_kv_cache': False}):
                with self.subTest(model_type=model_type, option=option):
                    with self.assertRaisesRegex(
                            _renderloopconfig.RenderLoopConfigError,
                            'only supported for --model-type qwen-image-21'):
                        _config(
                            model_path=model_path,
                            model_type=model_type,
                            **extra,
                            **option).check()

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(
                model_path='org/Z-Image',
                model_type=z_image,
                qwen21_resolution=768).check()

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            _config(
                model_path='Tongyi-MAI/Z-Image-Turbo',
                model_type=z_image,
                controlnet_uris=['org/union;start=0.2'],
                image_seeds=['examples/media/beach.jpg']).check()
        self.assertIn('start and end', str(raised.exception))

    def test_call_argument_and_padding_delegation(self):
        class Pipe:
            def __call__(self, padding_mask_crop=None, caption_upsample_temperature=None):
                return None

        class NoPadding:
            def __call__(self, prompt=None):
                return None

        wrapper = _pipelinewrapper.PipelineWrapper.__new__(
            _pipelinewrapper.PipelineWrapper)
        wrapper._pipeline = Pipe()
        args = _pipelinewrapper.GenerationArguments()
        args.inpaint_crop = True
        args.inpaint_crop_padding = 48
        self.assertEqual(wrapper._delegated_padding_mask_crop(args), 48)

        args.inpaint_crop_feather = 8
        self.assertIsNone(wrapper._delegated_padding_mask_crop(args))

        args.inpaint_crop_feather = None
        args.inpaint_crop_padding = (10, 20)
        self.assertIsNone(wrapper._delegated_padding_mask_crop(args))

        wrapper._pipeline = NoPadding()
        args.inpaint_crop_padding = 32
        self.assertIsNone(wrapper._delegated_padding_mask_crop(args))

        pipeline_args = {}
        wrapper._pipeline = Pipe()
        wrapper._set_accepted_call_argument(
            pipeline_args, 'caption_upsample_temperature', 0.4, 'missing')
        self.assertEqual(pipeline_args['caption_upsample_temperature'], 0.4)

        wrapper._pipeline = NoPadding()
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            wrapper._set_accepted_call_argument(
                {}, 'caption_upsample_temperature', 0.4, 'Klein rejects caption upsampling.')

    def test_qwen_layered_reference_images_are_rgba(self):
        from PIL import Image

        import dgenerate.image as _image

        rgb = Image.new('RGB', (8, 8), (10, 20, 30))
        rgb.filename = 'seed.png'
        rgba = Image.new('RGBA', (8, 8), (10, 20, 30, 128))

        converted = _image.to_rgba(rgb)
        self.assertEqual(converted.mode, 'RGBA')
        self.assertEqual(converted.getpixel((0, 0))[3], 255)
        self.assertEqual(converted.filename, 'seed.png')
        self.assertIs(_image.to_rgba(rgba), rgba)

        out = _pipelinewrapper.PipelineWrapper._qwen_layered_reference_images(
            [rgb, rgba])
        self.assertEqual(out[0].mode, 'RGBA')
        self.assertIs(out[1], rgba)

    def test_condition_model_types(self):
        beach = 'examples/media/beach.jpg'
        edit = _pipelinewrapper.ModelType.QWEN_IMAGE_EDIT
        layered = _pipelinewrapper.ModelType.QWEN_IMAGE_LAYERED
        omni = _pipelinewrapper.ModelType.Z_IMAGE_OMNI
        kandinsky5 = _pipelinewrapper.ModelType.KANDINSKY5_IMAGE

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(model_path='Qwen/Qwen-Image-Edit', model_type=edit).check()

        kept = _config(
            model_path='Qwen/Qwen-Image-Edit',
            model_type=edit,
            image_seeds=[beach])
        kept.check()

        kandinsky_edit = _config(
            model_path='org/Kandinsky-5-I2I',
            model_type=kandinsky5,
            image_seeds=[beach])
        kandinsky_edit.check()
        self.assertTrue(_pipelinewrapper.model_type_image_is_condition(kandinsky5))
        self.assertEqual(
            kandinsky_edit.parsed_image_seeds[0].images[0], beach)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(
                model_path='org/Kandinsky-5-I2I',
                model_type=kandinsky5,
                image_seeds=[beach],
                image_seed_strengths=[0.5]).check()

        layers = _config(
            model_path='Qwen/Qwen-Image-Layered',
            model_type=layered,
            image_seeds=[beach],
            qwen_layered_layers=6,
            qwen_layered_use_en_prompt=True)
        layers.check()
        generated = next(layers.iterate_diffusion_args())
        self.assertEqual(generated.qwen_layered_layers, 6)
        self.assertTrue(generated.qwen_layered_use_en_prompt)

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(
                model_path='Tongyi-MAI/Z-Image-Turbo',
                model_type=_pipelinewrapper.ModelType.Z_IMAGE,
                qwen_layered_layers=4).check()

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(
                model_path='org/omni',
                model_type=omni,
                image_seeds=[beach],
                image_seed_strengths=[0.5]).check()

        _config(
            model_path='Qwen/Qwen-Image',
            model_type=_pipelinewrapper.ModelType.QWEN_IMAGE,
            controlnet_uris=['InstantX/Qwen-Image-ControlNet-Inpainting'],
            image_seeds=[f'{beach};mask=examples/media/horse1-mask.jpg']).check()

    def test_qwen_image_controlnet_condition_channels(self):
        inpaint = _pipelinewrapper.PipelineType.INPAINT
        txt2img = _pipelinewrapper.PipelineType.TXT2IMG
        union = types.SimpleNamespace(
            config=types.SimpleNamespace(extra_condition_channels=0))
        inpaint_cn = types.SimpleNamespace(
            config=types.SimpleNamespace(extra_condition_channels=4))

        _pipelines._validate_qwen_image_controlnet_condition_channels(
            union, txt2img, 'InstantX/Qwen-Image-ControlNet-Union')
        _pipelines._validate_qwen_image_controlnet_condition_channels(
            inpaint_cn, inpaint, 'InstantX/Qwen-Image-ControlNet-Inpainting')

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as raised:
            _pipelines._validate_qwen_image_controlnet_condition_channels(
                union, inpaint, 'InstantX/Qwen-Image-ControlNet-Union')
        self.assertIn('ControlNet-Inpainting', str(raised.exception))
        self.assertIn('extra_condition_channels=0', str(raised.exception))

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as raised:
            _pipelines._validate_qwen_image_controlnet_condition_channels(
                inpaint_cn, txt2img, 'InstantX/Qwen-Image-ControlNet-Inpainting')
        self.assertIn('extra_condition_channels=4', str(raised.exception))
        self.assertIn('ControlNet-Union', str(raised.exception))

    def test_qwen_edit_plus_allows_mismatched_image_sizes(self):
        import dgenerate.mediainput as _mediainput

        uri = ('images: examples/media/beach.jpg, '
               'examples/media/horse1.jpg')
        with self.assertRaises(_mediainput.ImageSeedSizeMismatchError):
            with next(_mediainput.iterate_image_seed(
                    uri, resize_resolution=(1024, 1024),
                    check_dimensions_match=True)) as seed:
                pass

        with next(_mediainput.iterate_image_seed(
                uri, resize_resolution=(1024, 1024),
                check_dimensions_match=False)) as seed:
            self.assertEqual(len(seed.images), 2)
            self.assertNotEqual(seed.images[0].size, seed.images[1].size)

    def test_flow_option_argument_reconstruction(self):
        import shlex

        import dgenerate.arguments as _arguments
        import dgenerate.pipelinewrapper.argreconstruct as _argreconstruct

        cases = (
            [
                '--model-type', 'flux2', 'black-forest-labs/FLUX.2-dev',
                '--flux2-caption-upsample-temperature', '0.5',
                '--flux2-text-encoder-out-layers', '10,20,30',
                '--max-sequence-length', '256',
                '--inference-steps', '20', '--guidance-scales', '4',
                '--seeds', '1', '--prompts', 'a wave',
            ],
            [
                '--model-type', 'z-image', 'Tongyi-MAI/Z-Image-Turbo',
                '--z-image-cfg-normalization',
                '--z-image-cfg-truncation', '0',
                '--inference-steps', '8', '--guidance-scales', '0',
                '--seeds', '1', '--prompts', 'a horse',
            ],
            [
                '--model-type', 'qwen-image-layered', 'Qwen/Qwen-Image-Layered',
                '--qwen-guidance-scale', '2.5',
                '--qwen-layered-layers', '6',
                '--qwen-layered-resolution', '1024',
                '--qwen-layered-cfg-normalize',
                '--qwen-layered-use-en-prompt',
                '--inference-steps', '20', '--guidance-scales', '4',
                '--seeds', '1', '--prompts', 'a beach',
                '--image-seeds', 'examples/media/beach.jpg',
            ],
            [
                '--model-type', 'flux', 'black-forest-labs/FLUX.1-dev',
                '--flux-true-cfg-scales', '2.5',
                '--inference-steps', '20', '--guidance-scales', '3.5',
                '--seeds', '1', '--prompts', 'a horse; saddle',
            ],
        )
        compared = (
            'model_type',
            'flux2_caption_upsample_temperature',
            'flux2_text_encoder_out_layers',
            'max_sequence_length',
            'z_image_cfg_normalization',
            'z_image_cfg_truncation',
            'qwen_guidance_scale',
            'flux_true_cfg_scales',
            'qwen_layered_layers',
            'qwen_layered_resolution',
            'qwen_layered_cfg_normalize',
            'qwen_layered_use_en_prompt',
        )
        for argv in cases:
            config = _arguments.parse_args(argv, throw=True, log_error=False)
            generated = next(config.iterate_diffusion_args())
            wrapper = _pipelinewrapper.PipelineWrapper(
                model_path=config.model_path,
                model_type=config.model_type,
                device='cpu')
            extra = None
            if '--image-seeds' in argv:
                extra = [('--image-seeds', argv[argv.index('--image-seeds') + 1])]
            command = _argreconstruct.gen_dgenerate_command(
                wrapper, generated, extra_opts=extra, omit_device=True)
            parsed = _arguments.parse_args(
                shlex.split(command)[1:], throw=True, log_error=False)
            for name in compared:
                self.assertEqual(
                    getattr(parsed, name), getattr(config, name),
                    f'{name} did not round-trip for {argv[1]}')

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(
                model_path='Qwen/Qwen-Image-Layered',
                model_type=_pipelinewrapper.ModelType.QWEN_IMAGE_LAYERED,
                image_seeds=['examples/media/beach.jpg'],
                qwen_layered_resolution=512).check()

    def test_pipeline_cache_counts_bundled_modules(self):
        index = {
            '_class_name': 'ZImageOmniPipeline',
            'scheduler': ['diffusers', 'FlowMatchEulerDiscreteScheduler'],
            'text_encoder': ['transformers', 'Qwen3Model'],
            'tokenizer': ['transformers', 'AutoTokenizer'],
            'transformer': ['diffusers', 'ZImageTransformer2DModel'],
            'vae': ['diffusers', 'AutoencoderKL'],
            'siglip': ['transformers', 'Siglip2VisionModel'],
            'siglip_processor': ['transformers', 'Siglip2ImageProcessorFast'],
        }
        self.assertEqual(_pipelines.extra_pipeline_weight_directories(index), ['siglip'])
        self.assertEqual(_pipelines.extra_pipeline_weight_directories(None), [])
        self.assertTrue(_pipelines.controlnet_is_owned_by_pipeline(
            _pipelinewrapper.ModelType.Z_IMAGE, False, False))
        self.assertFalse(_pipelines.controlnet_is_owned_by_pipeline(
            _pipelinewrapper.ModelType.QWEN_IMAGE, False, False))
        self.assertTrue(_pipelines.controlnet_is_owned_by_pipeline(
            _pipelinewrapper.ModelType.QWEN_IMAGE, True, False))
        self.assertTrue(_pipelines.modules_live_on_pipeline(False, False, True))
        self.assertTrue(_pipelines.controlnet_is_owned_by_pipeline(
            _pipelinewrapper.ModelType.QWEN_IMAGE, False, False, True))

    def test_group_offload_skips_quant_and_stays_cached(self):
        import shlex

        import torch

        import dgenerate.arguments as _arguments
        import dgenerate.pipelinewrapper.argreconstruct as _argreconstruct

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(
                model_path='org/model',
                model_type=_pipelinewrapper.ModelType.SD,
                model_cpu_offload=True,
                model_group_offload=True).check()

        parsed = _arguments.parse_args([
            '--model-type', 'sd', 'runwayml/stable-diffusion-v1-5',
            '--model-group-offload',
            '--prompts', 'a cat',
        ], throw=True, log_error=False)
        self.assertTrue(parsed.model_group_offload)
        generated = next(parsed.iterate_diffusion_args())
        wrapper = _pipelinewrapper.PipelineWrapper(
            model_path=parsed.model_path,
            model_type=parsed.model_type,
            device='cpu',
            model_group_offload=True)
        command = _argreconstruct.gen_dgenerate_command(
            wrapper, generated, omit_device=True)
        self.assertIn('--model-group-offload', command)
        again = _arguments.parse_args(
            shlex.split(command)[1:], throw=True, log_error=False)
        self.assertTrue(again.model_group_offload)

        ordinary = torch.nn.Linear(4, 4)
        self.assertFalse(_pipelines.module_skips_group_offload(ordinary))

        import warnings

        class _WarnOnDirectConfig:
            def __init__(self):
                self.config = {'quantization_config': {'quant_method': 'bitsandbytes'}}

            def __getattr__(self, name):
                if name == 'quantization_config':
                    warnings.warn(
                        "Accessing config attribute `quantization_config` directly",
                        FutureWarning, stacklevel=2)
                    return self.config['quantization_config']
                raise AttributeError(name)

        warned = _WarnOnDirectConfig()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', FutureWarning)
            self.assertFalse(_sdnqload.module_is_sdnq(warned))
            self.assertEqual(
                _sdnqload.quantization_config_of(warned)['quant_method'], 'bitsandbytes')
        self.assertFalse(any('quantization_config' in str(item.message) for item in caught))
        warned.__dict__['quantization_config'] = {'quant_method': 'sdnq'}
        self.assertTrue(_sdnqload.module_is_sdnq(warned))
        quantized = torch.nn.Linear(4, 4)
        quantized.quantization_config = {'quant_method': 'sdnq'}
        parent = torch.nn.Sequential(quantized)
        self.assertTrue(_pipelines.module_skips_group_offload(parent))

        class Pipe:
            def __init__(self):
                shared = torch.nn.Linear(4, 4)
                self.transformer = torch.nn.Sequential(shared, torch.nn.Linear(4, 4))
                self.controlnet = torch.nn.Module()
                self.controlnet._modules['shared'] = shared
                self.controlnet._modules['extra'] = torch.nn.Linear(4, 4)
                self.vae = torch.nn.Linear(4, 4)
                self.vae.quantization_config = {'quant_method': 'sdnq'}
                self._exclude_from_cpu_offload = []

            @property
            def components(self):
                return {
                    'transformer': self.transformer,
                    'controlnet': self.controlnet,
                    'vae': self.vae,
                }

            def remove_all_hooks(self):
                return None

        pipe = Pipe()
        _pipelines.enable_group_offload(pipe, 'cpu')
        self.assertTrue(_pipelines.is_group_offload_enabled(pipe))
        self.assertTrue(_pipelines.is_group_offload_enabled(pipe.transformer))
        self.assertTrue(_pipelines.is_group_offload_enabled(pipe.controlnet))
        self.assertFalse(_pipelines.is_group_offload_enabled(pipe.vae))
        sample = torch.randn(2, 4)
        self.assertEqual(tuple(pipe.transformer(sample).shape), (2, 4))
        self.assertEqual(tuple(pipe.controlnet.extra(sample).shape), (2, 4))
        pipe.enable_group_offload()
        self.assertEqual(tuple(pipe.transformer(sample).shape), (2, 4))
        _pipelines.pipeline_to(pipe, 'cpu')
        self.assertTrue(_pipelines.is_group_offload_enabled(pipe.transformer))

    def test_sdnq_checkpoint_detection_and_era_config(self):
        with tempfile.TemporaryDirectory() as directory:
            quant_dir = os.path.join(directory, 'transformer')
            os.makedirs(quant_dir)
            with open(os.path.join(quant_dir, 'quantization_config.json'), 'w', encoding='utf-8') as file:
                json.dump(_Z_IMAGE_TURBO_SDNQ_UINT4, file)
            found = _sdnqload.sdnq_config_in_directory(quant_dir)
            self.assertEqual(found['weights_dtype'], 'uint4')
            self.assertTrue(found['use_svd'])
            self.assertIsNotNone(_sdnqload.sdnq_requantize_error('sdnq;type=uint4', found))
            self.assertIsNone(_sdnqload.sdnq_requantize_error(None, found))

            nested = os.path.join(directory, 'nested')
            os.makedirs(nested)
            with open(os.path.join(nested, 'config.json'), 'w', encoding='utf-8') as file:
                json.dump({
                    '_class_name': 'ZImageTransformer2DModel',
                    'quantization_config': _Z_IMAGE_TURBO_SDNQ_UINT4,
                }, file)
            nested_found = _sdnqload.sdnq_config_in_directory(nested)
            self.assertEqual(nested_found['quant_method'], 'sdnq')

        import sdnq
        loaded = sdnq.SDNQConfig.from_dict(dict(_Z_IMAGE_TURBO_SDNQ_UINT4))
        self.assertEqual(loaded.weights_dtype, 'uint4')
        self.assertEqual(loaded.svd_rank, 32)
        self.assertTrue(loaded.use_svd)

    def test_krea2_lokr_merges_with_peft(self):
        import torch
        from diffusers.loaders.lora_pipeline import Krea2LoraLoaderMixin
        from dgenerate.pipelinewrapper.lokr import apply_lokr_state_dict

        w1 = torch.zeros(2, 2)
        w1[0, 0] = 1.0
        w2 = torch.ones(6, 3)
        raw = {
            'diffusion_model.blocks.0.attn.wq.lokr_w1': w1,
            'diffusion_model.blocks.0.attn.wq.lokr_w2': w2,
            'diffusion_model.blocks.0.attn.wq.alpha': torch.tensor(2.0),
        }
        linear = torch.nn.Linear(6, 12, bias=False)
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.to_q = linear
        pipe = torch.nn.Module()
        pipe.transformer = torch.nn.Module()
        pipe.transformer.transformer_blocks = torch.nn.ModuleList([block])
        pipe.lora_state_dict = Krea2LoraLoaderMixin.lora_state_dict

        before = linear.weight.detach().clone()
        mode = apply_lokr_state_dict(pipe, raw, '0', scale=1.0, fuse=True)
        self.assertEqual(mode, 'fused_lokr')
        self.assertIsInstance(pipe.transformer.transformer_blocks[0].attn.to_q, torch.nn.Linear)
        expected = before + torch.kron(w1, w2).to(before.dtype)
        self.assertTrue(torch.allclose(pipe.transformer.transformer_blocks[0].attn.to_q.weight, expected))

    def test_packed_lokr_stays_an_adapter(self):
        import torch
        from diffusers.loaders.lora_pipeline import Krea2LoraLoaderMixin
        from peft.tuners.lokr.layer import LoKrLayer

        import dgenerate.messages as messages
        from dgenerate.pipelinewrapper.lokr import apply_lokr_state_dict

        class Linear4bit(torch.nn.Linear):
            pass

        w1 = torch.zeros(2, 2)
        w1[0, 0] = 1.0
        w2 = torch.ones(6, 3)
        raw = {
            'diffusion_model.blocks.0.attn.wq.lokr_w1': w1,
            'diffusion_model.blocks.0.attn.wq.lokr_w2': w2,
        }
        linear = Linear4bit(6, 12, bias=False)
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.to_q = linear
        pipe = torch.nn.Module()
        pipe.transformer = torch.nn.Module()
        pipe.transformer.transformer_blocks = torch.nn.ModuleList([block])
        pipe.lora_state_dict = Krea2LoraLoaderMixin.lora_state_dict

        before = linear.weight.detach().clone()
        with unittest.mock.patch.object(messages, 'warning') as warning:
            mode = apply_lokr_state_dict(pipe, raw, '0', scale=1.0, fuse=True)
        self.assertEqual(mode, 'lokr')
        layer = pipe.transformer.transformer_blocks[0].attn.to_q
        self.assertIsInstance(layer, LoKrLayer)
        self.assertTrue(torch.equal(layer.get_base_layer().weight, before))
        warning.assert_called_once()
        self.assertIn('Quality may be affected', warning.call_args.args[0])
        self.assertIn('--lora-disk-fuse', warning.call_args.args[0])

    def test_lokr_factorized_w1_applies_alpha(self):
        import torch
        from diffusers.loaders.lora_pipeline import Krea2LoraLoaderMixin
        from dgenerate.pipelinewrapper.lokr import apply_lokr_state_dict

        # lora_dim is 1, so alpha 2 scales the Kronecker product by 2.
        w1_a = torch.tensor([[1.0], [0.0]])
        w1_b = torch.tensor([[1.0, 0.0]])
        w2 = torch.ones(6, 3)
        raw = {
            'diffusion_model.blocks.0.attn.wq.lokr_w1_a': w1_a,
            'diffusion_model.blocks.0.attn.wq.lokr_w1_b': w1_b,
            'diffusion_model.blocks.0.attn.wq.lokr_w2': w2,
            'diffusion_model.blocks.0.attn.wq.alpha': torch.tensor(2.0),
        }
        linear = torch.nn.Linear(6, 12, bias=False)
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.to_q = linear
        pipe = torch.nn.Module()
        pipe.transformer = torch.nn.Module()
        pipe.transformer.transformer_blocks = torch.nn.ModuleList([block])
        pipe.lora_state_dict = Krea2LoraLoaderMixin.lora_state_dict

        before = linear.weight.detach().clone()
        mode = apply_lokr_state_dict(pipe, raw, '0', scale=1.0, fuse=True)
        self.assertEqual(mode, 'fused_lokr')
        w1 = w1_a @ w1_b
        expected = before + (torch.kron(w1, w2) * 2).to(before.dtype)
        self.assertTrue(torch.allclose(pipe.transformer.transformer_blocks[0].attn.to_q.weight, expected))

    def test_sd_lokr_key_maps_through_unet_converter(self):
        import torch
        from diffusers.loaders.lora_pipeline import StableDiffusionLoraLoaderMixin
        from dgenerate.pipelinewrapper.lokr import _probe_modules

        class _Pipe:
            lora_state_dict = StableDiffusionLoraLoaderMixin.lora_state_dict

        stem = 'lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q'
        modules = _probe_modules(_Pipe(), stem)
        self.assertEqual(
            modules,
            ['unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q'])

    def test_zimage_kohya_lora_drops_empty_unet_prefix(self):
        import torch
        from diffusers.loaders.lora_conversion_utils import (
            _convert_non_diffusers_z_image_lora_to_diffusers)
        from dgenerate.pipelinewrapper.uris.lorauri import _collapse_zimage_lora_prefix

        rank = 2
        down = torch.zeros(rank, 4)
        up = torch.zeros(4, rank)
        alpha = torch.tensor(float(rank))
        raw = {}
        for name in (
            'lora_unet__layers_0_attention_to_q',
            'lora_unet__context_refiner_0_feed_forward_w1',
            'lora_unet__noise_refiner_1_attention_to_k',
        ):
            raw[name + '.lora_down.weight'] = down
            raw[name + '.lora_up.weight'] = up
            raw[name + '.alpha'] = alpha

        converted = _convert_non_diffusers_z_image_lora_to_diffusers(raw)
        fixed = _collapse_zimage_lora_prefix(converted)
        self.assertIn('transformer.layers.0.attention.to_q.lora_A.weight', fixed)
        self.assertIn('transformer.context_refiner.0.feed_forward.w1.lora_A.weight', fixed)
        self.assertIn('transformer.noise_refiner.1.attention.to_k.lora_A.weight', fixed)
        self.assertFalse(any('..' in key for key in fixed))

    def test_flow_image_sigma_expressions(self):
        import numpy as np

        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        class _RejectingScheduler:
            def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None):
                raise AssertionError('flow image sigma expressions must not call set_timesteps')

        class _NoSigmasScheduler:
            def set_timesteps(self, num_inference_steps=None):
                pass

        def pipe(class_name, scheduler):
            obj = type(class_name, (), {})()
            obj.scheduler = scheduler
            return obj

        steps = 8
        expected = (np.linspace(1.0, 1.0 / steps, steps) * 0.95).tolist()
        for name in (
                'FluxPipeline',
                'FluxImg2ImgPipeline',
                'FluxInpaintPipeline',
                'FluxFillPipeline',
                'FluxKontextPipeline',
                'FluxKontextInpaintPipeline',
                'FluxControlNetPipeline',
                'Flux2Pipeline',
                'Flux2KleinPipeline',
                'Flux2KleinInpaintPipeline',
                'Flux2KleinKVPipeline',
                'ZImagePipeline',
                'ZImageImg2ImgPipeline',
                'ZImageInpaintPipeline',
                'ZImageControlNetPipeline',
                'ZImageControlNetInpaintPipeline',
                'ZImageOmniPipeline',
                'QwenImagePipeline',
                'QwenImageImg2ImgPipeline',
                'QwenImageInpaintPipeline',
                'QwenImageEditPipeline',
                'QwenImageEditPlusPipeline',
                'QwenImageEditInpaintPipeline',
                'QwenImageLayeredPipeline',
                'QwenImageControlNetPipeline',
                'QwenImageControlNetInpaintPipeline',
                'QwenImage21Pipeline',
                'Flux3ModularPipeline',
                'Krea2Pipeline',
                'HunyuanImagePipeline',
                'HunyuanImageRefinerPipeline',
        ):
            result = PipelineWrapper._sigmas_eval(
                'primary', pipe(name, _RejectingScheduler()), steps, 'sigmas * 0.95')
            self.assertEqual(len(result), steps, name)
            np.testing.assert_allclose(result, expected)

        # Qwen-Image layered writes this form. It is the same sequence.
        np.testing.assert_allclose(
            np.linspace(1.0, 1.0 / steps, steps),
            np.linspace(1.0, 0.0, steps + 1)[:-1])

        csv = PipelineWrapper._sigmas_eval(
            'primary', pipe('ZImagePipeline', _RejectingScheduler()), steps, [0.2, 0.1])
        np.testing.assert_allclose(csv, [0.2, 0.1])

        authored = [1.0, 0.75, 0.5, 0.25]
        qwen21 = pipe('QwenImage21Pipeline', _RejectingScheduler())
        qwen21.config = {'sample_sigmas': authored}
        authored_result = PipelineWrapper._sigmas_eval(
            'primary', qwen21, steps, 'sigmas * 0.95')
        np.testing.assert_allclose(authored_result, (np.array(authored) * 0.95).tolist())

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            PipelineWrapper._sigmas_eval(
                'primary', pipe('QwenImagePipeline', _NoSigmasScheduler()), steps, 'sigmas * 0.95')

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as bad_expr:
            PipelineWrapper._sigmas_eval(
                'primary', pipe('Flux2Pipeline', _RejectingScheduler()), steps, 'sigmas +')
        self.assertIn('Error interpreting sigmas expression', str(bad_expr.exception))

        class _SdScheduler:
            def __init__(self):
                self.called = False
                self.sigmas = None

            def set_timesteps(self, steps=None, sigmas=None):
                self.called = True
                self.sigmas = np.array([0.4, 0.2])

        sdxl = type('StableDiffusionXLPipeline', (), {})()
        sdxl.scheduler = _SdScheduler()
        scaled = PipelineWrapper._sigmas_eval('primary', sdxl, 2, 'sigmas * 2')
        self.assertTrue(sdxl.scheduler.called)
        np.testing.assert_allclose(scaled, [0.8, 0.4])

    def test_unipc_sigmas_are_an_array_and_noise_schedules_are_rejected(self):
        import numpy as np
        from diffusers import UniPCMultistepScheduler

        from dgenerate.pipelinewrapper.pipelines import UnsupportedPipelineConfigError
        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        pipe = type('StableDiffusionPipeline', (), {})()
        pipe.scheduler = UniPCMultistepScheduler()
        with self.assertRaises(UnsupportedPipelineConfigError) as rejected:
            PipelineWrapper._sigmas_eval('primary', pipe, 4, [1.0, 0.5, 0.25])
        self.assertIn('use_flow_sigmas', str(rejected.exception))

        pipe.scheduler = UniPCMultistepScheduler(use_flow_sigmas=True)
        with self.assertRaises(UnsupportedPipelineConfigError) as noise:
            PipelineWrapper._sigmas_eval(
                'primary', pipe, 4, [14.614641, 6.678016, 2.918307, 0.029167])
        self.assertIn('between 0 and 1', str(noise.exception))

        flow = PipelineWrapper._sigmas_eval(
            'primary', pipe, 4, [1.0, 0.75, 0.5, 0.25])
        self.assertIsInstance(flow, np.ndarray)
        self.assertEqual(flow.shape, (4,))

    def test_edm_sigmas_round_trip_through_the_karras_ramp(self):
        import numpy as np
        import torch
        from diffusers import EDMEulerScheduler

        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        source = EDMEulerScheduler()
        source.set_timesteps(8)
        final = source.sigmas[:-1].detach().cpu().numpy()

        pipe = type('StableDiffusionPipeline', (), {})()
        pipe.scheduler = EDMEulerScheduler()
        result = PipelineWrapper._sigmas_eval('primary', pipe, 8, final.tolist())
        self.assertIsInstance(result, torch.Tensor)
        pipe.scheduler.set_timesteps(sigmas=result, device='cpu')
        got = pipe.scheduler.sigmas[:-1].detach().cpu().numpy()
        np.testing.assert_allclose(got, final, rtol=1e-5, atol=1e-6)

        scaled = PipelineWrapper._sigmas_eval('primary', pipe, 8, (final * 2).tolist())
        pipe.scheduler.set_timesteps(sigmas=scaled, device='cpu')
        got = pipe.scheduler.sigmas[:-1].detach().cpu().numpy()
        np.testing.assert_allclose(got, final * 2, rtol=1e-5, atol=1e-5)

    def test_edm_exponential_rejects_custom_sigmas(self):
        from diffusers import EDMEulerScheduler

        from dgenerate.pipelinewrapper.pipelines import UnsupportedPipelineConfigError
        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        pipe = type('StableDiffusionPipeline', (), {})()
        pipe.scheduler = EDMEulerScheduler(sigma_schedule='exponential')
        with self.assertRaises(UnsupportedPipelineConfigError) as rejected:
            PipelineWrapper._sigmas_eval('primary', pipe, 3, [40.0, 4.0, 0.4])
        self.assertIn('sigma-schedule=karras', str(rejected.exception))

    def test_noise_sigmas_must_fit_the_checkpoint_schedule(self):
        from diffusers import EulerDiscreteScheduler

        from dgenerate.pipelinewrapper.pipelines import UnsupportedPipelineConfigError
        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        pipe = type('StableDiffusionPipeline', (), {})()
        pipe.scheduler = EulerDiscreteScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear')

        with self.assertRaises(UnsupportedPipelineConfigError) as high:
            PipelineWrapper._sigmas_eval('primary', pipe, 4, [20.0, 6.0, 2.0, 0.1])
        self.assertIn('at most 14.6', str(high.exception))

        with self.assertRaises(UnsupportedPipelineConfigError) as tied:
            PipelineWrapper._sigmas_eval(
                'primary', pipe, 4, [14.0, 6.0, 6.0000000001, 0.1])
        self.assertIn('float32', str(tied.exception))

        accepted = PipelineWrapper._sigmas_eval(
            'primary', pipe, 4, [14.614641, 6.678016, 2.918307, 0.029167])
        pipe.scheduler.set_timesteps(sigmas=accepted, device='cpu')
        timesteps = pipe.scheduler.timesteps.tolist()
        self.assertEqual(len(timesteps), 4)
        self.assertEqual(len(set(timesteps)), len(timesteps))
        self.assertEqual(float(pipe.scheduler.sigmas[-1]), 0.0)

        pipe.scheduler = EulerDiscreteScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear',
            timestep_type='continuous', prediction_type='v_prediction')
        PipelineWrapper._sigmas_eval('primary', pipe, 3, [40.0, 10.0, 1.0])

    def test_an_identity_sigma_expression_keeps_the_default_schedule(self):
        import numpy as np
        from diffusers import (
            EulerDiscreteScheduler,
            FlowMatchEulerDiscreteScheduler,
            UniPCMultistepScheduler,
        )

        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        def sigmas_of(scheduler, **kwargs):
            scheduler.set_timesteps(device='cpu', **kwargs)
            return scheduler.sigmas.detach().cpu().numpy()

        cases = (
            (lambda: FlowMatchEulerDiscreteScheduler(shift=3.0), {}),
            (lambda: FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True), {'mu': 0.0}),
            (lambda: UniPCMultistepScheduler(
                use_flow_sigmas=True, flow_shift=3.0, prediction_type='flow_prediction'), {}),
            (lambda: EulerDiscreteScheduler(
                beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear'), {}),
        )
        for make, extra in cases:
            with self.subTest(scheduler=make().__class__.__name__, extra=extra):
                expected = sigmas_of(make(), num_inference_steps=6, **extra)
                pipe = type('StableDiffusion3Pipeline', (), {})()
                pipe.scheduler = make()
                result = PipelineWrapper._sigmas_eval('primary', pipe, 6, 'sigmas')
                steps = len(result) - (1 if float(result[-1]) == 0.0 else 0)
                self.assertEqual(steps, 6)
                got = sigmas_of(pipe.scheduler, sigmas=result, **extra)
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_dynamic_shifting_sigmas_are_probed_with_mu(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        pipe = type('StableDiffusion3Pipeline', (), {})()
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        result = PipelineWrapper._sigmas_eval('primary', pipe, 3, [1.0, 0.5, 0.25])
        self.assertEqual(len(result), 3)

    def test_prompt_length_warning_uses_pipeline_limit_for_processors(self):
        class _Inner:
            model_max_length = 100000

            def tokenize(self, text):
                return text.split()

        class _Processor:
            def __init__(self):
                self.tokenizer = _Inner()

        class Flux2Pipeline:
            def __init__(self):
                self.tokenizer = _Processor()
                self.tokenizer_max_length = 4

        with patch('dgenerate.pipelinewrapper.pipelines._messages.warning') as warning:
            _pipelines._warn_prompt_lengths(
                Flux2Pipeline(), prompt='one two three four five')
        warning.assert_called_once()
        self.assertIn('of 4', warning.call_args.args[0])

        with patch('dgenerate.pipelinewrapper.pipelines._messages.warning') as warning:
            _pipelines._warn_prompt_lengths(Flux2Pipeline(), prompt='one two')
        warning.assert_not_called()

        class _Clip:
            model_max_length = 3

            def tokenize(self, text):
                return text.split()

        class StableDiffusionPipeline:
            def __init__(self):
                self.tokenizer = _Clip()
                self.tokenizer_max_length = 77

        with patch('dgenerate.pipelinewrapper.pipelines._messages.warning') as warning:
            _pipelines._warn_prompt_lengths(
                StableDiffusionPipeline(), prompt='one two three four')
        warning.assert_called_once()
        self.assertIn('of 3', warning.call_args.args[0])

    def test_adetailer_inpaint_where_it_exists(self):
        import PIL.Image

        from dgenerate.extras.asdff.base import AdPipelineBase, adetailer_flow_inpaint_spec

        self.assertEqual(
            _pipelinewrapper.ADETAILER_INPAINT_MODEL_TYPES,
            ('sd', 'sdxl', 'kolors', 'sd3', 'flux', 'flux-fill', 'flux2',
             'z-image', 'qwen-image', 'qwen-image-edit'))
        klein = adetailer_flow_inpaint_spec('Flux2KleinPipeline')
        self.assertIs(klein.pipeline_class, diffusers.Flux2KleinInpaintPipeline)
        self.assertFalse(klein.negative_prompt)
        self.assertTrue(klein.distilled_from_config)
        self.assertIs(
            adetailer_flow_inpaint_spec('ZImageControlNetPipeline').pipeline_class,
            diffusers.ZImageInpaintPipeline)
        qwen = adetailer_flow_inpaint_spec('QwenImagePipeline')
        self.assertIs(qwen.pipeline_class, diffusers.QwenImageInpaintPipeline)
        self.assertTrue(qwen.qwen_guidance)
        edit = adetailer_flow_inpaint_spec('QwenImageEditPipeline')
        self.assertIs(edit.pipeline_class, diffusers.QwenImageEditInpaintPipeline)
        self.assertTrue(edit.needs_processor)
        self.assertIsNone(adetailer_flow_inpaint_spec('FluxPipeline'))
        self.assertTrue(_pipelinewrapper.model_type_supports_adetailer('z-image'))
        self.assertTrue(_pipelinewrapper.model_type_supports_adetailer('flux2'))
        self.assertFalse(_pipelinewrapper.model_type_supports_adetailer('z-image-omni'))
        self.assertFalse(_pipelinewrapper.model_type_supports_adetailer('qwen-image-layered'))
        self.assertFalse(_pipelinewrapper.model_type_supports_adetailer('flux2-klein-kv'))

        for name, needle in (
                ('Flux2Pipeline', 'Klein'),
                ('Flux2KleinKVPipeline', 'Klein KV'),
                ('ZImageOmniPipeline', 'Omni'),
                ('QwenImageLayeredPipeline', 'Layered'),
                ('QwenImageEditPlusPipeline', 'edit-plus'),
        ):
            with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as raised:
                adetailer_flow_inpaint_spec(name)
            self.assertIn(needle, str(raised.exception))

        beach = 'examples/media/beach.jpg'
        detector = ['Bingsu/adetailer;weight-name=face_yolov8n.pt']
        for model_path, model_type in (
                ('black-forest-labs/FLUX.2-klein-4B', _pipelinewrapper.ModelType.FLUX2),
                ('Tongyi-MAI/Z-Image-Turbo', _pipelinewrapper.ModelType.Z_IMAGE),
                ('Qwen/Qwen-Image', _pipelinewrapper.ModelType.QWEN_IMAGE),
                ('Qwen/Qwen-Image-Edit', _pipelinewrapper.ModelType.QWEN_IMAGE_EDIT),
        ):
            _config(
                model_path=model_path,
                model_type=model_type,
                image_seeds=[beach],
                image_seed_strengths=[0.4],
                adetailer_detector_uris=detector,
                prompts=['a face']).check()

        for model_path, model_type in (
                ('Tongyi-MAI/Z-Image-Omni-Base', _pipelinewrapper.ModelType.Z_IMAGE_OMNI),
                ('Qwen/Qwen-Image-Layered', _pipelinewrapper.ModelType.QWEN_IMAGE_LAYERED),
                ('black-forest-labs/FLUX.2-klein-9b-kv', _pipelinewrapper.ModelType.FLUX2_KLEIN_KV),
        ):
            with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
                _config(
                    model_path=model_path,
                    model_type=model_type,
                    image_seeds=[beach],
                    adetailer_detector_uris=detector,
                    prompts=['a face']).check()
            self.assertIn('no inpaint', str(raised.exception))

        class Flux2KleinInpaintPipeline:
            def __call__(
                    self, image=None, mask_image=None, prompt=None,
                    strength=None, guidance_scale=None, height=None, width=None):
                return None

        pipe = AdPipelineBase(Flux2KleinInpaintPipeline())
        pipe.auto_detect_pipe = False
        prepared = pipe._get_inpaint_args({
            'prompt': 'a face',
            'negative_prompt': 'blur',
            'width': 1024,
            'height': 1024,
            'strength': 0.4,
            'guidance_scale': 1.0,
        })
        self.assertNotIn('negative_prompt', prepared)
        self.assertNotIn('width', prepared)
        self.assertNotIn('height', prepared)
        self.assertEqual(prepared['strength'], 0.4)

        image = PIL.Image.new('RGB', (30, 20), 'red')
        mask = PIL.Image.new('L', (30, 20), 255)
        captured = {}

        def fake_call(pipeline, device, prompt_weighter=None, **kwargs):
            captured['size'] = kwargs['image'].size
            captured['mask'] = kwargs['mask_image'].size
            captured['width'] = kwargs['width']
            captured['height'] = kwargs['height']
            return [[kwargs['image']]]

        with patch('dgenerate.extras.asdff.base._pipelinewrapper.call_pipeline', fake_call):
            result = pipe.process_inpainting(
                {'prompt': 'a face', 'width': 64, 'height': 64},
                image, None, mask, (0, 0, 30, 20), 'cpu')
        self.assertEqual(captured['size'], (32, 32))
        self.assertEqual(captured['mask'], captured['size'])
        self.assertEqual(captured['width'], captured['size'][0])
        self.assertEqual(captured['height'], captured['size'][1])
        self.assertEqual(captured['width'] % 16, 0)
        self.assertEqual(captured['height'] % 16, 0)
        self.assertEqual(result.size, (30, 20))

    def test_qwen_quant_keeps_modulation_full_precision(self):
        import diffusers

        from dgenerate.pipelinewrapper.quant_skips import apply_architecture_quant_skips

        bnb = diffusers.BitsAndBytesConfig(load_in_4bit=True)
        apply_architecture_quant_skips(bnb, diffusers.QwenImageTransformer2DModel)
        skipped = bnb.llm_int8_skip_modules
        self.assertIn('norm_out', skipped)
        self.assertIn('proj_out', skipped)
        self.assertIn('time_text_embed', skipped)
        self.assertIn('transformer_blocks.0.img_mod.1', skipped)
        self.assertIn('transformer_blocks.0.txt_mod.1', skipped)

        class Config:
            modules_to_not_convert = []

        sdnq = Config()
        apply_architecture_quant_skips(sdnq, 'QwenImageTransformer2DModel')
        self.assertIn('transformer_blocks.0.txt_mod.1.weight', sdnq.modules_to_not_convert)

        # ControlNet reuses the block stack; skips apply when it is quantized.
        cn = diffusers.BitsAndBytesConfig(load_in_4bit=True)
        apply_architecture_quant_skips(cn, diffusers.QwenImageControlNetModel)
        cn_skipped = cn.llm_int8_skip_modules
        self.assertIn('time_text_embed', cn_skipped)
        self.assertIn('transformer_blocks.0.img_mod.1', cn_skipped)
        self.assertIn('transformer_blocks.0.txt_mod.1', cn_skipped)
        self.assertNotIn('norm_out', cn_skipped)
        self.assertNotIn('proj_out', cn_skipped)

        cn_sdnq = Config()
        apply_architecture_quant_skips(cn_sdnq, 'QwenImageControlNetModel')
        self.assertIn(
            'transformer_blocks.0.txt_mod.1.weight',
            cn_sdnq.modules_to_not_convert)

        # Wan-Animate aliases reuse WanTransformer3DModel skips for BnB/SDNQ.
        animate = diffusers.BitsAndBytesConfig(load_in_4bit=True)
        apply_architecture_quant_skips(animate, 'WanAnimateTransformer3DModel')
        animate_skipped = animate.llm_int8_skip_modules
        self.assertIn('scale_shift_table', animate_skipped)
        self.assertIn('patch_embedding', animate_skipped)

        animate2_sdnq = Config()
        apply_architecture_quant_skips(
            animate2_sdnq, 'WanAnimate2Transformer3DModel')
        self.assertIn('scale_shift_table', animate2_sdnq.modules_to_not_convert)
        self.assertIn('condition_embedder', animate2_sdnq.modules_to_not_convert)

        # LTX-Video (1.x) is absent from SDNQ's table; keep embeds/projections.
        ltx1 = diffusers.BitsAndBytesConfig(load_in_4bit=True)
        apply_architecture_quant_skips(ltx1, 'LTXVideoTransformer3DModel')
        ltx1_skipped = ltx1.llm_int8_skip_modules
        self.assertIn('time_embed', ltx1_skipped)
        self.assertIn('caption_projection', ltx1_skipped)
        self.assertIn('proj_in', ltx1_skipped)
        self.assertIn('proj_out', ltx1_skipped)
        self.assertIn('scale_shift_table', ltx1_skipped)
        self.assertIn('norm_out', ltx1_skipped)

        ltx1_sdnq = Config()
        apply_architecture_quant_skips(ltx1_sdnq, 'LTXVideoTransformer3DModel')
        self.assertIn('time_embed', ltx1_sdnq.modules_to_not_convert)
        self.assertIn('scale_shift_table', ltx1_sdnq.modules_to_not_convert)


class SeedArgs:
    def __init__(self, images=None, reference_images=None, mask_images=None):
        self.images = images
        self.reference_images = reference_images
        self.mask_images = mask_images

    def determine_pipeline_type(self):
        if self.images is not None and self.mask_images is not None:
            return _pipelinewrapper.PipelineType.INPAINT
        if self.images is not None:
            return _pipelinewrapper.PipelineType.IMG2IMG
        return _pipelinewrapper.PipelineType.TXT2IMG


class TestConditionImagePipelineType(unittest.TestCase):
    def test_kandinsky_reference_image_selects_the_edit_pipeline(self):
        kind = _pipelinewrapper.PipelineWrapper._resolve_pipeline_type(
            SeedArgs(reference_images=['diner.png']),
            _pipelinewrapper.ModelType.KANDINSKY5_IMAGE,
            None)
        self.assertIs(kind, _pipelinewrapper.PipelineType.IMG2IMG)

    def test_kandinsky_without_an_image_stays_text_to_image(self):
        kind = _pipelinewrapper.PipelineWrapper._resolve_pipeline_type(
            SeedArgs(),
            _pipelinewrapper.ModelType.KANDINSKY5_IMAGE,
            None)
        self.assertIs(kind, _pipelinewrapper.PipelineType.TXT2IMG)

    def test_flux2_reference_image_stays_text_to_image(self):
        kind = _pipelinewrapper.PipelineWrapper._resolve_pipeline_type(
            SeedArgs(reference_images=['style.png']),
            _pipelinewrapper.ModelType.FLUX2,
            None)
        self.assertIs(kind, _pipelinewrapper.PipelineType.TXT2IMG)


class TestFlowImageTimesteps(unittest.TestCase):
    def test_timesteps_eval(self):
        import numpy as np
        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        class _Scheduler:
            def set_timesteps(self, num_inference_steps=None, timesteps=None):
                self.timesteps = np.array([1000, 500, 0])[:num_inference_steps or 3]

        class _Pipeline:
            pass

        pipe = _Pipeline()
        pipe.scheduler = _Scheduler()

        self.assertEqual(
            PipelineWrapper._timesteps_eval('primary', pipe, 2, [100, 50]),
            [100, 50])
        self.assertEqual(
            PipelineWrapper._timesteps_eval('primary', pipe, 2, 'timesteps[::2]'),
            [1000])

        class _NoTimestepsScheduler:
            def set_timesteps(self, num_inference_steps=None):
                pass

        pipe2 = _Pipeline()
        pipe2.scheduler = _NoTimestepsScheduler()
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            PipelineWrapper._timesteps_eval('primary', pipe2, 2, 'timesteps[::2]')

        # Reading the default schedule for an expression leaves the scheduler as it was.
        pipe.scheduler.timesteps = np.array([7, 3])
        PipelineWrapper._timesteps_eval('primary', pipe, 3, 'timesteps[1:]')
        self.assertEqual(pipe.scheduler.timesteps.tolist(), [7, 3])

        for invalid in ([], [10.5], [-1], [500, 500], 'timesteps[::-1]', '5'):
            with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
                PipelineWrapper._timesteps_eval('primary', pipe, 3, invalid)

        # An expression on an integer scheduler rounds to whole timesteps.
        self.assertEqual(
            PipelineWrapper._timesteps_eval('primary', pipe, 3, 'timesteps * 0.9 + 0.3'),
            [900, 450, 0])

    def test_timesteps_follow_each_scheduler(self):
        import diffusers

        from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

        noise = dict(beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear')
        cases = (
            diffusers.DDPMScheduler(**noise),
            diffusers.DPMSolverMultistepScheduler(**noise),
            diffusers.EulerDiscreteScheduler(**noise),
            diffusers.HeunDiscreteScheduler(**noise),
            diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0),
            diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
        )
        for scheduler in cases:
            with self.subTest(scheduler=scheduler.__class__.__name__,
                              dynamic=scheduler.config.get('use_dynamic_shifting', False)):
                pipe = type('StableDiffusionPipeline', (), {})()
                pipe.scheduler = scheduler
                same = PipelineWrapper._timesteps_eval('primary', pipe, 6, 'timesteps')
                self.assertEqual(len(same), 6)
                self.assertTrue(all(a > b for a, b in zip(same, same[1:])))

                limit = 1000 if scheduler.__class__.__name__.startswith('FlowMatch') else 999
                PipelineWrapper._timesteps_eval('primary', pipe, 3, [limit, 500, 1])
                with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
                    PipelineWrapper._timesteps_eval('primary', pipe, 3, [limit + 1, 500, 1])
                with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
                    PipelineWrapper._timesteps_eval('primary', pipe, 3, [900, 900, 1])

    def test_flow_match_sigmas_follow_custom_timesteps(self):
        import diffusers
        import numpy as np

        import dgenerate.pipelinewrapper.videopipelines.schedules as schedules

        custom = [999, 800, 400, 1]
        expected = [value / 1000 for value in custom] + [0.0]
        for make, extra in (
                (lambda: diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0), {}),
                (lambda: diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
                 {'mu': 1.2})):
            scheduler = make()
            with schedules._flow_timesteps_pinned(scheduler):
                scheduler.set_timesteps(timesteps=custom, device='cpu', **extra)
            np.testing.assert_allclose(scheduler.timesteps.numpy(), custom, atol=1e-3)
            np.testing.assert_allclose(scheduler.sigmas.numpy(), expected, atol=1e-6)
            self.assertNotIn('set_timesteps', scheduler.__dict__)

            forced = make()
            with schedules._forced_scheduler_timesteps(forced, custom):
                forced.set_timesteps(4, device='cpu', **extra)
            np.testing.assert_allclose(forced.sigmas.numpy(), expected, atol=1e-6)

    def test_video_timesteps_are_checked(self):
        import diffusers

        import dgenerate.pipelinewrapper.videopipelines.schedules as schedules

        scheduler = diffusers.FlowMatchEulerDiscreteScheduler()
        self.assertEqual(schedules._check_timesteps([1000, 500, 0], scheduler, 'Wan'), [1000, 500, 0])
        for invalid in ([], [1001, 500], [500, 600], [500, 500]):
            with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
                schedules._check_timesteps(invalid, scheduler, 'Wan')


if __name__ == '__main__':
    unittest.main()
