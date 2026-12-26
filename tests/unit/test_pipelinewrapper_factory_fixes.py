"""Unit tests for PipelineWrapper and pipeline factory review fixes."""

import inspect
import unittest
from unittest import mock

import diffusers
import PIL.Image

import dgenerate.pipelinewrapper.arguments as _arguments
import dgenerate.pipelinewrapper.constants as _constants
import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.pipelines as _pipelines
import dgenerate.pipelinewrapper.sampling as _sampling
import dgenerate.pipelinewrapper.wrapper as _wrapper
import dgenerate.extras.ultraedit as _ultraedit


def _qwen_args():
    args = _arguments.GenerationArguments()
    args.guidance_scale = None
    args.inference_steps = None
    return args


class TestPipelineWrapperFactoryFixes(unittest.TestCase):
    def test_qwen_omitted_guidance_uses_true_cfg_scale(self):
        classes = (
            diffusers.QwenImagePipeline,
            diffusers.QwenImageImg2ImgPipeline,
            diffusers.QwenImageInpaintPipeline,
            diffusers.QwenImageControlNetPipeline,
            diffusers.QwenImageControlNetInpaintPipeline,
            diffusers.QwenImageEditPipeline,
            diffusers.QwenImageLayeredPipeline,
        )
        for pipeline_cls in classes:
            with self.subTest(pipeline=pipeline_cls.__name__):
                signature = inspect.signature(pipeline_cls.__call__)
                self.assertEqual(signature.parameters['true_cfg_scale'].default, 4.0)
                guidance_default = signature.parameters['guidance_scale'].default
                self.assertIn(guidance_default, (None, 1.0))

                args = _qwen_args()
                _wrapper._resolve_omitted_sampling(
                    args, _enums.ModelType.QWEN_IMAGE, pipeline_cls)
                self.assertEqual(args.guidance_scale, 4.0)
                self.assertNotEqual(args.guidance_scale, 5.0)
                self.assertNotEqual(args.guidance_scale, 1.0)

        omitted = _qwen_args()
        _wrapper._resolve_omitted_sampling(
            omitted, _enums.ModelType.QWEN_IMAGE, None)
        self.assertEqual(omitted.guidance_scale, 4.0)

        control_inpaint = _qwen_args()
        _wrapper._resolve_omitted_sampling(
            control_inpaint, _enums.ModelType.QWEN_IMAGE,
            diffusers.QwenImageControlNetInpaintPipeline)
        self.assertEqual(control_inpaint.guidance_scale, 4.0)

        explicit = _qwen_args()
        explicit.guidance_scale = 2.5
        _sampling.resolved_qwen_image_guidance_scale(
            diffusers.QwenImagePipeline, explicit)
        self.assertEqual(explicit.guidance_scale, 2.5)

        self.assertEqual(_constants.DEFAULT_QWEN_IMAGE_TRUE_CFG_SCALE, 4.0)

    def test_qwen_image_21_omitted_guidance_stays_one(self):
        signature = inspect.signature(diffusers.QwenImage21Pipeline.__call__)
        self.assertEqual(signature.parameters['true_cfg_scale'].default, 1.0)

        args = _qwen_args()
        _wrapper._resolve_omitted_sampling(
            args, _enums.ModelType.QWEN_IMAGE_21, diffusers.QwenImage21Pipeline)
        self.assertEqual(args.guidance_scale, 1.0)

    def test_lazy_init_rebuilds_when_pag_usage_changes(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='runwayml/stable-diffusion-v1-5',
            model_type=_enums.ModelType.SD,
            device='cpu',
        )
        wrapper._pipeline = object()
        wrapper._pipeline_type = _enums.PipelineType.TXT2IMG
        wrapper._pipeline_pag = False
        wrapper._sdxl_refiner_pag = False

        args = _arguments.GenerationArguments()
        self.assertFalse(wrapper._lazy_init_pipeline(args))

        args.pag_scale = 3.0
        with mock.patch.object(
                _pipelines, 'PipelineFactory', side_effect=RuntimeError('rebuild')):
            with self.assertRaises(RuntimeError):
                wrapper._lazy_init_pipeline(args)

        wrapper._pipeline_pag = True
        omitted = _arguments.GenerationArguments()
        with mock.patch.object(
                _pipelines, 'PipelineFactory', side_effect=RuntimeError('rebuild')):
            with self.assertRaises(RuntimeError):
                wrapper._lazy_init_pipeline(omitted)

        wrapper._pipeline_pag = True
        args.pag_scale = 3.0
        self.assertFalse(wrapper._lazy_init_pipeline(args))

        wrapper = _wrapper.PipelineWrapper(
            model_path='stabilityai/stable-diffusion-xl-base-1.0',
            model_type=_enums.ModelType.SDXL,
            sdxl_refiner_uri='stabilityai/stable-diffusion-xl-refiner-1.0',
            device='cpu',
        )
        wrapper._pipeline = object()
        wrapper._pipeline_type = _enums.PipelineType.TXT2IMG
        wrapper._pipeline_pag = False
        wrapper._sdxl_refiner_pag = False
        refiner_args = _arguments.GenerationArguments()
        refiner_args.sdxl_refiner_pag_scale = 3.0
        with mock.patch.object(
                _pipelines, 'PipelineFactory', side_effect=RuntimeError('rebuild')):
            with self.assertRaises(RuntimeError):
                wrapper._lazy_init_pipeline(refiner_args)

    def test_condition_images_promote_to_reference_images(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='black-forest-labs/FLUX.2-dev',
            model_type=_enums.ModelType.FLUX2,
            device='cpu',
        )
        seed = PIL.Image.new('RGB', (64, 48), color='red')
        args = _arguments.GenerationArguments()
        args.images = [seed]
        wrapper._promote_condition_seed_images(args)
        self.assertIsNone(args.images)
        self.assertEqual(args.reference_images, [seed])

        kept = _arguments.GenerationArguments()
        kept.images = [seed]
        kept.reference_images = [seed]
        wrapper._promote_condition_seed_images(kept)
        self.assertEqual(kept.images, [seed])
        self.assertEqual(kept.reference_images, [seed])

        masked = _arguments.GenerationArguments()
        masked.images = [seed]
        masked.mask_images = [PIL.Image.new('RGB', (64, 48), color='white')]
        wrapper._promote_condition_seed_images(masked)
        self.assertEqual(masked.images, [seed])
        self.assertIsNone(masked.reference_images)

        refiner = _wrapper.PipelineWrapper(
            model_path='tencent/HunyuanImage-2.1',
            model_type=_enums.ModelType.HYIMAGE_21_REFINER,
            device='cpu',
        )
        refiner_args = _arguments.GenerationArguments()
        refiner_args.images = [seed]
        refiner._promote_condition_seed_images(refiner_args)
        self.assertEqual(refiner_args.reference_images, [seed])

    def test_condition_reference_images_are_resized(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='Qwen/Qwen-Image-Edit',
            model_type=_enums.ModelType.QWEN_IMAGE_EDIT,
            device='cpu',
        )
        args = _arguments.GenerationArguments()
        args.width = 64
        args.height = 64
        args.aspect_correct = False
        args.reference_images = [PIL.Image.new('RGB', (80, 40), color='blue')]
        wrapper._resize_condition_reference_images(args)
        self.assertEqual(args.reference_images[0].size, (64, 64))

    def test_video_pipeline_class_is_not_stable_diffusion(self):
        expected = {
            _enums.ModelType.WAN: diffusers.WanPipeline,
            _enums.ModelType.WAN_ANIMATE: diffusers.WanAnimatePipeline,
            _enums.ModelType.LTX2: diffusers.LTX2Pipeline,
            _enums.ModelType.LTX_VIDEO: diffusers.LTXPipeline,
            _enums.ModelType.HUNYUAN_VIDEO_15: diffusers.HunyuanVideo15Pipeline,
            _enums.ModelType.MOTIF_VIDEO: diffusers.MotifVideoPipeline,
            _enums.ModelType.KANDINSKY5_VIDEO: diffusers.Kandinsky5T2VPipeline,
            _enums.ModelType.MINIMAX_H3: diffusers.MiniMaxH3ModularPipeline,
        }
        for model_type, pipeline_cls in expected.items():
            with self.subTest(model_type=model_type):
                chosen = _pipelines.get_pipeline_class(model_type)
                self.assertIs(chosen, pipeline_cls)
                self.assertIsNot(chosen, diffusers.StableDiffusionPipeline)

        wrapper = _wrapper.PipelineWrapper(
            model_path='Wan-AI/Wan2.1-T2V-1.3B-Diffusers',
            model_type=_enums.ModelType.WAN,
            device='cpu',
        )
        args = _arguments.GenerationArguments()
        args.scheduler_uri = 'help'
        text = wrapper._argument_help_check(args)
        self.assertIn('FlowMatchEulerDiscreteScheduler', text)
        self.assertIn('UniPCMultistepScheduler', text)
        self.assertNotIn('PNDMScheduler', text)

        ltx = _wrapper.PipelineWrapper(
            model_path='Lightricks/LTX-2',
            model_type=_enums.ModelType.LTX2,
            device='cpu',
        )
        ltx_text = ltx._argument_help_check(args)
        self.assertIn('FlowMatchEulerDiscreteScheduler', ltx_text)
        self.assertNotIn('PNDMScheduler', ltx_text)

    def test_pix2pix_help_mode_keeps_instruct_classes(self):
        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.PIX2PIX,
                _enums.PipelineType.TXT2IMG,
                help_mode=True),
            diffusers.StableDiffusionInstructPix2PixPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.SDXL_PIX2PIX,
                _enums.PipelineType.TXT2IMG,
                help_mode=True),
            diffusers.StableDiffusionXLInstructPix2PixPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.SD3_PIX2PIX,
                _enums.PipelineType.TXT2IMG,
                help_mode=True),
            _ultraedit.StableDiffusion3InstructPix2PixPipeline)

        wrapper = _wrapper.PipelineWrapper(
            model_path='timbrooks/instruct-pix2pix',
            model_type=_enums.ModelType.PIX2PIX,
            device='cpu',
        )
        args = _arguments.GenerationArguments()
        args.scheduler_uri = 'help'
        text = wrapper._argument_help_check(args)
        self.assertIn('Schedulers compatible with:', text)

    def test_flux_fill_and_kontext_scheduler_help_without_seed(self):
        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.FLUX_FILL,
                _enums.PipelineType.TXT2IMG,
                help_mode=True),
            diffusers.FluxFillPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.FLUX_KONTEXT,
                _enums.PipelineType.TXT2IMG,
                help_mode=True),
            diffusers.FluxKontextPipeline)

        fill = _wrapper.PipelineWrapper(
            model_path='black-forest-labs/FLUX.1-Fill-dev',
            model_type=_enums.ModelType.FLUX_FILL,
            device='cpu',
        )
        kontext = _wrapper.PipelineWrapper(
            model_path='black-forest-labs/FLUX.1-Kontext-dev',
            model_type=_enums.ModelType.FLUX_KONTEXT,
            device='cpu',
        )
        args = _arguments.GenerationArguments()
        args.scheduler_uri = 'help'
        self.assertIn('Schedulers compatible with:', fill._argument_help_check(args))
        self.assertIn('Schedulers compatible with:', kontext._argument_help_check(args))

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _enums.ModelType.FLUX_FILL, _enums.PipelineType.TXT2IMG)
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _enums.ModelType.FLUX_KONTEXT, _enums.PipelineType.TXT2IMG)

    def test_video_constructor_rejects_unsupported_adapters(self):
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _wrapper.PipelineWrapper(
                model_path='Wan-AI/Wan2.1-T2V-1.3B-Diffusers',
                model_type=_enums.ModelType.WAN,
                controlnet_uris=['org/control'],
                device='cpu',
            )
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _wrapper.PipelineWrapper(
                model_path='Wan-AI/Wan2.1-T2V-1.3B-Diffusers',
                model_type=_enums.ModelType.WAN,
                t2i_adapter_uris=['org/adapter'],
                device='cpu',
            )
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _wrapper.PipelineWrapper(
                model_path='Wan-AI/Wan2.1-T2V-1.3B-Diffusers',
                model_type=_enums.ModelType.WAN,
                control_lora_uris='org/control-lora',
                device='cpu',
            )
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _wrapper.PipelineWrapper(
                model_path='MiniMaxAI/MiniMax-H3',
                model_type=_enums.ModelType.MINIMAX_H3,
                controlnet_uris=['org/a', 'org/b'],
                device='cpu',
            )
        wrapper = _wrapper.PipelineWrapper(
            model_path='MiniMaxAI/MiniMax-H3',
            model_type=_enums.ModelType.MINIMAX_H3,
            controlnet_uris=['org/fun-control'],
            device='cpu',
        )
        self.assertEqual(wrapper.controlnet_uris, ['org/fun-control'])

    def test_flux2_inpaint_without_class_name_is_rejected(self):
        # CLI preflight omits _class_name, so class lookup still returns Klein
        # inpaint. Loading refuses a missing or non-Klein checkpoint class.
        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.FLUX2, _enums.PipelineType.INPAINT),
            diffusers.Flux2KleinInpaintPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.FLUX2,
                _enums.PipelineType.INPAINT,
                model_class_name='Flux2KleinPipeline'),
            diffusers.Flux2KleinInpaintPipeline)
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _enums.ModelType.FLUX2,
                _enums.PipelineType.INPAINT,
                model_class_name='Flux2Pipeline')

        with open(_pipelines.__file__, encoding='utf-8') as handle:
            source = handle.read()
        self.assertIn('pipeline_type == _enums.PipelineType.INPAINT', source)
        self.assertIn('Flux2KleinKV', source)
        self.assertIn('Use a Flux.2 Klein checkpoint for inpaint.', source)

    def test_cache_dit_rejected_for_unsupported_model_types(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='runwayml/stable-diffusion-v1-5',
            model_type=_enums.ModelType.SD,
            device='cpu',
        )
        args = _arguments.GenerationArguments()
        args.cache_dit = True
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as raised:
            wrapper._auto_cache_dit_check(args)
        self.assertIn('Cache-DiT', str(raised.exception))

        flux = _wrapper.PipelineWrapper(
            model_path='black-forest-labs/FLUX.1-dev',
            model_type=_enums.ModelType.FLUX,
            device='cpu',
        )
        flux._auto_cache_dit_check(args)

    def test_control_lora_uris_string_is_normalized(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='runwayml/stable-diffusion-v1-5',
            model_type=_enums.ModelType.SD,
            control_lora_uris='org/control-lora;scale=0.8',
            device='cpu',
        )
        self.assertEqual(wrapper.control_lora_uris, ['org/control-lora;scale=0.8'])

    def test_quantization_extraction_honors_local_files_only(self):
        create_sig = inspect.signature(
            _pipelines._create_minimal_pipeline_for_component_extraction)
        cache_sig = inspect.signature(_pipelines._cache_components_granular)
        self.assertIn('local_files_only', create_sig.parameters)
        self.assertIn('local_files_only', cache_sig.parameters)

        create_source = inspect.getsource(
            _pipelines._create_minimal_pipeline_for_component_extraction)
        self.assertNotIn('local_files_only=False', create_source)
        self.assertIn('local_files_only=local_files_only', create_source)

        cache_source = inspect.getsource(_pipelines._cache_components_granular)
        self.assertIn('local_files_only=local_files_only', cache_source)


if __name__ == '__main__':
    unittest.main()
