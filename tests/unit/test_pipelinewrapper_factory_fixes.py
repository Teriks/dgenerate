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

    def test_independent_condition_references_keep_their_own_sizes(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='black-forest-labs/FLUX.2-dev',
            model_type=_enums.ModelType.FLUX2,
            device='cpu',
        )
        first = PIL.Image.new('RGB', (100, 50), color='red')
        second = PIL.Image.new('RGB', (40, 90), color='blue')
        args = _arguments.GenerationArguments()
        args.aspect_correct = True
        args.reference_images = [first, second]
        wrapper._resize_condition_reference_images(args)
        self.assertNotEqual(args.reference_images[0].size, args.reference_images[1].size)
        self.assertEqual(args.reference_images[0].size[0] > args.reference_images[0].size[1], True)
        self.assertEqual(args.reference_images[1].size[1] > args.reference_images[1].size[0], True)

        sized = _arguments.GenerationArguments()
        sized.width = 64
        sized.height = 64
        sized.aspect_correct = False
        sized.reference_images = [first, second]
        wrapper._resize_condition_reference_images(sized)
        self.assertEqual(sized.reference_images[0].size, (64, 64))
        self.assertEqual(sized.reference_images[1].size, (64, 64))

    def test_qwen_layered_library_rgba_keeps_alpha(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='Qwen/Qwen-Image-Layered',
            model_type=_enums.ModelType.QWEN_IMAGE_LAYERED,
            device='cpu',
        )
        rgba = PIL.Image.new('RGBA', (64, 64), color=(255, 0, 0, 0))
        args = _arguments.GenerationArguments()
        args.reference_images = [rgba]
        wrapper._resize_condition_reference_images(args)
        kept = args.reference_images[0]
        self.assertEqual(kept.mode, 'RGBA')
        self.assertEqual(kept.getpixel((0, 0)), (255, 0, 0, 0))
        layered = wrapper._qwen_layered_reference_images(args.reference_images)
        self.assertEqual(layered[0].getpixel((0, 0)), (255, 0, 0, 0))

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

    def test_hydit_help_with_seeds_keeps_hydit_classes(self):
        import dgenerate.extras.hydit as _hydit

        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.HYDIT,
                _enums.PipelineType.IMG2IMG,
                help_mode=True),
            _hydit.HunyuanDiTPipeline)
        self.assertIs(
            _pipelines.get_pipeline_class(
                _enums.ModelType.HYDIT,
                _enums.PipelineType.INPAINT,
                help_mode=True),
            _hydit.HunyuanDiTPipeline)
        self.assertIsNot(
            _pipelines.get_pipeline_class(
                _enums.ModelType.HYDIT,
                _enums.PipelineType.IMG2IMG,
                help_mode=True),
            diffusers.StableDiffusionImg2ImgPipeline)

        wrapper = _wrapper.PipelineWrapper(
            model_path='Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers',
            model_type=_enums.ModelType.HYDIT,
            device='cpu',
        )
        args = _arguments.GenerationArguments()
        args.scheduler_uri = 'help'
        args.images = [PIL.Image.new('RGB', (64, 64), color='green')]
        text = wrapper._argument_help_check(args)
        self.assertIn('Schedulers compatible with:', text)
        self.assertNotIn('PNDMScheduler', text)

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                _enums.ModelType.HYDIT, _enums.PipelineType.IMG2IMG)

    def test_create_pipeline_rejects_video_model_types(self):
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError) as raised:
            _pipelines.create_pipeline(
                model_path='Wan-AI/Wan2.1-T2V-1.3B-Diffusers',
                model_type=_enums.ModelType.WAN,
                device='cpu',
                local_files_only=True)
        self.assertIn('video model', str(raised.exception))
        self.assertIs(
            _pipelines.get_pipeline_class(_enums.ModelType.WAN),
            diffusers.WanPipeline)

    def test_sd_family_builtin_vae_receives_auth_token(self):
        source = inspect.getsource(_pipelines._load_sd_family_embedded_or_builtin_vae)
        self.assertIn('auth_token=auth_token', source)
        with open(_pipelines.__file__, encoding='utf-8') as handle:
            call_source = handle.read()
        self.assertIn('load_embedded=_load_embedded_vae', call_source)
        self.assertIn('auth_token=auth_token', call_source)

        captured = {}

        def fake_builtin(model_type, dtype, model_path=None, *,
                         local_files_only=False, auth_token=None):
            captured['auth_token'] = auth_token
            captured['model_path'] = model_path
            return mock.Mock(model='sd2-community/stable-diffusion-2-1', subfolder='vae')

        def missing():
            raise _pipelines._d_exceptions.ModelNotFoundError('no vae')

        with mock.patch.object(
                _pipelines._singlefilecompat,
                '_sd_family_should_load_builtin_vae',
                return_value=True), \
                mock.patch.object(
                    _pipelines._singlefilecompat,
                    '_sd_family_builtin_vae_uri',
                    side_effect=fake_builtin), \
                mock.patch.object(_pipelines._messages, 'warning'):
            _pipelines._load_sd_family_embedded_or_builtin_vae(
                load_vae=lambda uri: 'vae',
                vae_uri=None,
                model_type=_enums.ModelType.SD,
                local_files_only=False,
                dtype=_enums.DataType.FLOAT16,
                model_path='stabilityai/stable-diffusion-2-1',
                load_embedded=missing,
                auth_token='secret-token')
        self.assertEqual(captured['auth_token'], 'secret-token')

    def test_adetailer_batch_does_not_divide_or_duplicate(self):
        first = PIL.Image.new('RGB', (8, 8), color='red')
        second = PIL.Image.new('RGB', (8, 8), color='blue')
        expanded = _wrapper.PipelineWrapper._adetailer_batch_images(
            [first], 2, expand=True)
        self.assertEqual(expanded, [first, first])

        kept = _wrapper.PipelineWrapper._adetailer_batch_images(
            [first], 2, expand=False)
        self.assertEqual(kept, [first])

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _wrapper.PipelineWrapper._adetailer_batch_images([], 2, expand=False)
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _wrapper.PipelineWrapper._adetailer_batch_images(None, 2, expand=True)

        wrapper = _wrapper.PipelineWrapper(
            model_path='runwayml/stable-diffusion-v1-5',
            model_type=_enums.ModelType.SD,
            adetailer_detector_uris=['face_yolov8n.pt', 'hand_yolov8n.pt'],
            device='cpu',
        )
        wrapper._pipeline = object()
        outputs = [
            mock.Mock(images=[first]),
            mock.Mock(images=[first, second]),
        ]
        seen = []

        class _FakeAd:
            def __init__(self, pipe):
                self.auto_detect_pipe = True
                self.crop_control_image = False

            def __call__(self, **kwargs):
                seen.append(list(kwargs['images']))
                return outputs[len(seen) - 1]

        args = _arguments.GenerationArguments()
        with mock.patch.object(_wrapper._asdff_base, 'AdPipelineBase', _FakeAd), \
                mock.patch.object(
                    _wrapper._pipelines, 'cache_dit_context',
                    mock.MagicMock()), \
                mock.patch.object(
                    wrapper, '_dype_context', mock.MagicMock()), \
                mock.patch.object(
                    wrapper, '_forced_schedule_context', mock.MagicMock()), \
                mock.patch.object(
                    wrapper, '_create_pipeline_result',
                    side_effect=lambda output, **kwargs: output):
            wrapper._parsed_adetailer_detector_uris[0].get_model_path = (
                lambda **kwargs: 'face')
            wrapper._parsed_adetailer_detector_uris[1].get_model_path = (
                lambda **kwargs: 'hand')
            wrapper._call_asdff(
                user_args=args,
                prompt_weighter=None,
                pipeline_args={'image': [first, second]},
                batch_size=2)
        self.assertEqual(seen[0], [first, second])
        self.assertEqual(seen[1], [first])


if __name__ == '__main__':
    unittest.main()
