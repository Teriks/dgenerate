import shlex
import sys
import types
import unittest
from unittest import mock

import diffusers
import torch

import dgenerate.arguments as _cli_arguments
import dgenerate.extras.kolors as _kolors
import dgenerate.extras.ras as _ras
import dgenerate.extras.ras.modules.attention_processor as _ras_attn
import dgenerate.extras.ras.utils.ras_manager as _ras_manager
import dgenerate.pipelinewrapper.argreconstruct as _argreconstruct
import dgenerate.pipelinewrapper.arguments as _arguments
import dgenerate.pipelinewrapper.constants as _constants
import dgenerate.pipelinewrapper.denoise_range as _denoise_range
import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.ggufcompat as _ggufcompat
import dgenerate.pipelinewrapper.pipelines as _pipelines
import dgenerate.pipelinewrapper.wrapper as _wrapper
import dgenerate.prompt as _prompt


class TestPipelineWrapperReviewFixes(unittest.TestCase):
    def test_text_encoder_help_alone_and_with_second_model(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='stabilityai/stable-diffusion-xl-base-1.0',
            model_type=_enums.ModelType.SDXL,
            sdxl_refiner_uri='stabilityai/stable-diffusion-xl-refiner-1.0',
            text_encoder_uris=['help'],
            device='cpu',
        )
        text = wrapper._argument_help_check(_arguments.GenerationArguments())
        self.assertIn('Text encoders compatible with: stabilityai/stable-diffusion-xl-base-1.0', text)
        self.assertNotIn('Schedulers compatible with:', text)

        wrapper_both = _wrapper.PipelineWrapper(
            model_path='stabilityai/stable-diffusion-xl-base-1.0',
            model_type=_enums.ModelType.SDXL,
            sdxl_refiner_uri='stabilityai/stable-diffusion-xl-refiner-1.0',
            text_encoder_uris=['help'],
            second_model_text_encoder_uris=['help'],
            device='cpu',
        )
        both = wrapper_both._argument_help_check(_arguments.GenerationArguments())
        self.assertIn('Text encoders compatible with: stabilityai/stable-diffusion-xl-base-1.0', both)
        self.assertIn('Text encoders compatible with: stabilityai/stable-diffusion-xl-refiner-1.0', both)

    def test_wan_second_transformer_rejected_for_wan_animate(self):
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _wrapper.PipelineWrapper(
                model_path='Wan-AI/Wan2.2-Animate-14B-Diffusers',
                model_type=_enums.ModelType.WAN_ANIMATE,
                wan_second_transformer_uri='some/low-noise',
                device='cpu',
            )

    def test_flow_image_rejects_embedded_prompt_weighter(self):
        wrapper = object.__new__(_wrapper.PipelineWrapper)
        wrapper._model_type = _enums.ModelType.FLUX2
        wrapper._check_for_invalid_model_specific_opts = lambda args: None

        user_args = _arguments.GenerationArguments()
        user_args.prompt = _prompt.Prompt.parse('<weighter: compel> a cat')
        self.assertEqual(user_args.prompt.weighter, 'compel')

        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            wrapper._call_torch_flow_image({}, user_args)

    def test_get_pipeline_class_ifs_img2img_and_sd3(self):
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                model_type=_enums.ModelType.IFS_IMG2IMG,
                pipeline_type=_enums.PipelineType.TXT2IMG,
            )
        self.assertIs(
            _pipelines.get_pipeline_class(
                model_type=_enums.ModelType.IFS_IMG2IMG,
                pipeline_type=_enums.PipelineType.TXT2IMG,
                help_mode=True,
            ),
            diffusers.IFImg2ImgSuperResolutionPipeline,
        )
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                model_type=_enums.ModelType.IFS_IMG2IMG,
                pipeline_type=_enums.PipelineType.INPAINT,
            )
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                model_type=_enums.ModelType.SD3,
                pipeline_type=_enums.PipelineType.TXT2IMG,
                controlnet_uris=['InstantX/SD3-Controlnet-Canny'],
                pag=True,
            )
        with self.assertRaises(_pipelines.UnsupportedPipelineConfigError):
            _pipelines.get_pipeline_class(
                model_type=_enums.ModelType.SD3,
                pipeline_type=_enums.PipelineType.INPAINT,
                controlnet_uris=['alimama-creative/SD3-Controlnet-Inpainting'],
            )

    def test_argreconstruct_sdxl_refiner_clip_skip_parses_back(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='stabilityai/stable-diffusion-xl-base-1.0',
            model_type=_enums.ModelType.SDXL,
            sdxl_refiner_uri='stabilityai/stable-diffusion-xl-refiner-1.0',
            device='cpu',
        )
        args = _arguments.GenerationArguments()
        args.prompt = _prompt.Prompt.parse('a cat; blurry')
        args.seed = 42
        args.sdxl_refiner_clip_skip = 2

        cmd = _argreconstruct.gen_dgenerate_command(wrapper, args, omit_device=True)
        self.assertNotIn('--sdxl-refiner-clip-skips', cmd)
        parsed = _cli_arguments.parse_args(shlex.split(cmd)[1:], throw=True, log_error=False)
        reconstructed = next(parsed.iterate_diffusion_args())
        self.assertEqual(reconstructed.sdxl_refiner_clip_skip, 2)
        self.assertEqual(reconstructed.prompt.positive, 'a cat')
        self.assertEqual(reconstructed.prompt.negative, 'blurry')

    def test_kandinsky5_image_gguf_detection(self):
        t2i = _ggufcompat.detect_gguf_layout({
            'visual_transformer_blocks.0.visual_modulation.out_layer.weight': (2560, 15360),
            'visual_transformer_blocks.0.self_attention.to_query.bias': (2560,),
            'visual_embeddings.in_layer.weight': (2560, 64),
        })
        self.assertEqual(t2i.kind, 'kandinsky5')
        self.assertEqual(t2i.config_repo, 'kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers')

        i2i = _ggufcompat.detect_gguf_layout({
            'visual_transformer_blocks.0.visual_modulation.out_layer.weight': (2560, 15360),
            'visual_transformer_blocks.0.self_attention.to_query.bias': (2560,),
            'visual_embeddings.in_layer.weight': (2560 * 132,),
        })
        self.assertEqual(i2i.kind, 'kandinsky5')
        self.assertEqual(i2i.config_repo, 'kandinskylab/Kandinsky-5.0-I2I-Lite-sft-Diffusers')

    def test_ras_flash_attn_guard_and_skip_list_reset(self):
        with mock.patch('importlib.util.find_spec', return_value=None):
            self.assertFalse(_ras.flash_attn_usable())

        stub = types.ModuleType('flash_attn')
        calls = []

        def fake_flash(q, k, v, dropout_p=0.0, causal=False):
            calls.append((q.shape, q.dtype, q.device.type))
            return q

        stub.flash_attn_func = fake_flash

        with mock.patch.dict(sys.modules, {'flash_attn': stub}), \
                mock.patch('importlib.util.find_spec', return_value=object()), \
                mock.patch('torch.cuda.is_available', return_value=True), \
                mock.patch('torch.cuda.get_device_capability', return_value=(7, 5)):
            self.assertFalse(_ras.flash_attn_usable())

        with mock.patch.dict(sys.modules, {'flash_attn': stub}), \
                mock.patch('importlib.util.find_spec', return_value=object()), \
                mock.patch('torch.cuda.is_available', return_value=True), \
                mock.patch('torch.cuda.get_device_capability', return_value=(8, 6)):
            self.assertTrue(_ras.flash_attn_usable())

        # CPU / float32 tensors fall back to SDPA even when the flag is on.
        prev = _ras_manager.MANAGER.replace_with_flash_attn
        try:
            _ras_manager.MANAGER.replace_with_flash_attn = True
            with mock.patch.dict(sys.modules, {'flash_attn': stub}):
                q = torch.randn(1, 2, 4, 8)
                out = _ras_attn._attention(q, q, q)
                self.assertEqual(out.shape, (1, 4, 16))
                self.assertEqual(calls, [])
        finally:
            _ras_manager.MANAGER.replace_with_flash_attn = prev

        # Dynamic skip list must reset on each set_parameters call.
        mgr = _ras_manager.ras_manager()
        ras_args = _ras.RASArgs(
            num_inference_steps=10,
            sample_ratio=0.5,
            skip_num_step=64,
            skip_num_step_length=2,
            height=512,
            width=512,
        )
        mgr.set_parameters(ras_args)
        first = list(mgr.skip_token_num_list)
        mgr.set_parameters(ras_args)
        self.assertEqual(mgr.skip_token_num_list, first)
        self.assertEqual(len(mgr.skip_token_num_list), 10)

    def test_kolors_denoise_range_uses_native_when_supported(self):
        self.assertTrue(_denoise_range._use_native_denoise_range(
            object.__new__(diffusers.KolorsPipeline), 0.0, 0.5, image_is_latents=False))
        self.assertTrue(_denoise_range._use_native_denoise_range(
            object.__new__(diffusers.KolorsImg2ImgPipeline), 0.5, 1.0, image_is_latents=True))
        self.assertFalse(_denoise_range._use_native_denoise_range(
            object.__new__(diffusers.KolorsImg2ImgPipeline), 0.5, 1.0, image_is_latents=False))
        self.assertFalse(_denoise_range._use_native_denoise_range(
            object.__new__(_kolors.KolorsControlNetPipeline), 0.0, 0.5, image_is_latents=False))

    def test_sd_sigma_scheduler_denoise_range_resumption_matches_full_run(self):
        torch.manual_seed(0)
        unet = diffusers.UNet2DConditionModel(
            block_out_channels=(32, 64),
            layers_per_block=1,
            sample_size=32,
            in_channels=4,
            out_channels=4,
            down_block_types=('DownBlock2D', 'CrossAttnDownBlock2D'),
            up_block_types=('CrossAttnUpBlock2D', 'UpBlock2D'),
            cross_attention_dim=32,
            norm_num_groups=8,
            attention_head_dim=4,
        ).eval()
        vae = diffusers.AutoencoderKL(
            block_out_channels=[32, 64],
            in_channels=3,
            out_channels=3,
            down_block_types=['DownEncoderBlock2D', 'DownEncoderBlock2D'],
            up_block_types=['UpDecoderBlock2D', 'UpDecoderBlock2D'],
            latent_channels=4,
            norm_num_groups=8,
        ).eval()
        pe = torch.randn(1, 77, 32)
        ne = torch.randn(1, 77, 32)
        noise = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(3))
        base = diffusers.EulerDiscreteScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear')

        for scheduler_cls in (diffusers.EulerDiscreteScheduler, diffusers.EDMEulerScheduler):
            with self.subTest(scheduler=scheduler_cls.__name__):
                pipe = diffusers.StableDiffusionPipeline(
                    vae=vae, text_encoder=None, tokenizer=None, unet=unet,
                    scheduler=scheduler_cls.from_config(base.config),
                    safety_checker=None, feature_extractor=None,
                    requires_safety_checker=False,
                )
                pipe.set_progress_bar_config(disable=True)
                call_args = dict(
                    prompt_embeds=pe, negative_prompt_embeds=ne,
                    num_inference_steps=10, height=32, width=32,
                    output_type='latent', guidance_scale=5.0,
                )
                full = pipe(latents=noise.clone(), **call_args).images
                with _denoise_range.denoise_range(pipe, 0.0, 0.5):
                    mid = pipe(latents=noise.clone(), **call_args).images
                with _denoise_range.denoise_range(pipe, 0.5, 1.0):
                    resumed = pipe(latents=mid.clone(), **call_args).images
                self.assertLess((full - resumed).abs().max().item(), 1e-4)

    def test_refiner_deep_cache_uses_refiner_arguments(self):
        # Verify the refiner call passes sdxl_refiner_deep_cache_* (and refiner defaults),
        # not the main model's deep_cache_interval / deep_cache_branch_id.
        import inspect

        source = inspect.getsource(_wrapper.PipelineWrapper._call_torch)
        self.assertIn('user_args.sdxl_refiner_deep_cache_interval', source)
        self.assertIn('user_args.sdxl_refiner_deep_cache_branch_id', source)
        self.assertEqual(_constants.DEFAULT_SDXL_REFINER_DEEP_CACHE_INTERVAL, 5)
        self.assertEqual(_constants.DEFAULT_SDXL_REFINER_DEEP_CACHE_BRANCH_ID, 1)

    def test_minimax_second_model_scheduler_help_lists_audio_scheduler(self):
        wrapper = _wrapper.PipelineWrapper(
            model_path='MiniMaxAI/MiniMax-H3',
            model_type=_enums.ModelType.MINIMAX_H3,
            device='cpu',
        )
        args = _arguments.GenerationArguments()
        args.second_model_scheduler_uri = 'help'
        text = wrapper._argument_help_check(args)
        self.assertIn('MiniMaxH3Scheduler', text)
        self.assertIn('MiniMaxAI/MiniMax-H3', text)
        self.assertNotIn('StableCascade', text)
        self.assertNotIn('PNDMScheduler', text)


if __name__ == '__main__':
    unittest.main()
