import contextlib
import inspect
import io
import json
import math
import os
import tempfile
import types
import unittest
import unittest.mock

import av
import numpy
import PIL.Image
import torch

import dgenerate.arguments as _arguments
import dgenerate.mediainput as _mediainput
import dgenerate.mediaoutput as _mediaoutput
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.pipelinewrapper.videopipelines as _videopipelines
import dgenerate.pipelinewrapper.pipelines as _pipeline_mod
import dgenerate.pipelinewrapper.schedulers as _schedulers_mod
import dgenerate.pipelinewrapper.uris as _uris_mod
import dgenerate.pipelinewrapper.videopipelines.loading as _video_loading
import dgenerate.pipelinewrapper.videopipelines.lora as _video_lora
import dgenerate.pipelinewrapper.videopipelines.ltx as _video_ltx
import dgenerate.pipelinewrapper.videopipelines.ltx.conditions as _ltx_conditions
import dgenerate.pipelinewrapper.videopipelines.ltx.decoder as _ltx_decoder
import dgenerate.pipelinewrapper.videopipelines.ltx.legacy as _ltx_legacy
import dgenerate.pipelinewrapper.videopipelines.media as _video_media
import dgenerate.pipelinewrapper.videopipelines.quantization as _video_quantization
import dgenerate.pipelinewrapper.videopipelines.schedules as _video_schedules
import dgenerate.pipelinewrapper.videopipelines.single_image_video as _single_image_video
import dgenerate.pipelinewrapper.videopipelines.wan as _video_wan
import dgenerate.messages as _messages
import dgenerate.prompt as _prompt
import dgenerate.renderloopconfig as _renderloopconfig


def _config(**values):
    config = _renderloopconfig.RenderLoopConfig()
    for name, value in values.items():
        setattr(config, name, value)
    return config


class TestVideoModels(unittest.TestCase):
    def test_motif_custom_timesteps_bypass_pipeline_sigmas(self):
        import diffusers
        from diffusers.pipelines.motif_video.pipeline_motif_video import retrieve_timesteps

        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        custom = [1000, 700, 300, 50]
        with _video_schedules._forced_scheduler_timesteps(scheduler, custom):
            # Motif always passes its own sigmas, sized to num_inference_steps.
            timesteps, steps = retrieve_timesteps(
                scheduler, len(custom), 'cpu', None,
                sigmas=numpy.linspace(1.0, 1 / len(custom), len(custom)), mu=0.5)
        self.assertEqual(steps, len(custom))
        expected = diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        expected.set_timesteps(timesteps=custom, mu=0.5)
        self.assertTrue(torch.allclose(timesteps, expected.timesteps))
        self.assertNotIn('set_timesteps', vars(scheduler))

    def test_forced_timesteps_follow_scheduler_deepcopy(self):
        import copy
        import diffusers
        from diffusers.pipelines.ltx2.pipeline_ltx2 import retrieve_timesteps

        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        custom = [1000, 600, 200]
        with _video_schedules._forced_scheduler_timesteps(scheduler, custom):
            # LTX-2 copies the scheduler for the audio latents, then sets both.
            audio_scheduler = copy.deepcopy(scheduler)
            audio_timesteps, _ = retrieve_timesteps(
                audio_scheduler, 3, 'cpu', None, sigmas=numpy.linspace(1.0, 1 / 3, 3), mu=0.5)
            timesteps, steps = retrieve_timesteps(
                scheduler, 3, 'cpu', None, sigmas=numpy.linspace(1.0, 1 / 3, 3), mu=0.5)
        self.assertEqual(steps, 3)
        self.assertTrue(torch.allclose(audio_timesteps, timesteps))
        self.assertTrue(torch.allclose(audio_scheduler.timesteps, timesteps))
        self.assertNotIn('set_timesteps', vars(scheduler))

    def test_ltx_default_timesteps_are_unshifted(self):
        from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
        from dgenerate.pipelinewrapper.videopipelines import ltx as _ltx

        class Scheduler:
            config = {'num_train_timesteps': 1000}

        class Pipe:
            scheduler = Scheduler()

        self.assertEqual(_ltx._ltx_default_timesteps(Pipe(), False, 4), [1000, 750, 500, 250])
        self.assertEqual(
            _ltx._ltx_default_timesteps(Pipe(), True, None),
            [round(value * 1000) for value in DISTILLED_SIGMA_VALUES])
        resampled = _ltx._ltx_distilled_sigmas(list(DISTILLED_SIGMA_VALUES), 4)
        self.assertEqual(
            _ltx._ltx_default_timesteps(Pipe(), True, 4),
            [round(value * 1000) for value in resampled])

    @staticmethod
    def _wan_timesteps_call(timesteps, video=True):
        class Scheduler:
            config = {}
            timesteps = numpy.array([5, 1])
            sigmas = numpy.array([1.0, 0.0])
            num_inference_steps = 2

            def set_timesteps(self, num_inference_steps=None, device=None, timesteps=None):
                if timesteps is not None:
                    self.timesteps = numpy.array(timesteps)
                    self.num_inference_steps = len(timesteps)
                    return
                self.timesteps = numpy.linspace(999, 0, num_inference_steps)
                self.num_inference_steps = num_inference_steps

        class Transformer:
            def __init__(self):
                self.config = unittest.mock.Mock(patch_size=(1, 2, 2))

        class Pipe:
            def __init__(self):
                self.scheduler = Scheduler()
                self.transformer = Transformer()
                self.vae_scale_factor_temporal = 4
                self.vae_scale_factor_spatial = 8
                self.config = {}

            def register_to_config(self, **kwargs):
                self.config.update(kwargs)

        pipe = Pipe()
        captured = {}

        def invoke(wrapper, pipeline, kwargs, user_args=None):
            captured['kwargs'] = kwargs
            if 'timesteps' not in kwargs:
                # The text and image pipelines call set_timesteps(steps).
                pipeline.scheduler.set_timesteps(kwargs['num_inference_steps'])
                pipeline.ran_timesteps = [int(value) for value in pipeline.scheduler.timesteps]

            class Output:
                frames = [PIL.Image.new('RGB', (4, 4))]

            return Output()

        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('a fox runs')
        args.inference_steps = 4
        args.guidance_scale = 5
        args.video_fps = 16
        args.width = 832
        args.height = 480
        args.timesteps = timesteps
        if video:
            args.video_frames = [PIL.Image.new('RGB', (832, 480)) for _ in range(5)]

        class Held:
            family = 'wan-t2v'

        Held.pipeline = pipe

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.WAN
            model_cpu_offload = False
            model_sequential_offload = False
            model_path = 'org/wan'
            _revision = None
            _variant = None
            _subfolder = None
            _dtype = None
            _local_files_only = False
            _auth_token = None
            quantizer_uri = None
            quantizer_map = None
            transformer_uri = None
            lora_uris = None
            lora_fuse_scale = None

            def _set_pipeline_strength(self, user_args, kwargs):
                _pipelinewrapper.PipelineWrapper._set_pipeline_strength(
                    self, user_args, kwargs)

        with unittest.mock.patch.object(
                _video_loading, '_create_cached_video_pipeline',
                return_value=Held()), \
                unittest.mock.patch.object(
                    _video_loading, 'pipeline_for_mode',
                    side_effect=lambda pipeline, mode, family: pipeline), \
                unittest.mock.patch.object(
                    _schedulers_mod, 'load_scheduler'), \
                unittest.mock.patch.object(
                    _videopipelines, '_invoke', side_effect=invoke):
            _video_wan._call_wan(Wrapper(), args)
        return captured['kwargs'], args, pipe

    def test_wan_video_timesteps(self):
        kwargs, args, pipe = self._wan_timesteps_call([900, 600, 300])
        self.assertEqual(kwargs['timesteps'], [900, 600, 300])
        self.assertEqual(kwargs['num_inference_steps'], 3)
        self.assertEqual(args.inference_steps, 3)

        kwargs, args, pipe = self._wan_timesteps_call('timesteps[::2]')
        self.assertEqual(kwargs['timesteps'], [999, 333])
        self.assertEqual(kwargs['num_inference_steps'], 2)
        # Reading the default schedule leaves the scheduler as it was.
        self.assertEqual(pipe.scheduler.num_inference_steps, 2)
        self.assertEqual(pipe.scheduler.timesteps.tolist(), [5, 1])

        kwargs, args, pipe = self._wan_timesteps_call([900, 600, 300], video=False)
        self.assertNotIn('timesteps', kwargs)
        self.assertEqual(kwargs['num_inference_steps'], 3)
        self.assertEqual(pipe.ran_timesteps, [900, 600, 300])
        self.assertNotIn('set_timesteps', pipe.scheduler.__dict__)

    def test_timesteps_config_checks(self):
        config = _config(
            model_path='org/sdxl',
            model_type=_pipelinewrapper.ModelType.SDXL,
            inference_steps=[30, 40],
            timesteps=[[999, 500, 0], [999, 750, 500, 250, 0], 'timesteps[::2]'])
        config.check()
        # Each invocation takes its step count from its own schedule.
        self.assertEqual(config.inference_steps, [30, 40])

        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(model_path='org/sdxl', model_type=_pipelinewrapper.ModelType.SDXL,
                    timesteps=[[999, 0]], sigmas=[[1.0, 0.0]]).check()
        for animate in (_pipelinewrapper.ModelType.WAN_ANIMATE,
                        _pipelinewrapper.ModelType.WAN_ANIMATE_2):
            with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
                _config(model_path='org/wan-animate', model_type=animate,
                        timesteps=[[999, 0]]).check()
        # --wan-timesteps was folded into --timesteps.
        with self.assertRaises(_arguments.DgenerateUsageError):
            _arguments.parse_args([
                'org/wan', '--model-type', 'wan', '--prompts', 'a fox',
                '--wan-timesteps', '999,0'], throw=True, log_error=False)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            _config(model_path='org/cascade', model_type=_pipelinewrapper.ModelType.S_CASCADE,
                    timesteps=[[999, 0]]).check()

    def test_wan_vae_model_types(self):
        for model_type in ('wan', 'wan-animate', 'wan-animate-2', 'motif-video'):
            self.assertTrue(_pipelinewrapper.model_type_uses_wan_vae(model_type), model_type)
        for model_type in ('ltx2', 'ltx-video', 'hyvideo-15', 'kandinsky5-video', 'sdxl'):
            self.assertFalse(_pipelinewrapper.model_type_uses_wan_vae(model_type), model_type)

    def test_motif_vae_encode_runs_in_vae_dtype(self):
        import diffusers
        from dgenerate.pipelinewrapper.videopipelines import single_image_video

        vae = diffusers.AutoencoderKLWan(
            base_dim=8, z_dim=4, dim_mult=[1, 1], num_res_blocks=1,
            temperal_downsample=[False]).to(torch.float32)
        frame = torch.randn(1, 3, 1, 16, 16, dtype=torch.bfloat16)
        with self.assertRaises(RuntimeError):
            vae.encode(frame)
        with single_image_video._vae_encode_in_vae_dtype(vae):
            latents = vae.encode(frame).latent_dist.sample()
            tuple_latents = vae.encode(frame, return_dict=False)[0].mode()
        self.assertEqual(latents.dtype, torch.bfloat16)
        self.assertEqual(tuple_latents.dtype, torch.bfloat16)
        self.assertNotIn('encode', vars(vae))

    def test_end_image_parse(self):
        parsed = _mediainput.parse_image_seed_uri(
            'examples/media/earth.jpg;last-frame=examples/media/beach.jpg')
        self.assertEqual(parsed.end_image, 'examples/media/beach.jpg')
        self.assertFalse(parsed.is_single_spec)

        with self.assertRaises(_mediainput.ImageSeedFileNotFoundError):
            _mediainput.parse_image_seed_uri(
                'examples/media/earth.jpg;last-frame=examples/media/missing-end.jpg')

    def test_ltx_check_defaults(self):
        config = _config(model_path='org/ltx', model_type=_pipelinewrapper.ModelType.LTX2)
        config.check()
        self.assertIsNone(config.video_fps)
        self.assertIn(
            'Video FPS: 24.0',
            next(config.iterate_diffusion_args()).describe_pipeline_wrapper_args(
                config.model_type))
        self.assertIsNone(config.inference_steps)

        listed = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            sigmas=[[1.0, 0.5, 0.25]])
        listed.check()
        self.assertIsNone(listed.inference_steps)
        self.assertIsNone(next(listed.iterate_diffusion_args()).inference_steps)

    def test_ltx_video_rejects_ltx2_only_options(self):
        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX_VIDEO,
            ltx_stg_scales=[1.0])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            config.check()
        self.assertIn('ltx2', str(raised.exception))

        _config(model_path='org/ltx', model_type=_pipelinewrapper.ModelType.LTX_VIDEO).check()

    def test_ltx_family_follows_model_type(self):
        ltx2 = _pipelinewrapper.ModelType.LTX2
        video = _pipelinewrapper.ModelType.LTX_VIDEO
        self.assertEqual(_videopipelines.ltx.ltx_family_for_model_type(ltx2, {'_class_name': 'LTX2Pipeline'}), 'ltx2')
        self.assertEqual(_videopipelines.ltx.ltx_family_for_model_type(video, {'_class_name': 'LTXPipeline'}), 'ltx')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _videopipelines.ltx.ltx_family_for_model_type(video, {'_class_name': 'LTX2Pipeline'})
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _videopipelines.ltx.ltx_family_for_model_type(ltx2, {'_class_name': 'LTXPipeline'})

    def test_distilled_steps_resample_the_table(self):
        from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
        table = [float(value) for value in DISTILLED_SIGMA_VALUES]
        self.assertEqual(_video_ltx._ltx_distilled_sigmas(table, None), table)
        self.assertEqual(_video_ltx._ltx_distilled_sigmas(table, len(table)), table)
        for steps in (2, 4, 13, 30):
            sigmas = _video_ltx._ltx_distilled_sigmas(table, steps)
            self.assertEqual(len(sigmas), steps)
            self.assertAlmostEqual(sigmas[0], table[0])
            self.assertAlmostEqual(sigmas[-1], table[-1])
            self.assertTrue(all(a > b for a, b in zip(sigmas, sigmas[1:])))
        self.assertEqual(_video_ltx._ltx_distilled_sigmas(table, 1), [table[0]])
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_ltx._ltx_distilled_sigmas(table, 0)

    def test_unknown_video_type_is_rejected(self):
        with self.assertRaises(ValueError):
            _pipelinewrapper.get_model_type_enum('not-a-video-model')
        with self.assertRaises(ValueError):
            _pipelinewrapper.get_model_type_enum('hunyuan-video')
        self.assertFalse(_pipelinewrapper.model_type_is_video_family(_pipelinewrapper.ModelType.FLUX))

    def test_video_family_registration(self):
        import diffusers
        from diffusers import (
            HunyuanVideo15ImageToVideoPipeline,
            HunyuanVideo15Pipeline,
            MotifVideoImage2VideoPipeline,
            MotifVideoPipeline,
        )

        self.assertTrue(_pipelinewrapper.model_type_is_video_family('hyvideo-15'))
        self.assertTrue(_pipelinewrapper.model_type_is_video_family('motif-video'))
        self.assertEqual(
            _video_loading._resolve_video_load(
                _pipelinewrapper.ModelType.HUNYUAN_VIDEO_15,
                {'_class_name': 'HunyuanVideo15Pipeline'}, None)[:2],
            ('hyvideo-15', HunyuanVideo15Pipeline))
        self.assertEqual(
            _video_loading._resolve_video_load(
                _pipelinewrapper.ModelType.HUNYUAN_VIDEO_15,
                {'_class_name': 'HunyuanVideo15ImageToVideoPipeline'}, None)[:2],
            ('hyvideo-15', HunyuanVideo15ImageToVideoPipeline))
        self.assertEqual(
            _video_loading._resolve_video_load(
                _pipelinewrapper.ModelType.MOTIF_VIDEO,
                {'_class_name': 'MotifVideoPipeline'}, None)[:2],
            ('motif-video', MotifVideoPipeline))
        self.assertIs(
            _single_image_video._single_image_video_pipeline_class(
                'hyvideo-15', 'image-to-video'),
            HunyuanVideo15ImageToVideoPipeline)
        self.assertIs(
            _single_image_video._single_image_video_pipeline_class('motif-video', 'image-to-video'),
            MotifVideoImage2VideoPipeline)
        self.assertIs(
            _single_image_video._single_image_video_pipeline_class('kandinsky5-video', 'text-to-video'),
            diffusers.Kandinsky5T2VPipeline)
        self.assertIs(
            _video_loading._video_transformer_class(
                _pipelinewrapper.ModelType.KANDINSKY5_VIDEO, 'kandinsky5-video'),
            diffusers.Kandinsky5Transformer3DModel)
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _single_image_video._single_image_video_pipeline_class('ltx2', 'text-to-video')

    def test_kandinsky_video_rewrites_the_prompt_before_the_call(self):
        prompt = unittest.mock.Mock(positive='a diner', negative=None)
        user_args = unittest.mock.Mock(pipeline_prompt_enhance=True, prompt=prompt)
        wrapper = unittest.mock.Mock(_pipeline=None)
        pipe = object()

        def rewrite(wrapper, user_args):
            self.assertIs(wrapper._pipeline, pipe)
            revised = unittest.mock.Mock(positive='rewritten shot', negative=None)
            user_args.prompt = revised

        with unittest.mock.patch(
                'dgenerate.pipelinewrapper.promptenhance.enhance_diffusion_arguments',
                rewrite):
            _single_image_video._enhance_loaded_video_prompt(wrapper, pipe, user_args)
        self.assertEqual(user_args.prompt.positive, 'rewritten shot')
        self.assertIsNone(wrapper._pipeline)
        user_args.pipeline_prompt_enhance = False
        skipped = unittest.mock.Mock()
        with unittest.mock.patch(
                'dgenerate.pipelinewrapper.promptenhance.enhance_diffusion_arguments',
                skipped):
            _single_image_video._enhance_loaded_video_prompt(wrapper, pipe, user_args)
        skipped.assert_not_called()

    def test_nabla_kandinsky_skips_the_dense_flex_mask(self):
        class Pipe:
            def __init__(self, attention_type):
                self.transformer = unittest.mock.Mock(config={'attention_type': attention_type})
                self.sparse = {'attention_type': attention_type}

            def get_sparse_params(self, sample, device):
                return self.sparse

        pro = Pipe('nabla')
        lite = Pipe('regular')
        _single_image_video._skip_nabla_sparse_attention(pro)
        _single_image_video._skip_nabla_sparse_attention(lite)
        self.assertIsNone(pro.get_sparse_params(None, None))
        self.assertEqual(lite.get_sparse_params(None, None)['attention_type'], 'regular')

    def test_video_options_and_timesteps(self):
        parsed = _arguments.parse_args([
            'org/motif', '--model-type', 'motif-video', '--prompts', 'a fox',
            '--timesteps', '1000,700,300,0'], throw=True, log_error=False)
        self.assertEqual(parsed.timesteps, [[1000, 700, 300, 0]])
        expression = _arguments.parse_args([
            'org/motif', '--model-type', 'motif-video', '--prompts', 'a fox',
            '--timesteps', 'expr: timesteps[::2]'], throw=True, log_error=False)
        self.assertEqual(expression.timesteps, ['timesteps[::2]'])
        with self.assertRaises(_arguments.DgenerateUsageError):
            _arguments.parse_args([
                'org/motif', '--model-type', 'motif-video', '--prompts', 'a fox',
                '--kandinsky-no-audio'], throw=True, log_error=False)

        config = _config(
            model_path='org/motif',
            model_type=_pipelinewrapper.ModelType.MOTIF_VIDEO,
            timesteps=[[1000, 700, 300, 0]])
        config.check()
        self.assertIsNone(config.video_fps)
        self.assertIn(
            'Video FPS: 24.0',
            next(config.iterate_diffusion_args()).describe_pipeline_wrapper_args(
                config.model_type))
        self.assertEqual(next(config.iterate_diffusion_args()).timesteps,
                         [1000, 700, 300, 0])
        expression_config = _config(
            model_path='org/motif',
            model_type=_pipelinewrapper.ModelType.MOTIF_VIDEO,
            timesteps=['timesteps[::2]'])
        expression_config.check()
        self.assertEqual(
            next(expression_config.iterate_diffusion_args()).timesteps,
            'timesteps[::2]')
        self.assertEqual(
            _video_schedules._eval_video_timesteps_expression(
                'timesteps[::2]', [1000, 800, 600, 400, 200]),
            [1000, 600, 200])
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_schedules._eval_video_timesteps_expression(
                'timesteps * 0.5', [1000, 801, 600])
        motif_pipe = self._motif_schedule_pipe()
        self.assertEqual(
            _single_image_video._motif_default_timesteps(
                motif_pipe, 3, {}, inspect.signature(motif_pipe.__call__).parameters),
            [1000, 500, 0])
        dpm_config = _config(
            model_path='org/motif',
            model_type=_pipelinewrapper.ModelType.MOTIF_VIDEO,
            scheduler_uri='DPMSolverMultistepScheduler')
        dpm_config.check()

        hunyuan_config = _config(
            model_path='org/hunyuan',
            model_type=_pipelinewrapper.ModelType.HUNYUAN_VIDEO_15,
            timesteps=[[1000, 500, 0]])
        hunyuan_config.check()
        self.assertEqual(
            next(hunyuan_config.iterate_diffusion_args()).timesteps,
            [1000, 500, 0])

    @staticmethod
    def _motif_schedule_pipe():
        class Scheduler:
            config = {}
            timesteps = numpy.array([7, 3])
            sigmas = numpy.array([1.0, 0.0])
            num_inference_steps = 2

            def set_timesteps(self, steps, device=None, mu=None, sigmas=None, timesteps=None):
                self.timesteps = numpy.array([1000, 500, 0])[:steps]
                self.sigmas = numpy.array([1.0, 0.5, 0.0])[:steps]
                self.num_inference_steps = steps

        class Pipe:
            scheduler = Scheduler()
            vae_scale_factor_spatial = 8
            vae_scale_factor_temporal = 4
            transformer_spatial_patch_size = 2
            transformer_temporal_patch_size = 1

            def __call__(self, height=352, width=640, num_frames=65):
                pass

        return Pipe()


    def test_motif_call_uses_custom_timesteps_and_guider(self):
        import diffusers

        captured = {}

        class Guider:
            def new(self, **kwargs):
                captured['guider'] = kwargs
                return self

        class Pipe:
            guider = Guider()
            scheduler = diffusers.FlowMatchEulerDiscreteScheduler()
            vae_scale_factor_temporal = 4

            def __call__(self, prompt=None, negative_prompt=None, width=None, height=None,
                         num_frames=121, num_inference_steps=50, timesteps=None,
                         max_sequence_length=512, output_type='pil', generator=None):
                pass

        class Held:
            family = 'motif-video'

        class Wrapper:
            model_type = _pipelinewrapper.ModelType.MOTIF_VIDEO

        class Output:
            frames = [[PIL.Image.new('RGB', (16, 16))]]
            audio = None

        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('a fox')
        args.guidance_scale = 4.25
        args.video_fps = 24
        args.timesteps = [1000, 700, 300, 0]
        args.inference_steps = None
        args.video_length = None
        args.width = None
        args.height = None
        args.sigmas = None
        args.max_sequence_length = None
        args.vae_slicing = False
        args.images = None

        def invoke(wrapper, pipe, kwargs, user_args=None):
            captured['kwargs'] = kwargs
            # The pipeline's own sigmas are replaced by the custom schedule.
            pipe.scheduler.set_timesteps(
                kwargs['num_inference_steps'],
                sigmas=numpy.linspace(1.0, 0.25, kwargs['num_inference_steps']))
            captured['timesteps'] = pipe.scheduler.timesteps.tolist()
            return Output()

        with unittest.mock.patch.object(
                _videopipelines, '_video_pipeline', return_value=(Pipe(), Held())), \
                unittest.mock.patch.object(_videopipelines, '_generator', return_value=None), \
                unittest.mock.patch.object(_videopipelines, '_invoke', side_effect=invoke):
            frames, audio, sample_rate, fps = _single_image_video._call_single_image_video(
                Wrapper(), args)

        self.assertNotIn('timesteps', captured['kwargs'])
        self.assertEqual(captured['timesteps'], [1000, 700, 300, 0])
        self.assertEqual(captured['kwargs']['num_inference_steps'], 4)
        self.assertEqual(captured['guider'], {'guidance_scale': 4.25})
        self.assertEqual(len(frames), 1)
        self.assertIsNone(audio)
        self.assertIsNone(sample_rate)
        self.assertEqual(fps, 24)

    def test_ltx_scheduler_uri(self):
        rejected = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            scheduler_uri='EulerDiscreteScheduler')
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            rejected.check()
        self.assertIn('FlowMatchEulerDiscreteScheduler', str(raised.exception))

        for uri in (
            'FlowMatchEulerDiscreteScheduler',
            'FlowMatchEulerDiscreteScheduler;use-dynamic-shifting=false;shift=1.0',
            'help',
            'helpargs',
        ):
            allowed = _config(
                model_path='org/ltx',
                model_type=_pipelinewrapper.ModelType.LTX2,
                scheduler_uri=uri)
            allowed.check()

    def test_kandinsky6_scheduler_and_quantizer_map(self):
        rejected = _config(
            model_path='org/kandinsky6',
            model_type=_pipelinewrapper.ModelType.KANDINSKY6_VIDEO,
            scheduler_uri='EulerDiscreteScheduler')
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            rejected.check()
        self.assertIn('PiflowScheduler', str(raised.exception))

        for uri in (
            'PiflowScheduler',
            'FlowMatchEulerDiscreteScheduler',
            'FlowMatchEulerDiscreteScheduler;shift=3.0',
        ):
            allowed = _config(
                model_path='org/kandinsky6',
                model_type=_pipelinewrapper.ModelType.KANDINSKY6_VIDEO,
                scheduler_uri=uri)
            allowed.check()

        mapped = _config(
            model_path='org/kandinsky6',
            model_type=_pipelinewrapper.ModelType.KANDINSKY6_VIDEO,
            quantizer_uri='bnb;bits=4',
            quantizer_map=['transformer', 'text_encoder', 'text_encoder_2'])
        mapped.check()

        connectors = _config(
            model_path='org/kandinsky6',
            model_type=_pipelinewrapper.ModelType.KANDINSKY6_VIDEO,
            quantizer_uri='bnb;bits=4',
            quantizer_map=['connectors'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            connectors.check()

    def test_scheduler_uri_applied_before_distilled_check(self):
        class Scheduler:
            def __init__(self):
                self.config = {'use_dynamic_shifting': False}

        class Pipe:
            def __init__(self):
                self.scheduler = Scheduler()

        pipe = Pipe()
        captured = {}

        def apply_scheduler(pipeline, scheduler_uri):
            captured['uri'] = scheduler_uri
            pipeline.scheduler.config['use_dynamic_shifting'] = True

        def invoke(wrapper, pipeline, kwargs, user_args=None):
            captured['kwargs'] = kwargs

            class Output:
                frames = [PIL.Image.new('RGB', (4, 4))]
                audio = None

            return Output()

        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('fox')
        args.inference_steps = 50
        args.guidance_scale = 6
        args.ltx_audio_guidance_scale = 7
        args.video_fps = 24
        args.video_length = 2
        args.width = 640
        args.height = 384
        args.scheduler_uri = (
            'FlowMatchEulerDiscreteScheduler;use-dynamic-shifting=true')

        class Held:
            pipeline = pipe
            family = 'ltx2'

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.LTX2
            model_cpu_offload = False
            model_sequential_offload = False
            model_path = 'org/ltx'
            _revision = None
            _variant = None
            _subfolder = None
            _dtype = None
            _local_files_only = False
            _auth_token = None
            quantizer_uri = None
            quantizer_map = None
            transformer_uri = None
            lora_uris = None
            lora_fuse_scale = None

        with unittest.mock.patch.object(
                _video_loading, '_create_cached_video_pipeline',
                return_value=Held()), \
                unittest.mock.patch.object(
                    _video_loading, 'pipeline_for_mode',
                    side_effect=lambda pipeline, mode, family: pipeline), \
                unittest.mock.patch.object(
                    _schedulers_mod, 'load_scheduler',
                    side_effect=apply_scheduler), \
                unittest.mock.patch.object(
                    _videopipelines, '_invoke', side_effect=invoke):
            _video_ltx._call_ltx(Wrapper(), args)

        self.assertEqual(
            captured['uri'],
            'FlowMatchEulerDiscreteScheduler;use-dynamic-shifting=true')
        self.assertEqual(captured['kwargs']['num_inference_steps'], 50)
        self.assertNotIn('sigmas', captured['kwargs'])
        self.assertFalse(_video_ltx._ltx_is_distilled(pipe))

    def test_ltx_sigmas_omit_unset_guidance(self):
        class Scheduler:
            def __init__(self):
                self.config = {'use_dynamic_shifting': True}

        class Pipe:
            def __init__(self):
                self.scheduler = Scheduler()

        class Held:
            pipeline = Pipe()
            family = 'ltx2'

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.LTX2
            model_cpu_offload = False
            model_sequential_offload = False
            model_path = 'org/ltx'
            _revision = None
            _variant = None
            _subfolder = None
            _dtype = None
            _local_files_only = False
            _auth_token = None
            quantizer_uri = None
            quantizer_map = None
            transformer_uri = None
            lora_uris = None
            lora_fuse_scale = None

        captured = {}

        def invoke(wrapper, pipeline, kwargs, user_args=None):
            captured['kwargs'] = kwargs

            class Output:
                frames = [PIL.Image.new('RGB', (4, 4))]
                audio = None

            return Output()

        def run(guidance, audio):
            captured.clear()
            args = _pipelinewrapper.GenerationArguments()
            args.prompt = _prompt.Prompt('fox')
            args.guidance_scale = guidance
            args.ltx_audio_guidance_scale = audio
            args.sigmas = [1.0, 0.5, 0.25]
            args.video_fps = 24
            args.width = 640
            args.height = 384
            with unittest.mock.patch.object(
                    _video_loading, '_create_cached_video_pipeline',
                    return_value=Held()), \
                    unittest.mock.patch.object(
                        _video_loading, 'pipeline_for_mode',
                        side_effect=lambda pipeline, mode, family: pipeline), \
                    unittest.mock.patch.object(
                        _videopipelines, '_invoke', side_effect=invoke):
                _video_ltx._call_ltx(Wrapper(), args)
            return captured['kwargs'], args

        omitted, omitted_args = run(None, None)
        self.assertEqual(omitted['sigmas'], [1.0, 0.5, 0.25])
        self.assertNotIn('guidance_scale', omitted)
        self.assertNotIn('audio_guidance_scale', omitted)
        self.assertIsNone(omitted_args.guidance_scale)
        self.assertEqual(omitted_args.inference_steps, 3)

        video_only, _video_args = run(4.0, None)
        self.assertEqual(video_only['guidance_scale'], 4.0)
        self.assertEqual(video_only['audio_guidance_scale'], 4.0)

        audio_only, _audio_args = run(None, 8.0)
        self.assertNotIn('guidance_scale', audio_only)
        self.assertEqual(audio_only['audio_guidance_scale'], 8.0)

    def test_ltx_control_seed(self):
        gif = 'examples/media/rickroll-roll.gif'
        ltx = _pipelinewrapper.ModelType.LTX2
        with_first = _mediainput.parse_image_seed_uri(f'examples/media/earth.jpg;control={gif}')
        plain = _mediainput.parse_image_seed_uri(gif)

        self.assertEqual(_videopipelines.classify_video_seed(ltx, with_first, True), 'ltx-control')
        self.assertEqual(_videopipelines.classify_video_seed(ltx, plain, True), 'ltx-control')
        self.assertEqual(_videopipelines.classify_video_seed(ltx, plain), 'ltx-image')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _videopipelines.classify_video_seed(ltx, with_first)

        self.assertEqual(
            _videopipelines.video_seed_slots(plain, True), (None, None, gif))
        self.assertEqual(
            _videopipelines.video_seed_slots(plain), (gif, None, None))
        self.assertEqual(
            _videopipelines.video_seed_slots(with_first, True),
            ('examples/media/earth.jpg', None, gif))

        ic = 'Lightricks/ic-lora;weight-name=ic.safetensors'
        for seed in (gif, f'examples/media/earth.jpg;control={gif}'):
            config = _config(
                model_path='org/ltx', model_type=ltx, ltx_ic_lora_uri=ic,
                image_seeds=[seed], control_image_processors=['canny'])
            config.check()

        for values in (
                {'image_seeds': [f'examples/media/earth.jpg;control={gif}']},
                {'ltx_ic_lora_uri': ic},
                {'ltx_ic_lora_uri': ic, 'image_seeds': [';last-frame=examples/media/earth.jpg']},
                {'ltx_ic_lora_uri': f'{ic};attention=2', 'image_seeds': [gif]},
                {'image_seeds': ['examples/media/earth.jpg'], 'control_image_processors': ['canny']},
                {'ltx_ic_lora_uri': ic,
                 'image_seeds': [f'examples/media/earth.jpg;control={gif}, examples/media/beach.jpg']}):
            config = _config(model_path='org/ltx', model_type=ltx, **values)
            with self.assertRaises(_renderloopconfig.RenderLoopConfigError, msg=str(values)):
                config.check()

        image_model = _config(model_path='org/sd', ltx_ic_lora_uri=ic)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            image_model.check()

        for values in (
                {'ltx_stg_scales': [1.0]},
                {'ltx_latent_upscale': True},
                {'ltx_use_cross_timestep': False},
                {'video_fps': [24.0]},
        ):
            blocked = _config(
                model_path='org/sd',
                model_type=_pipelinewrapper.ModelType.SD,
                **values)
            with self.assertRaises(_renderloopconfig.RenderLoopConfigError, msg=str(values)):
                blocked.check()

        unused = _config(
            model_path='org/sd',
            model_type=_pipelinewrapper.ModelType.SD,
            ltx_latent_upscale=False)
        unused.check()

    def test_ic_lora_uri(self):
        uri = _pipelinewrapper.uris.ICLoRAUri.parse(
            'org/ic;scale=0.5;attention=0.25;downscale=2;weight-name=w.safetensors;revision=dev')
        self.assertEqual((uri.scale, uri.attention, uri.downscale), (0.5, 0.25, 2))
        lora = _pipelinewrapper.uris.LoRAUri.parse(uri.lora_uri())
        self.assertEqual(
            (lora.model, lora.scale, lora.weight_name, lora.revision),
            ('org/ic', 0.5, 'w.safetensors', 'dev'))
        self.assertIsNone(_pipelinewrapper.uris.ICLoRAUri.parse('org/ic').downscale)
        for bad in ('org/ic;downscale=0', 'org/ic;attention=-1', 'org/ic;scale=x', 'org/ic;mode=1'):
            with self.assertRaises(_pipelinewrapper.uris.InvalidLoRAUriError, msg=bad):
                _pipelinewrapper.uris.ICLoRAUri.parse(bad)

    def test_ltx_seed_processor_chains(self):
        for processors in (['flip', '+', 'mirror'], ['+', 'mirror'], ['flip', '+']):
            config = _config(
                model_path='org/ltx',
                model_type=_pipelinewrapper.ModelType.LTX2,
                image_seeds=['examples/media/earth.jpg;last-frame=examples/media/beach.jpg'],
                seed_image_processors=processors)
            config.check()

        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            image_seeds=['examples/media/earth.jpg;last-frame=examples/media/beach.jpg'],
            seed_image_processors=['flip', '+', 'mirror', '+', 'grayscale'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            config.check()

        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            image_seeds=['examples/media/earth.jpg;last-frame=examples/media/beach.jpg'],
            last_frame_image_processors=['flip'])
        config.check()

        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            image_seeds=['examples/media/earth.jpg;last-frame=examples/media/beach.jpg'],
            last_frame_image_processors=['flip', '+', 'mirror'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            config.check()

        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            image_seeds=['examples/media/earth.jpg'],
            last_frame_image_processors=['flip'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            config.check()
        self.assertIn('last-frame=', str(raised.exception))

    def test_render_loop_video_processor_slots(self):
        import dgenerate.renderloop as _renderloop

        loop = _renderloop.RenderLoop.__new__(_renderloop.RenderLoop)
        loop._c_config = unittest.mock.Mock(
            last_frame_image_processors=None,
            reference_image_processors=None,
            wan_pose_image_processors=None,
            wan_face_image_processors=None,
            wan_driving_image_processors=None,
            wan_background_image_processors=None)
        start, end, control, last_frame, pose = object(), object(), object(), object(), object()

        def slots(seed, control_chain=None, mask_chain=None, extra=None):
            extra = extra or {}
            with unittest.mock.patch.object(
                    _renderloop.RenderLoop, '_load_seed_image_processors', return_value=seed), \
                    unittest.mock.patch.object(
                        _renderloop.RenderLoop, '_load_control_image_processors',
                        return_value=control_chain), \
                    unittest.mock.patch.object(
                        _renderloop.RenderLoop, '_load_mask_image_processors',
                        return_value=mask_chain), \
                    unittest.mock.patch.object(
                        _renderloop.RenderLoop, '_load_config_processors',
                        side_effect=lambda name: extra.get(name)):
                return loop._video_image_processors()

        empty = {
            'control': None, 'mask': None, 'reference': None,
            'wan_pose': None, 'wan_face': None,
            'wan_background': None, 'wan_driving': None,
            'discarded_end': None}
        self.assertEqual(slots(start), {
            'start': start, 'end': start, **empty})
        self.assertEqual(slots([start, end], control), {
            'start': start, 'end': end, **empty, 'control': control})
        self.assertEqual(slots([None, end]), {
            'start': None, 'end': end, **empty})
        self.assertEqual(slots(start, extra={'last_frame_image_processors': last_frame}), {
            'start': start, 'end': last_frame, **empty})
        self.assertEqual(slots(start, extra={'wan_pose_image_processors': pose}), {
            'start': start, 'end': start, **empty, 'wan_pose': pose})
        with self.assertRaises(_renderloop.RenderLoopConfigError):
            slots([start, end, start])
        with self.assertRaises(_renderloop.RenderLoopConfigError):
            slots(None, [control, control])
        with self.assertRaises(_renderloop.RenderLoopConfigError):
            slots(start, extra={'wan_pose_image_processors': [pose, pose]})

    def test_legacy_ltx_rejects_control_mode(self):
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_ltx._ltx_pipeline_class('ltx-control', 'ltx')
        from diffusers import LTX2InContextPipeline
        self.assertIs(
            _video_ltx._ltx_pipeline_class('ltx-control', 'ltx2'), LTX2InContextPipeline)

    def test_lora_reference_downscale_factor(self):
        import safetensors.torch

        directory = tempfile.mkdtemp()
        ic_lora = os.path.join(directory, 'ic.safetensors')
        safetensors.torch.save_file(
            {'w': torch.zeros(1)}, ic_lora, metadata={'reference_downscale_factor': '2'})
        plain = os.path.join(directory, 'plain.safetensors')
        safetensors.torch.save_file({'w': torch.zeros(1)}, plain)

        factor = _ltx_conditions._ic_lora_downscale_factor
        self.assertEqual(factor(f'{ic_lora};scale=0.8', None, None, True), 2)
        self.assertEqual(factor(ic_lora, 3, None, True), 3)
        self.assertEqual(factor(plain, None, None, True), 1)
        self.assertEqual(factor(f'{directory};weight-name=ic.safetensors', None, None, True), 2)

    def test_ltx_reference_kwargs(self):
        class Pipe:
            vae_temporal_compression_ratio = 8
            vae_spatial_compression_ratio = 32

        class Held:
            reference_downscale_factor = 2

        class Wrapper:
            ltx_ic_lora_uri = 'ic.safetensors;attention=0.5'

        args = _pipelinewrapper.GenerationArguments()
        args.reference_video_frames = [PIL.Image.new('RGB', (8, 8)) for _ in range(30)]
        kwargs = _ltx_conditions._ltx_reference_kwargs(Wrapper(), Pipe(), Held(), args, 49, 512, 512)
        self.assertEqual(kwargs['reference_downscale_factor'], 2)
        self.assertEqual(kwargs['conditioning_attention_strength'], 0.5)
        self.assertEqual(len(kwargs['reference_conditions'][0].frames), 25)
        self.assertEqual(kwargs['reference_conditions'][0].frames[0].size, (512, 512))

        wide = _pipelinewrapper.GenerationArguments()
        wide.aspect_correct = False
        wide.reference_video_frames = [PIL.Image.new('RGB', (720, 480)) for _ in range(17)]
        wide_kwargs = _ltx_conditions._ltx_reference_kwargs(
            Wrapper(), Pipe(), Held(), wide, 17, 512, 512)
        self.assertEqual(wide_kwargs['reference_conditions'][0].frames[0].size, (512, 512))

        fitted = _pipelinewrapper.GenerationArguments()
        fitted.aspect_correct = True
        fitted.reference_video_frames = [PIL.Image.new('RGB', (720, 480)) for _ in range(17)]
        fitted_kwargs = _ltx_conditions._ltx_reference_kwargs(
            Wrapper(), Pipe(), Held(), fitted, 17, 512, 512)
        self.assertEqual(fitted_kwargs['reference_conditions'][0].frames[0].size, (512, 320))

        unaligned = _ltx_conditions._ltx_reference_kwargs(
            Wrapper(), Pipe(), Held(), args, 49, 544, 512)
        self.assertEqual(
            unaligned['reference_conditions'][0].frames[0].size,
            (512, 512))

    def test_call_ltx_control_mode(self):
        class Scheduler:
            config = {'use_dynamic_shifting': False}

        class Pipe:
            scheduler = Scheduler()
            vae_temporal_compression_ratio = 8
            vae_spatial_compression_ratio = 32
            duration_head = None

        class Held:
            pipeline = Pipe()
            family = 'ltx2'
            reference_downscale_factor = 2

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.LTX2
            model_cpu_offload = False
            model_sequential_offload = False
            model_path = 'org/ltx'
            _revision = None
            _variant = None
            _subfolder = None
            _dtype = None
            _local_files_only = True
            _auth_token = None
            quantizer_uri = None
            quantizer_map = None
            transformer_uri = None
            lora_uris = ['org/style']
            lora_fuse_scale = None
            ltx_ic_lora_uri = 'org/ic;weight-name=ic.safetensors;attention=0.75;downscale=2'

        captured = {}

        def create(**kwargs):
            captured['cache'] = kwargs
            return Held()

        def invoke(wrapper, pipeline, kwargs, user_args=None):
            captured['kwargs'] = kwargs

            class Output:
                frames = [PIL.Image.new('RGB', (4, 4))]
                audio = None

            return Output()

        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('fox')
        args.video_fps = 24
        args.width = 512
        args.height = 512
        args.reference_video_frames = [PIL.Image.new('RGB', (8, 8)) for _ in range(20)]
        args.images = [PIL.Image.new('RGB', (8, 8))]

        with unittest.mock.patch.object(
                _video_loading, '_create_cached_video_pipeline',
                side_effect=create), \
                unittest.mock.patch.object(
                    _video_loading, 'pipeline_for_mode',
                    side_effect=lambda pipeline, mode, family: captured.setdefault('mode', mode) and pipeline), \
                unittest.mock.patch.object(
                    _schedulers_mod, 'load_scheduler'), \
                unittest.mock.patch.object(
                    _videopipelines, '_invoke', side_effect=invoke):
            _video_ltx._call_ltx(Wrapper(), args)

            without = Wrapper()
            without.ltx_ic_lora_uri = None
            with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
                _video_ltx._call_ltx(without, args)

        cache = captured['cache']
        self.assertEqual(cache['lora_uris'], ('org/style',))
        self.assertEqual(cache['ltx_ic_lora_uri'], 'org/ic;scale=1.0;weight-name=ic.safetensors')
        self.assertEqual(cache['ic_lora_downscale'], 2)

        kwargs = captured['kwargs']
        self.assertEqual(captured['mode'], 'ltx-control')
        self.assertEqual(kwargs['num_frames'], 17)
        self.assertEqual(len(kwargs['reference_conditions'][0].frames), 17)
        self.assertEqual(kwargs['reference_downscale_factor'], 2)
        self.assertEqual(kwargs['conditioning_attention_strength'], 0.75)
        self.assertEqual([c.index for c in kwargs['conditions']], [0])
        self.assertNotIn('image', kwargs)

    def test_end_is_video_only(self):
        config = _config(
            model_path='org/sd',
            image_seeds=['examples/media/earth.jpg;last-frame=examples/media/beach.jpg'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            config.check()

    def test_video_rejects_batch_size_and_accepts_seed_strength(self):
        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            batch_size=2)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            config.check()

        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            image_seeds=['examples/media/earth.jpg'],
            image_seed_strengths=[0.4])
        config.check()
        self.assertEqual(config.image_seed_strengths, [0.4])

    def test_model_path_is_required(self):
        config = _config(model_type=_pipelinewrapper.ModelType.LTX2)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            config.check()

    def test_length_product(self):
        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            prompts=[_prompt.Prompt(), _prompt.Prompt()],
            video_lengths=[5.0, 2.0])
        self.assertEqual(config.calculate_generation_steps(), 4)

        audio = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            prompts=[_prompt.Prompt(), _prompt.Prompt()],
            ltx_audio_guidance_scales=[1.0, 7.0],
            ltx_audio_guidance_rescales=[0.5, 0.7])
        self.assertEqual(audio.calculate_generation_steps(), 8)

    def test_ltx_fps_default(self):
        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            video_fps=[12.0])
        config.check()
        self.assertEqual(config.video_fps, [12.0])

    def test_canvas_alignment_is_forced_at_runtime(self):
        aligned = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            output_size=(512, 512))
        aligned.check()

        misaligned = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            output_size=(520, 512))
        misaligned.check()

    def test_ltx_sigma_expression(self):
        scaled = _video_schedules._eval_sigma_expression(
            'sigmas * 0.95',
            [1.0, 0.5, 0.25])
        self.assertEqual(len(scaled), 3)
        self.assertAlmostEqual(scaled[0], 0.95)
        self.assertAlmostEqual(scaled[2], 0.2375)

        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_schedules._eval_sigma_expression('1 + 1', [1.0, 0.5])

    def test_legacy_ltx_schedule_overflow(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler(
            use_dynamic_shifting=True,
            base_image_seq_len=1024,
            max_image_seq_len=4096,
            base_shift=0.95,
            max_shift=2.05,
            shift_terminal=0.1,
            shift=1.0)

        self.assertTrue(_ltx_legacy._legacy_ltx_schedule_finite(
            scheduler, 768, 512, 121, 50))
        self.assertFalse(_ltx_legacy._legacy_ltx_schedule_finite(
            scheduler, 1024, 1024, 753, 50))

    def test_one_step_shift_terminal_is_finite(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler(
            use_dynamic_shifting=True, shift_terminal=0.1)
        scheduler.set_timesteps(1, mu=0.5)
        self.assertTrue(scheduler.sigmas.isfinite().all())
        self.assertAlmostEqual(float(scheduler.sigmas[0]), 0.1)
        self.assertAlmostEqual(float(scheduler.sigmas[-1]), 0.0)

        scheduler.set_timesteps(30, mu=0.5)
        self.assertTrue(scheduler.sigmas.isfinite().all())
        self.assertAlmostEqual(float(scheduler.sigmas[-2]), 0.1)

    def test_one_step_image_seed_strength_keeps_a_timestep(self):
        user_args = _pipelinewrapper.arguments.GenerationArguments()
        user_args.inference_steps = 1
        user_args.image_seed_strength = 0.7
        pipeline_args = {}
        _pipelinewrapper.PipelineWrapper._set_pipeline_strength(
            None, user_args, pipeline_args)
        strength = pipeline_args['strength']
        self.assertEqual(min(int(1 * strength), 1), 1)

        for steps in range(1, 65):
            user_args.inference_steps = steps
            user_args.image_seed_strength = 0.7 if steps == 1 else 0.5 / steps
            pipeline_args = {}
            _pipelinewrapper.PipelineWrapper._set_pipeline_strength(
                None, user_args, pipeline_args)
            self.assertGreaterEqual(int(steps * pipeline_args['strength']), 1)

    def test_frame_snap(self):
        self.assertEqual(_video_ltx.ltx_num_frames(5, 24), 121)
        self.assertEqual(_video_ltx.ltx_num_frames(2, 16), 33)

    def test_output_normalization(self):
        image = PIL.Image.new('RGB', (4, 4), (1, 2, 3))
        nested = _video_media.frames_from_output([[image]])
        self.assertEqual(len(nested), 1)
        self.assertEqual(nested[0].getpixel((0, 0)), (1, 2, 3))

        channels_last = numpy.zeros((2, 8, 8, 3), dtype=numpy.uint8)
        channels_last[0, :, :, 0] = 10
        last_frames = _video_media.frames_from_output(channels_last)
        self.assertEqual(len(last_frames), 2)
        self.assertEqual(last_frames[0].getpixel((0, 0)), (10, 0, 0))

        channels_first = numpy.zeros((2, 3, 8, 8), dtype=numpy.uint8)
        channels_first[1, 1, :, :] = 20
        first_frames = _video_media.frames_from_output(channels_first)
        self.assertEqual(first_frames[1].getpixel((0, 0)), (0, 20, 0))

        audio = numpy.zeros((1, 2, 16), dtype=numpy.float32)
        audio[0, 1, 3] = 0.5
        planar = _video_media.audio_to_numpy(audio)
        self.assertEqual(planar.shape, (2, 16))
        self.assertAlmostEqual(float(planar[1, 3]), 0.5)

    def test_submodel_arguments(self):
        allowed = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            transformer_uri='Lightricks/LTX-2.5-Diffusers;subfolder=transformer_full',
            lora_uris=['org/lora;scale=0.8'])
        allowed.check()

        quantized = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            quantizer_uri='bnb;bits=4')
        quantized.check()

        with_vae = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            vae_uri='AutoencoderKLLTX2Video;model=org/vae')
        with_vae.check()

        with_text_encoders = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            text_encoder_uris=[
                'Gemma4UnifiedForConditionalGeneration;model=org/te'])
        with_text_encoders.check()

        with_text_encoder_default = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            text_encoder_uris=['+'])
        with_text_encoder_default.check()

        rejected_second_text_encoders = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            second_model_text_encoder_uris=[
                'Gemma4UnifiedForConditionalGeneration;model=org/te'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            rejected_second_text_encoders.check()

        wan_vae_quant_map = _config(
            model_path='org/wan',
            model_type=_pipelinewrapper.ModelType.WAN,
            quantizer_uri='bnb;bits=4',
            quantizer_map=['vae'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as wan_vae_raised:
            wan_vae_quant_map.check()
        self.assertIn('vae', str(wan_vae_raised.exception))

        wan_encoder_map = _config(
            model_path='org/wan',
            model_type=_pipelinewrapper.ModelType.WAN,
            quantizer_uri='bnb;bits=4',
            quantizer_map=['transformer', 'transformer_2', 'image_encoder'])
        wan_encoder_map.check()

        mapped = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            quantizer_uri='bnb;bits=4',
            quantizer_map=['text_encoder_2'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            mapped.check()

        encoder_map = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            quantizer_uri='bnb;bits=4',
            quantizer_map=['transformer', 'text_encoder', 'connectors'])
        encoder_map.check()

        rescale = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            guidance_rescales=[0.7])
        rescale.check()

        audio = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            ltx_audio_guidance_scales=[7.0],
            ltx_audio_guidance_rescales=[0.5])
        audio.check()
        steps = list(audio.iterate_diffusion_args())
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].ltx_audio_guidance_scale, 7.0)
        self.assertEqual(steps[0].ltx_audio_guidance_rescale, 0.5)

        still = _config(
            model_path='org/sd',
            ltx_audio_guidance_scales=[7.0])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            still.check()
        self.assertIn('ltx', str(raised.exception).lower())

        still_rescale = _config(
            model_path='org/sd',
            ltx_audio_guidance_rescales=[0.5])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            still_rescale.check()
        self.assertIn('ltx', str(raised.exception).lower())

        still_length = _config(
            model_path='org/sd',
            video_lengths=[2.0])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            still_length.check()
        self.assertIn('video', str(raised.exception).lower())

        still_fps = _config(
            model_path='org/sd',
            video_fps=[24.0])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            still_fps.check()
        self.assertIn('video', str(raised.exception).lower())

        sequence = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            max_sequence_length=1024,
            vae_slicing=True)
        sequence.check()

        too_long = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            max_sequence_length=1025)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            too_long.check()

        tiled = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            vae_tiling=True)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            tiled.check()
        self.assertIn('always tile', str(raised.exception))

    def test_ltx_rejects_inapplicable_arguments(self):
        cases = {
            'second_prompts': [_prompt.Prompt('style')],
            'third_prompts': [_prompt.Prompt('style')],
            'second_prompt_upscaler_uri': 'dynamicprompts',
            'third_prompt_upscaler_uri': 'dynamicprompts',
            'clip_skips': [1],
            'image_encoder_uri': 'org/encoder',
            'pag': True,
            'pag_scales': [2.0],
            'prompt_weighter_uri': 'compel',
            'safety_checker': True,
            'batch_grid_size': (2, 2),
            'denoising_start': 0.2,
            'denoising_end': 0.8,
            'latents_processors': ['normalize'],
            'original_config': 'model.yaml',
            'control_image_processors': ['canny'],
            'inpaint_crop': True,
            'vae_tiling': True,
        }
        for name, value in cases.items():
            with self.subTest(name):
                kwargs = {name: value}
                if name in {
                    'latents_processors',
                    'control_image_processors',
                    'inpaint_crop',
                }:
                    kwargs['image_seeds'] = ['examples/media/earth.jpg']
                config = _config(
                    model_path='org/ltx',
                    model_type=_pipelinewrapper.ModelType.LTX2,
                    **kwargs)
                with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
                    config.check()

    def test_video_writer_muxes_audio(self):
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, 'clip.mp4')
        sample_rate = 16000
        samples = numpy.arange(sample_rate // 2, dtype=numpy.float32) / sample_rate
        audio = numpy.sin(2 * math.pi * 440 * samples).reshape(1, -1)
        frames = [PIL.Image.new('RGB', (64, 64), (index * 40, 0, 0)) for index in range(4)]

        with _mediaoutput.VideoWriter(path, 8, audio=audio, audio_sample_rate=sample_rate) as writer:
            for frame in frames:
                writer.write(frame)

        container = av.open(path)
        try:
            self.assertEqual(len(container.streams.video), 1)
            self.assertEqual(len(container.streams.audio), 1)
        finally:
            container.close()

    def test_write_animation_muxes_to_a_buffer_or_stream(self):
        sample_rate = 16000
        samples = numpy.arange(sample_rate // 2, dtype=numpy.float32) / sample_rate
        audio = numpy.sin(2 * math.pi * 440 * samples).reshape(1, -1)
        frames = [PIL.Image.new('RGB', (64, 64), (index * 40, 0, 0)) for index in range(4)]

        buffer = io.BytesIO()
        _mediaoutput.write_animation(
            buffer, frames, 8, audio=audio, audio_sample_rate=sample_rate)
        self.assertEqual(buffer.tell(), 0)
        container = av.open(buffer)
        try:
            self.assertEqual(len(container.streams.video), 1)
            self.assertEqual(len(container.streams.audio), 1)
        finally:
            container.close()

        class Stream:
            def __init__(self):
                self.buf = bytearray()

            def write(self, data):
                self.buf.extend(data)
                return len(data)

            def seekable(self):
                return False

        stream = Stream()
        _mediaoutput.write_animation(
            stream, frames, 8, audio=audio, audio_sample_rate=sample_rate)
        container = av.open(io.BytesIO(stream.buf))
        try:
            self.assertEqual(len(container.streams.video), 1)
            self.assertEqual(len(container.streams.audio), 1)
        finally:
            container.close()

        gif = io.BytesIO()
        _mediaoutput.write_animation(gif, frames, 8, animation_format='gif', audio=audio)
        self.assertTrue(gif.getvalue().startswith(b'GIF'))

        class Stream:
            def __init__(self):
                self.buf = bytearray()

            def write(self, data):
                self.buf.extend(data)
                return len(data)

            def seekable(self):
                return False

        gif_stream = Stream()
        _mediaoutput.write_animation(gif_stream, frames, 8, animation_format='gif')
        self.assertTrue(bytes(gif_stream.buf).startswith(b'GIF'))
        directory = tempfile.mkdtemp()
        frames_path = os.path.join(directory, 'clip.frames')
        _mediaoutput.write_animation(frames_path, frames, 8)
        self.assertTrue(os.path.isfile(os.path.join(directory, 'clip_frame_1.png')))
        self.assertEqual(len(frames), 4)
        self.assertTrue(os.path.isfile(os.path.join(directory, 'clip_frame_4.png')))

    def test_generation_result_write_muxes_the_clip(self):
        sample_rate = 16000
        samples = numpy.arange(sample_rate // 2, dtype=numpy.float32) / sample_rate
        audio = numpy.sin(2 * math.pi * 440 * samples).reshape(1, -1)
        frames = [PIL.Image.new('RGB', (64, 64), (index * 40, 0, 0)) for index in range(4)]
        result = _pipelinewrapper.GenerationResult(
            images=frames, audio=audio, audio_sample_rate=sample_rate, fps=8)

        buffer = io.BytesIO()
        result.write(buffer)
        self.assertEqual(buffer.tell(), 0)
        container = av.open(buffer)
        try:
            self.assertEqual(len(container.streams.video), 1)
            self.assertEqual(len(container.streams.audio), 1)
        finally:
            container.close()

        still = _pipelinewrapper.GenerationResult(images=frames[:1])
        with self.assertRaises(ValueError):
            still.write(io.BytesIO())
        latent = _pipelinewrapper.GenerationResult(latents=[torch.zeros(1)])
        with self.assertRaises(ValueError):
            latent.write(io.BytesIO())

    def test_disabled_writes_keep_the_video_clip_on_the_event(self):
        from dgenerate.renderloop import RenderLoop, VideoGeneratedEvent

        loop = RenderLoop.__new__(RenderLoop)
        loop.disable_writes = True
        loop._generation_step = 0
        missing = os.path.join(tempfile.gettempdir(), 'dgenerate-video-event-missing')
        loop._c_config = types.SimpleNamespace(
            animation_format='mp4',
            output_path=missing,
            output_prefix=None,
            output_configs=False,
            output_overwrite=True)
        loop._gen_filename_components_base = lambda args: ['seed']
        loop._gen_dgenerate_config = lambda *args, **kwargs: 'cfg'
        loop._gen_dgenerate_command = lambda *args, **kwargs: 'cmd'
        frames = [PIL.Image.new('RGB', (8, 8), 'red')]
        audio = numpy.zeros((1, 16), dtype=numpy.float32)
        result = types.SimpleNamespace(
            images=frames, fps=12.0, audio=audio, audio_sample_rate=8000)
        events = list(loop._write_video_clip(types.SimpleNamespace(), result, None))
        video = [event for event in events if isinstance(event, VideoGeneratedEvent)]
        self.assertEqual(len(video), 1)
        self.assertIs(video[0].frames[0], frames[0])
        self.assertEqual(video[0].audio_sample_rate, 8000)
        self.assertFalse(os.path.exists(missing))
        out = io.BytesIO()
        video[0].write(out)
        container = av.open(out)
        try:
            self.assertEqual(len(container.streams.video), 1)
            self.assertEqual(len(container.streams.audio), 1)
        finally:
            container.close()

    def test_requested_video_length_is_known_before_generation(self):
        from dgenerate.renderloop import RenderLoop

        loop = RenderLoop.__new__(RenderLoop)
        loop._c_config = types.SimpleNamespace(model_type=_pipelinewrapper.ModelType.WAN)
        scheduled = loop._scheduled_video_clip(types.SimpleNamespace(
            video_length=5, video_fps=16, video_frames=None))
        self.assertEqual(scheduled, (16.0, 81))
        loop._c_config.model_type = _pipelinewrapper.ModelType.LTX_VIDEO
        self.assertEqual(
            loop._scheduled_video_clip(types.SimpleNamespace(
                video_length=4.84, video_fps=25, video_frames=None)),
            (25.0, 121))
        self.assertIsNone(loop._scheduled_video_clip(types.SimpleNamespace(
            video_length=None, video_fps=16, video_frames=None)))
        loop._c_config.model_type = _pipelinewrapper.ModelType.WAN_ANIMATE
        self.assertEqual(
            loop._scheduled_video_clip(types.SimpleNamespace(
                video_length=None, video_fps=None, video_frames=None,
                wan_pose_video_frames=[None] * 10,
                wan_driving_video_frames=None)),
            (30.0, 9))
        loop._c_config.model_type = _pipelinewrapper.ModelType.WAN_ANIMATE_2
        self.assertEqual(
            loop._scheduled_video_clip(types.SimpleNamespace(
                video_length=None, video_fps=8, video_frames=None,
                wan_driving_video_frames=[None] * 49,
                wan_driving_video_fps=30)),
            (8.0, 13))
        loop._c_config.model_type = _pipelinewrapper.ModelType.HUNYUAN_VIDEO_15
        hunyuan = loop._scheduled_video_clip(types.SimpleNamespace(
            video_length=3, video_fps=10, video_frames=None))
        self.assertEqual(hunyuan, (10.0, _video_wan.wan_num_frames(3, 10, 4)))
        self.assertNotEqual(hunyuan[1], _video_ltx.ltx_num_frames(3, 10))
        loop._c_config.model_type = _pipelinewrapper.ModelType.MINIMAX_H3
        import dgenerate.pipelinewrapper.minimaxh3 as _minimax
        self.assertEqual(
            loop._scheduled_video_clip(types.SimpleNamespace(
                video_length=5, video_fps=24, video_frames=None)),
            (24.0, _minimax.frames_for_seconds(5)))

    def test_extra_weight_directories(self):
        self.assertEqual(
            _video_loading.extra_weight_directories_from_index(None),
            ['audio_vae', 'vocoder'])
        index = {
            '_class_name': 'LTX2Pipeline',
            'transformer': ['diffusers', 'LTX2VideoTransformer3DModel'],
            'vae': ['diffusers', 'AutoencoderKLLTX2Video'],
            'audio_vae': ['diffusers', 'AutoencoderKLLTX2Audio'],
            'vocoder': ['transformers', 'SomeVocoder'],
            'text_encoder': ['transformers', 'Gemma3ForConditionalGeneration'],
            'connector': ['diffusers', 'LTX2TextConnector'],
            'scheduler': ['diffusers', 'FlowMatchEulerDiscreteScheduler'],
        }
        self.assertEqual(
            _video_loading.extra_weight_directories_from_index(index),
            ['audio_vae', 'vocoder', 'connector'])
        classic = {
            '_class_name': 'LTXPipeline',
            'transformer': ['diffusers', 'LTXVideoTransformer3DModel'],
            'vae': ['diffusers', 'AutoencoderKLLTXVideo'],
            'text_encoder': ['transformers', 'T5EncoderModel'],
            'scheduler': ['diffusers', 'FlowMatchEulerDiscreteScheduler'],
        }
        self.assertEqual(
            _video_loading.extra_weight_directories_from_index(classic),
            [])

    def test_video_text_encoder_slots(self):
        index = {
            'text_encoder_2': ['transformers', 'CLIPTextModel'],
            'text_encoder': ['transformers', 'UMT5EncoderModel'],
            'vae': ['diffusers', 'AutoencoderKLWan'],
            '_class_name': 'WanPipeline',
        }
        self.assertEqual(
            _video_loading._text_encoder_slots(index),
            ['text_encoder', 'text_encoder_2'])
        self.assertEqual(
            _video_loading._inject_video_text_encoders(
                index, ['+'], 'float16', None, True, 'cpu', False),
            {})
        self.assertEqual(
            _video_loading._inject_video_text_encoders(
                index, ['null'], 'float16', None, True, 'cpu', False),
            {'text_encoder': None})
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_loading._inject_video_text_encoders(
                index, ['a', 'b', 'c'], 'float16', None, True, 'cpu', False)
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_loading._inject_video_text_encoders(
                {'_class_name': 'X'}, ['+'], 'float16', None, True, 'cpu', False)

    def test_wan_vae_dtype_skips_quantized(self):
        from dgenerate.pipelinewrapper.videopipelines import wan as _wan

        class _QuantVae:
            is_quantized = True

            def to(self, *args, **kwargs):
                raise AssertionError('quantized VAE must not be cast')

        pipe = unittest.mock.Mock()
        pipe.vae = _QuantVae()
        _wan.common._set_wan_vae_dtype(pipe)
        self.assertTrue(_wan.common._vae_is_quantized(pipe.vae))

    def test_cli_quantizer_map_accepts_wan_component_names(self):
        import argparse

        from dgenerate.arguments import _type_quantizer_map

        self.assertEqual(_type_quantizer_map('image_encoder'), 'image_encoder')
        self.assertEqual(_type_quantizer_map('transformer_2'), 'transformer_2')
        self.assertEqual(_type_quantizer_map('connectors'), 'connectors')
        with self.assertRaises(argparse.ArgumentTypeError):
            _type_quantizer_map('vae')

    def test_wan_animate_2_skips_group_offload_when_quantized(self):
        from dgenerate.pipelinewrapper.videopipelines import wan as _wan

        class _QuantTransformer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)
                self.quantization_config = {'quant_method': 'sdnq'}

        class _Plain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

        pipe = unittest.mock.Mock()
        pipe.transformer = _QuantTransformer()
        pipe.text_encoder = _Plain()
        pipe.image_encoder = None
        pipe.vae = _Plain()
        pipe.video_processor = None
        pipe.image_processor = None
        pipe.guider = None

        with unittest.mock.patch(
                'diffusers.hooks.apply_group_offloading') as apply_offload:
            _wan.animate2.place_wan_animate_2(pipe, 'cpu', True, False, False)
        apply_offload.assert_not_called()

    def test_wan_animate_2_group_offloads_full_precision_transformer(self):
        from dgenerate.pipelinewrapper.videopipelines import wan as _wan

        class _Plain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

        pipe = unittest.mock.Mock()
        pipe.transformer = _Plain()
        pipe.text_encoder = _Plain()
        pipe.image_encoder = None
        pipe.vae = _Plain()
        pipe.video_processor = None
        pipe.image_processor = None
        pipe.guider = None

        with unittest.mock.patch(
                'diffusers.hooks.apply_group_offloading') as apply_offload:
            _wan.animate2.place_wan_animate_2(pipe, 'cpu', True, False, False)
        apply_offload.assert_called_once()
        self.assertTrue(hasattr(pipe.text_encoder, '_hf_hook'))
        self.assertFalse(hasattr(pipe.vae, '_hf_hook'))

    def test_wan_animate_2_warns_that_offload_flags_share_placement(self):
        from dgenerate.pipelinewrapper.videopipelines import wan as _wan

        class _Plain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

        def pipe():
            value = unittest.mock.Mock()
            value.transformer = _Plain()
            value.text_encoder = _Plain()
            value.image_encoder = None
            value.vae = _Plain()
            value.video_processor = None
            value.image_processor = None
            value.guider = None
            return value

        warnings = []
        with unittest.mock.patch(
                'diffusers.hooks.apply_group_offloading'), \
                unittest.mock.patch.object(
                    _wan._messages, 'warning', side_effect=warnings.append):
            _wan.animate2.place_wan_animate_2(pipe(), 'cpu', False, False, False)
            self.assertEqual(warnings, [])
            _wan.animate2.place_wan_animate_2(pipe(), 'cpu', False, False, True)
        self.assertEqual(len(warnings), 1)
        self.assertIn('--model-group-offload', warnings[0])
        self.assertIn('one placement', warnings[0])

    def test_wan_animate_2_compiles_transformer_blocks(self):
        from dgenerate.pipelinewrapper.videopipelines import wan as _wan

        class _Block(torch.nn.Module):
            def forward(self, x):
                return x

        class _Model(torch.nn.Module):
            _repeated_blocks = ['_Block']

            def __init__(self):
                super().__init__()
                self.block = _Block()

        class _Plain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

        def pipe(transformer):
            value = unittest.mock.Mock()
            value.transformer = transformer
            value.text_encoder = None
            value.image_encoder = None
            value.vae = None
            value.video_processor = None
            value.image_processor = None
            value.guider = None
            return value

        model = _Model()
        plain = _Plain()
        original_forward = model.block.forward.__func__
        with unittest.mock.patch(
                'importlib.util.find_spec', return_value=None):
            self.assertTrue(_wan.animate2._flex_attention_can_compile('mps'))
            self.assertFalse(_wan.animate2._flex_attention_can_compile('cuda'))
        self.assertEqual(
            _wan.animate2._flex_attention_can_compile('cpu'),
            _wan.animate2._pipelines.cpu_inductor_compiler_available())
        warnings = []
        with unittest.mock.patch.object(
                _wan._messages, 'warning', side_effect=warnings.append), \
                unittest.mock.patch.object(
                    _wan.animate2._pipelines, 'inductor_can_compile',
                    return_value=False):
            _wan.animate2.place_wan_animate_2(pipe(plain), 'cpu', False, False, False)
            _wan.animate2.place_wan_animate_2(pipe(model), 'cpu', False, False, False)
        self.assertIs(model.block.forward.__func__, original_forward)
        self.assertTrue(any('full score matrix' in message for message in warnings))

        with unittest.mock.patch(
                'importlib.util.find_spec', return_value=object()), \
                unittest.mock.patch(
                    'diffusers.hooks.apply_group_offloading') as apply_offload:
            _wan.animate2.place_wan_animate_2(pipe(model), 'cuda', True, False, False)
            compiled_forward = model.block.forward
            self.assertTrue(model.block._dgenerate_forward_compiled)
            _wan.animate2.place_wan_animate_2(pipe(model), 'cuda', True, False, False)
        self.assertIs(model.block.forward, compiled_forward)
        apply_offload.assert_called()
        self.assertEqual(apply_offload.call_args.kwargs['num_blocks_per_group'], 1)
        self.assertTrue(apply_offload.call_args.kwargs['use_stream'])

        skipped = _Model()
        warnings = []
        with unittest.mock.patch.dict(
                'os.environ', {'DGENERATE_TORCH_COMPILE': '0'}), \
                unittest.mock.patch(
                    'importlib.util.find_spec', return_value=object()), \
                unittest.mock.patch.object(
                    _wan._messages, 'warning', side_effect=warnings.append), \
                unittest.mock.patch('diffusers.hooks.apply_group_offloading'):
            _wan.animate2.place_wan_animate_2(pipe(skipped), 'cuda', False, False, False)
        self.assertFalse(getattr(skipped.block, '_dgenerate_forward_compiled', False))
        self.assertTrue(any('DGENERATE_TORCH_COMPILE=0' in message for message in warnings))
        self.assertTrue(any('full score matrix' in message for message in warnings))

    def test_torch_compile_flag_compiles_repeated_blocks(self):
        from dgenerate.pipelinewrapper import pipelines as _pipe_mod

        class _Block(torch.nn.Module):
            def forward(self, x):
                return x

        class _Denoiser(torch.nn.Module):
            _repeated_blocks = ['_Block']

            def __init__(self):
                super().__init__()
                self.block = _Block()

        class _Plain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

        pipe = unittest.mock.Mock()
        pipe.unet = None
        pipe.transformer = _Plain()
        pipe.transformer_2 = None
        warnings = []
        with unittest.mock.patch.object(
                _pipe_mod._messages, 'warning', side_effect=warnings.append):
            _pipe_mod.apply_torch_compile(pipe, 'cpu')
        self.assertTrue(any(
            'no repeated blocks' in message or 'C++ compiler' in message
            for message in warnings))

        warnings.clear()
        denoiser = _Denoiser()
        pipe.transformer = denoiser
        with unittest.mock.patch.object(
                _pipe_mod._messages, 'warning', side_effect=warnings.append), \
                unittest.mock.patch(
                    'importlib.util.find_spec', return_value=None):
            _pipe_mod.apply_torch_compile(pipe, 'cuda')
        self.assertFalse(getattr(denoiser.block, '_dgenerate_forward_compiled', False))
        self.assertTrue(any('Triton' in message for message in warnings))

        logs = []
        with unittest.mock.patch(
                'importlib.util.find_spec', return_value=object()), \
                unittest.mock.patch.object(
                    _pipe_mod._messages, 'log', side_effect=logs.append):
            _pipe_mod.apply_torch_compile(pipe, 'cuda')
        self.assertTrue(denoiser.block._dgenerate_forward_compiled)
        self.assertEqual(len(logs), 1)
        self.assertIn('Transformer block (1 _Block)', logs[0])
        self.assertNotIn('ControlNet', logs[0])
        self.assertNotIn('VAE', logs[0])
        self.assertFalse(torch._dynamo.config.force_parameter_static_shapes)
        import logging
        import dgenerate.messages as _messages
        inductor_log = logging.getLogger('torch._inductor.utils')
        self.assertGreaterEqual(inductor_log.getEffectiveLevel(), logging.ERROR)
        self.assertFalse(inductor_log.isEnabledFor(logging.WARNING))
        with _messages.with_level(_messages.DEBUG):
            _pipe_mod._configure_torch_compile_logging()
            self.assertTrue(inductor_log.isEnabledFor(logging.WARNING))
        _pipe_mod._COMPILE_LOG_QUIET = None
        _pipe_mod._configure_torch_compile_logging()
        self.assertFalse(inductor_log.isEnabledFor(logging.WARNING))
        compiled = denoiser.block.forward
        _pipe_mod.apply_torch_compile(pipe, 'cuda')
        self.assertIs(denoiser.block.forward, compiled)

        plain_pipe = unittest.mock.Mock()
        plain_pipe.unet = _Plain()
        plain_pipe.transformer = None
        plain_pipe.transformer_2 = None
        warnings.clear()
        with unittest.mock.patch.object(
                _pipe_mod._messages, 'warning', side_effect=warnings.append), \
                unittest.mock.patch(
                    'importlib.util.find_spec', return_value=object()):
            _pipe_mod.apply_torch_compile(plain_pipe, 'cuda')
        self.assertTrue(any('no repeated blocks' in message for message in warnings))

        class JointTransformerBlock(torch.nn.Module):
            def forward(self, x):
                return x

        class _SD3(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer_blocks = torch.nn.ModuleList(
                    [JointTransformerBlock(), JointTransformerBlock()])

        sd3 = _SD3()
        pipe.transformer = sd3
        logs.clear()
        with unittest.mock.patch(
                'importlib.util.find_spec', return_value=object()), \
                unittest.mock.patch.object(
                    _pipe_mod._messages, 'log', side_effect=logs.append):
            _pipe_mod.apply_torch_compile(pipe, 'cuda')
        self.assertTrue(sd3.transformer_blocks[0]._dgenerate_forward_compiled)
        self.assertTrue(sd3.transformer_blocks[1]._dgenerate_forward_compiled)
        self.assertEqual(len(logs), 1)
        self.assertIn('Transformer blocks (2 JointTransformerBlock)', logs[0])
        self.assertNotIn('ControlNet', logs[0])

        class BasicTransformerBlock(torch.nn.Module):
            def forward(self, x):
                return x

        class ResnetBlock2D(torch.nn.Module):
            def forward(self, x):
                return x

        class SDCascadeResBlock(torch.nn.Module):
            def forward(self, x):
                return x

        class _Control(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.down = torch.nn.ModuleList(
                    [BasicTransformerBlock(), BasicTransformerBlock()])

        class _VAE(torch.nn.Module):
            def __init__(self, count):
                super().__init__()
                self.decoder = torch.nn.ModuleList(
                    [ResnetBlock2D() for _ in range(count)])

        class _Cascade(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [SDCascadeResBlock(), SDCascadeResBlock()])

        extra = unittest.mock.Mock()
        extra.unet = _Cascade()
        extra.transformer = None
        extra.transformer_2 = None
        extra.controlnet = _Control()
        extra.vae = _VAE(2)
        extra.audio_vae = _VAE(2)
        logs.clear()
        with unittest.mock.patch(
                'importlib.util.find_spec', return_value=object()), \
                unittest.mock.patch.object(
                    _pipe_mod._messages, 'log', side_effect=logs.append):
            _pipe_mod.apply_torch_compile(extra, 'cuda')
        self.assertTrue(extra.unet.blocks[0]._dgenerate_forward_compiled)
        self.assertTrue(extra.controlnet.down[0]._dgenerate_forward_compiled)
        self.assertTrue(extra.vae.decoder[0]._dgenerate_forward_compiled)
        self.assertFalse(getattr(
            extra.audio_vae.decoder[0], '_dgenerate_forward_compiled', False))
        self.assertEqual(len(logs), 1)
        self.assertIn(
            'UNet blocks (2 SDCascadeResBlock), '
            'ControlNet blocks (2 BasicTransformerBlock), and '
            'VAE blocks (2 ResnetBlock2D)',
            logs[0])
        self.assertNotIn('audio', logs[0])

        lone = unittest.mock.Mock()
        lone.unet = None
        lone.transformer = None
        lone.transformer_2 = None
        lone.controlnet = None
        lone.vae = _VAE(1)
        with unittest.mock.patch(
                'importlib.util.find_spec', return_value=object()):
            _pipe_mod.apply_torch_compile(lone, 'cuda')
        self.assertFalse(getattr(
            lone.vae.decoder[0], '_dgenerate_forward_compiled', False))

        held = _Denoiser()
        pipe.transformer = held
        warnings.clear()
        with unittest.mock.patch.dict(
                'os.environ', {'DGENERATE_TORCH_COMPILE': '0'}), \
                unittest.mock.patch.object(
                    _pipe_mod._messages, 'warning', side_effect=warnings.append), \
                unittest.mock.patch(
                    'importlib.util.find_spec', return_value=object()):
            _pipe_mod.apply_torch_compile(pipe, 'cuda')
        self.assertFalse(getattr(held.block, '_dgenerate_forward_compiled', False))
        self.assertTrue(any('DGENERATE_TORCH_COMPILE=0' in message for message in warnings))

        quantized = _Denoiser()
        pipe.transformer = quantized
        warnings.clear()
        with unittest.mock.patch.object(
                _pipe_mod._messages, 'warning', side_effect=warnings.append), \
                unittest.mock.patch.object(
                    _pipe_mod, 'module_skips_group_offload', return_value=True), \
                unittest.mock.patch(
                    'importlib.util.find_spec', return_value=object()):
            _pipe_mod.apply_torch_compile(pipe, 'cuda')
        self.assertFalse(getattr(quantized.block, '_dgenerate_forward_compiled', False))
        self.assertTrue(any('Quantized' in message for message in warnings))

        omitted = _arguments.parse_args([
            '--model-type', 'sd', 'runwayml/stable-diffusion-v1-5',
            '--prompts', 'a cat',
        ], throw=True, log_error=False)
        self.assertFalse(omitted.torch_compile)
        requested = _arguments.parse_args([
            '--model-type', 'sd', 'runwayml/stable-diffusion-v1-5',
            '--torch-compile', '--prompts', 'a cat',
        ], throw=True, log_error=False)
        self.assertIs(requested.torch_compile, True)
        mapped = _arguments.parse_args([
            '--model-type', 'sd', 'runwayml/stable-diffusion-v1-5',
            '--torch-compile', 'text_encoder', 'prompt_upsampler',
            '--prompts', 'a cat',
        ], throw=True, log_error=False)
        self.assertEqual(mapped.torch_compile, ['text_encoder', 'prompt_upsampler'])

    def test_torch_compile_map_limits_components_and_compiles_decoder_layers(self):
        from dgenerate.pipelinewrapper import pipelines as _pipe_mod

        class _Block(torch.nn.Module):
            def forward(self, x):
                return x

        class _Denoiser(torch.nn.Module):
            _repeated_blocks = ['_Block']

            def __init__(self):
                super().__init__()
                self.block = _Block()

        class Qwen3DecoderLayer(torch.nn.Module):
            def forward(self, x):
                return x

        class _Upsampler(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [Qwen3DecoderLayer(), Qwen3DecoderLayer()])

        pipe = unittest.mock.Mock()
        pipe.unet = None
        pipe.transformer = _Denoiser()
        pipe.transformer_2 = None
        upsampler = _Upsampler()
        upsampler._dgenerate_compile = True
        pipe.prompt_upsampler = upsampler
        pipe.components = {'prompt_upsampler': upsampler}
        with unittest.mock.patch('importlib.util.find_spec', return_value=object()):
            _pipe_mod.apply_torch_compile(pipe, 'cuda', names=('vae',))
        self.assertFalse(getattr(pipe.transformer.block, '_dgenerate_forward_compiled', False))
        self.assertTrue(pipe.prompt_upsampler.layers[0]._dgenerate_forward_compiled)
        self.assertTrue(pipe.prompt_upsampler.layers[1]._dgenerate_forward_compiled)

        alias = _Upsampler()
        alias_pipe = unittest.mock.Mock()
        alias_pipe.unet = None
        alias_pipe.transformer = None
        alias_pipe.transformer_2 = None
        alias_pipe.prompt_upsampler = alias
        alias_pipe.prompt_enhancer = None
        alias_pipe.components = {'prompt_upsampler': alias}
        with unittest.mock.patch('importlib.util.find_spec', return_value=object()):
            _pipe_mod.apply_torch_compile(alias_pipe, 'cuda', names=('prompt_enhancer',))
        self.assertTrue(alias.layers[0]._dgenerate_forward_compiled)

    def test_load_quantized_module_applies_architecture_skips(self):
        import diffusers

        captured = {}

        class FakeTransformer:
            __name__ = 'WanTransformer3DModel'
            __module__ = 'diffusers.models.transformers.transformer_wan'

            @classmethod
            def from_pretrained(cls, model_path, **kwargs):
                captured['quantization_config'] = kwargs.get('quantization_config')
                module = unittest.mock.Mock()
                module.is_loaded_in_8bit = False
                return module

        FakeTransformer.__name__ = 'WanTransformer3DModel'

        with unittest.mock.patch.object(
                _video_quantization, '_quantizer_config',
                return_value=diffusers.BitsAndBytesConfig(load_in_4bit=True)):
            _video_quantization._load_quantized_module(
                FakeTransformer, 'org/wan', 'transformer', None, None,
                _pipelinewrapper.DataType.BFLOAT16, 'bnb;bits=4', None, True,
                None, offload=False)

        skipped = captured['quantization_config'].llm_int8_skip_modules
        self.assertIn('scale_shift_table', skipped)
        self.assertIn('patch_embedding', skipped)
        self.assertIn('condition_embedder', skipped)

    def test_wan_animate_2_null_text_encoder_not_reloaded(self):
        from dgenerate.pipelinewrapper.videopipelines import wan as _wan

        class _Spec:
            def __init__(self):
                self.default_creation_method = 'from_pretrained'
                self.pretrained_model_name_or_path = 'org/wan'

        class _FakePipe:
            def __init__(self, blocks=None, pretrained_model_name_or_path=None):
                self._component_specs = {
                    'text_encoder': _Spec(),
                    'vae': _Spec(),
                    'transformer': _Spec(),
                }
                self.text_encoder = None
                self.vae = None
                self.transformer = None
                self._updated = []
                self._loaded_names = None

            def update_components(self, **kwargs):
                self._updated.append(dict(kwargs))
                for name, value in kwargs.items():
                    setattr(self, name, value)

            def load_components(self, names=None, **kwargs):
                self._loaded_names = list(names) if names is not None else None
                for name in names or ():
                    setattr(self, name, f'loaded-{name}')

        class _FakePipelineClass:
            __name__ = 'WanAnimate2ModularPipeline'

            def __new__(cls, blocks=None, pretrained_model_name_or_path=None):
                return _FakePipe(blocks, pretrained_model_name_or_path)

        class _FakeBlocks:
            pass

        transformer = object()
        with unittest.mock.patch(
                'diffusers.WanAnimate2Blocks', _FakeBlocks), \
                unittest.mock.patch(
                    'diffusers.WanAnimate2DistilledBlocks', _FakeBlocks):
            pipe = _wan.animate2.load_wan_animate_2_pipeline(
                _FakePipelineClass,
                'org/wan',
                {'local_files_only': True},
                {'transformer': transformer, 'text_encoder': None},
                _pipelinewrapper.DataType.BFLOAT16)

        self.assertIs(pipe.transformer, transformer)
        self.assertIsNone(pipe.text_encoder)
        self.assertEqual(pipe._loaded_names, ['vae'])
        self.assertIn({'text_encoder': None}, pipe._updated)

    def test_ltx_family_from_index(self):
        self.assertEqual(
            _video_ltx.ltx_family_from_index({'_class_name': 'LTX2Pipeline'}),
            'ltx2')
        self.assertEqual(
            _video_ltx.ltx_family_from_index({'_class_name': 'LTXPipeline'}),
            'ltx')
        self.assertEqual(
            _video_ltx.ltx_family_from_index({'_class_name': 'LTXImageToVideoPipeline'}),
            'ltx')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_ltx.ltx_family_from_index({'_class_name': 'FluxPipeline'})

    def test_default_quant_names_include_connectors(self):
        self.assertTrue(
            _video_quantization._quantize_component('connectors', 'sdnq', None))
        self.assertTrue(
            _video_quantization._quantize_component('transformer', 'sdnq', None))
        self.assertTrue(
            _video_quantization._quantize_component('text_encoder', 'sdnq', None))
        self.assertFalse(
            _video_quantization._quantize_component('vae', 'sdnq', None))
        self.assertFalse(
            _video_quantization._quantize_component('prompt_upsampler', 'sdnq', None))
        self.assertFalse(
            _video_quantization._quantize_component('connectors', None, None))
        self.assertTrue(
            _video_quantization._quantize_component(
                'connectors', 'sdnq', ['connectors']))
        self.assertFalse(
            _video_quantization._quantize_component(
                'connectors', 'sdnq', ['transformer']))

    def test_video_lora_quantizer_planning_respects_text_encoder_replacements(self):
        class Pipeline:
            _lora_loadable_modules = ('transformer', 'text_encoder')

        components, quantizers = _video_lora._video_lora_component_quantizers(
            Pipeline, 'sdnq;type=int4', None, None, None,
            ('text_encoder',), ('CLIPTextModel;model=org/custom-encoder',))
        self.assertEqual(components, ('transformer', 'text_encoder'))
        self.assertEqual(quantizers, {'transformer': 'sdnq;type=int4'})

        _, quantizers = _video_lora._video_lora_component_quantizers(
            Pipeline, 'sdnq;type=int4', None, None, None,
            ('text_encoder',), ('+',))
        self.assertEqual(quantizers['text_encoder'], 'sdnq;type=int4')

        _, quantizers = _video_lora._video_lora_component_quantizers(
            Pipeline, 'sdnq;type=int4', None, None, None,
            ('text_encoder',),
            ('CLIPTextModel;model=org/custom-encoder;quantizer="bnb;bits=4"',))
        self.assertEqual(quantizers['text_encoder'], 'bnb;bits=4')

    def test_new_video_models_plan_transformer_lora_quantization_preflight(self):
        import diffusers

        for pipeline_class in (
                diffusers.HunyuanVideo15Pipeline,
                diffusers.HunyuanVideo15ImageToVideoPipeline,
                diffusers.MotifVideoPipeline,
                diffusers.MotifVideoImage2VideoPipeline):
            components, quantizers = _video_lora._video_lora_component_quantizers(
                pipeline_class, 'sdnq;type=int4', None, None, None, (), ())
            self.assertIn('transformer', components, pipeline_class.__name__)
            self.assertEqual(
                quantizers, {'transformer': 'sdnq;type=int4'}, pipeline_class.__name__)

    def test_video_lora_component_cache_identity_ignores_manual_quantizers(self):
        first = _video_lora._video_lora_component_uri_cache_key(
            ('transformer', 'text_encoder'),
            'org/transformer;quantizer="sdnq;type=int4"', None,
            ('text_encoder',),
            ('CLIPTextModel;model=org/encoder;quantizer="bnb;bits=4"',))
        second = _video_lora._video_lora_component_uri_cache_key(
            ('transformer', 'text_encoder'), 'org/transformer', None,
            ('text_encoder',), ('CLIPTextModel;model=org/encoder',))
        self.assertEqual(first, second)

    def test_resolve_ltx_index_class(self):
        from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors
        from diffusers import LTX2VideoTransformer3DModel
        self.assertIs(
            _video_quantization._resolve_index_class('ltx2', 'LTX2TextConnectors'),
            LTX2TextConnectors)
        self.assertIs(
            _video_quantization._resolve_index_class(
                'diffusers', 'LTX2VideoTransformer3DModel'),
            LTX2VideoTransformer3DModel)

    def test_pretrained_kwargs_uses_torch_dtype(self):
        import torch
        kwargs = _video_loading._pretrained_kwargs(
            None, None, None, True, None, _pipelinewrapper.DataType.BFLOAT16, True)
        self.assertEqual(kwargs.get('torch_dtype'), torch.bfloat16)
        self.assertNotIn('dtype', kwargs)

    def test_skip_prompt_enhancer(self):
        self.assertIsNone(
            _video_quantization._LTX_SKIP_OPTIONAL_MODULES['prompt_enhancer'])

    def test_quantized_classic_modules_resolves_connectors(self):
        loaded = {}

        def fake_load(component_class, model_path, subfolder, *args, **kwargs):
            loaded[subfolder] = component_class
            return object()

        index = {
            'transformer': ['diffusers', 'LTX2VideoTransformer3DModel'],
            'connectors': ['ltx2', 'LTX2TextConnectors'],
            'vae': ['diffusers', 'AutoencoderKLLTX2Video'],
            'prompt_upsampler': ['transformers', 'Gemma4ForConditionalGeneration'],
        }
        with unittest.mock.patch.object(
                _videopipelines.loading._util, 'fetch_model_index_dict', return_value=index), \
                unittest.mock.patch.object(
                    _video_quantization, '_load_quantized_module', side_effect=fake_load):
            modules = _video_quantization._quantized_classic_modules(
                'org/ltx', None, None, None, _pipelinewrapper.DataType.BFLOAT16,
                'sdnq', None, None, True, 'cpu', False)
        from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors
        self.assertIn('connectors', modules)
        self.assertIn('transformer', modules)
        self.assertNotIn('vae', modules)
        self.assertNotIn('prompt_upsampler', modules)
        self.assertIs(loaded['connectors'], LTX2TextConnectors)

    def test_quantized_classic_modules_skips_null_index_slots(self):
        loaded = {}

        def fake_load(component_class, model_path, subfolder, *args, **kwargs):
            loaded[subfolder] = component_class
            return object()

        index = {
            '_class_name': 'WanImageToVideoPipeline',
            'boundary_ratio': 0.9,
            'image_encoder': [None, None],
            'image_processor': [None, None],
            'text_encoder': ['transformers', 'UMT5EncoderModel'],
            'transformer': ['diffusers', 'WanTransformer3DModel'],
        }
        with unittest.mock.patch.object(
                _videopipelines.loading._util, 'fetch_model_index_dict', return_value=index), \
                unittest.mock.patch.object(
                    _video_quantization, '_load_quantized_module', side_effect=fake_load):
            modules = _video_quantization._quantized_classic_modules(
                'Wan-AI/Wan2.2-I2V-A14B-Diffusers', None, None, None,
                _pipelinewrapper.DataType.BFLOAT16,
                'sdnq', None, None, True, 'cpu', False,
                skip_names=frozenset({'transformer'}))
        self.assertNotIn('image_encoder', modules)
        self.assertNotIn('image_processor', modules)
        self.assertNotIn('transformer', modules)
        self.assertIn('text_encoder', modules)
        self.assertIn('text_encoder', loaded)

    def test_cache_kwargs_omits_mode(self):
        class Wrapper:
            model_path = 'org/ltx'
            model_type = _pipelinewrapper.ModelType.LTX2
            _revision = None
            _variant = None
            _subfolder = None
            _dtype = None
            device = 'cpu'
            model_cpu_offload = False
            model_sequential_offload = False
            _local_files_only = False
            _auth_token = None
            quantizer_uri = None
            quantizer_map = None

        keys = _video_loading._cache_kwargs(Wrapper())
        self.assertNotIn('mode', keys)
        self.assertNotIn('scheduler_uri', keys)
        self.assertFalse(keys['torch_compile'])
        animate = Wrapper()
        animate.model_type = _pipelinewrapper.ModelType.WAN_ANIMATE_2
        self.assertTrue(_video_loading._cache_kwargs(animate)['torch_compile'])
        animate.torch_compile = False
        self.assertTrue(_video_loading._cache_kwargs(animate)['torch_compile'])
        with unittest.mock.patch.dict('os.environ', {'DGENERATE_TORCH_COMPILE': '0'}):
            self.assertFalse(_video_loading._cache_kwargs(animate)['torch_compile'])
        self.assertNotIn(
            'scheduler_uri',
            inspect.signature(_video_loading._create_cached_video_pipeline).parameters)
        self.assertNotIn(
            'scheduler_uri',
            inspect.signature(_pipeline_mod._create_pipeline).parameters)
        video_exceptions = inspect.getclosurevars(
            _video_loading._create_cached_video_pipeline).nonlocals['exceptions']
        still_exceptions = inspect.getclosurevars(
            _pipeline_mod._create_pipeline).nonlocals['exceptions']
        self.assertIn('local_files_only', video_exceptions)
        self.assertIn('local_files_only', still_exceptions)

    def test_audio_guidance_writeback(self):
        source = _pipelinewrapper.GenerationArguments()
        source.guidance_scale = 3.0
        source.inference_steps = 30
        source.ltx_audio_guidance_scale = 7.0
        source.ltx_audio_guidance_rescale = 0.5
        dest = _pipelinewrapper.GenerationArguments()
        _videopipelines.apply_video_arg_rewrites(source, dest)
        self.assertEqual(dest.guidance_scale, 3.0)
        self.assertEqual(dest.inference_steps, 30)
        self.assertEqual(dest.ltx_audio_guidance_scale, 7.0)
        self.assertEqual(dest.ltx_audio_guidance_rescale, 0.5)

    def test_audio_sample_rate_warns_without_vocoder(self):
        audio = numpy.zeros((1, 8), dtype=numpy.float32)
        self.assertIsNone(
            _video_ltx.audio_sample_rate_from_pipeline(object(), audio))

        class Vocoder:
            class config:
                output_sampling_rate = 16000

        class Pipe:
            vocoder = Vocoder()

        self.assertEqual(
            _video_ltx.audio_sample_rate_from_pipeline(Pipe(), audio),
            16000)

    def test_wan_v2v_keeps_the_low_noise_expert(self):
        from dgenerate.pipelinewrapper.videopipelines.wan.video2video import (
            WanMoEVideoToVideoPipeline)

        init_names = inspect.signature(WanMoEVideoToVideoPipeline.__init__).parameters
        self.assertIn('transformer_2', init_names)
        self.assertIn('boundary_ratio', init_names)
        self.assertIn(
            'guidance_scale_2',
            inspect.signature(WanMoEVideoToVideoPipeline.__call__).parameters)

        high = object()
        low = object()

        class Source:
            def __init__(self):
                self.components = {
                    'tokenizer': object(),
                    'text_encoder': object(),
                    'transformer': high,
                    'vae': object(),
                    'scheduler': object(),
                    'transformer_2': low,
                }
                self.config = {'boundary_ratio': 0.875, 'expand_timesteps': False}

        def remember(self, tokenizer=None, text_encoder=None, transformer=None,
                     vae=None, scheduler=None, transformer_2=None,
                     boundary_ratio=None, expand_timesteps=False):
            self.transformer = transformer
            self.transformer_2 = transformer_2
            self.boundary_ratio = boundary_ratio
            self.expand_timesteps = expand_timesteps

        with unittest.mock.patch.object(WanMoEVideoToVideoPipeline, '__init__', remember):
            converted = _video_loading.pipeline_for_mode(Source(), 'wan-video', 'wan-t2v')
        self.assertIsInstance(converted, WanMoEVideoToVideoPipeline)
        self.assertIs(converted.transformer, high)
        self.assertIs(converted.transformer_2, low)
        self.assertEqual(converted.boundary_ratio, 0.875)
        self.assertIs(converted.expand_timesteps, False)

        class OneExpert:
            def __init__(self):
                self.components = {
                    'tokenizer': object(),
                    'text_encoder': object(),
                    'transformer': high,
                    'vae': object(),
                    'scheduler': object(),
                }
                self.config = {}

        class Stock:
            def __init__(self, tokenizer=None, text_encoder=None, transformer=None,
                         vae=None, scheduler=None):
                self.transformer = transformer

        with unittest.mock.patch(
                'dgenerate.pipelinewrapper.videopipelines.wan._wan_pipeline_class',
                return_value=Stock):
            plain = _video_loading.pipeline_for_mode(OneExpert(), 'wan-video', 'wan-t2v')
        self.assertIsInstance(plain, Stock)
        self.assertIs(plain.transformer, high)

    def test_wan_v2v_steps_switch_experts(self):
        import contextlib

        import diffusers
        from dgenerate.pipelinewrapper.videopipelines.wan.video2video import (
            WanMoEVideoToVideoPipeline)

        class Expert:
            def __init__(self, name, positive, negative):
                self.name = name
                self.positive = positive
                self.negative = negative
                self.dtype = torch.float32
                self.calls = []

            def cache_context(self, _name):
                return contextlib.nullcontext()

            def __call__(self, hidden_states, timestep, encoder_hidden_states,
                         attention_kwargs=None, return_dict=False):
                self.calls.append(float(timestep.flatten()[0]))
                value = self.positive if float(encoder_hidden_states.flatten()[0]) == 0.0 else self.negative
                return (torch.full_like(hidden_states, value),)

        class Config:
            def __init__(self):
                self.in_channels = 16

        class Scheduler:
            order = 1
            config = type('C', (), {'num_train_timesteps': 1000})()
            seen = []

            def set_timesteps(self, num_inference_steps, device=None, **kwargs):
                self.timesteps = torch.tensor([900.0, 100.0])

            def step(self, noise_pred, t, latents, return_dict=False):
                self.seen.append((float(t), float(noise_pred.flatten()[0])))
                return (latents,)

        high = Expert('high', 10.0, 0.0)
        high.config = Config()
        low = Expert('low', 3.0, 1.0)
        low.config = Config()

        class Host(WanMoEVideoToVideoPipeline):
            @property
            def _execution_device(self):
                return torch.device('cpu')

            def check_inputs(self, *args, **kwargs):
                return None

            def encode_prompt(self, **kwargs):
                return torch.zeros(1, 4), torch.ones(1, 4)

            def prepare_latents(self, *args, **kwargs):
                return args[8]

            def maybe_free_model_hooks(self):
                return None

        pipe = Host.__new__(Host)
        pipe._internal_dict = diffusers.configuration_utils.FrozenDict(
            boundary_ratio=0.875, expand_timesteps=False)
        pipe.transformer = high
        pipe.transformer_2 = low
        pipe.scheduler = Scheduler()
        pipe.vae_scale_factor_spatial = 8
        pipe._progress_bar_config = {'disable': True}

        pipe(
            prompt='a robot',
            guidance_scale=4.0,
            guidance_scale_2=3.0,
            num_inference_steps=2,
            strength=1.0,
            latents=torch.zeros(1, 16, 1, 2, 2),
            output_type='latent',
        )
        self.assertEqual(high.calls, [900.0, 900.0])
        self.assertEqual(low.calls, [100.0, 100.0])
        self.assertEqual(pipe.scheduler.seen, [(900.0, 40.0), (100.0, 7.0)])

    def test_pipeline_for_mode_shares_components(self):
        vae = object()

        class Base:
            def __init__(self):
                self.vae = vae
                self.components = {'vae': vae, 'unused': object()}

        class Other:
            def __init__(self, vae=None):
                self.vae = vae
                self.components = {'vae': vae}

            @classmethod
            def from_pipe(cls, pipe):
                raise AssertionError('from_pipe recasts dtype and breaks quantized modules')

        with unittest.mock.patch.object(
                _video_ltx, '_ltx_pipeline_class', return_value=Other):
            converted = _video_loading.pipeline_for_mode(Base(), 'ltx-image')
        self.assertIs(converted.vae, vae)
        self.assertIs(converted.components['vae'], vae)

    def test_sigma_expression_restores_scheduler(self):
        class Scheduler:
            def __init__(self):
                self.sigmas = [1.0, 0.0]
                self.timesteps = [10]
                self.num_inference_steps = 1

            def set_timesteps(self, steps):
                raise AssertionError('dynamic-shifting LTX-2 base sigmas do not call set_timesteps')

        class Pipe:
            scheduler = Scheduler()

        pipe = Pipe()
        values = _video_ltx._ltx_base_sigmas(pipe, False, 4)
        self.assertEqual(values, [1.0, 0.75, 0.5, 0.25])
        self.assertEqual(pipe.scheduler.sigmas, [1.0, 0.0])
        self.assertEqual(pipe.scheduler.timesteps, [10])
        self.assertEqual(pipe.scheduler.num_inference_steps, 1)

    def test_legacy_ltx_condition_schedule_without_mu(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        # scheduler_config.json from Lightricks/LTX-Video 0.9.0
        config = {
            'base_image_seq_len': 1024, 'base_shift': 0.95, 'invert_sigmas': False,
            'max_image_seq_len': 4096, 'max_shift': 2.05, 'num_train_timesteps': 1000,
            'shift': 1.0, 'shift_terminal': 0.1, 'use_beta_sigmas': False,
            'use_dynamic_shifting': True, 'use_exponential_sigmas': False,
            'use_karras_sigmas': False,
        }

        class Pipe:
            vae_spatial_compression_ratio = 32
            vae_temporal_compression_ratio = 8

        pipe = Pipe()
        original = FlowMatchEulerDiscreteScheduler.from_config(config)
        pipe.scheduler = original
        expected = _ltx_legacy._legacy_ltx_timesteps(original, 512, 512, 121, 50)

        timesteps = _ltx_legacy._fix_legacy_ltx_condition_schedule(pipe, 512, 512, 121, 50)
        self.assertIsNot(pipe.scheduler, original)
        self.assertTrue(original.config.use_dynamic_shifting)
        self.assertFalse(pipe.scheduler.config.use_dynamic_shifting)

        # the condition pipeline calls set_timesteps(timesteps=...) with no mu
        pipe.scheduler.set_timesteps(timesteps=timesteps, device='cpu')
        self.assertTrue(torch.allclose(pipe.scheduler.timesteps, expected, atol=1e-3))

        static = FlowMatchEulerDiscreteScheduler.from_config({**config, 'use_dynamic_shifting': False})
        pipe.scheduler = static
        self.assertIsNone(_ltx_legacy._fix_legacy_ltx_condition_schedule(pipe, 512, 512, 121, 50))
        self.assertIs(pipe.scheduler, static)

    def test_ltx_allows_frame_slice(self):
        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            frame_start=3,
            frame_end=10)
        config.check()

    def test_load_rgb_frames_slices_video(self):
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, 'clip.mp4')
        with _mediaoutput.VideoWriter(path, 12) as writer:
            for index in range(12):
                writer.write(PIL.Image.new('RGB', (64, 64), (index * 20, 0, 0)))

        frames, fps = _video_media.load_rgb_frames(path, frame_start=2, frame_end=9)
        try:
            self.assertEqual(len(frames), 8)
            self.assertAlmostEqual(fps, 12.0)
            self.assertTrue(all(frame.mode == 'RGB' for frame in frames))
        finally:
            for frame in frames:
                frame.close()

        frames, _ = _video_media.load_rgb_frames(path, max_frames=5)
        self.assertEqual(len(frames), 5)
        for frame in frames:
            frame.close()

        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_media.load_rgb_frames(path, frame_start=50)

        frames, fps = _video_media.load_rgb_frames('examples/media/earth.jpg')
        self.assertEqual(len(frames), 1)
        self.assertIsNone(fps)
        frames[0].close()

    def test_generic_download_mimetype_uses_extension(self):
        url = ('https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/'
               'examples/wan_animate/animate/video.mp4')
        mime = _mediainput.normalize_downloaded_mimetype(
            url, 'application/octet-stream')
        self.assertEqual(mime, 'video/mp4')
        self.assertTrue(_mediainput.mimetype_is_video(mime))
        self.assertFalse(_mediainput.mimetype_is_static_image(mime))

        mime = _mediainput.normalize_downloaded_mimetype(
            'https://example.test/download?id=1',
            'Application/Octet-Stream; charset=binary',
            cached_path=os.path.join('cache', 'clip.mp4'))
        self.assertTrue(_mediainput.mimetype_is_video(mime))

        mime = _mediainput.normalize_downloaded_mimetype(
            'https://example.test/photo.jpg', 'application/octet-stream')
        self.assertEqual(mime, 'image/jpeg')
        self.assertTrue(_mediainput.mimetype_is_static_image(mime))

        mime = _mediainput.normalize_downloaded_mimetype(
            'https://example.test/data.pfm', 'application/octet-stream')
        self.assertEqual(mime, 'application/octet-stream')
        self.assertTrue(_mediainput.mimetype_is_static_image(mime))

        mime = _mediainput.normalize_downloaded_mimetype(
            'https://example.test/weights.safetensors', 'application/octet-stream')
        self.assertEqual(mime, 'application/octet-stream')

        mime = _mediainput.normalize_downloaded_mimetype(
            'https://example.test/a.png', 'image/png; charset=binary')
        self.assertEqual(mime, 'image/png')

        with unittest.mock.patch(
                'dgenerate.mediainput._webcache.request_mimetype',
                return_value='application/octet-stream') as request:
            self.assertEqual(_mediainput.request_mimetype(url), 'video/mp4')
            request.assert_called_once_with(url, local_files_only=False)

    def test_load_rgb_frames_reads_octet_stream_video_url(self):
        url = ('https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/'
               'examples/wan_animate/animate/video.mp4')
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'clip.mp4')
            with _mediaoutput.VideoWriter(path, 12) as writer:
                for index in range(4):
                    writer.write(PIL.Image.new('RGB', (64, 64), (index * 40, 0, 0)))

            def fake_cache(uri, local_files_only=False, **kwargs):
                self.assertEqual(uri, url)
                return 'application/octet-stream', path

            frames = []
            try:
                with unittest.mock.patch(
                        'dgenerate.mediainput.create_web_cache_file', fake_cache):
                    frames, fps = _video_media.load_rgb_frames(url, max_frames=3)
                self.assertEqual(len(frames), 3)
                self.assertAlmostEqual(fps, 12.0)
                self.assertTrue(all(frame.mode == 'RGB' for frame in frames))
            finally:
                for frame in frames:
                    frame.close()

    def test_ltx_conditions_place_clips(self):
        class Pipe:
            vae_temporal_compression_ratio = 8
            duration_head = None

        start = [PIL.Image.new('RGB', (8, 8)) for _ in range(30)]
        end = [PIL.Image.new('RGB', (8, 8)) for _ in range(20)]
        args = _pipelinewrapper.GenerationArguments()
        args.video_frames = start
        args.end_video_frames = end

        legacy = _ltx_conditions._ltx_conditions(Pipe(), 'ltx', args, 49)
        self.assertEqual([len(c.video) for c in legacy], [25, 17])
        self.assertEqual([c.frame_index for c in legacy], [0, 32])

        ltx2 = _ltx_conditions._ltx_conditions(Pipe(), 'ltx2', args, 49)
        self.assertEqual([len(c.frames) for c in ltx2], [25, 17])
        self.assertEqual([c.index for c in ltx2], [0, 4])

        args.end_video_frames = None
        args.end_images = [PIL.Image.new('RGB', (8, 8))]
        mixed = _ltx_conditions._ltx_conditions(Pipe(), 'ltx2', args, 49)
        self.assertEqual(len(mixed[0].frames), 25)
        self.assertEqual(mixed[1].index, -1)

    def test_ltx_end_clip_needs_length_with_duration_head(self):
        class Pipe:
            vae_temporal_compression_ratio = 8
            duration_head = object()

        args = _pipelinewrapper.GenerationArguments()
        args.end_video_frames = [PIL.Image.new('RGB', (8, 8)) for _ in range(9)]
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _ltx_conditions._ltx_conditions(Pipe(), 'ltx2', args, None)

        args.end_video_frames = None
        args.video_frames = [PIL.Image.new('RGB', (8, 8)) for _ in range(12)]
        conditions = _ltx_conditions._ltx_conditions(Pipe(), 'ltx2', args, None)
        self.assertEqual(len(conditions[0].frames), 9)

    def test_ltx_condition_index_and_extra_group(self):
        earth = 'examples/media/earth.jpg'
        beach = 'examples/media/beach.jpg'
        parsed = _mediainput.parse_image_seed_uri(
            f'{earth};ltx-index=0;strength=0.5 ++ {beach};ltx-index=8;strength=1')
        self.assertEqual(parsed.ltx_condition_index, 0)
        self.assertEqual(parsed.ltx_condition_strength, 0.5)
        self.assertEqual(parsed.ltx_extra_conditions[0].images, [beach])
        self.assertEqual(parsed.ltx_extra_conditions[0].ltx_condition_index, 8)
        self.assertFalse(parsed.is_single_spec)
        ltx = _pipelinewrapper.ModelType.LTX2
        self.assertEqual(
            _videopipelines.classify_video_seed(ltx, parsed), 'ltx-condition')

        placed = _mediainput.parse_image_seed_uri(f'{earth};ltx-index=8')
        self.assertEqual(
            _videopipelines.classify_video_seed(ltx, placed), 'ltx-condition')

        softened = _pipelinewrapper.GenerationArguments()
        softened.image_seed_strength = 0.7
        softened.images = [PIL.Image.new('RGB', (8, 8))]
        self.assertEqual(_ltx_conditions._ltx_resolved_strength(None, softened), 0.7)
        self.assertEqual(_ltx_conditions._ltx_resolved_strength(0.4, softened), 0.4)
        self.assertTrue(_ltx_conditions._ltx_image_needs_conditions(softened))

    def test_latent_upscale_size_check(self):
        missing = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            ltx_latent_upscale=True)
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError):
            missing.check()

        odd = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            ltx_latent_upscale=True,
            output_size=(640, 352))
        odd.check()

        aligned = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            ltx_latent_upscale=True,
            output_size=(768, 512))
        aligned.check()

        bounds = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            prompts=[_prompt.Prompt('a')],
            ltx_video_min_seconds=[2.0, 4.0],
            ltx_video_max_seconds=[6.0, 8.0])
        bounds.check()
        self.assertEqual(bounds.calculate_generation_steps(), 2)
        pairs = [
            (arg.ltx_video_min_seconds, arg.ltx_video_max_seconds)
            for arg in bounds.iterate_diffusion_args()]
        self.assertEqual(pairs, [(2.0, 6.0), (4.0, 8.0)])

    def test_video_output_size_alignment_forces_and_warns(self):
        with unittest.mock.patch('dgenerate.messages.warning') as warning:
            size = _video_media._force_output_size_alignment(
                650, 350, 64, 'LTX')
        self.assertEqual(size, (640, 320))
        warning.assert_called_once()
        self.assertIn('640x320', warning.call_args.args[0])

        with unittest.mock.patch('dgenerate.messages.warning') as warning:
            size = _video_media._force_output_size_alignment(
                1000, 1000, 32, 'Wan')
        self.assertEqual(size, (992, 992))
        warning.assert_called_once()
        self.assertIn('992x992', warning.call_args.args[0])

    def test_ltx_latent_upscale_canvas_keeps_half_size_aligned(self):
        class Pipe:
            vae_spatial_compression_ratio = 32

        class Held:
            reference_downscale_factor = 1

        args = _pipelinewrapper.GenerationArguments()
        args.aspect_correct = True
        args.ltx_latent_upscale = False
        align = _videopipelines.ltx.conditions._ltx_canvas_align(Pipe(), Held(), 'ltx-image', args)
        self.assertEqual(align, 32)

        args.ltx_latent_upscale = True
        align = _videopipelines.ltx.conditions._ltx_canvas_align(Pipe(), Held(), 'ltx-image', args)
        self.assertEqual(align, 64)

        width, height = _video_media.conditioning_canvas(
            (1280, 720), 768, 512, True, align)
        self.assertEqual((width // 2) % 32, 0)
        self.assertEqual((height // 2) % 32, 0)

    def test_ltx_two_stage_is_one_generation(self):
        class Scheduler:
            def __init__(self):
                self.config = {'use_dynamic_shifting': True, 'shift_terminal': 0.1}

            @classmethod
            def from_config(cls, config, **overrides):
                scheduler = cls()
                scheduler.config = dict(config)
                scheduler.config.update(overrides)
                return scheduler

        class Pipe:
            def __init__(self):
                self.scheduler = Scheduler()
                self.vae = object()

            def __call__(self, stg_scale=None, audio_stg_scale=None, modality_scale=None,
                         audio_modality_scale=None, spatio_temporal_guidance_blocks=None,
                         use_cross_timestep=True, image_crf=None, min_seconds=1.0,
                         max_seconds=20.0, enable_prompt_enhancement=False, system_prompt=None,
                         decode_timestep=0.0, decode_noise_scale=None, **kwargs):
                raise AssertionError('call_pipeline should be used')

        calls = []

        def invoke(wrapper, pipeline, kwargs, user_args=None):
            calls.append(dict(kwargs))

            class Output:
                pass

            output = Output()
            if kwargs.get('output_type') == 'latent' and 'latents' not in kwargs:
                output.frames = torch.zeros(1, 4, 3, 2, 2)
                output.audio = torch.zeros(1, 2, 4)
            else:
                output.frames = [PIL.Image.new('RGB', (4, 4))]
                output.audio = None
            return output

        class UpPipe:
            def __init__(self, vae, latent_upsampler):
                self.vae = vae

            def enable_sequential_cpu_offload(self, device=None):
                return None

            def enable_model_cpu_offload(self, device=None):
                return None

            def __call__(self, **kwargs):
                calls.append({'upsample': tuple(kwargs['latents'].shape)})
                return (torch.zeros(1, 4, 3, 4, 4),)

        class Held:
            pipeline = Pipe()
            family = 'ltx2'

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.LTX2
            model_cpu_offload = False
            model_sequential_offload = False
            model_path = 'org/ltx'
            _revision = None
            _variant = None
            _subfolder = None
            _dtype = None
            _local_files_only = True
            _auth_token = None
            quantizer_uri = None
            quantizer_map = None
            transformer_uri = None
            lora_uris = None
            lora_fuse_scale = None

        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('fox')
        args.inference_steps = 8
        args.guidance_scale = 1
        args.ltx_audio_guidance_scale = 1
        args.video_fps = 24
        args.video_length = 5
        args.width = 768
        args.height = 512
        args.ltx_latent_upscale = True
        args.ltx_stg_scale = 1
        args.ltx_modality_scale = 3

        with unittest.mock.patch.object(
                _video_loading, '_create_cached_video_pipeline', return_value=Held()), \
                unittest.mock.patch.object(
                    _video_loading, 'pipeline_for_mode',
                    side_effect=lambda pipeline, mode, family: pipeline), \
                unittest.mock.patch.object(
                    _schedulers_mod, 'load_scheduler'), \
                unittest.mock.patch.object(
                    _videopipelines, '_invoke', side_effect=invoke), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.videopipelines.ltx._putil.fetch_model_index_dict',
                    return_value={'_class_name': 'LTX2Pipeline'}), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.videopipelines.ltx._components._check_ltx_latent_upsampler_available'), \
                unittest.mock.patch(
                    'diffusers.pipelines.ltx2.latent_upsampler.LTX2LatentUpsamplerModel.from_pretrained',
                    return_value=type('Upsampler', (), {'to': lambda self, *args, **kwargs: self})()), \
                unittest.mock.patch(
                    'diffusers.pipelines.ltx2.pipeline_ltx2_latent_upsample.LTX2LatentUpsamplePipeline',
                    UpPipe):
            frames, audio, sample_rate, fps = _video_ltx._call_ltx(Wrapper(), args)

        self.assertEqual(len(frames), 1)
        self.assertEqual(fps, 24)
        self.assertIsNone(audio)
        self.assertIsNone(sample_rate)
        self.assertEqual(calls[0]['width'], 384)
        self.assertEqual(calls[0]['height'], 256)
        self.assertEqual(calls[0]['output_type'], 'latent')
        self.assertEqual(calls[0]['stg_scale'], 1)
        self.assertEqual(calls[0]['spatio_temporal_guidance_blocks'], [28])
        self.assertEqual(calls[0]['modality_scale'], 3)
        self.assertEqual(calls[1]['upsample'], (1, 4, 3, 2, 2))
        self.assertEqual(calls[2]['width'], 768)
        self.assertEqual(calls[2]['height'], 512)
        self.assertEqual(calls[2]['guidance_scale'], 1)
        self.assertEqual(calls[2]['noise_scale'], calls[2]['sigmas'][0])
        self.assertEqual(len(calls[2]['sigmas']), 3)
        self.assertNotIn('ltx_stg_scale', calls[2])
        self.assertIn('latents', calls[2])

    def test_two_stage_enhances_once_and_hides_enhancer_from_stage_lora(self):
        class Scheduler:
            def __init__(self):
                self.config = {'use_dynamic_shifting': True, 'shift_terminal': 0.1}

            @classmethod
            def from_config(cls, config, **overrides):
                scheduler = cls()
                scheduler.config = dict(config)
                scheduler.config.update(overrides)
                return scheduler

        class Enhancer:
            def to(self, *args, **kwargs):
                return self

        enhancer = Enhancer()
        calls = []

        class Pipe:
            def __init__(self):
                self.scheduler = Scheduler()
                self.vae = object()
                self.prompt_enhancer = enhancer

            def enhance_prompt(self, prompt, system_prompt=None, **kwargs):
                calls.append({'enhance': prompt, 'system': system_prompt})
                return [prompt + ' enhanced']

        def invoke(wrapper, pipeline, kwargs, user_args=None):
            calls.append(dict(kwargs))

            class Output:
                pass

            output = Output()
            if kwargs.get('output_type') == 'latent' and 'latents' not in kwargs:
                output.frames = torch.zeros(1, 4, 3, 2, 2)
                output.audio = None
            else:
                output.frames = [PIL.Image.new('RGB', (4, 4))]
                output.audio = None
            return output

        class UpPipe:
            def __init__(self, vae, latent_upsampler):
                pass

            def __call__(self, **kwargs):
                return (torch.zeros(1, 4, 3, 4, 4),)

        seen = {}

        def load_on_pipeline(pipeline, **kwargs):
            seen['during_lora'] = pipeline.prompt_enhancer

        class Wrapper:
            device = 'cpu'
            model_path = 'org/ltx'
            model_cpu_offload = False
            model_sequential_offload = True
            lora_fuse_scale = None
            _dtype = None
            _auth_token = None
            _local_files_only = True

        pipe = Pipe()
        wrapper = Wrapper()

        args = _pipelinewrapper.GenerationArguments()
        args.ltx_stage_lora_uris = ['org/ltx;weight-name=stage.safetensors']
        kwargs = {
            'prompt': 'fox',
            'enable_prompt_enhancement': True,
            'width': 768,
            'height': 512,
            'guidance_scale': 3,
        }

        def generate_enhanced(pipe, encoder, prompt, system_prompt, image, seed, counter,
                              overrides, dedicated_enhancer=False):
            calls.append({'enhance': prompt, 'system': system_prompt})
            return prompt + ' enhanced'

        with unittest.mock.patch.object(_videopipelines, '_invoke', side_effect=invoke), \
                unittest.mock.patch.object(
                    _uris_mod.LoRAUri, 'load_on_pipeline', side_effect=load_on_pipeline), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.promptenhance._fast_encoder',
                    return_value=contextlib.nullcontext()), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.promptenhance._generate_ltx_enhance',
                    side_effect=generate_enhanced), \
                unittest.mock.patch(
                    'diffusers.pipelines.ltx2.latent_upsampler.LTX2LatentUpsamplerModel.from_pretrained',
                    return_value=type('Upsampler', (), {'to': lambda self, *args, **kwargs: self})()), \
                unittest.mock.patch(
                    'diffusers.pipelines.ltx2.pipeline_ltx2_latent_upsample.LTX2LatentUpsamplePipeline',
                    UpPipe):
            _video_ltx._ltx_two_stage(wrapper, pipe, None, args, kwargs, False)

        self.assertEqual(calls[0]['enhance'], 'fox')
        self.assertTrue(calls[0]['system'])
        self.assertEqual(calls[1]['prompt'], 'fox enhanced')
        self.assertFalse(calls[1]['enable_prompt_enhancement'])
        self.assertEqual(calls[2]['prompt'], 'fox enhanced')
        self.assertFalse(calls[2]['enable_prompt_enhancement'])
        self.assertIsNone(seen['during_lora'])
        self.assertIs(pipe.prompt_enhancer, enhancer)

    def test_ltx_prompt_enhancer_uses_image_prompt_and_releases_bnb8_model(self):
        from diffusers.pipelines.ltx2.utils import LTX2_5_I2V_DEFAULT_SYSTEM_PROMPT
        from dgenerate.pipelinewrapper.videopipelines import ltx as _ltx

        image = PIL.Image.new('RGB', (8, 8))

        class Enhancer:
            def __init__(self):
                self.calls = []

            def enhance_prompt(self, **kwargs):
                self.calls.append(kwargs)
                return ['rewritten prompt']

        enhancer = Enhancer()
        pipe = unittest.mock.Mock(prompt_enhancer=enhancer)
        wrapper = unittest.mock.Mock(device='cuda')
        user_args = unittest.mock.Mock(
            pipeline_prompt_enhance_seed=None,
            pipeline_prompt_enhance_temperature=None,
            pipeline_prompt_enhance_top_p=None,
            pipeline_prompt_enhance_top_k=None,
            pipeline_prompt_enhance_presence_penalty=None,
            pipeline_prompt_enhance_max_new_tokens=None,
            pipeline_prompt_enhance_min_new_tokens=None,
            pipeline_prompt_enhance_gpu_headroom=None)
        kwargs = {'prompt': 'starting prompt', 'image': image,
                  'enable_prompt_enhancement': True}
        generated = {}

        def generate_enhanced(pipe, encoder, prompt, system_prompt, image, seed, counter,
                              overrides, dedicated_enhancer=False):
            generated['system_prompt'] = system_prompt
            generated['image'] = image
            generated['dedicated'] = dedicated_enhancer
            return 'rewritten prompt'

        with unittest.mock.patch.object(
                _ltx._putil, 'is_loaded_in_8bit_bnb', return_value=True), \
                unittest.mock.patch.object(_ltx.torch.cuda, 'is_available', return_value=True), \
                unittest.mock.patch.object(_ltx.torch.cuda, 'empty_cache'), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.promptenhance._generate_ltx_enhance',
                    side_effect=generate_enhanced):
            _ltx._enhance_ltx_prompt_once(wrapper, pipe, kwargs, user_args)

        self.assertEqual(kwargs['prompt'], 'rewritten prompt')
        self.assertFalse(kwargs['enable_prompt_enhancement'])
        self.assertEqual(generated['system_prompt'], LTX2_5_I2V_DEFAULT_SYSTEM_PROMPT)
        self.assertIs(generated['image'], image)
        self.assertTrue(generated['dedicated'])
        self.assertIsNone(pipe.prompt_enhancer)

    def test_ltx_text_encoder_enhancer_uses_rewrite_prompt(self):
        from diffusers.pipelines.ltx2.utils import LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT
        from dgenerate.pipelinewrapper.videopipelines import ltx as _ltx

        pipe = unittest.mock.Mock(prompt_enhancer=None, text_encoder=object(), tokenizer=object())
        wrapper = unittest.mock.Mock(device='cuda', _local_files_only=True)
        user_args = unittest.mock.Mock(
            pipeline_prompt_enhance_seed=None, seed=42,
            pipeline_prompt_enhance_temperature=None,
            pipeline_prompt_enhance_top_p=None,
            pipeline_prompt_enhance_top_k=None,
            pipeline_prompt_enhance_presence_penalty=None,
            pipeline_prompt_enhance_max_new_tokens=None,
            pipeline_prompt_enhance_min_new_tokens=None)
        kwargs = {'prompt': 'fox', 'enable_prompt_enhancement': True}

        with unittest.mock.patch.object(_ltx._vp, '_offload_requested', return_value=True), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.promptenhance.rewrite_prompt',
                    return_value='long fox') as rewrite, \
                unittest.mock.patch.object(_ltx.torch.cuda, 'is_available', return_value=False):
            _ltx._enhance_ltx_prompt_once(wrapper, pipe, kwargs, user_args)

        rewrite.assert_called_once()
        self.assertTrue(rewrite.call_args.kwargs['ltx_enhance'])
        self.assertEqual(rewrite.call_args.args[2], LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT)
        self.assertEqual(kwargs['prompt'], 'long fox')
        self.assertFalse(kwargs['enable_prompt_enhancement'])

    def test_quantized_ltx_enhancer_uses_default_bfloat16_dtype(self):
        from transformers import AutoProcessor
        from dgenerate.pipelinewrapper.videopipelines import ltx as _ltx

        enhancer = unittest.mock.Mock()
        pipe = unittest.mock.Mock()
        wrapper = unittest.mock.Mock(
            device='cuda', _dtype=_pipelinewrapper.DataType.AUTO,
            _auth_token=None, _local_files_only=True, model_cpu_offload=False,
            model_sequential_offload=False, model_group_offload=False)

        config = unittest.mock.Mock(model_type='gemma4')
        with unittest.mock.patch.object(
                _video_quantization, '_load_quantized_module', return_value=enhancer) as load_model, \
                unittest.mock.patch.object(
                    _video_quantization, '_quantized_device_map', return_value={'': 'cuda'}), \
                unittest.mock.patch.object(
                    AutoProcessor, 'from_pretrained', return_value=object()), \
                unittest.mock.patch(
                    'transformers.AutoConfig.from_pretrained', return_value=config), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.util.estimate_model_memory_use', return_value=1), \
                unittest.mock.patch.object(
                    _ltx._putil, 'is_loaded_in_8bit_bnb', return_value=False):
            _ltx._ensure_prompt_enhancer(
                wrapper, pipe, 'google/gemma-4-E2B-it;quantizer="sdnq;type=int4"')

        self.assertIs(load_model.call_args.args[5], _pipelinewrapper.DataType.BFLOAT16)
        enhancer.to.assert_called_once_with('cuda')

    def test_standard_ltx_call_enhances_before_pipeline_inference(self):
        from dgenerate.pipelinewrapper.videopipelines import ltx as _ltx

        events = []

        class Enhancer:
            def to(self, device):
                events.append(('move', device))
                return self

        enhancer = Enhancer()
        pipe = unittest.mock.Mock(prompt_enhancer=enhancer)
        wrapper = unittest.mock.Mock(device='cuda')
        kwargs = {'prompt': 'starting prompt', 'enable_prompt_enhancement': True}
        user_args = unittest.mock.Mock(
            ltx_latent_upscale=False, ltx_video_decoder='vae', ltx_diffusion_decode_tile=None,
            ltx_diffusion_decoder=None, pipeline_prompt_enhance_seed=None,
            pipeline_prompt_enhance_temperature=None, pipeline_prompt_enhance_top_p=None,
            pipeline_prompt_enhance_top_k=None, pipeline_prompt_enhance_presence_penalty=None,
            pipeline_prompt_enhance_max_new_tokens=None, pipeline_prompt_enhance_min_new_tokens=None,
            pipeline_prompt_enhance_gpu_headroom=None)

        def generate_enhanced(*args, **kwargs):
            events.append('enhance')
            return 'rewritten prompt'

        def invoke(_wrapper, _pipe, call_kwargs, user_args=None):
            events.append('inference')
            self.assertIsNone(_pipe.prompt_enhancer)
            self.assertEqual(call_kwargs['prompt'], 'rewritten prompt')
            self.assertFalse(call_kwargs['enable_prompt_enhancement'])
            return unittest.mock.Mock(frames=['latent'], audio=None)

        with unittest.mock.patch.object(
                _ltx._vp, '_invoke', side_effect=invoke), \
                unittest.mock.patch.object(
                    _ltx, '_ltx_pixels_from_output', return_value=(['frame'], None, None)), \
                unittest.mock.patch.object(
                    _ltx._putil, 'is_loaded_in_8bit_bnb', return_value=False), \
                unittest.mock.patch.object(_ltx.torch.cuda, 'is_available', return_value=False), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.promptenhance._fast_encoder',
                    return_value=contextlib.nullcontext()), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.promptenhance._generate_ltx_enhance',
                    side_effect=generate_enhanced):
            result = _ltx._complete_ltx_call(
                wrapper, pipe, None, user_args, kwargs, 'ltx2')

        self.assertEqual(result, (['frame'], None, None))
        self.assertIs(pipe.prompt_enhancer, enhancer)
        self.assertLess(events.index('enhance'), events.index(('move', 'cpu')))
        self.assertLess(events.index(('move', 'cpu')), events.index('inference'))

    def test_lora_disk_fuse_is_opt_in_for_preflight_and_disk_stream(self):
        loading = _videopipelines.loading
        self.assertFalse(loading._preflight_video_loras(
            ['org/lora'], {'transformer': 'bnb'}, False))
        self.assertTrue(loading._preflight_video_loras(
            ['org/lora'], {'transformer': 'bnb'}, True))
        self.assertFalse(loading._preflight_video_loras(
            ['org/lora'], {}, True))
        self.assertTrue(loading._attach_video_loras_after_load({}, True, False))
        self.assertFalse(loading._attach_video_loras_after_load({}, True, True))
        self.assertTrue(loading._attach_video_loras_after_load({}, False, True))
        self.assertFalse(loading._attach_video_loras_after_load(
            {'transformer': 'cache'}, True, False))

    def test_video_lora_preflight_persists_in_sqlite_and_skips_missing_components(self):
        import hashlib

        class Component:
            def __init__(self, lora_attached=False):
                self.peft_config = {'0': object()} if lora_attached else {}

            def state_dict(self):
                return {}

            def save_pretrained(self, path):
                os.makedirs(path)

        class Pipeline:
            loads = 0

            def __init__(self):
                self.transformer = Component(lora_attached=True)
                # Wan declares this optional component as LoRA-loadable, but
                # this checkpoint has neither a second transformer nor an
                # adapter for it.
                self.transformer_2 = None

            @classmethod
            def from_pretrained(cls, model_path, **kwargs):
                cls.loads += 1
                return cls()

            def unload_lora_weights(self):
                self.transformer.peft_config = {}

        with tempfile.TemporaryDirectory() as cache_dir:
            cache_root = os.path.join(cache_dir, 'video_lora_fused')
            os.makedirs(cache_root)
            identity = repr((
                'org/model', str(_pipelinewrapper.ModelType.WAN), None, None, None,
                None, ('org/lora;scale=1',), 1.0, (),
                ('transformer', 'transformer_2')))
            preferred_path = os.path.join(
                cache_root, hashlib.sha256(identity.encode('utf-8')).hexdigest())
            os.makedirs(preferred_path)

            with unittest.mock.patch.object(
                    _pipeline_mod, 'get_converted_checkpoint_cache_dir',
                    return_value=cache_dir), \
                    unittest.mock.patch.object(_video_lora, '_apply_video_loras') as apply_loras:
                args = (
                    Pipeline, 'org/model', {}, {}, _pipelinewrapper.ModelType.WAN,
                    ['org/lora;scale=1'], None, None, True, 'wan',
                )
                components, manifest = _video_lora._preflight_quantized_video_loras(
                    *args, components=('transformer', 'transformer_2'))

                self.assertEqual(set(components), {'transformer'})
                self.assertEqual(set(manifest), {'transformer'})
                self.assertNotEqual(os.path.dirname(components['transformer']), preferred_path)
                self.assertTrue(os.path.isfile(os.path.join(
                    cache_dir, 'video_lora_fused', 'cache.db')))
                self.assertEqual(Pipeline.loads, 1)
                apply_loras.assert_called_once()

                with unittest.mock.patch.object(
                        Pipeline, 'from_pretrained', side_effect=AssertionError('cache miss')):
                    reused_components, reused_manifest = (
                        _video_lora._preflight_quantized_video_loras(
                            *args, components=('transformer', 'transformer_2')))

                self.assertEqual(reused_components, components)
                self.assertEqual(reused_manifest, manifest)
                self.assertEqual(Pipeline.loads, 1)

    def test_video_lora_preflight_rebuilds_malformed_component_manifest(self):
        class Component:
            def __init__(self):
                self.peft_config = {'0': object()}

            def state_dict(self):
                return {}

            def save_pretrained(self, path):
                os.makedirs(path)

        class Pipeline:
            loads = 0

            def __init__(self):
                self.transformer = Component()
                self.transformer_2 = Component()

            @classmethod
            def from_pretrained(cls, model_path, **kwargs):
                cls.loads += 1
                return cls()

            def unload_lora_weights(self):
                self.transformer.peft_config = {}
                self.transformer_2.peft_config = {}

        with tempfile.TemporaryDirectory() as cache_dir:
            with unittest.mock.patch.object(
                    _pipeline_mod, 'get_converted_checkpoint_cache_dir',
                    return_value=cache_dir), \
                    unittest.mock.patch.object(_video_lora, '_apply_video_loras'):
                args = (
                    Pipeline, 'org/model', {}, {}, _pipelinewrapper.ModelType.WAN,
                    ['org/lora;scale=1'], None, None, True, 'wan',
                )
                components, _ = _video_lora._preflight_quantized_video_loras(
                    *args, components=('transformer', 'transformer_2'))
                manifest_path = os.path.join(
                    os.path.dirname(components['transformer']), 'components.json')
                with open(manifest_path, encoding='utf-8') as manifest_file:
                    manifest = json.load(manifest_file)
                manifest.pop('transformer_2')
                with open(manifest_path, 'w', encoding='utf-8') as manifest_file:
                    json.dump(manifest, manifest_file)

                _video_lora._preflight_quantized_video_loras(
                    *args, components=('transformer', 'transformer_2'))

        self.assertEqual(Pipeline.loads, 2)

    def _decoder_wrapper(self):
        return unittest.mock.Mock(
            model_path='org/ltx',
            _dtype=_pipelinewrapper.DataType.BFLOAT16,
            _auth_token=None,
            _local_files_only=True,
            device='cpu',
            model_cpu_offload=False,
            model_sequential_offload=False,
            model_group_offload=False)

    def test_diffusion_decoder_gathers_when_natten_is_missing(self):
        import diffusers.models.autoencoders.ltx2_diffusion_decoder as decoder_module
        from dgenerate.pipelinewrapper.videopipelines.ltx.neighborhood import (
            _LTXWindowNeighborhoodProcessor)

        class MissingKernels:
            def __init__(self):
                raise ImportError('no shi-labs/natten build for this platform')

        decoder = unittest.mock.Mock()
        held = unittest.mock.Mock(spec=[])
        decode_pipe = unittest.mock.Mock(return_value=(['frame'],))

        with unittest.mock.patch(
                'diffusers.LTX2VideoDiffusionDecoderModel.from_pretrained',
                return_value=decoder), \
                unittest.mock.patch(
                    'diffusers.LTX2VideoDiffusionDecodePipeline',
                    return_value=decode_pipe), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.videopipelines.media.frames_from_output',
                    return_value=['ok']), \
                unittest.mock.patch.object(
                    decoder_module, 'LTX2VideoVaeNeighborhoodNattenProcessor', MissingKernels):
            result = _ltx_decoder._decode_ltx_diffusion(
                self._decoder_wrapper(), unittest.mock.Mock(), held, None, None)

        processor = decoder.set_attn_processor.call_args.args[0]
        self.assertIsInstance(processor, _LTXWindowNeighborhoodProcessor)
        self.assertNotIsInstance(
            processor, decoder_module.LTX2VideoVaeNeighborhoodAttnProcessor)
        decoder.enable_tiling.assert_called_once()
        from dgenerate.pipelinewrapper.videopipelines.ltx import decoder as ltx_decoder
        tile = ltx_decoder._ltx_fallback_decode_tile('256x256x16')
        self.assertEqual(tile[:3], (256, 256, 16))
        self.assertEqual(tile[3:5], (192, 192))
        self.assertEqual(tile[5], 8)
        tile = decoder.enable_tiling.call_args.kwargs
        self.assertEqual(tile['tile_sample_min_height'], 384)
        self.assertEqual(tile['tile_sample_min_width'], 384)
        self.assertEqual(tile['tile_sample_min_num_frames'], 24)
        self.assertLess(tile['tile_sample_stride_height'], 384)
        self.assertLess(tile['tile_sample_stride_num_frames'], 24)
        self.assertEqual(result, ['ok'])

    def test_diffusion_decoder_keeps_natten_processor(self):
        import diffusers.models.autoencoders.ltx2_diffusion_decoder as decoder_module

        class Loaded:
            def __init__(self):
                self.loaded = True

        decoder = unittest.mock.Mock()
        held = unittest.mock.Mock(spec=[])
        decode_pipe = unittest.mock.Mock(return_value=(['frame'],))

        with unittest.mock.patch(
                'diffusers.LTX2VideoDiffusionDecoderModel.from_pretrained',
                return_value=decoder), \
                unittest.mock.patch(
                    'diffusers.LTX2VideoDiffusionDecodePipeline',
                    return_value=decode_pipe), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.videopipelines.media.frames_from_output',
                    return_value=['ok']), \
                unittest.mock.patch.object(
                    decoder_module, 'LTX2VideoVaeNeighborhoodNattenProcessor', Loaded):
            _ltx_decoder._decode_ltx_diffusion(
                self._decoder_wrapper(), unittest.mock.Mock(), held, None, None)

        processor = decoder.set_attn_processor.call_args.args[0]
        self.assertIsInstance(processor, Loaded)
        decoder.enable_tiling.assert_not_called()

    def test_diffusion_decoder_reuses_main_pipeline_module(self):
        import diffusers.models.autoencoders.ltx2_diffusion_decoder as decoder_module
        from dgenerate.pipelinewrapper.videopipelines.ltx.neighborhood import (
            _LTXWindowNeighborhoodProcessor)

        class MissingKernels:
            def __init__(self):
                raise ImportError('no shi-labs/natten build for this platform')

        class StubDecoder(torch.nn.Module):
            def enable_tiling(self, *args, **kwargs):
                pass

            def set_attn_processor(self, processor):
                self.processor = processor

        decoder = StubDecoder()
        pipe = unittest.mock.Mock(
            diffusion_decoder=decoder,
            scheduler=unittest.mock.Mock(),
            vae=unittest.mock.Mock())
        held = unittest.mock.Mock(spec=[])
        decode_pipe = unittest.mock.Mock(return_value=(['frame'],))

        with unittest.mock.patch(
                'diffusers.LTX2VideoDiffusionDecoderModel.from_pretrained') as load_decoder, \
                unittest.mock.patch(
                    'diffusers.LTX2VideoDiffusionDecodePipeline',
                    return_value=decode_pipe), \
                unittest.mock.patch(
                    'dgenerate.pipelinewrapper.videopipelines.media.frames_from_output',
                    return_value=['ok']), \
                unittest.mock.patch.object(
                    decoder_module, 'LTX2VideoVaeNeighborhoodNattenProcessor', MissingKernels):
            _ltx_decoder._decode_ltx_diffusion(
                self._decoder_wrapper(), pipe, held, None, None)

        load_decoder.assert_not_called()
        self.assertIsInstance(decoder.processor, _LTXWindowNeighborhoodProcessor)
        decode_pipe.assert_called_once()

    def test_diffusion_decode_progress_updates_once_per_denoise(self):
        from dgenerate.pipelinewrapper.videopipelines.ltx import decoder as ltx_decoder

        updates = []

        class Bar:
            def __init__(self, total):
                self.total = total

            def update(self):
                updates.append(self.total)

            def close(self):
                updates.append('close')

        class Inner:
            def forward_stages_1_to_3(self, hidden):
                return hidden

            def denoise(self):
                return 'decoded'

        class Outer:
            use_tiling = False
            decoder = Inner()

        class Pipe:
            diffusion_decoder = Outer()

            def set_progress_bar_config(self, **kwargs):
                self.config = kwargs

            def progress_bar(self, total):
                return Bar(total)

        pipe = Pipe()
        inner = pipe.diffusion_decoder.decoder
        with ltx_decoder._diffusion_decode_progress(pipe):
            inner.forward_stages_1_to_3(torch.zeros(1, 4, 2, 2, 2))
            inner.denoise()
            inner.denoise()
        self.assertEqual(updates, [1, 1, 'close'])
        self.assertEqual(pipe.config['desc'], 'Diffusion decode')
        self.assertEqual(inner.denoise(), 'decoded')
        self.assertEqual(updates, [1, 1, 'close'])

    def test_diffusion_decode_parks_denoiser_before_audio(self):
        from dgenerate.pipelinewrapper.videopipelines import ltx as ltx_module

        class Track(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.devices = []

            def to(self, *args, **kwargs):
                if args:
                    self.devices.append(args[0])
                return super().to(*args, **kwargs)

        transformer = Track()
        audio_vae = Track()
        vocoder = Track()
        pipe = unittest.mock.Mock(
            spec=['transformer', 'audio_vae', 'vocoder', 'maybe_free_model_hooks'],
            transformer=transformer,
            audio_vae=audio_vae,
            vocoder=vocoder,
            maybe_free_model_hooks=lambda: None)
        wrapper = self._decoder_wrapper()
        held = unittest.mock.Mock(spec=[])
        order = []

        def decode(*args, **kwargs):
            order.append('video')
            self.assertEqual(transformer.devices[-1], 'cpu')
            self.assertEqual(audio_vae.devices, [])
            return ['frame']

        def waveform(pipe_arg, audio):
            order.append('audio')
            self.assertEqual(audio_vae.devices, [])
            return 'wave'

        output = unittest.mock.Mock(frames=torch.zeros(1), audio=torch.zeros(1))
        with unittest.mock.patch.object(ltx_module._decoder, '_decode_ltx_diffusion', side_effect=decode), \
                unittest.mock.patch.object(ltx_module, '_waveform_from_audio_latents', side_effect=waveform), \
                unittest.mock.patch.object(
                    ltx_module, 'audio_sample_rate_from_pipeline', return_value=24000):
            frames, audio, rate = ltx_module._ltx_pixels_from_output(
                wrapper, pipe, held, output, True, None)

        self.assertEqual(order, ['video', 'audio'])
        self.assertEqual(frames, ['frame'])
        self.assertEqual(audio, 'wave')
        self.assertEqual(rate, 24000)
        self.assertEqual(audio_vae.devices, ['cpu'])
        self.assertEqual(vocoder.devices, ['cpu'])

    def test_neighborhood_attention_matches_inward_window(self):
        from dgenerate.pipelinewrapper.videopipelines.ltx import neighborhood

        def reference(query, key, value, kernel_size):
            batch, frames, height, width, heads, dim = query.shape
            kernel_t, kernel_h, kernel_w = kernel_size
            output = torch.empty_like(query)
            for t in range(frames):
                for h in range(height):
                    for w in range(width):
                        start_t = min(max(t - kernel_t // 2, 0), frames - kernel_t)
                        start_h = min(max(h - kernel_h // 2, 0), height - kernel_h)
                        start_w = min(max(w - kernel_w // 2, 0), width - kernel_w)
                        keys = key[
                            :, start_t:start_t + kernel_t,
                            start_h:start_h + kernel_h,
                            start_w:start_w + kernel_w]
                        values = value[
                            :, start_t:start_t + kernel_t,
                            start_h:start_h + kernel_h,
                            start_w:start_w + kernel_w]
                        keys = keys.reshape(batch, -1, heads, dim)
                        values = values.reshape(batch, -1, heads, dim)
                        scores = torch.einsum('bhd,bkhd->bhk', query[:, t, h, w], keys)
                        weights = torch.softmax(scores.float(), dim=-1).to(values.dtype)
                        output[:, t, h, w] = torch.einsum('bhk,bkhd->bhd', weights, values)
            return output

        torch.manual_seed(0)
        query = torch.randn(1, 4, 5, 6, 2, 4)
        key = torch.randn_like(query)
        value = torch.randn_like(query)
        kernel = (3, 3, 3)
        with unittest.mock.patch.object(neighborhood, '_NEIGHBORHOOD_BUDGET_BYTES', 1):
            gathered = neighborhood._neighborhood_attention(query, key, value, kernel)
        expected = reference(query, key, value, kernel)
        self.assertTrue(torch.allclose(gathered, expected, atol=1e-5, rtol=1e-5))

        # The border window slides inward. A length-3 cube on 5 frames is
        # frames 0..2 at the start and 2..4 at the end, so the means are 1 and 3.
        frames = torch.arange(5, dtype=torch.float32).view(1, 5, 1, 1, 1, 1)
        ones = torch.ones_like(frames)
        border = neighborhood._neighborhood_attention(ones, ones, frames, (3, 1, 1))
        self.assertAlmostEqual(border[0, 0, 0, 0, 0, 0].item(), 1.0)
        self.assertAlmostEqual(border[0, 2, 0, 0, 0, 0].item(), 2.0)
        self.assertAlmostEqual(border[0, 4, 0, 0, 0, 0].item(), 3.0)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_neighborhood_attention_triton_matches_gather(self):
        from dgenerate.pipelinewrapper.videopipelines.ltx import neighborhood

        self.assertTrue(neighborhood._triton_neighborhood_ready())
        torch.manual_seed(1)
        query = torch.randn(1, 3, 6, 8, 2, 64, device='cuda')
        key = torch.randn_like(query)
        value = torch.randn_like(query)
        kernel_t, kernel_h, kernel_w = 3, 5, 5
        reference = neighborhood._neighborhood_attention_gather(
            query, key, value, kernel_t, kernel_h, kernel_w)
        triton_out = neighborhood._neighborhood_attention_triton(
            query, key, value, kernel_t, kernel_h, kernel_w)
        self.assertTrue(torch.allclose(triton_out, reference, atol=1e-4, rtol=1e-4))

        # The Triton dots stay in fp32. bf16 storage is within a few ulps of that.
        bf16 = neighborhood._neighborhood_attention(
            query.bfloat16(), key.bfloat16(), value.bfloat16(),
            (kernel_t, kernel_h, kernel_w))
        self.assertLess(float((bf16.float() - reference).abs().mean()), 0.01)

        frames = torch.arange(5, device='cuda', dtype=torch.float32).view(
            1, 5, 1, 1, 1, 1).expand(1, 5, 4, 4, 1, 8).contiguous()
        ones = torch.ones_like(frames)
        border = neighborhood._neighborhood_attention(ones, ones, frames, (3, 3, 3))
        self.assertAlmostEqual(border[0, 0, 0, 0, 0, 0].item(), 1.0, places=4)
        self.assertAlmostEqual(border[0, 4, 3, 3, 0, 0].item(), 3.0, places=4)

    def test_bnb_device_map_includes_cpu(self):
        device_map = _video_quantization._quantized_device_map
        self.assertEqual(device_map('cpu', False, 'bnb'), {'': 'cpu'})
        self.assertEqual(device_map(torch.device('cpu'), False, 'bitsandbytes;bits=4'), {'': 'cpu'})
        self.assertEqual(device_map('cuda', False, 'bnb;bits=4'), {'': 'cuda'})
        self.assertIsNone(device_map(None, False, 'bnb'))
        self.assertIsNone(device_map('cpu', False, 'sdnq'))
        self.assertIsNone(device_map('cpu', False, None))


class TestWanModels(unittest.TestCase):
    def test_wan_check_defaults(self):
        config = _config(model_path='org/wan', model_type=_pipelinewrapper.ModelType.WAN)
        config.check()
        self.assertIsNone(config.video_fps)
        self.assertIn(
            'Video FPS: 16.0',
            next(config.iterate_diffusion_args()).describe_pipeline_wrapper_args(
                config.model_type))

        animate = _config(
            model_path='org/wan-animate',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE,
            image_seeds=['examples/media/earth.jpg;wan-pose=examples/media/rickroll-roll.gif;wan-face=examples/media/rickroll-roll.gif'])
        animate.check()
        self.assertIsNone(animate.video_fps)
        self.assertIn(
            'Video FPS: 30.0',
            next(animate.iterate_diffusion_args()).describe_pipeline_wrapper_args(
                animate.model_type))

    def test_wan_rejects_video_lengths_for_animate(self):
        config = _config(
            model_path='org/wan-animate',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE,
            image_seeds=['examples/media/earth.jpg'],
            video_lengths=[2.0])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            config.check()
        self.assertIn('video_lengths', str(raised.exception))

    def test_wan_scheduler_uri(self):
        rejected = _config(
            model_path='org/wan',
            model_type=_pipelinewrapper.ModelType.WAN,
            scheduler_uri='EulerDiscreteScheduler')
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            rejected.check()
        self.assertIn('FlowMatchEulerDiscreteScheduler', str(raised.exception))

        allowed = _config(
            model_path='org/wan',
            model_type=_pipelinewrapper.ModelType.WAN,
            scheduler_uri='FlowMatchEulerDiscreteScheduler;shift=5.0')
        allowed.check()

        checkpoint = _config(
            model_path='org/wan',
            model_type=_pipelinewrapper.ModelType.WAN,
            scheduler_uri='UniPCMultistepScheduler;flow-shift=5')
        checkpoint.check()

        animate_rejected = _config(
            model_path='org/wan-animate',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE,
            image_seeds=['examples/media/earth.jpg;wan-pose=examples/media/rickroll-roll.gif;wan-face=examples/media/rickroll-roll.gif'],
            scheduler_uri='FlowMatchEulerDiscreteScheduler')
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            animate_rejected.check()
        self.assertIn('UniPCMultistepScheduler', str(raised.exception))

    def test_wan_animate_preprocess_writes_unique_files_in_output_directory(self):
        from dgenerate.pipelinewrapper.videopipelines import wan as _wan

        frame = PIL.Image.new('RGB', (16, 16), 'red')
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, 'motion.mp4')
            output = os.path.join(directory, 'out')
            os.makedirs(output)
            pose_path = os.path.join(output, 'motion.wan-pose.mp4')
            face_path = os.path.join(output, 'motion.wan-face.mp4')
            with open(pose_path, 'wb') as handle:
                handle.write(b'kept')
            with open(face_path, 'wb') as handle:
                handle.write(b'kept')

            _wan.animate._write_derived_clips([frame], [frame], source, output)

            with open(pose_path, 'rb') as handle:
                self.assertEqual(handle.read(), b'kept')
            with open(face_path, 'rb') as handle:
                self.assertEqual(handle.read(), b'kept')
            written = {
                name for name in os.listdir(output)
                if name.endswith('.mp4') and name != 'motion.wan-pose.mp4'
                and name != 'motion.wan-face.mp4'}
            self.assertEqual(
                written,
                {'motion.wan-pose_duplicate_1.mp4', 'motion.wan-face_duplicate_1.mp4'})
            for name in written:
                self.assertGreater(os.path.getsize(os.path.join(output, name)), 0)
                self.assertNotEqual(os.path.dirname(os.path.abspath(
                    os.path.join(output, name))), os.getcwd())

            remote_pose, remote_face = _wan.animate._derived_clip_paths(
                'https://example.com/motion.mp4?token=1', output)
            self.assertEqual(os.path.basename(remote_pose), 'motion.wan-pose.mp4')
            self.assertEqual(os.path.basename(remote_face), 'motion.wan-face.mp4')
            self.assertEqual(os.path.dirname(remote_pose), output)

            fallback_pose, _ = _wan.animate._derived_clip_paths(source, None)
            self.assertEqual(os.path.dirname(fallback_pose), 'output')

    def test_wan_animate_requires_pose_or_driving(self):
        missing = _config(
            model_path='org/wan-animate',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE,
            image_seeds=['examples/media/earth.jpg'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            missing.check()
        self.assertIn('wan-pose=', str(raised.exception))

        driving = _config(
            model_path='org/wan-animate',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE,
            image_seeds=['examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            driving.check()
        self.assertIn('wan-animate-preprocess', str(raised.exception))

        preprocess = _config(
            model_path='org/wan-animate',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE,
            image_seeds=['examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif'],
            wan_animate_preprocess=True)
        preprocess.check()

        generated = next(preprocess.iterate_diffusion_args())
        self.assertIs(generated.wan_animate_preprocess_output, False)
        self.assertIsNone(generated.wan_animate_preprocess_output_dir)

        preprocess.wan_animate_preprocess_output = True
        generated = next(preprocess.iterate_diffusion_args())
        self.assertTrue(generated.wan_animate_preprocess_output)
        self.assertEqual(generated.wan_animate_preprocess_output_dir, preprocess.output_path)

        custom = _config(
            model_path='org/wan-animate',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE,
            image_seeds=['examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif'],
            wan_pose_image_processors=['openpose'],
            wan_face_image_processors=['yolo;model=Bingsu/adetailer;weight-name=face_yolov8n.pt'])
        custom.check()

    def test_image_processor_cli_names(self):
        parsed = _arguments.parse_args([
            'org/wan-animate',
            '--model-type', 'wan-animate',
            '--dtype', 'bfloat16',
            '--image-seeds',
            'examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif',
            '--wan-pose-image-processors', 'openpose',
            '--wan-face-image-processors', 'openpose',
            '--wan-driving-image-processors', 'flip',
            '--prompts', 'a dancer',
        ], throw=True, log_error=False)
        self.assertEqual(parsed.wan_pose_image_processors, ['openpose'])
        self.assertEqual(parsed.wan_face_image_processors, ['openpose'])
        self.assertEqual(parsed.wan_driving_image_processors, ['flip'])

        parsed = _arguments.parse_args([
            'org/ltx',
            '--model-type', 'ltx2',
            '--dtype', 'bfloat16',
            '--image-seeds',
            'examples/media/earth.jpg;last-frame=examples/media/beach.jpg',
            '--last-frame-image-processors', 'flip',
            '--prompts', 'a fox',
        ], throw=True, log_error=False)
        self.assertEqual(parsed.last_frame_image_processors, ['flip'])

        parsed = _arguments.parse_args([
            'org/wan',
            '--model-type', 'wan',
            '--dtype', 'bfloat16',
            '--image-seeds',
            'examples/media/earth.jpg;control=examples/media/rickroll-roll.gif;'
            'reference=examples/media/mountain.png',
            '--reference-image-processors', 'grayscale',
            '--prompts', 'a dancer',
        ], throw=True, log_error=False)
        self.assertEqual(parsed.reference_image_processors, ['grayscale'])

    def test_wan_rejects_ltx_options(self):
        config = _config(
            model_path='org/wan',
            model_type=_pipelinewrapper.ModelType.WAN,
            ltx_audio_guidance_scales=[7.0])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            config.check()
        self.assertIn('ltx', str(raised.exception).lower())

    def test_ltx_rejects_wan_options(self):
        config = _config(
            model_path='org/ltx',
            model_type=_pipelinewrapper.ModelType.LTX2,
            wan_boundary_ratios=[0.9])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            config.check()
        self.assertIn('wan', str(raised.exception).lower())

    def test_wan_family_from_index(self):
        self.assertEqual(
            _video_wan.wan_family_from_index({'_class_name': 'WanPipeline'}),
            'wan-t2v')
        self.assertEqual(
            _video_wan.wan_family_from_index({'_class_name': 'WanImageToVideoPipeline'}),
            'wan-i2v')
        self.assertEqual(
            _video_wan.wan_family_from_index({'_class_name': 'WanVACEPipeline'}),
            'wan-vace')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_wan.wan_family_from_index({'_class_name': 'WanAnimatePipeline'})
        self.assertEqual(
            _video_wan.wan_animate_family_from_index(
                {'_class_name': 'WanAnimatePipeline'}),
            'wan-animate')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _video_wan.wan_animate_family_from_index({'_class_name': 'WanPipeline'})
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _video_wan.wan_family_from_index({'_class_name': 'WanAnimate2ModularPipeline'})
        self.assertIn('wan-animate-2', str(raised.exception))
        self.assertEqual(
            _video_wan.wan_animate_2_family_from_index({
                '_class_name': 'WanAnimate2Pipeline',
                'scheduler': ['diffusers', 'DPMSolverMultistepScheduler'],
            }),
            'wan-animate-2')
        self.assertEqual(
            _video_wan.wan_animate_2_family_from_index({
                '_class_name': 'WanAnimate2Pipeline',
                'scheduler': ['diffusers', 'FlowMatchEulerDiscreteScheduler'],
            }),
            'wan-animate-2-distilled')

    def test_wan_num_frames(self):
        self.assertEqual(_video_wan.wan_num_frames(5, 16, 4), 81)
        self.assertEqual(_video_wan.wan_num_frames(1, 16, 4), 17)
        self.assertEqual((_video_wan.wan_num_frames(2, 16, 4) - 1) % 4, 0)

    def test_wan_flf_clip_kind(self):
        first = unittest.mock.Mock()
        first.config.image_dim = 1280
        first.config.pos_embed_seq_len = None
        first.condition_embedder = None
        self.assertEqual(_video_wan._wan_flf_clip_kind(first), 'first')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _video_wan._require_wan_flf_clip(unittest.mock.Mock(transformer=first))
        self.assertIn('FLF2V', str(raised.exception))

        flf = unittest.mock.Mock()
        flf.config.image_dim = 1280
        flf.config.pos_embed_seq_len = 514
        self.assertEqual(_video_wan._wan_flf_clip_kind(flf), 'flf')
        _video_wan._require_wan_flf_clip(unittest.mock.Mock(transformer=flf))

        later = unittest.mock.Mock()
        later.config.image_dim = None
        self.assertEqual(_video_wan._wan_flf_clip_kind(later), 'none')
        _video_wan._require_wan_flf_clip(unittest.mock.Mock(transformer=later))
        _video_wan._require_wan_flf_clip(unittest.mock.Mock(transformer=None))

    def test_control_mask_without_image_is_wan_vace_only(self):
        seed = (
            'control=examples/media/rickroll-roll.gif;'
            'mask=examples/media/dog-on-bench-mask.png')
        wan = _config(
            model_path='org/wan',
            model_type=_pipelinewrapper.ModelType.WAN,
            prompts=['a hiker'],
            image_seeds=[seed])
        wan.check()

        other = _config(
            model_path='org/sd',
            model_type=_pipelinewrapper.ModelType.SD,
            prompts=['a hiker'],
            image_seeds=[seed])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            other.check()
        self.assertIn('Wan VACE', str(raised.exception))

        animate = _config(
            model_path='org/wan-animate',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE,
            prompts=['a hiker'],
            wan_animate_preprocess=True,
            image_seeds=[
                'control=examples/media/rickroll-roll.gif;'
                'mask=examples/media/dog-on-bench-mask.png;'
                'wan-driving=examples/media/rickroll-roll.gif'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            animate.check()
        self.assertIn('character image', str(raised.exception))

    def test_classify_wan_seed(self):
        self.assertEqual(
            _videopipelines.classify_video_seed(_pipelinewrapper.ModelType.WAN, None),
            'wan-txt')
        parsed = _mediainput.parse_image_seed_uri('examples/media/earth.jpg')
        self.assertEqual(
            _videopipelines.classify_video_seed(_pipelinewrapper.ModelType.WAN, parsed),
            'wan-image')
        parsed = _mediainput.parse_image_seed_uri(
            'examples/media/earth.jpg;last-frame=examples/media/beach.jpg')
        self.assertEqual(
            _videopipelines.classify_video_seed(_pipelinewrapper.ModelType.WAN, parsed),
            'wan-flf')
        parsed = _mediainput.parse_image_seed_uri(
            'examples/media/earth.jpg;control=examples/media/rickroll-roll.gif')
        self.assertEqual(
            _videopipelines.classify_video_seed(_pipelinewrapper.ModelType.WAN, parsed),
            'wan-vace')
        parsed = _mediainput.parse_image_seed_uri('examples/media/rickroll-roll.gif')
        self.assertEqual(
            _videopipelines.classify_video_seed(_pipelinewrapper.ModelType.WAN, parsed),
            'wan-image')
        parsed = _mediainput.parse_image_seed_uri(';last-frame=examples/media/beach.jpg')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _videopipelines.classify_video_seed(_pipelinewrapper.ModelType.WAN, parsed)
        self.assertIn('opening image', str(raised.exception))

    def test_wan_rejects_video_last_frame_and_missing_start(self):
        args = _pipelinewrapper.GenerationArguments()
        args.end_video_frames = [PIL.Image.new('RGB', (8, 8)) for _ in range(5)]
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _video_wan._call_wan(None, args)
        self.assertIn('still image', str(raised.exception))

        args = _pipelinewrapper.GenerationArguments()
        args.end_images = [PIL.Image.new('RGB', (8, 8))]
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _video_wan._call_wan(None, args)
        self.assertIn('opening image', str(raised.exception))

        args = _pipelinewrapper.GenerationArguments()
        args.video_frames = [PIL.Image.new('RGB', (8, 8)) for _ in range(5)]
        args.end_images = [PIL.Image.new('RGB', (8, 8))]
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _video_wan._call_wan(None, args)
        self.assertIn('still opening image', str(raised.exception))

    def test_wan_vace_rejects_last_frame(self):
        parsed = _mediainput.parse_image_seed_uri(
            'examples/media/earth.jpg;control=examples/media/rickroll-roll.gif;'
            'last-frame=examples/media/beach.jpg')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _videopipelines.classify_video_seed(_pipelinewrapper.ModelType.WAN, parsed)
        self.assertIn('last-frame=', str(raised.exception))

        args = _pipelinewrapper.GenerationArguments()
        args.vace_video_frames = [PIL.Image.new('RGB', (8, 8)) for _ in range(5)]
        args.end_images = [PIL.Image.new('RGB', (8, 8))]
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _video_wan._call_wan(None, args)
        self.assertIn('last-frame=', str(raised.exception))

    def test_wan_vace_rejects_unequal_control_and_mask_lengths(self):
        args = _pipelinewrapper.GenerationArguments()
        args.vace_video_frames = [PIL.Image.new('RGB', (16, 16)) for _ in range(17)]
        args.vace_mask_frames = [PIL.Image.new('L', (16, 16), 0) for _ in range(9)]
        kwargs = {}
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError) as raised:
            _video_wan._fill_vace_kwargs(kwargs, args, 4)
        self.assertIn('17 frames', str(raised.exception))
        self.assertIn('9 frames', str(raised.exception))

        matched = _pipelinewrapper.GenerationArguments()
        matched.vace_video_frames = [PIL.Image.new('RGB', (16, 16)) for _ in range(17)]
        matched.vace_mask_frames = [PIL.Image.new('L', (16, 16), 0) for _ in range(17)]
        filled = {}
        _video_wan._fill_vace_kwargs(filled, matched, 4)
        self.assertEqual(len(filled['video']), 17)
        self.assertEqual(len(filled['mask']), 17)

    def test_classify_wan_animate_seed(self):
        parsed = _mediainput.parse_image_seed_uri(
            'examples/media/earth.jpg;wan-pose=examples/media/rickroll-roll.gif;'
            'wan-face=examples/media/rickroll-roll.gif')
        self.assertEqual(
            _videopipelines.classify_video_seed(
                _pipelinewrapper.ModelType.WAN_ANIMATE, parsed),
            'wan-animate')
        parsed = _mediainput.parse_image_seed_uri(
            'examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif')
        self.assertEqual(
            _videopipelines.classify_video_seed(
                _pipelinewrapper.ModelType.WAN_ANIMATE, parsed),
            'wan-animate')
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _videopipelines.classify_video_seed(
                _pipelinewrapper.ModelType.WAN_ANIMATE,
                _mediainput.parse_image_seed_uri('examples/media/earth.jpg'))
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _videopipelines.classify_video_seed(
                _pipelinewrapper.ModelType.WAN,
                _mediainput.parse_image_seed_uri(
                    'examples/media/earth.jpg;wan-pose=examples/media/rickroll-roll.gif'))

    def test_wan_animate_2_requires_driving(self):
        missing = _config(
            model_path='org/wan-animate-2',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE_2,
            image_seeds=['examples/media/earth.jpg'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            missing.check()
        self.assertIn('wan-driving=', str(raised.exception))

        driving = _config(
            model_path='org/wan-animate-2',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE_2,
            image_seeds=['examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif'])
        driving.check()
        self.assertIsNone(driving.video_fps)
        self.assertIn(
            'Video FPS: 24.0',
            next(driving.iterate_diffusion_args()).describe_pipeline_wrapper_args(
                driving.model_type))

        pose = _config(
            model_path='org/wan-animate-2',
            model_type=_pipelinewrapper.ModelType.WAN_ANIMATE_2,
            image_seeds=[
                'examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif;'
                'wan-pose=examples/media/rickroll-roll.gif'])
        with self.assertRaises(_renderloopconfig.RenderLoopConfigError) as raised:
            pose.check()
        self.assertIn('wan-pose=', str(raised.exception))

    def test_classify_wan_animate_2_seed(self):
        parsed = _mediainput.parse_image_seed_uri(
            'examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif')
        self.assertEqual(
            _videopipelines.classify_video_seed(
                _pipelinewrapper.ModelType.WAN_ANIMATE_2, parsed),
            'wan-animate-2')

    def test_wan_animate_2_args_reconstruct(self):
        import shlex

        import dgenerate.arguments as _arguments
        import dgenerate.pipelinewrapper.argreconstruct as _argreconstruct

        seed = (
            'examples/media/earth.jpg;wan-driving=examples/media/rickroll-roll.gif;'
            'frame-start=0;frame-end=2')
        argv = [
            'Wan-AI/Wan2.2-Animate-2-14B-Diffusers',
            '--model-type', 'wan-animate-2',
            '--dtype', 'bfloat16',
            '--model-sequential-offload',
            '--inference-steps', '40',
            '--video-fps', '24',
            '--vae',
            'AutoencoderKLWan;model=Wan-AI/Wan2.2-Animate-2-14B-Diffusers;subfolder=vae;dtype=float32',
            '--wan-segment-frame-lengths', '81',
            '--wan-prev-segment-frames', '1',
            '--max-sequence-length', '512',
            '--wan-driving-image-processors', 'flip',
            '--output-size', '640x800',
            '--animation-format', 'mp4',
            '--seeds', '1234',
            '--image-seeds', seed,
            '--prompts', 'A person dances in place.',
        ]
        config = _arguments.parse_args(argv, throw=True, log_error=False)
        generated = next(config.iterate_diffusion_args())
        wrapper = _pipelinewrapper.PipelineWrapper(
            model_path=config.model_path,
            model_type=config.model_type,
            dtype=config.dtype,
            device='cpu',
            model_sequential_offload=config.model_sequential_offload,
            vae_uri=config.vae_uri)
        command = _argreconstruct.gen_dgenerate_command(
            wrapper,
            generated,
            extra_opts=[
                ('--animation-format', config.animation_format),
                ('--image-seeds', config.image_seeds[0]),
                ('--wan-driving-image-processors', config.wan_driving_image_processors),
            ],
            omit_device=True)
        again = _arguments.parse_args(
            shlex.split(command)[1:], throw=True, log_error=False)
        again_args = next(again.iterate_diffusion_args())
        self.assertEqual(again.model_path, config.model_path)
        self.assertEqual(again.model_type, config.model_type)
        self.assertEqual(again.dtype, config.dtype)
        self.assertTrue(again.model_sequential_offload)
        self.assertEqual(again.video_fps, config.video_fps)
        self.assertEqual(again.inference_steps, config.inference_steps)
        self.assertEqual(again.vae_uri, config.vae_uri)
        self.assertEqual(again.wan_segment_frame_lengths, [81])
        self.assertEqual(again.wan_prev_segment_frames, [1])
        self.assertEqual(again.max_sequence_length, 512)
        self.assertEqual(again.image_seeds, config.image_seeds)
        self.assertEqual(again.wan_driving_image_processors, ['flip'])
        self.assertEqual(again.animation_format, 'mp4')
        self.assertEqual(again.seeds, [1234])
        self.assertEqual(again_args.width, 640)
        self.assertEqual(again_args.height, 800)
        self.assertEqual(again_args.wan_segment_frame_length, 81)
        self.assertEqual(again_args.video_fps, 24.0)
        self.assertIn('--model-type wan-animate-2', command)
        self.assertIn('wan-driving=', command)

    def test_call_wan_animate_2_kwargs(self):
        captured = {}

        class Pipe:
            image_encoder = object()

            def __call__(self, **kwargs):
                captured.update(kwargs)
                return [PIL.Image.new('RGB', (4, 4))]

        class Held:
            pipeline = Pipe()
            family = 'wan-animate-2-distilled'

        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('a dancer')
        args.video_fps = 24
        args.width = 640
        args.height = 800
        args.images = [PIL.Image.new('RGB', (8, 8))]
        args.wan_driving_video_frames = [PIL.Image.new('RGB', (8, 8)) for _ in range(81)]
        args.wan_driving_video_fps = 16

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.WAN_ANIMATE_2
            model_cpu_offload = False
            model_sequential_offload = False
            model_group_offload = False

        pipe = Pipe()
        with unittest.mock.patch.object(
                _videopipelines, '_video_pipeline',
                return_value=(pipe, Held())):
            frames, audio, rate, fps = _videopipelines.wan.animate2._call_wan_animate_2(
                Wrapper(), args)

        self.assertEqual(captured['num_inference_steps'], 10)
        self.assertEqual(captured['output'], 'videos')
        self.assertEqual(captured['output_type'], 'pil')
        self.assertEqual(captured['driving_video_fps'], 16)
        self.assertEqual(captured['segment_frame_length'], 81)
        self.assertEqual(captured['width'], 640)
        self.assertEqual(fps, 24)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(captured['driving_video']), 81)
        self.assertIsNone(audio)
        self.assertIsNone(rate)

    def test_wan_animate_2_segment_fits_resampled_clip(self):
        fit = _videopipelines.wan.animate2._fit_wan_animate_2_segment
        # 49 frames at 30 fps resampled to 8 fps is 13 frames. An 81-frame
        # segment cannot be padded from that; 25 can.
        seen = _videopipelines.wan.animate2._animate2_resampled_count(49, 30, 8)
        self.assertEqual(seen, 13)
        self.assertEqual(fit(seen, 81, 1), 25)
        self.assertEqual(fit(49, 81, 1), 81)
        self.assertEqual(fit(13, 25, 1), 25)

    def test_call_wan_animate_2_shortens_segment(self):
        captured = {}
        warnings = []

        class Pipe:
            image_encoder = object()

            def __call__(self, **kwargs):
                captured.update(kwargs)
                return [PIL.Image.new('RGB', (4, 4))]

        class Held:
            pipeline = Pipe()
            family = 'wan-animate-2'

        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('a kitten')
        args.inference_steps = 10
        args.video_fps = 8
        args.width = 640
        args.height = 800
        args.images = [PIL.Image.new('RGB', (8, 8))]
        args.wan_driving_video_frames = [
            PIL.Image.new('RGB', (8, 8)) for _ in range(49)]
        args.wan_driving_video_fps = 30
        args.wan_segment_frame_length = 81
        args.wan_prev_segment_frames = 1

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.WAN_ANIMATE_2
            model_cpu_offload = False
            model_sequential_offload = False
            model_group_offload = False

        pipe = Pipe()
        with unittest.mock.patch.object(
                _videopipelines, '_video_pipeline',
                return_value=(pipe, Held())), \
                unittest.mock.patch.object(
                    _messages, 'warning',
                    side_effect=warnings.append):
            _videopipelines.wan.animate2._call_wan_animate_2(Wrapper(), args)

        self.assertEqual(captured['fps'], 8)
        self.assertEqual(captured['segment_frame_length'], 25)
        self.assertEqual(len(captured['driving_video']), 49)
        self.assertEqual(captured['driving_video_fps'], 30)
        self.assertTrue(warnings)
        self.assertIn('reduced to 25', warnings[0])

    def test_call_wan_kwargs(self):
        class Scheduler:
            def __init__(self):
                self.config = {}

        class Pipe:
            def __init__(self):
                self.scheduler = Scheduler()
                self.vae_scale_factor_temporal = 4
                self.vae_scale_factor_spatial = 8
                self.config = {}

            def register_to_config(self, **kwargs):
                self.config.update(kwargs)

        pipe = Pipe()
        captured = {}

        def invoke(wrapper, pipeline, kwargs, user_args=None):
            captured['kwargs'] = kwargs

            class Output:
                frames = [PIL.Image.new('RGB', (4, 4))]

            return Output()

        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('a fox runs')
        args.inference_steps = 30
        args.guidance_scale = 5
        args.video_fps = 16
        args.video_length = 2
        args.width = 830
        args.height = 478
        args.wan_low_noise_guidance_scale = 3.5
        args.wan_boundary_ratio = 0.9

        class Held:
            pipeline = pipe
            family = 'wan-t2v'

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.WAN
            model_cpu_offload = False
            model_sequential_offload = False
            model_path = 'org/wan'
            _revision = None
            _variant = None
            _subfolder = None
            _dtype = None
            _local_files_only = False
            _auth_token = None
            quantizer_uri = None
            quantizer_map = None
            transformer_uri = None
            lora_uris = None
            lora_fuse_scale = None

        with unittest.mock.patch.object(
                _video_loading, '_create_cached_video_pipeline',
                return_value=Held()), \
                unittest.mock.patch.object(
                    _video_loading, 'pipeline_for_mode',
                    side_effect=lambda pipeline, mode, family: captured.__setitem__('mode', mode) or pipeline), \
                unittest.mock.patch.object(
                    _schedulers_mod, 'load_scheduler'), \
                unittest.mock.patch.object(
                    _videopipelines, '_invoke', side_effect=invoke):
            frames, audio, rate, fps = _video_wan._call_wan(Wrapper(), args)

        self.assertEqual(captured['mode'], 'wan-txt')
        self.assertEqual(captured['kwargs']['num_frames'], 33)
        self.assertEqual(captured['kwargs']['width'], 816)
        self.assertEqual(captured['kwargs']['height'], 464)
        self.assertEqual(captured['kwargs']['guidance_scale_2'], 3.5)
        self.assertEqual(pipe.config['boundary_ratio'], 0.9)
        self.assertEqual(fps, 16)
        self.assertEqual(len(frames), 1)
        self.assertIsNone(audio)

    def test_wan_vace_fits_control_clip_to_output_size(self):
        class Scheduler:
            def __init__(self):
                self.config = {}

        class Transformer:
            def __init__(self):
                self.config = unittest.mock.Mock(patch_size=(1, 2, 2))

        class Pipe:
            def __init__(self):
                self.scheduler = Scheduler()
                self.transformer = Transformer()
                self.vae_scale_factor_temporal = 4
                self.vae_scale_factor_spatial = 8
                self.config = {}

            def register_to_config(self, **kwargs):
                self.config.update(kwargs)

        pipe = Pipe()
        captured = {}

        def invoke(wrapper, pipeline, kwargs, user_args=None):
            captured['kwargs'] = kwargs

            class Output:
                frames = [PIL.Image.new('RGB', (4, 4))]

            return Output()

        clip = PIL.Image.new('RGB', (720, 480), (20, 40, 60))
        mask = PIL.Image.new('L', (720, 480), 255)
        args = _pipelinewrapper.GenerationArguments()
        args.prompt = _prompt.Prompt('a traveler walks the trail')
        args.inference_steps = 4
        args.guidance_scale = 5
        args.video_fps = 8
        args.video_length = 6
        args.width = 832
        args.height = 480
        reference = PIL.Image.new('RGB', (400, 600))
        args.aspect_correct = True
        args.vace_video_frames = [clip]
        args.vace_mask_frames = [mask]
        args.vace_reference_images = [reference]

        class Held:
            pipeline = pipe
            family = 'wan-vace'

        class Wrapper:
            device = 'cpu'
            model_type = _pipelinewrapper.ModelType.WAN
            model_cpu_offload = False
            model_sequential_offload = False
            model_path = 'org/wan-vace'
            _revision = None
            _variant = None
            _subfolder = None
            _dtype = None
            _local_files_only = False
            _auth_token = None
            quantizer_uri = None
            quantizer_map = None
            transformer_uri = None
            lora_uris = None
            lora_fuse_scale = None

        with unittest.mock.patch.object(
                _video_loading, '_create_cached_video_pipeline',
                return_value=Held()), \
                unittest.mock.patch.object(
                    _video_loading, 'pipeline_for_mode',
                    side_effect=lambda pipeline, mode, family: captured.__setitem__('mode', mode) or pipeline), \
                unittest.mock.patch.object(
                    _schedulers_mod, 'load_scheduler'), \
                unittest.mock.patch.object(
                    _videopipelines, '_invoke', side_effect=invoke):
            _video_wan._call_wan(Wrapper(), args)

        self.assertEqual(captured['mode'], 'wan-vace')
        self.assertEqual(captured['kwargs']['width'], 832)
        self.assertEqual(captured['kwargs']['height'], 544)
        self.assertEqual(captured['kwargs']['video'][0].size, (832, 544))
        self.assertEqual(captured['kwargs']['mask'][0].size, (832, 544))
        self.assertEqual(captured['kwargs']['reference_images'][0].size, (400, 600))
        self.assertEqual(args.width, 832)
        self.assertEqual(args.height, 544)

        stretched = _pipelinewrapper.GenerationArguments()
        stretched.aspect_correct = False
        stretched.vace_video_frames = [PIL.Image.new('RGB', (720, 480))]
        stretched.vace_mask_frames = [PIL.Image.new('L', (720, 480), 0)]
        fitted = _videopipelines.wan._fit_vace_canvas(stretched, 832, 480, 16)
        self.assertEqual(fitted, (832, 480))
        self.assertEqual(stretched.vace_video_frames[0].size, (832, 480))
        self.assertEqual(stretched.vace_mask_frames[0].size, (832, 480))

        pose = _pipelinewrapper.GenerationArguments()
        pose.aspect_correct = True
        pose.wan_pose_video_frames = [PIL.Image.new('RGB', (720, 480))]
        pose.images = [PIL.Image.new('RGB', (400, 600))]
        pose.wan_face_video_frames = [PIL.Image.new('RGB', (128, 128))]
        pose.mask_video_frames = [PIL.Image.new('L', (720, 480), 255)]
        canvas = _videopipelines.wan.common._fit_output_media(
            pose, 'wan_pose_video_frames', [('mask_video_frames', True)],
            832, 480, 16, 'Wan-Animate pose clip')
        self.assertEqual(canvas, (832, 544))
        self.assertEqual(pose.wan_pose_video_frames[0].size, (832, 544))
        self.assertEqual(pose.mask_video_frames[0].size, (832, 544))
        self.assertEqual(pose.images[0].size, (400, 600))
        self.assertEqual(pose.wan_face_video_frames[0].size, (128, 128))

    def test_length_product_uses_shared_video_fields(self):
        config = _config(
            model_path='org/wan',
            model_type=_pipelinewrapper.ModelType.WAN,
            prompts=[_prompt.Prompt(), _prompt.Prompt()],
            video_lengths=[5.0, 2.0],
            video_fps=[16.0, 24.0])
        self.assertEqual(config.calculate_generation_steps(), 8)


if __name__ == '__main__':
    unittest.main()
