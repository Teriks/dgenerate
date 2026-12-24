import unittest
import unittest.mock

import PIL.Image
import torch

import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.pipelinewrapper.schedulers as _schedulers_mod
import dgenerate.pipelinewrapper.videopipelines as _videopipelines
import dgenerate.pipelinewrapper.videopipelines.loading as _video_loading
import dgenerate.pipelinewrapper.videopipelines.ltx as _video_ltx
import dgenerate.pipelinewrapper.videopipelines.ltx.conditions as _ltx_conditions
import dgenerate.prompt as _prompt


def _run_ltx_call(args, *, distilled=False):
    class Scheduler:
        def __init__(self):
            self.config = {'use_dynamic_shifting': not distilled, 'shift_terminal': 0.1}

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

        def __call__(self, stg_scale=1.0, audio_stg_scale=1.0, modality_scale=3.0,
                     audio_modality_scale=3.0, spatio_temporal_guidance_blocks=None,
                     guidance_scale=3.0, audio_guidance_scale=7.0,
                     guidance_rescale=0.7, audio_guidance_rescale=0.7, **kwargs):
            raise AssertionError('invoke mock should be used')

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
            return (torch.zeros(1, 4, 3, 4, 4),)

    with unittest.mock.patch.object(
            _video_loading, '_create_cached_video_pipeline', return_value=Held()), \
            unittest.mock.patch.object(
                _video_loading, 'pipeline_for_mode',
                side_effect=lambda pipeline, mode, family: pipeline), \
            unittest.mock.patch.object(_schedulers_mod, 'load_scheduler'), \
            unittest.mock.patch.object(_videopipelines, '_invoke', side_effect=invoke), \
            unittest.mock.patch(
                'dgenerate.pipelinewrapper.videopipelines.ltx._putil.fetch_model_index_dict',
                return_value={'_class_name': 'LTX2Pipeline'}), \
            unittest.mock.patch(
                'dgenerate.pipelinewrapper.videopipelines.ltx._components._check_ltx_latent_upsampler_available'), \
            unittest.mock.patch(
                'diffusers.pipelines.ltx2.latent_upsampler.LTX2LatentUpsamplerModel.from_pretrained',
                return_value=type('Upsampler', (), {'to': lambda self, *a, **k: self})()), \
            unittest.mock.patch(
                'diffusers.pipelines.ltx2.pipeline_ltx2_latent_upsample.LTX2LatentUpsamplePipeline',
                UpPipe):
        _video_ltx._call_ltx(Wrapper(), args)

    return calls


def _base_args():
    args = _pipelinewrapper.GenerationArguments()
    args.prompt = _prompt.Prompt('fox')
    args.video_fps = 24
    args.width = 640
    args.height = 384
    return args


class TestLTXGuidanceAndConditions(unittest.TestCase):

    def test_distilled_omitted_stg_and_modality_defaults(self):
        args = _base_args()
        calls = _run_ltx_call(args, distilled=True)
        kwargs = calls[0]
        self.assertEqual(kwargs['stg_scale'], 0.0)
        self.assertEqual(kwargs['audio_stg_scale'], 0.0)
        self.assertEqual(kwargs['modality_scale'], 1.0)
        self.assertEqual(kwargs['audio_modality_scale'], 1.0)
        self.assertNotIn('spatio_temporal_guidance_blocks', kwargs)

    def test_full_checkpoint_omitted_stg_and_modality_uses_pipeline_defaults(self):
        args = _base_args()
        calls = _run_ltx_call(args, distilled=False)
        kwargs = calls[0]
        self.assertNotIn('stg_scale', kwargs)
        self.assertNotIn('audio_stg_scale', kwargs)
        self.assertNotIn('modality_scale', kwargs)
        self.assertNotIn('audio_modality_scale', kwargs)

    def test_distilled_user_values_override_defaults(self):
        args = _base_args()
        args.ltx_stg_scale = 0.5
        args.ltx_modality_scale = 2.0
        calls = _run_ltx_call(args, distilled=True)
        kwargs = calls[0]
        self.assertEqual(kwargs['stg_scale'], 0.5)
        self.assertEqual(kwargs['audio_stg_scale'], 0.5)
        self.assertEqual(kwargs['modality_scale'], 2.0)
        self.assertEqual(kwargs['audio_modality_scale'], 2.0)
        self.assertEqual(kwargs['spatio_temporal_guidance_blocks'], [28])

    def test_audio_stg_and_modality_work_alone(self):
        args = _base_args()
        args.ltx_audio_stg_scale = 0.5
        args.ltx_audio_modality_scale = 2.5
        args.ltx_stg_blocks = [20]
        calls = _run_ltx_call(args, distilled=False)
        kwargs = calls[0]
        self.assertNotIn('stg_scale', kwargs)
        self.assertEqual(kwargs['audio_stg_scale'], 0.5)
        self.assertNotIn('modality_scale', kwargs)
        self.assertEqual(kwargs['audio_modality_scale'], 2.5)
        self.assertEqual(kwargs['spatio_temporal_guidance_blocks'], [20])

    def test_audio_zero_is_not_replaced_by_video_scale(self):
        args = _base_args()
        args.ltx_stg_scale = 1.0
        args.ltx_audio_stg_scale = 0.0
        args.ltx_modality_scale = 3.0
        args.ltx_audio_modality_scale = 0.0
        calls = _run_ltx_call(args, distilled=False)
        kwargs = calls[0]
        self.assertGreater(kwargs['audio_stg_scale'], 0.0)
        self.assertLess(kwargs['audio_stg_scale'], 1e-6)
        self.assertGreater(kwargs['audio_modality_scale'], 0.0)
        self.assertLess(kwargs['audio_modality_scale'], 1e-6)

    def test_distilled_with_sigmas_keeps_guidance_one(self):
        args = _base_args()
        args.sigmas = [1.0, 0.5, 0.25]
        calls = _run_ltx_call(args, distilled=True)
        kwargs = calls[0]
        self.assertEqual(kwargs['guidance_scale'], 1.0)
        self.assertEqual(kwargs['audio_guidance_scale'], 1.0)

    def test_two_stage_turns_off_stg_and_modality_in_stage2(self):
        args = _base_args()
        args.width = 768
        args.height = 512
        args.inference_steps = 8
        args.ltx_latent_upscale = True
        args.ltx_stg_scale = 1.0
        args.ltx_modality_scale = 3.0
        calls = _run_ltx_call(args, distilled=False)
        stage1, stage2 = calls
        self.assertEqual(stage1['stg_scale'], 1.0)
        self.assertEqual(stage1['modality_scale'], 3.0)
        self.assertEqual(stage1['spatio_temporal_guidance_blocks'], [28])
        self.assertEqual(stage2['stg_scale'], 0.0)
        self.assertEqual(stage2['audio_stg_scale'], 0.0)
        self.assertEqual(stage2['modality_scale'], 1.0)
        self.assertEqual(stage2['audio_modality_scale'], 1.0)
        self.assertNotIn('spatio_temporal_guidance_blocks', stage2)

    def test_expr_sigmas_on_dynamic_shifting_ltx2(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        class Pipe:
            scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)

        values = _video_ltx._ltx_base_sigmas(Pipe(), False, 4)
        self.assertEqual(values, [1.0, 0.75, 0.5, 0.25])

    def test_ltx_video_converts_latent_index_to_frame_index(self):
        class Pipe:
            vae_temporal_compression_ratio = 8
            duration_head = None

        img = PIL.Image.new('RGB', (8, 8))
        args = _pipelinewrapper.GenerationArguments()
        args.images = [img]
        args.ltx_condition_index = 2
        args.ltx_extra_conditions = [(img, -1, 0.5), (img, 4, None)]

        conditions = _ltx_conditions._ltx_conditions(Pipe(), 'ltx', args, 49)
        self.assertEqual([c.frame_index for c in conditions], [16, 48, 32])

        args.ltx_condition_index = 7
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _ltx_conditions._ltx_conditions(Pipe(), 'ltx', args, 49)

        args.ltx_condition_index = -8
        with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
            _ltx_conditions._ltx_conditions(Pipe(), 'ltx', args, 49)


if __name__ == '__main__':
    unittest.main()
