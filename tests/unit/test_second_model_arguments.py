import types
import unittest

import dgenerate.arguments as _arguments
import dgenerate.prompt as _prompt
from dgenerate.pipelinewrapper import UnsupportedPipelineConfigError
from dgenerate.pipelinewrapper.arguments import GenerationArguments
from dgenerate.pipelinewrapper.enums import ModelType
from dgenerate.pipelinewrapper.wrapper import PipelineWrapper
from dgenerate.renderloopconfig import RenderLoopConfigError

_SCHEDULER = 'FlowMatchEulerDiscreteScheduler'


def _config(*args):
    config = _arguments.parse_args(
        ['org/model', '--prompts', 'test', '--device', 'cpu', *args], log_error=False)
    config.check()
    return config


class TestSecondModelArguments(unittest.TestCase):

    def test_second_model_prompt_weighter_reaches_config(self):
        for model in (
                ('--model-type', 'sdxl', '--sdxl-refiner', 'org/refiner'),
                ('--model-type', 's-cascade', '--s-cascade-decoder', 'org/decoder')):
            with self.subTest(model=model):
                config = _config(*model, '--second-model-prompt-weighter', 'compel')
                self.assertEqual(config.second_model_prompt_weighter_uri, 'compel')
                self.assertIsNone(config.prompt_weighter_uri)

    def test_unknown_second_model_prompt_weighter_is_named(self):
        config = _config('--model-type', 'sdxl', '--sdxl-refiner', 'org/refiner')
        config.second_model_prompt_weighter_uri = 'missing-weighter'
        with self.assertRaisesRegex(RenderLoopConfigError, 'missing-weighter'):
            config.check()

    def test_s_cascade_clip_skip_with_embedded_weighter_passes_check(self):
        cascade = ('--model-type', 's-cascade', '--s-cascade-decoder', 'org/decoder', '--clip-skips', '2')
        config = _arguments.parse_args(
            ['org/model', '--prompts', 'test <weighter: compel>', '--device', 'cpu', *cascade],
            log_error=False)
        config.check()
        with self.assertRaises(_arguments.DgenerateUsageError):
            _config(*cascade)

    def test_minimax_h3_video_accepts_audio_scheduler(self):
        config = _config(
            '--model-type', 'minimax-h3-video', '--second-model-scheduler', _SCHEDULER)
        self.assertEqual(config.second_model_scheduler_uri, [_SCHEDULER])

    def test_other_second_model_arguments_stay_rejected(self):
        cases = (
            ('minimax-h3-video', '--second-model-prompt-weighter', 'compel'),
            ('minimax-h3-image', '--second-model-scheduler', _SCHEDULER),
            ('flux', '--second-model-scheduler', _SCHEDULER),
            # no refiner
            ('sdxl', '--second-model-scheduler', _SCHEDULER),
        )
        for model_type, option, value in cases:
            with self.subTest(model_type=model_type, option=option):
                with self.assertRaises(_arguments.DgenerateUsageError):
                    _config('--model-type', model_type, option, value)


class TestStableCascadeClipSkip(unittest.TestCase):

    def _run(self, **attributes):
        wrapper = PipelineWrapper.__new__(PipelineWrapper)
        wrapper._model_type = ModelType.S_CASCADE
        wrapper._device = 'cpu'
        wrapper._dtype = None
        wrapper._pipeline = object()
        wrapper._s_cascade_decoder_pipeline = object()
        wrapper._parsed_s_cascade_decoder_uri = types.SimpleNamespace(dtype=None)
        wrapper._load_prompt_weighter = lambda uri, **kwargs: types.SimpleNamespace(
            get_extra_supported_args=lambda: ['clip_skip'])
        wrapper._create_pipeline_result = lambda *args: None

        calls = []

        def call(**kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(image_embeddings=None)

        wrapper._call_pipeline_with_cache_dit = call

        user_args = GenerationArguments()
        user_args.clip_skip = 2
        for name, value in attributes.items():
            setattr(user_args, name, value)
        wrapper._call_torch_s_cascade({}, user_args)
        return calls

    def test_clip_skip_reaches_both_stages(self):
        for attributes in (
                {'prompt': _prompt.Prompt('test'), 'prompt_weighter_uri': 'compel'},
                {'prompt': _prompt.Prompt('test', weighter='compel')}):
            with self.subTest(attributes=attributes):
                calls = self._run(**attributes)
                self.assertEqual([call['clip_skip'] for call in calls], [2, 2])

    def test_clip_skip_without_weighter_is_rejected(self):
        with self.assertRaises(UnsupportedPipelineConfigError):
            self._run(prompt=_prompt.Prompt('test'))


if __name__ == '__main__':
    unittest.main()
