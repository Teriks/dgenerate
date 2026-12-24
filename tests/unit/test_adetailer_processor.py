import types
import unittest
from unittest.mock import patch

import PIL.Image
import diffusers
import torch

import dgenerate.extras.asdff.base as _asdff
import dgenerate.imageprocessors.adetailer as _adetailer
import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.uris as _uris
import dgenerate.promptweighters as _promptweighters
from dgenerate.imageprocessors import ImageProcessorArgumentError


def _create(**kwargs):
    with patch.object(_uris.AdetailerDetectorUri, 'get_model_path', lambda self, **kw: 'model.pt'):
        return _adetailer.AdetailerProcessor(
            loaded_by_name='adetailer', model='model.pt', prompt='a face', **kwargs)


class _FillPipeline(diffusers.FluxFillPipeline):
    def __init__(self):
        self.text_encoder = torch.nn.Linear(1, 1)


# adetailer picks the inpaint pipeline from the class name
_FillPipeline.__name__ = 'FluxFillPipeline'


class TestAdetailerMaskShape(unittest.TestCase):

    def test_advertised_shapes_are_accepted(self):
        for shape in _adetailer.AdetailerProcessor.OPTION_ARGS['mask-shape']:
            with self.subTest(shape=shape):
                _create(mask_shape=shape)

    def test_unknown_shape(self):
        with self.assertRaises(ImageProcessorArgumentError):
            _create(mask_shape='triangle')


class TestAdetailerFluxFill(unittest.TestCase):

    def _run(self, **kwargs):
        pipe = _FillPipeline()
        calls = []

        def call(ad_pipe, **call_kwargs):
            calls.append((ad_pipe, call_kwargs))
            return types.SimpleNamespace(images=[])

        processor = _create(pipe=pipe, **kwargs)
        with patch.object(_asdff.AdPipelineBase, '__call__', call):
            processor._adetailer(PIL.Image.new('RGB', (32, 32)))
        return pipe, *calls[0]

    def test_fill_pipeline_is_the_inpaint_pipeline(self):
        pipe, ad_pipe, call_kwargs = self._run()
        self.assertIs(ad_pipe.inpaint_pipeline, pipe)
        self.assertNotIn('negative_prompt', call_kwargs['pipeline_args'])

    def test_prompt_weighter_is_loaded_for_flux_fill(self):
        loaded = []

        def load(loader, uri, **kwargs):
            loaded.append(kwargs['model_type'])
            return 'weighter'

        with patch.object(_promptweighters.PromptWeighterLoader, 'load', load):
            _, _, call_kwargs = self._run(prompt_weighter='sd-embed')
        self.assertEqual(loaded, [_enums.ModelType.FLUX_FILL])
        self.assertEqual(call_kwargs['prompt_weighter'], 'weighter')


if __name__ == '__main__':
    unittest.main()
