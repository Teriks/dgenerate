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


class TestAdetailerEmptyBatch(unittest.TestCase):
    def test_undetected_images_keep_batch_length_and_order(self):
        images = [
            PIL.Image.new('RGB', (8, 8), (255, 0, 0)),
            PIL.Image.new('RGB', (8, 8), (0, 255, 0)),
            PIL.Image.new('RGB', (8, 8), (0, 0, 255)),
        ]
        detected = PIL.Image.new('L', (8, 8), 0)
        detected.paste(255, (2, 2, 6, 6))

        def detector(image, **kwargs):
            if image.getpixel((0, 0)) == (0, 255, 0):
                return [detected]
            return None

        pipe = _asdff.AdPipelineBase(pipe=object())
        pipe.auto_detect_pipe = False

        def inpaint(*args, **kwargs):
            return PIL.Image.new('RGB', (4, 4), (9, 9, 9))

        with patch.object(pipe, 'process_inpainting', inpaint):
            result = pipe(
                images=images,
                detector=detector,
                device='cpu',
                detector_device='cpu',
                mask_dilation=0,
                mask_blur=0,
                mask_padding=0)

        self.assertEqual(len(result.images), 3)
        self.assertEqual(result.images[0].getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(result.images[2].getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(len(result.init_images), 3)

    def test_all_undetected_returns_originals(self):
        images = [
            PIL.Image.new('RGB', (8, 8), (1, 2, 3)),
            PIL.Image.new('RGB', (8, 8), (4, 5, 6)),
        ]
        pipe = _asdff.AdPipelineBase(pipe=object())
        pipe.auto_detect_pipe = False
        result = pipe(
            images=images,
            detector=lambda image, **kwargs: None,
            device='cpu',
            detector_device='cpu')
        self.assertEqual(len(result.images), 2)
        self.assertEqual(result.images[0].getpixel((0, 0)), (1, 2, 3))
        self.assertEqual(result.images[1].getpixel((0, 0)), (4, 5, 6))


if __name__ == '__main__':
    unittest.main()
