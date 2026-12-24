import types
import unittest
from unittest.mock import Mock, patch

import PIL.Image
import numpy
import spandrel
import torch

import dgenerate.imageprocessors.upscaler as _upscaler
import dgenerate.imageprocessors.upscaler_ncnn as _upscaler_ncnn
from dgenerate.imageprocessors import ImageProcessorArgumentError, ImageProcessorLoader

_ncnn_model = _upscaler_ncnn._ncnn_model


class _FakeModel:
    input_channels = 3
    scale = 4

    def __init__(self, tiling):
        self.tiling = tiling

    def __call__(self, image):
        return torch.nn.functional.interpolate(image, scale_factor=self.scale)


class TestUpscalerProcessor(unittest.TestCase):

    @staticmethod
    def _load(arguments, tiling=spandrel.ModelTiling.SUPPORTED):
        with patch.object(_upscaler.UpscalerProcessor, '_load_upscaler_model',
                          lambda self, model, dtype: _FakeModel(tiling)):
            return ImageProcessorLoader().load(f'upscaler;model=model.pth;{arguments}', device='cpu')

    def test_scale_applies_without_tiling(self):
        image = PIL.Image.new('RGB', (16, 8), (255, 0, 0))
        for arguments, tiling, size in (
                ('tile=0', spandrel.ModelTiling.SUPPORTED, (64, 32)),
                ('tile=0;scale=4', spandrel.ModelTiling.SUPPORTED, (64, 32)),
                ('tile=0;scale=2', spandrel.ModelTiling.SUPPORTED, (32, 16)),
                ('scale=1', spandrel.ModelTiling.DISCOURAGED, (16, 8)),
                ('scale=2', spandrel.ModelTiling.INTERNAL, (32, 16)),
                ('scale=2', spandrel.ModelTiling.SUPPORTED, (32, 16))):
            with self.subTest(arguments=arguments, tiling=tiling):
                output = self._load(arguments, tiling)._process(image)
                self.assertEqual(output.size, size)
                self.assertEqual(output.getpixel((size[0] // 2, size[1] // 2)), (255, 0, 0))

    def test_auto_tile(self):
        self.assertEqual(self._load('tile=auto')._tile, 'auto')

    def test_tile_smaller_than_overlap(self):
        with self.assertRaises(ImageProcessorArgumentError):
            self._load('tile=16;overlap=32')


@unittest.skipIf(_ncnn_model is None, 'ncnn is not installed')
class TestUpscalerNCNNProcessor(unittest.TestCase):

    @staticmethod
    def _create(**kwargs):
        model = Mock(side_effect=lambda images: images.repeat(4, axis=2).repeat(4, axis=3))
        model.broadcast_data = types.SimpleNamespace(scale=4)
        with patch.object(_ncnn_model, 'NCNNUpscaleModel', lambda *args, **kw: model):
            return _upscaler_ncnn.UpscalerNCNNProcessor(
                loaded_by_name='upscaler-ncnn', model=__file__, param=__file__, **kwargs)

    def test_scale_applies_without_tiling(self):
        image = PIL.Image.new('RGB', (16, 8), (255, 0, 0))
        for kwargs, size in (
                ({'tile': 0}, (64, 32)),
                ({'tile': 0, 'scale': 2}, (32, 16)),
                ({'scale': 2}, (32, 16))):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self._create(**kwargs)._process(image).size, size)

    def test_auto_tile_is_an_argument_error(self):
        with self.assertRaises(ImageProcessorArgumentError):
            self._create(tile='auto')

    def test_invalid_threads_are_an_argument_error(self):
        with self.assertRaises(ImageProcessorArgumentError) as error:
            self._create(threads='bogus')
        self.assertIn('threads', str(error.exception))

    def test_gpu_index_equal_to_gpu_count(self):
        model = _ncnn_model.NCNNUpscaleModel.__new__(_ncnn_model.NCNNUpscaleModel)
        model.net = Mock()
        model.use_gpu = True
        model.gpu_index = 1
        model.broadcast_data = types.SimpleNamespace(float_precision='fp32')
        with patch.object(_ncnn_model.ncnn, 'get_gpu_count', lambda: 1), \
                patch.object(_ncnn_model, '_mark_gpu_instance_active', lambda m: None):
            with self.assertRaises(_ncnn_model.NCNNGPUIndexError):
                model._configure_net()
            model.gpu_index = 0
            model._configure_net()
        model.net.set_vulkan_device.assert_called_once_with(0)


if __name__ == '__main__':
    unittest.main()
